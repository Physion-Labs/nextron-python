"""`nextron-cloud`: the SDK from a shell. Every command prints JSON."""
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import shlex
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from ._client import APIError, NexTron, NexTronError
from . import experiments
from .data import check_file, prepare_file
from .types import TrainingParams, Wandb


# Control characters (but tab and newline), DEL, C1 and bidirectional overrides: text from the server could otherwise
# move the cursor, rewrite the screen or reorder what the terminal shows.
_UNSAFE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def _safe(text: str) -> str:
    """`text` with every terminal control character written as \\uXXXX (also valid inside a JSON string)."""
    return _UNSAFE.sub(lambda m: f"\\u{ord(m.group()):04x}", text)


def _print(value: Any) -> None:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    elif isinstance(value, list):
        value = [v.model_dump(mode="json") if isinstance(v, BaseModel) else v for v in value]
    print(_safe(json.dumps(value, indent=2, ensure_ascii=False)))


def _value(text: str) -> Any:
    """A value that parses as JSON (numbers, true/false) is taken as that, else as text."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _positive(kind: type[int] | type[float]) -> Callable[[str], Any]:
    """An argparse type: a finite number above zero."""
    def number(text: str) -> Any:
        value = kind(text)
        if not 0 < value < float("inf"):
            raise argparse.ArgumentTypeError(f"must be a number above 0, got {text}")
        return value
    return number


def _params(pairs: list[str]) -> TrainingParams:
    """`key=value` pairs."""
    params: dict[str, Any] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"--param takes key=value, got {pair!r}")
        params[key] = _value(value)
    return params  # type: ignore[return-value]


def _draft(args: argparse.Namespace) -> dict[str, Any]:
    return {"model": args.model, "dataset_id": args.dataset, "layout": args.layout, "params": _params(args.param)}


def _grid(pairs: list[str]) -> dict[str, list[Any]]:
    """`key=v1,v2,...` per axis, each value parsed like --param."""
    axes = {}
    for pair in pairs:
        key, sep, values = pair.partition("=")
        if not sep:
            raise SystemExit(f"--grid takes key=v1,v2,..., got {pair!r}")
        axes[key] = [_value(value) for value in values.split(",")]
    return axes


def _sweep(client: NexTron, args: argparse.Namespace) -> Any:
    rows = experiments.sweep(client, name=args.name, model=args.model, dataset_id=args.dataset, axes=_grid(args.grid),
                             params=_params(args.param), layout=args.layout, start=args.yes)
    if args.yes:
        return {"tag": experiments.sweep_tag(args.name), "jobs": rows}
    unpriced = [row["name"] for row in rows if row["estimate"]["credits"] is None]
    total = None if unpriced else sum(row["estimate"]["credits"] for row in rows)
    _print({"jobs": rows, "total_credits": total, "unpriced": unpriced, "created": False,
            "next": "show the total to the owner; rerun with --yes to start every job"})
    sys.exit(3)


def _report(client: NexTron, args: argparse.Namespace) -> Any:
    if not args.tag and not args.job_id:
        raise SystemExit("report needs --tag or job ids")
    rows = experiments.report(client, tag=args.tag, job_ids=args.job_id)
    if not args.table:
        return rows
    columns = ["id", "name", "state", "steps", "loss", "best_val_loss", "best_val_step", "tokens_trained", "charged_credits",
               "training_minutes", "checkpoint_ready"]
    print("\t".join(columns))
    for row in rows:
        print(_safe("\t".join("" if row[c] is None else str(row[c]) for c in columns)))
    return None


def _datasets_list(client: NexTron, args: argparse.Namespace) -> Any:
    datasets = [d for d in client.datasets.list() if d.sample or not args.sample]
    if not args.table:
        return datasets
    max_seq_len = None
    if args.model:
        models = {m.id: m for m in client.models()}
        if args.model not in models:
            raise SystemExit(f"unknown model {args.model}; see nextron-cloud models")
        max_seq_len = max(method.max_seq_len for method in models[args.model].methods.values())
    over_column = f"over_{max_seq_len}" if max_seq_len else "over_max_seq_len"
    print("\t".join(["id", "name", "state", "samples", "validation", "tokens", "longest", over_column]))
    for d in datasets:
        stats = (d.tokens or {}).get(args.model or "", {})
        tokens = stats.get("total", d.est_tokens)
        over = stats.get("over", {}).get(str(max_seq_len))
        row = [d.id, d.name, d.state, d.samples, d.validation, tokens, stats.get("max"), over]
        print(_safe("\t".join("" if v is None else str(v) for v in row)))
    return None


def _dataset_checked(client: NexTron, dataset_id: str) -> Any:
    """The dataset once the server's check has ended; an invalid one is printed and the exit code is 1."""
    dataset = client.datasets.wait(dataset_id)
    if dataset.state == "invalid":
        _print(dataset)
        sys.exit(1)
    return dataset


def _serve_rewards(client: NexTron, args: argparse.Namespace) -> Any:
    import importlib.util
    path, _, name = args.reward.rpartition(":")
    if not path or not name:
        raise SystemExit("give the reward as FILE.py:FUNCTION")
    spec = importlib.util.spec_from_file_location("reward_module", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {"batches_scored": client.jobs.serve_rewards(args.job_id, getattr(module, name))}


def _create(client: NexTron, args: argparse.Namespace) -> Any:
    draft = _draft(args)
    if not args.yes:
        estimate = client.jobs.estimate(**draft)
        _print({"estimate": estimate.model_dump(mode="json"), "created": False,
                "next": "show the cost to the owner; rerun with --yes to start the job"})
        sys.exit(3)
    wandb: Wandb | None = None
    if args.wandb_project:
        if not os.environ.get("WANDB_API_KEY"):
            raise SystemExit("--wandb-project needs WANDB_API_KEY in the environment")
        wandb = {"api_key": os.environ["WANDB_API_KEY"], "project": args.wandb_project}
        if args.wandb_run_name:
            wandb["run_name"] = args.wandb_run_name
    return client.jobs.create(**draft, name=args.name, tags=args.tag or None, wandb=wandb, idempotency_key=args.idempotency_key)


def _token_price(client: NexTron, model: str, method: str) -> str:
    """What a run of the model pays, as a line for a person: its four token prices."""
    prices = next((m.methods[method].token_prices for m in client.models() if m.id == model and method in m.methods), None)
    if not prices:
        return "billed by time"
    names = (("prefill", "input"), ("cached_prefill", "cached input"), ("sample", "output"), ("train", "trained"))
    shown = [f"{name} ${prices[kind] / 100:.2f}" for kind, name in names if kind != "train" or method != "inference"]
    return "per 1M tokens: " + ", ".join(shown)


def _hold(estimate: Any) -> dict[str, Any]:
    """What a run's start holds, for a person: the credits for max_hours, the balance, and whether it is enough."""
    return {"credits": estimate.credits, "balance": estimate.balance, "enough": estimate.enough}


def _rl_start(client: NexTron, args: argparse.Namespace) -> Any:
    if not args.yes:
        estimate = client.rl.estimate(model=args.model, max_hours=args.max_hours)
        if estimate.credits is None:   # nothing to hold: the model has no RL runs
            raise SystemExit(f"{args.model} has no Serverless RL; `nextron-cloud models` lists each model's methods")
        _print({"price": _token_price(client, args.model, "interactive"), "estimate": _hold(estimate), "created": False,
                "next": "show the cost to the owner; rerun with --yes to start the RL run"})
        sys.exit(3)
    return client.rl.start(model=args.model, max_hours=args.max_hours, max_context=args.max_context,
                           max_grad_norm=args.max_grad_norm, grad_clip=False if args.no_grad_clip else None,
                           idle_timeout=args.idle_timeout, images=args.images, video_fps=args.video_fps,
                           video_max_frames=args.video_max_frames, video_frame_tokens=args.video_frame_tokens,
                           image_tokens=args.image_tokens, from_job=args.from_job, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
                           lora_save=args.lora_save, train_attn=False if args.no_train_attn else None,
                           train_mlp=False if args.no_train_mlp else None, with_optimizer=args.with_optimizer,
                           name=args.name, tags=args.tag)


def _rl_wait(client: NexTron, args: argparse.Namespace) -> Any:
    """Progress goes to stderr about once a minute; the ready run to stdout."""
    started, shown = time.monotonic(), [0.0]

    def progress(run: Any) -> None:
        elapsed = time.monotonic() - started
        if elapsed - shown[0] >= 60:
            shown[0] = elapsed
            print(_safe(f"{run.state}, {elapsed:.0f} s (loading the model takes 6-12 minutes, about 20 for a two-node model)"), file=sys.stderr, flush=True)
    return client.rl.wait(args.run_id, timeout=args.timeout, on_poll=progress)


def _rl_env(client: NexTron, args: argparse.Namespace) -> None:
    """Shell lines for `eval`. The key is not printed: the line refers to NEXCLOUD_API_KEY (or NEXTRON_API_KEY)."""
    url = client.rl.env(args.run_id)["TINKER_BASE_URL"]
    key_var = "NEXCLOUD_API_KEY" if os.environ.get("NEXCLOUD_API_KEY") else "NEXTRON_API_KEY"
    print(f"export TINKER_BASE_URL={shlex.quote(url)}")
    print(f'export TINKER_API_KEY="tml-${key_var}"')


def _inference_start(client: NexTron, args: argparse.Namespace) -> Any:
    if not args.yes:
        estimate = client.inference.estimate(job_id=args.job, model=args.model, max_hours=args.max_hours)
        if estimate.credits is None:   # nothing to hold: the model has no inference runs
            served = args.model or f"the model of {args.job}"
            raise SystemExit(f"{served} has no inference; `nextron-cloud models` lists each model's methods")
        model = args.model or client._get(f"/v1/training/jobs/{args.job}")["model"]
        _print({"price": _token_price(client, model, "inference"), "estimate": _hold(estimate), "created": False,
                "next": "show the cost to the owner; rerun with --yes to start the inference run"})
        sys.exit(3)
    return client.inference.start(images=args.images, job_id=args.job, model=args.model, max_hours=args.max_hours,
                                  idle_timeout=args.idle_timeout, name=args.name, tags=args.tag)


def _inference_wait(client: NexTron, args: argparse.Namespace) -> Any:
    """Progress goes to stderr about once a minute; the ready run to stdout."""
    started, shown = time.monotonic(), [0.0]

    def progress(run: Any) -> None:
        elapsed = time.monotonic() - started
        if elapsed - shown[0] >= 60:
            shown[0] = elapsed
            waiting = {"capacity": "waiting for free GPUs", "your_runs": "waiting for one of your jobs or runs to end"}
            note = waiting.get(run.waiting_for, "loading the model takes 3 to 5 minutes")
            print(_safe(f"{run.state}, {elapsed:.0f} s ({note})"), file=sys.stderr, flush=True)
    return client.inference.wait(args.run_id, timeout=args.timeout, on_poll=progress)


def _secret(env: str, prompt: str) -> str:
    """A credential from the environment, else typed at a hidden prompt: never a flag, which shell history keeps."""
    value = os.environ.get(env)
    if value:
        return value
    if not sys.stdin.isatty():
        raise SystemExit(f"set {env}, or run in a terminal to be asked for it")
    value = getpass.getpass(f"{prompt} (not shown): ").strip()
    if not value:
        raise SystemExit(f"no {prompt.lower()} given")
    return value


def _export_checkpoint(client: NexTron, args: argparse.Namespace) -> Any:
    if args.huggingface and (args.prefix or args.region or args.endpoint_url):
        raise SystemExit("--prefix, --region and --endpoint-url go with --s3")
    if args.s3 and args.public:
        raise SystemExit("--public goes with --huggingface")
    if args.huggingface:
        token = _secret("HF_TOKEN", "Hugging Face write token")
        export = client.jobs.export_checkpoint_huggingface(args.job_id, args.huggingface, token=token, private=not args.public)
    else:
        if os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SESSION_TOKEN"):
            raise SystemExit("AWS_SESSION_TOKEN is set: these are temporary keys, and an export takes an access key pair "
                             "only. Unset AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY and AWS_SESSION_TOKEN to be asked for one")
        key_id = _secret("AWS_ACCESS_KEY_ID", "Access key ID")
        secret_key = _secret("AWS_SECRET_ACCESS_KEY", "Secret access key")
        export = client.jobs.export_checkpoint_s3(args.job_id, args.s3, access_key_id=key_id, secret_access_key=secret_key,
                                                  prefix=args.prefix, region=args.region, endpoint_url=args.endpoint_url)
    return _export_waited(client, args.job_id, export.id) if args.wait else export


def _export_waited(client: NexTron, job_id: str, export_id: str) -> Any:
    """Progress goes to stderr about once a minute; the finished export to stdout, exit code 1 if it failed."""
    started, shown = time.monotonic(), [0.0]

    def progress(export: Any) -> None:
        elapsed = time.monotonic() - started
        if elapsed - shown[0] >= 60:
            shown[0] = elapsed
            done = f" {100 * export.bytes_done // export.bytes_total}%" if export.bytes_total else ""
            print(_safe(f"{export.state}{done}, {elapsed:.0f} s"), file=sys.stderr, flush=True)
    export = client.jobs.wait_checkpoint_export(job_id, export_id, on_poll=progress)
    if export.state == "failed":
        _print(export)
        sys.exit(1)
    return export


def _guide_dir() -> Path:
    """The guide inside the installed package, or in the repository for a development install."""
    packaged = Path(__file__).parent / "guide"
    return packaged if packaged.exists() else Path(__file__).parents[2] / "skills" / "nextron-cloud"


def _guide_topics() -> str:
    return ", ".join(sorted(p.stem for p in (_guide_dir() / "references").glob("*.md")))


def _guide(args: argparse.Namespace) -> tuple[None, int]:
    root = _guide_dir()
    path = root / "SKILL.md" if not args.topic else root / "references" / f"{args.topic}.md"
    if not path.exists():
        raise SystemExit(f"no guide topic {args.topic!r}; topics: {_guide_topics()}")
    print(path.read_text(encoding="utf-8"))
    return None, 0


def _events(client: NexTron, args: argparse.Namespace) -> None:
    for event in client.jobs.events(args.job_id, after=args.after, follow=args.follow, until=args.until):
        print(_safe(json.dumps(event.model_dump(mode="json"), ensure_ascii=False)), flush=True)


def _logs(client: NexTron, args: argparse.Namespace) -> None:
    for line in client.jobs.logs(args.job_id, follow=args.follow):
        print(_safe(line.line), flush=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nexcloud", description="NexCloud from the shell. Reads NEXCLOUD_API_KEY (or NEXTRON_API_KEY).")
    groups = parser.add_subparsers(dest="group", required=True)

    cmd = groups.add_parser("guide", help="how to run experiments: read this first (no key needed)")
    cmd.add_argument("topic", nargs="?", help=_guide_topics())
    cmd.set_defaults(run=None, local=_guide)
    groups.add_parser("me", help="account, balance (US cents), price list").set_defaults(run=lambda c, a: c.me())
    groups.add_parser("models", help="models a job can train, live").set_defaults(run=lambda c, a: c.models())
    groups.add_parser("layouts", help="GPU setups").set_defaults(run=lambda c, a: c.layouts())

    datasets = groups.add_parser("datasets", help="upload, import, check and list training data").add_subparsers(dest="cmd", required=True)
    cmd = datasets.add_parser("list", help="your datasets and the sample datasets every account can use")
    cmd.add_argument("--sample", action="store_true", help="only the sample datasets")
    cmd.add_argument("--table", action="store_true", help="tab-separated: samples, tokens, longest sample")
    cmd.add_argument("--model", help="with --table: tokens and longest sample for this model, and how many samples are "
                     "over its max_seq_len (they would be truncated)")
    cmd.set_defaults(run=_datasets_list)
    cmd = datasets.add_parser("get")
    cmd.add_argument("dataset_id")
    cmd.set_defaults(run=lambda c, a: c.datasets.get(a.dataset_id))
    cmd = datasets.add_parser("check", help="the server's format check, locally; no key needed")
    cmd.add_argument("path")
    cmd.set_defaults(run=None, local=lambda a: _checked(check_file(a.path)))
    cmd = datasets.add_parser("prepare", help="convert a .jsonl/.json/.csv file to train.jsonl and val.jsonl; no key needed")
    cmd.add_argument("path")
    cmd.add_argument("--out-dir", default=".")
    cmd.add_argument("--val-fraction", type=float, default=0.1)
    cmd.add_argument("--seed", type=int, default=0)
    cmd.add_argument("--prompt-column", action="append", help="the user message's column (with --response-column); "
                     "repeat to join several, e.g. instruction and context")
    cmd.add_argument("--response-column", help="the assistant message's column")
    cmd.add_argument("--answer-column", help="instead of --response-column: the answer's column, for RL (grpo) samples")
    cmd.add_argument("--system", help="a system message for every sample")
    cmd.set_defaults(run=None, local=lambda a: (prepare_file(
        a.path, a.out_dir, val_fraction=a.val_fraction, seed=a.seed, prompt_column=a.prompt_column,
        response_column=a.response_column, answer_column=a.answer_column, system=a.system), 0))
    cmd = datasets.add_parser("upload", help="check, upload and wait for the server's check")
    cmd.add_argument("path")
    cmd.add_argument("--name")
    cmd.set_defaults(run=lambda c, a: _dataset_checked(c, c.datasets.upload(a.path, name=a.name).id))
    cmd = datasets.add_parser("splits", help="a Hugging Face dataset's configs and splits")
    cmd.add_argument("url")
    cmd.set_defaults(run=lambda c, a: c.datasets.huggingface_splits(a.url))
    cmd = datasets.add_parser("import", help="import a Hugging Face split and wait for its check")
    cmd.add_argument("url")
    cmd.add_argument("--config", default="default")
    cmd.add_argument("--split", default="train")
    cmd.add_argument("--name")
    cmd.set_defaults(run=lambda c, a: _dataset_checked(
        c, c.datasets.import_huggingface(a.url, config=a.config, split=a.split, name=a.name).id))
    cmd = datasets.add_parser("download-url")
    cmd.add_argument("dataset_id")
    cmd.set_defaults(run=lambda c, a: {"url": c.datasets.download_url(a.dataset_id)})
    cmd = datasets.add_parser("delete")
    cmd.add_argument("dataset_id")
    cmd.set_defaults(run=lambda c, a: c.datasets.delete(a.dataset_id))

    uploads = groups.add_parser("checkpoints", help="upload model weights to start jobs from").add_subparsers(dest="cmd", required=True)
    cmd = uploads.add_parser("upload", help="send a directory's .safetensors files; --param from_job=<its id> starts a job from them")
    cmd.add_argument("directory")
    cmd.add_argument("--model", required=True, help="the model the weights are of (same tensor names and shapes)")
    cmd.add_argument("--name")
    cmd.set_defaults(run=lambda c, a: c.checkpoints.upload(a.directory, model=a.model, name=a.name))
    uploads.add_parser("list").set_defaults(run=lambda c, a: c.checkpoints.list())
    cmd = uploads.add_parser("delete")
    cmd.add_argument("checkpoint_id")
    cmd.set_defaults(run=lambda c, a: c.checkpoints.delete(a.checkpoint_id))

    jobs = groups.add_parser("jobs", help="estimate, start and watch training jobs").add_subparsers(dest="cmd", required=True)
    for name in ("estimate", "create"):
        cmd = jobs.add_parser(name, help="cost of a job" if name == "estimate" else "estimate, then start with --yes")
        cmd.add_argument("--model", required=True)
        cmd.add_argument("--dataset", required=True, help="dataset id")
        cmd.add_argument("--layout", default="auto")
        cmd.add_argument("--param", action="append", default=[], metavar="KEY=VALUE", help="a training param; repeat")
        if name == "estimate":
            cmd.set_defaults(run=lambda c, a: c.jobs.estimate(**_draft(a)))
            continue
        cmd.add_argument("--yes", action="store_true", help="start the job; without it only the estimate is printed")
        cmd.add_argument("--name", help="your label for the job")
        cmd.add_argument("--tag", action="append", help="a tag to group jobs by; repeat")
        cmd.add_argument("--idempotency-key", help="the same key starts no second job (unless the first failed)")
        cmd.add_argument("--wandb-project", help="log to this W&B project; the key comes from WANDB_API_KEY")
        cmd.add_argument("--wandb-run-name")
        cmd.set_defaults(run=_create)
    cmd = jobs.add_parser("list")
    cmd.add_argument("--tag")
    cmd.set_defaults(run=lambda c, a: c.jobs.list(tag=a.tag))
    for name, run in (("get", lambda c, a: c.jobs.get(a.job_id)), ("wait", lambda c, a: c.jobs.wait(a.job_id)),
                      ("wait-checkpoint", lambda c, a: c.jobs.wait_checkpoint(a.job_id)),
                      ("progress", lambda c, a: c.jobs.progress(a.job_id)), ("billing", lambda c, a: c.jobs.billing(a.job_id)),
                      ("metrics", lambda c, a: c.jobs.metrics(a.job_id)), ("cancel", lambda c, a: c.jobs.cancel(a.job_id)),
                      ("resume", lambda c, a: c.jobs.resume(a.job_id)),
                      ("checkpoint", lambda c, a: c.jobs.checkpoint(a.job_id))):
        cmd = jobs.add_parser(name)
        cmd.add_argument("job_id")
        cmd.set_defaults(run=run)
    cmd = jobs.add_parser("events", help="the job's events as JSON lines")
    cmd.add_argument("job_id")
    cmd.add_argument("--after", type=int, default=0, help="the last seq already read")
    cmd.add_argument("--follow", action="store_true", help="keep reading until training is over")
    cmd.add_argument("--until", choices=["training", "checkpoint"], default="training")
    cmd.set_defaults(run=_events)
    cmd = jobs.add_parser("serve-rewards", help="score a remote-reward GRPO job's completions with your function until it ends")
    cmd.add_argument("job_id")
    cmd.add_argument("reward", metavar="FILE.py:FUNCTION", help="reward(item) -> float; item has messages, completion, row, "
                     "answer, metadata")
    cmd.set_defaults(run=_serve_rewards)
    cmd = jobs.add_parser("logs")
    cmd.add_argument("job_id")
    cmd.add_argument("--follow", action="store_true", help="keep reading until the job ends")
    cmd.set_defaults(run=_logs)
    cmd = jobs.add_parser("download", help="download the checkpoint and check every file's sha256")
    cmd.add_argument("job_id")
    cmd.add_argument("dest")
    cmd.add_argument("--include", action="append", metavar="GLOB", help="only files matching this pattern; repeat")
    cmd.set_defaults(run=lambda c, a: {"path": str(c.jobs.download_checkpoint(a.job_id, a.dest, include=a.include))})
    cmd = jobs.add_parser("export", help="save the job record as a zip")
    cmd.add_argument("job_id")
    cmd.add_argument("dest")
    cmd.set_defaults(run=lambda c, a: {"path": str(c.jobs.export(a.job_id, a.dest))})
    cmd = jobs.add_parser("export-checkpoint", help="copy the checkpoint to your Hugging Face repo or S3 bucket; the token "
                          "comes from HF_TOKEN, the keys from AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY, else a hidden prompt")
    cmd.add_argument("job_id")
    target = cmd.add_mutually_exclusive_group(required=True)
    target.add_argument("--huggingface", metavar="OWNER/NAME", help="the repo; made if it does not exist")
    target.add_argument("--s3", metavar="BUCKET")
    cmd.add_argument("--public", action="store_true", help="with --huggingface: a repo it makes is public (default private)")
    cmd.add_argument("--prefix", default="", help="with --s3: the key prefix the files go under")
    cmd.add_argument("--region", help="with --s3: the bucket's region (default us-east-1)")
    cmd.add_argument("--endpoint-url", help="with --s3: an S3-compatible store's https endpoint")
    cmd.add_argument("--wait", action="store_true", help="return once the copy is done or failed: progress on stderr")
    cmd.set_defaults(run=_export_checkpoint)
    cmd = jobs.add_parser("checkpoint-exports", help="the copies of the checkpoint to Hugging Face or S3, with their state")
    cmd.add_argument("job_id")
    cmd.set_defaults(run=lambda c, a: c.jobs.checkpoint_exports(a.job_id))
    cmd = jobs.add_parser("wait-checkpoint-export", help="until the copy is done or failed: progress on stderr, then the export")
    cmd.add_argument("job_id")
    cmd.add_argument("export_id")
    cmd.set_defaults(run=lambda c, a: _export_waited(c, a.job_id, a.export_id))

    rl = groups.add_parser("rl", help="Serverless RL: your own loop samples and trains on NexCloud's GPUs").add_subparsers(dest="cmd", required=True)
    cmd = rl.add_parser("start", help="price for --max-hours, then start with --yes")
    cmd.add_argument("--model", required=True)
    cmd.add_argument("--max-hours", type=_positive(float), required=True, help="the run stops itself after this long")
    cmd.add_argument("--max-context", type=_positive(int), help="tokens: a prompt with its reply, and a training sequence (default 65536, or 16384 with --images; at most the model's interactive max_seq_len in `models`)")
    cmd.add_argument("--max-grad-norm", type=_positive(float), help="gradient clipping for every step (default 1.0)")
    cmd.add_argument("--no-grad-clip", action="store_true", help="no gradient clipping: a step is about 2 s shorter")
    cmd.add_argument("--idle-timeout", type=_positive(int), help="seconds without a sample or a step before it stops (default 1800)")
    cmd.add_argument("--from-job", help="start from the model this finished training job or RL run saved, from <RL run>/<name> (what a run "
                                        "saved under a name), or from an uploaded checkpoint, not the base model")
    cmd.add_argument("--lora-rank", type=_positive(int), help="train LoRA adapters of this rank instead of all weights")
    cmd.add_argument("--lora-alpha", type=_positive(int), help="with --lora-rank: LoRA's alpha (default 64)")
    cmd.add_argument("--lora-save", choices=("adapter", "merged"), help="with --lora-rank: save the adapters alone or folded into the model (default: the model's lora_save in `models`)")
    cmd.add_argument("--no-train-attn", action="store_true", help="with --lora-rank: no adapters on the attention layers")
    cmd.add_argument("--no-train-mlp", action="store_true", help="with --lora-rank: no adapters on the MLP layers")
    cmd.add_argument("--with-optimizer", action="store_true",
                     help="with --lora-rank and --from-job <run>/<name> (a save of the same adapters): the save's optimizer state too")
    cmd.add_argument("--images", action="store_true", help="prompts may hold images and videos (models whose input lists them)")
    cmd.add_argument("--video-fps", type=_positive(float), help="video frames sampled a second (Qwen: 1, 2, 4, 8, 16; default 4)")
    cmd.add_argument("--video-max-frames", type=_positive(int), help="frames a video at most (default 40 on Qwen, 32 on Gemma)")
    cmd.add_argument("--video-frame-tokens", type=_positive(int), help="tokens a frame (Qwen: 256, 512, 900; default 512)")
    cmd.add_argument("--image-tokens", type=_positive(int), help="tokens an image at most (Qwen: 512, 1024, 2048; default 512)")
    cmd.add_argument("--name", help="your label for the run")
    cmd.add_argument("--tag", action="append", help="a tag; repeat")
    cmd.add_argument("--yes", action="store_true", help="start the run; without it only the price is printed")
    cmd.set_defaults(run=_rl_start)
    rl.add_parser("list").set_defaults(run=lambda c, a: c.rl.list())
    cmd = rl.add_parser("metrics", help="the record of every training call: rewards, time split, row fill")
    cmd.add_argument("run_id")
    cmd.set_defaults(run=lambda c, a: c.rl.metrics(a.run_id))
    cmd = rl.add_parser("rollouts", help="what the model wrote in a training call: its best and worst group, with rewards")
    cmd.add_argument("run_id")
    cmd.add_argument("--step", type=int, help="the training call; the latest without")
    cmd.set_defaults(run=lambda c, a: c.rl.rollouts(a.run_id, step=a.step))
    cmd = rl.add_parser("saves", help="what a run saved under a name while it ran; without a run, every save you still keep")
    cmd.add_argument("run_id", nargs="?")
    cmd.set_defaults(run=lambda c, a: c.rl.saves(a.run_id))
    cmd = rl.add_parser("download-save", help="download a save (the model is in model/), checking every file")
    cmd.add_argument("run_id")
    cmd.add_argument("name")
    cmd.add_argument("dest")
    cmd.set_defaults(run=lambda c, a: str(c.rl.download_save(a.run_id, a.name, a.dest)))
    cmd = rl.add_parser("keep-save", help="how long a save is kept from now")
    cmd.add_argument("run_id")
    cmd.add_argument("name")
    cmd.add_argument("--ttl-seconds", type=int, help="without it: as long as a save can be kept (30 days after it was stored)")
    cmd.set_defaults(run=lambda c, a: c.rl.keep_save(a.run_id, a.name, ttl_seconds=a.ttl_seconds))
    cmd = rl.add_parser("delete-save", help="delete a save for good")
    cmd.add_argument("run_id")
    cmd.add_argument("name")
    cmd.set_defaults(run=lambda c, a: c.rl.delete_save(a.run_id, a.name))
    cmd = rl.add_parser("wait", help="until the model is loaded (6-12 minutes): progress on stderr, then the run")
    cmd.add_argument("run_id")
    cmd.add_argument("--timeout", type=float, help="give up after this many seconds (the run goes on)")
    cmd.set_defaults(run=_rl_wait)
    cmd = rl.add_parser("stop", help="stop the run; the model is saved if it trained")
    cmd.add_argument("run_id")
    cmd.add_argument("--wait", action="store_true", help="return once it is closed and the GPUs are released (about a minute)")
    cmd.set_defaults(run=lambda c, a: c.rl.stop(a.run_id, wait=a.wait))
    for name, run, text in (("get", lambda c, a: c.rl.get(a.run_id), None),
                            ("env", _rl_env, 'TINKER_BASE_URL and TINKER_API_KEY for the tinker SDK: eval "$(... env ID)"')):
        cmd = rl.add_parser(name, help=text)
        cmd.add_argument("run_id")
        cmd.set_defaults(run=run)

    inference = groups.add_parser("inference", help="serve a trained job's model, or a base model, on NexCloud's GPUs and call it").add_subparsers(dest="cmd", required=True)
    cmd = inference.add_parser("start", help="price for --max-hours, then start with --yes")
    served = cmd.add_mutually_exclusive_group(required=True)
    served.add_argument("--job", help="a training job or RL run that succeeded in the last 7 days, or <RL run>/<name>: what a run saved under a name")
    served.add_argument("--model", help="a base model, with no training job (`nextron-cloud models`: those with inference)")
    cmd.add_argument("--max-hours", type=_positive(float), required=True, help="the run stops itself after this long")
    cmd.add_argument("--idle-timeout", type=_positive(int), help="seconds without a request before it stops (default 1800)")
    cmd.add_argument("--name", help="your label for the run")
    cmd.add_argument("--tag", action="append", help="a tag; repeat")
    cmd.add_argument("--yes", action="store_true", help="start the run; without it only the price is printed")
    cmd.add_argument("--images", action="store_true", help="allow uploaded media in prompts")
    cmd.set_defaults(run=_inference_start)
    inference.add_parser("list").set_defaults(run=lambda c, a: c.inference.list())
    cmd = inference.add_parser("wait", help="until the model is loaded, 3 to 5 minutes: progress on stderr, then the run")
    cmd.add_argument("run_id")
    cmd.add_argument("--timeout", type=float, help="give up after this many seconds (the run goes on)")
    cmd.set_defaults(run=_inference_wait)
    cmd = inference.add_parser("stop", help="stop the run")
    cmd.add_argument("run_id")
    cmd.add_argument("--wait", action="store_true", help="return once it is closed")
    cmd.set_defaults(run=lambda c, a: c.inference.stop(a.run_id, wait=a.wait))
    for name, run, text in (("get", lambda c, a: c.inference.get(a.run_id), None),
                            ("url", lambda c, a: {"openai_base_url": c.inference.openai_base_url(a.run_id)},
                             "the base URL for an OpenAI client; its api_key is your NexCloud key")):
        cmd = inference.add_parser(name, help=text)
        cmd.add_argument("run_id")
        cmd.set_defaults(run=run)

    support = groups.add_parser("support", help="ask NexCloud for help: open a request, read and answer its thread").add_subparsers(dest="cmd", required=True)
    cmd = support.add_parser("open", help="open a request; the reply comes in its thread and by email")
    cmd.add_argument("--subject", required=True)
    cmd.add_argument("--body", required=True, help="what happened, and what you expected")
    cmd.add_argument("--run", help="the job, Serverless RL or inference run it is about")
    cmd.set_defaults(run=lambda c, a: c.support.create(subject=a.subject, body=a.body, run_id=a.run))
    support.add_parser("list").set_defaults(run=lambda c, a: c.support.list())
    cmd = support.add_parser("get", help="a request with its thread")
    cmd.add_argument("ticket_id")
    cmd.set_defaults(run=lambda c, a: c.support.get(a.ticket_id))
    cmd = support.add_parser("reply")
    cmd.add_argument("ticket_id")
    cmd.add_argument("--body", required=True)
    cmd.set_defaults(run=lambda c, a: c.support.reply(a.ticket_id, a.body))
    cmd = support.add_parser("close")
    cmd.add_argument("ticket_id")
    cmd.set_defaults(run=lambda c, a: c.support.close(a.ticket_id))

    cmd = groups.add_parser("sweep", help="one job per combination of --grid values; estimates, then starts with --yes")
    cmd.add_argument("--name", required=True, help="the sweep's name; its jobs are tagged sweep:<name>")
    cmd.add_argument("--model", required=True)
    cmd.add_argument("--dataset", required=True, help="dataset id")
    cmd.add_argument("--layout", default="auto")
    cmd.add_argument("--param", action="append", default=[], metavar="KEY=VALUE", help="a param every job gets; repeat")
    cmd.add_argument("--grid", action="append", required=True, metavar="KEY=V1,V2", help="values to sweep; repeat")
    cmd.add_argument("--yes", action="store_true", help="start the jobs; without it only the estimates are printed")
    cmd.set_defaults(run=_sweep)
    cmd = groups.add_parser("report", help="compare jobs: settings, losses, tokens, time")
    cmd.add_argument("job_id", nargs="*")
    cmd.add_argument("--tag", help="every job with this tag, e.g. sweep:<name>")
    cmd.add_argument("--table", action="store_true", help="tab-separated text instead of JSON")
    cmd.set_defaults(run=_report)
    return parser


def _checked(result: Any) -> tuple[dict[str, Any], int]:
    return {"ok": result.ok, "kind": result.kind, "samples": result.samples, "chars": result.chars, "errors": result.errors}, 0 if result.ok else 1


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    try:
        if args.run is None:
            result, code = args.local(args)
        else:
            with NexTron() as client:
                result, code = args.run(client, args), 0
    except APIError as error:
        _print({"error": error.code, "status": error.status_code, "message": error.message})
        sys.exit(1)
    except (NexTronError, OSError, ValueError) as error:   # OSError, ValueError: a local file is missing or cannot be read
        _print({"error": str(error)})
        sys.exit(1)
    except httpx.HTTPError as error:   # the network failed; its text can hold a URL, so only its kind is printed
        _print({"error": f"network error ({type(error).__name__}); run again"})
        sys.exit(1)
    if result is not None:
        _print(result)
    if code:
        sys.exit(code)


if __name__ == "__main__":
    main()
