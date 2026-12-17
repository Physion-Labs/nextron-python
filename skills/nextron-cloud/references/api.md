# SDK and CLI reference

```python
from nextron_cloud import NexTron, APIError, check_file, to_messages, write_jsonl
client = NexTron(api_key=None, base_url=None, org=None, timeout=60.0, max_retries=3)
```

`api_key` defaults to `NEXTRON_API_KEY`, `base_url` to `NEXTRON_BASE_URL` or https://nexcloud.physionlabs.ai. `org`
picks an organisation when a login belongs to several (keys belong to one). Use `with NexTron() as client:` to close
connections. Reads, job creation and cancel are retried on connection errors and 429/502/503/504; other errors raise
`APIError` (`status_code`, `code`, `message`, `body`). A failed transfer to or from storage raises `StorageError`
(`status_code`; the message leaves out the signed URL). Responses are pydantic models; unknown fields are kept.

## Account

| call | returns |
|---|---|
| `client.me()` | `org` (`id`, `name`, `role`, `credits`: the balance in US cents), `orgs` (every organisation of the login; no balance), `billing` (`prices`: `{model: {method: cents_per_million_tokens}}`, possibly including retired models; `checkout`, `min_cents`, `max_cents`: website top-ups) |
| `client.models()` | `list[ModelInfo]`, live: `id`, `name`, `input` (`text`, and `image` / `video` on the models that take them), `tools` (trains on tool calls), `methods` (`max_seq_len`, `layouts`, `price_per_mtok`, `learning_rate`, `defaults`, `max_tokens_per_gpu`), `layouts` (`gpus`, `tokens_per_s_per_gpu`, `available`, `queued`), `batch_size`, `validation_set`, `long_context` (`samples_over`, `methods`, `layouts`, `batch_size`, `max_tokens_per_gpu`, `validation_set`, or None) |
| `client.layouts()` | every GPU setup: `id`, `name`, `nodes`, `gpus`, `models`, `tokens_per_s` (per GPU, per model), `available`, `queued`, `coming_soon`. Prefer `models()`, which gives the same per model and method |

## Datasets

| call | does |
|---|---|
| `datasets.upload(path, name=None, check=True)` | local format check, upload, server check queued; returns `Dataset` in `checking` |
| `datasets.import_huggingface(url, config="default", split="train", name=None, hf_token=None)` | import one split; `importing` then `checking` |
| `datasets.huggingface_splits(url, hf_token=None)` | `[{"config", "split", "rows", "bytes"}]` |
| `datasets.wait(id, timeout=3600, poll_interval=5)` | until `ready` or `invalid` |
| `datasets.get(id)`, `datasets.list()` | `Dataset`: `id`, `name`, `state`, `samples`, `est_tokens`, `too_long`, `tokens`, `estimated`, `errors`, `sample`, `validation`, `source`, `kind` (`chat`, `rl` for prompts with answers, or `preference` for DPO pairs), `images` / `videos` (file counts; None for text), `tools` (samples with tool calls), `converted_from` (see data.md) |
| `datasets.upload_images(paths, name="images", timeout=3600)` | image and MP4 files as one checked dataset for an inference or RL run's prompts (`live.add_images(paths, dataset_id=...)`); returns when ready |
| `datasets.download_url(id)` | a one-hour link to the file as training reads it |
| `datasets.delete(id)` | refused (409) while an unfinished job uses it |

## Jobs

| call | does |
|---|---|
| `jobs.estimate(model, dataset_id, layout="auto", params=None)` | `Estimate`: `tokens`, `price_per_mtok`, `credits` (held, US cents), `balance`, `enough`, `metered`, `params`, `steps`, `truncated_samples`, `warnings`, `video` (the video settings, for a dataset with videos); raises `APIError` 422 when the job would be refused |
| `jobs.progress(id)` | `Progress`: `phase`, `jobs_ahead`, `training`, `checkpoint`, `timeline`, `last_activity`, `idle_seconds` (monitoring.md) |
| `jobs.events(id, after=0, follow=False, until="training")` | iterator of `Event` (`seq`, `ts`, `type`, `data`) |
| `jobs.billing(id)` | `Billing`: `billing` (`held`/`settled`/`released`/`not_metered`), `held_credits`, `charged_credits`, `settled_at`; a training job has `price_per_mtok` and `tokens_charged`; an RFT job, an RL run or an inference run (pass its `rl_...` / `inf_...` id) has `token_prices` and `usage_charged`, its tokens by kind |
| `jobs.create(model, dataset_id, layout="auto", params=None, name=None, tags=None, wandb=None, idempotency_key=None)` | `Job` in `queued`; same key → same job (a failed job's key starts a new one). Tags: up to 20, each up to 64 of `A-Z a-z 0-9 _ . : = / + -` |
| `jobs.get(id)`, `jobs.list(tag=None)` (the whole organisation's, newest first) | `Job`: `id`, `name`, `tags`, `state`, `model`, `layout`, `dataset_id`, `params`, `metrics`, `checkpoint`, `error`, `done`, `checkpoint_ready`; `get` adds `timeline`, `notices`, `tokens_trained`, `config` |
| `jobs.wait(id, timeout=None, poll_interval=30)` | until training is over (`succeeded`, `failed`, `cancelled`); a failed job is returned, not raised |
| `jobs.wait_checkpoint(id, timeout=None, poll_interval=60)` | until a succeeded job's checkpoint is uploaded; `NexTronError` if the job ended without one (also an RL run that trained no step) |
| `jobs.logs(id, follow=False, poll_interval=10)` | iterator of `LogLine` (`seq`, `ts`, `line`) |
| `jobs.rollouts(id)`, `jobs.score(id, batch_id, scores)` | remote-reward GRPO: `RolloutBatch` (`id`, `prompts`: row → prompt messages, `items`: completion, row, answer, metadata) waiting for scores; send one score per item (rl.md) |
| `jobs.serve_rewards(id, reward)` | score every batch with `reward(item) -> float` until training is over; returns the batches scored |
| `jobs.metrics(id)` | `list[MetricPoint]`: `step`, `total_steps`, `loss`, `val_loss`, `lr`, `step_time_s`, `tokens_per_s_per_gpu`, `tokens_per_s_total`, `ts`, and `samples`, `real_tokens`, `trained_tokens`, `padding_tokens` (see monitoring.md); GRPO adds `reward_mean`, `zero_variance_fraction`, `completion_length_mean`, `generation_s`, `round_time_s` (rl.md) |
| `jobs.cancel(id)` | queued: cancelled now; running: stops soon, no checkpoint |
| `jobs.resume(id)` | a new `Job` that goes on from the failed job's `resumable_step` with the same request |
| `jobs.checkpoint(id)` | `Checkpoint`: `step`, `bytes`, `expires`, `files` (`name`, `bytes`, `sha256`, `url`) |
| `checkpoints.upload(directory, model, name=None)` | sends the directory's `.safetensors` files (plus `adapter_config.json` for a PEFT LoRA adapter); returns an `UploadedCheckpoint` in `ready` whose `id` is a `from_job`; `NexTronError` with the server's reasons when validation fails |
| `checkpoints.list()`, `checkpoints.get(id)`, `checkpoints.delete(id)` | uploaded checkpoints: `state`, `bytes`, `expires` (30 days after upload) |
| `jobs.download_checkpoint(id, dest, include=None)` | downloads into `dest` (only files matching the `include` globs), resumes partial files, checks each sha256; 409 while uploading |
| `jobs.export(id, dest)` | the job record as a zip |
| `jobs.export_checkpoint_huggingface(id, repo, token=, private=True)` | starts copying the checkpoint to a Hugging Face repo (made if missing): `CheckpointExport` (`id`, `state` `queued`/`copying`/`done`/`failed`, `target`, `bytes_done`, `bytes_total`, `files`, `error`, `done`); the token is never returned (checkpoints.md) |
| `jobs.export_checkpoint_s3(id, bucket, access_key_id=, secret_access_key=, prefix="", region=None, endpoint_url=None)` | the same to an S3 bucket or S3-compatible store |
| `jobs.checkpoint_exports(id)`, `jobs.wait_checkpoint_export(id, export_id, timeout=None, poll_interval=30, on_poll=None)` | every copy of the checkpoint, oldest first; until one is `done` or `failed` (returned, not raised) |
| `jobs.manifest(id)`, `jobs.trace(id)`, `jobs.telemetry(id)` | sha256 manifest (bytes), per-rank Chrome trace (bytes), GPU/host utilisation (dict) |

## Data helpers

| call | does |
|---|---|
| `to_messages(sample)` | one sample in any accepted format → `[{"role", "content"}]`; `ValueError` says why not |
| `write_jsonl(samples, path)` | write samples as `messages` JSONL (a sample with images or videos as it is); returns the count; raises on the first bad one |
| `check_file(path)` | `CheckResult(samples, chars, errors, kind, images, videos)`, `.ok`: the server's format check, locally |
| `data.read_rows(path)` | rows of a `.jsonl`, `.json` or `.csv` file |
| `data.prepare_file(path, out_dir=".", val_fraction=0.1, seed=0, prompt_column=None, response_column=None, answer_column=None, system=None)` (`prompt_column`: a name or a list joined by blank lines, given with `response_column` or, for RL samples, `answer_column`) | writes `train.jsonl` / `val.jsonl`; returns their paths and counts, `skipped`, `errors` |

## Experiments

| call | does |
|---|---|
| `experiments.sweep(client, name, model, dataset_id, axes, params=None, layout="auto", start=False)` | one job per combination of `axes` (`{"learning_rate": [...], ...}`): estimates, or with `start` creates them named `<name> key=value` and tagged `sweep:<name>`; repeat-safe |
| `experiments.report(client, tag=None, job_ids=None)` | per job: settings, `steps`, `loss`, `val_loss`, `best_val_loss`, `best_val_step`, `tokens_trained`, `charged_credits`, `training_minutes`, `checkpoint_ready`, `error` |
| `experiments.grid(axes)`, `experiments.sweep_tag(name)` | the combinations; the sweep's tag |

## Serverless RL

| call | does |
|---|---|
| `rl.estimate(model, max_hours)` | `RLEstimate`: `credits` (held for `max_hours`; the run pays for its tokens and the rest is returned), `balance`, `enough`, `token_prices`; US cents |
| `rl.start(model, max_hours, max_context=None, max_grad_norm=None, grad_clip=None, idle_timeout=None, images=False, video_fps=None, video_max_frames=None, video_frame_tokens=None, image_tokens=None, from_job=None, name=None, tags=None)` | `RLRun` in `queued`; 422 for a model without Serverless RL. Image and video settings: media.md |
| `rl.connect(id, log_dir=None, log_groups=4, media_root=None)` | `LiveRun` on a ready run (context manager; keeps the run alive while open). `log_dir`: `metrics.jsonl` and `rollouts.jsonl` (the first `log_groups` groups of every step) are written there. `media_root`: image and video paths in prompts are relative to it and must be inside it (default: the working directory); `add_images` takes any path |
| `live.sample(prompts, n=1, max_tokens=None, temperature=1.0, top_p=1.0, top_k=-1, stop=None, timeout=None)` | `SampleBatch`: `batch[i][j]` is a `Sample` (`id`, `text`, `finish_reason`, `tokens`); `generate_seconds`, `seconds`. `prompts` is a list, also for one prompt; a prompt is a string, a list of messages, or `{"messages", "tools"}` / `{"tokens"}`. `n` above 1 needs a `temperature` above 0 |
| `live.add_images(images, timeout=1800, dataset_id=None)` | sends the image files (paths or `data:` URIs) and MP4 video files (paths ending in `.mp4`) the run lacks and waits until it has them; a run started with `images=True`. With `dataset_id` (from `datasets.upload_images`) the run takes that dataset's files, no upload |
| `live.train(batch, rewards, learning_rate=..., advantage="centered", loss="importance_sampling", clip_low=None, clip_high=None, substeps=1, beta1=None, beta2=None, eps=None, weight_decay=None, timeout=None)` | one training call; `rewards` has the batch's shape. Or `episodes=[Episode(samples, reward, group=None)]` for conversations. `TrainStep`, the step's record: `step`, `reward_mean`, `reward_std`, `groups`, `zero_variance_fraction`, `all_best_fraction`, `all_worst_fraction`, `replies`, `completion_length_mean`, `truncated_fraction`, `kl_sample_train`, `step_s`, `generation_s`, `train_s`, `client_s`, `session_s`, `tokens`, `tokens_per_s_per_gpu`, `rows`, `row_tokens`, `row_fill`, `seconds` |
| `live.info()`, `live.finish()`, `live.close()` | the model, context and `round`; save the model and stop the run; stop the keep-alive only |
| `rl.rollouts(id, step=None)` | `RLRollouts`: a few rollouts of a training call (the latest without `step`): `steps`, `step`, `groups` (the best and the worst group: `reward_mean`, `episodes` with `reward`, `advantage`, `turns` of `prompt` / `reply` / `truncated`); CLI `rl rollouts ID [--step N]` |
| `rl.metrics(id)` | `list[RLStep]`: the record of every training call (`TrainStep`'s fields and `ts`), also after the run stopped; CLI `rl metrics ID` |
| `rl.get(id)`, `rl.list()` | `RLRun`: `id`, `state` (`queued`, `starting`, `ready`, `closing`, `closed`, `failed`), `model`, `params`, `ready`, `token_prices`, `usage` (its tokens so far by kind), `close_requested`, `checkpoint`, `error`, `done` |
| `rl.wait(id, timeout=None, poll_interval=15, on_poll=None)` | until `ready`; `NexTronError` if it ended instead |
| `rl.env(id)` | `{"TINKER_BASE_URL", "TINKER_API_KEY"}` for the `tinker` SDK; the second holds your key |
| `rl.stop(id, wait=False)` | the run stops (state `closing`); `wait=True` returns at `closed`. The model is saved if it trained a step (then `jobs.wait_checkpoint(id)`, `jobs.download_checkpoint(id, dest)`) |

## Inference

| Call | Returns |
|---|---|
| `chat.completions.create(messages, model=None, job_id=None, stream=False, max_hours=1, idle_timeout=120, startup_timeout=600, extra_body=None, **options)` | Keyword arguments only. Alias `inference.serverless`. Give one of `model` and `job_id`. Returns a `ChatCompletion` or, with `stream=True`, an iterator of `ChatCompletionChunk`. Starts a billable run on demand. When the run advertises `queue_chat`, the client can send its prompt during startup. The client reuses it until expiry or close (inference.md). |
| `inference.estimate(job_id=None, model=None, max_hours)` | `RLEstimate`: as `rl.estimate` |
| `inference.start(job_id=None, model=None, max_hours, idle_timeout=None, name=None, tags=None, images=False, serverless=False)` | With `serverless=True`, request faster startup for short chats where available. This can reduce throughput for long prompts. Returns an `InferenceRun` in `queued`, serving the model of `job_id` or the base model `model` (one of the two); `images=True` lets prompts hold images and videos (inference.md) (the fields of `RLRun`; `params.job_id` for a job's model); 422 for a job that did not succeed or a model without inference, 410 for a job that finished more than 7 days ago |
| `inference.get(id)`, `inference.list()`, `inference.wait(id, timeout=None, poll_interval=0.5, on_poll=None)`, `inference.stop(id, wait=False)` | as for RL runs |
| `inference.connect(id, media_root=None)` | `LiveRun` with `sample` and `add_images` (`train` raises `NexTronError`); `media_root` as in `rl.connect` |
| `inference.openai_base_url(id)` | the base URL for an OpenAI client; `api_key` is your NexCloud key |

## Support

| Call | Returns |
|---|---|
| `support.create(subject, body, run_id=None)` | `SupportTicket` (`status` `open`) with its first message; at most 10 a day per organisation (429) |
| `support.list()`, `support.get(id)` | requests, latest activity first; `get` includes `messages` (`sender` `customer` or `nexcloud`, `author`, `body`, `at`) |
| `support.reply(id, body)`, `support.close(id)` | write in the thread (a closed request opens again); close it |

Replies come in the thread and by email to the person who made the API key. CLI: `nextron-cloud support open
--subject ... --body ... [--run <id>]`, `support list`, `support get <id>`, `support reply <id> --body ...`, `support close <id>`.

## CLI

`nextron-cloud` prints JSON and exits 0 on success, 1 on an error (`{"error", "status", "message"}`; `{"error"}` for
one before any request, such as a file that is missing), 3 when `jobs create`, `rl start`, `inference start` or
`sweep` printed estimates instead of starting. `datasets check` exits 1 for a file that does not pass, `datasets
upload` and `import` for a dataset the server finds invalid (it is still printed).

```
nextron-cloud me | models | layouts
nextron-cloud datasets list [--sample] [--table [--model M]] | get ID | check PATH | upload PATH [--name N] | splits URL
nextron-cloud datasets prepare PATH [--out-dir D] [--val-fraction F] [--seed S] [--prompt-column C ... --response-column C | --answer-column C] [--system TEXT]
nextron-cloud datasets import URL [--config C] [--split S] [--name N] | download-url ID | delete ID
nextron-cloud jobs estimate --model M --dataset ID [--layout L] [--param KEY=VALUE ...]
nextron-cloud jobs create   --model M --dataset ID [--layout L] [--param KEY=VALUE ...] [--yes]
                            [--name N] [--tag T ...] [--idempotency-key K]
                            [--wandb-project P [--wandb-run-name R]]   (W&B key from WANDB_API_KEY)
nextron-cloud jobs list [--tag T] | get ID | wait ID | progress ID | billing ID | metrics ID | cancel ID | logs ID [--follow]
nextron-cloud jobs events ID [--after SEQ] [--follow] [--until training|checkpoint]
nextron-cloud jobs export-checkpoint ID (--huggingface OWNER/NAME [--public] | --s3 BUCKET [--prefix P] [--region R] [--endpoint-url URL]) [--wait]
                                     (token from HF_TOKEN, keys from AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY, else a hidden prompt)
nextron-cloud jobs checkpoint-exports ID | wait-checkpoint-export ID EXPORT_ID
nextron-cloud jobs serve-rewards ID FILE.py:FUNCTION     # remote-reward GRPO: score until training is over
nextron-cloud jobs wait-checkpoint ID | checkpoint ID | download ID DEST [--include GLOB ...] | export ID DEST
nextron-cloud rl start --model M --max-hours H [--max-context T] [--max-grad-norm G] [--no-grad-clip] [--idle-timeout S] [--images]
                       [--video-fps F] [--video-max-frames N] [--video-frame-tokens T]
                       [--name N] [--tag T ...] [--yes]
nextron-cloud rl list | get ID | wait ID [--timeout S] | env ID | stop ID [--wait]   # env: shell lines for eval, without the key
nextron-cloud rl metrics ID | rollouts ID [--step N]
nextron-cloud inference start (--job JOB_ID | --model MODEL) --max-hours H [--idle-timeout S] [--images] [--name N] [--tag T ...] [--yes]
nextron-cloud inference list | get ID | wait ID [--timeout S] | url ID | stop ID [--wait]   # url: an OpenAI client's base URL
nextron-cloud sweep --name N --model M --dataset ID [--layout L] [--param KEY=VALUE ...] --grid KEY=V1,V2 [...] [--yes]
nextron-cloud report [JOB_ID ...] [--tag T] [--table]
```

`--param` values are parsed as JSON when they can be (`max_steps=3`, `learning_rate=1e-4`), else taken as text
(`train_type=lora`). `datasets upload` and `datasets import` wait for the server's check.
