from __future__ import annotations

import builtins
import fnmatch
import hashlib
import os
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import httpx

from ._client import APIError, NexTronError, poll, storage_client
from ._files import open_private, replaced
from .types import (Billing, Checkpoint, CheckpointExport, Estimate, Event, Job, LogLine, MetricPoint, Progress, RolloutBatch,
                    TrainingParams, Wandb)

if TYPE_CHECKING:
    from ._client import NexTron


class Jobs:
    """Training jobs: one request trains a model on a dataset and leaves a checkpoint to download."""

    def __init__(self, client: NexTron):
        self._client = client

    def create(self, *, model: str, dataset_id: str, layout: str = "auto", params: TrainingParams | None = None,
               name: str | None = None, tags: builtins.list[str] | None = None, wandb: Wandb | None = None,
               idempotency_key: str | None = None) -> Job:
        """Queue a job. `name` and `tags` are your labels (tags group runs, e.g. one sweep). Sending the same
        `idempotency_key` again returns the same job instead of a second one, so the request is retried safely; one is
        made up when none is given."""
        body = _draft(model, dataset_id, layout, params)
        if name:
            body["name"] = name
        if tags:
            body["tags"] = tags
        if wandb:
            body["wandb"] = wandb
        headers = {"Idempotency-Key": idempotency_key or uuid.uuid4().hex}
        return Job.model_validate(self._client._post("/v1/training/jobs", body, headers=headers, retry=True))

    def estimate(self, *, model: str, dataset_id: str, layout: str = "auto", params: TrainingParams | None = None) -> Estimate:
        """What the job would cost, the settings and steps it would run with, and warnings; free. Raises APIError (422) when
        the server would refuse the job, with its reason."""
        body = _draft(model, dataset_id, layout, params)
        estimate = Estimate.model_validate(self._client._post("/v1/training/estimate", body, retry=True))
        if not estimate.valid:
            raise APIError(422, str(estimate.error), "invalid_job", estimate.model_dump())
        return estimate

    def list(self, *, tag: str | None = None) -> list[Job]:
        """Every job of the organisation, newest first; with `tag`, only those carrying it."""
        jobs = [Job.model_validate(x) for x in self._client._get("/v1/training/jobs")]
        return [j for j in jobs if tag in j.tags] if tag else jobs

    def get(self, job_id: str) -> Job:
        return Job.model_validate(self._client._get(f"/v1/training/jobs/{job_id}"))

    def cancel(self, job_id: str) -> Job:
        """Cancel a queued job now, or ask a running one to stop."""
        return Job.model_validate(self._client._post(f"/v1/training/jobs/{job_id}/cancel", retry=True))

    def resume(self, job_id: str, *, idempotency_key: str | None = None) -> Job:
        """Queue a job that goes on from the last step a failed job saved (its `resumable_step`): the same model,
        dataset, layout and params, on the same weights, optimizer and place in the data."""
        job = self.get(job_id)
        return self.create(model=job.model, dataset_id=job.dataset_id, layout=job.layout,
                           params=cast(TrainingParams, {**job.params, "resume_from": job_id}),
                           name=job.name, tags=job.tags, idempotency_key=idempotency_key)

    def wait(self, job_id: str, *, timeout: float | None = None, poll_interval: float = 30) -> Job:
        """Wait until training is over: succeeded, failed or cancelled. A failed job is returned, not raised. The
        checkpoint uploads after that; see `wait_checkpoint`."""
        return poll(lambda: self.get(job_id), lambda j: j.done, timeout, poll_interval)

    def wait_checkpoint(self, job_id: str, *, timeout: float | None = None, poll_interval: float = 60) -> Job:
        """Wait until a succeeded job's checkpoint is uploaded and can be downloaded (minutes to an hour after training,
        by model size). NexTronError if the job ended without one."""
        job = poll(lambda: self.get(job_id), _checkpoint_settled, timeout, poll_interval)
        if job.state != "succeeded":
            raise NexTronError(f"{job_id} {job.state}; only a succeeded job has a checkpoint")
        if (job.checkpoint or {}).get("status") == "deleted":
            raise NexTronError(f"{job_id}'s checkpoint was deleted before it was uploaded")
        if not job.checkpoint_ready:
            raise NexTronError(f"{job_id} saved no checkpoint: an RL run that trained no step has none")
        return job

    def progress(self, job_id: str) -> Progress:
        """Where the job is now: phase, queue ahead, training ETA, checkpoint upload bytes, last activity."""
        return Progress.model_validate(self._client._get(f"/v1/training/jobs/{job_id}/progress"))

    def events(self, job_id: str, *, after: int = 0, follow: bool = False, until: str = "training",
               poll_interval: float = 15) -> Iterator[Event]:
        """The job's events in order from `after`. With `follow`, keep reading until training is over (`until="training"`)
        or the checkpoint is uploaded too (`until="checkpoint"`)."""
        ended = False
        while True:
            page = self._client._get(f"/v1/training/jobs/{job_id}/events", params={"after": after, "limit": 5000})
            for event in page["events"]:
                yield Event.model_validate(event)
            after = page["next_cursor"]
            if page["events"]:
                continue
            if not follow or ended:
                return
            job = self.get(job_id)
            ended = job.done and (until == "training" or _checkpoint_settled(job))
            if not ended:
                time.sleep(poll_interval)

    def rollouts(self, job_id: str) -> builtins.list[RolloutBatch]:
        """A remote-reward GRPO job's completions waiting for your scores: a batch per GPU per round."""
        return [RolloutBatch.model_validate(b) for b in self._client._get(f"/v1/training/jobs/{job_id}/rollouts")["batches"]]

    def score(self, job_id: str, batch_id: str, scores: builtins.list[float]) -> None:
        """Send one score per completion of the batch, in its order. The job's round goes on when every batch has them."""
        self._client._post(f"/v1/training/jobs/{job_id}/rollouts/{batch_id}/scores", {"scores": scores}, retry=True)

    def serve_rewards(self, job_id: str, reward: Callable[[dict[str, Any]], float], *, poll_interval: float = 2) -> int:
        """Score a remote-reward GRPO job's completions with `reward(item) -> float` until training is over; returns the
        batches scored. An item has the prompt (`messages`), the `completion`, the sample's `row`, `answer` and
        `metadata`. Each round waits for its scores (10 minutes at most, then the job fails): keep this running."""
        scored = 0
        while True:
            batches = self.rollouts(job_id)
            for batch in batches:
                items = [{"messages": batch.prompts[str(item["row"])], **item} for item in batch.items]
                self.score(job_id, batch.id, [float(reward(item)) for item in items])
                scored += 1
            if not batches:
                if self.get(job_id).done:
                    return scored
                time.sleep(poll_interval)

    def billing(self, job_id: str) -> Billing:
        """What the job holds and was charged (US cents)."""
        return Billing.model_validate(self._client._get(f"/v1/training/jobs/{job_id}/billing"))

    def metrics(self, job_id: str) -> builtins.list[MetricPoint]:
        """Loss, learning rate and throughput of every step so far."""
        return [MetricPoint.model_validate(x) for x in self._client._get(f"/v1/training/jobs/{job_id}/metrics")]

    def logs(self, job_id: str, *, follow: bool = False, poll_interval: float = 10) -> Iterator[LogLine]:
        """The job's log lines from the start; with `follow`, keep reading until the job has ended."""
        cursor, ended = 0, False
        while True:
            page = self._client._get(f"/v1/training/jobs/{job_id}/logs", params={"cursor": cursor, "limit": 5000})
            for line in page["lines"]:
                yield LogLine.model_validate(line)
            cursor = page["next_cursor"]
            if page["lines"]:
                continue
            if not follow or ended:
                return
            ended = self.get(job_id).done  # once ended, one more read picks up the last lines
            if not ended:
                time.sleep(poll_interval)

    def checkpoint(self, job_id: str) -> Checkpoint:
        """The trained model's files with 24-hour links. Checkpoints are kept 30 days after training."""
        return Checkpoint.model_validate(self._client._get(f"/v1/training/jobs/{job_id}/checkpoint"))

    def download_checkpoint(self, job_id: str, dest: str | os.PathLike[str], *, include: builtins.list[str] | None = None) -> Path:
        """Download the checkpoint into `dest` and check every file's sha256. `include`: only the files matching one of
        these glob patterns (e.g. ["*.json", "*.jinja"]). A file already complete is skipped, a partial one resumed.
        A file is written as `.<name>.partial` (readable by you only) and gets its name once its sha256 matches."""
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        files = self.checkpoint(job_id).files
        if include is not None:
            files = [f for f in files if any(fnmatch.fnmatch(f.name, pattern) for pattern in include)]
            if not files:
                raise NexTronError(f"no checkpoint file matches {include}")
        with storage_client(timeout=600, follow_redirects=True) as storage:
            for f in files:
                if Path(f.name).name != f.name or f.name in (".", ".."):
                    raise NexTronError(f"refusing checkpoint file name {f.name!r}: not a plain file name")
                path = dest / f.name
                if path.is_file() and not path.is_symlink() and path.stat().st_size == f.bytes and _sha256(path) == f.sha256:
                    continue   # complete from an earlier run
                partial = dest / f".{f.name}.partial"
                if path.is_file() and not path.is_symlink() and path.stat().st_size < f.bytes and not partial.exists():
                    os.replace(path, partial)   # a partial file an earlier version left under the final name
                _download(storage, f.url, partial, f.bytes)
                if _sha256(partial) != f.sha256:
                    partial.unlink()
                    raise IOError(f"{f.name}: sha256 does not match the checkpoint's; removed it, run again to download it anew")
                os.replace(partial, path)   # replaces whatever is at the name (a link too), never writes through it
        return dest

    def export_checkpoint_huggingface(self, job_id: str, repo: str, *, token: str, private: bool = True) -> CheckpointExport:
        """Start copying the checkpoint to your Hugging Face repo `owner/name` (made, private unless `private=False`,
        if it does not exist). `token`: a Hugging Face token that can write to it, used for this copy only and never
        returned. Follow it with `wait_checkpoint_export`."""
        return self._start_export(job_id, {"target": "huggingface", "repo": repo, "token": token, "private": private}, [token])

    def export_checkpoint_s3(self, job_id: str, bucket: str, *, access_key_id: str, secret_access_key: str, prefix: str = "",
                             region: str | None = None, endpoint_url: str | None = None) -> CheckpointExport:
        """Start copying the checkpoint's files to `s3://bucket/prefix`. `region` defaults to us-east-1; `endpoint_url`
        (https) is for an S3-compatible store. The keys are used for this copy only and never returned. Follow it with
        `wait_checkpoint_export`."""
        body: dict[str, Any] = {"target": "s3", "bucket": bucket, "prefix": prefix, "access_key_id": access_key_id,
                                "secret_access_key": secret_access_key}
        if region:
            body["region"] = region
        if endpoint_url:
            body["endpoint_url"] = endpoint_url
        return self._start_export(job_id, body, [access_key_id, secret_access_key])

    def checkpoint_exports(self, job_id: str) -> builtins.list[CheckpointExport]:
        """Every copy of the job's checkpoint to Hugging Face or S3, oldest first, with its state and bytes copied."""
        return [CheckpointExport.model_validate(x) for x in self._client._get(f"/v1/training/jobs/{job_id}/exports")]

    def wait_checkpoint_export(self, job_id: str, export_id: str, *, timeout: float | None = None, poll_interval: float = 30,
                               on_poll: Callable[[CheckpointExport], None] | None = None) -> CheckpointExport:
        """Wait until the copy is over: done or failed (`error` says why). A failed one is returned, not raised.
        `on_poll` is called with each state read."""
        def get() -> CheckpointExport:
            found = next((e for e in self.checkpoint_exports(job_id) if e.id == export_id), None)
            if found is None:
                raise NexTronError(f"{job_id} has no export {export_id}")
            if on_poll:
                on_poll(found)
            return found
        return poll(get, lambda e: e.done, timeout, poll_interval)

    def _start_export(self, job_id: str, body: dict[str, Any], secrets: builtins.list[str]) -> CheckpointExport:
        """Not retried: a second request would start a second copy, or be refused while the first runs."""
        try:
            return CheckpointExport.model_validate(self._client._post(f"/v1/training/jobs/{job_id}/exports", body))
        except APIError as error:
            _scrub(error, secrets)   # the server's validation error repeats what was sent, the token or keys too
            raise

    def export(self, job_id: str, dest: str | os.PathLike[str]) -> Path:
        """Save the job's record as a zip: config, logs, metrics, GPU telemetry and the manifest."""
        dest = Path(dest)
        content = self._client._request("GET", f"/v1/training/jobs/{job_id}/export").content
        with replaced(dest) as f:
            f.write(content)
        return dest

    def manifest(self, job_id: str) -> bytes:
        """The manifest exactly as stored; its sha256 is the job's `manifest_sha256`."""
        return self._client._request("GET", f"/v1/training/jobs/{job_id}/manifest").content

    def telemetry(self, job_id: str) -> dict[str, Any]:
        """The hardware the job ran on and GPU/host utilisation while it trained."""
        return dict(self._client._get(f"/v1/training/jobs/{job_id}/telemetry"))

    def trace(self, job_id: str) -> bytes:
        """The engine's per-rank step timeline, a Chrome trace for ui.perfetto.dev."""
        return self._client._request("GET", f"/v1/training/jobs/{job_id}/trace").content


def _checkpoint_settled(job: Job) -> bool:
    """The checkpoint is uploaded, or none will come: the job did not succeed, it succeeded and saved none (an RL
    run that trained no step), or its checkpoint was deleted before the upload."""
    deleted = (job.checkpoint or {}).get("status") == "deleted"
    return job.checkpoint_ready or (job.done and (job.state != "succeeded" or job.checkpoint is None or deleted))


def _scrub(error: APIError, secrets: list[str]) -> None:
    """Replace every secret in the error's message and body."""
    def clean(value: Any) -> Any:
        if isinstance(value, str):
            for secret in secrets:
                if secret:
                    value = value.replace(secret, "[redacted]")
            return value
        if isinstance(value, dict):
            return {clean(k): clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value
    error.message, error.body = clean(error.message), clean(error.body)
    error.args = tuple(clean(arg) for arg in error.args)


def _draft(model: str, dataset_id: str, layout: str, params: TrainingParams | None) -> dict[str, Any]:
    return {"model": model, "dataset_id": dataset_id, "layout": layout, "params": dict(params or {})}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with os.fdopen(open_private(path, os.O_RDONLY), "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(storage: httpx.Client, url: str, path: Path, size: int) -> None:
    """Fetch `url` into `path` (a partial file: resumed, or started anew), never past `size` bytes."""
    if path.is_symlink() or (path.exists() and not path.is_file()):
        path.unlink()   # not ours: start anew rather than write through it
    have = path.stat().st_size if path.exists() else 0
    if have == size:
        return
    if have > size:
        have = 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    with storage.stream("GET", url, headers=headers) as r:
        r.raise_for_status()
        resume = r.status_code == 206
        written = have if resume else 0
        flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if resume else os.O_TRUNC)
        with os.fdopen(open_private(path, flags), "ab" if resume else "wb") as out:
            for chunk in r.iter_bytes(1 << 20):
                written += len(chunk)
                if written > size:
                    out.close()
                    path.unlink()
                    raise IOError(f"{path.name}: storage sent more than the {size} bytes expected; removed it")
                out.write(chunk)
    if path.stat().st_size != size:
        raise IOError(f"{path.name}: got {path.stat().st_size} bytes, expected {size}; run again to resume")
