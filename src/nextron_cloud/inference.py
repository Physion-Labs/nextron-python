from __future__ import annotations

import builtins
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from ._client import APIError, NexTronError, poll
from .live import LiveRun
from .types import InferenceRun, RLEstimate

if TYPE_CHECKING:
    from ._client import NexTron


class Inference:
    """Inference runs: the model a training job saved, served on the GPUs of the cluster that trained it, so you can try
    it right after training and download it only when it is good. A job's model stays there 7 days. A run can also serve
    a base model, to measure it before training. Call a run with `connect` (NexCloud's batch `sample`) or any OpenAI
    client (`openai_base_url`). Billed by its tokens (`ModelMethod.token_prices`)."""

    def __init__(self, client: NexTron):
        self._client = client
        self.serverless = client.chat.completions.create

    def estimate(self, *, job_id: str | None = None, model: str | None = None, max_hours: float) -> RLEstimate:
        """What `max_hours` would hold (the run pays for its tokens and the rest is returned); free. `job_id` or `model` as in `start`."""
        body = {"job_id": job_id, "model": model, "max_hours": max_hours}
        return RLEstimate.model_validate(self._client._post(
            "/v1/inference/estimate", {k: v for k, v in body.items() if v is not None}, retry=True))

    def start(self, *, job_id: str | None = None, model: str | None = None, max_hours: float, idle_timeout: int | None = None,
              name: str | None = None, tags: builtins.list[str] | None = None, images: bool = False, serverless: bool = False) -> InferenceRun:
        """Serve the model of `job_id` (a training job or RL run that succeeded, or `<RL run>/<name>`: what a run saved
        under a name, `rl.saves`), or the base model `model` (one whose `methods`
        list `inference`); give one of the two. The run stops itself after `max_hours`, or after `idle_timeout` seconds
        without a request (1800). `serverless` requests the low startup latency profile used by on-demand chat."""
        settings = {"job_id": job_id, "model": model, "images": images or None, "idle_timeout": idle_timeout, "name": name, "tags": tags}
        body = {"max_hours": max_hours} | {k: v for k, v in settings.items() if v is not None}
        if serverless:
            try:
                return InferenceRun.model_validate(self._client._post("/v1/inference", {**body, "serverless": True}))
            except APIError as error:
                # Retry only a definitive validation refusal on an older API.
                details = error.body.get("detail") if isinstance(error.body, dict) else None
                if not (error.status_code == 422 and isinstance(details, list) and len(details) == 1
                        and isinstance(details[0], dict) and details[0].get("type") == "extra_forbidden"
                        and details[0].get("loc") == ["body", "serverless"]):
                    raise
        return InferenceRun.model_validate(self._client._post("/v1/inference", body))

    def list(self) -> list[InferenceRun]:
        return [InferenceRun.model_validate(x) for x in self._client._get("/v1/inference")]

    def get(self, run_id: str) -> InferenceRun:
        return InferenceRun.model_validate(self._client._get(f"/v1/inference/{run_id}"))

    def wait(self, run_id: str, *, timeout: float | None = None, poll_interval: float = 0.5,
             on_poll: Callable[[InferenceRun], None] | None = None) -> InferenceRun:
        """Wait until the model is loaded (3 to 5 minutes). NexTronError if the run ended instead."""
        def get() -> InferenceRun:
            run = self.get(run_id)
            if on_poll:
                on_poll(run)
            return run
        run = poll(get, lambda r: r.state not in ("queued", "starting"), timeout, poll_interval)
        if run.state != "ready":
            raise NexTronError(f"{run_id} {run.state}" + (f": {run.error}" if run.error else ""))
        return run

    def stop(self, run_id: str, *, wait: bool = False, timeout: float | None = None, poll_interval: float = 10) -> InferenceRun:
        """Stop the run: nothing more is counted, and the GPUs are released shortly after."""
        run = InferenceRun.model_validate(self._client._post(f"/v1/inference/{run_id}/stop", retry=True))
        if wait:
            run = poll(lambda: self.get(run_id), lambda r: r.done, timeout, poll_interval)
        return run

    def connect(self, run_id: str, *, media_root: str | Path | None = None) -> LiveRun:
        """`sample` on a ready run: a whole batch of prompts in one call, as in an RL run (it has no `train`).
        `media_root`: the folder prompts' image and video paths are inside (default: the working directory)."""
        return LiveRun(self._client, run_id, base=f"/v1/inference/{run_id}/nextron/v1", media_root=media_root)

    def openai_base_url(self, run_id: str) -> str:
        """The base URL for an OpenAI client (`chat.completions`, `completions`, `models`); its api_key is your NexCloud
        key. Any model name is the run's model. Through the public API one call must finish in about 90 seconds; use
        `connect` for large batches."""
        return f"{str(self._client._http.base_url).rstrip('/')}/v1/inference/{run_id}/v1"
