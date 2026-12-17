"""Lazy chat inference. Only runs created by this client belong to it."""
from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from collections.abc import Generator, Sequence
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any, Literal, overload

import httpx

from ._client import NexTronError, _api_error
from .types import ChatCompletion, ChatCompletionChunk, InferenceRun

if TYPE_CHECKING:
    from ._client import NexTron

_Key = tuple[str | None, str | None, float, int]
logger = logging.getLogger(__name__)


class Chat:
    def __init__(self, client: NexTron):
        self.completions = Completions(client)


class Completions:
    def __init__(self, client: NexTron):
        self._client = client
        self._lock = threading.Lock()
        self._runs: dict[_Key, Future[InferenceRun]] = {}
        self._closed = False

    def _check_open(self, _: InferenceRun) -> None:
        # Let close() cancel a queued start on the next poll.
        with self._lock:
            if self._closed:
                raise NexTronError("client is closed")

    def _forget(self, key: _Key, pending: Future[InferenceRun]) -> None:
        with self._lock:
            if self._runs.get(key) is pending:
                del self._runs[key]

    def _run(self, key: _Key, timeout: float) -> Future[InferenceRun]:
        # One creator per model, without serializing inference or unrelated starts.
        with self._lock:
            if self._closed:
                raise NexTronError("client is closed")
            if key in self._runs:
                return self._runs[key]
            pending: Future[InferenceRun] = Future()
            self._runs[key] = pending
        inference = self._client.inference
        model, job_id, max_hours, idle_timeout = key
        run = None
        try:
            run = inference.start(model=model, job_id=job_id, max_hours=max_hours, idle_timeout=idle_timeout, serverless=True)
            if not re.fullmatch(r"inf_[A-Za-z0-9_-]+", run.id):
                run = None
                raise NexTronError("invalid inference run id")
            # A supporting API accepts the prompt immediately. Keep short deadlines
            # and older servers on the explicit readiness path.
            if run.state != "ready" and not (run.queue_chat and timeout > 30 and self._client._timeout > 30):
                inference.wait(run.id, timeout=timeout, on_poll=self._check_open)
            pending.set_result(run)
        except BaseException as error:
            if run is not None:
                try:
                    inference.stop(run.id)
                except Exception:
                    logger.warning("Could not stop %s after startup failed. Check inference.list().", run.id)
            pending.set_exception(error)
            self._forget(key, pending)
            raise
        return pending

    def close(self) -> None:
        """Release all runs created here. Manual inference runs are independent."""
        with self._lock:
            self._closed = True
            runs = list(self._runs.values())
            self._runs.clear()
        failed = []
        for pending in runs:
            if pending.exception() is not None:
                continue
            run = pending.result()
            try:
                self._client.inference.stop(run.id)
            except Exception:
                failed.append(run.id)
        if failed:
            raise NexTronError(f"Could not stop {', '.join(failed)}. Check inference.list().")

    @overload
    def create(self, *, messages: Sequence[dict[str, Any]], model: str | None = ...,
               job_id: str | None = ..., stream: Literal[False] = ..., **options: Any) -> ChatCompletion: ...

    @overload
    def create(self, *, messages: Sequence[dict[str, Any]], model: str | None = ...,
               job_id: str | None = ..., stream: Literal[True], **options: Any) -> Generator[ChatCompletionChunk, None, None]: ...

    @overload
    def create(self, *, messages: Sequence[dict[str, Any]], model: str | None = ...,
               job_id: str | None = ..., stream: bool, **options: Any) -> ChatCompletion | Generator[ChatCompletionChunk, None, None]: ...

    def create(self, *, messages: Sequence[dict[str, Any]], model: str | None = None,
               job_id: str | None = None, stream: bool = False, max_hours: float = 1,
               idle_timeout: int = 120, startup_timeout: float = 600, extra_body: dict[str, Any] | None = None,
               **options: Any) -> ChatCompletion | Generator[ChatCompletionChunk, None, None]:
        """Chat with a base model or a job's saved model. The first request starts inference and waits for it.
        Reuse this client for later requests. Each new run gets its own max_hours and balance hold.
        Close the client when done. Consume streams inside its context.
        """
        if (model is None) == (job_id is None) or not (model or job_id or "").strip():
            raise ValueError("give either model or job_id")
        if not messages or isinstance(messages, (str, bytes)):
            raise ValueError("messages must be a nonempty list of chat messages")
        if not all(isinstance(m, dict) and isinstance(m.get("role"), str) for m in messages):
            raise ValueError("each message must have a role")
        if not isinstance(stream, bool):
            raise ValueError("stream must be a boolean")
        if max_hours <= 0 or not math.isfinite(max_hours):
            raise ValueError("max_hours must be positive")
        if not isinstance(idle_timeout, int) or idle_timeout <= 0:
            raise ValueError("idle_timeout must be a positive integer")
        if startup_timeout <= 0 or not math.isfinite(startup_timeout):
            raise ValueError("startup_timeout must be positive")
        key = (model, job_id, max_hours, idle_timeout)
        body = {**options, **(extra_body or {}), "messages": list(messages), "stream": stream}
        json.dumps(body, allow_nan=False)  # reject unserializable requests before reserving GPUs
        if stream:
            return self._stream(key, body, startup_timeout)
        response = self._send(key, body, startup_timeout)
        return ChatCompletion.model_validate(response.json())

    def _send(self, key: _Key, body: dict[str, Any], timeout: float) -> httpx.Response:
        deadline = time.monotonic() + timeout
        replaced = waited = False
        while True:
            pending = self._run(key, timeout)
            run = pending.result(timeout=timeout)
            url = f"/v1/inference/{run.id}/v1/chat/completions"
            queue = run.queue_chat and not waited and timeout > 30 and self._client._timeout > 30
            if queue:
                url += "?queue_chat=1"
            http = self._client._http
            request = http.build_request("POST", url, json={**body, "model": run.model})
            response = http.send(request, stream=body["stream"])
            if not response.is_error:
                return response
            try:
                response.read()
                error = _api_error(response)
            finally:
                response.close()
            # This exact rejection happens before the server dispatches a generation.
            # Never replay an ambiguous failure, a timeout, or a partial stream.
            if queue and error.status_code == 409 and error.message == "chat withdrawn before dispatch":
                # The API atomically removed the unclaimed prompt. Avoid holding
                # an HTTP connection across a long capacity wait.
                try:
                    self._client.inference.wait(run.id, timeout=max(0, deadline - time.monotonic()), on_poll=self._check_open)
                except (TimeoutError, NexTronError):
                    status = self._client.inference.get(run.id)
                    if status.done or status.state in ("queued", "starting"):
                        if not status.done:
                            self._client.inference.stop(run.id)
                        self._forget(key, pending)
                    raise
                waited = True
                continue
            if replaced or error.status_code != 409 or error.message != "the session is not ready":
                raise error
            old = self._client.inference.get(run.id)
            if not (old.done or old.state == "closing" or old.close_requested):
                raise error
            self._forget(key, pending)
            replaced = True
            waited = False

    def _stream(self, key: _Key, body: dict[str, Any], timeout: float) -> Generator[ChatCompletionChunk, None, None]:
        response = self._send(key, body, timeout)
        try:
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                event = json.loads(data)
                if "error" in event:
                    raise NexTronError(f"chat stream failed: {event['error']}")
                yield ChatCompletionChunk.model_validate(event)
            raise NexTronError("chat stream ended before [DONE]")
        finally:
            response.close()
