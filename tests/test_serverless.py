import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import httpx
import pytest

from nexcloud import APIError, ChatCompletion, ChatCompletionChunk, NexTronError

MESSAGES = [{"role": "user", "content": "Hello"}]
ARGS = dict(model="base", messages=MESSAGES)
RESULT = dict(id="answer", model="base", choices=[dict(index=0, message=dict(content="Hi"))],
              usage=dict(prompt_tokens=2, completion_tokens=1, total_tokens=3, cached_tokens=1))


def run(state="ready", id="inf_1"):
    return httpx.Response(200, json=dict(id=id, state=state, model="base", params={}, created=1, updated=1))


def test_concurrent_chat_and_independent_manual_run(make_client):
    calls = []
    gate = Barrier(4)

    def handler(req):
        path = req.url.path
        calls.append(path)
        assert req.headers["authorization"] == "Bearer nk_test"
        if path == "/v1/inference":
            if json.loads(req.content)["model"] == "manual":
                assert "serverless" not in json.loads(req.content)
                return run(id="inf_manual")
            assert json.loads(req.content) == dict(model="base", max_hours=1, idle_timeout=120, serverless=True)
            return run("starting")
        if path == "/v1/inference/inf_1":
            return run()
        if path == "/v1/inference/inf_1/stop":
            return run("closing")
        assert path == "/v1/inference/inf_1/v1/chat/completions"
        assert json.loads(req.content) == dict(**ARGS, stream=False, temperature=0, min_p=0.1)
        return httpx.Response(200, json=RESULT)

    with make_client(handler) as client:
        client.inference.start(model="manual", max_hours=1)

        def chat(_):
            gate.wait(timeout=5)
            return client.chat.completions.create(**ARGS, temperature=0, extra_body={"min_p": 0.1})

        with ThreadPoolExecutor(4) as pool:
            for answer in pool.map(chat, range(4)):
                assert isinstance(answer, ChatCompletion)
                assert answer.choices[0].message.content == "Hi"
                assert answer.usage.cached_tokens == 1
        client.inference.serverless(**ARGS, temperature=0, min_p=0.1)
    client.close()
    assert calls.count("/v1/inference") == 2
    assert calls.count("/v1/inference/inf_1") == 1
    assert calls.count("/v1/inference/inf_1/stop") == 1
    assert len(calls) == 9


def test_runs_keyed_by_source_and_lifetime(make_client):
    starts, stops = [], []

    def handler(req):
        if req.url.path == "/v1/inference":
            starts.append(json.loads(req.content))
            return run(id=f"inf_{len(starts)}")
        if req.url.path.endswith("/stop"):
            stops.append(req.url.path)
            return run("closed")
        assert json.loads(req.content)["model"] == "base"
        return httpx.Response(200, json=RESULT)

    with make_client(handler) as client:
        for options in [dict(model="base"), dict(job_id="job_x"), dict(model="base", idle_timeout=300)]:
            client.inference.serverless(messages=MESSAGES, **options)
    assert len(starts) == len(set(stops)) == 3
    assert starts[1]["job_id"] == "job_x" and "model" not in starts[1]


def test_bad_input_no_run(make_client):
    client = make_client(lambda r: pytest.fail("unexpected request"))
    for params in [dict(messages=[]), dict(messages=[{}]), dict(model=""), dict(job_id="x"),
                   dict(max_hours=0), dict(idle_timeout=-1), dict(startup_timeout=0), dict(min_p=float("nan"))]:
        with pytest.raises(ValueError):
            client.inference.serverless(**(ARGS | params))
    client.close()
    with pytest.raises(NexTronError, match="closed"):
        client.inference.serverless(**ARGS)


def test_failed_start_is_released_and_next_call_recovers(make_client):
    starts, stops = [], []

    def handler(req):
        if req.url.path == "/v1/inference":
            starts.append(1)
            return run("queued") if len(starts) == 1 else run(id="inf_2")
        if req.url.path.endswith("/stop"):
            stops.append(req.url.path)
            return run("closed")
        if req.method == "GET":
            return run("failed")
        return httpx.Response(200, json=RESULT)

    with make_client(handler) as client:
        with pytest.raises(NexTronError, match="failed"):
            client.inference.serverless(**ARGS)
        client.inference.serverless(**ARGS)
    assert stops == [f"/v1/inference/inf_{i}/stop" for i in (1, 2)]


@pytest.mark.parametrize("status,state", [(400, "closed"), (503, "closed"), (409, "ready"), (409, "closed")])
def test_only_replace_confirmed_expired_run(make_client, status, state):
    starts, sends = [], []

    def handler(req):
        if req.url.path == "/v1/inference":
            starts.append(1)
            return run(id=f"inf_{len(starts)}")
        if req.url.path.endswith("/stop"):
            return run("closed")
        if req.method == "GET":
            assert status == 409
            return run(state)
        sends.append(req.url.path)
        if len(sends) == 2:
            return httpx.Response(status, json={"detail": "the session is not ready"})
        return httpx.Response(200, json=RESULT)

    with make_client(handler) as client:
        client.inference.serverless(**ARGS)
        if status == 409 and state == "closed":
            client.inference.serverless(**ARGS)
            assert len(starts) == 2 and "inf_2" in sends[2]
        else:
            with pytest.raises(APIError):
                client.inference.serverless(**ARGS)
            assert len(starts) == 1 and len(sends) == 2


@pytest.mark.parametrize("end", ["complete", "eof", "cancel", "error"])
def test_stream(make_client, end):
    closed = []

    class Events(httpx.SyncByteStream):
        def __iter__(self):
            yield b': ping\n\ndata: {"id":"a","model":"base","choices":[{"index":0,"delta":{"content":"Hi"}}]}\n\n'
            if end == "complete":
                yield b'data: {"id":"a","model":"base","choices":[],"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}\n\ndata: [DONE]\n\n'
            if end == "error":
                yield b'data: {"error":"generation failed"}\n\n'

        def close(self):
            closed.append(True)

    def handler(req):
        if req.url.path.endswith("completions"):
            assert json.loads(req.content)["stream"] is True
            return httpx.Response(200, stream=Events())
        return run()

    with make_client(handler) as client:
        stream = client.chat.completions.create(**ARGS, stream=True)
        chunk = next(stream)
        assert isinstance(chunk, ChatCompletionChunk) and chunk.choices[0].delta.content == "Hi"
        if end == "cancel":
            stream.close()
        elif end == "complete":
            assert list(stream)[0].usage.total_tokens == 3
        else:
            with pytest.raises(NexTronError):
                list(stream)
        assert closed == [True]


def test_timeout_cancels_queued_run(make_client):
    calls = []

    def handler(req):
        calls.append(req.url.path)
        return run("queued")

    with make_client(handler) as client:
        with pytest.raises(TimeoutError):
            client.inference.serverless(**ARGS, startup_timeout=1e-10)
    assert calls == ["/v1/inference", "/v1/inference/inf_1", "/v1/inference/inf_1/stop"]


def test_transport_failure_is_not_replayed_or_masked_by_cleanup(make_client, caplog):
    sends = []

    def handler(req):
        if req.url.path.endswith("completions"):
            sends.append(1)
            raise httpx.ReadTimeout("connection lost")
        if req.url.path.endswith("stop"):
            return httpx.Response(403)
        return run()

    with pytest.raises(httpx.ReadTimeout), make_client(handler) as client:
        client.inference.serverless(**ARGS)
    assert len(sends) == 1
    assert "Could not stop inf_1" in caplog.text


@pytest.mark.parametrize("slow", [False, True])
def test_first_prompt_can_be_queued_before_ready(make_client, slow):
    calls = []

    def handler(req):
        calls.append((req.method, req.url.path))
        if req.url.path == "/v1/inference":
            return httpx.Response(201, json=run("queued").json() | {"queue_chat": True})
        if req.url.path.endswith("/stop") or req.method == "GET":
            return run()
        if len(calls) == 2:
            assert req.url.params["queue_chat"] == "1"
            if slow:
                return httpx.Response(409, json={"detail": "chat withdrawn before dispatch"})
        else:
            assert not req.url.query
        return httpx.Response(200, json=RESULT)

    with make_client(handler) as client:
        assert client.inference.serverless(**ARGS).choices[0].message.content == "Hi"
    assert [m for m, _ in calls] == (["POST", "POST", "GET", "POST", "POST"] if slow else ["POST"] * 3)


def test_legacy_create_retries_only_an_unsupported_profile(make_client):
    calls = []

    def handler(req):
        body = json.loads(req.content)
        calls.append(body)
        if body.get("serverless"):
            return httpx.Response(422, json={"detail": [{"type": "extra_forbidden", "loc": ["body", "serverless"]}]})
        return run()

    with make_client(handler) as client:
        client.inference.start(model="base", max_hours=1, serverless=True)
    assert len(calls) == 2 and calls[0] == {**calls[1], "serverless": True}
