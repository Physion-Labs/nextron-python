"""Copies of a job's checkpoint to Hugging Face or S3 (`/v1/training/jobs/{id}/exports`). Every credential here is a
made-up value."""
import json

import httpx
import pytest

from nextron_cloud import APIError, NexTronError
from tests.conftest import body

TOKEN = "hf_made_up_token_0123456789"
KEY_ID, SECRET_KEY = "AKIA_MADE_UP_KEY_ID", "made/up+secret/access/key"
EXPORTS = "/v1/training/jobs/job_1/exports"


def export(state: str = "queued", done: int = 0, target: dict | None = None, **extra) -> dict:
    return {"id": "exp_1", "job_id": "job_1", "state": state, "created": 1.0, "updated": 2.0, "bytes_total": 100,
            "bytes_done": done, "error": None, "files": [], "target": target or {"target": "huggingface", "repo": "me/ft", "private": True},
            **extra}


@pytest.fixture
def cli_env(monkeypatch):
    """The CLI's client on the fake server, with no credential from this machine's environment."""
    for name in ("NEXCLOUD_API_KEY", "NEXCLOUD_BASE_URL", "HF_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                 "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NEXTRON_API_KEY", "nk_test")
    monkeypatch.setenv("NEXTRON_BASE_URL", "https://api.test")
    return monkeypatch


def test_a_hugging_face_export_sends_the_repo_and_token_once(make_client):
    sent = []

    def handler(request):
        sent.append((request.method, request.url.path, body(request)))
        return httpx.Response(201, json=export())

    started = make_client(handler).jobs.export_checkpoint_huggingface("job_1", "me/ft", token=TOKEN, private=False)
    assert sent == [("POST", EXPORTS, {"target": "huggingface", "repo": "me/ft", "token": TOKEN, "private": False})]
    assert started.id == "exp_1" and started.state == "queued" and not started.done
    assert TOKEN not in started.model_dump_json()


def test_an_s3_export_sends_region_and_endpoint_only_when_given(make_client):
    sent = []

    def handler(request):
        sent.append(body(request))
        return httpx.Response(201, json=export(target={"target": "s3", "bucket": "b"}))

    jobs = make_client(handler).jobs
    jobs.export_checkpoint_s3("job_1", "my-bucket", access_key_id=KEY_ID, secret_access_key=SECRET_KEY)
    jobs.export_checkpoint_s3("job_1", "my-bucket", access_key_id=KEY_ID, secret_access_key=SECRET_KEY, prefix="runs/1/",
                              region="eu-west-1", endpoint_url="https://s3.example.com")
    keys = {"access_key_id": KEY_ID, "secret_access_key": SECRET_KEY}
    assert sent == [{"target": "s3", "bucket": "my-bucket", "prefix": "", **keys},
                    {"target": "s3", "bucket": "my-bucket", "prefix": "runs/1/", **keys, "region": "eu-west-1",
                     "endpoint_url": "https://s3.example.com"}]


def test_the_servers_validation_error_does_not_repeat_the_token_or_keys(make_client):
    def handler(request):   # FastAPI's 422 repeats the input it refused: a field, or the whole body for a missing one
        sent = body(request)
        return httpx.Response(422, json={"detail": [{"type": "missing", "loc": ["body", sent["target"], "repo"],
                                                     "msg": "Field required", "input": sent}]})

    jobs = make_client(handler).jobs
    for start in (lambda: jobs.export_checkpoint_huggingface("job_1", "", token=TOKEN),
                  lambda: jobs.export_checkpoint_s3("job_1", "b", access_key_id=KEY_ID, secret_access_key=SECRET_KEY)):
        with pytest.raises(APIError) as raised:
            start()
        error = raised.value
        shown = " ".join([str(error), error.message, json.dumps(error.body), repr(error.args)])
        assert error.status_code == 422 and "[redacted]" in shown
        assert TOKEN not in shown and KEY_ID not in shown and SECRET_KEY not in shown


def test_starting_an_export_is_not_retried(make_client):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(429, json={"detail": "an organisation runs 3 exports at once, one per checkpoint; wait for one to finish"})

    with pytest.raises(APIError, match="3 exports at once"):
        make_client(handler).jobs.export_checkpoint_huggingface("job_1", "me/ft", token=TOKEN)
    assert len(calls) == 1


def test_wait_reads_the_exports_until_this_one_is_done(make_client):
    answers = [[export("queued")], [export("copying", 40)], [export("copying", 90), export("queued", id="exp_2")],
               [export("done", 100, files=[{"name": "config.json", "bytes": 1, "sha256": "ab"}])]]

    def handler(request):
        assert (request.method, request.url.path) == ("GET", EXPORTS)
        return httpx.Response(200, json=answers.pop(0))

    seen = []
    finished = make_client(handler).jobs.wait_checkpoint_export("job_1", "exp_1", poll_interval=0, on_poll=lambda e: seen.append(e.bytes_done))
    assert finished.state == "done" and finished.done and finished.files[0]["name"] == "config.json"
    assert seen == [0, 40, 90, 100] and answers == []


def test_wait_returns_a_failed_export_and_raises_for_an_unknown_one(make_client):
    failed = export("failed", 10, error="the copy failed: Hugging Face answered 403")
    jobs = make_client(lambda request: httpx.Response(200, json=[failed])).jobs
    assert jobs.wait_checkpoint_export("job_1", "exp_1").error == "the copy failed: Hugging Face answered 403"
    assert [e.id for e in jobs.checkpoint_exports("job_1")] == ["exp_1"]
    with pytest.raises(NexTronError, match="no export exp_9"):
        jobs.wait_checkpoint_export("job_1", "exp_9")


def test_cli_takes_the_token_from_hf_token_and_never_prints_it(make_client, cli_env, capsys):
    from nextron_cloud import cli
    sent = []

    def handler(request):
        sent.append(body(request))
        return httpx.Response(201, json=export())

    make_client(handler)
    cli_env.setenv("HF_TOKEN", TOKEN)
    cli.main(["jobs", "export-checkpoint", "job_1", "--huggingface", "me/ft"])
    out = capsys.readouterr()
    assert sent == [{"target": "huggingface", "repo": "me/ft", "token": TOKEN, "private": True}]
    assert json.loads(out.out)["id"] == "exp_1" and TOKEN not in out.out + out.err


def test_cli_asks_for_the_keys_at_a_hidden_prompt_when_they_are_not_set(make_client, cli_env, capsys):
    from nextron_cloud import cli
    sent, prompts = [], []
    make_client(lambda request: sent.append(body(request)) or httpx.Response(201, json=export(target={"target": "s3"})))
    answers = {"Access key ID (not shown): ": KEY_ID, "Secret access key (not shown): ": SECRET_KEY}
    cli_env.setattr("sys.stdin.isatty", lambda: True)
    cli_env.setattr("getpass.getpass", lambda prompt: prompts.append(prompt) or answers[prompt])
    cli.main(["jobs", "export-checkpoint", "job_1", "--s3", "my-bucket", "--prefix", "runs/1/", "--region", "eu-west-1"])
    out = capsys.readouterr()
    assert prompts == list(answers)
    assert sent == [{"target": "s3", "bucket": "my-bucket", "prefix": "runs/1/", "access_key_id": KEY_ID,
                     "secret_access_key": SECRET_KEY, "region": "eu-west-1"}]
    assert KEY_ID not in out.out + out.err and SECRET_KEY not in out.out + out.err


def test_cli_without_a_terminal_or_the_variable_stops_before_sending(make_client, cli_env, capsys):
    from nextron_cloud import cli
    make_client(lambda request: pytest.fail("nothing should be sent"))
    cli_env.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(SystemExit, match="set HF_TOKEN"):
        cli.main(["jobs", "export-checkpoint", "job_1", "--huggingface", "me/ft"])


def test_cli_refuses_temporary_aws_keys_and_mismatched_flags(make_client, cli_env, capsys):
    from nextron_cloud import cli
    make_client(lambda request: pytest.fail("nothing should be sent"))
    cli_env.setenv("AWS_ACCESS_KEY_ID", KEY_ID)
    cli_env.setenv("AWS_SECRET_ACCESS_KEY", SECRET_KEY)
    cli_env.setenv("AWS_SESSION_TOKEN", "made-up-session-token")
    with pytest.raises(SystemExit, match="temporary keys"):
        cli.main(["jobs", "export-checkpoint", "job_1", "--s3", "my-bucket"])
    with pytest.raises(SystemExit, match="go with --s3"):
        cli.main(["jobs", "export-checkpoint", "job_1", "--huggingface", "me/ft", "--prefix", "x/"])
    with pytest.raises(SystemExit, match="--public goes with --huggingface"):
        cli.main(["jobs", "export-checkpoint", "job_1", "--s3", "my-bucket", "--public"])
    with pytest.raises(SystemExit) as no_flag:   # there is no flag for a credential
        cli.main(["jobs", "export-checkpoint", "job_1", "--huggingface", "me/ft", "--token", TOKEN])
    assert no_flag.value.code == 2


def test_cli_wait_exits_1_when_the_copy_failed(make_client, cli_env, capsys):
    from nextron_cloud import cli
    answers = [export(), [export("copying", 50)], [export("failed", 50, error="the copy failed: the bucket answered AccessDenied")]]
    make_client(lambda request: httpx.Response(201 if request.method == "POST" else 200, json=answers.pop(0)))
    cli_env.setenv("HF_TOKEN", TOKEN)
    with pytest.raises(SystemExit) as stop:
        cli.main(["jobs", "export-checkpoint", "job_1", "--huggingface", "me/ft", "--wait"])
    assert stop.value.code == 1 and answers == []
    assert json.loads(capsys.readouterr().out)["error"] == "the copy failed: the bucket answered AccessDenied"


def test_cli_wait_progress_writes_control_characters_from_the_server_as_text(make_client, cli_env, capsys, monkeypatch):
    from nextron_cloud import cli
    clock = iter([0.0, 61.0, 62.0])
    monkeypatch.setattr(cli.time, "monotonic", lambda: next(clock))
    answers = [export(), [export("copying\x1b[2J", 50)], [export("done", 100)]]
    make_client(lambda request: httpx.Response(201 if request.method == "POST" else 200, json=answers.pop(0)))
    cli_env.setenv("HF_TOKEN", TOKEN)
    cli.main(["jobs", "export-checkpoint", "job_1", "--huggingface", "me/ft", "--wait"])
    err = capsys.readouterr().err
    assert "\x1b" not in err and "copying\\u001b[2J 50%, 61 s" in err


def test_cli_lists_exports_and_jobs_export_still_saves_the_record(make_client, cli_env, capsys, tmp_path):
    from nextron_cloud import cli
    paths = []

    def handler(request):
        paths.append(request.url.path)
        return httpx.Response(200, json=[export("done", 100)]) if request.url.path == EXPORTS else httpx.Response(200, content=b"PK")

    make_client(handler)
    cli.main(["jobs", "checkpoint-exports", "job_1"])
    assert json.loads(capsys.readouterr().out)[0]["state"] == "done"
    cli.main(["jobs", "export", "job_1", str(tmp_path / "record.zip")])
    assert paths == [EXPORTS, "/v1/training/jobs/job_1/export"] and (tmp_path / "record.zip").read_bytes() == b"PK"
