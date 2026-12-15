import json
import runpy
import sys
from pathlib import Path

import httpx

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_compare_outputs_takes_the_key_from_the_environment(tmp_path: Path, monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["authorization"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "a"}}]})

    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    prompts = tmp_path / "val.jsonl"
    prompts.write_text(json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}) + "\n")
    monkeypatch.setenv("FT_API_KEY", "sk-local")
    monkeypatch.setattr(sys, "argv", ["compare_outputs.py", str(prompts), "--ft", "http://localhost:8000/v1",
                                      "--out", str(tmp_path / "out.jsonl")])
    runpy.run_path(str(EXAMPLES / "compare_outputs.py"), run_name="__main__")
    assert seen == ["Bearer sk-local"]


def _run(tmp_path, monkeypatch, argv, handler, rows=1):
    clients = []
    real = httpx.Client

    def make(**kw):
        clients.append(kw)
        return real(transport=httpx.MockTransport(handler), **kw)
    monkeypatch.setattr(httpx, "Client", make)
    prompts = tmp_path / "val.jsonl"
    prompts.write_text("".join(json.dumps({"messages": [{"role": "user", "content": f"q{i}"},
                                                        {"role": "assistant", "content": "a"}]}) + "\n" for i in range(rows)))
    monkeypatch.setattr(sys, "argv", ["compare_outputs.py", str(prompts), *argv])
    runpy.run_path(str(EXAMPLES / "compare_outputs.py"), run_name="__main__")
    return clients


def test_compare_outputs_gives_each_server_its_own_key_and_no_proxy_on_localhost(tmp_path: Path, monkeypatch):
    seen = []

    def handler(request):
        seen.append((request.url.port, request.headers.get("authorization")))
        return httpx.Response(200, json={"choices": [{"message": {"content": "a"}}]})
    monkeypatch.setenv("FT_API_KEY", "sk-ft")
    monkeypatch.delenv("BASE_API_KEY", raising=False)
    clients = _run(tmp_path, monkeypatch, ["--ft", "http://localhost:8000/v1", "--base", "http://127.0.0.1:8001/v1",
                                           "--out", str(tmp_path / "out.jsonl")], handler)
    assert sorted(seen) == [(8000, "Bearer sk-ft"), (8001, None)]
    assert [c["trust_env"] for c in clients] == [False, False]


def test_compare_outputs_refuses_plain_http_to_another_host(tmp_path: Path, monkeypatch):
    import pytest

    with pytest.raises(SystemExit, match="use https"):
        _run(tmp_path, monkeypatch, ["--ft", "http://eval.example.com/v1"], lambda r: httpx.Response(500))


def test_compare_outputs_replaces_a_link_at_out_and_reads_only_limit_rows(tmp_path: Path, monkeypatch):
    victim = tmp_path / "victim.txt"
    victim.write_text("mine")
    (tmp_path / "out.jsonl").symlink_to(victim)
    asked = []

    def handler(request):
        asked.append(json.loads(request.content)["messages"][0]["content"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "a"}}]})
    _run(tmp_path, monkeypatch, ["--ft", "https://ft.example.com/v1", "--out", str(tmp_path / "out.jsonl"), "--limit", "2"],
         handler, rows=5)
    assert victim.read_text() == "mine" and not (tmp_path / "out.jsonl").is_symlink()
    assert len((tmp_path / "out.jsonl").read_text().splitlines()) == 2 and sorted(asked) == ["q0", "q1"]
    assert (tmp_path / "out.jsonl").stat().st_mode & 0o777 == 0o600


def test_compare_outputs_keeps_each_key_when_both_models_share_one_server(tmp_path: Path, monkeypatch):
    seen = []

    def handler(request):
        seen.append((json.loads(request.content)["model"], request.headers.get("authorization")))
        return httpx.Response(200, json={"choices": [{"message": {"content": "a"}}]})
    monkeypatch.setenv("FT_API_KEY", "sk-ft")
    monkeypatch.delenv("BASE_API_KEY", raising=False)
    _run(tmp_path, monkeypatch, ["--ft", "http://localhost:8000/v1", "--base", "http://localhost:8000/v1",
                                 "--ft-model", "adapter", "--base-model", "base", "--out", str(tmp_path / "out.jsonl")],
         handler)
    assert sorted(seen) == [("adapter", "Bearer sk-ft"), ("base", None)]
