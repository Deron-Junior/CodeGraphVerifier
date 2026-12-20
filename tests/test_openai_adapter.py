"""Exercise the stdlib adapter and paired runner over loopback only."""

import json
import os
import shlex
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from historical_fixture import FIX, diff, make_repo

from benchmarks import openai_adapter
from benchmarks.agent_eval import SYSTEM_PROMPT, CommandGenerator, Request, Response

KEY = "local-fixture-key"
INPUT = {
    "model": "fixture",
    "seed": 17,
    "system_prompt": "Private system prompt",
    "query": "Ошибка тарифа",
    "code_slice": "# rates.py:1  rates.cost\ndef cost(n): return n // 2",
}
PATCH = diff(FIX)


def completion(content, usage=True):
    data = {"choices": [{"message": {"content": content}}]}
    if usage:
        data["usage"] = {"prompt_tokens": 84, "completion_tokens": 39}
    return json.dumps(data).encode()


@pytest.fixture
def endpoint(monkeypatch):
    monkeypatch.delenv("CGV_OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            server.calls.append((self.path, self.headers, None))
            self.send_error(405)

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            server.calls.append((self.path, self.headers, json.loads(raw.decode("utf-8"))))
            if server.delay:
                time.sleep(server.delay)
                return
            self.send_response(server.status)
            if server.status == 302:
                self.send_header("Location", "/redirect")
            self.end_headers()
            self.wfile.write(server.body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.url = f"http://127.0.0.1:{server.server_port}/v1"
        server.calls = []
        server.status = 200
        server.delay = 0
        server.body = completion(PATCH)
        monkeypatch.setenv("CGV_OPENAI_BASE_URL", server.url)
        worker = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        try:
            yield server
        finally:
            server.shutdown()
            worker.join()


def invoke(*args, data=INPUT):
    return subprocess.run(
        [sys.executable, "-m", "benchmarks.openai_adapter", *args],
        input=json.dumps(data, ensure_ascii=False).encode("utf-8"),
        capture_output=True,
        timeout=10,
        check=False,
    )


@pytest.mark.parametrize("fence", [None, "diff", ""])
def test_completion_request_and_response(endpoint, monkeypatch, fence):
    args = []
    if fence is not None:
        monkeypatch.setenv("CGV_OPENAI_API_KEY", KEY)
        monkeypatch.setenv("CGV_OPENAI_BASE_URL", endpoint.url + "/unused")
        args = ["--base-url", endpoint.url + "/"]
        endpoint.body = completion(f"Here is the change.\n```{fence}\n{PATCH}```\nDone.")
    result = invoke(*args)
    assert result.returncode == 0 and not result.stderr
    response = Response.model_validate_json(result.stdout)
    assert response.patch == PATCH
    assert response.input_tokens == 84 and response.output_tokens == 39
    assert response.generation_sec > 0
    assert KEY.encode() not in result.stdout
    [(path, headers, body)] = endpoint.calls
    assert path == "/v1/chat/completions"
    assert headers["Content-Type"] == "application/json"
    assert headers.get("Authorization") == (None if fence is None else f"Bearer {KEY}")
    assert body == {
        "model": INPUT["model"],
        "temperature": 0,
        "seed": 17,
        "messages": [
            {"role": "system", "content": INPUT["system_prompt"]},
            {"role": "user", "content": INPUT["query"] + "\n\n" + INPUT["code_slice"]},
        ],
    }


def test_missing_usage_and_git_headers(endpoint):
    patch = "diff --git a/cost.py b/cost.py\n" + PATCH
    endpoint.body = completion(patch.replace("\n", "\r\n"), usage=False)
    response = Response.model_validate_json(invoke().stdout)
    assert response.patch == patch
    assert response.input_tokens is None and response.output_tokens is None


def test_non_patch_reply_preserves_usage_without_echoing_prose(endpoint):
    endpoint.body = completion("Unable to suggest a change.")
    response = Response.model_validate_json(invoke().stdout)
    assert response.patch == "" and response.input_tokens == 84


@pytest.mark.parametrize("error", ["http", "timeout", "json", "shape", "redirect", "input"])
def test_failure_never_echoes_request_or_server_body(endpoint, monkeypatch, error):
    monkeypatch.setenv("CGV_OPENAI_API_KEY", KEY)
    endpoint.body = (KEY + INPUT["system_prompt"] + INPUT["code_slice"]).encode()
    if error == "http":
        endpoint.status = 401
    elif error == "timeout":
        endpoint.delay = 0.3
    elif error == "shape":
        endpoint.body = b'{"choices": []}'
    elif error == "redirect":
        endpoint.status = 302
    if error == "input":
        result = invoke(data={**INPUT, "seed": True})
        assert not endpoint.calls
    else:
        result = invoke("--timeout", "0.1" if error == "timeout" else "5")
        assert len(endpoint.calls) == 1
    assert result.returncode != 0 and not result.stdout
    for secret in (KEY, INPUT["system_prompt"], INPUT["query"], INPUT["code_slice"]):
        assert secret.encode() not in result.stderr


def command(script: Path) -> str:
    args = [sys.executable, "-I", str(script)]
    return subprocess.list2cmdline(args) if os.name == "nt" else shlex.join(args)


def test_secrets_are_opt_in(tmp_path, monkeypatch):
    monkeypatch.setenv("CGV_OPENAI_API_KEY", KEY)
    monkeypatch.setenv("UNRELATED_SECRET", "must-stay-private")
    script = tmp_path / "probe.py"
    script.write_text(
        "import os, json\n"
        "assert 'UNRELATED_SECRET' not in os.environ\n"
        "present = int('CGV_OPENAI_API_KEY' in os.environ)\n"
        "print(json.dumps({'patch': '', 'input_tokens': present}))",
        encoding="utf-8",
    )
    request = Request(**INPUT)
    isolated = CommandGenerator(command(script))
    allowed = CommandGenerator(command(script), pass_env=("CGV_OPENAI_API_KEY",))
    assert isolated.generate(request, timeout=5).input_tokens == 0
    assert allowed.generate(request, timeout=5).input_tokens == 1


def test_paired_runner_with_http_adapter(endpoint, tmp_path, monkeypatch):
    manifest = make_repo(tmp_path)
    monkeypatch.setenv("CGV_OPENAI_API_KEY", KEY)
    output = tmp_path / "report.json"
    endpoint.body = completion(f"```diff\n{PATCH}```")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.agent_eval",
            "--manifest",
            str(manifest),
            "--agent-cmd",
            command(Path(openai_adapter.__file__).resolve()),
            "--pass-env",
            "CGV_OPENAI_BASE_URL",
            "CGV_OPENAI_API_KEY",
            "--model",
            "fixture",
            "--seeds",
            "17",
            "--token-budgets",
            "100",
            "--output",
            str(output),
        ],
        capture_output=True,
        timeout=120,
        check=True,
    )
    assert KEY.encode() not in result.stdout + result.stderr + output.read_bytes()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert len(endpoint.calls) == len(report["results"]) == 3
    query = report["tasks"][0]["issue_description"]
    for row, (_, headers, body) in zip(report["results"], endpoint.calls, strict=True):
        assert headers["Authorization"] == f"Bearer {KEY}"
        assert body["messages"] == [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query + "\n\n" + row["code_slice"]},
        ]
        [attempt] = row["attempts"]
        assert attempt["status"] == "passed" and attempt["paired"]
        assert attempt["reported_generation_sec"] > 0 and attempt["patch"] == PATCH
    for summary in report["summary"]:
        assert summary["paired_repair_rate"] == summary["paired_tasks"] == 1
        assert summary["input_tokens"] == 84 and summary["output_tokens"] == 39
