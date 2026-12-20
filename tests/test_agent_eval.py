"""Paired seed accounting and real agent stdin, Git and pytest boundaries."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from historical_fixture import FIX, PARENT, diff, make_repo

from benchmarks.agent_eval import (
    SYSTEM_PROMPT,
    CommandGenerator,
    Request,
    _generate,
    run_agent_eval,
)
from benchmarks.historical import _summary, mark_paired
from benchmarks.run_benchmark import METHODS


def command(script: Path) -> str:
    args = [sys.executable, "-I", str(script)]
    return subprocess.list2cmdline(args) if os.name == "nt" else shlex.join(args)


def test_cli_isolation_and_patch_outcomes(tmp_path):
    manifest = make_repo(tmp_path)
    task = json.loads(manifest.read_text())[0]
    task.update(reference_symbols=["gold.secret_label"], test_origin="added_in_fix")
    manifest.write_text(json.dumps([task]), encoding="utf-8")
    capture = tmp_path / "requests.jsonl"
    script = tmp_path / "fixture agent.py"
    bad = diff(PARENT.replace("grams // 1000", "2"))
    script.write_text(
        f"""import json, pathlib, sys
assert not list(pathlib.Path.cwd().iterdir())
request = json.load(sys.stdin.buffer)
with open({str(capture)!r}, "a", encoding="utf-8") as log:
    print(json.dumps(request), file=log)
patches = {{7: {diff(FIX)!r}, 8: {bad!r}, 9: "broken diff"}}
print(json.dumps(dict(patch=patches[request["seed"]], input_tokens=42,
                      output_tokens=17, generation_sec=0.01)))
""",
        encoding="utf-8",
    )
    output = tmp_path / "out.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.agent_eval",
            "--agent-cmd",
            command(script),
            "--model",
            "fixture-1",
            "--seeds",
            "7",
            "8",
            "9",
            "--token-budgets",
            "100",
            "--manifest",
            str(manifest),
            "--output",
            str(output),
            "--timeout",
            "10",
        ],
        check=True,
        timeout=120,
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    requests = [json.loads(line) for line in capture.read_text(encoding="utf-8").splitlines()]
    assert len(requests) == 9
    assert report["experiment"]["generation_timeout_sec"] == 10
    for i, row in enumerate(report["results"]):
        for seed, request in zip((7, 8, 9), requests[i * 3 : i * 3 + 3], strict=True):
            assert request == {
                "model": "fixture-1",
                "seed": seed,
                "system_prompt": SYSTEM_PROMPT,
                "query": task["issue_description"],
                "code_slice": row["code_slice"],
            }
            assert 0 < len(request["code_slice"]) <= 400
            raw = json.dumps(request)
            for forbidden in (
                "reference_symbols",
                "regression_tests",
                "secret",
                "test_hidden",
                "test_changed",
                "test_freight",
                "1001",
                "999",
                tmp_path.name,
                task["fix_commit"],
            ):
                assert forbidden not in raw
        good, regression, broken = row["attempts"]
        assert good["status"] == "passed" and good["patch"] == diff(FIX)
        assert good["generation_sec"] > 0 and good["reported_generation_sec"] == 0.01
        assert good["input_tokens"] == 42 and good["output_tokens"] == 17
        assert good["total_sec"] == pytest.approx(
            row["warm_query_sec"] + good["generation_sec"] + good["evaluation_sec"]
        )
        assert regression["status"] == "failed" and regression["regressions"] == 1
        assert regression["regression_suite"]["status"] == "passed"
        assert broken["status"] == "unparseable"
    for summary in report["summary"]:
        assert summary["test_selection_recall"] is None
        assert summary["paired_tasks"] == 1 and summary["paired_repair_rate"] == 1 / 3
        assert summary["regressions"] == 0.5 and summary["regressions_count"] == 2
        assert summary["input_tokens"] == 42


def test_mock_existing_and_origin_validation(tmp_path):
    manifest = make_repo(tmp_path)
    task = json.loads(manifest.read_text())[0]
    task["test_origin"] = "existing"
    manifest.write_text(json.dumps([task]), encoding="utf-8")
    with pytest.raises(ValueError, match="test_origin"):
        run_agent_eval(manifest)
    task["regression_tests"] = ["test_changed.py::test_new_secret"]
    manifest.write_text(json.dumps([task]), encoding="utf-8")
    with pytest.raises(ValueError, match="test_origin"):
        run_agent_eval(manifest)
    task["regression_tests"].append("test_api.py::test_started")
    manifest.write_text(json.dumps([task]), encoding="utf-8")
    with pytest.raises(ValueError, match="split existing"):
        run_agent_eval(manifest)
    task["regression_tests"] = ["test_api.py::test_started"]
    manifest.write_text(json.dumps([task]), encoding="utf-8")
    report = run_agent_eval(manifest, token_budgets=(500,), seeds=(17,))
    assert report["experiment"]["model"] == "offline-mock"
    graph = next(r for r in report["summary"] if r["method"] == "graph_hybrid")
    assert graph["test_selection_recall"] == 1 and graph["existing_tasks"] == 1
    assert graph["paired_repair_rate"] == 1 and graph["input_tokens"] is None
    with pytest.raises(ValueError, match="distinct seeds"):
        run_agent_eval(manifest, seeds=(17, 17))


def test_unpaired_seeds_and_existing_denominator():
    rows = []
    for task, origin in [("a", "existing"), ("b", "added_in_fix")]:
        for method in METHODS:
            seeds = [1] if task == "a" else [1, 2]
            if method == "text_grep":
                seeds.append(3)
            rows.append(
                dict(
                    task_id=task,
                    token_budget=100,
                    method=method,
                    test_origin=origin,
                    attempts=[
                        dict(seed=s, status="passed" if task == "a" and s == 1 else "failed")
                        for s in seeds
                    ],
                    test_selection_recall=float(task == "a"),
                    cold_index_sec=1,
                    warm_query_sec=2,
                    approx_tokens=10,
                    retrieval_recall_at_k=1,
                )
            )
    mark_paired(rows)
    summary = _summary(rows, None)
    for row in summary:
        assert row["paired_tasks"] == 2 and row["paired_attempts"] == 3
        assert row["paired_repair_rate"] == 0.5
        assert row["patch_pass_rate"] == (1 / 5 if row["method"] == "text_grep" else 1 / 3)
        assert row["test_selection_recall"] == 1
        assert row["existing_tasks"] == row["added_in_fix_tasks"] == 1


@pytest.mark.parametrize(
    ("code", "failure"),
    [
        ("import time; time.sleep(20)", "timeout"),
        ("print('invalid JSON')", "unparseable"),
        ("raise SystemExit(2)", "failed"),
    ],
)
def test_command_failures_are_observed_attempts(tmp_path, code, failure):
    script = tmp_path / "bad.py"
    script.write_text(code, encoding="utf-8")
    request = Request("fixture", 42, SYSTEM_PROMPT, "query", "slice")
    attempt = _generate(CommandGenerator(command(script)), request, timeout=1)
    assert attempt.seed == 42 and attempt.generation_failure == failure
    assert attempt.generation_sec > 0 and attempt.input_tokens is None
