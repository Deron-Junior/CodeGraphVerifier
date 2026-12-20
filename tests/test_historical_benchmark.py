"""A real two-commit repository with a dirty working tree and hidden test blobs."""

import difflib
import json
import os
import subprocess
import sys
from math import ceil
from pathlib import Path

import pytest

from benchmarks import historical
from benchmarks.historical import run_historical
from benchmarks.run_benchmark import METHODS

PARENT = '''def charge(grams):
    """Freight billing uses started kilograms."""
    return grams // 1000
'''
FIX = PARENT.replace("grams //", "(grams + 999) //")
REGRESSION = "from cost import charge\n\ndef test_freight():\n    assert charge(1001) == 2\n"


def make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "parcel"
    repo.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        GIT_AUTHOR_NAME="Fixture",
        GIT_COMMITTER_NAME="Fixture",
        GIT_AUTHOR_EMAIL="fixture@example.org",
        GIT_COMMITTER_EMAIL="fixture@example.org",
        GIT_AUTHOR_DATE="2024-01-01T00:00:00Z",
        GIT_COMMITTER_DATE="2024-01-01T00:00:00Z",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
    )

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "core.autocrlf=false", *args], cwd=repo, env=env, text=True
        ).strip()

    def commit(message):
        git("add", ".")
        git("commit", "-qm", message)
        return git("rev-parse", "HEAD")

    git("init", "-q", "-b", "main")
    (repo / "cost.py").write_text(PARENT, encoding="utf-8")
    (repo / "test_api.py").write_text(
        "from cost import charge\n\ndef test_whole():\n    assert charge(3000) == 3\n"
        "\ndef test_started():\n    assert charge(1002) == 2\n",
        encoding="utf-8",
    )
    (repo / "test_changed.py").write_text("def test_old_secret(): pass\n", encoding="utf-8")
    parent = commit("Round parcel rates down")
    (repo / "cost.py").write_text(FIX + "\ndef fix_only_secret(): pass\n", encoding="utf-8")
    (repo / "test_hidden.py").write_text(REGRESSION, encoding="utf-8")
    (repo / "test_changed.py").write_text(
        REGRESSION.replace("test_freight", "test_new_secret"), encoding="utf-8"
    )
    fix = commit("Bill for started kilograms")
    (repo / "cost.py").write_text("def dirty_secret(): pass\n", encoding="utf-8")
    (repo / "untracked.py").write_text("def stray_secret(): pass\n", encoding="utf-8")
    manifest = tmp_path / "cases.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "task_id": "parcel",
                    "repo_path": "parcel",
                    "parent_commit": parent,
                    "fix_commit": fix,
                    "issue_description": "Freight billing misses started kilograms",
                    "reference_symbols": ["cost.charge"],
                    "regression_tests": [
                        "test_hidden.py::test_freight",
                        "test_changed.py::test_new_secret",
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    return manifest


@pytest.fixture
def manifest(tmp_path):
    return make_repo(tmp_path)


def test_parent_only_index_and_slices(manifest, monkeypatch):
    original = historical.retrieve
    seen = []

    def inspect(locator, *args):
        seen.append(set(locator.names))
        root = locator.index.project.root
        assert {file.name for file in root.iterdir()} == {"cost.py", "test_api.py"}
        assert (root / "cost.py").read_text(encoding="utf-8") == PARENT
        return original(locator, *args)

    monkeypatch.setattr(historical, "retrieve", inspect)
    report = run_historical(manifest, [1, 100, 500])
    assert len(seen) == 9
    assert all(
        names
        == {"cost", "cost.charge", "test_api", "test_api.test_whole", "test_api.test_started"}
        for names in seen
    )
    assert report["tasks"][0]["seed_status"] == "missing"
    assert report["tasks"][0]["excluded_test_files"] == ["test_changed.py", "test_hidden.py"]
    assert len(report["by_repository"]) == 1
    assert len(report["misses"]) == 9
    for row in report["results"]:
        assert "secret" not in row["code_slice"]
        assert "test_freight" not in row["code_slice"]
        assert row["chars"] == len(row["code_slice"]) <= row["token_budget"] * 4
        assert row["approx_tokens"] == ceil(row["chars"] / 4)
        assert row["cold_index_sec"] > 0 and row["warm_query_sec"] > 0
        assert row["retrieval_recall_at_k"] == float(row["token_budget"] > 1)
        assert row["test_selection_recall"] == 0
        assert not row["attempts"]


def test_recall_includes_only_top_k_and_visible_tests(manifest):
    task = json.loads(manifest.read_text())[0]
    task.update(
        reference_symbols=["cost.charge", "cost.unavailable"],
        regression_tests=["test_api.py::test_started", "test_hidden.py::test_freight"],
        seed_hint="cost.charge",
    )
    manifest.write_text(json.dumps([task]), encoding="utf-8")
    report = run_historical(manifest, [500], k=1)
    assert report["tasks"][0]["seed_status"] == "resolved"
    assert report["tasks"][0]["searchable_tests"] == ["test_api.py::test_started"]
    assert {row["method"] for row in report["results"]} == set(METHODS)
    graph = next(row for row in report["results"] if row["method"] == "graph_hybrid")
    assert graph["top_k"] == ["cost.charge"]
    assert graph["retrieval_recall_at_k"] == 0.5
    assert graph["selected_tests"] == ["test_api.py::test_started", "test_api.py::test_whole"]
    assert graph["test_selection_recall"] == 0.5


def test_cli_separates_shared_index_and_warm_queries(manifest, tmp_path, monkeypatch, capsys):
    task = json.loads(manifest.read_text())[0]
    task["seed_hint"] = "cost.fix_only_secret"
    manifest.write_text(json.dumps([task]), encoding="utf-8")
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "historical",
            "--manifest",
            str(manifest),
            "--token-budgets",
            "500",
            "--output",
            str(output),
        ],
    )
    clock = iter([0, 10, 11, 12, 14, 16, 20, 23])
    monkeypatch.setattr(historical, "perf_counter", clock.__next__)
    historical.main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["tasks"][0]["seed_status"] == "unknown"
    assert [row["cold_index_sec"] for row in report["summary"]] == [10, 10, 10]
    assert [row["warm_query_sec"] for row in report["summary"]] == [1, 2, 3]
    assert all(row["paired_repair_rate"] is None for row in report["summary"])
    text = capsys.readouterr().out
    assert "Aggregate" in text and "Misses for manual review" in text


def diff(new):
    return "".join(
        difflib.unified_diff(
            PARENT.splitlines(True), new.splitlines(True), "a/cost.py", "b/cost.py"
        )
    )


def test_patch_evaluation(manifest, tmp_path, monkeypatch):
    monkeypatch.setenv("CGV_TEST_TIMEOUT", "2")
    patches = tmp_path / "patches.json"
    patches.write_text(
        json.dumps(
            {
                "parcel": {
                    "graph_hybrid": [
                        {"patch": diff(FIX), "input_tokens": 88, "seed": 0},
                        {"patch": diff(PARENT.replace("grams // 1000", "2")), "seed": 4},
                    ],
                    "text_grep": diff("def charge(:\n"),
                    "lexical_only": diff(
                        FIX.replace(
                            "    return ",
                            "    if grams == 1001:\n        import time\n"
                            "        time.sleep(120)\n    return ",
                        )
                    ),
                }
            }
        ),
        encoding="utf-8",
    )
    report = run_historical(manifest, [500], patches=patches)
    assert len(report["tasks"][0]["validation"]) == 2
    results = {r["method"]: r["attempts"] for r in report["results"]}
    good, regression = results["graph_hybrid"]
    assert good["status"] == "passed" and good["regressions"] == 0
    assert good["regression_suite"]["passed"] == 2 and good["full_suite"]["passed"] == 3
    assert good["paired"] and not regression["paired"]
    assert good["input_tokens"] == 88 and good["total_sec"] >= good["evaluation_sec"] > 0
    assert regression["status"] == "failed" and regression["regressions"] == 1
    assert regression["regression_suite"]["status"] == "passed"
    assert regression["full_suite"]["failed"] == 1
    assert results["text_grep"][0]["status"] == "unparseable"
    timeout = results["lexical_only"][0]
    assert timeout["status"] == "timeout" and timeout["regression_suite"]["timed_out"]
    assert timeout["full_suite"]["status"] == "passed"
    assert report["tasks"][0]["baseline"]["failed"] == 1
    assert all(r["paired_attempts"] == 1 for r in report["summary"])
    graph = next(r for r in report["summary"] if r["method"] == "graph_hybrid")
    assert graph["paired_repair_rate"] == 1 and graph["patch_pass_rate"] == 0.5
    assert (tmp_path / "parcel/cost.py").read_text() == "def dirty_secret(): pass\n"
    assert (tmp_path / "parcel/untracked.py").is_file()


def test_refuse_non_parent_and_bad_paths(manifest):
    task = json.loads(manifest.read_text())[0]
    task["parent_commit"] = task["fix_commit"]
    manifest.write_text(json.dumps([task]), encoding="utf-8")
    with pytest.raises(ValueError, match="direct parent"):
        run_historical(manifest)
    task["regression_tests"] = ["../outside.py::test_escape"]
    manifest.write_text(json.dumps([task]), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid repository path"):
        run_historical(manifest)
