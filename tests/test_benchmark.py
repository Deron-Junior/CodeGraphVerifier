"""Check the experiment independently of the measured README numbers."""

import json
import sys
from dataclasses import replace
from math import ceil
from pathlib import Path
from statistics import fmean

import networkx as nx
import pytest

from benchmarks.dataset import dataset
from benchmarks.run_benchmark import (
    BUDGETS,
    METHODS,
    METRICS,
    Selection,
    main,
    metrics,
    rankings,
    run_benchmark,
    selection,
)
from mcp_server.sandbox import run_tests
from retriever.issue_locator import HybridIssueLocator


@pytest.fixture(scope="module")
def report():
    return run_benchmark()


def test_reproducibility(report):
    assert dataset() == dataset()
    assert len({c.name for c in dataset()}) == report["case_count"]
    assert report == run_benchmark()


@pytest.mark.parametrize("case", dataset(), ids=lambda c: c.name)
def test_gold_labels_and_call_distance(case, tmp_path: Path):
    root = tmp_path / case.name
    case.write(root)
    index = HybridIssueLocator(root).index
    assert not index.project.errors
    symbols = index.project.symbols
    expected = (*case.gold_symbols, *case.gold_tests)
    assert {symbols[name].path.as_posix() for name in expected} == set(case.gold_files)
    calls = nx.DiGraph((u, v) for u, v, key in index.graph.edges(keys=True) if key == "calls")
    for test in case.gold_tests:
        path = nx.shortest_path(calls, test, case.gold_symbols[0])
        assert len(path) - 1 == case.hops
        if case.hops == 3:
            for name in path[:2]:
                text = (root / symbols[name].path).read_text(encoding="utf-8")
                assert path[-1].split(".")[-1] not in text

    # These are intentionally buggy inputs. Only the labelled regressions should fail.
    result = run_tests(root)
    assert result["exit_code"] == 1 and not result["errors"], result
    assert result["failed"] == len(case.gold_tests)
    for name in case.gold_tests:
        node_id = name.rsplit(".", 1)[0].replace(".", "/") + ".py::" + name.split(".")[-1]
        assert f"FAILED {node_id}" in result["error_log"]


def test_strict_budget_and_production_slice_parity(tmp_path: Path):
    for case in dataset():
        root = tmp_path / case.name
        case.write(root)
        locator = HybridIssueLocator(root)
        orders = rankings(locator, case.issue)
        assert set(orders) == set(METHODS)
        for limit in (0, 1, 41, 237, *BUDGETS):
            for method, ranking in orders.items():
                chunks = locator.slice_sources(ranking.names, limit)
                code = "".join(c.header + c.code for c in chunks)
                found = selection(locator, chunks)
                assert found.chars == len(code) <= limit
                if method == "graph_hybrid":
                    assert code == locator.locate(case.issue, max_chars=limit)["code_slice"]


def test_partial_definitions_and_imports_do_not_count(tmp_path: Path):
    case = dataset()[0]
    case.write(tmp_path)
    locator = HybridIssueLocator(tmp_path)
    test = case.gold_tests[0]
    full = locator.slice_sources([test], 1000)
    assert selection(locator, full).tests == [test]
    clipped = replace(full[0], code=full[0].code[:-1])
    assert not selection(locator, [clipped]).tests
    store = selection(locator, locator.slice_sources(["store"], 1000))
    assert store.symbols == ["store.checkout"]


def test_metrics_use_sets_and_handle_empty_predictions():
    case = replace(
        dataset()[0],
        gold_symbols=("a", "b"),
        gold_files=("a.py", "b.py", "c.py"),
        gold_tests=("t", "u"),
    )
    found = Selection(["a", "a"], ["b.py"], ["t", "t", "x", "y"], 100)
    assert metrics(case, found) == {
        "symbol_recall": 0.5,
        "file_recall": 1 / 3,
        "test_recall": 0.5,
        "test_precision": 1 / 3,
    }
    assert metrics(case, Selection([], [], [], 0)) == dict.fromkeys(METRICS, 0.0)


def test_summary_and_call_path_filter(report):
    assert len(report["summary"]) == len(BUDGETS) * len(METHODS)
    for summary in report["summary"]:
        rows = [
            r
            for r in report["results"]
            if r["max_chars"] == summary["max_chars"] and r["method"] == summary["method"]
        ]
        assert len(rows) == len(dataset())
        assert all(r["chars"] <= r["max_chars"] for r in rows)
        assert all(set(r["tests"]) <= set(r["visible_tests"]) for r in rows)
        for key in METRICS:
            assert summary[key] == fmean(r[key] for r in rows)
        assert summary["avg_chars"] == fmean(r["chars"] for r in rows)
        assert summary["approx_tokens"] == ceil(summary["avg_chars"] / 4)

    parcel = next(
        r
        for r in report["results"]
        if r["case"] == "parcel_rounding" and r["method"] == "graph_hybrid"
    )
    assert "tests.test_freight.test_parcel_rate_export" in parcel["visible_tests"]
    assert parcel["tests"] == ["tests.test_store.test_large_order"]


@pytest.mark.parametrize("budget", BUDGETS)
def test_multihop_test_recall_beats_grep(report, budget):
    names = {c.name for c in dataset() if c.hops >= 2}

    def recall(method):
        return fmean(
            row["test_recall"]
            for row in report["results"]
            if row["case"] in names and row["method"] == method and row["max_chars"] == budget
        )

    assert recall("graph_hybrid") > recall("text_grep")


def test_cli_json(tmp_path, monkeypatch, capsys):
    output = tmp_path / "nested" / "results.json"
    monkeypatch.setattr(
        sys, "argv", ["benchmark", "--budgets", "0", "121", "--output", str(output)]
    )
    main()
    assert json.loads(output.read_text(encoding="utf-8")) == run_benchmark([0, 121])
    table = capsys.readouterr().out
    assert all(field in table for field in (*METHODS, *METRICS, "avg_chars", "approx_tokens"))
