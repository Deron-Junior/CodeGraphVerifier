"""Offline, paired retrieval and optional patch evaluation on pinned Git revisions."""

import argparse
import ast
import json
import os
import platform
import shutil
from collections.abc import Callable
from importlib.metadata import version
from math import ceil
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

from retriever.issue_locator import HybridIssueLocator

from ._historical_git import export, git, relative_path, tree
from ._patches import evaluate_patch, verify
from .run_benchmark import METHODS, rank, selection

MANIFEST = Path(__file__).with_name("historical_cases.json")
BUDGETS = (500, 1000, 2000)
CHARS_PER_TOKEN = 4
type Commit = Annotated[str, Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")]


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: str = Field(min_length=1)
    repo_path: Path
    parent_commit: Commit
    fix_commit: Commit
    issue_description: str = Field(min_length=1)
    reference_symbols: list[str] = Field(min_length=1)
    regression_tests: list[str] = Field(min_length=1)
    seed_hint: str | None = None
    test_origin: Literal["existing", "added_in_fix"] | None = None

    @field_validator("regression_tests")
    @classmethod
    def validate_targets(cls, targets: list[str]) -> list[str]:
        for target in targets:
            file, *parts = target.split("::")
            if (
                relative_path(file).suffix != ".py"
                or not parts
                or not parts[-1].startswith("test_")
                or any(not part for part in parts)
            ):
                raise ValueError(f"Expected a relative pytest node ID: {target}")
        return targets


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    patch: str
    token_budget: int | None = Field(default=None, gt=0)
    seed: int = 0
    input_tokens: int | None = Field(default=None, ge=0)
    generation_sec: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class GeneratedProposal(Proposal):
    output_tokens: int | None = Field(default=None, ge=0)
    reported_generation_sec: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    generation_failure: Literal["timeout", "unparseable", "failed"] | None = None


type Generate = Callable[[str, str], list[GeneratedProposal]]


def load_tasks(path: Path) -> list[Task]:
    tasks = TypeAdapter(list[Task]).validate_json(path.read_bytes())
    if not tasks or len({t.task_id for t in tasks}) != len(tasks):
        raise ValueError("Provide non-empty tasks with unique task_id values")
    for task in tasks:
        task.repo_path = (path.parent / task.repo_path).resolve(strict=True)
    return tasks


def _proposals(path: Path | None, tasks: list[Task], budgets: tuple[int, ...]) -> dict:
    by_key = {}
    if path is None:
        return by_key
    records = json.loads(path.read_text(encoding="utf-8"))
    for task_id, methods in records.items():
        if task_id not in {task.task_id for task in tasks}:
            raise ValueError(f"Unknown task: {task_id}")
        for method, entries in methods.items():
            if method not in METHODS:
                raise ValueError(f"Unknown method: {method}")
            for item in entries if isinstance(entries, list) else [entries]:
                proposal = Proposal(patch=item) if isinstance(item, str) else Proposal(**item)
                if proposal.token_budget and proposal.token_budget not in budgets:
                    raise ValueError("Proposal budget is outside the requested budgets")
                for budget in (proposal.token_budget,) if proposal.token_budget else budgets:
                    key = (task_id, method, budget)
                    group = by_key.setdefault(key, [])
                    if any(p.seed == proposal.seed for p in group):
                        raise ValueError(f"Duplicate proposal seed for {key}")
                    group.append(proposal)
    if not by_key:
        raise ValueError("No candidate patches supplied")
    return by_key


def _node_id(locator: HybridIssueLocator, name: str) -> str:
    symbol = locator.index.project.symbols[name]
    parts = name.removeprefix(symbol.module + ".").replace(".", "::")
    return f"{symbol.path.as_posix()}::{parts}"


def retrieve(locator: HybridIssueLocator, query: str, method: str, budget: int, k: int) -> dict:
    """The retriever receives neither fix contents nor reference labels."""
    start = perf_counter()
    order = rank(locator, query, method)
    chunks = locator.slice_sources(order.names, budget * CHARS_PER_TOKEN)
    code = "".join(c.header + c.code for c in chunks)
    elapsed = perf_counter() - start
    visible = selection(locator, chunks)
    if len(code) > budget * CHARS_PER_TOKEN or len(code) != visible.chars:
        raise AssertionError("Invalid source budget")
    selected = set(visible.tests)
    if order.related_tests is not None:
        selected.intersection_update(order.related_tests)
    return {
        "warm_query_sec": elapsed,
        "chars": len(code),
        "approx_tokens": ceil(len(code) / CHARS_PER_TOKEN),
        "top_k": visible.symbols[:k],
        "selected_tests": sorted(_node_id(locator, name) for name in selected),
        "code_slice": code,
    }


def _score(task: Task, row: dict) -> dict:
    symbols = set(task.reference_symbols)
    tests = set(task.regression_tests)
    missing = sorted(symbols.difference(row["top_k"]))
    missed = sorted(t for t in tests if t.split("[", 1)[0] not in row["selected_tests"])
    return {
        "retrieval_recall_at_k": (len(symbols) - len(missing)) / len(symbols),
        "test_selection_recall": (len(tests) - len(missed)) / len(tests),
        "missing_symbols": missing,
        "missing_tests": missed,
    }


def _validate(task: Task, parent: Path, fix: Path, hidden: Path) -> list[dict]:
    """Require an actual test failure, not a collection error, skip or timeout."""
    check = hidden.parent / "validation" / parent.name
    shutil.copytree(parent, check)
    shutil.copytree(hidden, check, dirs_exist_ok=True)
    outcomes = []
    for target in task.regression_tests:
        before = verify(check, [target])
        after = verify(fix, [target])
        if not (
            before["exit_code"] == 1
            and before["failed"]
            and not before["errors"]
            and after["status"] == "passed"
            and after["passed"]
            and not after["skipped"]
        ):
            raise ValueError(f"Unverified regression {target}: {before} -> {after}")
        outcomes.append({"test": target, "parent": before, "fix": after})
    return outcomes


def _test_origin(task: Task, original: dict, hidden: set[str]) -> str:
    """Check individual test names in changed parent files without indexing those files."""
    definitions = {}
    origins = set()
    for target in task.regression_tests:
        path, *parts = target.split("[", 1)[0].split("::")
        exists = path in original
        if exists and path in hidden:
            if path not in definitions:
                blob = git(task.repo_path, "cat-file", "blob", original[path][1])
                definitions[path] = ast.parse(blob, filename=path)
            scope = definitions[path]
            for name in parts:
                scope = next(
                    (
                        node
                        for node in scope.body
                        if isinstance(
                            node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
                        )
                        and node.name == name
                    ),
                    None,
                )
                if scope is None:
                    exists = False
                    break
        origins.add("existing" if exists else "added_in_fix")
    if len(origins) != 1:
        raise ValueError(f"{task.task_id}: split existing and added tests into separate tasks")
    origin = origins.pop()
    if task.test_origin and task.test_origin != origin:
        raise ValueError(f"{task.task_id}: test_origin conflicts with parent definitions")
    return origin


def _run_task(task, budgets, k, proposals, validate, work, generate: Generate | None):
    repo = task.repo_path
    parents = git(repo, "rev-list", "--parents", "-1", task.fix_commit).decode().split()[1:]
    if task.parent_commit not in parents:
        raise ValueError(f"{task.task_id}: expected a direct parent of fix_commit")
    original = tree(repo, task.parent_commit)
    fixed = tree(repo, task.fix_commit)
    tests = {t.split("::")[0] for t in task.regression_tests}
    if not tests <= fixed.keys():
        raise ValueError(f"Missing regression files: {tests - fixed.keys()}")
    # Compare object IDs only. Omit even the parent versions of changed test files.
    hidden = {path for path in tests if original.get(path) != fixed[path]}
    origin = None
    if generate is not None or task.test_origin:
        origin = _test_origin(task, original, hidden)
    corpus = work / "retrieval" / repo.name
    export(repo, {p: blob for p, blob in original.items() if p not in hidden}, corpus)
    start = perf_counter()
    locator = HybridIssueLocator(corpus)
    cold = perf_counter() - start
    project = locator.index.project
    hint = task.seed_hint
    seed_status = (
        "missing" if not hint else "resolved" if hint in project.symbols else "unknown"
    )
    query = task.issue_description + (f"\n{hint}" if seed_status == "resolved" else "")
    eligible = {
        _node_id(locator, name)
        for name, symbol in project.symbols.items()
        if symbol.kind in {"function", "method"} and name.rsplit(".", 1)[-1].startswith("test_")
    }
    info = {
        "task_id": task.task_id,
        "repo": str(repo),
        "parent_commit": task.parent_commit,
        "fix_commit": task.fix_commit,
        "seed_hint": hint,
        "seed_status": seed_status,
        "issue_description": task.issue_description,
        "reference_symbols": task.reference_symbols,
        "regression_tests": task.regression_tests,
        "searchable_tests": [
            t for t in task.regression_tests if t.split("[", 1)[0] in eligible
        ],
        "excluded_test_files": sorted(hidden),
        "index_errors": {path.as_posix(): error for path, error in project.errors.items()},
        "cold_index_sec": cold,
    }
    rows = []
    for budget in budgets:
        for method in METHODS:
            result = retrieve(locator, query, method, budget, k)
            rows.append(
                {
                    "task_id": task.task_id,
                    "repo": str(repo),
                    "method": method,
                    "token_budget": budget,
                    "max_chars": budget * CHARS_PER_TOKEN,
                    "cold_index_sec": cold,
                    **result,
                    **_score(task, result),
                    "attempts": [],
                }
            )

    if generate is not None:
        info["test_origin"] = origin
        # Never pass the task, row, labels, paths or strategy to the generator.
        proposals = {}
        for row in rows:
            row["test_origin"] = origin
            key = (task.task_id, row["method"], row["token_budget"])
            proposals[key] = generate(query, row["code_slice"])

    # Only the evaluation phase materializes fix blobs, outside the retrieval directory.
    evaluate = any(key[0] == task.task_id for key in proposals)
    if validate or evaluate:
        parent = work / "parent" / repo.name
        fix = work / "fix" / repo.name
        overlay = work / "hidden"
        export(repo, original, parent)
        export(repo, fixed, fix)
        export(repo, {path: fixed[path] for path in tests}, overlay)
        if origin == "existing" and hidden:
            for target in task.regression_tests:
                if target.split("::")[0] in hidden:
                    before = verify(parent, [target])
                    if before["exit_code"] != 1 or not before["failed"] or before["errors"]:
                        raise ValueError(
                            f"Existing test must also fail without overlay: {target}"
                        )
        info["validation"] = _validate(task, parent, fix, overlay)
        if evaluate:
            baseline = verify(parent)
            if baseline["exit_code"] not in (0, 1, 5) or baseline["errors"]:
                raise ValueError(f"Cannot establish suite baseline: {baseline}")
            info["baseline"] = baseline
            for row in rows:
                key = (task.task_id, row["method"], row["token_budget"])
                for proposal in proposals.get(key, []):
                    if isinstance(proposal, GeneratedProposal) and proposal.generation_failure:
                        attempt = {
                            "status": proposal.generation_failure,
                            "evaluation_sec": 0.0,
                            "regressions": None,
                            "new_failures": None,
                            "full_suite": None,
                            "regression_suite": None,
                        }
                    else:
                        attempt = evaluate_patch(
                            parent, overlay, task.regression_tests, proposal.patch, baseline
                        )
                    if isinstance(proposal, GeneratedProposal):
                        attempt.update(proposal.model_dump(exclude={"token_budget"}))
                    attempt.update(
                        seed=proposal.seed,
                        input_tokens=proposal.input_tokens,
                        approx_context_tokens=row["approx_tokens"],
                        generation_sec=proposal.generation_sec,
                        total_sec=row["warm_query_sec"]
                        + attempt["evaluation_sec"]
                        + (proposal.generation_sec or 0),
                    )
                    row["attempts"].append(attempt)
            mark_paired(rows)
    return info, rows


def mark_paired(rows: list[dict]) -> None:
    """Intersect seed IDs independently for each task and budget."""
    seeds = {}
    for row in rows:
        key = row["task_id"], row["token_budget"]
        group = seeds.setdefault(key, {method: set() for method in METHODS})
        group[row["method"]].update(a["seed"] for a in row["attempts"])
    for row in rows:
        common = set.intersection(*seeds[row["task_id"], row["token_budget"]].values())
        for attempt in row["attempts"]:
            attempt["paired"] = attempt["seed"] in common


def _agent_metrics(rows: list[dict], attempts: list[dict]) -> dict:
    existing = [r["test_selection_recall"] for r in rows if r["test_origin"] == "existing"]
    result = {
        "existing_tasks": len(existing),
        "added_in_fix_tasks": len(rows) - len(existing),
        "test_selection_recall": fmean(existing) if existing else None,
    }
    for name in ("regressions", "input_tokens", "output_tokens", "generation_sec", "total_sec"):
        values = [a[name] for a in attempts if a.get(name) is not None]
        result[name] = fmean(values) if values else None
        result[f"{name}_count"] = len(values)
    return result


def _summary(rows: list[dict], repo: str | None) -> list[dict]:
    summary = []
    for budget, method in dict.fromkeys((r["token_budget"], r["method"]) for r in rows):
        group = [r for r in rows if r["token_budget"] == budget and r["method"] == method]
        attempts = [a for r in group for a in r["attempts"]]
        paired = [a for a in attempts if a["paired"]]
        # A task with more paired seeds gets the same weight as every other task.
        task_rates = []
        for row in group:
            outcomes = [a["status"] == "passed" for a in row["attempts"] if a["paired"]]
            if outcomes:
                task_rates.append(fmean(outcomes))
        summary.append(
            {
                "repo": repo,
                "token_budget": budget,
                "method": method,
                "tasks": len(group),
                **{
                    metric: fmean(r[metric] for r in group)
                    for metric in (
                        "retrieval_recall_at_k",
                        "test_selection_recall",
                        "cold_index_sec",
                        "warm_query_sec",
                        "approx_tokens",
                    )
                },
                "attempts": len(attempts),
                "paired_attempts": len(paired),
                "paired_tasks": len(task_rates),
                "paired_repair_rate": fmean(task_rates) if task_rates else None,
                "paired_patch_pass_rate": fmean(a["status"] == "passed" for a in paired)
                if paired
                else None,
                "patch_pass_rate": fmean(a["status"] == "passed" for a in attempts)
                if attempts
                else None,
                **(_agent_metrics(group, attempts) if "test_origin" in group[0] else {}),
            }
        )
    return summary


def run_historical(
    manifest: Path = MANIFEST,
    token_budgets=BUDGETS,
    k: int = 5,
    *,
    patches: Path | None = None,
    validate: bool = False,
    generate: Generate | None = None,
) -> dict:
    if patches is not None and generate is not None:
        raise ValueError("Choose supplied patches or a generator")
    budgets = tuple(dict.fromkeys(token_budgets))
    if not budgets or min(budgets) <= 0 or k <= 0:
        raise ValueError("Token budgets and k must be positive")
    tasks = load_tasks(Path(manifest))
    proposals = _proposals(patches, tasks, budgets)
    details, rows, misses = [], [], []
    for task in tasks:
        with TemporaryDirectory(prefix="cgv-history-") as tmp:
            info, results = _run_task(
                task, budgets, k, proposals, validate, Path(tmp), generate
            )
        details.append(info)
        rows.extend(results)
        for row in results:
            if row["missing_symbols"] or row["missing_tests"]:
                misses.append(
                    {
                        key: row[key]
                        for key in (
                            "task_id",
                            "method",
                            "token_budget",
                            "missing_symbols",
                            "missing_tests",
                        )
                    }
                )
    repos = sorted({row["repo"] for row in rows})
    return {
        "python": platform.python_version(),
        "versions": {
            p: version(p)
            for p in (
                "networkx",
                "rank-bm25",
                "scikit-learn",
                "numpy",
                "pytest",
                "mcp",
                "pydantic",
            )
        },
        "k": k,
        "chars_per_token": CHARS_PER_TOKEN,
        "timeout_sec": int(os.getenv("CGV_TEST_TIMEOUT", "60")),
        "tasks": details,
        "results": rows,
        "misses": misses,
        "by_repository": {
            repo: _summary([r for r in rows if r["repo"] == repo], repo) for repo in repos
        },
        "summary": _summary(rows, None),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--token-budgets", nargs="+", type=int, default=BUDGETS)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--validate", action="store_true", help="Execute trusted regression tests"
    )
    parser.add_argument("--patches", type=Path, help="Evaluate trusted proposed diffs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_historical(
        args.manifest, args.token_budgets, args.k, patches=args.patches, validate=args.validate
    )
    for task in report["tasks"]:
        print(
            task["task_id"],
            "seed:",
            task["seed_status"],
            "validated:",
            len(task.get("validation", [])),
            "searchable tests:",
            f"{len(task['searchable_tests'])}/{len(task['regression_tests'])}",
            "errors:",
            len(task["index_errors"]),
        )
    for label, rows in [*report["by_repository"].items(), ("Aggregate", report["summary"])]:
        print(f"\n{label}")
        print(
            f"tokens method         n  recall@{args.k} tests  cold(s) warm(s) "
            "~tokens paired repair"
        )
        for r in rows:
            rate = r["paired_repair_rate"]
            print(
                f"{r['token_budget']:6} {r['method']:13} {r['tasks']:2} "
                f"{r['retrieval_recall_at_k']:8.1%} {r['test_selection_recall']:6.1%} "
                f"{r['cold_index_sec']:7.4f} {r['warm_query_sec']:7.4f} "
                f"{r['approx_tokens']:7.1f} {r['paired_tasks']:6}",
                "-" if rate is None else f"{rate:.1%}",
            )
    if args.patches:
        print("\nTask method budget seed status regressions input_tokens total(s)")
        for row in report["results"]:
            for attempt in row["attempts"]:
                print(
                    row["task_id"],
                    row["method"],
                    row["token_budget"],
                    attempt["seed"],
                    attempt["status"],
                    attempt["regressions"],
                    attempt["input_tokens"],
                    f"{attempt['total_sec']:.3f}",
                )
    print("\nMisses for manual review")
    for miss in report["misses"]:
        print(
            miss["task_id"],
            miss["method"],
            miss["token_budget"],
            *miss["missing_symbols"],
            *miss["missing_tests"],
        )
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )


if __name__ == "__main__":
    main()
