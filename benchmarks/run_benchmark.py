"""Compare offline context retrieval at identical character caps."""

import argparse
import json
import tokenize
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from math import ceil
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from retriever.issue_locator import HybridIssueLocator, SourceChunk, tokenize_text

from .dataset import Case, dataset

BUDGETS = (2000, 4000, 8000)
METHODS = ("text_grep", "lexical_only", "graph_hybrid")
METRICS = ("symbol_recall", "file_recall", "test_recall", "test_precision")


@dataclass(frozen=True)
class Ranking:
    names: list[str]
    # Text baselines propose all visible tests. Graph retrieval has a call-path selector.
    related_tests: list[str] | None = None


@dataclass(frozen=True)
class Selection:
    symbols: list[str]
    files: list[str]
    tests: list[str]
    chars: int


def rank(locator: HybridIssueLocator, issue: str, method: str) -> Ranking:
    """Run one strategy independently so its warm latency can be measured."""
    project = locator.index.project
    if method == "graph_hybrid":
        plan = locator.plan(issue, top_k=3, depth=2)
        return Ranking(plan.names, plan.related_tests)
    if method == "lexical_only":
        lexical = locator.search(issue, top_k=max(1, len(project.symbols)))
        return Ranking([seed["name"] for seed in lexical])
    if method != "text_grep":
        raise ValueError(f"Unknown strategy: {method}")
    terms = set(tokenize_text(issue))
    matches = []
    for symbol in project.symbols.values():
        if symbol.kind != "module":
            continue
        with tokenize.open(project.root / symbol.path) as stream:
            source = stream.read()
        hits = [token for token in tokenize_text(source) if token in terms]
        if hits:
            matches.append((-len(set(hits)), -len(hits), symbol.name))

    return Ranking([name for _, _, name in sorted(matches)])


def rankings(locator: HybridIssueLocator, issue: str) -> dict[str, Ranking]:
    return {method: rank(locator, issue, method) for method in METHODS}


def selection(locator: HybridIssueLocator, chunks: list[SourceChunk]) -> Selection:
    """Credit only full definitions, including definitions inside whole-file chunks."""
    project = locator.index.project
    files, symbols, tests = set(), {}, set()
    chars = 0
    for chunk in chunks:
        origin = project.symbols[chunk.name]
        chars += len(chunk.header) + len(chunk.code)
        if not chunk.code.strip():
            continue
        files.add(origin.path.as_posix())
        with tokenize.open(project.root / origin.path) as stream:
            lines = stream.readlines()
        for name, item in project.symbols.items():
            if (
                item.path != origin.path
                or item.kind == "module"
                or item.line < origin.line
                or item.end_line > origin.end_line
            ):
                continue
            # A header or a clipped final statement cannot count as a definition.
            prefix = "".join(lines[origin.line - 1 : item.end_line]).rstrip()
            if not chunk.code.startswith(prefix):
                continue
            if item.kind in {"function", "method"} and name.rsplit(".", 1)[-1].startswith(
                "test_"
            ):
                tests.add(name)
            else:
                # Dict insertion order preserves chunk rank, then AST declaration order.
                symbols[name] = None
    return Selection(list(symbols), sorted(files), sorted(tests), chars)


def metrics(case: Case, found: Selection) -> dict[str, float]:
    def recall(expected: tuple[str, ...], actual: list[str]) -> float:
        return len(set(expected).intersection(actual)) / len(set(expected))

    hits = set(case.gold_tests).intersection(found.tests)
    return {
        "symbol_recall": recall(case.gold_symbols, found.symbols),
        "file_recall": recall(case.gold_files, found.files),
        "test_recall": recall(case.gold_tests, found.tests),
        "test_precision": len(hits) / len(set(found.tests)) if found.tests else 0.0,
    }


def run_benchmark(budgets: Iterable[int] = BUDGETS) -> dict:
    budgets = tuple(dict.fromkeys(budgets))
    if not budgets or min(budgets) < 0:
        raise ValueError("Provide at least one non-negative budget")
    cases = dataset()
    rows = []
    with TemporaryDirectory(prefix="cgv-benchmark-") as directory:
        for case in cases:
            root = Path(directory) / case.name
            case.write(root)
            locator = HybridIssueLocator(root)
            orders = rankings(locator, case.issue)
            for budget in budgets:
                for method, ranking in orders.items():
                    chunks = locator.slice_sources(ranking.names, budget)
                    visible = selection(locator, chunks)
                    tests = visible.tests
                    if ranking.related_tests is not None:
                        tests = sorted(set(tests).intersection(ranking.related_tests))
                    found = Selection(
                        sorted(visible.symbols), visible.files, tests, visible.chars
                    )
                    if found.chars > budget:
                        raise AssertionError(
                            f"Budget exceeded: {case.name}, {method}, {budget}"
                        )
                    rows.append(
                        {
                            "case": case.name,
                            "max_chars": budget,
                            "method": method,
                            "visible_tests": visible.tests,
                            **asdict(found),
                            **metrics(case, found),
                        }
                    )

    summary = []
    for budget in budgets:
        for method in METHODS:
            group = [r for r in rows if r["max_chars"] == budget and r["method"] == method]
            avg_chars = fmean(r["chars"] for r in group)
            summary.append(
                {
                    "max_chars": budget,
                    "method": method,
                    **{metric: fmean(r[metric] for r in group) for metric in METRICS},
                    "avg_chars": avg_chars,
                    "approx_tokens": ceil(avg_chars / 4),
                }
            )
    return {"case_count": len(cases), "summary": summary, "results": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", nargs="+", type=int, default=BUDGETS, metavar="CHARS")
    parser.add_argument("--output", type=Path, help="Save summary and per-case results as JSON")
    args = parser.parse_args()
    if min(args.budgets) < 0:
        parser.error("budgets must be non-negative")
    report = run_benchmark(args.budgets)
    print(f"Synthetic retrieval | {report['case_count']} cases | macro averages")
    print(
        "max_chars  method         symbol_recall  file_recall  test_recall  "
        "test_precision  avg_chars  approx_tokens"
    )
    for row in report["summary"]:
        print(
            f"{row['max_chars']:9}  {row['method']:13}  "
            f"{row['symbol_recall']:13.1%}  {row['file_recall']:11.1%}  "
            f"{row['test_recall']:11.1%}  {row['test_precision']:14.1%}  "
            f"{row['avg_chars']:9.1f}  {row['approx_tokens']:13}"
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )


if __name__ == "__main__":
    main()
