"""Lexical issue retrieval and graph-guided source selection, entirely offline."""

import re
import tokenize
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import TypedDict

import networkx as nx

# Load native dependencies before FastMCP starts its blocking stdin reader on Windows.
from rank_bm25 import BM25Plus
from sklearn.feature_extraction.text import TfidfVectorizer

from analyzer import DependencyGraph
from analyzer.ast_parser import Symbol

from .context import Impact, describe_impact

# Protect plural acronyms before camel-case splitting. The final s must end a word part.
_PLURAL_ACRONYM = re.compile(r"(?<![A-Z])[A-Z]{2,}s(?![a-z])")
_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORD = re.compile(r"[^\W_]+")
_STOP_WORDS = (
    "a an and are as at be by for from in is it of on or that the this to was when with "
    "after before during since until first later still using several "
    "self cls py src и в во из к на не по при с что это"
)
_STOP = frozenset(_STOP_WORDS.split())


def tokenize_text(text: str) -> list[str]:
    text = _PLURAL_ACRONYM.sub(lambda match: f" {match[0].lower()} ", text)
    words = _WORD.findall(_BOUNDARY.sub(" ", text).casefold())
    return [word for word in words if word not in _STOP]


def _document(symbol: Symbol) -> list[str]:
    signature = [symbol.returns, *symbol.bases, *symbol.decorators]
    for param in symbol.parameters:
        signature.extend((param.name, param.annotation, param.default))
    # A local identifier carries more weight than a shared path component.
    local = symbol.name.rsplit(".", 1)[-1]
    fields = [local, local, symbol.name, symbol.path.as_posix(), *signature, symbol.docstring]
    return tokenize_text(" ".join(filter(None, fields)))


class Seed(TypedDict):
    name: str
    score: float


class BugContext(TypedDict):
    seeds: list[Seed]
    code_slice: str
    impact: Impact
    related_tests: list[str]


@dataclass(frozen=True)
class RetrievalPlan:
    seeds: list[Seed]
    impact: Impact
    related_tests: list[str]
    names: list[str]


@dataclass(frozen=True)
class SourceChunk:
    """Source prefix with an exact origin, even when the budget cuts a line short."""

    name: str
    header: str
    code: str


class HybridIssueLocator:
    """Reuse a fitted index across queries on the same repository snapshot."""

    def __init__(
        self, index: DependencyGraph | str | Path, *, cache_dir: str | Path | None = None
    ):
        if isinstance(index, DependencyGraph):
            if cache_dir is not None:
                raise ValueError("Configure cache_dir when constructing the graph")
            self.index = index
        else:
            self.index = DependencyGraph.from_directory(index, cache_dir=cache_dir)
        self._snapshot = None
        self._fit()

    def refresh(self) -> bool:
        """Refresh graph edges, fitting lexical models only if indexed terms changed."""
        self.index.refresh()
        if self._snapshot is self.index.graph:
            return False
        self._fit()
        return True

    def _fit(self) -> None:
        names = sorted(self.index.project.symbols)
        documents = [_document(self.index.project.symbols[name]) for name in names]
        if self._snapshot is not None and names == self.names and documents == self._documents:
            self._snapshot = self.index.graph
            return
        self.names, self._documents = names, documents
        self._snapshot = self.index.graph
        self._bm25 = self._vectorizer = self._matrix = None
        if not any(documents):
            return

        # No delta bonus for absent terms. IDF stays positive even on tiny projects.
        self._bm25 = BM25Plus(documents, delta=0)
        self._vectorizer = TfidfVectorizer(analyzer=str.split, sublinear_tf=True, norm="l2")
        self._matrix = self._vectorizer.fit_transform(" ".join(doc) for doc in documents)

    def search(self, issue_description: str, top_k: int = 5) -> list[Seed]:
        """Rank matching symbols by equally weighted, peak-normalized lexical scores."""
        matches, _ = self._rank(issue_description, top_k)
        return matches

    def _rank(self, issue_description: str, top_k: int) -> tuple[list[Seed], dict[str, float]]:
        """Return the public shortlist and unrounded scores for every positive match."""
        if self._snapshot is not self.index.graph:
            self._fit()  # A shared graph may have been refreshed by another caller.
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if self._bm25 is None:
            return [], {}
        # BM25 scans the corpus once per term. Discard unknown words from long reports.
        terms = [
            term
            for term in dict.fromkeys(tokenize_text(issue_description))
            if term in self._vectorizer.vocabulary_
        ]
        if not terms:
            return [], {}
        query = self._vectorizer.transform([" ".join(terms)])
        # Both operands have unit L2 norm, so this sparse dot product is cosine similarity.
        cosine = (self._matrix @ query.T).toarray().ravel()
        bm25 = self._bm25.get_scores(terms)
        scores = 0.5 * (bm25 / bm25.max() + cosine / cosine.max())
        by_name = {self.names[i]: float(scores[i]) for i in scores.nonzero()[0]}
        ranked = sorted(by_name, key=lambda n: (-by_name[n], n))
        matches = [Seed(name=n, score=round(by_name[n], 6)) for n in ranked[:top_k]]
        return matches, by_name

    def locate(
        self, issue_description: str, max_chars: int = 8000, *, top_k: int = 3, depth: int = 2
    ) -> BugContext:
        """Expand seeds and return a bounded source slice plus structured graph metadata."""
        if max_chars < 0 or depth < 0:
            raise ValueError("max_chars and depth must be non-negative")
        plan = self.plan(issue_description, top_k=top_k, depth=depth)
        chunks = self.slice_sources(plan.names, max_chars)
        return BugContext(
            seeds=plan.seeds,
            code_slice="".join(chunk.header + chunk.code for chunk in chunks),
            impact=plan.impact,
            related_tests=plan.related_tests,
        )

    def _local_callees(self, seeds: list[str]) -> set[str]:
        """Follow one resolved call to a sibling method or a module-level function."""
        symbols = self.index.project.symbols
        helpers = set()
        for source, target, kind in self.index.graph.out_edges(seeds, keys=True):
            if kind != "calls" or target in seeds:
                continue
            caller, callee = symbols[source], symbols[target]
            local = target.rsplit(".", 1)[-1]
            if local.startswith("__"):
                continue  # Includes implicit constructor edges.
            same_class = callee.kind == "method" and callee.parent == caller.parent
            module_function = callee.kind == "function" and callee.parent == caller.module
            if same_class or module_function:
                helpers.add(target)
        return helpers

    def plan(self, issue_description: str, *, top_k: int = 3, depth: int = 2) -> RetrievalPlan:
        """Expand ranked seeds once so several budgets can reuse the same ordering."""
        # Rank once. Only the first top_k matches drive graph expansion.
        matches, scores = self._rank(issue_description, top_k * 2)
        seeds = matches[:top_k]
        distances: dict[str, int] = {}
        tests: set[str] = set()
        for seed in seeds:
            subgraph = self.index.get_impact_subgraph(seed["name"], depth)
            for name, distance in subgraph.nodes(data="distance"):
                distances[name] = min(distance, distances.get(name, distance))
            tests.update(self.index.find_related_tests(seed["name"]))

        graph = self.index.graph.subgraph(distances).copy()
        nx.set_node_attributes(graph, distances, "distance")
        impact = describe_impact(self.index, graph)
        names = [seed["name"] for seed in seeds]
        # Keep forward-only dependencies out of the reverse impact graph.
        helpers = self._local_callees(names) if depth else set()
        helper_tests: set[str] = set()
        for helper in helpers:
            helper_tests.update(self.index.find_related_tests(helper))
        all_tests = tests | helper_tests
        callers = {
            source for source, _, kind in graph.in_edges(names, keys=True) if kind == "calls"
        }
        # _local_callees already excludes double-underscore names.
        private = {n for n in helpers if n.rsplit(".", 1)[-1].startswith("_")}
        public = helpers - private
        ranks = {s["name"]: i for i, s in enumerate(matches[top_k:])}

        def callee_rank(name: str) -> tuple[int, str]:
            return ranks.get(name, top_k), name

        names.extend(sorted(private, key=callee_rank))
        ranked_tests = sorted(
            all_tests.difference(names),
            key=lambda n: (
                n not in tests,
                not (scores.get(n, 0.0) > 0),
                -scores.get(n, 0.0),
                distances.get(n, depth + 1),
                n,
            ),
        )
        # Keep caller positions, but fill test slots from the same queue at every depth.
        pending_tests = iter(ranked_tests)
        distant, references = [], []
        for node in impact["nodes"]:
            name = node["name"]
            if not node["distance"] or node["kind"] not in {"function", "method"}:
                continue
            if name in private:
                continue  # A recursive helper can also be a caller.
            if name in callers:
                names.append(next(pending_tests) if name in all_tests else name)
            elif name in all_tests:
                continue  # Ordered separately, including tests beyond the impact depth.
            elif node["distance"] == 1:
                # Importing or enclosing a seed is not a direct call.
                references.append(name)
            else:
                distant.append(name)

        # Bound the test prefix so a large suite cannot crowd out lexical matches.
        related = list(pending_tests)
        names.extend(related[:top_k])
        reserved = set(names)
        callees = sorted(public - reserved, key=callee_rank)
        lexical = [n for n in ranks if n not in reserved and n not in helpers]
        # Each symbol gets only its highest-priority slot across the three queues.
        promoted = helpers.union(ranks)
        expansion = (n for n in related[top_k:] + distant if n not in promoted)
        for group in zip_longest(callees, lexical, expansion):
            names.extend(n for n in group if n is not None)
        names.extend(n for n in references if n not in promoted)
        return RetrievalPlan(seeds, impact, sorted(all_tests), names)

    def slice_sources(self, names: list[str], budget: int) -> list[SourceChunk]:
        """Prefer seed definitions, avoid overlapping ranges and count headers in the budget."""
        if budget < 0:
            raise ValueError("budget must be non-negative")
        files: dict[Path, list[str]] = {}
        included: dict[Path, list[tuple[int, int]]] = {}
        chunks = []
        for name in names:
            if not budget:
                break
            symbol = self.index.project.symbols[name]
            path, start, end = symbol.path, symbol.line, symbol.end_line
            ranges = included.setdefault(path, [])
            if any(start <= last and end >= first for first, last in ranges):
                continue
            if path not in files:
                with tokenize.open(self.index.project.root / path) as source:
                    files[path] = source.readlines()
            code = "".join(files[path][start - 1 : end]).rstrip()
            if not code:
                continue
            header = ("\n\n" if chunks else "") + f"# {path.as_posix()}:{start}  {name}\n"
            if len(header) >= budget:
                if not chunks:
                    chunks.append(SourceChunk(name, "", code[:budget]))
                break
            chunk = SourceChunk(name, header, code[: budget - len(header)])
            chunks.append(chunk)
            budget -= len(header) + len(chunk.code)
            ranges.append((start, end))
        return chunks
