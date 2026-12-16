"""Select a bounded list of source locations from an impact graph."""

from typing import TypedDict

import networkx as nx

from analyzer import DependencyGraph


class Location(TypedDict):
    name: str
    kind: str
    path: str
    line: int
    end_line: int
    distance: int


def find_context(
    index: DependencyGraph, symbol_name: str, *, depth: int = 2, limit: int = 10
) -> list[Location]:
    """Rank by shortest reverse path, preferring specific definitions over whole files."""
    if limit < 1:
        raise ValueError("limit must be positive")
    return ranked_locations(index, index.get_impact_subgraph(symbol_name, depth), limit)


def ranked_locations(
    index: DependencyGraph, impact: nx.MultiDiGraph, limit: int | None = None
) -> list[Location]:
    """Serialize a precomputed subgraph without losing its distance information."""

    def rank(name: str) -> tuple[int, bool, str]:
        node = impact.nodes[name]
        return node["distance"], node["kind"] == "module", name

    results: list[Location] = []
    for name in sorted(impact, key=rank)[:limit]:
        symbol = index.project.symbols[name]
        results.append(
            Location(
                name=name,
                kind=symbol.kind,
                path=symbol.path.as_posix(),
                line=symbol.line,
                end_line=symbol.end_line,
                distance=impact.nodes[name]["distance"],
            )
        )
    return results
