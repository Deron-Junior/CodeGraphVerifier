"""Repository dependencies. Edges point from dependants to their dependencies."""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from ._resolver import Resolver
from .ast_parser import ASTParser, Project


class DependencyGraph:
    """A typed directed graph indexed by fully qualified Python names."""

    def __init__(self, project: Project):
        self.project = project
        self._cache = None
        self.graph = nx.MultiDiGraph()
        resolver = Resolver(project)
        for name, symbol in project.symbols.items():
            self.graph.add_node(name, kind=symbol.kind, path=symbol.path, line=symbol.line)
            if symbol.parent:
                self._link(symbol.parent, name, "contains")
            for base in resolver.bases.get(name, []):
                self._link(name, base, "inherits")
            for item in symbol.imports:
                target = resolver.imported(item)
                # 'from . import sibling' imports the sibling module itself.
                module = item.module
                if (
                    item.target in project.symbols
                    and project.symbols[item.target].kind == "module"
                ):
                    module = item.target
                if (
                    module in project.symbols
                    and project.symbols[module].kind == "module"
                    and (module != symbol.module or item.member is None)
                ):
                    self._link(symbol.module, module, "imports")
                if target and (name != symbol.module or target != module):
                    self._link(name, target, "references")
            for call in symbol.calls:
                target = resolver.resolve(symbol, call.target)
                if target:
                    self._link(name, target, "calls")
                    if project.symbols[target].kind == "class" and (
                        init := resolver.member(target, "__init__")
                    ):
                        self._link(name, init, "calls")

    @classmethod
    def from_directory(
        cls, root: str | Path, *, cache_dir: str | Path | None = None
    ) -> DependencyGraph:
        root = Path(root).resolve()
        cache = None
        previous = {}
        if cache_dir is not None:
            from ._cache import ModuleCache

            cache = ModuleCache(Path(cache_dir).resolve(), root)
            previous = cache.load()
        project = ASTParser().parse_project(root, previous=previous)
        index = cls(project)
        index._cache = cache
        if cache and project.files != previous:
            cache.save(project.files)
        return index

    def refresh(self) -> bool:
        """Rescan the working tree and rebuild cross-file edges only after source changes."""
        old = self.project
        current = ASTParser().parse_project(old.root, previous=old.files)
        if current.files == old.files and current.errors == old.errors:
            return False
        changed = (
            current.files.keys() != old.files.keys()
            or current.errors != old.errors
            or any(
                file.symbols is not old.files[path].symbols
                for path, file in current.files.items()
            )
        )
        # Build a complete replacement first. Removed symbols cannot leave dangling edges.
        graph = DependencyGraph(current).graph if changed else self.graph
        if self._cache:
            self._cache.save(current.files)
        self.project, self.graph = current, graph
        return changed

    def _link(self, source: str, target: str, kind: str) -> None:
        self.graph.add_edge(source, target, key=kind, kind=kind)

    def _resolve_symbol(self, name: str) -> str:
        if name in self.graph:
            return name
        matches = sorted(n for n in self.graph if n.endswith(f".{name}"))
        if not matches:
            raise KeyError(f"Unknown symbol: {name}")
        if len(matches) > 1:
            raise ValueError(f"Ambiguous symbol {name!r}: {', '.join(matches)}")
        return matches[0]

    def _only(self, kind: str) -> nx.DiGraph:
        graph = nx.DiGraph()
        graph.add_edges_from((u, v) for u, v, key in self.graph.edges(keys=True) if key == kind)
        return graph

    def get_impact_subgraph(self, symbol_name: str, depth: int = 2) -> nx.MultiDiGraph:
        """Return the seed and its reverse neighbours up to depth, in original orientation."""
        if depth < 0:
            raise ValueError("depth must be non-negative")
        seed = self._resolve_symbol(symbol_name)
        distances = nx.single_source_shortest_path_length(
            self.graph.reverse(copy=False), seed, cutoff=depth
        )
        result = self.graph.subgraph(distances).copy()
        nx.set_node_attributes(result, distances, "distance")
        return result

    def find_circular_dependencies(self) -> dict[str, list[list[str]]]:
        """Enumerate simple cycles by relation, including single-node recursion."""
        result = {}
        for kind in ("imports", "calls"):
            cycles = []
            for cycle in nx.simple_cycles(self._only(kind)):
                # Normalize rotation, preserving edge direction.
                i = cycle.index(min(cycle))
                cycles.append(cycle[i:] + cycle[:i])
            result[kind] = sorted(cycles)
        return result

    def find_related_tests(self, symbol_name: str) -> list[str]:
        """Test functions and methods with a direct or transitive call path to the seed."""
        seed = self._resolve_symbol(symbol_name)
        calls = self._only("calls")
        if seed not in calls:
            return []
        return sorted(
            name
            for name in nx.ancestors(calls, seed)
            if name.rsplit(".", 1)[-1].startswith("test_")
            and self.project.symbols[name].kind in {"function", "method"}
        )
