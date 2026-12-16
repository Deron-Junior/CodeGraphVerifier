"""Transport-independent tool handlers for a future MCP server."""

from dataclasses import dataclass

from analyzer import DependencyGraph
from retriever.context import Location, find_context


@dataclass
class AnalysisTools:
    """Bind handlers to a pre-indexed project. MCP registration is pending."""

    index: DependencyGraph

    def impact(self, symbol_name: str, depth: int = 2, limit: int = 10) -> list[Location]:
        return find_context(self.index, symbol_name, depth=depth, limit=limit)

    def related_tests(self, symbol_name: str) -> list[str]:
        return self.index.find_related_tests(symbol_name)

    def cycles(self) -> dict[str, list[list[str]]]:
        return self.index.find_circular_dependencies()
