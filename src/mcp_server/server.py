"""Local dependency analysis and pytest verification over MCP stdio."""

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from analyzer import DependencyGraph
from retriever.context import Impact, Location, describe_impact, find_context
from retriever.issue_locator import BugContext, HybridIssueLocator

from .sandbox import TestReport, run_tests

mcp = FastMCP("CodeGraphVerifier")
READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


def _repository(repo_path: str) -> Path:
    if not repo_path.strip():
        raise ValueError("Provide a repository directory")
    root = Path(repo_path).resolve(strict=True)
    allowed = os.getenv("CGV_REPO_ROOT")
    if allowed and not root.is_relative_to(Path(allowed).resolve(strict=True)):
        raise ValueError("Repository is outside CGV_REPO_ROOT")
    if not root.is_dir():
        raise NotADirectoryError(root)
    return root


@mcp.tool(annotations=READ_ONLY)
def locate_bug_context(
    repo_path: str, issue_description: str, max_chars: int = 8000
) -> BugContext:
    """Rank symbols for an issue and return source, impact and related tests.

    max_chars bounds the code_slice including its headers. Metadata is returned separately.
    """
    locator = HybridIssueLocator(_repository(repo_path))
    return locator.locate(issue_description, max_chars)


@mcp.tool(annotations=READ_ONLY)
def analyze_impact(repo_path: str, symbol_name: str, depth: int = 2) -> Impact:
    """Trace reverse dependencies. Nodes include distance, relative path and line range."""
    index = DependencyGraph.from_directory(_repository(repo_path))
    graph = index.get_impact_subgraph(symbol_name, depth)
    return describe_impact(index, graph)


@mcp.tool(annotations=READ_ONLY)
def find_related_tests(repo_path: str, symbol_name: str) -> list[str]:
    """Return sorted dotted test names to pass directly as test_targets for verification."""
    return DependencyGraph.from_directory(_repository(repo_path)).find_related_tests(
        symbol_name
    )


@mcp.tool(annotations=READ_ONLY)
def find_cycles(repo_path: str) -> dict[str, list[list[str]]]:
    """List import cycles and call cycles separately, including self-recursion."""
    return DependencyGraph.from_directory(_repository(repo_path)).find_circular_dependencies()


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, openWorldHint=True))
async def verify_patch_in_sandbox(
    repo_path: str, test_targets: list[str] | None = None
) -> TestReport:
    """Execute trusted pytest code in a temporary copy. Empty or omitted targets run all tests.

    Accepts dotted names from find_related_tests or relative pytest node IDs.
    The process can access the host filesystem and network.
    """
    return await asyncio.to_thread(run_tests, _repository(repo_path), test_targets)


@dataclass
class AnalysisTools:
    """In-process convenience API for a pre-indexed project."""

    index: DependencyGraph

    def impact(self, symbol_name: str, depth: int = 2, limit: int = 10) -> list[Location]:
        return find_context(self.index, symbol_name, depth=depth, limit=limit)

    def related_tests(self, symbol_name: str) -> list[str]:
        return self.index.find_related_tests(symbol_name)

    def cycles(self) -> dict[str, list[list[str]]]:
        return self.index.find_circular_dependencies()


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
