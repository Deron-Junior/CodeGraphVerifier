"""Local dependency analysis and pytest verification over MCP stdio."""

import asyncio
import os
from collections import OrderedDict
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


@dataclass
class _Workspace:
    index: DependencyGraph
    locator: HybridIssueLocator | None = None


_workspaces: OrderedDict[Path, _Workspace] = OrderedDict()
_MAX_WORKSPACES = 4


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


def _workspace(repo_path: str) -> _Workspace:
    """Keep recent roots in memory. Validate the root and rescan before every query."""
    root = _repository(repo_path)
    if root in _workspaces:
        workspace = _workspaces[root]
        workspace.index.refresh()
        _workspaces.move_to_end(root)
    else:
        workspace = _Workspace(DependencyGraph.from_directory(root))
        _workspaces[root] = workspace
        if len(_workspaces) > _MAX_WORKSPACES:
            _workspaces.popitem(last=False)
    return workspace


@mcp.tool(annotations=READ_ONLY)
def locate_bug_context(
    repo_path: str, issue_description: str, max_chars: int = 8000
) -> BugContext:
    """Rank symbols for an issue and return source, impact and related tests.

    max_chars bounds the code_slice including its headers. Metadata is returned separately.
    """
    workspace = _workspace(repo_path)
    if workspace.locator is None:
        workspace.locator = HybridIssueLocator(workspace.index)
    return workspace.locator.locate(issue_description, max_chars)


@mcp.tool(annotations=READ_ONLY)
def analyze_impact(repo_path: str, symbol_name: str, depth: int = 2) -> Impact:
    """Trace reverse dependencies. Nodes include distance, relative path and line range."""
    index = _workspace(repo_path).index
    graph = index.get_impact_subgraph(symbol_name, depth)
    return describe_impact(index, graph)


@mcp.tool(annotations=READ_ONLY)
def find_related_tests(repo_path: str, symbol_name: str) -> list[str]:
    """Return sorted dotted test names to pass directly as test_targets for verification."""
    return _workspace(repo_path).index.find_related_tests(symbol_name)


@mcp.tool(annotations=READ_ONLY)
def find_cycles(repo_path: str) -> dict[str, list[list[str]]]:
    """List import cycles and call cycles separately, including self-recursion."""
    return _workspace(repo_path).index.find_circular_dependencies()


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
