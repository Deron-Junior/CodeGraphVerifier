"""Exercise the installed server as a separate process over real MCP stdio."""

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from textwrap import dedent

import anyio
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "example checkout"
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "src/core.py").write_text(
        "import helper\n\ndef increment(n):\n    return n + 1\n", encoding="utf-8"
    )
    (root / "src/helper.py").write_text(
        'import core\n\ndef adjust(n):\n    """Update the delivery counter."""\n'
        "    return core.increment(n)\n\n"
        "def recurse():\n    return recurse()\n",
        encoding="utf-8",
    )
    (root / "tests/test_values.py").write_text(
        dedent("""
            import os
            from pathlib import Path
            from core import increment
            from helper import adjust

            class TestValues:
                def test_direct(self):
                    assert increment(2) == 3
                    assert "EXAMPLE_SECRET" not in os.environ
                    Path("side_effect.txt").write_text("only in the copy")

            def test_indirect():
                assert adjust(1) == 2

            def test_unrelated():
                assert False, "unrelated regression"
        """),
        encoding="utf-8",
    )
    return root


@asynccontextmanager
async def client(root: Path, timeout: int = 30):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-I", "-m", "mcp_server.server"],
        env={
            "CGV_REPO_ROOT": str(root),
            "CGV_TEST_TIMEOUT": str(timeout),
            "EXAMPLE_SECRET": "sentinel",
        },
    )
    with anyio.fail_after(60):
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def call(session: ClientSession, repo: Path, tool: str, **kwargs):
    response = await session.call_tool(tool, {"repo_path": str(repo), **kwargs})
    assert not response.isError, response.content
    assert response.structuredContent is not None
    return response.structuredContent


@pytest.mark.anyio
async def test_stdio_graph_tools(repo: Path):
    async with client(repo) as session:
        tools = (await session.list_tools()).tools
        assert {tool.name for tool in tools} == {
            "analyze_impact",
            "locate_bug_context",
            "find_related_tests",
            "find_cycles",
            "verify_patch_in_sandbox",
        }
        assert all(tool.outputSchema for tool in tools)
        context = await call(
            session,
            repo,
            "locate_bug_context",
            issue_description="The delivery counter stays unchanged",
            max_chars=120,
        )
        assert context["seeds"][0]["name"] == "helper.adjust"
        assert "def adjust" in context["code_slice"]
        assert len(context["code_slice"]) <= 120
        assert context["related_tests"] == ["tests.test_values.test_indirect"]
        assert context["impact"]["affected_files"] == [
            "src/core.py",
            "src/helper.py",
            "tests/test_values.py",
        ]
        impact = await call(session, repo, "analyze_impact", symbol_name="core.increment")
        nodes = {node["name"]: node for node in impact["nodes"]}
        assert nodes["core.increment"]["distance"] == 0
        assert nodes["helper.adjust"]["distance"] == 1
        assert nodes["tests.test_values.test_indirect"]["distance"] == 2
        assert (nodes["core.increment"]["line"], nodes["core.increment"]["end_line"]) == (3, 4)
        assert impact["affected_files"] == [
            "src/core.py",
            "src/helper.py",
            "tests/test_values.py",
        ]
        assert {
            "source": "helper.adjust",
            "target": "core.increment",
            "kind": "calls",
        } in impact["edges"]
        assert await call(session, repo, "find_cycles") == {
            "imports": [["core", "helper"]],
            "calls": [["helper.recurse"]],
        }
        invalid = await session.call_tool(
            "analyze_impact", {"repo_path": str(repo), "symbol_name": "missing"}
        )
        assert invalid.isError
        zero = await call(session, repo, "analyze_impact", symbol_name="increment", depth=0)
        assert len(zero["nodes"]) == 1 and not zero["edges"]

        # A long-lived server must invalidate both the graph and its fitted text index.
        (repo / "src/helper.py").write_text(
            'def adjust(n):\n    """Read inventory."""\n    return n\n', encoding="utf-8"
        )
        assert await call(session, repo, "find_cycles") == {"imports": [], "calls": []}
        tests = await call(session, repo, "find_related_tests", symbol_name="increment")
        assert tests["result"] == ["tests.test_values.TestValues.test_direct"]
        updated = await call(session, repo, "locate_bug_context", issue_description="inventory")
        assert updated["seeds"][0]["name"] == "helper.adjust"
        assert "return n" in updated["code_slice"]
        old = await call(session, repo, "locate_bug_context", issue_description="delivery")
        assert not old["seeds"]


@pytest.mark.anyio
async def test_stdio_selected_tests_and_broken_patch(repo: Path):
    async with client(repo) as session:
        found = await call(session, repo, "find_related_tests", symbol_name="increment")
        assert found["result"] == [
            "tests.test_values.TestValues.test_direct",
            "tests.test_values.test_indirect",
        ]
        verify = "verify_patch_in_sandbox"
        selected = await call(session, repo, verify, test_targets=found["result"])
        assert selected["targets"] == [
            "tests/test_values.py::TestValues::test_direct",
            "tests/test_values.py::test_indirect",
        ]
        assert selected["status"] == "passed", selected
        assert selected["passed"] == 2 and selected["failed"] == 0
        assert selected["duration_seconds"] > 0
        assert selected["exit_code"] == 0 and not selected["error_log"]
        assert not (repo / "side_effect.txt").exists()

        full = await call(session, repo, verify, test_targets=[])
        assert full["status"] == "failed"
        assert full["passed"] == 2 and full["failed"] == 1
        assert "unrelated regression" in full["error_log"]
        assert full["exit_code"] == 1
        assert not (repo / "side_effect.txt").exists()

        # The next verification must see the latest working tree, even without a commit.
        (repo / "src/core.py").write_text("def increment(n): return n - 1\n", encoding="utf-8")
        broken = await call(session, repo, verify, test_targets=selected["targets"])
        assert broken["failed"] == 2 and broken["passed"] == 0
        assert "test_direct" in broken["error_log"]
        assert "unrelated regression" not in broken["error_log"]


@pytest.mark.anyio
async def test_stdio_preserves_package_name_and_parametrized_cases(tmp_path: Path):
    repo = tmp_path / "example_pkg"
    repo.mkdir()
    (repo / "__init__.py").write_text("def identity(x): return x\n", encoding="utf-8")
    (repo / "test_api.py").write_text(
        "import pytest\nfrom . import identity\n"
        "@pytest.mark.parametrize('x', [1, 2, 3])\n"
        "def test_identity(x): assert identity(x) == x\n",
        encoding="utf-8",
    )
    async with client(repo) as session:
        found = await call(session, repo, "find_related_tests", symbol_name="identity")
        assert found["result"] == ["example_pkg.test_api.test_identity"]
        report = await call(
            session, repo, "verify_patch_in_sandbox", test_targets=found["result"]
        )
        assert report["status"] == "passed" and report["passed"] == 3, report


@pytest.mark.anyio
async def test_stdio_timeout_and_target_validation(repo: Path):
    (repo / "tests/test_slow.py").write_text(
        "import time\ndef test_sleep(): time.sleep(120)\n", encoding="utf-8"
    )
    async with client(repo, timeout=2) as session:
        for target in ["--help", "../outside.py::test_x", "missing.test_bad"]:
            response = await session.call_tool(
                "verify_patch_in_sandbox", {"repo_path": str(repo), "test_targets": [target]}
            )
            assert response.isError
        outside = await session.call_tool("find_cycles", {"repo_path": str(repo.parent)})
        assert outside.isError
        result = await call(session, repo, "verify_patch_in_sandbox")
        assert result["status"] == "timeout" and result["timed_out"]
        assert result["exit_code"] is None
        assert "timeout" in result["error_log"]
        assert result["duration_seconds"] < 20
        assert (await call(session, repo, "find_cycles"))["calls"] == [["helper.recurse"]]
