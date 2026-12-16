"""End-to-end unit tests on small repositories that are never imported."""

from pathlib import Path
from textwrap import dedent

import pytest

from analyzer import ASTParser, DependencyGraph, parse_project


def write(root: Path, filename: str, code: str = "") -> None:
    path = root / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dedent(code).lstrip(), encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    write(tmp_path, "src/pkg/__init__.py", "from .core import normalize as clean")
    write(
        tmp_path,
        "src/pkg/core.py",
        """
        raise RuntimeError("analysed code must never run")

        def normalize(text: str, /, limit=8, *args: int, strict: bool = True, **kw) -> str:
            return text.strip()[:limit]

        class Base:
            def render(self, value):
                return normalize(value)

        def factorial(n):
            return n * factorial(n - 1) if n else 1
    """,
    )
    write(
        tmp_path,
        "src/pkg/api.py",
        """
        from . import core as c
        from .core import Base as Parent

        class Report(Parent):
            def render(self, value):
                return super().render(value)

            def export(self, value):
                return self.render(value)

        async def submit(value):
            return c.normalize(value)

        def public(value):
            obj = Report()
            return obj.export(value)

        def outer():
            def inner(value):
                return c.normalize(str(value))
            return inner(123)
    """,
    )
    write(tmp_path, "src/pkg/sub/__init__.py")
    write(
        tmp_path,
        "src/pkg/sub/helper.py",
        """
        def invoke(value):
            from ..api import public as run
            return run(value)
    """,
    )
    write(
        tmp_path,
        "src/pkg/a.py",
        """
        from . import b
        def ping():
            return b.pong()
    """,
    )
    write(
        tmp_path,
        "src/pkg/b.py",
        """
        from .a import ping as bounce
        def pong():
            return bounce()
    """,
    )
    write(
        tmp_path,
        "tests/test_pkg.py",
        """
        import pkg.api
        import pkg.core as core
        from pkg import clean
        from pkg.sub.helper import invoke

        def test_direct():
            assert core.normalize("abc") == "abc"

        def test_reexport():
            assert clean("a") == "a"

        def test_indirect():
            assert invoke("x") == "x"

        class TestReport:
            def test_render(self):
                assert pkg.api.Report().render("a") == "a"

        async def test_async():
            assert await pkg.api.submit("x") == "x"

        def test_unrelated():
            assert core.factorial(3) == 6

        def test_shadow(clean):
            clean()

        def test_import_only():
            from pkg.core import normalize
            assert normalize
    """,
    )
    return tmp_path


@pytest.fixture
def graph(repo: Path) -> DependencyGraph:
    return DependencyGraph.from_directory(repo)


def test_signatures_and_scopes(repo: Path):
    project = ASTParser().parse_project(repo)
    assert project.errors == {}
    symbols = project.symbols
    assert symbols["pkg"].path == Path("src/pkg/__init__.py")
    fn = symbols["pkg.core.normalize"]
    assert (fn.kind, fn.returns, fn.line) == ("function", "str", 3)
    assert [(p.name, p.kind, p.annotation, p.default) for p in fn.parameters] == [
        ("text", "positional_only", "str", None),
        ("limit", "positional_or_keyword", None, "8"),
        ("args", "var_positional", "int", None),
        ("strict", "keyword_only", "bool", "True"),
        ("kw", "var_keyword", None, None),
    ]
    assert symbols["pkg.api.Report"].bases == ("Parent",)
    assert symbols["pkg.api.Report.render"].kind == "method"
    assert symbols["pkg.api.submit"].is_async
    assert [c.name for c in symbols["pkg.api.outer"].calls] == ["inner"]
    inner = symbols["pkg.api.outer.inner"]
    assert [c.name for c in inner.calls] == ["c.normalize", "str"]
    assert all(c.line == inner.line + 1 for c in inner.calls)


def test_relative_imports(graph: DependencyGraph):
    symbols = graph.project.symbols
    sibling = symbols["pkg.api"].imports[0]
    assert (sibling.module, sibling.member, sibling.alias, sibling.level) == (
        "pkg",
        "core",
        "c",
        1,
    )
    local = symbols["pkg.sub.helper.invoke"].imports[0]
    assert (local.target, local.level, local.binding) == ("pkg.api.public", 2, "run")
    assert graph.graph.has_edge("pkg.sub.helper", "pkg.api", "imports")
    assert graph.graph.has_edge("pkg.sub.helper.invoke", "pkg.api.public", "calls")
    assert graph.graph.has_edge("pkg.api.Report", "pkg.core.Base", "inherits")
    assert graph.graph.has_edge("pkg.api.Report.render", "pkg.core.Base.render", "calls")


def test_impact_depth_and_orientation(graph: DependencyGraph):
    seed = "pkg.core.normalize"
    assert set(graph.get_impact_subgraph("normalize", 0)) == {seed}
    direct = graph.get_impact_subgraph(seed, 1)
    assert "pkg.core" in direct
    assert direct.has_edge("pkg.api.submit", seed, "calls")
    assert "pkg.api.Report.render" not in direct
    assert "tests.test_pkg.test_async" not in direct
    impact = graph.get_impact_subgraph(seed, 2)
    assert impact.nodes["pkg.api.Report.render"]["distance"] == 2
    assert impact.nodes["tests.test_pkg.test_async"]["distance"] == 2
    assert "tests.test_pkg.test_unrelated" not in impact
    assert "distance" not in graph.graph.nodes[seed]
    assert "pkg.api" in graph.get_impact_subgraph("pkg.core", 1)
    assert "pkg.api.Report" in graph.get_impact_subgraph("pkg.core.Base", 1)


def test_cycles_are_separate_and_include_self_recursion(graph: DependencyGraph):
    assert graph.find_circular_dependencies() == {
        "imports": [["pkg.a", "pkg.b"]],
        "calls": [["pkg.a.ping", "pkg.b.pong"], ["pkg.core.factorial"]],
    }
    assert set(graph.get_impact_subgraph("ping", 50)) == {
        "pkg.a.ping",
        "pkg.b.pong",
        "pkg.a",
        "pkg.b",
    }


def test_only_tests_with_call_paths_are_related(graph: DependencyGraph):
    assert graph.find_related_tests("normalize") == [
        "tests.test_pkg.TestReport.test_render",
        "tests.test_pkg.test_async",
        "tests.test_pkg.test_direct",
        "tests.test_pkg.test_indirect",
        "tests.test_pkg.test_reexport",
    ]
    assert graph.find_related_tests("factorial") == ["tests.test_pkg.test_unrelated"]
    assert graph.find_related_tests("ping") == []


def test_bad_queries(graph: DependencyGraph):
    with pytest.raises(ValueError, match="Ambiguous"):
        graph.find_related_tests("render")
    with pytest.raises(KeyError, match="missing"):
        graph.get_impact_subgraph("missing")
    with pytest.raises(ValueError, match="depth"):
        graph.get_impact_subgraph("normalize", -1)


def test_invalid_sources_and_excluded_directories(tmp_path: Path):
    write(tmp_path, "ok.py", "def f(): pass")
    write(tmp_path, "broken.py", "def broken(")
    write(tmp_path, ".venv/shadow.py", "invalid syntax")
    project = parse_project(tmp_path)
    assert set(project.symbols) == {"ok", "ok.f"}
    assert set(project.errors) == {Path("broken.py")}
    assert DependencyGraph(project).find_circular_dependencies() == {"imports": [], "calls": []}


def test_package_root_and_inherited_constructor_calls(tmp_path: Path):
    root = tmp_path / "lib"
    write(root, "__init__.py")
    write(
        root,
        "base.py",
        """
        def work(): pass
        class Base:
            def __init__(self):
                self.run()
            def run(self):
                return work()
    """,
    )
    write(
        root,
        "child.py",
        """
        from .base import Base
        class Child(Base): pass
        def test_create():
            Child()
    """,
    )
    graph = DependencyGraph.from_directory(root)
    assert graph.find_related_tests("work") == ["lib.child.test_create"]
    assert graph.find_related_tests("Base.__init__") == ["lib.child.test_create"]


def test_unknown_receivers_do_not_match_namesakes(tmp_path: Path):
    write(
        tmp_path,
        "service.py",
        """
        def process(): pass
        def test_callback(process):
            process()
        def test_unknown(obj):
            obj.process()
        def test_dynamic(obj):
            getattr(obj, "process")()
    """,
    )
    graph = DependencyGraph.from_directory(tmp_path)
    assert graph.find_related_tests("process") == []
    assert len(graph.project.symbols["service.test_dynamic"].calls) == 2
