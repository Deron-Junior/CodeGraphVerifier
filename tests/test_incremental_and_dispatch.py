"""Incremental and cold graphs must give the same answers after each edit."""

import ast
import hashlib
import os
from pathlib import Path
from textwrap import dedent

import networkx as nx
import pytest

from analyzer import DependencyGraph
from mcp_server import server
from retriever.issue_locator import HybridIssueLocator


def write(root: Path, name: str, source: str) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dedent(source).lstrip(), encoding="utf-8", newline="\n")
    return path


@pytest.fixture
def parsed(monkeypatch):
    paths = []
    original = ast.parse

    def track(source, filename="<unknown>", *args, **kwargs):
        paths.append(Path(filename).as_posix())
        return original(source, filename, *args, **kwargs)

    monkeypatch.setattr(ast, "parse", track)
    return paths


def assert_cold(index):
    cold = DependencyGraph.from_directory(index.project.root)
    assert index.project == cold.project
    assert nx.utils.graphs_equal(index.graph, cold.graph)
    assert index.find_circular_dependencies() == cold.find_circular_dependencies()
    for name in cold.graph:
        assert index.find_related_tests(name) == cold.find_related_tests(name)
        assert nx.utils.graphs_equal(
            index.get_impact_subgraph(name, 3), cold.get_impact_subgraph(name, 3)
        )


def test_refresh_file_lifecycle_and_hash_fallback(tmp_path, parsed):
    write(tmp_path, "test_app.py", "import api\ndef test_run(): api.run()")
    index = DependencyGraph.from_directory(tmp_path)
    caller = index.project.symbols["test_app.test_run"]

    def check(*expected, changed=True):
        parsed.clear()
        assert index.refresh() is changed
        assert parsed == list(expected)
        assert index.project.symbols["test_app.test_run"] is caller
        assert_cold(index)

    check(changed=False)
    api = write(
        tmp_path,
        "api.py",
        """
        def run(): foo()
        def foo(): run()
        def bar(): pass
    """,
    )
    check("api.py")
    state = index.project.files[Path("api.py")]
    assert state.path == Path("api.py")
    assert state.size == api.stat().st_size
    assert state.mtime_ns == api.stat().st_mtime_ns
    assert state.sha256 == hashlib.sha256(api.read_bytes()).hexdigest()
    assert index.find_related_tests("foo") == ["test_app.test_run"]
    assert index.find_circular_dependencies()["calls"] == [["api.foo", "api.run"]]

    api.write_bytes(api.read_bytes().replace(b"run(): foo()", b"run(): bar()"))
    os.utime(api, ns=(state.mtime_ns, state.mtime_ns))
    check("api.py")
    assert index.find_related_tests("bar") == ["test_app.test_run"]
    assert index.find_related_tests("foo") == []
    assert index.find_circular_dependencies()["calls"] == []

    os.utime(api, ns=(state.mtime_ns, state.mtime_ns + 2_000_000_000))
    check(changed=False)
    assert index.project.files[state.path].mtime_ns == api.stat().st_mtime_ns
    moved = api.rename(tmp_path / "moved.py")
    check("moved.py")
    assert index.find_related_tests("bar") == [] and "api" not in index.graph
    moved.unlink()
    check()
    assert not any(n.startswith("moved") for n in index.graph)
    assert [p.name for p in tmp_path.iterdir()] == ["test_app.py"]


def test_rebase_and_syntax_error_recovery(tmp_path, parsed):
    write(tmp_path, "src/pkg/a.py", "from .b import work\ndef test_ok(): work()")
    write(tmp_path, "src/pkg/b.py", "def work(): pass")
    index = DependencyGraph.from_directory(tmp_path)
    parsed.clear()
    init = write(tmp_path, "src/__init__.py", "")
    index.refresh()
    assert parsed == ["src/__init__.py"]
    assert index.find_related_tests("work") == ["src.pkg.a.test_ok"]
    assert_cold(index)
    init.unlink()
    parsed.clear()
    index.refresh()
    assert parsed == []
    assert_cold(index)

    write(tmp_path, "src/pkg/b.py", "def broken(")
    index.refresh()
    assert "pkg.b.work" not in index.graph
    assert Path("src/pkg/b.py") in index.project.errors
    assert_cold(index)
    parsed.clear()
    assert not index.refresh() and not parsed
    write(tmp_path, "src/pkg/b.py", "def work(): return 1")
    index.refresh()
    assert parsed == ["src/pkg/b.py"]
    assert not index.project.errors
    assert_cold(index)


def test_opt_in_cache_and_corruption_recovery(tmp_path, parsed):
    root, cache = tmp_path / "project", tmp_path / "cache"
    write(
        root,
        "lib.py",
        """
        class Service:
            def load(self): pass
        def test_run():
            x: Service = Service()
            x.load()
    """,
    )
    write(root, "extra.py", "from lib import Service")
    index = DependencyGraph.from_directory(root, cache_dir=cache)
    assert index.find_related_tests("Service.load") == ["lib.test_run"]
    assert not (root / ".cgv_cache").exists()
    parsed.clear()
    warm = DependencyGraph.from_directory(root, cache_dir=cache)
    assert not parsed
    assert warm.project == index.project
    write(root, "extra.py", "from lib import Service as S\ndef get() -> S: return S()")
    warm.refresh()
    assert parsed == ["extra.py"]
    parsed.clear()
    assert DependencyGraph.from_directory(root, cache_dir=cache).project == warm.project
    assert not parsed
    next(cache.glob("*.json")).write_text("{broken", encoding="utf-8")
    rebuilt = DependencyGraph.from_directory(root, cache_dir=cache)
    assert parsed == ["extra.py", "lib.py"]
    assert_cold(rebuilt)


def test_locator_refits_only_when_documents_change(tmp_path):
    write(tmp_path, "api.py", 'def run():\n    """Read invoices."""\n    return 1')
    locator = HybridIssueLocator(tmp_path)
    model, matrix = locator._bm25, locator._matrix
    assert not locator.refresh()
    write(tmp_path, "api.py", 'def run():\n    """Read invoices."""\n    return 2')
    assert locator.refresh()
    assert locator._bm25 is model and locator._matrix is matrix
    assert "return 2" in locator.locate("invoices")["code_slice"]
    write(tmp_path, "api.py", 'def run():\n    """Read receipts."""\n    return 2')
    locator.refresh()
    assert locator._bm25 is not model and locator._matrix is not matrix
    assert locator.search("invoices") == []
    assert locator.search("receipts")[0]["name"] == "api.run"
    (tmp_path / "api.py").unlink()
    locator.refresh()
    assert not locator.search("receipts") and not locator.index.graph
    write(tmp_path, "new.py", "def receipts(): pass")
    locator.refresh()
    assert locator.search("receipts")[0]["name"] == "new.receipts"


def test_mcp_reuses_indexes_and_refreshes_before_each_query(tmp_path, parsed):
    write(tmp_path, "api.py", "def original(): pass")
    write(tmp_path, "test_api.py", "from api import original\ndef test_run(): original()")
    root = str(tmp_path)
    assert server.find_related_tests(root, "original") == ["test_api.test_run"]
    parsed.clear()
    assert server.locate_bug_context(root, "original")["seeds"]
    assert server.analyze_impact(root, "original")["nodes"]
    assert not parsed
    write(tmp_path, "api.py", "def replacement(): replacement()")
    assert server.find_cycles(root)["calls"] == [["api.replacement"]]
    assert (
        server.locate_bug_context(root, "replacement")["seeds"][0]["name"] == "api.replacement"
    )
    assert parsed == ["api.py"]
    assert server.find_related_tests(root, "replacement") == []
    assert server.locate_bug_context(root, "original")["seeds"] == []


def calls(index, source):
    return {v for _, v, key in index.graph.out_edges(source, keys=True) if key == "calls"}


@pytest.fixture
def services(tmp_path):
    write(
        tmp_path,
        "services.py",
        """
        class Reader:
            def fetch(self): pass
        class Shadow:
            def fetch(self): pass
        def factory() -> "Reader": return Reader()
        class Provider:
            def create(self) -> Reader: return Reader()
            def unknown(self): return Reader()
    """,
    )
    return tmp_path


def test_parameter_and_local_types_reject_ambiguous_values(services):
    write(
        services,
        "client.py",
        """
        from services import Reader as Source, Shadow
        def typed(arg: "Source"): arg.fetch()
        def local():
            value: Source
            value.fetch()
        def either(arg: Source | Shadow): arg.fetch()
        def dynamic(arg): arg.fetch()
        def qualified():
            import services as svc
            value: svc.Reader = svc.Reader()
            value.fetch()
        def ambiguous_import(flag):
            if flag:
                from services import Reader as Service
            else:
                from services import Shadow as Service
            item: Service
            item.fetch()
        def conflicting(flag):
            value = Source()
            if flag:
                value = Shadow()
            value.fetch()
        def reassigned(arg: Source):
            arg = unknown()
            arg.fetch()
        def callback(arg: Source): arg()
    """,
    )
    index = DependencyGraph.from_directory(services)
    for name in ("typed", "local"):
        assert calls(index, f"client.{name}") == {"services.Reader.fetch"}
    assert "services.Reader.fetch" in calls(index, "client.qualified")
    assert "services.Shadow.fetch" not in calls(index, "client.qualified")
    for name in (
        "either",
        "dynamic",
        "conflicting",
        "reassigned",
        "callback",
        "ambiguous_import",
    ):
        assert not any(n.endswith(".fetch") for n in calls(index, f"client.{name}"))
    assert not calls(index, "client.callback")


def test_instance_fields_from_constructor_and_class(services):
    write(
        services,
        "client.py",
        """
        from services import Reader, Shadow
        class View:
            declared: Reader
            supplied: Reader
            conflicting: Reader
            uncertain: Reader | Shadow
            def __init__(self, injected: Reader, flag, supplied):
                self.supplied = supplied
                self.conflicting = Shadow()
                self.port = injected
                self.local = Reader()
                self.typed: Reader = injected
                self.variable = Reader()
                self.mutable = Reader()
                if flag:
                    self.variable = Shadow()
            def a(self): self.port.fetch()
            def b(self): self.local.fetch()
            def c(self): self.typed.fetch()
            def d(self): self.declared.fetch()
            def e(self): self.supplied.fetch()
            def replace(self): self.mutable = Shadow()
            def bad(self):
                self.variable.fetch()
                self.uncertain.fetch()
                self.missing.fetch()
                self.mutable.fetch()
                self.conflicting.fetch()
    """,
    )
    index = DependencyGraph.from_directory(services)
    for name in "abcde":
        assert calls(index, f"client.View.{name}") == {"services.Reader.fetch"}
    assert not calls(index, "client.View.bad")


def test_factory_chains_resolve_in_the_declaration_module(services):
    write(
        services,
        "client.py",
        """
        from services import factory, Provider, Shadow as Reader
        def direct(): factory().fetch()
        def assigned():
            item = factory()
            item.fetch()
        def chain(p: Provider): p.create().fetch()
        def unknown(p: Provider): p.unknown().fetch()
        def dynamic(p): getattr(p, "create")().fetch()
        def mixed() -> Reader | Provider: pass
        def ambiguous(): mixed().fetch()
    """,
    )
    index = DependencyGraph.from_directory(services)
    for name in ("direct", "assigned", "chain"):
        targets = calls(index, f"client.{name}")
        assert "services.Reader.fetch" in targets
        assert "services.Shadow.fetch" not in targets
    assert calls(index, "client.unknown") == {"services.Provider.unknown"}
    assert not calls(index, "client.dynamic")
    assert calls(index, "client.ambiguous") == {"client.mixed"}
    write(
        services,
        "services.py",
        (services / "services.py").read_text().replace('-> "Reader"', '-> "Shadow"'),
    )
    index.refresh()
    assert "services.Shadow.fetch" in calls(index, "client.direct")
    assert "services.Reader.fetch" not in calls(index, "client.direct")
    assert_cold(index)


def test_c3_diamond_and_inconsistent_orders(tmp_path):
    write(
        tmp_path,
        "diamond.py",
        """
        class Root:
            def render(self): pass
            @classmethod
            def label(cls): pass
        class Left(Root): pass
        class Right(Root):
            def render(self): pass
            @classmethod
            def label(cls): pass
        class Leaf(Left, Right):
            def direct(self): self.render()
            def parent(self): super().render()
            def shadow(self, super): super().render()
            @classmethod
            def title(cls): cls.label()
            @classmethod
            def base_title(cls): super().label()
        class Other(Right, Left): pass
        class Impossible(Leaf, Other):
            def ambiguous(self): self.render()
        class Partial(External, Right):
            def uncertain(self): super().render()
    """,
    )
    index = DependencyGraph.from_directory(tmp_path)
    for name in ("direct", "parent"):
        assert calls(index, f"diamond.Leaf.{name}") == {"diamond.Right.render"}
    for name in ("title", "base_title"):
        assert calls(index, f"diamond.Leaf.{name}") == {"diamond.Right.label"}
    assert not calls(index, "diamond.Impossible.ambiguous")
    assert not calls(index, "diamond.Partial.uncertain")
    assert not calls(index, "diamond.Leaf.shadow")


def test_typed_delegate_connects_tests_and_respects_facade_mro(tmp_path, parsed):
    root = tmp_path / "repo"
    cache = tmp_path / "cache"
    write(
        root,
        "storage.py",
        """
        class Backend:
            def apply(self): self._commit()
            def _commit(self): pass
            def reset(self): pass
            def status(self): pass
            def __len__(self): return 1
        class Other:
            def apply(self): pass
        """,
    )
    facade = write(
        root,
        "api.py",
        '''
        from storage import Backend, Other
        class Base:
            def status(self): pass
        class Facade(Base):
            def __init__(self):
                self._backend = Backend()
            def __getattr__(self, name):
                """Forward missing names."""
                return getattr(self._backend, name)
            def reset(self): pass
        ''',
    )
    write(
        root,
        "test_api.py",
        """
        from api import Facade
        def test_write(facade: Facade): facade.apply()
        def test_local(facade: Facade):
            facade.reset()
            facade.status()
        def test_unknown(facade: Facade):
            Facade.apply()
            facade.__len__()
            facade.missing()
        """,
    )
    index = DependencyGraph.from_directory(root, cache_dir=cache)
    assert calls(index, "test_api.test_write") == {"storage.Backend.apply"}
    assert calls(index, "test_api.test_local") == {"api.Facade.reset", "api.Base.status"}
    assert not calls(index, "test_api.test_unknown")
    assert index.find_related_tests("storage.Backend._commit") == ["test_api.test_write"]
    impact = index.get_impact_subgraph("storage.Backend._commit", 2)
    assert impact.nodes["test_api.test_write"]["distance"] == 2
    parsed.clear()
    warm = DependencyGraph.from_directory(root, cache_dir=cache)
    assert not parsed
    assert nx.utils.graphs_equal(index.graph, warm.graph)
    facade.write_bytes(facade.read_bytes().replace(b"Backend()", b"Other()"))
    assert warm.refresh()
    assert calls(warm, "test_api.test_write") == {"storage.Other.apply"}
    assert warm.find_related_tests("storage.Backend._commit") == []
    assert_cold(warm)


def test_delegation_follows_factory_return_type_and_delegate_c3(tmp_path):
    write(
        tmp_path,
        "services.py",
        """
        class Root:
            def apply(self): pass
        class Left(Root): pass
        class Right(Root):
            def apply(self): pass
        class Backend(Left, Right): pass
        class Proxy:
            default = "primary"
            def service(self, key) -> "Backend": return Backend()
            def __getattr__(self, key):
                return getattr(self.service(self.default), key)
        class Child(Proxy):
            def service(self, key) -> Root: return Root()
        class Unknown(Proxy):
            def service(self, key) -> Backend | Root: pass
        class Simple:
            def service(self) -> Backend: return Backend()
            def __getattr__(self, key): return getattr(self.service(), key)
        class Unannotated(Simple):
            def service(self): return Backend()
        def test_main(proxy: Proxy): proxy.apply()
        def test_child(proxy: Child): proxy.apply()
        def test_unknown(proxy: Unknown): proxy.apply()
        def test_simple(proxy: Simple): proxy.apply()
        def test_untyped(proxy: Unannotated): proxy.apply()
        """,
    )
    index = DependencyGraph.from_directory(tmp_path)
    assert calls(index, "services.test_main") == {"services.Right.apply"}
    assert calls(index, "services.test_child") == {"services.Root.apply"}
    assert not calls(index, "services.test_unknown")
    assert calls(index, "services.test_simple") == {"services.Right.apply"}
    assert not calls(index, "services.test_untyped")


def test_delegation_rejects_dynamic_conflicting_and_masked_targets(services):
    write(
        services,
        "client.py",
        """
        from services import Reader, Shadow
        class Valid:
            backend: Reader
            def __getattr__(self, key): return getattr(self.backend, key)
        class Computed:
            def __getattr__(self, key): return getattr(registry[key], key)
        class Mixed:
            def __init__(self, flag):
                self.backend = Reader()
                if flag: self.backend = Shadow()
            def __getattr__(self, key): return getattr(self.backend, key)
        class Mutable(Valid):
            def replace(self): self.backend = Shadow()
        class Conditional(Valid):
            def __getattr__(self, key):
                if key == 'fetch': raise AttributeError
                return getattr(self.backend, key)
        class Renamed(Valid):
            def __getattr__(self, key): return getattr(self.backend, "other")
        class Masked(Valid):
            fetch = None
        class Opaque(Valid):
            def __getattribute__(self, key): return registry[key]
        class DynamicReader(Reader):
            def __getattribute__(self, key): return registry[key]
        class DynamicTarget(Valid):
            backend: DynamicReader
        class Partial(Valid, External): pass
        def good(x: Valid): x.fetch()
        def bad(a: Computed, b: Mixed, c: Mutable, d: Conditional, e: Renamed,
                f: Masked, g: Opaque, h: Partial, i: DynamicTarget):
            a.fetch()
            b.fetch()
            c.fetch()
            d.fetch()
            e.fetch()
            f.fetch()
            g.fetch()
            h.fetch()
            i.fetch()
        """,
    )
    write(
        services,
        "shadow.py",
        """
        from services import Reader
        def getattr(obj, name): return None
        class Proxy:
            backend: Reader
            def __getattr__(self, key): return getattr(self.backend, key)
        def bad(x: Proxy): x.fetch()
        """,
    )
    index = DependencyGraph.from_directory(services)
    assert calls(index, "client.good") == {"services.Reader.fetch"}
    assert not calls(index, "client.bad")
    assert not calls(index, "shadow.bad")


def test_delegation_cycles_terminate_at_a_real_method_or_a_miss(tmp_path):
    write(
        tmp_path,
        "proxy.py",
        """
        class A:
            target: "B"
            def __getattr__(self, name): return getattr(self.target, name)
        class B:
            target: A
            def __getattr__(self, name): return getattr(self.target, name)
            def save(self): pass
        class Unrelated:
            def missing(self): pass
        def test_cycle(a: A):
            a.save()
            a.missing()
        """,
    )
    index = DependencyGraph.from_directory(tmp_path)
    assert calls(index, "proxy.test_cycle") == {"proxy.B.save"}
    assert not index.find_related_tests("proxy.Unrelated.missing")


def test_with_targets_follow_entry_results_and_refresh(tmp_path, parsed):
    root, cache = tmp_path / "repo", tmp_path / "cache"
    api = write(
        root,
        "api.py",
        '''
        class Session:
            def __enter__(self):
                """Start a transaction."""
                self.ready = True
                return self
            def __exit__(self, *args): pass
            def commit(self): pass

        class Client:
            def send(self): pass

        class Manager:
            def __enter__(self) -> "Client": return Client()
            def __exit__(self, *args): pass
            def send(self): pass

        def open_client() -> Manager: return Manager()
        ''',
    )
    write(
        root,
        "test_api.py",
        """
        from api import Session, open_client
        def test_delivery():
            with Session() as s, open_client() as client:
                s.commit()
                client.send()
        """,
    )
    index = DependencyGraph.from_directory(root, cache_dir=cache)
    test = "test_api.test_delivery"
    assert calls(index, test) == {
        "api.Session",
        "api.open_client",
        "api.Session.commit",
        "api.Client.send",
    }
    assert index.find_related_tests("Session.commit") == [test]
    assert index.find_related_tests("Client.send") == [test]
    assert not index.find_related_tests("Manager.send")
    parsed.clear()
    warm = DependencyGraph.from_directory(root, cache_dir=cache)
    assert not parsed
    assert nx.utils.graphs_equal(index.graph, warm.graph)
    api.write_bytes(api.read_bytes().replace(b"return self", b"return dynamic()"))
    assert warm.refresh()
    assert parsed == ["api.py"]
    assert not warm.find_related_tests("Session.commit")
    assert warm.find_related_tests("Client.send") == [test]
    assert_cold(warm)


def test_with_inherited_self_and_explicit_entry_annotations(tmp_path):
    write(
        tmp_path,
        "store.py",
        """
        from typing import Self
        class Base:
            def __enter__(self) -> Self: ...
            def commit(self): pass
        class Session(Base):
            def commit(self): pass
        class Proxy(Base):
            def __enter__(self) -> "Session": return Session()
            def commit(self): pass
        class Unknown(Base):
            def __enter__(self): return lookup()
        def test_inherited(ctx: Session):
            with ctx as s: s.commit()
        def test_override():
            with Proxy() as s: s.commit()
        def test_unknown():
            with Unknown() as s: s.commit()
        """,
    )
    index = DependencyGraph.from_directory(tmp_path)
    assert index.find_related_tests("Session.commit") == [
        "store.test_inherited",
        "store.test_override",
    ]
    assert not index.find_related_tests("Base.commit")
    assert not index.find_related_tests("Proxy.commit")


def test_with_self_alias_preserves_facade_dispatch_and_respects_shadowing(services):
    write(
        services,
        "handles.py",
        """
        from typing import Self as Current
        from services import Reader, Shadow
        class Facade:
            backend: Reader
            def __enter__(self) -> "Current": ...
            def __getattr__(self, name): return getattr(self.backend, name)
        class Self(Shadow): pass
        class Wrapper(Facade):
            def __enter__(self) -> Self: return Self()
        def test_forward():
            with Facade() as handle: handle.fetch()
        def test_redirect():
            with Wrapper() as handle: handle.fetch()
        """,
    )
    index = DependencyGraph.from_directory(services)
    assert index.find_related_tests("Reader.fetch") == ["handles.test_forward"]
    assert index.find_related_tests("Shadow.fetch") == ["handles.test_redirect"]


def test_with_rejects_unknown_entries_and_conflicting_assignments(tmp_path):
    write(
        tmp_path,
        "db.py",
        """
        class Session:
            def __enter__(self) -> "Session": return self
            def commit(self): pass
        class UnknownWrapper:
            def __enter__(self): return registry[key]
            def commit(self): pass
        class Mixed(Session):
            def __enter__(self):
                if flag: return UnknownWrapper()
                return self
        class Plain:
            def commit(self): pass
        def other() -> UnknownWrapper: return UnknownWrapper()
        def create() -> Plain: return Plain()
        def test_good():
            with Session() as s: s.commit()
        def test_direct():
            with Plain() as p: p.commit()
        def test_unknown():
            with UnknownWrapper() as w: w.commit()
            with Mixed() as m: m.commit()
            with create() as p: p.commit()
        def test_rebound():
            with Session() as s:
                s.commit()
                s = other()
                s.commit()
        def test_reused():
            with Session() as s: s.commit()
            with registry[key] as s: s.commit()
        def test_unpack():
            with Session() as (s, t): s.commit()
        """,
    )
    index = DependencyGraph.from_directory(tmp_path)
    assert index.find_related_tests("Session.commit") == ["db.test_good"]
    assert index.find_related_tests("Plain.commit") == ["db.test_direct"]
    assert not index.find_related_tests("UnknownWrapper.commit")


def test_async_with_uses_only_async_entry(services):
    write(
        services,
        "remote.py",
        """
        from services import Reader, Shadow
        class SyncOnly:
            def __enter__(self) -> Shadow: return Shadow()
            def fetch(self): pass
        class AsyncSession(SyncOnly):
            async def __aenter__(self): return self
            async def fetch(self): pass
        class Pool(SyncOnly):
            async def __aenter__(self) -> Reader: return Reader()
        class Unknown(SyncOnly):
            async def __aenter__(self): return choose()
        async def test_async():
            async with AsyncSession() as s: await s.fetch()
            async with Pool() as client: client.fetch()
        async def test_missing():
            async with SyncOnly() as s: await s.fetch()
            async with Unknown() as u: await u.fetch()
        def test_sync():
            with AsyncSession() as s: s.fetch()
        """,
    )
    index = DependencyGraph.from_directory(services)
    assert index.find_related_tests("AsyncSession.fetch") == ["remote.test_async"]
    assert index.find_related_tests("Reader.fetch") == ["remote.test_async"]
    assert index.find_related_tests("Shadow.fetch") == ["remote.test_sync"]
    assert not index.find_related_tests("SyncOnly.fetch")
