"""Exercise retrieval with natural language, overlapping impacts and small budgets."""

from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

import pytest

from analyzer import DependencyGraph
from retriever.issue_locator import HybridIssueLocator, tokenize_text


@pytest.mark.parametrize(
    ("plural", "identifier"),
    [
        ("IDs", "user_ids"),
        ("URLs", "fetch_urls"),
        ("APIs", "rest_apis"),
        ("DTOs", "load_dtos"),
        ("HTTPs", "use_https"),
    ],
)
def test_plural_acronyms_match_snake_case(plural: str, identifier: str):
    assert tokenize_text(plural) == [plural.lower()]
    assert tokenize_text(identifier) == [identifier.split("_")[0], plural.lower()]


def test_acronym_boundaries_inside_compound_identifiers():
    assert tokenize_text("fetchURLsByIDs") == ["fetch", "urls", "ids"]
    assert tokenize_text("HTMLParser") == ["html", "parser"]
    assert tokenize_text("parseHTTPResponse") == ["parse", "http", "response"]
    assert tokenize_text("XMLHttpRequest") == ["xml", "http", "request"]
    assert tokenize_text("HTTPUser") == ["http", "user"]


def test_temporal_words_do_not_outrank_reachable_id_test(tmp_path: Path):
    assert tokenize_text(
        "After before during since until first later still using several cache timeout"
    ) == ["cache", "timeout"]
    (tmp_path / "accounts.py").write_text(
        dedent('''
            def reconcile_account():
                """Reconcile stale account IDs."""
                return True

            def test_alpha_after_before():
                assert reconcile_account()

            def test_zeta_user_ids():
                assert reconcile_account()
        ''').lstrip(),
        encoding="utf-8",
    )
    locator = HybridIssueLocator(tmp_path)
    issue = "Reconcile stale account IDs after login before logout"
    assert [s["name"] for s in locator.search(issue)] == [
        "accounts.reconcile_account",
        "accounts.test_zeta_user_ids",
    ]
    result = locator.locate(issue, max_chars=250, top_k=1)
    assert result["related_tests"] == [
        "accounts.test_alpha_after_before",
        "accounts.test_zeta_user_ids",
    ]
    assert "def test_zeta_user_ids():\n    assert reconcile_account()" in result["code_slice"]
    assert "def test_alpha" not in result["code_slice"]


@pytest.fixture
def locator(tmp_path: Path) -> HybridIssueLocator:
    src = tmp_path / "src"
    src.mkdir()
    (src / "payments.py").write_text(
        dedent('''
            """Payments for a marketplace."""

            def apply(value: int) -> int:
                """Round fractional cents for international currency transfers."""
                return round(value)

            def finalize_invoice(value):
                """Reconcile the ledger balance."""
                return apply(value)

            class HTTPReceiptPrinter:
                """Print a restaurant voucher."""

                def sendCopy(self, destination_id: str, copies=1):
                    return destination_id

            def cancel(order: "PurchaseRequest"):
                """Возврат средств при отмене заказа."""
                return order
        ''').lstrip(),
        encoding="utf-8",
    )
    (tmp_path / "test_api.py").write_text(
        "from payments import finalize_invoice\n\n"
        "def test_totals():\n    assert finalize_invoice(4) == 4\n",
        encoding="utf-8",
    )
    return HybridIssueLocator(DependencyGraph.from_directory(tmp_path))


def test_description_without_symbol_name(locator: HybridIssueLocator):
    issue = "International transfers lose fractional cents when switching currency"
    context = locator.locate(issue, top_k=1)
    assert context["seeds"][0]["name"] == "payments.apply"
    assert context["related_tests"] == ["test_api.test_totals"]
    assert context["impact"]["affected_files"] == ["src/payments.py", "test_api.py"]
    nodes = {n["name"]: n["distance"] for n in context["impact"]["nodes"]}
    assert nodes["payments.apply"] == 0
    assert nodes["payments.finalize_invoice"] == 1
    assert nodes["test_api.test_totals"] == 2
    assert {
        "source": "payments.finalize_invoice",
        "target": "payments.apply",
        "kind": "calls",
    } in context["impact"]["edges"]
    code = context["code_slice"]
    assert code.startswith("# src/payments.py:3")
    assert (
        code.index("def apply")
        < code.index("def finalize_invoice")
        < code.index("def test_totals")
    )
    assert "class HTTPReceiptPrinter" not in code


def test_retrieval_fields(locator: HybridIssueLocator):
    expected = {
        "marketplace": "payments",
        "invoice": "payments.finalize_invoice",
        "HTTP receipt printer": "payments.HTTPReceiptPrinter",
        "restaurant voucher": "payments.HTTPReceiptPrinter",
        "send copy": "payments.HTTPReceiptPrinter.sendCopy",
        "destination": "payments.HTTPReceiptPrinter.sendCopy",
        "purchase request": "payments.cancel",
        "Не работает возврат средств": "payments.cancel",
    }
    for query, symbol in expected.items():
        assert locator.search(query, top_k=1)[0]["name"] == symbol, query


def test_overlapping_impacts_keep_shortest_distances(locator: HybridIssueLocator):
    query = "currency ledger balance"
    result = locator.locate(query, top_k=2)
    assert [s["name"] for s in result["seeds"]] == [
        "payments.finalize_invoice",
        "payments.apply",
    ]
    nodes = result["impact"]["nodes"]
    assert len({n["name"] for n in nodes}) == len(nodes)
    assert {n["name"] for n in nodes if n["distance"] == 0} == {
        "payments.apply",
        "payments.finalize_invoice",
    }
    assert result["related_tests"] == ["test_api.test_totals"]
    assert result["code_slice"].count("def finalize_invoice") == 1
    assert result == locator.locate(query, top_k=2)


def test_lexical_backups_share_a_bounded_slice_with_call_paths(tmp_path: Path):
    (tmp_path / "engine.py").write_text(
        dedent('''
            def adjust(n):
                """Decimal precision drift."""
                return n

            def estimate(n):
                """Decimal precision drift."""
                return n

            def measure(n):
                """Decimal precision drift."""
                return n

            def normalize(n):
                """Decimal precision."""
                return n
        ''').lstrip(),
        encoding="utf-8",
    )
    (tmp_path / "archive.py").write_text(
        'def adjust(n):\n    """Decimal."""\n    return -n\n\n'
        "def exported():\n    from engine import adjust\n    return adjust\n",
        encoding="utf-8",
    )
    (tmp_path / "api.py").write_text(
        "from engine import adjust\n\n"
        "def wrapper(n):\n    return adjust(n)\n\n"
        "def submit(n):\n    return wrapper(n)\n\n"
        "def batch(n):\n    # " + "x" * 1500 + "\n    return submit(n)\n",
        encoding="utf-8",
    )
    (tmp_path / "test_api.py").write_text(
        "from api import batch\n\ndef test_result():\n    assert batch(7) == 7\n",
        encoding="utf-8",
    )
    locator = HybridIssueLocator(tmp_path)
    query = "decimal precision drift"
    ranked = [s["name"] for s in locator.search(query)]
    assert ranked[3:] == ["engine.normalize", "archive.adjust"]
    plan = locator.plan(query, depth=3)
    assert [s["name"] for s in plan.seeds] == ranked[:3]
    assert plan.related_tests == ["test_api.test_result"]
    assert plan.names[:8] == [
        *ranked[:3],
        "api.wrapper",
        "test_api.test_result",
        "engine.normalize",
        "api.submit",
        "archive.adjust",
    ]
    assert len(plan.names) == len(set(plan.names))
    result = locator.locate(query, max_chars=800, depth=3)
    code = result["code_slice"]
    assert len(code) <= 800
    assert "return -n" in code and "def normalize" in code
    assert code.index("def wrapper") < code.index("def test_result") < code.index("return -n")
    assert "def exported" not in code
    assert "engine.normalize" not in {n["name"] for n in result["impact"]["nodes"]}


def test_distant_lexical_match_is_reserved_once_despite_many_tests(tmp_path: Path):
    (tmp_path / "ledger.py").write_text(
        'def convert():\n    """Currency rounding."""\n    return 0\n\n'
        "def wrap():\n    return convert()\n\n"
        "def publish_currency():\n    return wrap()\n",
        encoding="utf-8",
    )
    (tmp_path / "test_api.py").write_text(
        "from ledger import publish_currency\n\n"
        + "".join(f"def test_{i}():\n    assert publish_currency() == 0\n\n" for i in range(5)),
        encoding="utf-8",
    )
    locator = HybridIssueLocator(tmp_path)
    plan = locator.plan("currency rounding", top_k=1)
    assert plan.names == [
        "ledger.convert",
        "ledger.wrap",
        "test_api.test_0",
        "ledger.publish_currency",
        *plan.related_tests[1:],
    ]
    assert len(plan.related_tests) == 5


@pytest.mark.parametrize("direct", [True, False])
def test_reachable_tests_use_full_issue_scores_within_a_distance(tmp_path: Path, direct):
    wrapper = "" if direct else "\ndef check():\n    return validate_credential()\n"
    entry = "validate_credential" if direct else "check"
    (tmp_path / "auth.py").write_text(
        'def validate_credential():\n    """Validate credential token expiry."""\n'
        "    return True\n" + wrapper,
        encoding="utf-8",
    )
    (tmp_path / "test_api.py").write_text(
        f"from auth import {entry}\n\n"
        f"def test_alpha_unrelated():\n    assert {entry}()\n\n"
        f"def test_beta_other():\n    assert {entry}()\n\n"
        f"def test_zeta_token_expiry():\n    assert {entry}()\n\n"
        "def test_credential_token_expiry():\n    assert True\n",
        encoding="utf-8",
    )
    locator = HybridIssueLocator(tmp_path)
    issue = "Validate credential token expiry"
    seed = "auth.validate_credential"
    relevant = "test_api.test_zeta_token_expiry"
    unrelated = "test_api.test_credential_token_expiry"
    # The reachable match falls outside both the seed and lexical backup slots.
    assert [s["name"] for s in locator.search(issue)] == [seed, unrelated, relevant]
    with (
        patch.object(locator._bm25, "get_scores", wraps=locator._bm25.get_scores) as bm25,
        patch.object(
            locator._vectorizer, "transform", wraps=locator._vectorizer.transform
        ) as tfidf,
    ):
        plan = locator.plan(issue, top_k=1)
    bm25.assert_called_once()
    tfidf.assert_called_once()
    assert plan.related_tests == [
        "test_api.test_alpha_unrelated",
        "test_api.test_beta_other",
        relevant,
    ]
    assert unrelated not in plan.related_tests
    prefix = [seed] if direct else [seed, "auth.check"]
    assert plan.names[: len(prefix) + 1] == [*prefix, relevant]
    assert plan.names.index("test_api.test_alpha_unrelated") < plan.names.index(
        "test_api.test_beta_other"
    )
    budget = 250 if direct else 310
    result = locator.locate(issue, max_chars=budget, top_k=1)
    assert result["related_tests"] == plan.related_tests
    code = result["code_slice"]
    assert len(code) <= budget
    assert f"def test_zeta_token_expiry():\n    assert {entry}()" in code
    assert "def test_alpha" not in code
    assert "def test_credential" not in code


@pytest.mark.parametrize("near_name", ["test_basic", "test_token"])
def test_reachable_match_beyond_depth_wins_a_bounded_test_slot(tmp_path: Path, near_name: str):
    (tmp_path / "auth.py").write_text(
        dedent('''
            def validate_credential_token_expiry():
                """Validate credential token expiry."""
                return True

            def check(): return validate_credential_token_expiry()
            def submit(): return check()
        ''').lstrip(),
        encoding="utf-8",
    )
    (tmp_path / "test_api.py").write_text(
        "from auth import submit, validate_credential_token_expiry\n\n"
        f"def {near_name}(): assert validate_credential_token_expiry()\n"
        "def test_token_expiry(): assert submit()\n"
        "def test_validate_credential_token_expiry(): assert True\n",
        encoding="utf-8",
    )
    locator = HybridIssueLocator(tmp_path)
    issue = "Validate credential token expiry"
    seed = "auth.validate_credential_token_expiry"
    near = f"test_api.{near_name}"
    far = "test_api.test_token_expiry"
    decoy = "test_api.test_validate_credential_token_expiry"
    matches = [s["name"] for s in locator.search(issue)]
    assert matches[:3] == [seed, decoy, far]
    assert (near in matches) == (near_name == "test_token")
    impact = locator.index.get_impact_subgraph(seed, depth=3)
    assert impact.nodes[near]["distance"] == 1
    assert impact.nodes[far]["distance"] == 3

    plan = locator.plan(issue, top_k=1, depth=2)
    assert plan.related_tests == [near, far]
    assert far not in {n["name"] for n in plan.impact["nodes"]}
    assert plan.names[:4] == [seed, "auth.check", far, near]
    assert len(set(plan.names)) == len(plan.names)
    result = locator.locate(issue, max_chars=330, top_k=1, depth=2)
    assert result["related_tests"] == [near, far]
    code = result["code_slice"]
    assert len(code) <= 330
    assert "def test_token_expiry(): assert submit()" in code
    assert f"def {near_name}(" not in code
    assert decoy not in code


def test_relevance_overrides_distance_within_seed_and_helper_groups(tmp_path: Path):
    (tmp_path / "checkout.py").write_text(
        dedent('''
            def validate_credential():
                """Validate credential token expiry."""
                return _verify()
            def _verify(): return True
            def validate_token_expiry(): return False
            def submit(): return validate_credential()
            def batch(): return submit()
            def test_plain(): assert submit()
            def test_empty(): assert batch()
            def test_token(): assert batch()
            def test_token_expiry(): assert _verify()
        ''').lstrip(),
        encoding="utf-8",
    )
    locator = HybridIssueLocator(tmp_path)
    issue = "Validate credential token expiry"
    plan = locator.plan(issue, top_k=1, depth=3)
    assert plan.seeds[0]["name"] == "checkout.validate_credential"
    assert plan.names[:3] == [
        "checkout.validate_credential",
        "checkout._verify",
        "checkout.submit",
    ]
    assert [n for n in plan.names if n in plan.related_tests] == [
        "checkout.test_token",
        "checkout.test_plain",
        "checkout.test_empty",
        "checkout.test_token_expiry",
    ]


def test_private_callee_and_sibling_test_survive_a_small_budget(tmp_path: Path):
    (tmp_path / "queueing.py").write_text(
        dedent('''
            class Queue:
                def update(self, items):
                    """Reconcile pending reservations."""
                    return self._apply_batch(items)

                def remove(self):
                    return self._apply_batch([])

                def _apply_batch(self, items):
                    return len(items)

                def _unused(self):
                    return -1

            def submit():
                return Queue().update([1])
        ''').lstrip(),
        encoding="utf-8",
    )
    (tmp_path / "test_api.py").write_text(
        "from queueing import Queue, submit\n\n"
        "def test_submit():\n    assert submit() == 1\n\n"
        "def test_empty():\n    assert Queue().remove() == 0\n\n"
        "def test_unused():\n    assert Queue()._unused() == -1\n",
        encoding="utf-8",
    )
    locator = HybridIssueLocator(tmp_path)
    issue = "Reconcile pending reservations"
    assert locator.index.find_related_tests("queueing.Queue.update") == ["test_api.test_submit"]
    plan = locator.plan(issue, top_k=1)
    assert [s["name"] for s in plan.seeds] == ["queueing.Queue.update"]
    assert plan.names[:4] == [
        "queueing.Queue.update",
        "queueing.Queue._apply_batch",
        "queueing.submit",
        "test_api.test_submit",
    ]
    assert plan.related_tests == ["test_api.test_empty", "test_api.test_submit"]
    result = locator.locate(issue, max_chars=440, top_k=1)
    assert result["related_tests"] == plan.related_tests
    assert len(result["code_slice"]) <= 440
    assert "return len(items)" in result["code_slice"]
    assert "_unused" not in result["code_slice"]
    assert "queueing.Queue._unused" not in plan.names
    assert "queueing.Queue._apply_batch" not in {n["name"] for n in result["impact"]["nodes"]}


def test_shared_private_helper_precedes_callers_and_facade_tests(tmp_path: Path):
    (tmp_path / "engine.py").write_text(
        dedent('''
            class Engine:
                def publish(self):
                    """Reconcile shipments."""
                    return self._helper(self.prepare())

                def retry(self):
                    """Reconcile shipments."""
                    return self._helper(1)

                def _helper(self, n):
                    return n + 1

                def prepare(self):
                    return 1

            class Facade:
                def __init__(self):
                    self._engine = Engine()

                def __getattr__(self, name):
                    return getattr(self._engine, name)
        ''').lstrip(),
        encoding="utf-8",
    )
    (tmp_path / "jobs.py").write_text(
        "from engine import Engine, Facade\n\n"
        "def batch():\n    return Engine().publish()\n\n"
        "def scheduled():\n    return Facade().retry()\n",
        encoding="utf-8",
    )
    (tmp_path / "test_jobs.py").write_text(
        "from engine import Facade\nfrom jobs import batch\n\n"
        "def test_batch():\n    assert batch() == 2\n\n"
        "def test_facade():\n    assert Facade().retry() == 2\n",
        encoding="utf-8",
    )
    locator = HybridIssueLocator(tmp_path)
    issue = "Reconcile shipments"
    plan = locator.plan(issue, top_k=2)
    seeds = [s["name"] for s in plan.seeds]
    assert set(seeds) == {"engine.Engine.publish", "engine.Engine.retry"}
    assert plan.names == [
        *seeds,
        "engine.Engine._helper",
        "jobs.batch",
        "jobs.scheduled",
        "test_jobs.test_facade",
        "test_jobs.test_batch",
        "engine.Engine.prepare",
        "engine.Facade.__init__",
    ]
    distances = {n["name"]: n["distance"] for n in plan.impact["nodes"]}
    assert "engine.Engine._helper" not in distances
    assert distances["jobs.scheduled"] == distances["test_jobs.test_facade"] == 1
    assert distances["test_jobs.test_batch"] == 2

    tight = locator.locate(issue, max_chars=360, top_k=2)["code_slice"]
    assert len(tight) <= 360
    assert "return n + 1" in tight and "def batch" not in tight
    result = locator.locate(issue, max_chars=700, top_k=2)
    assert result["related_tests"] == ["test_jobs.test_batch", "test_jobs.test_facade"]
    code = result["code_slice"]
    assert len(code) <= 700
    assert code.index("def _helper") < code.index("def batch") < code.index("def scheduled")
    assert "assert Facade().retry() == 2" in code and "assert batch() == 2" in code


def test_recursive_helper_keeps_one_slot_and_its_reverse_distance(tmp_path: Path):
    (tmp_path / "walk.py").write_text(
        "def traverse(n):\n    return _step(n) if n else 0\n\n"
        "def _step(n):\n    return traverse(n - 1)\n\n"
        "def start():\n    return traverse(3)\n",
        encoding="utf-8",
    )
    plan = HybridIssueLocator(tmp_path).plan("traverse", top_k=1)
    assert plan.names == ["walk.traverse", "walk._step", "walk.start"]
    distances = {n["name"]: n["distance"] for n in plan.impact["nodes"]}
    assert distances["walk._step"] == distances["walk.start"] == 1


def test_forward_expansion_stays_local_and_one_hop(tmp_path: Path):
    (tmp_path / "other.py").write_text("def _external(): pass\n", encoding="utf-8")
    (tmp_path / "pipeline.py").write_text(
        dedent('''
            from other import _external

            def run():
                """Synchronize shipments."""
                announce()
                _check()
                _prepare()
                _external()
                Worker()._send()

            def announce(): pass
            def _check(): pass
            def _prepare():
                """Shipments."""
                _nested()
            def _nested(): pass

            class Worker:
                def _send(self): pass
        ''').lstrip(),
        encoding="utf-8",
    )
    locator = HybridIssueLocator(tmp_path)
    plan = locator.plan("Synchronize shipments", top_k=1)
    assert plan.names == [
        "pipeline.run",
        "pipeline._prepare",
        "pipeline._check",
        "pipeline.announce",
    ]
    assert locator.plan("Synchronize", top_k=1, depth=0).names == ["pipeline.run"]


def test_code_budget_counts_headers_and_unicode(locator: HybridIssueLocator):
    issue = "возврат средств"
    for limit in [0, 1, 25, 55, 80, 500]:
        context = locator.locate(issue, max_chars=limit)
        assert len(context["code_slice"]) <= limit
        assert bool(context["code_slice"]) == bool(limit)
        assert context["seeds"][0]["name"] == "payments.cancel"
    assert "Возврат" in locator.locate(issue)["code_slice"]


def test_no_spurious_seeds_and_invalid_options(locator: HybridIssueLocator, tmp_path: Path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert HybridIssueLocator(empty).search("invoice") == []
    for query in ["", "!!!", "quasars supernova"]:
        assert locator.locate(query) == {
            "seeds": [],
            "code_slice": "",
            "related_tests": [],
            "impact": {"nodes": [], "edges": [], "affected_files": []},
        }
    with pytest.raises(ValueError, match="top_k"):
        locator.search("invoice", top_k=0)
    with pytest.raises(ValueError, match="top_k"):
        locator.locate("invoice", top_k=0)
    with pytest.raises(ValueError, match="max_chars"):
        locator.locate("invoice", max_chars=-1)


def test_one_symbol_and_parent_directory(tmp_path: Path):
    folder = tmp_path / "shippingRates"
    folder.mkdir()
    (folder / "helper.py").write_text('"""Estimate postage."""\n', encoding="utf-8")
    locator = HybridIssueLocator(tmp_path)
    assert locator.search("shipping rates") == [{"name": "shippingRates.helper", "score": 1.0}]
