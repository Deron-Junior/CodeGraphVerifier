"""Exercise retrieval with natural language, overlapping impacts and small budgets."""

from pathlib import Path
from textwrap import dedent

import pytest

from analyzer import DependencyGraph
from retriever.issue_locator import HybridIssueLocator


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
    with pytest.raises(ValueError, match="max_chars"):
        locator.locate("invoice", max_chars=-1)


def test_one_symbol_and_parent_directory(tmp_path: Path):
    folder = tmp_path / "shippingRates"
    folder.mkdir()
    (folder / "helper.py").write_text('"""Estimate postage."""\n', encoding="utf-8")
    locator = HybridIssueLocator(tmp_path)
    assert locator.search("shipping rates") == [{"name": "shippingRates.helper", "score": 1.0}]
