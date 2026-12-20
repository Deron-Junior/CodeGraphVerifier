"""Small, executable Python regressions. Labels never enter the indexed checkout."""

from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent


@dataclass(frozen=True)
class Case:
    name: str
    issue: str
    files: dict[str, str]
    gold_symbols: tuple[str, ...]
    gold_files: tuple[str, ...]
    gold_tests: tuple[str, ...]
    # Shortest test-to-defect call distance in this fixture.
    hops: int

    def write(self, root: Path) -> None:
        for relative, source in self.files.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(dedent(source).strip() + "\n", encoding="utf-8", newline="\n")


def _freight() -> Case:
    return Case(
        name="parcel_rounding",
        issue="Freight undercharges fractional kilograms just above the parcel threshold.",
        files={
            "carrier/__init__.py": "",
            "carrier/rates.py": '''
                def billable(grams):
                    """Round fractional kilograms up to the next parcel threshold."""
                    if grams <= 0:
                        raise ValueError("empty shipment")
                    return max(1, grams // 1000)
            ''',
            "carrier/quote.py": """
                from .rates import billable as units

                def estimate(weight):
                    return 250 + 70 * units(weight)
            """,
            "store.py": """
                from carrier.quote import estimate

                def checkout(basket):
                    subtotal = sum(item["price"] for item in basket)
                    return subtotal + estimate(sum(item["weight"] for item in basket))
            """,
            "tests/test_store.py": """
                from store import checkout

                def test_large_order():
                    basket = [{"price": 800, "weight": 1001}]
                    assert checkout(basket) == 1190
            """,
            "freight.py": '''
                def billable(pallets):
                    """Freight limit for whole pallets at the depot."""
                    return 50 * pallets
            ''',
            "tests/test_freight.py": """
                from carrier.rates import billable as parcel_rate
                from freight import billable

                def test_freight_threshold():
                    assert billable(2) == 100

                def test_parcel_rate_export():
                    assert callable(parcel_rate)
            """,
        },
        gold_symbols=("carrier.rates.billable", "carrier.quote.estimate", "store.checkout"),
        gold_files=("carrier/rates.py", "carrier/quote.py", "store.py", "tests/test_store.py"),
        gold_tests=("tests.test_store.test_large_order",),
        hops=3,
    )


def _expiry() -> Case:
    return Case(
        name="session_boundary",
        issue="Session expiry accepts a credential exactly at the exclusive deadline.",
        files={
            "policy.py": '''
                def valid(now, deadline):
                    """Credential expiry uses an exclusive deadline."""
                    return now <= deadline
            ''',
            "gateway.py": """
                from policy import valid as allowed

                def authorize(record, now):
                    return allowed(now, record["until"]) and not record["disabled"]
            """,
            "tests/test_gateway.py": """
                from gateway import authorize

                def test_locked_out():
                    record = {"until": 60, "disabled": False}
                    assert not authorize(record, 60)

                def test_disabled():
                    record = {"until": 60, "disabled": True}
                    assert not authorize(record, 12)
            """,
            "session_log.py": '''
                def valid(event):
                    """Session audit records require a timestamp."""
                    return "timestamp" in event
            ''',
            "tests/test_expiry.py": """
                import policy
                from session_log import valid

                def test_session_audit():
                    assert not valid({"deadline": 12})

                def test_credential_policy():
                    assert policy.valid.__name__ == "valid"
            """,
        },
        gold_symbols=("policy.valid", "gateway.authorize"),
        gold_files=("policy.py", "gateway.py", "tests/test_gateway.py"),
        gold_tests=("tests.test_gateway.test_locked_out",),
        hops=2,
    )


def _csv() -> Case:
    return Case(
        name="csv_quotes",
        issue="CSV fields with embedded double quotes corrupt the exported spreadsheet.",
        files={
            "codec.py": '''
                def escape(value):
                    """Protect CSV fields with embedded double quotes and delimiters."""
                    if ',' in value or '"' in value:
                        return '"' + value + '"'
                    return value
            ''',
            "records.py": """
                import codec

                def pack(values):
                    return ",".join(codec.escape(value) for value in values)
            """,
            "download.py": """
                from records import pack

                def build(rows):
                    return "\\n".join(pack(row) for row in rows)
            """,
            "tests/test_download.py": """
                import csv
                from download import build

                def test_author_names():
                    row = ['Sam "Jo" Lee', 'editor']
                    assert next(csv.reader([build([row])])) == row
            """,
            "html_tools.py": '''
                def escape(value):
                    """Replace double quotes in HTML attributes."""
                    return value.replace('"', '&quot;')
            ''',
            "tests/test_html.py": """
                from html_tools import escape

                def test_double_quotes():
                    assert escape('"') == '&quot;'
            """,
        },
        gold_symbols=("codec.escape", "records.pack", "download.build"),
        gold_files=("codec.py", "records.py", "download.py", "tests/test_download.py"),
        gold_tests=("tests.test_download.test_author_names",),
        hops=3,
    )


def _coupon() -> Case:
    return Case(
        name="coupon_cap",
        issue="Coupon cap regression in test_coupon_limit when a discount exceeds subtotal.",
        files={
            "pricing.py": '''
                def coupon_discount(subtotal, amount):
                    """Cap the coupon discount at the subtotal."""
                    if amount < 0:
                        raise ValueError("negative coupon")
                    return amount
            ''',
            "tests/test_checkout.py": """
                from pricing import coupon_discount

                def test_coupon_limit():
                    assert coupon_discount(500, 700) == 500

                def test_no_change():
                    assert coupon_discount(500, 0) == 0
            """,
            "catalog.py": """
                def subtotal(items):
                    return sum(items)
            """,
            "tests/test_catalog.py": """
                from catalog import subtotal

                def test_empty():
                    assert subtotal([]) == 0
            """,
        },
        gold_symbols=("pricing.coupon_discount",),
        gold_files=("pricing.py", "tests/test_checkout.py"),
        gold_tests=("tests.test_checkout.test_coupon_limit",),
        hops=1,
    )


def _durations() -> Case:
    """Several reports share a broken timedelta conversion and compete for the budget."""
    files = {
        "clock.py": '''
            def minutes(start, end):
                """Elapsed duration in minutes, including complete days."""
                if end < start:
                    raise ValueError("reversed interval")
                return (end - start).seconds // 60
        ''',
        "tests/test_clock.py": """
            from clock import minutes

            def test_duration_api():
                assert callable(minutes)
        """,
    }
    # Each consumer has a separate mapping from event fields to the report's schema.
    consumers = (
        ("rental", "pickup", "dropoff"),
        ("support", "opened", "resolved"),
        ("warehouse", "received", "shipped"),
        ("outage", "detected", "restored"),
        ("training", "started", "finished"),
        ("dispatch", "loaded", "delivered"),
        ("billing", "activation", "cancellation"),
        ("hospital", "admission", "discharge"),
        ("travel", "departure", "arrival"),
        ("audit", "submitted", "approved"),
    )
    for module, begin, finish in consumers:
        files[f"{module}.py"] = f'''
            from clock import minutes as span

            def summarize(event):
                """Build a {module} report for the dashboard."""
                if event.get("{finish}") is None:
                    return None
                start = event["{begin}"]
                stop = event["{finish}"]
                return {{"id": event["id"], "time": span(start, stop)}}
        '''
        files[f"tests/test_{module}.py"] = f'''
            from datetime import datetime
            from {module} import summarize

            def test_weekend():
                event = {{
                    "id": 42,
                    "{begin}": datetime(2025, 1, 3, 10, 0),
                    "{finish}": datetime(2025, 1, 6, 10, 30),
                }}
                assert summarize(event) == {{"id": 42, "time": 4350}}
        '''
    return Case(
        name="long_intervals",
        issue="Elapsed duration loses complete days when converting intervals to minutes.",
        files=files,
        gold_symbols=("clock.minutes", *(f"{m}.summarize" for m, _, _ in consumers)),
        gold_files=(
            "clock.py",
            *(f"{m}.py" for m, _, _ in consumers),
            *(f"tests/test_{m}.py" for m, _, _ in consumers),
        ),
        gold_tests=tuple(f"tests.test_{m}.test_weekend" for m, _, _ in consumers),
        hops=2,
    )


def dataset() -> tuple[Case, ...]:
    """Build fresh independent fixtures in a stable order."""
    return _freight(), _expiry(), _csv(), _coupon(), _durations()
