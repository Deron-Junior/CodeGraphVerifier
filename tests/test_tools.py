import json
from pathlib import Path

import pytest

from analyzer import DependencyGraph
from mcp_server.server import AnalysisTools


def test_context_locations_and_limits(tmp_path: Path):
    (tmp_path / "example.py").write_text(
        "def f(): pass\ndef g(): f()\ndef test_g(): g()\n", encoding="utf-8"
    )
    tools = AnalysisTools(DependencyGraph.from_directory(tmp_path))
    context = tools.impact("f", limit=2)
    assert [row["name"] for row in context] == ["example.f", "example.g"]
    assert context[1] == {
        "name": "example.g",
        "kind": "function",
        "path": "example.py",
        "line": 2,
        "end_line": 2,
        "distance": 1,
    }
    assert tools.related_tests("f") == ["example.test_g"]
    payload = [context, tools.related_tests("f"), tools.cycles()]
    assert json.loads(json.dumps(payload)) == payload
    with pytest.raises(ValueError, match="limit"):
        tools.impact("f", limit=0)
