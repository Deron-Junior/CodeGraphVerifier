"""Shared real Git history for historical retrieval and agent tests."""

import difflib
import json
import os
import subprocess
from pathlib import Path

PARENT = '''def charge(grams):
    """Freight billing uses started kilograms."""
    return grams // 1000
'''
FIX = PARENT.replace("grams //", "(grams + 999) //")
REGRESSION = "from cost import charge\n\ndef test_freight():\n    assert charge(1001) == 2\n"


def make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "parcel"
    repo.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        GIT_AUTHOR_NAME="Fixture",
        GIT_COMMITTER_NAME="Fixture",
        GIT_AUTHOR_EMAIL="fixture@example.org",
        GIT_COMMITTER_EMAIL="fixture@example.org",
        GIT_AUTHOR_DATE="2024-01-01T00:00:00Z",
        GIT_COMMITTER_DATE="2024-01-01T00:00:00Z",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
    )

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "core.autocrlf=false", *args], cwd=repo, env=env, text=True
        ).strip()

    def commit(message):
        git("add", ".")
        git("commit", "-qm", message)
        return git("rev-parse", "HEAD")

    git("init", "-q", "-b", "main")
    (repo / "cost.py").write_text(PARENT, encoding="utf-8")
    (repo / "test_api.py").write_text(
        "from cost import charge\n\ndef test_whole():\n    assert charge(3000) == 3\n"
        "\ndef test_started():\n    assert charge(1002) == 2\n",
        encoding="utf-8",
    )
    (repo / "test_changed.py").write_text("def test_old_secret(): pass\n", encoding="utf-8")
    parent = commit("Round parcel rates down")
    (repo / "cost.py").write_text(FIX + "\ndef fix_only_secret(): pass\n", encoding="utf-8")
    (repo / "test_hidden.py").write_text(REGRESSION, encoding="utf-8")
    (repo / "test_changed.py").write_text(
        REGRESSION.replace("test_freight", "test_new_secret"), encoding="utf-8"
    )
    fix = commit("Bill for started kilograms")
    (repo / "cost.py").write_text("def dirty_secret(): pass\n", encoding="utf-8")
    (repo / "untracked.py").write_text("def stray_secret(): pass\n", encoding="utf-8")
    manifest = tmp_path / "cases.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "task_id": "parcel",
                    "repo_path": "parcel",
                    "parent_commit": parent,
                    "fix_commit": fix,
                    "issue_description": "Freight billing misses started kilograms",
                    "reference_symbols": ["cost.charge"],
                    "regression_tests": [
                        "test_hidden.py::test_freight",
                        "test_changed.py::test_new_secret",
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    return manifest


def diff(new):
    return "".join(
        difflib.unified_diff(
            PARENT.splitlines(True), new.splitlines(True), "a/cost.py", "b/cost.py"
        )
    )
