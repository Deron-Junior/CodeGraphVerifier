"""Check the tracked TinyDB manifest without a clone, a model or network access."""

import json
import re
from pathlib import Path

from benchmarks.historical import load_tasks

CORPUS = Path(__file__).resolve().parents[1] / "benchmarks" / "external_corpus.json"


def test_external_corpus(tmp_path):
    # The runner resolves paths strictly, but loading the manifest needs no Git objects.
    repo = tmp_path / "tinydb"
    repo.mkdir()
    manifest = tmp_path / CORPUS.name
    manifest.write_bytes(CORPUS.read_bytes())
    tasks = load_tasks(manifest)
    assert len(tasks) == len({task.task_id for task in tasks}) == 2
    assert {task.test_origin for task in tasks} == {"existing", "added_in_fix"}
    assert len({task.fix_commit for task in tasks}) == 2
    for task in tasks:
        assert task.repo_path == repo.resolve()
        assert re.fullmatch(r"tinydb-[a-z]+(?:-[a-z]+)*", task.task_id)
        assert task.parent_commit != task.fix_commit
        for revision in (task.parent_commit, task.fix_commit):
            assert re.fullmatch(r"[a-f0-9]{40}", revision)
            assert len(set(revision)) > 1
        assert task.seed_hint is None
        assert len(task.issue_description.split()) >= 10
        assert all(re.fullmatch(r"tinydb(?:\.\w+){2,}", s) for s in task.reference_symbols)
        for node in task.regression_tests:
            assert re.fullmatch(r"tests/test_\w+\.py::test_\w+", node)
            assert node.split("::")[-1] not in task.issue_description


def test_manifest_contains_no_local_paths_placeholders_or_credentials():
    for record in json.loads(CORPUS.read_text(encoding="utf-8")):
        assert record["repo_path"] == "tinydb"
        # Exempt the pinned Git object IDs from the long opaque token check.
        metadata = {k: v for k, v in record.items() if k not in {"parent_commit", "fix_commit"}}
        assert not re.search(
            r"(?i)placeholder|example|todo|replace.me|changeme|<[^>]+>|\$\{|://|"
            r"api[_-]?key|password|secret|bearer\s|private key|sk-|gh[pousr]_|"
            r"github_pat_|[a-z0-9]{24,}",
            json.dumps(metadata),
        )
