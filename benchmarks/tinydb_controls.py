"""Export TinyDB implementation diffs for unpaired historical positive controls."""

import argparse
import json
from pathlib import Path

from ._historical_git import git
from .historical import load_tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    controls = {}
    for task in load_tasks(args.manifest):
        patch = git(
            task.repo_path,
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            task.parent_commit,
            task.fix_commit,
            "--",
            "tinydb/",
        ).decode("utf-8")
        if not patch:
            raise ValueError(f"No implementation patch for {task.task_id}")
        # The evaluator needs a method key. Use just one slot to avoid a paired score.
        controls[task.task_id] = {"graph_hybrid": {"patch": patch, "token_budget": 2000}}
    args.output.write_text(json.dumps(controls, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
