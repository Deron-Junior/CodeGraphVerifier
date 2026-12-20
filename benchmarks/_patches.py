"""Evaluate trusted candidate diffs in disposable directories, outside the retrieval tree."""

import asyncio
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from mcp_server.sandbox import TestReport
from mcp_server.server import verify_patch_in_sandbox

from ._historical_git import git, relative_path


def verify(root: Path, targets: list[str] | None = None) -> TestReport:
    return asyncio.run(verify_patch_in_sandbox(str(root), targets))


def _apply(root: Path, patch: str, protected: set[str]) -> None:
    data = (patch.rstrip("\n") + "\n").encode()
    args = ("apply", "--no-index", "--whitespace=nowarn")
    stats = git(root, *args, "--numstat", "-z", "-", data=data)
    paths = []
    for line in stats.split(b"\0"):
        if not line:
            continue
        _, _, name = line.decode().split("\t", 2)
        path = relative_path(name)
        if (
            path.suffix != ".py"
            or name in protected
            or "tests" in path.parts
            or path.name.startswith("test_")
            or path.name.endswith("_test.py")
            or path.name in {"conftest.py", "setup.py"}
        ):
            raise ValueError(f"Only Python implementation patches are supported: {name}")
        paths.append(path)
    if not paths or any(
        line.startswith((b"rename ", b"copy ", b"new mode 12", b"new file mode 12"))
        for line in data.splitlines()
    ):
        raise ValueError("Expected a non-empty unified diff for regular files")
    git(root, *args, "-", data=data)
    for path in paths:
        changed = root / path
        if changed.is_symlink() or not changed.resolve().is_relative_to(root):
            raise ValueError(f"Invalid patch path: {path}")
        if changed.exists():
            compile(changed.read_bytes(), str(path), "exec")


def evaluate_patch(
    parent: Path, hidden: Path, targets: list[str], patch: str, baseline: TestReport
) -> dict:
    """Compare failures by identity. Run the original suite separately from hidden tests."""
    start = perf_counter()
    result = {
        "status": "unparseable",
        "regressions": None,
        "new_failures": None,
        "regression_suite": None,
        "full_suite": None,
    }
    with TemporaryDirectory(prefix="cgv-attempt-") as tmp:
        candidate = Path(tmp) / parent.name
        shutil.copytree(parent, candidate)
        try:
            _apply(candidate, patch, {t.split("::")[0] for t in targets})
        except (ValueError, SyntaxError, UnicodeError) as exc:
            result["error"] = str(exc)
        else:
            # Keep the original suite intact even if the fix replaced a test file.
            full = verify(candidate)
            shutil.copytree(hidden, candidate, dirs_exist_ok=True)
            regression = verify(candidate, targets)
            result.update(full_suite=full, regression_suite=regression)
            if full["exit_code"] in {0, 1, 5} and not full["errors"]:
                new = sorted(set(full["failed_tests"]) - set(baseline["failed_tests"]))
                result.update(new_failures=new, regressions=len(new))
            if full["timed_out"] or regression["timed_out"]:
                result["status"] = "timeout"
            elif (
                regression["status"] == "passed"
                and regression["passed"] >= len(targets)
                and not regression["skipped"]
                and (
                    full["status"] == "passed"
                    or full["exit_code"] == baseline["exit_code"] == 5
                )
            ):
                result["status"] = "passed"
            else:
                result["status"] = "failed"
    result["evaluation_sec"] = perf_counter() - start
    return result
