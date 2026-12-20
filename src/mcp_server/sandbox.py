"""Run trusted tests in a disposable checkout with a separate interpreter."""

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from contextlib import suppress
from pathlib import Path
from typing import Literal, TypedDict

from analyzer import ASTParser, parse_project

LOG_BYTES = 16_384
EXCLUDED = ASTParser.ignored | {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    ".tox",
    ".nox",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    ".cgv_cache",
    ".env",
    ".coverage",
}


class TestReport(TypedDict):
    status: Literal["passed", "failed", "timeout"]
    passed: int
    failed: int
    failed_tests: list[str]
    errors: int
    skipped: int
    duration_seconds: float
    exit_code: int | None
    timed_out: bool
    targets: list[str]
    error_log: str


def _snapshot(root: Path, work: Path) -> Path:
    def ignore(directory: str, names: list[str]) -> set[str]:
        skipped = set()
        for name in names:
            path = Path(directory) / name
            if (
                name in EXCLUDED
                or name.startswith((".venv", ".env."))
                or path == work
                or path.is_symlink()
                or path.is_junction()
                or (path.is_dir() and (path / "pyvenv.cfg").is_file())
            ):
                skipped.add(name)
        return skipped

    # A checkout with __init__.py is itself a package. Keep its qualified name.
    destination = work / "checkout" / (root.name or "repo")
    return shutil.copytree(root, destination, ignore=ignore)


def _node_ids(root: Path, targets: list[str]) -> list[str]:
    """Translate graph names to paths, never allowing pytest options or missing targets."""
    project = None
    ids = []
    for name in targets:
        if "::" in name:
            filename, *parts = name.split("::")
            path = Path(filename)
        else:
            if project is None:
                project = parse_project(root)
            symbol = project.symbols.get(name)
            if not symbol or symbol.kind not in {"function", "method"}:
                raise ValueError(f"Unknown test target: {name}")
            path = symbol.path
            parts = name.removeprefix(symbol.module + ".").split(".")
        if (
            path.anchor
            or ".." in path.parts
            or path.suffix != ".py"
            or path.as_posix().startswith(("-", "@"))
            or not parts[-1].startswith("test_")
            or not (root / path).is_file()
            or not (root / path).resolve().is_relative_to(root)
        ):
            raise ValueError(f"Invalid test target: {name}")
        ids.append("::".join([path.as_posix(), *parts]))
    return list(dict.fromkeys(ids))


def _environment(work: Path) -> dict[str, str]:
    keys = ("PATH", "SystemRoot", "WINDIR", "COMSPEC", "PATHEXT", "LANG", "LC_ALL")
    env = {key: os.environ[key] for key in keys if key in os.environ}
    for key in ("HOME", "USERPROFILE", "TMP", "TEMP", "TMPDIR"):
        env[key] = str(work)
    return env


def _stop(process: subprocess.Popen) -> None:
    """Stop the pytest process tree on timeout and reap the direct child."""
    if os.name == "nt":
        taskkill = Path(os.environ["SYSTEMROOT"]) / "System32" / "taskkill.exe"
        try:
            subprocess.run(
                [str(taskkill), "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
    else:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    if process.poll() is None:
        process.kill()
    process.wait()


def run_tests(root: Path, targets: list[str] | None = None) -> TestReport:
    timeout = int(os.getenv("CGV_TEST_TIMEOUT", "60"))
    if timeout <= 0:
        raise ValueError("CGV_TEST_TIMEOUT must be a positive number of seconds")
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="cgv-") as directory:
        work = Path(directory).resolve()
        repo = _snapshot(root, work)
        selected = _node_ids(repo, targets or [])
        report = work / "report.xml"
        # Import pytest before exposing the checkout on the isolated interpreter's path.
        command = [
            sys.executable,
            "-I",
            "-B",
            "-X",
            "utf8",
            "-c",
            "import pytest, sys; sys.path[:0] = ['.', 'src']; sys.exit(pytest.main())",
            "-q",
            "--tb=short",
            "--color=no",
            "-p",
            "no:cacheprovider",
            f"--junitxml={report}",
        ]
        if selected:
            command.extend(["-o", "addopts=", "--", *selected])

        timed_out = False
        with (
            tempfile.TemporaryFile() as output,
            subprocess.Popen(
                command,
                cwd=repo,
                env=_environment(work),
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=os.name != "nt",
            ) as process,
        ):
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                _stop(process)
            output.seek(0, os.SEEK_END)
            output.seek(max(0, output.tell() - LOG_BYTES))
            log = output.read().decode("utf-8", errors="replace")

        passed = failed = errors = skipped = 0
        failed_tests = []
        if not timed_out:
            try:
                for case in ET.parse(report).iter("testcase"):
                    if case.find("error") is not None or case.find("failure") is not None:
                        failed_tests.append(f"{case.get('classname')}::{case.get('name')}")
                    if case.find("error") is not None:
                        errors += 1
                    elif case.find("failure") is not None:
                        failed += 1
                    elif case.find("skipped") is not None:
                        skipped += 1
                    else:
                        passed += 1
            except (OSError, ET.ParseError):
                log += "\nMissing or invalid pytest XML report."
                errors += 1
        if timed_out:
            log += f"\npytest exceeded the {timeout}s timeout."
        success = process.returncode == 0 and not (timed_out or failed or errors)
        return TestReport(
            status="timeout" if timed_out else "passed" if success else "failed",
            passed=passed,
            failed=failed,
            failed_tests=sorted(set(failed_tests)),
            errors=errors,
            skipped=skipped,
            duration_seconds=round(time.monotonic() - start, 3),
            exit_code=None if timed_out else process.returncode,
            timed_out=timed_out,
            targets=selected,
            error_log="" if success else log.strip(),
        )
