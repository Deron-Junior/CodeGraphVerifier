"""Materialize pinned local Git trees without checkout hooks or a shared index."""

import io
import os
import subprocess
from pathlib import Path, PureWindowsPath


def git(root: Path, *args: str, data: bytes = b"") -> bytes:
    # Ignore inherited worktree/index overrides. Never fetch missing promisor objects.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1", GIT_TERMINAL_PROMPT="0")
    result = subprocess.run(
        ["git", "-c", f"safe.directory={root.resolve().as_posix()}", *args],
        cwd=root,
        env=env,
        input=data,
        capture_output=True,
        timeout=90,
        check=False,
    )
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", "replace").strip() or "Git failed")
    return result.stdout


def relative_path(name: str) -> Path:
    if (
        not name
        or "\\" in name
        or ":" in name
        or PureWindowsPath(name).anchor
        or any(part.lower() in ("", ".", "..", ".git") for part in name.split("/"))
    ):
        raise ValueError(f"Invalid repository path: {name!r}")
    return Path(name)


def tree(repo: Path, commit: str) -> dict[str, tuple[str, str]]:
    """Read tracked regular files only. Reject symlinks and submodules explicitly."""
    files = {}
    for entry in git(repo, "ls-tree", "-rz", "--full-tree", commit).split(b"\0"):
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        mode, _, oid = metadata.decode().split()
        name = raw_path.decode()
        relative_path(name)
        if mode not in {"100644", "100755"}:
            raise ValueError(f"Unsupported Git entry {name} ({mode})")
        files[name] = (mode, oid)
    return files


def export(repo: Path, files: dict[str, tuple[str, str]], root: Path) -> None:
    """Write exact blobs, without .git, clean/smudge filters or export substitutions."""
    root.mkdir(parents=True, exist_ok=True)
    # Bound batch size to avoid holding an entire large repository in memory.
    entries = list(files.items())
    for start in range(0, len(entries), 64):
        group = entries[start : start + 64]
        ids = "".join(f"{oid}\n" for _, (_, oid) in group)
        stream = io.BytesIO(git(repo, "cat-file", "--batch", data=ids.encode()))
        for name, (mode, oid) in group:
            actual, kind, size = stream.readline().decode().split()
            if actual != oid or kind != "blob":
                raise ValueError(f"Missing Git blob for {name}")
            path = root / relative_path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            content = stream.read(int(size))
            if stream.read(1) != b"\n":
                raise ValueError(f"Incomplete Git blob for {name}")
            path.write_bytes(content)
            if mode == "100755":
                path.chmod(0o755)
