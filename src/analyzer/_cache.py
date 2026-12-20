"""Opt-in, versioned JSON snapshots. No executable serialization or cached graph edges."""

import hashlib
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import TypeAdapter, ValidationError

from .ast_parser import FileState

_FILES = TypeAdapter(list[FileState])
_SCHEMA = 1


class ModuleCache:
    def __init__(self, directory: Path, root: Path):
        key = f"{_SCHEMA}:{sys.implementation.cache_tag}:{root}"
        self.path = directory / f"cgv-{hashlib.sha256(key.encode()).hexdigest()}.json"

    def load(self) -> dict[Path, FileState]:
        try:
            records = _FILES.validate_json(self.path.read_bytes())
        except (FileNotFoundError, ValidationError):
            return {}
        return {
            file.path: file
            for file in records
            if not file.path.anchor
            and ".." not in file.path.parts
            and all(
                s.path.parts == file.path.parts and s.name == name
                for name, s in file.symbols.items()
            )
        }

    def save(self, files: dict[Path, FileState]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = _FILES.dump_json(list(files.values()))
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(data)
        try:
            temp.replace(self.path)
        finally:
            temp.unlink(missing_ok=True)
