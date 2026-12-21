"""Extract source-level facts without importing the project being analysed."""

from __future__ import annotations

import ast
import hashlib
import os
from contextlib import suppress
from dataclasses import dataclass, field, replace
from importlib.util import resolve_name
from pathlib import Path
from typing import Literal

type Kind = Literal["module", "class", "function", "method"]
type Function = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True)
class Parameter:
    name: str
    kind: str
    annotation: str | None
    default: str | None


@dataclass(frozen=True)
class Import:
    """One binding per imported name. A plain import has no member."""

    module: str
    member: str | None
    alias: str | None
    level: int
    line: int
    relative: str = ""

    def in_package(self, package: str) -> Import:
        if not self.relative:
            return self
        module = self.relative
        with suppress(ImportError):
            module = resolve_name(module, package)
        return replace(self, module=module)

    @property
    def target(self) -> str:
        return f"{self.module}.{self.member}" if self.member else self.module

    @property
    def binding(self) -> str:
        return self.alias or self.member or self.module.split(".")[0]


@dataclass(frozen=True)
class Call:
    name: str
    line: int
    column: int
    target: str | None


@dataclass(frozen=True)
class Binding:
    annotation: str | None
    value: str | None
    enter: Literal["__enter__", "__aenter__"] | None = None


@dataclass(frozen=True)
class Delegation:
    attribute: str
    via_method: bool


@dataclass
class Symbol:
    name: str
    kind: Kind
    module: str
    parent: str | None
    path: Path
    line: int
    end_line: int
    parameters: tuple[Parameter, ...] = ()
    bases: tuple[str, ...] = ()
    decorators: tuple[str, ...] = ()
    returns: str | None = None
    is_async: bool = False
    imports: list[Import] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)
    bindings: dict[str, list[Binding]] = field(default_factory=dict)
    docstring: str = ""
    delegation: Delegation | None = None
    returns_self: bool = False


@dataclass(frozen=True)
class FileState:
    path: Path
    mtime_ns: int
    size: int
    sha256: str
    module: str
    symbols: dict[str, Symbol] = field(default_factory=dict)
    error: str | None = None

    def rebase(self, module: str, package: str) -> FileState:
        """A new root or src/__init__.py can change names without changing this file."""

        def qualify(name: str) -> str:
            return module + name[len(self.module) :]

        symbols = {
            qualify(name): replace(
                symbol,
                name=qualify(name),
                module=module,
                parent=qualify(symbol.parent) if symbol.parent else None,
                imports=[item.in_package(package) for item in symbol.imports],
            )
            for name, symbol in self.symbols.items()
        }
        return replace(self, module=module, symbols=symbols)


@dataclass
class Project:
    root: Path
    symbols: dict[str, Symbol] = field(default_factory=dict)
    errors: dict[Path, str] = field(default_factory=dict)
    files: dict[Path, FileState] = field(default_factory=dict)


def _chain(node: ast.expr) -> str | None:
    """Keep receiver structure once, without reparsing expressions during resolution."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and (owner := _chain(node.value)):
        return f"{owner}.{node.attr}"
    if isinstance(node, ast.Call):
        name = _chain(node.func)
        if name == "super" and (node.args or node.keywords):
            return None
        if name and not name.endswith("()"):
            return name + "()"
    return None


def _source(node: ast.AST | None) -> str | None:
    return ast.unparse(node) if node is not None else None


def _returns_self(node: Function) -> bool:
    """Require a final receiver return without competing exits or rebinding."""
    positional = node.args.posonlyargs + node.args.args
    last = node.body[-1]
    if not positional or not isinstance(last, ast.Return):
        return False
    receiver = positional[0].arg
    if not isinstance(last.value, ast.Name) or last.value.id != receiver:
        return False
    return not any(
        (isinstance(part, ast.Return) and part is not last)
        or isinstance(part, (ast.Yield, ast.YieldFrom))
        or (
            isinstance(part, ast.Name)
            and part.id == receiver
            and not isinstance(part.ctx, ast.Load)
        )
        for part in ast.walk(node)
    )


def _delegation(node: Function) -> Delegation | None:
    """Recognize only a direct, unconditional forwarding of the requested name."""
    if node.decorator_list or isinstance(node, ast.AsyncFunctionDef):
        return None
    args = node.args
    positional = args.posonlyargs + args.args
    if len(positional) != 2 or args.vararg or args.kwarg or args.kwonlyargs:
        return None
    body = node.body[1:] if ast.get_docstring(node) is not None else node.body
    if len(body) != 1 or not isinstance(body[0], ast.Return):
        return None
    match body[0].value:
        case ast.Call(
            func=ast.Name(id="getattr"), args=[receiver, ast.Name(id=key)], keywords=[]
        ) if key == positional[1].arg:
            via_method = isinstance(receiver, ast.Call)
            member = receiver.func if via_method else receiver
            if (
                isinstance(member, ast.Attribute)
                and isinstance(member.value, ast.Name)
                and member.value.id == positional[0].arg
            ):
                return Delegation(member.attr, via_method)
    return None


def _parameters(args: ast.arguments) -> tuple[Parameter, ...]:
    result = []

    def add(arg: ast.arg, kind: str, default: ast.expr | None = None) -> None:
        result.append(Parameter(arg.arg, kind, _source(arg.annotation), _source(default)))

    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults
    for i, (arg, default) in enumerate(zip(positional, defaults, strict=True)):
        kind = "positional_only" if i < len(args.posonlyargs) else "positional_or_keyword"
        add(arg, kind, default)
    if args.vararg:
        add(args.vararg, "var_positional")
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        add(arg, "keyword_only", default)
    if args.kwarg:
        add(args.kwarg, "var_keyword")
    return tuple(result)


class _Visitor(ast.NodeVisitor):
    def __init__(self, module: Symbol, package: str) -> None:
        self.symbols = {module.name: module}
        self.scope = module
        self.package = package

    def _definition(self, node: Function | ast.ClassDef, kind: Kind) -> Symbol:
        decorators = tuple(ast.unparse(d) for d in node.decorator_list)
        for decorator in node.decorator_list:
            self.visit(decorator)
        return Symbol(
            f"{self.scope.name}.{node.name}",
            kind,
            self.scope.module,
            self.scope.name,
            self.scope.path,
            node.lineno,
            node.end_lineno or node.lineno,
            decorators=decorators,
            docstring=ast.get_docstring(node) or "",
        )

    def _body(self, symbol: Symbol, body: list[ast.stmt]) -> None:
        self.symbols[symbol.name] = symbol
        parent, self.scope = self.scope, symbol
        for statement in body:
            self.visit(statement)
        self.scope = parent

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        symbol = self._definition(node, "class")
        symbol.bases = tuple(ast.unparse(base) for base in node.bases)
        for expr in [*node.bases, *node.keywords]:
            self.visit(expr)
        self._body(symbol, node.body)

    def visit_FunctionDef(self, node: Function) -> None:
        kind = "method" if self.scope.kind == "class" else "function"
        symbol = self._definition(node, kind)
        symbol.parameters = _parameters(node.args)
        symbol.returns = _source(node.returns)
        symbol.is_async = isinstance(node, ast.AsyncFunctionDef)
        if kind == "method" and node.name == "__getattr__" and symbol.name not in self.symbols:
            symbol.delegation = _delegation(node)
        if kind == "method" and node.name in {"__enter__", "__aenter__"}:
            symbol.returns_self = _returns_self(node)
        # Defaults are evaluated where the function is defined.
        for default in [*node.args.defaults, *node.args.kw_defaults]:
            if default is not None:
                self.visit(default)
        self._body(symbol, node.body)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Import(self, node: ast.Import) -> None:
        for item in node.names:
            self.scope.imports.append(Import(item.name, None, item.asname, 0, node.lineno))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = "." * node.level + (node.module or "")
        for item in node.names:
            binding = Import(
                module,
                item.name,
                item.asname,
                node.level,
                node.lineno,
                relative=module if node.level else "",
            )
            self.scope.imports.append(binding.in_package(self.package))

    def visit_Call(self, node: ast.Call) -> None:
        self.scope.calls.append(
            Call(ast.unparse(node.func), node.lineno, node.col_offset, _chain(node.func))
        )
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._bind(target, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._bind(node.target, node.value, _source(node.annotation))
        self.generic_visit(node)

    def visit_With(self, node: ast.With | ast.AsyncWith) -> None:
        enter = "__aenter__" if isinstance(node, ast.AsyncWith) else "__enter__"
        for item in node.items:
            if isinstance(item.optional_vars, ast.Name):
                # Keep even an unknown expression, so it invalidates a prior binding.
                binding = Binding(None, _chain(item.context_expr) or "", enter)
                self.scope.bindings.setdefault(item.optional_vars.id, []).append(binding)
        self.generic_visit(node)

    visit_AsyncWith = visit_With

    def _bind(
        self, target: ast.expr, value: ast.expr | None, annotation: str | None = None
    ) -> None:
        name = _chain(target)
        if name and ("." not in name or name.startswith("self.")):
            # An empty string denotes an assignment with no statically known receiver.
            expression = (_chain(value) or "") if value is not None else None
            self.scope.bindings.setdefault(name, []).append(Binding(annotation, expression))


class ASTParser:
    """Index a repository, treating a top-level src/ as an import root."""

    ignored = frozenset(
        {
            "__pycache__",
            "build",
            "dist",
            "env",
            "venv",
            "node_modules",
            "site-packages",
        }
    )

    def parse_project(
        self, root: str | Path, *, previous: dict[Path, FileState] | None = None
    ) -> Project:
        root = Path(root).resolve()
        if not root.is_dir():
            raise NotADirectoryError(root)
        project = Project(root)
        previous = previous or {}
        root_package = (root / "__init__.py").is_file()
        src_package = (root / "src/__init__.py").is_file()
        for directory, dirs, files in os.walk(root):
            dirs[:] = sorted(
                d
                for d in dirs
                if not d.startswith(".")
                and d not in self.ignored
                and not (Path(directory) / d).is_junction()
            )
            for filename in sorted(files):
                path = Path(directory) / filename
                if not filename.endswith(".py") or path.is_symlink():
                    continue
                relative = path.relative_to(root)
                parts = list(relative.with_suffix("").parts)
                if root_package:
                    parts.insert(0, root.name)
                elif len(parts) > 1 and parts[0] == "src" and not src_package:
                    parts.pop(0)
                is_init = parts[-1] == "__init__"
                if is_init:
                    parts.pop()
                name = ".".join(parts)
                package = name if is_init else name.rpartition(".")[0]
                try:
                    state = self._read(path, relative, name, package, previous.get(relative))
                except OSError as exc:
                    project.errors[relative] = str(exc)
                    continue
                if name in project.symbols:
                    prior = project.symbols[name].path
                    raise ValueError(f"Duplicate symbol {name!r} in {relative} and {prior}")
                project.files[relative] = state
                if state.error:
                    project.errors[relative] = state.error
                project.symbols.update(state.symbols)
        return project

    def _read(
        self, path: Path, relative: Path, name: str, package: str, old: FileState | None
    ) -> FileState:
        # Hash the exact bytes passed to ast.parse, even on a timestamp/size match.
        with path.open("rb") as stream:
            data = stream.read()
            mtime = os.fstat(stream.fileno()).st_mtime_ns
        digest = hashlib.sha256(data).hexdigest()
        if old and old.sha256 == digest and old.path.parts == relative.parts:
            if old.module != name:
                old = old.rebase(name, package)
            return old if old.mtime_ns == mtime else replace(old, mtime_ns=mtime)
        state = FileState(relative, mtime, len(data), digest, name)
        return self._parse_file(state, data, package)

    def _parse_file(self, state: FileState, data: bytes, package: str) -> FileState:
        try:
            tree = ast.parse(data, filename=str(state.path))
        except (SyntaxError, UnicodeError) as exc:
            return replace(state, error=str(exc))
        module = Symbol(
            state.module,
            "module",
            state.module,
            None,
            state.path,
            1,
            max(1, len(data.splitlines())),
            docstring=ast.get_docstring(tree) or "",
        )
        visitor = _Visitor(module, package)
        visitor.visit(tree)
        return replace(state, symbols=visitor.symbols)


def parse_project(root: str | Path) -> Project:
    return ASTParser().parse_project(root)
