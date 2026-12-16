"""Extract source-level facts without importing the project being analysed."""

from __future__ import annotations

import ast
import os
import tokenize
from contextlib import suppress
from dataclasses import dataclass, field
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
    # Simple local assignments such as "service = Service()".
    bindings: dict[str, str | None] = field(default_factory=dict)
    docstring: str = ""


@dataclass
class Project:
    root: Path
    symbols: dict[str, Symbol] = field(default_factory=dict)
    errors: dict[Path, str] = field(default_factory=dict)


def _source(node: ast.AST | None) -> str | None:
    return ast.unparse(node) if node is not None else None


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
    def __init__(self, project: Project, module: Symbol, package: str) -> None:
        self.project = project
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
        self.project.symbols[symbol.name] = symbol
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
        if node.level:
            # Keep the original dots if the import crosses the package boundary.
            with suppress(ImportError):
                module = resolve_name(module, self.package)
        for item in node.names:
            self.scope.imports.append(
                Import(module, item.name, item.asname, node.level, node.lineno)
            )

    def visit_Call(self, node: ast.Call) -> None:
        self.scope.calls.append(Call(ast.unparse(node.func), node.lineno, node.col_offset))
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Name):
                self._bind(target.id, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if isinstance(node.target, ast.Name) and node.value:
            self._bind(node.target.id, node.value)
        self.generic_visit(node)

    def _bind(self, name: str, value: ast.expr) -> None:
        inferred = ast.unparse(value.func) if isinstance(value, ast.Call) else None
        if name in self.scope.bindings and self.scope.bindings[name] != inferred:
            inferred = None
        self.scope.bindings[name] = inferred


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

    def parse_project(self, root: str | Path) -> Project:
        root = Path(root).resolve()
        if not root.is_dir():
            raise NotADirectoryError(root)
        project = Project(root)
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
                if filename.endswith(".py") and not path.is_symlink():
                    self._parse_file(path, project)
        return project

    def _parse_file(self, path: Path, project: Project) -> None:
        relative = path.relative_to(project.root)
        parts = list(relative.with_suffix("").parts)
        if (project.root / "__init__.py").is_file():
            parts.insert(0, project.root.name)
        elif (
            len(parts) > 1
            and parts[0] == "src"
            and not (project.root / "src/__init__.py").is_file()
        ):
            parts.pop(0)
        package_init = parts[-1] == "__init__"
        if package_init:
            parts.pop()
        name = ".".join(parts)
        if name in project.symbols:
            raise ValueError(
                f"Duplicate symbol {name!r} in {relative} and {project.symbols[name].path}"
            )
        try:
            with tokenize.open(path) as source:
                code = source.read()
            tree = ast.parse(code, filename=str(relative))
        except (OSError, SyntaxError, UnicodeError) as exc:
            project.errors[relative] = str(exc)
            return
        module = Symbol(name, "module", name, None, relative, 1, max(1, len(code.splitlines())))
        module.docstring = ast.get_docstring(tree) or ""
        project.symbols[name] = module
        package = name if package_init else name.rpartition(".")[0]
        _Visitor(project, module, package).visit(tree)


def parse_project(root: str | Path) -> Project:
    return ASTParser().parse_project(root)
