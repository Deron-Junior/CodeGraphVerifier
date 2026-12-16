"""Conservative name resolution for repository-local definitions."""

from __future__ import annotations

import ast
from collections.abc import Iterator

from .ast_parser import Import, Project, Symbol


class Resolver:
    def __init__(self, project: Project):
        self.symbols = project.symbols
        self.imports = {
            s.name: {i.binding: i for i in s.imports if i.member != "*"}
            for s in self.symbols.values()
        }
        self.bases: dict[str, list[str]] = {}
        for symbol in self.symbols.values():
            if symbol.kind == "class":
                scope = self.symbols[symbol.parent]
                self.bases[symbol.name] = [
                    target
                    for base in symbol.bases
                    if (target := self.resolve(scope, base.split("[", 1)[0]))
                ]

    def imported(self, item: Import) -> str | None:
        """Follow re-exports, stopping on import cycles."""
        name = item.target
        seen = set()
        while name not in seen:
            if name in self.symbols:
                return name
            seen.add(name)
            module, _, attr = name.rpartition(".")
            alias = self.imports.get(module, {}).get(attr)
            if alias is None:
                break
            name = alias.target
        return None

    def member(self, owner: str, attr: str) -> str | None:
        return self._member(owner, attr, set())

    def _member(self, owner: str, attr: str, seen: set[str]) -> str | None:
        if owner in seen:
            return None
        seen.add(owner)
        candidate = f"{owner}.{attr}"
        if candidate in self.symbols:
            return candidate
        if alias := self.imports.get(owner, {}).get(attr):
            return self.imported(alias)
        for base in self.bases.get(owner, []):
            if found := self._member(base, attr, seen):
                return found
        return None

    def _scopes(self, symbol: Symbol) -> Iterator[Symbol]:
        yield symbol
        while symbol.parent:
            symbol = self.symbols[symbol.parent]
            # Methods do not close over names in the class namespace.
            if symbol.kind != "class":
                yield symbol

    def _name(self, scope: Symbol, name: str, seen: set[tuple[str, str]]) -> str | None:
        for local in self._scopes(scope):
            if local.kind == "method" and name in {"self", "cls"}:
                return local.parent
            if name in local.bindings:
                constructor = local.bindings[name]
                if not constructor or (local.name, name) in seen:
                    return None
                seen.add((local.name, name))
                target = self.resolve(local, constructor, seen)
                if target and self.symbols[target].kind == "class":
                    return target
                return None
            if any(p.name == name for p in local.parameters):
                return None
            candidate = f"{local.name}.{name}"
            if candidate in self.symbols:
                return candidate
            if item := self.imports[local.name].get(name):
                if not item.member and not item.alias:
                    # import pkg.tools binds pkg, even for namespace packages.
                    return item.binding
                return self.imported(item)
        return None

    def resolve(
        self, scope: Symbol, expression: str, seen: set[tuple[str, str]] | None = None
    ) -> str | None:
        """Resolve dotted references and method receivers, leaving dynamic calls unknown."""
        seen = set() if seen is None else seen
        if expression.isidentifier():
            target = self._name(scope, expression, seen)
            return target if target in self.symbols else None
        try:
            node = ast.parse(expression, mode="eval").body
        except SyntaxError:
            return None
        attrs = []
        while isinstance(node, ast.Attribute):
            attrs.append(node.attr)
            node = node.value

        if isinstance(node, ast.Name):
            target = self._name(scope, node.id, seen)
        elif isinstance(node, ast.Call) and attrs:
            if isinstance(node.func, ast.Name) and node.func.id == "super" and not node.args:
                method = next((s for s in self._scopes(scope) if s.kind == "method"), None)
                if not method:
                    return None
                attr = attrs.pop()
                target = None
                for base in self.bases.get(method.parent, []):
                    if target := self.member(base, attr):
                        break
            else:
                target = self.resolve(scope, ast.unparse(node.func), seen)
                if not target or self.symbols[target].kind != "class":
                    return None
        else:
            return None

        while target and attrs:
            attr = attrs.pop()
            if target not in self.symbols:  # implicit namespace package
                target = f"{target}.{attr}"
            else:
                target = self.member(target, attr)
        return target if target in self.symbols else None
