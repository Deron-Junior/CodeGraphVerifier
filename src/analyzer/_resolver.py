"""Conservative name resolution for repository-local definitions."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from .ast_parser import Import, Project, Symbol

type Trail = frozenset[tuple[str, str]]


def _unquote(annotation: str) -> str:
    if annotation[:1] in ("'", '"') and annotation[-1:] == annotation[:1]:
        return annotation[1:-1]
    return annotation


@dataclass(frozen=True)
class _Ref:
    name: str
    # A value of type T can receive methods, but calling it is not a call to T().
    instance: bool = False


class Resolver:
    def __init__(self, project: Project):
        self.symbols = project.symbols
        self.imports: dict[str, dict[str, Import | None]] = {}
        self.mutable_fields: set[tuple[str, str]] = set()
        for symbol in self.symbols.values():
            if symbol.kind == "method" and not symbol.name.endswith(".__init__"):
                self.mutable_fields.update(
                    (symbol.parent, key.removeprefix("self."))
                    for key in symbol.bindings
                    if key.startswith("self.")
                )
            table: dict[str, Import | None] = {}
            for item in symbol.imports:
                if item.member == "*":
                    continue
                old = table.get(item.binding)
                # Multiple plain imports of submodules still bind the same package.
                plain = old and not any((old.member, old.alias, item.member, item.alias))
                if (
                    item.binding in table
                    and not plain
                    and (not old or old.target != item.target)
                ):
                    table[item.binding] = None
                else:
                    table[item.binding] = item
            self.imports[symbol.name] = table

        self.bases: dict[str, list[str]] = {}
        self.mro: dict[str, tuple[str, ...] | None] = {}
        for cls in self.symbols.values():
            if cls.kind != "class":
                continue
            bases = self.bases[cls.name] = []
            for expression in cls.bases:
                base = expression.split("[", 1)[0]
                target = self._type(self.symbols[cls.parent], base)
                if target:
                    bases.append(target)
                elif base != "object":
                    self.mro[cls.name] = None
        for name in self.bases:
            self._linearize(name)

        # Infer each link using ordinary lookup only, independent of class order.
        self.delegates: dict[str, str] = {}
        self.delegates = {
            name: target for name in self.bases if (target := self._delegate_type(name))
        }

    def _linearize(self, name: str) -> tuple[str, ...] | None:
        """C3 merge. Unknown, cyclic and inconsistent orders stay unresolved."""
        if name in self.mro:
            return self.mro[name]
        self.mro[name] = None  # also guards against a cycle in the base definitions
        parents = self.bases[name]
        sequences = []
        for parent in parents:
            order = self._linearize(parent)
            if order is None:
                return None
            sequences.append(list(order))
        sequences.append(parents.copy())
        result = [name]
        while any(sequences):
            candidate = next(
                (
                    seq[0]
                    for seq in sequences
                    if seq and not any(seq[0] in other[1:] for other in sequences)
                ),
                None,
            )
            if candidate is None:
                return None
            result.append(candidate)
            for seq in sequences:
                if seq and seq[0] == candidate:
                    seq.pop(0)
        self.mro[name] = tuple(result)
        return self.mro[name]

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

    def _static(self, owner: str, attr: str) -> str | None:
        candidate = f"{owner}.{attr}"
        if candidate in self.symbols:
            return candidate
        if alias := self.imports.get(owner, {}).get(attr):
            return self.imported(alias)
        return None

    def member(self, owner: str, attr: str, *, after_self: bool = False) -> str | None:
        order = self.mro.get(owner) or (owner,)
        for cls in order[1:] if after_self else order:
            if attr in self.symbols[cls].bindings:
                return None
            if target := self._static(cls, attr):
                return target
        return None

    def _scopes(self, symbol: Symbol) -> Iterator[Symbol]:
        yield symbol
        while symbol.parent:
            symbol = self.symbols[symbol.parent]
            if symbol.kind != "class":
                yield symbol

    def _shadows_builtin(self, scope: Symbol, name: str) -> bool:
        return any(
            name in local.bindings
            or name in self.imports[local.name]
            or f"{local.name}.{name}" in self.symbols
            or any(p.name == name for p in local.parameters)
            or any(item.member == "*" for item in local.imports)
            for local in self._scopes(scope)
        )

    def _delegate_type(self, owner: str) -> str | None:
        order = self.mro[owner]
        if not order or not (hook := self.member(owner, "__getattr__")):
            return None
        method = self.symbols[hook]
        spec = method.delegation
        if not spec or self._shadows_builtin(method, "getattr"):
            return None
        if self.member(owner, "__getattribute__"):
            return None

        ref = self._attribute(_Ref(owner, instance=True), spec.attribute, frozenset())
        if ref and spec.via_method:
            factory = self.symbols[ref.name]
            if factory.kind != "method" or set(factory.decorators) - {
                "staticmethod",
                "classmethod",
            }:
                return None
            ref = self._returned(ref)
        if (
            ref
            and ref.instance
            and self.mro.get(ref.name)
            and not self.member(ref.name, "__getattribute__")
        ):
            return ref.name
        return None

    def _global(self, local: Symbol, name: str) -> str | None:
        item = self.imports[local.name].get(name)
        if item and not item.member and not item.alias:
            return item.binding  # import pkg.tools binds pkg, even for namespace packages
        return self._static(local.name, name)

    def _type(self, scope: Symbol, annotation: str) -> str | None:
        """Only simple, optionally quoted, class paths in the declaration's scope."""
        parts = _unquote(annotation).split(".")
        if not all(part.isidentifier() for part in parts):
            return None
        for local in self._scopes(scope):
            if parts[0] in local.bindings:
                return None
            target = self._global(local, parts[0])
            if not target:
                if parts[0] in self.imports[local.name]:
                    return None
                continue
            for attr in parts[1:]:
                target = self._static(target, attr)
                if not target:
                    return None
            if target in self.symbols and self.symbols[target].kind == "class":
                return target
            return None
        return None

    def _is_self_type(self, scope: Symbol, annotation: str) -> bool:
        """Recognize Self and typing aliases without treating a local namesake as Self."""
        name, dot, rest = _unquote(annotation).partition(".")
        for local in self._scopes(scope):
            if name in local.bindings or f"{local.name}.{name}" in self.symbols:
                return False
            if name in self.imports[local.name]:
                item = self.imports[local.name][name]
                return item is not None and item.target + dot + rest in {
                    "typing.Self",
                    "typing_extensions.Self",
                }
        return name == "Self" and not dot

    def _context_target(
        self, scope: Symbol, expression: str, enter: str, trail: Trail
    ) -> _Ref | None:
        """Resolve the protocol on the concrete class, never through instance delegation."""
        constructor = False
        if expression.endswith("()"):
            callee = self._reference(scope, expression[:-2], trail)
            if not callee:
                return None
            constructor = callee.name in self.mro
            context = self._returned(callee)
        else:
            context = self._reference(scope, expression, trail)
        if not context or not context.instance or not (order := self.mro.get(context.name)):
            return None

        for cls in order:
            if enter in self.symbols[cls].bindings or enter in self.imports[cls]:
                return None
            method = self.symbols.get(f"{cls}.{enter}")
            if not method:
                continue
            if (
                method.kind != "method"
                or method.decorators
                or method.is_async != (enter == "__aenter__")
            ):
                return None
            if not method.returns:
                return context if method.returns_self else None
            owner = self.symbols[cls]
            if self._is_self_type(owner, method.returns):
                return context
            result = self._type(owner, method.returns)
            if not result or (method.returns_self and result not in order):
                return None
            return context if method.returns_self else _Ref(result, instance=True)

        # A factory's return annotation alone says nothing about the entered value.
        if constructor and enter == "__enter__" and not self.member(context.name, "__aenter__"):
            return context
        return None

    def _binding(
        self, scope: Symbol, name: str, trail: Trail, declared: _Ref | None = None
    ) -> _Ref | None:
        """All assignments must support a single receiver type."""
        key = (scope.name, name)
        if key in trail:
            return None
        types = {declared.name} if declared else set()
        for binding in scope.bindings[name]:
            if binding.enter:
                target = self._context_target(
                    scope, binding.value or "", binding.enter, trail | {key}
                )
                if not target:
                    return None
                types.add(target.name)
                continue
            if binding.annotation:
                types.add(self._type(scope, binding.annotation))
            if binding.value is not None:
                value = self._reference(scope, binding.value, trail | {key})
                if value and value.instance:
                    types.add(value.name)
                elif not (
                    (declared or binding.annotation)
                    and binding.value not in scope.bindings
                    and any(
                        p.name == binding.value and not p.annotation for p in scope.parameters
                    )
                ):
                    return None
        if len(types) == 1 and None not in types:
            return _Ref(types.pop(), instance=True)
        return None

    def _name(self, scope: Symbol, name: str, trail: Trail) -> _Ref | None:
        for local in self._scopes(scope):
            param = next((p for p in local.parameters if p.name == name), None)
            if name in local.bindings:
                return None if param else self._binding(local, name, trail)
            if param:
                if (
                    local.kind == "method"
                    and name in {"self", "cls"}
                    and param == local.parameters[0]
                    and "staticmethod" not in local.decorators
                ):
                    return _Ref(local.parent, instance=name == "self")
                if param.annotation and param.kind not in {"var_positional", "var_keyword"}:
                    declaration = self.symbols[local.parent]
                    if target := self._type(declaration, param.annotation):
                        return _Ref(target, instance=True)
                return None
            if target := self._global(local, name):
                return _Ref(target)
            if name in self.imports[local.name]:
                return None
        return None

    def _attribute_order(self, ref: _Ref, attr: str) -> Iterator[tuple[str, bool]]:
        """Exhaust each concrete C3 order before trying its instance fallback."""
        owner = ref.name
        seen = set()
        while owner not in seen:
            for cls in self.mro.get(owner) or (owner,):
                yield cls, owner != ref.name
            if not ref.instance or attr.startswith("__") or owner not in self.delegates:
                return
            seen.add(owner)
            owner = self.delegates[owner]

    def _attribute(self, ref: _Ref, attr: str, trail: Trail) -> _Ref | None:
        if ref.name not in self.symbols:  # implicit namespace package
            return _Ref(f"{ref.name}.{attr}")
        owner = self.symbols[ref.name]
        if owner.kind not in {"class", "module"}:
            return None
        for cls, delegated in self._attribute_order(ref, attr):
            if ref.instance and (cls, attr) in self.mutable_fields:
                return None
            scope = self.symbols[cls]
            init = self.symbols.get(f"{cls}.__init__") if ref.instance else None
            field = f"self.{attr}"
            if delegated and (attr in scope.bindings or (init and field in init.bindings)):
                return None
            if init and field in init.bindings:
                declared = None
                if attr in scope.bindings:
                    declared = self._binding(scope, attr, trail)
                    if not declared:
                        return None
                return self._binding(init, field, trail, declared)
            if attr in scope.bindings:
                return self._binding(scope, attr, trail)
            if target := self._static(cls, attr):
                if delegated and self.symbols[target].kind != "method":
                    return None
                return _Ref(target)
            if attr in self.imports[cls]:
                return None  # An unresolved binding still masks a delegated name.
        return None

    def _returned(self, ref: _Ref) -> _Ref | None:
        target = self.symbols.get(ref.name)
        if ref.instance or not target:
            return None
        if target.kind == "class":
            return _Ref(ref.name, instance=True)
        if target.returns and not target.is_async and "property" not in target.decorators:
            result = self._type(self.symbols[target.parent], target.returns)
            return _Ref(result, instance=True) if result else None
        return None

    def _reference(self, scope: Symbol, expression: str, trail: Trail) -> _Ref | None:
        if not expression:
            return None
        parts = expression.split(".")
        ref = None
        if parts[0] == "super()":
            if (
                len(parts) < 2
                or scope.kind != "method"
                or "staticmethod" in scope.decorators
                or not scope.parameters
                or self._shadows_builtin(scope, "super")
            ):
                return None
            parts.pop(0)
            target = self.member(scope.parent, parts[0].removesuffix("()"), after_self=True)
            if not target:
                return None
            ref = _Ref(target)
        for i, part in enumerate(parts):
            name = part.removesuffix("()")
            if i:
                ref = self._attribute(ref, name, trail)
            elif ref is None:
                ref = self._name(scope, name, trail)
            if ref and part.endswith("()"):
                ref = self._returned(ref)
            if not ref:
                return None
        return ref

    def resolve(self, scope: Symbol, expression: str | None) -> str | None:
        if not expression:
            return None
        ref = self._reference(scope, expression, frozenset())
        if ref and not ref.instance and ref.name in self.symbols:
            target = self.symbols[ref.name]
            if target.kind != "module" and "property" not in target.decorators:
                return ref.name
        return None
