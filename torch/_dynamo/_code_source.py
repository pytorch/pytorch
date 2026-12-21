"""
Resolving a code object to the attribute path a fresh process looks it up by.

``CompilePackage`` records each compiled user code as its module, the
``__qualname__`` of the innermost function or bound method enclosing it, and
the path from there to the code object (``_get_code_source``); the loader
replays that record against the live module (``_lookup_code``).
"""

from __future__ import annotations

import ast
import functools
import inspect
import itertools
import sys
import types
from typing import Any, Never, TYPE_CHECKING

from torch._dynamo.exc import PackageError


if TYPE_CHECKING:
    from .package import _DynamoCodeCacheEntry


def _globals_module(namespace: dict[str, object]) -> types.ModuleType | None:
    name = namespace.get("__name__")
    if not isinstance(name, str):
        return None
    module = sys.modules.get(name)
    if isinstance(module, types.ModuleType) and vars(module) is namespace:
        return module
    return None


def _lookup_code(entry: _DynamoCodeCacheEntry) -> types.CodeType:
    if len(entry.function_names) != 1:
        raise AssertionError(
            f"Expected exactly one function name, got {len(entry.function_names)}"
        )
    fn: Any = sys.modules[entry.python_module]
    for part in entry.function_names[0].split("."):
        fn = getattr(fn, part)
    if not entry.code_source:
        raise PackageError(f"Cannot find source for code entry {entry}")
    for part in entry.code_source.split("."):
        if not part.endswith("]"):
            fn = getattr(fn, part)
            continue
        index_begin = part.rfind("[")
        if index_begin < 0:
            raise AssertionError(
                f"Expected non-negative index_begin, got {index_begin}"
            )
        attr = getattr(fn, part[:index_begin], None)
        if attr is None:
            raise PackageError(f"Cannot find source for code entry {entry}")
        fn = attr[ast.literal_eval(part[index_begin + 1 : -1])]
    if not isinstance(fn, types.CodeType):
        raise AssertionError(
            f"Expected CodeType, got {type(fn)} for code entry {entry}"
        )
    return fn


def _descriptor_functions(obj: Any) -> list[tuple[str, Any]]:
    """The functions a descriptor wraps, as (attribute name, function) pairs.

    ``getattr`` on the CLASS returns the descriptor itself, not the function
    inside it, so a code object defined under ``@property`` resolves to a
    ``property`` object that nothing downstream can descend into. The attribute
    name is what makes the path round-trip: the loader replays it with plain
    ``getattr``, and ``property.fget`` is an ordinary attribute.
    """
    if isinstance(obj, property):
        return [
            (name, fn)
            for name, fn in (
                ("fget", obj.fget),
                ("fset", obj.fset),
                ("fdel", obj.fdel),
            )
            if fn is not None
        ]
    if isinstance(obj, functools.cached_property):
        return [("func", obj.func)]
    return []


def _raise_resolution_error(code: types.CodeType, scope: Any) -> Never:
    raise PackageError(
        f"Cannot resolve a fully qualified name for {code}. Lookup scope: {scope}"
    )


class _CodeSourceFinder:
    """
    Searches the objects reachable from a lookup scope for the attribute path
    that leads to ``code``. ``toplevel`` starts as the scope and moves to the
    innermost function or bound method the found path passes through: the
    loader looks that up by ``__qualname__`` and replays the rest of the path
    from it.
    """

    def __init__(
        self, code: types.CodeType, toplevel: Any, search_module_tree: bool
    ) -> None:
        self.code = code
        self.toplevel = toplevel
        self.search_module_tree = search_module_tree
        self.seen: set[Any] = set()

    def find(self, obj: Any) -> str | None:
        if obj in self.seen:
            return None
        self.seen.add(obj)

        if inspect.iscode(obj):
            return self._find_in_code(obj)
        for attr, wrapped in _descriptor_functions(obj):
            if (res := self.find(wrapped)) is not None:
                # No `self.toplevel = obj` here: the recursive call sets it to
                # the wrapped function, whose __qualname__ is the descriptor's
                # own dotted name, which is what the loader walks to.
                return f".{attr}{res}"
        if inspect.ismethod(obj):
            if (res := self.find(obj.__func__)) is not None:
                self.toplevel = obj
                return f".__func__{res}"
            return None
        if inspect.isfunction(obj):
            return self._find_in_function(obj)
        if inspect.ismodule(obj):
            return self._find_in_module(obj) if self.search_module_tree else None
        if inspect.isclass(obj):
            return self._find_in_class(obj)
        return None

    def _find_in_code(self, obj: types.CodeType) -> str | None:
        if obj is self.code:
            return ""
        # Only a code constant can hold `code`. Adding the others to `seen`
        # compares b"" with 0 (equal hashes), an error under python -bb.
        for i, const in enumerate(obj.co_consts):
            if not inspect.iscode(const):
                continue
            if (res := self.find(const)) is not None:
                return f".co_consts[{i}]{res}"
        return None

    def _find_in_function(self, obj: types.FunctionType) -> str | None:
        if (res := self.find(obj.__code__)) is not None:
            self.toplevel = obj
            return f".__code__{res}"
        if obj.__closure__ is None:
            return None
        for i, cell in enumerate(obj.__closure__):
            try:
                cell_contents = cell.cell_contents
            except ValueError:
                continue
            if not (
                inspect.isfunction(cell_contents)
                or inspect.iscode(cell_contents)
                or inspect.ismethod(cell_contents)
            ):
                continue
            if (res := self.find(cell_contents)) is not None:
                self.toplevel = obj
                return f".__closure__[{i}].cell_contents{res}"
        return None

    def _find_in_module(self, obj: types.ModuleType) -> str | None:
        for value in obj.__dict__.values():
            if not (
                inspect.isfunction(value)
                or inspect.isclass(value)
                or inspect.ismethod(value)
            ):
                continue
            if (res := self.find(value)) is not None:
                return res
        return None

    def _find_in_class(self, obj: type) -> str | None:
        for name in itertools.chain(obj.__dict__.keys(), dir(obj)):
            try:
                value = getattr(obj, name)
            except Exception:
                # Class-level descriptors and metaclass __getattr__ may
                # raise anything, and the module search visits every class.
                continue
            # A descriptor is what getattr on the CLASS returns for anything
            # defined under @property or @cached_property, so excluding it
            # here hides every code object inside one.
            wrapped = _descriptor_functions(value)
            if not (
                inspect.isfunction(value)
                or inspect.isclass(value)
                or inspect.ismethod(value)
                or wrapped
            ):
                continue
            if (res := self.find(value)) is not None:
                # A descriptor has no __name__; the functions it wraps carry
                # the attribute's name instead.
                actual = wrapped[0][1].__name__ if wrapped else value.__name__
                if actual != name:
                    _raise_resolution_error(self.code, self.toplevel)
                return res
        return None


def _get_code_source(
    code: types.CodeType, module_hint: types.ModuleType | None = None
) -> tuple[str, str]:
    """
    Given a code object, return a fully qualified name which will be used as
    a serialized handle to access the code object from the new process.
    This is normally a straightforward process, but there are some corner cases:
    1. When a function is defined with decorator, then this function will be captured
       inside a closure with the wrapper object.
    2. When a function is defined as a nested function, then the code object will be
       stored on the co_consts field of the parent code object by Python compiler.
    This function handles all of the corner cases above.
    """

    code_module = inspect.getmodule(code)
    module = code_module or module_hint
    if module is None:
        raise PackageError(f"Cannot find module for code {code}")

    toplevel: Any = module
    search_module_tree = code_module is None
    if not search_module_tree:
        parts = code.co_qualname.split(".")

        for part in parts:
            if not hasattr(toplevel, part):
                _raise_resolution_error(code, toplevel)
            toplevel = getattr(toplevel, part)
            if (
                inspect.isfunction(toplevel)
                or inspect.ismethod(toplevel)
                or _descriptor_functions(toplevel)
            ):
                # Stop at a descriptor too, and let the finder unwrap it. The
                # remaining parts of a qualname like "C.prop.<locals>.inner"
                # are not attributes of the property object.
                break

    finder = _CodeSourceFinder(code, toplevel, search_module_tree)
    code_source = finder.find(toplevel)
    if code_source is None:
        _raise_resolution_error(code, finder.toplevel)
    return finder.toplevel.__qualname__, code_source.strip(".")
