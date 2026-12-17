from __future__ import annotations

import builtins
import collections
import copy
import functools
import inspect
import math
import operator
from typing import Any, cast, TYPE_CHECKING

from torch._guards import ReconstructionStatus

from .. import config
from ..utils import is_function_or_wrapper
from .base import SourceLocation, VariableTracker, VariableTrackerMeta


if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Self

    from ..codegen import PyCodegen
    from ..symbolic_convert import InstructionTranslatorBase
    from .builtin import BuiltinVariable
    from .tensor import SymNodeVariable


class LazyCache:
    """Container to cache the real VariableTracker"""

    def __init__(self, value: object, source: Any) -> None:
        if not issubclass(type(value), LazySymNodeFormatString):
            if not source:
                raise AssertionError(
                    "source is required for non-LazySymNodeFormatString values"
                )
        self.value = value
        self.source = source
        self.name_hint: str | None = None
        self.source_location: SourceLocation | None = None
        self.vt: VariableTracker | None = None

    def realize(self) -> None:
        if self.vt is not None:
            raise AssertionError("LazyCache.realize() called but vt is already set")
        from ..symbolic_convert import InstructionTranslator
        from . import builder

        tx = InstructionTranslator.current_tx()

        if isinstance(self.value, LazySymNodeFormatString):
            self.vt = builder.SourcelessBuilder.create(tx, self.value)
        else:
            # Pass allow_lazy_constant=False to prevent VariableBuilder from
            # returning LazyConstantVariable, which would cause infinite recursion
            # when LazyVariableTracker.realize() returns LazyConstantVariable.
            self.vt = builder.VariableBuilder(
                tx, self.source, allow_lazy_constant=False
            )(self.value)

        if self.name_hint is not None:
            self.vt.set_name_hint(self.name_hint)

        if self.source_location is not None and self.vt.source_location is None:
            self.vt = self.vt.with_source_location(self.source_location)

        del self.value
        del self.source
        del self.name_hint
        del self.source_location


class ComputedLazyCache:
    """Like LazyCache, but for sourceless constants computed from lazy operands."""

    def __init__(
        self,
        value: object,
        lazy_vars: list[LazyConstantVariable],
        args: list[VariableTracker],
        op: Callable[..., Any],
        num_nodes: int,
    ) -> None:
        name = op.__name__
        if (
            getattr(operator, name, None) is not op
            and getattr(builtins, name, None) is not op
        ):
            # reconstruct() loads the op as operator.<name> or builtins.<name>
            raise AssertionError(f"op {name} not reachable in operator or builtins")
        self.value = value
        self.lazy_vars = lazy_vars
        self.args = args
        self.op = op
        self.num_nodes = num_nodes
        self.name_hint: str | None = None
        self.source_location: SourceLocation | None = None
        self.vt: VariableTracker | None = None

    def realize(self) -> None:
        if self.vt is not None:
            raise AssertionError(
                "ComputedLazyCache.realize() called but vt is already set"
            )
        from ..symbolic_convert import InstructionTranslator
        from .constant import ConstantVariable
        from .tensor import SymNodeVariable

        any_symbolic = False
        for lazy_var in self.lazy_vars:
            if isinstance(lazy_var.realize(), SymNodeVariable):
                any_symbolic = True

        if isinstance(self.value, SymNodeVariable):
            self.vt = self.value
        elif any_symbolic and self.op is str:
            # SymNodeVariable has no tp_repr_impl; specialize instead
            (arg,) = (arg.realize() for arg in self.args)
            value = (
                arg.evaluate_expr()
                if isinstance(arg, SymNodeVariable)
                else arg.as_python_constant()
            )
            self.vt = ConstantVariable.create(self.op(value))
        elif any_symbolic:
            # The precomputed constant is stale; recompute symbolically
            from .builder import SourcelessBuilder

            tx = InstructionTranslator.current_tx()
            realized_args = [arg.realize() for arg in self.args]
            self.vt = SourcelessBuilder.create_internal_builtin(self.op).call_function(
                tx, realized_args, {}
            )
        else:
            self.vt = ConstantVariable.create(self.value)

        if self.name_hint is not None:
            self.vt.set_name_hint(self.name_hint)
        if self.source_location is not None and self.vt.source_location is None:
            self.vt = self.vt.with_source_location(self.source_location)


class LazyVariableTracker(VariableTracker, metaclass=VariableTrackerMeta):
    """
    A structure that defers the creation of the actual VariableTracker
    for a given underlying value until it is accessed.

    The `realize` function invokes VariableTracker.build() to produce the real object.
    Once a LazyVariableTracker has been realized, internal bookkeeping will
    prevent double realization.

    This object should be utilized for processing containers, or objects that
    reference other objects where we may not want to take on creating all the
    VariableTrackers right away.
    """

    # Flag to prevent implicit realization in isinstance checks (inherited by subclasses)
    _no_implicit_realize = True
    _nonvar_fields = {"_cache", *VariableTracker._nonvar_fields}

    @staticmethod
    def create(
        value: object,
        source: Any,
        *,
        tx: InstructionTranslatorBase | None = None,
        **options: Any,
    ) -> VariableTracker:
        if type(value) in LazyConstantVariable.supported_types:
            return LazyConstantVariable.create(value, source, **options)

        # Cache based on source when no extra options are passed
        if tx is not None and source is not None and not options:
            cache = tx.output.variable_tracker_cache
            cached = cache.get(source)
            if cached is not None:
                return cached
            vt = LazyVariableTracker(LazyCache(value, source), source=source)
            cache[source] = vt
            return vt

        return LazyVariableTracker(LazyCache(value, source), source=source, **options)

    def __init__(self, _cache: LazyCache | ComputedLazyCache, **kwargs: Any) -> None:
        if not isinstance(_cache, (LazyCache, ComputedLazyCache)):
            raise AssertionError(
                f"_cache must be a LazyCache or ComputedLazyCache instance, got {type(_cache).__name__}"
            )
        super().__init__(**kwargs)
        self._cache = _cache

    def realize(self) -> VariableTracker:
        """Force construction of the real VariableTracker"""
        if self._cache.vt is None:
            self._cache.realize()
            if self._cache.vt is None:
                raise AssertionError("LazyCache.realize() did not set vt")
        return self._cache.vt

    def can_reconstruct(
        self, codegen: PyCodegen, *, visiting: set[int]
    ) -> ReconstructionStatus:
        value = self._cache.vt
        if (
            type(self) in (LazyVariableTracker, LazyConstantVariable)
            and value is not None
        ):
            return codegen.can_reconstruct(value, allow_cache=False, visiting=visiting)
        return ReconstructionStatus.UNKNOWN

    def lazy_isinstance(self, cls: type) -> bool:
        """Check isinstance after realizing, used by ImplicitRealizingVariableTrackerMeta"""
        return type.__instancecheck__(cls, self.realize())

    def unwrap(self) -> VariableTracker | Self:
        """Return the real VariableTracker if it already exists"""
        if self.is_realized():
            if self._cache.vt is None:
                raise AssertionError("is_realized() returned True but vt is None")
            return self._cache.vt
        return self

    def is_realized(self) -> bool:
        return self._cache.vt is not None

    def clone(self, **kwargs: Any) -> VariableTracker:
        if kwargs.get("_cache", self._cache) is not self._cache:
            raise AssertionError(
                "cannot clone LazyVariableTracker with a different _cache"
            )
        if kwargs.get("source", self.source) is not self.source:
            self.realize()
        return VariableTracker.clone(self.unwrap(), **kwargs)

    def peek_type(self) -> type[Any]:
        if self.is_realized():
            raise AssertionError(
                "peek_type() called on an already realized LazyVariableTracker"
            )
        return type(self._cache.value)

    def peek_value(self) -> Any:
        if self.is_realized():
            raise AssertionError(
                "peek_value() called on an already realized LazyVariableTracker"
            )
        return self._cache.value

    def set_name_hint(self, name: str) -> None:
        if self.is_realized():
            self._cache.vt.set_name_hint(name)  # type: ignore[union-attr]
        else:
            self._cache.name_hint = name

    def with_source_location(self, source_location: SourceLocation) -> VariableTracker:
        self.source_location = source_location
        if self.is_realized():
            self._cache.vt = self._cache.vt.with_source_location(source_location)  # type: ignore[union-attr]
        else:
            self._cache.source_location = source_location
        return self

    def __str__(self) -> str:
        variable_info = "LazyVariableTracker("
        if self.is_realized():
            variable_info += f"realized: {repr(self.unwrap())})"
        else:
            variable_info += f"unrealized: {self.peek_type()})"

        return variable_info

    def __getattr__(self, item: str) -> Any:
        return getattr(self.realize(), item)

    def get_handler_type_for_dispatch(self) -> type:
        """Return the VariableTracker type to use for builtin handler dispatch.

        For regular LazyVariableTracker (not LazyConstantVariable), we return
        LazyVariableTracker itself so that _make_handler knows it needs to realize
        the arguments before calling the handler. LazyConstantVariable overrides
        this to return ConstantVariable since it can stay lazy.
        """
        return LazyVariableTracker

    # most methods are auto-generated below, these are the ones we want to exclude
    visit = VariableTracker.visit  # type: ignore[assignment]
    __repr__ = __str__

    @classmethod
    def realize_all(
        cls,
        value: Any,
        cache: dict[int, tuple[Any, Any]] | None = None,
        *,
        allow_lazy_constant: bool = False,
    ) -> Any:
        """
        Walk an object and realize all LazyVariableTrackers inside it.
        """
        if cache is None:
            cache = {}

        idx = id(value)
        if idx in cache:
            return cache[idx][0]

        value_cls = type(value)
        if issubclass(value_cls, LazyVariableTracker):
            # Allow LazyConstantVariable and ComputedLazyConstantVariable to
            # stay lazy when returning from a frame
            keep_lazy = allow_lazy_constant and isinstance(
                value, (LazyConstantVariable, ComputedLazyConstantVariable)
            )
            if keep_lazy:
                result = value
            else:
                result = cls.realize_all(
                    value.realize(), cache, allow_lazy_constant=allow_lazy_constant
                )
        elif issubclass(value_cls, VariableTracker):
            # update value in-place
            result = value
            # update cache now to prevent infinite recursion
            cache[idx] = (result, value)
            value_dict = value.__dict__
            nonvars = value._nonvar_fields
            for key in value_dict:
                if key not in nonvars:
                    value_dict[key] = cls.realize_all(
                        value_dict[key], cache, allow_lazy_constant=allow_lazy_constant
                    )
        elif value_cls is list:
            result = [
                cls.realize_all(v, cache, allow_lazy_constant=allow_lazy_constant)
                for v in value
            ]
        elif value_cls is tuple:
            result = tuple(
                cls.realize_all(v, cache, allow_lazy_constant=allow_lazy_constant)
                for v in value
            )
        elif value_cls is dict:
            result = {
                k: cls.realize_all(v, cache, allow_lazy_constant=allow_lazy_constant)
                for k, v in list(value.items())
            }
        elif value_cls is collections.OrderedDict:
            items, order = list(dict.items(value)), list(value)
            result = collections.OrderedDict(
                (k, cls.realize_all(v, cache, allow_lazy_constant=allow_lazy_constant))
                for k, v in items
            )
            for key in order:
                result.move_to_end(key)
        else:
            result = value

        # save `value` to keep it alive and ensure id() isn't reused
        cache[idx] = (result, value)
        return result

    def is_hashable_lazy(self) -> bool:
        # Checks that the underlying value is hashable without realizing the VT.
        # This is used by the is_hashable() function in hashable.py as a fast
        # path for unrealized LazyVTs.
        def _helper(value: object) -> bool:
            # TODO: Add support for more types
            return (
                inspect.isbuiltin(value)
                or issubclass(type(value), type)
                or is_function_or_wrapper(value)
            )

        if self.is_realized():
            raise AssertionError(
                "is_hashable() called on an already realized LazyVariableTracker"
            )
        value = self._cache.value
        if isinstance(value, tuple):
            return all(_helper(v) for v in value)
        return _helper(value)

    def original_value(self) -> Any:
        # Returns the value without realizing the VT.
        if self.is_realized():
            raise AssertionError(
                "original_value() called on an already realized LazyVariableTracker"
            )
        return self._cache.value

    def original_source(self) -> Any:
        # Returns the source without realizing the VT.
        if self.is_realized():
            raise AssertionError(
                "original_source() called on an already realized LazyVariableTracker"
            )
        # pyrefly: ignore[missing-attribute]
        return self._cache.source


class LazyConstantVariable(LazyVariableTracker):
    """
    A lazy variable tracker for constants (int, float, bool, str) that defers
    guarding until the value is actually used in a way that requires it.

    This allows constants that are just passed through (e.g., returned without
    being used in control flow or math) to avoid unnecessary recompilation when
    their values change.

    Guards are installed lazily:
    - TYPE_MATCH guard is installed when type-based methods (python_type, is_tensor,
      lazy_isinstance) are called
    - CONSTANT_MATCH guard is installed on full realization (e.g., used in control
      flow or math), which subsumes any TYPE_MATCH guard
    """

    supported_types = (int, float, bool, str)
    _nonvar_fields = {
        "_type_guard_installed",
        "_type_guard_ref",
        "_handler_type",
        *LazyVariableTracker._nonvar_fields,
    }

    @staticmethod
    def create(
        value: object,
        source: Any,
        **options: Any,
    ) -> VariableTracker:
        from ..source import is_constant_source
        from .constant import ConstantVariable

        if type(value) not in LazyConstantVariable.supported_types:
            raise AssertionError(
                f"unsupported type {type(value).__name__} for LazyConstantVariable"
            )
        if source is None:
            raise AssertionError("source must not be None for LazyConstantVariable")

        # If the source doesn't support guards (e.g., ConstantSource), fall back
        # to creating a regular ConstantVariable directly
        if is_constant_source(source):
            return ConstantVariable.create(value, source=source, **options)

        return LazyConstantVariable(LazyCache(value, source), source=source, **options)

    def __init__(self, _cache: LazyCache, **kwargs: Any) -> None:
        super().__init__(_cache, **kwargs)
        self._type_guard_installed = False
        self._type_guard_ref: Any = None
        self._handler_type: type | None = None

    def _ensure_type_guard(self) -> None:
        """Install TYPE_MATCH guard if not already installed and not realized."""
        if self._type_guard_installed or self.is_realized():
            return

        from ..guards import GuardBuilder, install_guard

        if self.source is None:
            raise AssertionError("source must not be None when installing type guard")
        guard = self.source.make_guard(GuardBuilder.TYPE_MATCH)
        install_guard(guard)
        self._type_guard_installed = True
        self._type_guard_ref = guard

    def realize(self) -> VariableTracker:
        """Force construction of the real VariableTracker."""
        if self.is_realized():
            return super().realize()

        from torch._guards import TracingContext

        from ..guards import GuardBuilder, install_guard
        from .constant import ConstantVariable

        if self.source is None:
            raise AssertionError(
                "source must not be None when realizing LazyConstantVariable"
            )

        result = super().realize()

        # Only remove TYPE_MATCH if we're installing CONSTANT_MATCH
        # (which subsumes it). For SymNodeVariable, keep TYPE_MATCH.
        if isinstance(result, ConstantVariable):
            if self._type_guard_ref is not None:
                tracing_context = TracingContext.get()
                tracing_context.guards_context.dynamo_guards.inner.discard(
                    self._type_guard_ref
                )
                self._type_guard_ref = None
            install_guard(self.source.make_guard(GuardBuilder.CONSTANT_MATCH))

        return result

    def python_type(self) -> type:
        """Return the Python type without triggering realization."""
        if self.is_realized():
            return super().python_type()
        self._ensure_type_guard()
        return self.peek_type()

    def is_tensor(self) -> bool:
        """Primitive constants are never tensors."""
        self._ensure_type_guard()
        return False

    def is_constant_none(self) -> bool:
        self._ensure_type_guard()
        return False

    def _maybe_realize_for_type(self) -> type | None:
        """Check if we need to realize to determine the VariableTracker type.

        Returns None if we can determine the type without realization (and installs
        TYPE_MATCH guard). Returns the realized type if realization was needed.

        With specialize_int=False or specialize_float=False, ints/floats may become
        either ConstantVariable or SymNodeVariable, so we must realize to know.
        For bool/str, we always know it will be ConstantVariable.
        """
        if self.is_realized():
            return type(self.realize())

        value_type = self.peek_type()

        # When specialize_int/specialize_float is False, ints/floats may become
        # SymNodeVariable. Must realize to determine the actual type.
        if not config.specialize_int and value_type is int:
            return type(self.realize())
        if not config.specialize_float and value_type is float:
            return type(self.realize())

        # For bool/str, or when specializing ints/floats, we know it will be
        # ConstantVariable. Install TYPE_MATCH guard and return None.
        self._ensure_type_guard()
        return None

    def get_handler_type_for_dispatch(self) -> type:
        """Return the VariableTracker type to use for builtin handler dispatch.

        This allows builtins like isinstance() and type() to find the correct
        handler without triggering full realization of the lazy constant.
        """
        if self._handler_type is not None:
            return self._handler_type

        from .constant import ConstantVariable

        realized_type = self._maybe_realize_for_type()
        self._handler_type = (
            realized_type if realized_type is not None else ConstantVariable
        )
        return self._handler_type

    def lazy_isinstance(self, cls: type) -> bool:
        """Check isinstance without triggering realization when possible.

        LazyConstantVariable only wraps primitive types (int, float, bool, str)
        which always realize to ConstantVariable, so we can answer isinstance
        checks by checking if the target class is ConstantVariable or a parent.

        However, when specialize_int=False or specialize_float=False, integers
        and floats may realize to SymNodeVariable instead of ConstantVariable,
        so we must fall back to full realization for those cases.
        """
        from .constant import ConstantVariable
        from .tensor import SymNodeVariable

        # If already realized, delegate to the parent which does the regular check
        if self.is_realized():
            return super().lazy_isinstance(cls)

        # LazyConstantVariable can only realize to ConstantVariable or SymNodeVariable.
        # If cls is not a parent of either, we can answer False without realization.
        if not issubclass(ConstantVariable, cls) and not issubclass(
            SymNodeVariable, cls
        ):
            self._ensure_type_guard()
            return False

        realized_type = self._maybe_realize_for_type()
        if realized_type is not None:
            return issubclass(realized_type, cls)
        return issubclass(ConstantVariable, cls)


class ComputedLazyConstantVariable(LazyVariableTracker):
    """
    Result of a supported op over lazy constant operands.  The value is computed
    eagerly at trace time but guards are deferred: if never realized, output
    bytecode recomputes it from the operands (TYPE_MATCH only); realization
    realizes the operands, installing their CONSTANT_MATCH guards.
    """

    _cache: ComputedLazyCache  # pyrefly: ignore[bad-override]

    @staticmethod
    def create(  # pyrefly: ignore[bad-param-name-override, bad-override]
        op: Callable[..., Any],
        args: list[VariableTracker],
    ) -> VariableTracker | None:
        """Compute op(*args) eagerly; returns None to fall back to realization."""
        from .constant import ConstantVariable

        max_nodes = config.computed_lazy_constant_max_nodes
        if max_nodes <= 0:
            return None

        lazy_vars: list[LazyConstantVariable] = []
        num_nodes = 1

        def get_value(arg: VariableTracker) -> Any:
            nonlocal num_nodes
            if isinstance(arg, ComputedLazyConstantVariable) and not arg.is_realized():
                lazy_vars.extend(arg._cache.lazy_vars)
                num_nodes += arg._cache.num_nodes
                return arg._cache.value
            if isinstance(arg, LazyConstantVariable) and not arg.is_realized():
                lazy_vars.append(arg)
                return arg.peek_value()
            return arg.as_python_constant()

        values = [get_value(arg) for arg in args]
        # realize/reconstruct recurse through args; unbounded chains overflow the stack
        if num_nodes > max_nodes:
            return None
        try:
            value = op(*values)
        except Exception:
            return None
        # min/max return an operand; mixed types make the result type value-dependent
        if op in (min, max) and len({type(v) for v in values}) > 1:
            return None
        if op in (operator.truediv, operator.floordiv, operator.mod):
            # an int dividend can overflow when converted to float
            kinds = [{bool: int, int: int, float: float}.get(type(v)) for v in values]
            if None in kinds or (
                kinds[0] is int and (kinds[1] is float or op is operator.truediv)
            ):
                return None
            # an unguarded divisor could become zero on a later call
            divisor = args[1]
            if isinstance(divisor, LazyVariableTracker) and not divisor.is_realized():
                return None
        if not ConstantVariable.is_base_literal(value):
            return None
        if not lazy_vars:
            return ConstantVariable.create(value)
        return ComputedLazyConstantVariable(
            ComputedLazyCache(value, lazy_vars, list(args), op, num_nodes)
        )

    def __init__(self, _cache: ComputedLazyCache, **kwargs: Any) -> None:
        if not isinstance(_cache, ComputedLazyCache):
            raise AssertionError(
                f"_cache must be a ComputedLazyCache instance, got {type(_cache).__name__}"
            )
        super().__init__(_cache, **kwargs)

    def _ensure_operand_type_guards(self) -> None:
        # Type queries on the result depend on the operand types
        for lazy_var in self._cache.lazy_vars:
            lazy_var._ensure_type_guard()

    def python_type(self) -> type:
        if self.is_realized():
            return super().python_type()
        self._ensure_operand_type_guards()
        return type(self._cache.value)

    def is_tensor(self) -> bool:
        if self.is_realized():
            return super().is_tensor()
        self._ensure_operand_type_guards()
        return False

    def _might_realize_symbolic(self) -> bool:
        # Mirrors LazyConstantVariable._maybe_realize_for_type
        from .tensor import SymNodeVariable

        for lazy_var in self._cache.lazy_vars:
            if lazy_var.is_realized():
                if type.__instancecheck__(SymNodeVariable, lazy_var.realize()):
                    return True
            else:
                value_type = lazy_var.peek_type()
                if value_type is int and not config.specialize_int:
                    return True
                if value_type is float and not config.specialize_float:
                    return True
        return False

    def get_handler_type_for_dispatch(self) -> type:
        from .constant import ConstantVariable

        if not self.is_realized() and not self._might_realize_symbolic():
            self._ensure_operand_type_guards()
            return ConstantVariable
        return type(self.realize())

    def lazy_isinstance(self, cls: type) -> bool:
        from .constant import ConstantVariable
        from .tensor import SymNodeVariable

        if self.is_realized():
            return type.__instancecheck__(cls, self.realize())
        if not issubclass(ConstantVariable, cls) and not issubclass(
            SymNodeVariable, cls
        ):
            self._ensure_operand_type_guards()
            return False
        if self._might_realize_symbolic():
            return type.__instancecheck__(cls, self.realize())
        self._ensure_operand_type_guards()
        return issubclass(ConstantVariable, cls)

    def reconstruct(self, codegen: Any) -> None:
        from ..bytecode_transformation import create_call_function

        # Output bytecode re-runs the op; operand types must match the traced ones
        self._ensure_operand_type_guards()
        cache = self._cache
        name = cache.op.__name__
        module = "builtins" if getattr(builtins, name, None) is cache.op else "operator"
        codegen.add_push_null(lambda: codegen.load_import_from(module, name))
        for arg in cache.args:
            codegen(arg)
        codegen.extend_output(create_call_function(len(cache.args), False))

    @classmethod
    def _copy_for_reconstruction(
        cls, arg: VariableTracker, memo: dict[VariableTracker, VariableTracker]
    ) -> VariableTracker:
        # Keep the Python arithmetic available after the original operands
        # have been realized for the graph. Share source-backed leaves.
        if type(arg) is not cls or arg.is_realized():
            return arg
        if arg not in memo:
            cache = copy.copy(arg._cache)
            cache.args = [
                cls._copy_for_reconstruction(child, memo) for child in cache.args
            ]
            memo[arg] = cls(cache)
        return memo[arg]


class LazyMinMaxVariable(ComputedLazyConstantVariable):
    """Reconstruct mixed min/max on return, preserving the winning Python operand.

    Graph consumers still need the promoted symbolic result. Keep it in the
    cache so a nested graph can use it without tracing the operation again.
    """

    @property
    def graph_result(self) -> SymNodeVariable:
        return cast("SymNodeVariable", self._cache.value)

    @classmethod
    def maybe_create(
        cls,
        tx: InstructionTranslatorBase,
        builtin: BuiltinVariable,
        args: list[VariableTracker],
    ) -> VariableTracker | None:
        from .constant import ConstantVariable
        from .tensor import SymNodeVariable

        max_nodes = config.computed_lazy_constant_max_nodes
        if tx.export or len(args) < 2 or max_nodes <= 0:
            return None

        kinds: set[type] = set()
        num_nodes = 1
        for arg in args:
            if isinstance(arg, ComputedLazyConstantVariable) and not arg.is_realized():
                num_nodes += arg._cache.num_nodes
                if isinstance(arg, cls):
                    kinds.update((int, float))
                    continue
                kind = arg.peek_type()
            elif isinstance(arg, LazyConstantVariable) and not arg.is_realized():
                kind = arg.peek_type()
            elif isinstance(arg, (ConstantVariable, SymNodeVariable)):
                kind = arg.python_type()
            else:
                return None
            if kind is not int and kind is not float:
                return None
            kinds.add(kind)
        if len(kinds) < 2 or num_nodes > max_nodes:
            return None

        # Python keeps the winning operand (the first on ties). Reconstruct it
        # on return so the winner can change without a guard.
        memo: dict[VariableTracker, VariableTracker] = {}
        operands = [
            ComputedLazyConstantVariable._copy_for_reconstruction(arg, memo)
            for arg in args
        ]
        # Build the promoted result in the owning graph, even if a nested
        # graph (e.g. checkpoint) is the first to consume it.
        graph_items = [
            arg.graph_result if isinstance(arg, cls) else arg.realize() for arg in args
        ]

        def is_nan(value: VariableTracker) -> bool:
            return (
                isinstance(value, ConstantVariable)
                and type(value.value) is float
                and math.isnan(value.value)
            )

        # A NaN wins only in first position. Avoid passing it to SymPy.
        if is_nan(graph_items[0]):
            return graph_items[0]
        result = builtin._call_min_max_seq(
            tx, [v for v in graph_items if not is_nan(v)]
        )
        if not isinstance(result, SymNodeVariable) or result.python_type() is not float:
            return result
        return cls(ComputedLazyCache(result, [], operands, builtin.fn, num_nodes))

    def as_proxy(self) -> Any:
        return self.graph_result.as_proxy()

    def lazy_isinstance(self, cls: type) -> bool:
        return isinstance(self.graph_result, cls)

    def python_type(self) -> type:
        return self.graph_result.python_type()

    def _might_realize_symbolic(self) -> bool:
        return True


class LazySymNodeFormatString:
    def __init__(
        self, sym_node_variable: SymNodeVariable, fmt_spec_var: VariableTracker
    ) -> None:
        from .constant import ConstantVariable

        self.sym_node_var = sym_node_variable
        self.fmt_var = ConstantVariable.create(
            "{:" + fmt_spec_var.as_python_constant() + "}"
        )

    def __repr__(self) -> str:
        return str.format(
            self.fmt_var.as_python_constant(),
            str(self.sym_node_var.evaluate_expr()),
        )


def _create_realize_and_forward(
    name: str,
) -> Callable[[LazyVariableTracker, Any, Any], Any]:
    @functools.wraps(getattr(VariableTracker, name))
    def realize_and_forward(
        self: LazyVariableTracker, *args: Any, **kwargs: Any
    ) -> Any:
        return getattr(self.realize(), name)(*args, **kwargs)

    return realize_and_forward


def _populate() -> None:
    for name, value in VariableTracker.__dict__.items():
        if name not in LazyVariableTracker.__dict__:
            if callable(value):
                setattr(LazyVariableTracker, name, _create_realize_and_forward(name))


_populate()
