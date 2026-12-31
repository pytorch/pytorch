"""
This module contains miscellaneous variable tracker implementations for various Python types
and features used in Dynamo's symbolic execution. These classes help track and propagate
information about different kinds of variables during graph capture.

Key classes include:
- ExceptionVariable: Tracks exception objects
- GetAttrVariable: Tracks attribute access
- MethodWrapperVariable: Handles method wrappers
- PythonModuleVariable: Tracks Python modules
"""

import builtins
import inspect
import re
import sys
import types
import weakref
from collections.abc import Callable
from typing import Any, TYPE_CHECKING

import torch._C
from torch._guards import ReconstructionStatus, Source

from .. import graph_break_hints, variables
from ..bytecode_transformation import create_call_function, create_instruction
from ..exc import raise_observed_exception, raise_type_error, unimplemented
from ..source import AttrSource, WeakRefCallSource
from ..utils import raise_args_mismatch
from .base import (
    AsPythonConstantNotImplementedError,
    AttributeMutationExisting,
    GetSet,
    Method,
    NO_SUCH_SUBOBJ,
    readonly_setter,
    VariableTracker,
)
from .constant import ConstantVariable
from .functions import (
    NestedUserFunctionVariable,
    unimplemented_undecidable_method_receiver,
    UserFunctionVariable,
    UserMethodVariable,
)
from .object_protocol import mro_lookup, python_constant_repr_impl, vt_identity_compare
from .user_defined import UserDefinedObjectVariable


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


class UnknownVariable(VariableTracker):  # noqa: RVT001
    """
    It could be anything!
    """


class DelayGraphBreakVariable(UnknownVariable):  # noqa: RVT001
    """
    Used to insert a dummy variable in the stack to do the graph break at CALL_FUNCTION.
    """

    def __init__(
        self,
        msg: str | None = None,
        hints: list[str] | None = None,
        callable_var: VariableTracker | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.msg = msg
        self.hints = hints or []
        self.callable_var = callable_var

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if self.callable_var is None:
            return super().reconstruct(codegen)
        codegen(self.callable_var)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        name = "" if self.source is None else self.source.name
        unimplemented(
            gb_type="Unsupported function call (delayed)",
            context=f"source: {self.source}",
            explanation="Dynamo determined that a graph break should occur "
            f"when calling `{name}`. Reason: {self.msg}",
            hints=self.hints,
        )


class ComptimeVariable(VariableTracker):
    """
    This variable is special, it lets you execute arbitrary code at
    Dynamo compile time
    """

    def reconstruct(self, codegen: "PyCodegen") -> None:
        raise NotImplementedError("comptime is special form")

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        from ..comptime import comptime

        if self.source is None:
            raise AssertionError("ComptimeVariable requires a source")
        # To support the comptime.print_graph convenience accessors
        return VariableTracker.build(
            tx, getattr(comptime, name), source=AttrSource(self.source, name)
        )

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from ..comptime import ComptimeContext

        # TODO: support an expression form as well
        # Second argument is runtime lambda, ignored
        if kwargs or len(args) > 2:
            raise_args_mismatch(
                tx,
                "comptime()",
                "at most 2 args and 0 kwargs",
                f"{len(args)} args and {len(kwargs)} kwargs",
            )
        fn = args[0]
        if isinstance(fn, UserFunctionVariable):
            fn.get_function()(ComptimeContext(tx))
        elif isinstance(fn, UserMethodVariable):
            # Bind the receiver: get_function() is the plain function, so
            # calling it would pass the ComptimeContext as `self`.
            fn.guard_as_python_constant()(ComptimeContext(tx))
        elif isinstance(fn, NestedUserFunctionVariable):
            # We have to manually bind the freevars ourselves
            code = fn.get_code()
            if fn.closure:
                raise_type_error(
                    tx,
                    f"comptime function must not have free variables, but these variables were free: {code.co_freevars}",
                )
            func = types.FunctionType(
                code,
                fn.f_globals,
                fn.fn_name.as_python_constant(),
                # type: ignore[attr-defined]
                tuple(fn.defaults.items) if fn.defaults else None,
                # We could automatically promote free variables into
                # ComptimeVar but this is confusing if you access
                # a free variable that we actually DO have the runtime
                # value for
                # tuple(make_cell(ComptimeVar(i)) for i in fn.closure.items)
                (),
            )
            func(ComptimeContext(tx))
        else:
            raise RuntimeError(f"unsupported argument to comptime: {type(fn)}")

        return variables.ConstantVariable.create(None)


class CellVariable(VariableTracker):  # noqa: RVT001
    # PyCell_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/cellobject.c#L151
    _cpython_type = types.CellType

    # If the cell existed before Dynamo tracing started, this will be the
    # VariableTracker that represents the cell content.
    #
    # Note that all mutation to the cell (i.e., its content) will be buffered in
    # SideEffects, rather than being reflected here. One can think of
    # `CellVariable` as a special case for `UserDefinedObjectVariable`.
    pre_existing_contents: VariableTracker | None

    # This is set when this cell can be referenced via `LOAD/STORE_DEREF` in the
    # root frame via this name (e.g., the name is in `co_cellvars/co_freevars`).
    local_name: str | None = None

    def __init__(
        self, pre_existing_contents: VariableTracker | None = None, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.pre_existing_contents = pre_existing_contents

    def python_type(self) -> type:
        return types.CellType

    def _current_contents(
        self, tx: "InstructionTranslatorBase"
    ) -> VariableTracker | None:
        """Cell contents, or None if the cell is empty (PyCell_GET == NULL).

        An empty cell is represented by the DeletedVariable marker, both for a
        cell that was never assigned (pre_existing_contents) and for one
        emptied by `del` (the pending cell_contents mutation).
        """
        side_effects = tx.output.side_effects
        if side_effects.has_pending_mutation_of_attr(self, "cell_contents"):
            contents = side_effects.load_attr(
                self, "cell_contents", deleted_ok=True, check=False
            )
        else:
            contents = self.pre_existing_contents
        if contents is None or isinstance(contents, DeletedVariable):
            return None
        return contents

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        """
        cell_richcompare: cells compare by contents, and an empty cell sorts
        before any non-empty cell. Non-cells are not handled.
        https://github.com/python/cpython/blob/v3.13.0/Objects/cellobject.c#L82-L100
        """

        from .object_protocol import generic_richcompare

        if not isinstance(other, CellVariable):
            return ConstantVariable.create(NotImplemented)

        self_contents = self._current_contents(tx)
        other_contents = other._current_contents(tx)
        if self_contents is not None and other_contents is not None:
            return generic_richcompare(tx, self_contents, other_contents, op)

        # Py_RETURN_RICHCOMPARE(b == NULL, a == NULL, op)
        return generic_richcompare(
            tx,
            ConstantVariable.create(other_contents is None),
            ConstantVariable.create(self_contents is None),
            op,
        )

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)


class NewGlobalVariable(VariableTracker):
    @classmethod
    def create(cls, source: Source) -> "NewGlobalVariable":
        return cls(source=source, mutation_type=AttributeMutationExisting())


def produce_trampoline_autograd_apply(fn_cls: Any) -> Callable[..., Any]:
    def trampoline_autograd_apply(*args: Any, **kwargs: Any) -> Any:
        return fn_cls.apply(*args, **kwargs)

    # type: ignore[attr-defined]
    trampoline_autograd_apply._origin = produce_trampoline_autograd_apply
    return trampoline_autograd_apply


class AutogradEngineVariable(UserDefinedObjectVariable):
    """
    Represents a torch._C._ImperativeEngine instance.
    """

    def __init__(
        self,
        value: torch._C._ImperativeEngine,
        value_type: type[torch._C._ImperativeEngine] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(value=value, value_type=value_type, **kwargs)

    def queue_callback(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if torch._dynamo.compiled_autograd.in_compiled_autograd_region:
            if not (tx.one_graph or tx.error_on_graph_break):
                raise AssertionError(
                    "queue_callback() is only supported when Compiled Autograd is enabled with fullgraph=True"
                )
            # queue_callback is a method-wrapper, no need to insert a guard.
            fn_vt = VariableTracker.build(
                tx,
                torch._dynamo.external_utils.FakeCompiledAutogradEngine.queue_callback,
            )
            return fn_vt.call_function(
                tx,
                (tx.output.side_effects.get_ca_final_callbacks_var(), *args),
                kwargs,
            )
        unimplemented(
            gb_type="Unsupported torch._C._ImperativeEngine.queue_callback()",
            context=f"call_method {self} queue_callback",
            explanation="queue_callback() is only supported when "
            "Compiled Autograd is enabled with fullgraph=True.",
            hints=[],
        )

    tp_methods = {"queue_callback": Method(queue_callback)}


class LambdaVariable(VariableTracker):  # noqa: RVT001
    # TODO: change to Ts = TypeVarTuple("Ts") for py 3.11+
    def __init__(self, fn: Callable[..., VariableTracker], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.fn = fn

    def python_type(self) -> type:
        return types.FunctionType

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.fn(*args, **kwargs)


class GetAttrVariable(VariableTracker):  # noqa: RVT001
    _nonvar_fields = {
        "name",
        "py_type",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        obj: VariableTracker,
        name: str,
        py_type: type | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if not isinstance(obj, VariableTracker):
            raise AssertionError(f"obj must be a VariableTracker, got {type(obj)}")
        if not isinstance(name, str):
            raise AssertionError(f"name must be a str, got {type(name)}")
        self.obj = obj
        self.name = name
        self.py_type = py_type  # In some cases we know the type (ex. tensor methods)

    def python_type(self) -> type:
        if self.py_type is not None:
            return self.py_type
        else:
            return super().python_type()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.obj}, {self.name})"

    @staticmethod
    def create_getattr_proxy(base_proxy: torch.fx.Proxy, attr: str) -> Any:
        return getattr(base_proxy, attr)

    def as_proxy(self) -> Any:
        return GetAttrVariable.create_getattr_proxy(self.obj.as_proxy(), self.name)

    def as_python_constant(self) -> Any:
        constant = self.obj.as_python_constant()
        try:
            return getattr(constant, self.name)
        except AttributeError:
            raise NotImplementedError(f"{self} is not a constant") from None

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # GetAttrVariable can wrap various types (bound methods, descriptors,
        # etc.) with different C tp_hash.  Resolve to the actual value and hash.
        try:
            val = self.as_python_constant()
        except (AsPythonConstantNotImplementedError, NotImplementedError):
            from ..exc import unimplemented

            unimplemented(
                gb_type="Non-constant GetAttrVariable hash",
                context=f"tp_hash_impl {self}",
                explanation=f"Cannot hash {self} because Dynamo doesn't know how to represent "
                "the type of the getattr() result, which is not a constant.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        return hash(val), False

    def const_getattr(self, tx: "InstructionTranslatorBase", name: str) -> Any:
        if not isinstance(self.obj, variables.NNModuleVariable):
            raise NotImplementedError
        step1 = tx.output.get_submodule(self.obj.module_key)
        if self.name not in step1.__dict__:
            raise NotImplementedError
        step2 = inspect.getattr_static(step1, self.name)
        if name not in step2.__dict__:
            raise NotImplementedError
        return inspect.getattr_static(step2, name)

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if (
            type(self) is not GetAttrVariable
            or type(self.obj) is not variables.TensorVariable
        ):
            return ReconstructionStatus.UNKNOWN
        if (
            codegen.graph_output_var is None
            and not codegen.reconstruction_graph_outputs
        ):
            return ReconstructionStatus.UNKNOWN
        return codegen.can_reconstruct(self.obj, visiting=visiting)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.obj)
        codegen.extend_output(codegen.create_load_attrs(self.name))

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: "VariableTracker", op: str
    ) -> "VariableTracker":
        from .object_protocol import generic_richcompare

        try:
            resolved = self.obj.tp_getattro_impl(tx, self.name)
        except NotImplementedError:
            resolved = None
        if resolved is None or isinstance(resolved, GetAttrVariable):
            if self.obj.is_python_constant():
                val = getattr(self.obj.as_python_constant(), self.name)
                resolved = VariableTracker.build(tx, val)
            else:
                unimplemented(
                    gb_type="Unresolved GetAttrVariable comparison",
                    context=f"tp_richcompare_impl {self} {op}",
                    explanation=f"Cannot compare {self} because the attribute "
                    f"could not be resolved to a concrete value.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
        return generic_richcompare(tx, resolved, other, op)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.obj.call_method(tx, self.name, args, kwargs)

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        if self.name == "__dict__" and hasattr(self.obj, "get_dict_vt"):
            return self.obj.get_dict_vt(tx).mp_subscript_impl(tx, key)
        return super().mp_subscript_impl(tx, key)

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)


class CallMethodVariable(VariableTracker):  # noqa: RVT001
    """A method bound to a VT instance.

    Returned by object_generic_getattr when the MRO walk finds a method
    on a VT that has custom call_method logic.
    """

    _nonvar_fields = {
        "method_name",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        obj: VariableTracker,
        method_name: str,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.obj = obj
        self.method_name = method_name

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.obj}, {self.method_name})"

    def python_type(self) -> type:
        try:
            return type(self.as_python_constant())
        except (AsPythonConstantNotImplementedError, AttributeError):
            return types.MethodType

    def as_python_constant(self) -> Any:
        return getattr(self.obj.as_python_constant(), self.method_name)

    # The receiver itself, not the constant copy as_python_constant would give.
    tp_getset = {"__self__": GetSet(lambda s, _: s.obj, readonly_setter)}

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        try:
            return hash(self.as_python_constant()), False
        except AsPythonConstantNotImplementedError:
            return id(self), True

    def call_obj_hasattr(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> "ConstantVariable":
        if (
            isinstance(self.obj, AutogradFunctionVariable)
            and self.method_name == "apply"
            and getattr(self.obj.fn_cls, "generate_vmap_rule", False)
        ):
            return variables.ConstantVariable.create(
                hasattr(self.obj.fn_cls.apply, name)
            )
        return super().call_obj_hasattr(tx, name)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.obj.call_method(tx, self.method_name, args, kwargs)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.obj)
        codegen.extend_output(codegen.create_load_attrs(self.method_name))

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        # meth_richcompare / method_richcompare: only == and != against another
        # bound method; equal iff the names resolve to the same function on
        # their types and the receivers are the same object.
        if op not in ("__eq__", "__ne__") or not isinstance(other, CallMethodVariable):
            return variables.ConstantVariable.create(NotImplemented)
        fn = mro_lookup(self.obj.python_type(), self.method_name)
        other_fn = mro_lookup(other.obj.python_type(), other.method_name)
        if fn is NO_SUCH_SUBOBJ or other_fn is NO_SUCH_SUBOBJ:
            # A receiver whose python_type() does not hold the method, e.g.
            # AutogradFunctionVariable.apply: fall back to the name.
            equal = self.method_name == other.method_name
        else:
            equal = fn is other_fn
        if equal:
            same_self = vt_identity_compare(self.obj, other.obj)
            if same_self is None:
                unimplemented_undecidable_method_receiver(self, other, op)
            equal = same_self.as_python_constant()
        return variables.ConstantVariable.create(equal if op == "__eq__" else not equal)


class PythonModuleVariable(VariableTracker):
    # PyModule_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/moduleobject.c#L1203
    _cpython_type = types.ModuleType

    _nonvar_fields = {
        "value",
        "is_torch",
        *VariableTracker._nonvar_fields,
    }

    def __init__(self, value: types.ModuleType, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value
        self.is_torch = self.value is torch or self.value.__name__.startswith("torch.")

    def python_type(self) -> type[types.ModuleType]:
        return types.ModuleType

    def as_python_constant(self) -> types.ModuleType:
        return self.value

    def get_real_python_backed_value(self) -> types.ModuleType:
        return self.value

    def __repr__(self) -> str:
        return f"PythonModuleVariable({self.value})"

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        if tx.output.side_effects.has_pending_mutation_of_attr(self, name):
            return tx.output.side_effects.load_attr(self, name)

        if tx.output.side_effects.deleted_globals_by_dict:
            tx.output.check_deleted_global_access(
                self.value.__dict__, None if name == "__dict__" else name
            )

        attr_value = None
        if self.is_torch or name not in self.value.__dict__:
            try:
                attr_value = getattr(self.value, name)
            except AttributeError:
                raise_observed_exception(AttributeError, tx)
        else:
            attr_value = self.value.__dict__[name]

        source = self.source and AttrSource(self.source, name)
        return VariableTracker.build(tx, attr_value, source)

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)


# Used to keep track of NULLs pushed on the stack for Python 3.11 function calls
class NullVariable(VariableTracker):  # noqa: RVT001
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def __repr__(self) -> str:
        return "NullVariable"

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is not NullVariable:
            return super().can_reconstruct(codegen, visiting=visiting)
        return ReconstructionStatus.PROVEN

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.append_output(create_instruction("PUSH_NULL"))

    def reconstruct_pycode(self, codegen: "PyCodegen") -> str:
        return "None"


class DeletedVariable(VariableTracker):  # noqa: RVT001
    """Marker used to implement delattr()"""


if sys.version_info >= (3, 15):

    class SentinelVariable(VariableTracker):
        # Use builtins.sentinel to avoid ruff errors
        _cpython_type = builtins.sentinel

        def __init__(self, value: builtins.sentinel, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.value = value

        def get_real_python_backed_value(self) -> builtins.sentinel:
            return self.value

        def python_type(self) -> type[builtins.sentinel]:
            return self._cpython_type


class ConstantLikeVariable(VariableTracker):
    """self.value is a compile-time constant, but not a literal"""

    try:
        from numpy import (
            dtype as np_dtype,
            floating as np_floating,
            generic as np_generic,
        )
    except ImportError:
        # type: ignore[misc, assignment]
        np_floating = type("invalid_type", (), {})
        # type: ignore[misc, assignment]
        np_dtype = type("invalid_type", (), {})

    def __init__(self, value: object, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    @property
    def _error_prefix(self) -> str:
        """Dynamically compute the prefix from the value's type"""
        t = type(self.value)

        # For builtins (int, str, etc.), just return the name
        if t.__module__ == "builtins":
            return t.__qualname__

        return f"{t.__module__}.{t.__qualname__}"

    def as_python_constant(self) -> Any:
        return self.value

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        return hash(self.value), False

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: "VariableTracker", op: str
    ) -> "VariableTracker":
        from .object_protocol import python_constant_richcompare_impl

        return python_constant_richcompare_impl(self, tx, other, op)

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if isinstance(self.value, re.Pattern) and name in ("sub", "subn"):
            repl = args[0] if args else kwargs.get("repl")
            if repl is not None and not (
                repl.is_python_constant()
                and isinstance(repl.as_python_constant(), (str, bytes))
            ):
                from .. import polyfills

                fn = polyfills.pattern_sub if name == "sub" else polyfills.pattern_subn
                return tx.inline_user_function_return(
                    VariableTracker.build(tx, fn), [self, *args], kwargs
                )

        # pyrefly: ignore [implicit-any]
        cargs, ckwargs = [], {}
        try:
            # we only support constant propagation for methods
            cargs = [x.as_python_constant() for x in args]
            ckwargs = {k: v.as_python_constant() for k, v in kwargs.items()}
        except NotImplementedError:
            unimplemented(
                gb_type="constant-like method call with non-constant args",
                context=f"{self._error_prefix}.{name}(*{args}, **{kwargs})",
                explanation=f"Attempted to call {self._error_prefix}.{name} with non-constant args.",
                hints=[
                    "Ensure that the args to the method call are constant (int, str, etc.).",
                ],
            )

        fn = getattr(self.value, name)
        try:
            result = fn(*cargs, **ckwargs)
        except (TypeError, ValueError) as e:
            raise_observed_exception(
                type(e),
                tx,
                args=list(e.args),
            )

        if variables.ConstantVariable.is_literal(result) or isinstance(
            result, re.Match
        ):
            return VariableTracker.build(tx, result)
        if isinstance(self.value, re.Pattern) and name == "finditer":
            # Matching has no side effects, so the lazy iterator can be
            # materialized at trace time.
            items = [VariableTracker.build(tx, m) for m in result]
            return variables.ListIteratorVariable(
                items, mutation_type=variables.base.ValueMutationNew()
            )

        unimplemented(
            gb_type="constant-like method call with unsupported return type",
            context=f"{self._error_prefix}.{name}(*{args}, **{kwargs}) returned {result}",
            explanation=f"Attempted to call {self._error_prefix}.{name}, got unsupported return value {result}.",
            hints=[
                *graph_break_hints.SUPPORTABLE,
            ],
        )

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        result = getattr(self.value, name)
        if isinstance(result, self.np_floating):
            result = float(result)
        if (
            isinstance(result, self.np_dtype)
            or (isinstance(result, type) and issubclass(result, self.np_generic))
            or variables.ConstantVariable.is_literal(result)
        ):
            return VariableTracker.build(tx, result)
        return GetAttrVariable(self, name, py_type=type(result))

    def call_obj_hasattr(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> ConstantVariable:
        return VariableTracker.build(tx, hasattr(self.value, name))  # type: ignore[return-value]


class WeakRefVariable(VariableTracker):
    @staticmethod
    def create(
        referent_vt: VariableTracker, callback_vt: VariableTracker, **options: Any
    ) -> "WeakRefVariable":
        return WeakRefVariable(referent_vt, callback_vt, **options)

    def python_type(self) -> type:
        return weakref.ref

    @staticmethod
    # pyrefly: ignore [bad-override, bad-param-name-override]
    def build(
        tx: "InstructionTranslatorBase",
        weakref_value: weakref.ReferenceType[Any],
        source: Source | None,
        **options: Any,
    ) -> "WeakRefVariable":
        if source is None:
            raise AssertionError("WeakRefVariable.build requires a source")
        callback = weakref_value.__callback__
        callback_source = source and AttrSource(source, "__callback__")
        callback_vt = VariableTracker.build(tx, callback, callback_source)
        referent = weakref_value()
        source = source and WeakRefCallSource(source)
        referent_vt = VariableTracker.build(tx, referent, source)
        options["source"] = source
        return WeakRefVariable.create(referent_vt, callback_vt, **options)

    def __init__(
        self, referent_vt: VariableTracker, callback_vt: VariableTracker, **options: Any
    ) -> None:
        super().__init__(**options)
        self.referent_vt = referent_vt
        self.callback_vt = callback_vt

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.referent_vt

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(lambda: codegen.load_import_from("weakref", "ref"))
        codegen(self.referent_vt)
        codegen(self.callback_vt)
        codegen.extend_output(create_call_function(2, False))

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # CPython weakref_hash: hash(referent)
        # https://github.com/python/cpython/blob/e76aa128fe/Objects/weakrefobject.c#L186
        from .object_protocol import generic_hash_impl

        return generic_hash_impl(tx, self.referent_vt)

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: "VariableTracker", op: str
    ) -> "VariableTracker":
        from .object_protocol import generic_richcompare

        # Weak references only support equality, not ordering. Two weak references
        # are equal if the underlying objects are equal. If the underlying object has
        # gone away, they are equal if they are identical.
        if op not in ("__eq__", "__ne__") or not isinstance(other, WeakRefVariable):
            return ConstantVariable.create(NotImplemented)
        return generic_richcompare(tx, self.referent_vt, other.referent_vt, op)


# Moved out of this module. Some of these import from it, so they are imported last.
from ._context_vars import ContextVarVariable
from ._debugging import (
    DebuggingVariable,
    IgnoredFunctionVariable,
    LoggingLoggerVariable,
    StringFormatVariable,
)
from ._numpy_functions import (
    get_np_to_tnp_map,
    get_tnp_to_np_map,
    np_constant_collection_functions,
    NumpyDTypeVariable,
    NumpyVariable,
)
from ._random_objects import RandomClassVariable, RandomVariable
from ._super import SuperVariable
from ._typing_constructs import TypingVariable
from ._user_autograd_function import (
    AutogradFunctionContextVariable,
    AutogradFunctionVariable,
    SavedTensorBox,
)


# Not used in this file, but imported from it elsewhere. An `__all__` would change what `import *` gives.
_REEXPORTS = (
    AutogradFunctionContextVariable,
    ContextVarVariable,
    DebuggingVariable,
    get_np_to_tnp_map,
    get_tnp_to_np_map,
    IgnoredFunctionVariable,
    LoggingLoggerVariable,
    np_constant_collection_functions,
    NumpyDTypeVariable,
    NumpyVariable,
    RandomClassVariable,
    RandomVariable,
    SavedTensorBox,
    StringFormatVariable,
    SuperVariable,
    TypingVariable,
)
