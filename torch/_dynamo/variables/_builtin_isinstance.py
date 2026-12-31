"""How BuiltinVariable.call_isinstance answers isinstance(), for tensors and for every other variable."""

import abc
import functools
import sys
import types
import typing
from typing import Any, TYPE_CHECKING

import torch
from torch._subclasses.fake_tensor import _FakeTensorMeta, FakeTensor, is_fake_tensor
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from .. import graph_break_hints, variables
from ..exc import raise_observed_exception, unimplemented
from ..guards import GuardBuilder, install_guard
from ..source import is_constant_source
from ..utils import tensortype_to_dtype
from .base import NO_SUCH_SUBOBJ, VariableTracker


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

    from .tensor import TensorVariable


# Instances of these types cannot carry per-instance attributes, so whether an
# attribute based __instancecheck__ (a runtime_checkable Protocol with data
# members) matches is fixed by the type alone. Dynamo often has no wrapped object
# for them -- a symbolic scalar, a container built while tracing -- and can then
# answer with a representative value, but only for the hooks below, which do not
# read the value. Exact types only: a subclass may add a __dict__ or a
# __getattr__, and classes themselves always have one.
_VALUE_INDEPENDENT_TYPES = frozenset(
    {
        int,
        float,
        bool,
        complex,
        str,
        bytes,
        bytearray,
        list,
        tuple,
        dict,
        set,
        frozenset,
        type(None),
    }
)


# __instancecheck__ hooks that provably do not read the instance value: the
# Protocol hook looks only at attribute presence, the typing alias hook
# forwards to __subclasscheck__(type(obj)), and FakeTensor's hook reads only
# type(obj) for anything that is not a Tensor. Only these may be answered from the
# type alone; an arbitrary hook may read the value itself. Looked up defensively
# because they are private: a future typing change must not turn importing
# dynamo into an AttributeError.
_VALUE_INDEPENDENT_INSTANCECHECKS = frozenset(
    [
        *(
            hook
            for hook in (
                getattr(getattr(typing, name, None), "__instancecheck__", None)
                for name in ("_ProtocolMeta", "_BaseGenericAlias")
            )
            if hook is not None
        ),
        _FakeTensorMeta.__instancecheck__,
    ]
)


def _uses_custom_classinfo_check(
    type_info: Any,
    *,
    use_instancecheck: bool = True,
    use_subclasscheck: bool = True,
) -> bool:
    if isinstance(type_info, tuple):
        return any(_uses_custom_classinfo_check(item) for item in type_info)
    if isinstance(type_info, types.UnionType):
        return any(
            _uses_custom_classinfo_check(item) for item in typing.get_args(type_info)
        )
    if typing.get_origin(type_info) is typing.Union:
        typing_union_uses_instancecheck = sys.version_info >= (3, 12)
        return any(
            _uses_custom_classinfo_check(
                item,
                use_instancecheck=typing_union_uses_instancecheck,
                use_subclasscheck=True,
            )
            for item in typing.get_args(type_info)
        )
    if isinstance(type_info, type):
        if type_info in tensortype_to_dtype:
            return False

        type_info_meta = type(type_info)
        instancecheck = getattr(type_info_meta, "__instancecheck__", None)
        subclasscheck = getattr(type_info_meta, "__subclasscheck__", None)
        if (
            instancecheck is type.__instancecheck__
            and subclasscheck is type.__subclasscheck__
        ):
            return False

        if issubclass(type_info, torch.Tensor) and (
            type_info_meta.__module__,
            type_info_meta.__qualname__,
        ) in {
            ("torch.nn.parameter", "_ParameterMeta"),
            ("torch.nn.parameter", "_BufferMeta"),
            ("torch.distributed.fsdp._flat_param", "_FlatParameterMeta"),
            ("torch._subclasses.fake_tensor", "_FakeTensorMeta"),
        }:
            return False

        return (
            use_instancecheck
            and instancecheck is not type.__instancecheck__
            and instancecheck is not abc.ABCMeta.__instancecheck__
        ) or (
            use_subclasscheck
            and subclasscheck is not type.__subclasscheck__
            and subclasscheck is not abc.ABCMeta.__subclasscheck__
        )
    return False


def guard_async_collective_tensor_class(
    arg: VariableTracker, arg_type: type, isinstance_type: Any
) -> None:
    # An AsyncCollectiveTensor (ACT) input's tensor-class guard is relaxed
    # (see VariableBuilder.wrap_tensor): the cache entry does not discriminate
    # ACT from the resolved plain Tensor. isinstance() observes the class and
    # is constant-folded, so reinstall the class guard -- but only when
    # the result would actually differ between the ACT and the resolved
    # Tensor. isinstance(w, ACT) discriminates and must recompile;
    # isinstance(w, torch.Tensor) is True for both and must stay reusable.
    if not (isinstance(arg, variables.TensorVariable) and arg.source is not None):
        return
    from torch._functorch._aot_autograd.utils import is_async_collective_tensor_type

    if is_async_collective_tensor_type(arg_type):
        check_types = (
            isinstance_type
            if isinstance(isinstance_type, tuple)
            else (isinstance_type,)
        )
        # Guard if any checked type distinguishes ACT from torch.Tensor,
        # or conservatively if a checked entry is not a plain class.
        if any(
            not isinstance(ty, type)
            or issubclass(arg_type, ty) != issubclass(torch.Tensor, ty)
            for ty in check_types
        ):
            install_guard(arg.source.make_guard(GuardBuilder.TYPE_MATCH))


def tensor_isinstance(
    tx: "InstructionTranslatorBase", arg: "TensorVariable", isinstance_type: Any
) -> VariableTracker:
    if _uses_custom_classinfo_check(isinstance_type):
        unimplemented(
            gb_type="builtin isinstance() with custom type check on tensor",
            context=f"isinstance({arg}, {isinstance_type})",
            explanation="Dynamo cannot soundly trace arbitrary custom "
            "__instancecheck__ or __subclasscheck__ hooks on tensor "
            "values because the hook may read external mutable state.",
            hints=[*graph_break_hints.SUPPORTABLE],
        )

    def check_type(ty: Any) -> bool:
        if ty not in tensortype_to_dtype:
            example_val = arg.as_proxy().node.meta["example_value"]
            if (
                is_traceable_wrapper_subclass(example_val)
                and ty is torch.nn.parameter.Parameter
            ):
                # N.B: we are calling isinstance directly on the example value.
                # torch.nn.Parameter has a meta-class that overrides __isinstance__,
                # the isinstance check here allows us to invoke that logic.
                return isinstance(example_val, ty)
            if (
                ty is FakeTensor
                and arg.source is not None
                and arg.source.subguards_allowed()
                and not is_constant_source(arg.source)
                and not isinstance(arg, variables.UnspecializedPythonVariable)
                and issubclass(arg.python_type(), torch.Tensor)
            ):
                # python_type() is torch.Tensor for every tensor input,
                # fake or not, so check the input itself. TENSOR_MATCH
                # guards a Python FakeTensor's type; C++ fakes need
                # their own guard.
                real = arg.get_real_value()
                guard_fn = functools.partial(
                    GuardBuilder.FAKE_TENSOR_MATCH,
                    expected=torch._C._is_fake_tensor(real),
                )
                install_guard(arg.source.make_guard(guard_fn))
                return is_fake_tensor(real)
            return issubclass(arg.python_type(), ty)

        dtypes = tensortype_to_dtype[ty]
        # pyrefly: ignore [missing-attribute]
        return arg.dtype in dtypes

    if type(isinstance_type) is tuple:
        result = any(check_type(ty) for ty in isinstance_type)
    else:
        result = check_type(isinstance_type)
    return VariableTracker.build(tx, result)


def isinstance_by_members(
    tx: "InstructionTranslatorBase",
    arg: VariableTracker,
    arg_type: type,
    isinstance_type: Any,
) -> VariableTracker:
    # Mirror CPython's object_recursive_isinstance: nested tuples and
    # unions are flattened, and members are validated and checked left to
    # right, stopping at the first match. A member whose metaclass supplies
    # __instancecheck__ (Protocols, ABCs, typing aliases, ...) is evaluated
    # with the real isinstance() whenever Dynamo has the object. Only that
    # branch reads the object, so a lazy constant stays unrealized -- and
    # keeps its weaker type-only guard -- until such a member is reached.
    pending: list[Any] = [isinstance_type]
    while pending:
        member = pending.pop()
        if isinstance(member, tuple):
            pending.extend(reversed(member))
            continue
        if isinstance(member, types.UnionType):
            pending.extend(reversed(typing.get_args(member)))
            continue
        if not (
            isinstance(member, type)
            # E.g. isinstance(obj, typing.Sequence)
            or callable(getattr(member, "__instancecheck__", None))
        ):
            raise_observed_exception(
                TypeError,
                tx,
                args=[
                    "isinstance() arg 2 must be a type, a tuple of types, or a union"
                ],
            )
        # Like CPython's _PyObject_LookupSpecial, resolve the hook through
        # the metaclass MRO: an inherited __instancecheck__ (a typing alias,
        # a metaclass deriving from ABCMeta) hooks the check just as much as
        # one defined directly. For a plain class this yields
        # type.__instancecheck__, whose answer is issubclass() below.
        instancecheck = getattr(type(member), "__instancecheck__", None)
        # A class based hook reads only type(obj), so issubclass() is exact
        # and a lazy constant keeps its weaker TYPE_MATCH guard. For the
        # exact builtins in _VALUE_INDEPENDENT_TYPES an attribute based hook
        # cannot see per-instance state either, and they cannot spoof
        # __class__ -- the one thing ABCMeta's hook sees that issubclass()
        # does not. Everything else needs the object itself.
        answered_by_type = instancecheck is type.__instancecheck__ or (
            arg_type in _VALUE_INDEPENDENT_TYPES
            and (
                instancecheck is abc.ABCMeta.__instancecheck__
                or instancecheck in _VALUE_INDEPENDENT_INSTANCECHECKS
            )
        )
        value = (
            NO_SUCH_SUBOBJ if answered_by_type else arg.get_real_python_backed_value()
        )
        if value is not NO_SUCH_SUBOBJ:
            try:
                val = isinstance(value, member)
            except TypeError as e:
                raise_observed_exception(TypeError, tx, args=list(e.args))
        else:
            try:
                # NB: `isinstance()` does not call `__subclasscheck__` but use `__instancecheck__`.
                # But usually `isinstance(obj, type_info)` and `issubclass(type(obj), type_info)` gives
                # the same result.
                # WARNING: This might run arbitrary user code `__subclasscheck__` and we did not trace
                # through it. This is a limitation of the current implementation.
                # Usually `__subclasscheck__` and `__instancecheck__` can be constant fold through, it
                # might not be a big issue and we trade off it for performance.
                val = issubclass(arg_type, member)
            except TypeError as e:
                # issubclass() rejecting the classinfo (e.g. a runtime_checkable
                # Protocol with data members) says nothing about isinstance().
                if not (
                    arg_type in _VALUE_INDEPENDENT_TYPES
                    and instancecheck in _VALUE_INDEPENDENT_INSTANCECHECKS
                ):
                    unimplemented(
                        gb_type="builtin isinstance() with classinfo that does not support issubclass()",
                        context=f"isinstance({arg}, {isinstance_type})",
                        explanation=f"issubclass({arg_type}, {member}) raised "
                        f"TypeError: {e}. Dynamo emulates isinstance() with "
                        "issubclass() for this argument and cannot determine the result.",
                        hints=[*graph_break_hints.SUPPORTABLE],
                    )
                try:
                    val = isinstance(arg_type(), member)
                except TypeError as probe_error:
                    raise_observed_exception(TypeError, tx, args=list(probe_error.args))
        if val:
            return VariableTracker.build(tx, True)
    return VariableTracker.build(tx, False)
