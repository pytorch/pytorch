"""
What ``GuardsStatePickler`` (``torch/_dynamo/guards.py``) may prune from a
guards-state snapshot and what it must keep.

``_live_builtins`` stands in for the loading process's ``builtins.__dict__``.
``_is_shared_constant``, ``_pickle_state``, ``_get_unsupported_types``,
``_FAKE_TENSOR_OWNED_ATTRIBUTES`` and ``_NN_MODULE_STATE_ATTRS`` decide which
objects and attributes an unguarded reference may be pruned from.
"""

import builtins
import collections
import copyreg
import dis
import enum
import functools
import inspect
import types
import weakref
from typing import Any, cast

import torch
from torch._C._dynamo import is_generic_getattr
from torch._dynamo._function_pickler import FunctionPicklerBase
from torch._dynamo.utils import (
    has_custom_metaclass_accessor,
    iter_mro_static_attrs,
    iter_mro_static_dicts,
)
from torch._subclasses.fake_tensor import (
    _FAKE_TENSOR_CONSTRUCTOR_IGNORED_STATE_ATTRS,
    FakeTensor,
)


class _LiveBuiltins:
    """Stands in a snapshot for builtins.__dict__: resolves to the loading
    process's own, by reference, rather than a copy of the saving one's."""

    def __reduce__(self) -> tuple[Any, ...]:
        return vars, (builtins,)


# One instance, so a scope binding the dict twice (__builtins__ and Dynamo's
# __builtins_dict___N alias) carries the reduce once and a memo get for the rest.
_live_builtins = _LiveBuiltins()


# FakeTensor state held in __dict__, and the setters on FakeTensor that write
# it (fake_device, the memo descriptors); never carried off a fake. _is_param
# is not here: FakeTensor sets it only when asked, so restoring it is correct.
_FAKE_TENSOR_OWNED_ATTRIBUTES = (
    _FAKE_TENSOR_CONSTRUCTOR_IGNORED_STATE_ATTRS
    | {
        "_fake_device",
        "_fake_pytype",
        "fake_mode",
        "constant",
        "pytype",
        "dispatch_keys",
        "real_tensor",
    }
    | {
        name
        for name, attr in vars(FakeTensor).items()
        if hasattr(attr, "__set__") and not hasattr(torch.Tensor, name)
    }
)


@functools.cache
def _get_unsupported_types() -> tuple[type, ...]:
    # We only do ID_MATCH on C objects which is already banned from guards serialization.
    ret: tuple[type, ...] = (
        torch._C.Stream,
        weakref.ReferenceType,
    )
    try:
        # A concrete C++ backend such as ProcessGroupNCCL is bound as
        # a subclass of Backend, NOT of ProcessGroup, so listing ProcessGroup
        # alone let an unguarded one fail the whole frame with "cannot pickle".
        # The C++ Backend is also the Python backend extension point (a Python
        # class subclasses it through its pybind trampoline), so a subclass
        # carrying instance state is covered too, deliberately: it cannot be
        # pickled either, and nothing rebuilds it at load.
        ret += (
            torch._C._distributed_c10d.ProcessGroup,
            torch._C._distributed_c10d.Backend,
        )
    except AttributeError:
        pass
    return ret


_RETURN_OPCODES = {op for name, op in dis.opmap.items() if name.startswith("RETURN")}


class _PickleState(enum.Enum):
    DEFAULT = enum.auto()
    MEMBERS = enum.auto()
    OPAQUE = enum.auto()


@functools.lru_cache(maxsize=32)
def _namedtuple_pickle_code(
    fields: tuple[str, ...],
) -> tuple[types.CodeType, types.CodeType]:
    template = cast(Any, collections.namedtuple)("_Record", fields, rename=True)
    return template.__new__.__code__, template.__getnewargs__.__code__


def _pickle_state(
    value: object, *, base: type = object, view_only: bool = False
) -> _PickleState:
    """Which state reconstruction can inspect beyond explicitly guarded values."""
    cls = type(value)
    lookup = inspect.getattr_static
    ordered = base is object and issubclass(cls, collections.OrderedDict)
    meta = type(cls)
    if meta is not type and (
        next(iter_mro_static_attrs(meta, "__eq__"), None) is not object.__eq__
        or has_custom_metaclass_accessor(cls, "__dict__")
        or has_custom_metaclass_accessor(cls, "__mro__")
        or (
            ordered
            and next(iter_mro_static_attrs(meta, "__call__")) is not type.__call__
        )
    ):
        return _PickleState.OPAQUE
    if any(cls is t for t in copyreg.dispatch_table):
        return _PickleState.OPAQUE
    for base_cls, namespace in iter_mro_static_dicts(cls):
        if "__dict__" in namespace and (
            type(desc := namespace["__dict__"]) is not types.GetSetDescriptorType
            or desc.__name__ != "__dict__"
            or base_cls is functools.partial  # vars() would change nested partials
            or (desc.__objclass__ is not object and desc.__objclass__ is not base_cls)
        ):
            return _PickleState.OPAQUE
    if (
        base is object
        and lookup(cls, "__slots__", None) is not None
        and lookup(cls, "__setattr__") is not object.__setattr__
    ):
        return _PickleState.OPAQUE
    if issubclass(cls, dict):
        dict_base = collections.OrderedDict if ordered else dict
        methods = ("__new__", "__setitem__")
        if ordered and not view_only:
            methods += ("__init__",)
        if any(lookup(cls, name) is not getattr(dict_base, name) for name in methods):
            return _PickleState.OPAQUE
    protocol_base = collections.OrderedDict if ordered else base
    hooks = ("__getstate__", "__setstate__", "__getnewargs_ex__")
    for name in ("__reduce__", "__reduce_ex__", *hooks):
        expected = getattr(protocol_base, name, None)
        if lookup(value, name, None) is not expected:
            return _PickleState.OPAQUE
    if base is object:
        if not is_generic_getattr(cls):
            # BUILD can obtain a setter from __getattr__ only if the fallback can return.
            fallback = lookup(cls, "__getattr__", None)
            if (
                lookup(cls, "__getattribute__") is not object.__getattribute__
                or lookup(cls, "__new__") is not object.__new__
                or type(fallback) is not types.FunctionType
                or not _RETURN_OPCODES.isdisjoint(fallback.__code__.co_code[::2])
            ):
                return _PickleState.OPAQUE
    elif lookup(value, "__getattribute__") is not base.__getattribute__:
        return _PickleState.OPAQUE
    if (newargs := lookup(value, "__getnewargs__", None)) is not None:
        # A generated namedtuple repacks fields; custom constructors may inspect them.
        new = lookup(cls, "__new__")
        fields = lookup(cls, "_fields", None)
        if (
            type(fields) is tuple
            and all(type(field) is str for field in fields)
            and type(newargs) is types.FunctionType
            and newargs.__globals__ is vars(collections)
            and all(cell.cell_contents is tuple for cell in newargs.__closure__ or ())
            and type(new) is staticmethod
            and type(func := new.__func__) is types.FunctionType
            and dict.get(func.__globals__, "_tuple_new") is tuple.__new__
            and lookup(cls, "__iter__", None) is tuple.__iter__
            and lookup(cls, "__len__", None) is tuple.__len__
        ):
            new_code, args_code = _namedtuple_pickle_code(fields)
            if func.__code__ == new_code and newargs.__code__ is args_code:
                return _PickleState.MEMBERS
        return _PickleState.OPAQUE
    return _PickleState.DEFAULT


def _is_shared_constant(value: Any) -> bool:
    """Whether pruning ``value`` by id would poison unrelated references to it.

    Pruning is keyed by ``id()``, and a literal such as ``torch.float32`` or
    ``Ellipsis`` is one object process-wide, so registering an unguarded
    reference as missing would turn EVERY other reference -- the dtype inside
    every tensor's reducer payload, a code object's constant -- into the
    sentinel. FunctionPicklerBase._is_literal names exactly those values (by
    exact type, so an IntEnum member or a str subclass is still pruned). The
    empty tuple is the one container CPython shares the same way (an empty
    frozenset is not); it matters for the module attribute loop, since a pytree
    leaf is never a tuple. A class is one object too (torch.Tensor is the pytype
    of every tensor payload); that matters for the local-scope leaf loop, since
    the module loop skips every callable. A class that pickle cannot find by
    name (a <locals> class) stays prunable: pickling it by reference would fail
    the dump, and the artifact would import its module at load.
    """
    if type(value) is tuple and not value:
        return True
    if inspect.isclass(value) and FunctionPicklerBase._fqn_resolves(value):
        return True
    return FunctionPicklerBase._is_literal(value)


def _can_prune_dict_values(value: object, *, view_only: bool = False) -> bool:
    cls = type(value)
    if cls is dict or cls is collections.defaultdict:
        return cls is dict or cls not in copyreg.dispatch_table
    base = collections.OrderedDict if issubclass(cls, collections.OrderedDict) else dict
    return (
        issubclass(cls, dict)
        and _pickle_state(value, view_only=view_only) is _PickleState.DEFAULT
        and inspect.getattr_static(cls, "__slots__", None) is None
        and inspect.getattr_static(value, "items") is base.items
    )


# What a loaded nn.Module reads on ORDINARY attribute access, so pruning it
# breaks the module itself: __getattr__ indexes the three dicts for every name
# outside __dict__, and __setattr__/__delattr__ index all four on any
# assignment. The hook OrderedDicts are pruned deliberately, unless a guard
# reads them: state_dict()/load_state_dict() on a loaded module then raise, the
# accepted cost of keeping a module with a local-lambda hook serializable.
_NN_MODULE_STATE_ATTRS = frozenset(
    {"_parameters", "_buffers", "_modules", "_non_persistent_buffers_set"}
)
