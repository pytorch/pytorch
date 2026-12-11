"""
What ``GuardsStatePickler`` (``torch/_dynamo/guards.py``) may prune from a
guards-state snapshot and what it must keep.

``_live_builtins`` stands in for the loading process's ``builtins.__dict__``.
``_is_shared_constant``, ``_pickles_from_dict``, ``_get_unsupported_types``,
``_FAKE_TENSOR_OWNED_ATTRIBUTES`` and ``_NN_MODULE_STATE_ATTRS`` decide which
objects and attributes an unguarded reference may be pruned from.
"""

import builtins
import copyreg
import functools
import inspect
import weakref
from typing import Any

import torch
from torch._dynamo._function_pickler import FunctionPicklerBase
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


def _pickles_from_dict(cls: type) -> bool:
    """Whether pickle rebuilds an instance of cls by restoring its ``__dict__``,
    with no hook that could read a pruned attribute (an Enum member's
    ``__reduce_ex__`` passes ``_value_`` to the class, for one)."""
    object_getstate = getattr(object, "__getstate__", None)
    return (
        cls not in copyreg.dispatch_table
        and cls.__reduce_ex__ is object.__reduce_ex__
        and cls.__reduce__ is object.__reduce__
        and getattr(cls, "__getstate__", None) is object_getstate
        and not hasattr(cls, "__setstate__")
        and not hasattr(cls, "__getnewargs_ex__")
        and not hasattr(cls, "__getnewargs__")
    )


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


# What a loaded nn.Module reads on ORDINARY attribute access, so pruning it
# breaks the module itself: __getattr__ indexes the three dicts for every name
# outside __dict__, and __setattr__/__delattr__ index all four on any
# assignment. The hook OrderedDicts are pruned deliberately, unless a guard
# reads them: state_dict()/load_state_dict() on a loaded module then raise, the
# accepted cost of keeping a module with a local-lambda hook serializable.
_NN_MODULE_STATE_ATTRS = frozenset(
    {"_parameters", "_buffers", "_modules", "_non_persistent_buffers_set"}
)
