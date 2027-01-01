"""
Type checks and attribute lookups on Python objects and classes that run no user code:
they read type slots and class dictionaries directly instead of calling __getattr__,
__getattribute__, metaclass hooks or __class__ properties. torch._dynamo.utils imports
these names back.
"""

from __future__ import annotations

import enum
import inspect
import threading
import types
from dataclasses import is_dataclass
from typing import Any, cast, TYPE_CHECKING, TypeAlias
from typing_extensions import TypeIs

import torch


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
_FuncTypes: TypeAlias = (
    types.FunctionType
    | types.BuiltinFunctionType
    | types.MethodDescriptorType
    | types.WrapperDescriptorType
)


def is_function_or_wrapper(
    value: object,
) -> TypeIs[_FuncTypes | torch._ops.OpOverloadPacket | torch._ops.OpOverload]:
    return is_function(value) or isinstance(
        value, (torch._ops.OpOverloadPacket, torch._ops.OpOverload)
    )


def is_function(
    value: object,
) -> TypeIs[_FuncTypes]:
    # Classify the actual type without invoking an instance's __class__ property.
    return issubclass(
        type(value),
        (
            types.FunctionType,
            types.BuiltinFunctionType,
            types.MethodDescriptorType,
            types.WrapperDescriptorType,
        ),
    )


def fast_getattr_static(obj: Any, name: str, default: Any = None) -> Any:
    """inspect.getattr_static, for the attributes that Dynamo sets on functions."""
    # Function types can't be subclassed, so getattr runs no user code for them
    if is_function(obj):
        return getattr(obj, name, default)
    return inspect.getattr_static(obj, name, default)


def is_wrapper_or_member_descriptor(
    value: object,
) -> TypeIs[
    types.GetSetDescriptorType
    | types.MethodDescriptorType
    | types.WrapperDescriptorType
    | types.MemberDescriptorType
    | types.MethodWrapperType
]:
    return isinstance(
        value,
        (
            # set up by PyGetSetDef
            types.GetSetDescriptorType,
            # set by PyMethodDef, e.g. list.append
            types.MethodDescriptorType,
            # slots - list.__add__
            types.WrapperDescriptorType,
            # set up by PyMemberDef
            types.MemberDescriptorType,
            # wrapper over C functions
            types.MethodWrapperType,
        ),
    )


def object_has_getattribute(value: object) -> bool:
    return class_has_getattribute(type(value))


def object_get_dict(obj: Any) -> dict[str, Any]:
    try:
        return object.__getattribute__(obj, "__dict__")
    except AttributeError:
        if not isinstance(obj, threading.local):
            raise
        # threading.local stores attributes in a per-thread C-backed dict that
        # object.__getattribute__ cannot see. CPython passes that dict directly
        # to _PyObject_GenericSetAttrWithDict:
        # https://github.com/python/cpython/blob/v3.13.0/Modules/_threadmodule.c#L1707-L1730
        return threading.local.__getattribute__(obj, "__dict__")


def object_setattr_ignore_descriptor(obj: Any, name: str, value: Any) -> None:
    # Mirror the instance-dict update path in _PyObject_GenericSetAttrWithDict:
    # https://github.com/python/cpython/blob/v3.13.0/Objects/object.c#L1679-L1741
    object_get_dict(obj)[name] = value


def object_delattr_ignore_descriptor(obj: Any, name: str) -> None:
    # Same path as object_setattr_ignore_descriptor with a NULL value.
    # https://github.com/python/cpython/blob/v3.13.0/Objects/object.c#L1679-L1741
    del object_get_dict(obj)[name]


def class_has_getattribute(cls: type) -> bool:
    try:
        if isinstance(
            inspect.getattr_static(cls, "__getattribute__"),
            types.FunctionType,
        ):
            return True
    except AttributeError:
        pass
    return False


def get_custom_getattr(
    value: Any, ignore_nn_module_getattr: bool = False
) -> Any | None:
    try:
        getattr_fn = inspect.getattr_static(type(value), "__getattr__")
    except AttributeError:
        getattr_fn = None
    if ignore_nn_module_getattr and getattr_fn is torch.nn.Module.__getattr__:
        # ignore this case of getattr
        getattr_fn = None
    return getattr_fn


def is_tensor_base_attr_getter(value: object) -> bool:
    return (
        isinstance(value, types.MethodWrapperType)
        and value.__name__ == "__get__"
        and hasattr(value.__self__, "__objclass__")
        and value.__self__.__objclass__ is torch._C._TensorBase  # type: ignore[attr-defined]
    )


def get_type_name_no_user_code(cls: type) -> str:
    return type.__dict__["__name__"].__get__(cls, type(cls))


def get_type_dict_no_user_code(cls: type) -> Mapping[str, object]:
    return type.__dict__["__dict__"].__get__(cls, type(cls))


def get_type_mro_no_user_code(cls: type) -> tuple[type, ...]:
    return type.__dict__["__mro__"].__get__(cls, type(cls))


def get_display_name_no_user_code(value: object) -> str:
    """Return a concise display name without invoking user code."""
    if isinstance(value, types.ModuleType):
        return get_module_name_no_user_code(value)
    if isinstance(value, enum.Enum):
        return get_enum_name_no_user_code(value)
    if type(value) in (
        types.FunctionType,
        types.BuiltinFunctionType,
        types.MethodType,
        types.MethodDescriptorType,
        types.WrapperDescriptorType,
        types.ClassMethodDescriptorType,
        types.MethodWrapperType,
    ):
        return get_callable_name_no_user_code(value)
    if isinstance(value, type):
        return get_type_name_no_user_code(value)
    return get_type_name_no_user_code(type(value))


def get_module_name_no_user_code(module: types.ModuleType) -> str:
    """Return a module display name without invoking module hooks."""
    name = module.__dict__.get("__name__")
    return name if type(name) is str else get_type_name_no_user_code(type(module))


def get_enum_name_no_user_code(value: enum.Enum) -> str:
    """Return an enum display name without invoking enum hooks."""
    name = inspect.getattr_static(value, "_name_", None)
    type_name = get_type_name_no_user_code(type(value))
    return f"{type_name}.{name}" if type(name) is str else type_name


def get_callable_name_no_user_code(value: object) -> str:
    """Return a callable display name without invoking user code."""
    if isinstance(value, (types.FunctionType, types.BuiltinFunctionType)):
        name = getattr(value, "__qualname__", None)
        module = getattr(value, "__module__", None)
        if type(name) is str and type(module) is str:
            return f"{module}.{name}" if module != "builtins" else name
        return get_type_name_no_user_code(type(value))
    if isinstance(value, types.MethodType):
        return (
            f"{get_callable_name_no_user_code(value.__func__)} "
            f"bound to {get_display_name_no_user_code(value.__self__)}"
        )
    if isinstance(
        value,
        (
            types.MethodDescriptorType,
            types.WrapperDescriptorType,
            types.ClassMethodDescriptorType,
        ),
    ):
        name = getattr(value, "__name__", None)
        owner = getattr(value, "__objclass__", None)
        if type(name) is str and owner is not None:
            return f"{get_display_name_no_user_code(owner)}.{name}"
        return get_type_name_no_user_code(type(value))
    if isinstance(value, types.MethodWrapperType):
        name = getattr(value, "__name__", None)
        receiver = getattr(value, "__self__", None)
        if type(name) is str and receiver is not None:
            return f"{get_display_name_no_user_code(receiver)}.{name}"
        return get_type_name_no_user_code(type(value))
    return get_type_name_no_user_code(type(value))


def iter_mro_static_dicts(cls: type) -> Iterator[tuple[type, Mapping[str, object]]]:
    """Yield MRO classes and dictionaries without invoking metaclass hooks."""
    for base in get_type_mro_no_user_code(cls):
        yield base, get_type_dict_no_user_code(base)


def iter_mro_static_attrs(cls: type, name: str) -> Iterator[object]:
    """Yield MRO definitions without invoking custom metaclass hooks."""
    for _, namespace in iter_mro_static_dicts(cls):
        if name in namespace:
            yield namespace[name]


def has_custom_metaclass_accessor(klass: type, name: str) -> bool:
    """Whether class metadata has a non-wrapper getter or a replaced descriptor."""
    metacls = type(klass)
    if metacls is type:
        return False
    getattribute = next(iter_mro_static_attrs(metacls, "__getattribute__"), None)
    return (
        type(getattribute) is not types.WrapperDescriptorType
        or next(iter_mro_static_attrs(metacls, name), None) is not type.__dict__[name]
    )


def find_bound_builtin_method_descriptor(value: object) -> object | None:
    if not isinstance(value, types.BuiltinMethodType):
        return None

    receiver = value.__self__
    receiver_is_type = issubclass(type(receiver), type)
    owner = cast(type, receiver if receiver_is_type else type(receiver))
    for descriptor in iter_mro_static_attrs(owner, value.__name__):
        if type(descriptor) not in (
            types.BuiltinFunctionType,
            types.ClassMethodDescriptorType,
            types.MethodDescriptorType,
        ):
            continue
        descriptor_get = getattr(descriptor, "__get__", None)
        if descriptor_get is None:
            if descriptor is value:
                return descriptor
            continue
        try:
            rebound = (
                descriptor_get(None, receiver)
                if receiver_is_type
                else descriptor_get(receiver, owner)
            )
        except (AttributeError, TypeError):
            continue
        if rebound == value:
            return descriptor
    return None


def is_torch_class(cls: type) -> bool:
    """Check if cls is defined in torch or a torch submodule.

    Torch-internal C-level descriptors (e.g. torch.Tensor.unsqueeze_) need
    to go through VariableTracker.build / trace_rules so they get the right
    VT (TorchInGraphFunctionVariable), which has guards like
    inplace-view-on-input-tensor detection. This helper identifies classes
    whose descriptors should take that path instead of descriptor VTs.
    """
    module = type.__dict__["__module__"].__get__(cls, type(cls))
    return type(module) is str and (
        module == "torch" or str.startswith(module, "torch.")
    )


# NB: this works for both classes and instances
def is_frozen_dataclass(value: object) -> bool:
    # value may be either a dataclass instance or a dataclass type; both are
    # accepted by getattr_static, so the class_has_getattribute call is safe
    # even though it is annotated to take a type.
    return bool(
        not object_has_getattribute(value)
        and not class_has_getattribute(value)  # type: ignore[arg-type]
        and is_dataclass(value)
        and hasattr(value, "__dataclass_params__")
        and hasattr(value.__dataclass_params__, "frozen")
        and value.__dataclass_params__.frozen
    )
