"""
Note [Opaque Objects]

Opaque objects are the way we allow custom operators to accept a user-defined
"black box" object as an input.

There are two kinds of opaque types: CONSTANT type and SYMBOLIC type.
The distinction determines how torch.compile handles the object.

SYMBOLIC TYPES (default):

Symbolic-typed opaque objects represent mutable stateful objects and are
treated as black boxes. In torch.compile, since torch.compile cannot optimize
anything (including tensors) within the object, the object must be an
input to the graph.

You can register a custom class as being a symbolic-typed opaque object class
through `register_custom_class(MyClass, typ="symbolic")`.

CONSTANT TYPES:

Constant-typed opaque objects represent constant values.
In torch.compile, the graph specializes on the object like how other constants
are. Therefore there are a couple of methods on the class that must be
implemented before registering it as a constant-typed opaque object class:
  - __eq__: torch.compile will create guards based on the equality of this
  object, meaning that a recompilation will happen if __eq__ returns False.
  - __hash__: This must be implemented for Fake Tensor caching
  - __fx_repr__: This must be implemented to provide an evaluable representation
    for FX graph codegen. It should return a tuple of (repr_string, dict[str, type])
    where repr_string can reconstruct the object and the dict maps names used in
    repr_string to their corresponding types.

You can register a custom class as being a constant-typed opaque object class
through `register_custom_class(MyClass, typ="constant")`.

USE_REAL MEMBERS:

Members registered with MemberType.USE_REAL are evaluated with the real
object at trace time and the result is baked into the graph as a constant.

For unpicklable symbolic opaque objects without INLINED members, torch.compile
builds the FX graph / AOTAutograd cache key from these values and the list
returned by guard_fn, if present. Guard values must be exact primitives
from the list below, excluding NaNs.
Attributes are read and zero-argument methods are called.
__eq__/__ne__ are skipped because their result also depends on the
other operand, which is part of the graph. If a member takes parameters,
cannot be evaluated, or returns anything other than an exact str, int,
float, bool, bytes or None, the graph bypasses the cache. Picklable
opaque objects are keyed by their pickled state.
"""

import inspect
import logging
import math
import re
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, NewType, TYPE_CHECKING, TypeAlias
from typing_extensions import TypeIs
from weakref import WeakKeyDictionary

import torch
from torch._custom_class_base import CustomClassBase, CustomClassBaseMeta


if TYPE_CHECKING:
    from torch.fx import Proxy
    from torch.fx.experimental.proxy_tensor import PythonKeyTracer

from .fake_class_registry import register_fake_class


log = logging.getLogger(__name__)


class MemberType(Enum):
    """
    Defines how a member (attribute/property/method) of an opaque object is handled
    during torch.compile tracing.
    """

    # Reads/calls the member at trace time with the real object and bakes the result as a constant
    USE_REAL = "use_real"
    # Inlines/traces the member
    INLINED = "inlined"


@register_fake_class("aten::OpaqueObject")
class FakeOpaqueObject:
    def __init__(self) -> None:
        pass

    @classmethod
    def __obj_unflatten__(cls, flattened_ctx: dict[str, Any]) -> None:
        raise RuntimeError(
            "FakeOpaqueObject should not be created through __obj_unflatten__ "
            "and should be special handled. Please file an issue to Github."
        )


OpaqueTypeStr = "__torch__.torch.classes.aten.OpaqueObject"

OpaqueType = NewType("OpaqueType", torch._C.ScriptObject)

# Type for reconstruct_fn: called by PythonKeyTracer.create_arg when make_fx
# encounters an untracked opaque reference (e.g. a backward closure capture).
# Should derive the object from existing graph inputs or return None to fall
# back to get_attr.  Args: (obj, get_tracked_proxy, tracer).
ReconstructFn: TypeAlias = Callable[
    [CustomClassBase, Callable[[CustomClassBase], "Proxy | None"], "PythonKeyTracer"],
    "Proxy | None",
]


@dataclass
class _OpaqueTypeInfo:
    class_name: str
    opaque_typ: Literal["symbolic", "constant"]
    guard_fn: Callable[[Any], list[Any]] | None
    members: dict[str, MemberType]  # Maps member name to how it should be handled
    hoist: bool
    reconstruct_fn: ReconstructFn | None


# Mapping of type -> (string name, symbolic/constant type)
_OPAQUE_TYPES: WeakKeyDictionary[Any, _OpaqueTypeInfo] = WeakKeyDictionary()
# Mapping of class_name -> (type, symbolic/constant type)
_OPAQUE_TYPES_BY_NAME: dict[str, _OpaqueTypeInfo] = {}


def _resolve_opaque_type_info(cls: Any) -> _OpaqueTypeInfo | None:
    if cls in _OPAQUE_TYPES:
        return _OPAQUE_TYPES[cls]
    if not isinstance(cls, type):
        return None

    # Allow subclasses too
    for parent in cls.__mro__[1:]:
        if parent in _OPAQUE_TYPES:
            return _OPAQUE_TYPES[parent]
    return None


def get_opaque_type_name(cls: Any) -> str:
    """
    Gets the registered opaque type name for a given class.

    Args:
        cls (type): The class to get the type name for.

    Returns:
        str: The registered type name for the class.

    Raises:
        ValueError: If the class is not registered as an opaque type.
    """
    info = _resolve_opaque_type_info(cls)
    if info is None:
        raise ValueError(
            f"Class {cls} is not registered as an opaque type. "
            f"Call register_custom_class({cls.__name__}) first."
        )
    return info.class_name


# A quoted string (group 1 is None) or a dotted name such as "mymod.Mode".
_SCHEMA_STRING_OR_DOTTED_NAME = re.compile(
    r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)"
)


def _resolve_opaque_type_names_in_schema(schema: str) -> str:
    """
    Rewrites each type in a schema string that names a subclass of a registered
    opaque type (e.g. ``mymod.Mode`` for an ``enum.Enum`` subclass) to the
    registered type's name (``enum.Enum``), as infer_schema does for annotations.
    Only already-imported modules are searched. The operator name, string
    defaults and names the schema parser already knows are left unchanged.
    """

    def resolve(match: re.Match[str]) -> str:
        name = match.group(1)
        if name is None or torch._C._is_opaque_type_registered(name):
            return match.group(0)
        parts = name.split(".")
        for i in range(len(parts) - 1, 0, -1):
            obj: Any = sys.modules.get(".".join(parts[:i]))
            if obj is None:
                continue
            # getattr_static so a module's lazy __getattr__ can't import anything
            for attr in parts[i:]:
                obj = inspect.getattr_static(obj, attr, None)
            info = _resolve_opaque_type_info(obj) if isinstance(obj, type) else None
            if info is not None and f"{obj.__module__}.{obj.__qualname__}" == name:
                return info.class_name
            break
        return name

    op_name, paren, args = schema.partition("(")
    return op_name + paren + _SCHEMA_STRING_OR_DOTTED_NAME.sub(resolve, args)


def register_custom_class(
    cls: Any,
    *,
    typ: str,
    hoist=False,
    guard_fn: Any = None,
    members: dict[str, MemberType] | None = None,
    reconstruct_fn: ReconstructFn | None = None,
) -> None:
    """
    Registers the given type as an opaque type which allows this to be consumed
    by a custom operator.

    The type name will be automatically generated from the class's fully
    qualified name (ex. my_module.MyClass).

    Args:
        cls (type): The class to register as an opaque type.
        typ (str): Either "symbolic" or "constant". See Note [Opaque Objects] for
            more details.
        hoist (bool): Only applies to constant types. A hoist=True constant type
            object is lifted as an input to the torch.compile'd graph, instead
            of being a constant baked into the graph. This is useful to
            improve compilation times in hierarchical compilation
            (e.g., change your custom ops to use hoisted strings to avoid
            baking the string into the Dynamo/AOTAutograd/FX graphs).
            This flag does nothing for symbolic types.
        guard_fn (callable | None): A function that takes an instance of the opaque
            object and returns a list of values to guard on. These values will be compared
            for equality on each function call, triggering recompilation if they change.
            Only applicable for symbolic types.
            Example: lambda obj: [obj.x, obj.y]
        members (dict[str, MemberType] | None): Dictionary mapping member names
            (attributes, properties, or methods) to their MemberType, which controls
            how they are handled during torch.compile tracing:
            - MemberType.USE_REAL: Evaluates with the real object at compile time and
              bakes the result as a constant. For unpicklable symbolic opaque
              objects these values (including zero-argument method results) are
              also part of the FX graph / AOTAutograd cache key. See Note
              [Opaque Objects] for the cases that bypass the cache.
            - MemberType.INLINED: Inlines the method call into the trace
    """
    import torch.utils._pytree as pytree

    # Prevent registration of built-in types (int, str, list, dict, etc.) and torch.Tensor
    if cls.__module__ == "builtins" or cls is torch.Tensor:
        raise ValueError(
            f"Unable to register built-in type {cls} as an opaque type. "
            "Please wrap it in a custom class and register the custom class as opaque."
        )

    if cls in pytree.SUPPORTED_NODES:
        raise ValueError(
            f"{cls} cannot be registered as an opaque object as it has been "
            "registered as a pytree. Opaque objects must be pytree leaves."
        )

    if typ == "reference":
        log.warning("typ='reference' is deprecated, use typ='symbolic' instead")
        typ = "symbolic"

    if typ == "value":
        log.warning("typ='value' is deprecated, use typ='constant' instead")
        typ = "constant"

    # Constant types store the real object directly during tracing (no
    # FakeScriptObject wrapper), so they don't need CustomClassBaseMeta.
    if typ != "constant" and not isinstance(cls, CustomClassBaseMeta):
        raise TypeError(
            f"Custom class {cls} must subclass torch._custom_class_base.CustomClassBase "
            "or 'metaclass=torch._custom_class_base.CustomClassBaseMeta'. "
            "This is required so that FakeScriptObject can be registered "
            "as a virtual subclass, allowing isinstance() checks to work "
            "during torch.compile tracing. "
        )

    if typ not in ["symbolic", "constant"]:
        raise AssertionError(
            f"Custom class type must be either 'symbolic' or 'constant', got {typ!r}"
        )

    if typ == "constant":
        # Enums use identity-based equality (singletons), which is fine for guarding.
        if not issubclass(cls, Enum) and cls.__eq__ is object.__eq__:  # type: ignore[comparison-overlap]
            raise TypeError(
                f"Value-type opaque object of type {cls} is "
                "expected to have a non-default `__eq__` "
                "implementation as we will use this in torch.compile "
                "to guard on the equality of objects."
            )

        # Class with a custom `__eq__` without `__hash__` won't inherit the default
        # `__hash__` from object; see https://stackoverflow.com/a/1608907.
        if cls.__hash__ is None:  # type: ignore[comparison-overlap]
            raise TypeError(
                f"Value-type opaque object of type {cls} is "
                "expected to have a non-default `__hash__` "
                "implementation as we will use this in torch.compile "
                "for FakeTensor caching."
            )

        # Enums are special-cased in get_opaque_obj_repr.
        if not issubclass(cls, Enum) and not hasattr(cls, "__fx_repr__"):
            raise TypeError(
                f"Value-type opaque object of type {cls} is "
                "expected to have a `__fx_repr__` method "
                "implementation as we will use this to reconstruct "
                "the object in the FX codegen. __fx_repr__ should return "
                "a tuple of (repr_string, dict[str, type])."
            )

        if guard_fn is not None:
            raise TypeError(
                "No need to specify `guard_fn` for "
                f"value-type opaque class {cls} as it will be guarded based "
                "on `__eq__`."
            )

    # Generate a fully qualified name by combining module and qualname
    name = f"{cls.__module__}.{cls.__qualname__}"

    type_info = _OpaqueTypeInfo(
        name, typ, guard_fn, members or {}, hoist, reconstruct_fn
    )
    # Register on the C++ side first so a failure leaves the Python registries untouched
    torch._C._register_opaque_type(name)

    _OPAQUE_TYPES[cls] = type_info
    _OPAQUE_TYPES_BY_NAME[name] = type_info


def unregister_custom_class(cls: Any) -> None:
    type_info = _OPAQUE_TYPES.pop(cls)
    _OPAQUE_TYPES_BY_NAME.pop(type_info.class_name, None)
    torch._C._unregister_opaque_type(type_info.class_name)


def register_opaque_type(
    cls: Any,
    *,
    typ: str,
    hoist=False,
    guard_fn: Any = None,
    members: dict[str, MemberType] | None = None,
    reconstruct_fn: ReconstructFn | None = None,
) -> None:
    log.warning("register_opaque_type is deprecated, use register_custom_class instead")
    register_custom_class(
        cls,
        typ=typ,
        hoist=hoist,
        guard_fn=guard_fn,
        members=members,
        reconstruct_fn=reconstruct_fn,
    )


# Enums are always opaque constant types.
register_custom_class(Enum, typ="constant")


def is_custom_class_obj(value: object) -> TypeIs[OpaqueType]:
    if is_custom_class(type(value)):
        return True
    from torch._library.fake_class_registry import FakeScriptObject

    if isinstance(value, FakeScriptObject):
        return is_custom_class(type(value.real_obj))
    return False


def is_opaque_value(value: object) -> TypeIs[OpaqueType]:
    log.warning("is_opaque_value is deprecated, use is_custom_class_obj instead")
    return is_custom_class_obj(value)


def should_hoist(cls: Any) -> bool:
    info = _resolve_opaque_type_info(cls)
    if info is None:
        return False
    return info.hoist


def get_reconstruct_fn(cls: type[CustomClassBase]) -> ReconstructFn | None:
    info = _resolve_opaque_type_info(cls)
    if info is None:
        return None
    return info.reconstruct_fn


def has_members(cls: Any) -> bool:
    info = _resolve_opaque_type_info(cls)
    if info is None:
        return False
    return len(info.members) > 0


def is_custom_class(cls: type[Any] | str) -> bool:
    """
    Checks if the given type is a registered custom class.
    Also returns True for subclasses of registered custom classes.
    """
    if isinstance(cls, str):
        return torch._C._is_opaque_type_registered(cls)

    if not isinstance(cls, type):
        log.warning("Passed invalid type `%s` to is_custom_class, returning False", cls)
        return False

    info = _resolve_opaque_type_info(cls)
    if info is None:
        return False

    return torch._C._is_opaque_type_registered(info.class_name)


def is_opaque_type(cls: type[Any] | str) -> bool:
    log.warning("is_opaque_type is deprecated, use is_custom_class instead")
    return is_custom_class(cls)


def is_opaque_constant_type(cls: type[Any] | str) -> bool:
    """
    Checks if the given type is an opaque **constant** type.
    See Note [Opaque Objects] for more information.
    """
    if not is_custom_class(cls):
        return False

    if isinstance(cls, str):
        return _OPAQUE_TYPES_BY_NAME[cls].opaque_typ == "constant"

    info = _resolve_opaque_type_info(cls)
    if info is None:
        return False
    return info.opaque_typ == "constant"


def is_opaque_value_type(cls: type[Any] | str) -> bool:
    log.warning(
        "is_opaque_value_type is deprecated, use is_opaque_constant_type instead"
    )
    return is_opaque_constant_type(cls)


def is_opaque_symbolic_type(cls: Any) -> bool:
    """
    Checks if the given type is an opaque **symbolic** type.
    See Note [Opaque Objects] for more information.
    """
    if not is_custom_class(cls):
        return False

    if isinstance(cls, str):
        return _OPAQUE_TYPES_BY_NAME[cls].opaque_typ == "symbolic"

    info = _resolve_opaque_type_info(cls)
    if info is None:
        return False
    return info.opaque_typ == "symbolic"


def is_opaque_reference_type(cls: Any) -> bool:
    log.warning(
        "is_opaque_reference_type is deprecated, use is_opaque_symbolic_type instead"
    )
    return is_opaque_symbolic_type(cls)


def get_opaque_obj_repr(obj: Any) -> tuple[str, dict[str, type]]:
    """
    Get the FX-evaluable repr for an opaque object and collect required globals.

    Objects must implement __fx_repr__() which should return:
        (repr_string, dict_mapping_name_to_type)

    where repr_string is an evaluable string representation and
    dict_mapping_name_to_type maps the names used in repr_string to their types.

    For example, if repr_string is "Foo(bar=Bar(1))", the dict should be:
        {"Foo": Foo, "Bar": Bar}
    """

    # Enums are special cased
    if isinstance(obj, Enum):
        cls = type(obj)
        return f"{cls.__name__}.{obj.name}", {cls.__name__: cls}

    if not hasattr(obj, "__fx_repr__"):
        raise TypeError(
            f"Value-type opaque object of type {obj} is "
            "expected to have a `__fx_repr__` method "
            "implementation as we will use this to reconstruct "
            "the object in the FX codegen. __fx_repr__ should return "
            "a tuple of (repr_string, dict[str, type])."
        )

    repr_str, globals_dict = obj.__fx_repr__()

    if not isinstance(repr_str, str):
        raise TypeError(
            f"__fx_repr__ for {type(obj).__name__} must return a string as the "
            f"first element, got {type(repr_str).__name__}"
        )

    if not isinstance(globals_dict, dict):
        raise TypeError(
            f"__fx_repr__ for {type(obj).__name__} must return a dict as the "
            f"second element, got {type(globals_dict).__name__}"
        )

    return repr_str, globals_dict


def get_opaque_obj_info(cls: Any) -> _OpaqueTypeInfo | None:
    if not is_custom_class(cls):
        return None

    if isinstance(cls, str):
        return _OPAQUE_TYPES_BY_NAME[cls]

    return _resolve_opaque_type_info(cls)


def get_member_type(cls: Any, member_name: str) -> MemberType | None:
    """
    Get the MemberType for a specific member of an opaque object class.

    Args:
        cls: The opaque object class (or its string name)
        member_name: The name of the member to query

    Returns:
        MemberType if the member is registered, None otherwise
    """
    info = get_opaque_obj_info(cls)
    if info is None:
        return None
    return info.members.get(member_name)


_OPAQUE_KEY_PRIMITIVES = (str, int, float, bool, bytes, type(None))

# __eq__/__ne__ results depend on the other operand, which is itself part of
# the graph, so they are skipped instead of being evaluated with no arguments.
_OPAQUE_KEY_SKIPPED_METHODS = frozenset({"__eq__", "__ne__"})


def _takes_no_parameters(fn: Callable[..., Any]) -> bool:
    """Accept only known zero-parameter signatures, including bound pybind11 methods."""
    try:
        return not inspect.signature(fn).parameters
    except (TypeError, ValueError):
        # pybind11 puts the signature in the docstring. A successful call
        # with defaults would not rule out other argument-dependent results.
        if not inspect.isbuiltin(getattr(fn, "__func__", None)):
            return False
        doc = fn.__doc__ or ""
        name = fn.__name__
        return (
            doc.count(f"{name}(") == 1
            and re.fullmatch(
                rf"{re.escape(name)}\(self: [\w.]+\) -> .+", doc.partition("\n")[0]
            )
            is not None
        )


def get_opaque_obj_cache_key_members(obj: Any) -> list[tuple[str, Any]] | None:
    """Return the USE_REAL member values of ``obj`` that torch.compile bakes.

    Dynamo evaluates USE_REAL members on the real object at trace time and
    bakes the result into the graph, so the FX graph / AOTAutograd cache key
    must capture them.  Attributes are read and zero-argument methods are
    called. Custom ``__eq__``/``__ne__`` may read unregistered state, so only
    the default implementations can be skipped.

    Return ``None`` if the key cannot represent the object's state. Constant
    types specialize on the entire object. Inlined members may expose state
    beyond the USE_REAL values and guards.
    """
    info = get_opaque_obj_info(type(obj))
    if info is None or info.opaque_typ != "symbolic":
        return None
    if (
        inspect.getattr_static(type(obj), "__eq__", None) is not object.__eq__
        or inspect.getattr_static(type(obj), "__ne__", None) is not object.__ne__
    ):
        return None
    members: list[tuple[str, Any]] = []
    if info.guard_fn is not None:
        # ProcessGroup also guards on backend configuration outside USE_REAL.
        try:
            guards = info.guard_fn(obj)
        except Exception:
            return None
        if type(guards) is not list or any(
            type(v) not in _OPAQUE_KEY_PRIMITIVES
            or (type(v) is float and math.isnan(v))
            for v in guards
        ):
            return None
        # A tuple cannot collide with a primitive member named "guard_fn".
        members.append(("guard_fn", tuple(guards)))
    for name in sorted(info.members):
        if info.members[name] is not MemberType.USE_REAL:
            return None
        try:
            value = getattr(obj, name)
        except Exception:
            return None
        # Mirror Dynamo: only bound methods are evaluated at trace time; other
        # callables are baked as the attribute value itself.
        if inspect.ismethod(value) or isinstance(value, types.MethodWrapperType):
            if name in _OPAQUE_KEY_SKIPPED_METHODS:
                continue
            if not _takes_no_parameters(value):
                return None
            try:
                value = value()
            except Exception:
                return None
        if type(value) not in _OPAQUE_KEY_PRIMITIVES:
            return None
        members.append((name, value))
    return members


class OpaqueStr(str, CustomClassBase):
    """
    A str boxed as a symbolic opaque object, so torch.compile can pass a string
    into a graph as a runtime input instead of specializing on its value.
    """

    __slots__ = ()


register_custom_class(OpaqueStr, typ="symbolic")
