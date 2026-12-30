"""
How VariableBuilder wraps sourced classes, modules, descriptors and other
objects whose type decides how they behave: enum members, loggers, classes and
exception classes, Python modules, bound builtin methods and method-wrappers,
method and classmethod descriptors, properties, random number generators, context
variables, instances of frozen dataclasses and plain objects.
`VariableBuilder._wrap` decides which function to call.
"""

import enum
import inspect
import logging
import random
import types
from typing import Any, cast, TYPE_CHECKING

import torch
from torch._dynamo.utils import get_display_name_no_user_code
from torch._library.opaque_object import is_custom_class
from torch.utils._python_dispatch import is_traceable_wrapper_subclass_type

from .. import graph_break_hints, replay_record, trace_rules
from ..exc import unimplemented
from ..guards import GuardBuilder, install_guard, strip_local_scope
from ..source import (
    AttrSource,
    DictGetItemSource,
    GetItemSource,
    is_constant_source,
    is_from_closure_source,
    Source,
    TypeDictSource,
)
from ..utils import (
    find_bound_builtin_method_descriptor,
    get_type_dict_no_user_code,
    has_custom_metaclass_accessor,
    is_torch_class,
)
from .base import VariableTracker
from .builder import VariableBuilder
from .ctx_manager import PreserveVersionContextVariable
from .descriptors import (
    BoundBuiltinMethodVariable,
    ClassMethodDescriptorVariable,
    MethodDescriptorVariable,
    MethodWrapperVariable,
    PropertyVariable,
)
from .iter import ItertoolsVariable
from .misc import (
    LoggingLoggerVariable,
    PythonModuleVariable,
    RandomClassVariable,
    RandomVariable,
)
from .script_object import CustomClassVariable
from .sets import OrderedSetClassVariable
from .tensor import TensorSubclassVariable
from .user_defined import (
    FrozenDataClassVariable,
    UserDefinedClassVariable,
    UserDefinedExceptionClassVariable,
    UserDefinedObjectVariable,
)


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


def bound_builtin_method_descriptor(value: Any) -> Any | None:
    if not isinstance(value, types.BuiltinMethodType):
        return None

    method_self = value.__self__
    method_self_type = type(method_self)
    method_self_is_type = issubclass(method_self_type, type)
    # BuiltinMethodType also covers module-level C functions like len and
    # torch.add.  Keep those on the existing function/trace-rule path.
    if method_self is None or issubclass(method_self_type, types.ModuleType):
        return None

    # random.Random methods mutate RNG state.  Existing random handling either
    # records RandomValueSource calls from a RandomVariable, or graph-breaks for
    # pre-bound module helpers like random.random.
    if not method_self_is_type and isinstance(method_self, random.Random):
        return None

    owner = cast(type, method_self if method_self_is_type else method_self_type)

    # Torch-internal bound methods already have dedicated Dynamo paths. Do not
    # route them through the generic bound-builtin descriptor VT, which changes
    # graph break boundaries for calls like Tensor.mul(...).
    if is_torch_class(owner):
        return None

    return find_bound_builtin_method_descriptor(value)


def normalize_descriptor_source(
    tx: "InstructionTranslatorBase",
    source: Source,
    descriptor: types.ClassMethodDescriptorType | types.MethodDescriptorType,
) -> Source:
    if not isinstance(source, (DictGetItemSource, GetItemSource)) or not isinstance(
        source.index, str
    ):
        return source
    name = source.index
    if isinstance(source.base, TypeDictSource):
        return DictGetItemSource(source.base, name)
    if isinstance(source.base, AttrSource) and source.base.member == "__dict__":
        cls = tx.output.resolve_source_value(source.base.base)
        if issubclass(type(cls), type):
            if has_custom_metaclass_accessor(cls, "__dict__"):
                unimplemented(
                    gb_type="Unsupported descriptor source",
                    context="class __dict__ source",
                    explanation="Dynamo cannot safely guard a method descriptor "
                    "returned by a custom metaclass __dict__.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
            if get_type_dict_no_user_code(cls).get(name) is descriptor:
                return DictGetItemSource(TypeDictSource(source.base.base), name)
            unimplemented(
                gb_type="Unsupported descriptor source",
                context="class __dict__ source",
                explanation="Dynamo cannot safely guard a method descriptor "
                "returned by a custom metaclass __dict__.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
    return source


def wrap_enum_member(builder: VariableBuilder, value: Any) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.ID_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the enum-like value "
            f"`{get_display_name_no_user_code(value)}`. Replacing it with another member changes the "
            "branch or value the compiled code uses. Keep the same "
            "member across calls."
        ),
    )
    # __call__ registers this object with SideEffects after _wrap returns,
    # so sourced enum members support attribute mutation.
    return UserDefinedObjectVariable(value, source=builder.source)


def wrap_logger(builder: VariableBuilder, value: logging.Logger) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as a `logging.Logger`. "
            "Passing a different logger type changes how log records "
            "are produced and handled. Keep the same logger type "
            "across calls."
        ),
    )
    return LoggingLoggerVariable(value, source=builder.source)


def wrap_ordered_set_class(builder: VariableBuilder, value: Any) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.ID_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the exact "
            f"`{get_display_name_no_user_code(value)}` class. A different class changes set "
            "ordering and lookup behavior."
        ),
    )
    return OrderedSetClassVariable()


def wrap_itertools_class(builder: VariableBuilder, value: Any) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.CLASS_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the exact itertools "
            f"class `{get_display_name_no_user_code(value)}`. A different class changes which "
            "iterator protocol the compiled code uses."
        ),
    )
    return ItertoolsVariable(value, source=builder.source)


def wrap_bound_builtin_method(
    builder: VariableBuilder, value: Any, descriptor: Any
) -> VariableTracker:
    method_self = value.__self__
    if isinstance(descriptor, types.ClassMethodDescriptorType) and issubclass(
        type(method_self), type
    ):
        if has_custom_metaclass_accessor(method_self, "__dict__"):
            unimplemented(
                gb_type="Bound builtin classmethod with custom metaclass",
                context=f"{descriptor.__qualname__} bound to a class with a custom metaclass",
                explanation="Dynamo cannot safely wrap the class receiver without invoking metaclass hooks.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
    builder.install_guards(
        GuardBuilder.ID_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the bound builtin "
            f"method `{get_display_name_no_user_code(value)}`. Replacing it or its receiver makes "
            "the runtime call disagree with the operation Dynamo "
            "traced, so the compiled graph would no longer match the "
            "original traced code."
        ),
    )
    obj_source = builder.source and AttrSource(builder.source, "__self__")
    obj_vt = VariableTracker.build(builder.tx, method_self, obj_source)
    return BoundBuiltinMethodVariable(
        descriptor, obj_vt, value=value, source=builder.source
    )


def wrap_method_descriptor(
    builder: VariableBuilder, value: types.MethodDescriptorType
) -> VariableTracker:
    source = normalize_descriptor_source(builder.tx, builder.get_source(), value)
    install_guard(
        source.make_guard(GuardBuilder.BUILTIN_MATCH),
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the non-Torch builtin "
            f"method descriptor `{get_display_name_no_user_code(value)}`. Replacing it makes the "
            "runtime call use a different builtin method than the one "
            "Dynamo traced."
        ),
    )
    owner_source = source and AttrSource(source, "__objclass__")
    owner = VariableTracker.build(builder.tx, value.__objclass__, owner_source)
    return MethodDescriptorVariable(value, owner=owner, source=source)


def wrap_random_class(builder: VariableBuilder, value: Any) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.ID_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the exact "
            "`random.Random` class. A different class makes the runtime "
            "call use a different random-number implementation than the "
            "one Dynamo traced."
        ),
    )
    return RandomClassVariable(source=builder.source)


def wrap_random_object(
    builder: VariableBuilder, value: random.Random
) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as a "
            f"`{get_display_name_no_user_code(value)}`. Passing a different random-number-"
            "generator type changes how random values are produced. "
            "Keep the same RNG type across calls."
        ),
    )
    result = RandomVariable(value, source=builder.source)
    builder.tx.output.side_effects.track_mutable(value, result)
    return result


def wrap_replay_dummy_module(
    builder: VariableBuilder, value: replay_record.DummyModule
) -> VariableTracker:
    # Replay substitutes recorded modules with DummyModule instances.
    # Preserve their historical unguarded, immutable treatment: a
    # MODULE_MATCH guard requires an actual module.
    return PythonModuleVariable(
        value,  # type: ignore[arg-type]
        source=builder.source,
    )


def wrap_python_module(
    builder: VariableBuilder, value: types.ModuleType
) -> VariableTracker:
    from torch.utils import _config_module

    if isinstance(value, _config_module.ConfigModule):
        builder.install_guards(
            GuardBuilder.MODULE_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the module "
                f"`{get_display_name_no_user_code(value)}`. Replacing it with another module "
                "makes runtime attribute lookups resolve in a different "
                "namespace than the one Dynamo traced."
            ),
        )
        return UserDefinedObjectVariable(value, source=builder.source)
    builder.install_guards(
        GuardBuilder.MODULE_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the module "
            f"`{get_display_name_no_user_code(value)}`. Replacing it with another module "
            "makes runtime attribute lookups resolve in a different "
            "namespace than the one Dynamo traced."
        ),
    )
    result = PythonModuleVariable(value, source=builder.source)
    builder.tx.output.side_effects.track_object_existing(value, result)
    return result


def wrap_context_var(builder: VariableBuilder, value: Any) -> VariableTracker:
    from .misc import ContextVarVariable

    builder.install_guards(
        GuardBuilder.ID_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the context variable "
            f"`{get_display_name_no_user_code(value)}`. Replacing it with another `ContextVar` changes "
            "which context value is read or set. Keep the same ContextVar "
            "object across calls."
        ),
    )
    return ContextVarVariable(
        cv_obj=value,
        source=builder.source,
    )


def wrap_classmethod_descriptor(
    builder: VariableBuilder, value: types.ClassMethodDescriptorType
) -> VariableTracker:
    source = normalize_descriptor_source(builder.tx, builder.get_source(), value)
    install_guard(
        source.make_guard(GuardBuilder.BUILTIN_MATCH),
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the classmethod "
            f"descriptor `{get_display_name_no_user_code(value)}`. Replacing it makes the runtime "
            "call use a different classmethod than the one Dynamo traced."
        ),
    )
    return ClassMethodDescriptorVariable(value, source=source)


def wrap_property(builder: VariableBuilder, value: property) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as a "
            f"`{get_display_name_no_user_code(value)}`. Passing a different descriptor "
            "type changes how attribute access is interpreted. Keep the "
            "same descriptor type across calls."
        ),
    )
    result = PropertyVariable(value, source=builder.source)
    return builder.tx.output.side_effects.track_object_existing(value, result)


def wrap_method_wrapper(
    builder: VariableBuilder, value: types.MethodWrapperType
) -> VariableTracker:
    # Attribute lookup can create a fresh method-wrapper. For descriptor
    # receivers, guard the receiver and operation instead of wrapper identity.
    descriptor = inspect.getattr_static(type(value.__self__), value.__name__)
    if not isinstance(descriptor, types.WrapperDescriptorType):
        raise AssertionError(f"expected WrapperDescriptorType, got {type(descriptor)}")
    obj_source = builder.source and AttrSource(builder.source, "__self__")
    if (
        obj_source is not None
        and not is_constant_source(obj_source)
        and isinstance(
            value.__self__,
            (types.GetSetDescriptorType, types.MemberDescriptorType),
        )
    ):
        builder.install_guards(
            GuardBuilder.TYPE_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(builder.source.name)}` as a "
                f"`{get_display_name_no_user_code(value)}`. Passing a different "
                "method-wrapper type makes the runtime call dispatch "
                "through a different CPython slot than the one Dynamo "
                "traced."
            ),
        )
        install_guard(
            AttrSource(builder.source, "__name__").make_guard(
                GuardBuilder.EQUALS_MATCH
            ),
            recompile_hint=(
                f"Dynamo traced the operation name of "
                f"`{strip_local_scope(builder.source.name)}` as `{get_display_name_no_user_code(value)}`. Changing "
                "the method name makes the runtime call dispatch to a "
                "different operation than the one Dynamo traced."
            ),
        )
        install_guard(
            obj_source.make_guard(GuardBuilder.ID_MATCH),
            recompile_hint=(
                f"Dynamo traced the receiver of `{strip_local_scope(builder.source.name)}` as "
                f"`{get_display_name_no_user_code(value.__self__)}`. Replacing the receiver makes "
                "the runtime call operate on a different object than "
                "the one Dynamo traced."
            ),
        )
    obj_vt = VariableTracker.build(builder.tx, value.__self__, obj_source)
    return MethodWrapperVariable(descriptor, obj_vt)


def wrap_exception_class(builder: VariableBuilder, value: Any) -> VariableTracker:
    # match user defined exceptions
    builder.install_guards(
        GuardBuilder.ID_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the exception class "
            f"`{get_display_name_no_user_code(value)}`. Replacing it with another class "
            "changes exception construction and matching. Keep the same "
            "class across calls."
        ),
    )
    return UserDefinedExceptionClassVariable(value)


def wrap_class(builder: VariableBuilder, value: Any) -> VariableTracker:
    if value in (
        torch.utils.hooks.BackwardHook,
        torch.nn.Parameter,
        torch.nn.Buffer,
        torch.backends.cuda.SDPAParams,
    ):
        # TODO(jansel): combine this case with the is_function_or_wrapper branch
        # of VariableBuilder._wrap
        # type: ignore[attr-defined]
        return trace_rules.lookup(value).create_with_source(
            value, source=builder.source
        )
    if value is torch.autograd._unsafe_preserve_version_counter:
        builder.install_guards(
            GuardBuilder.CLASS_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the exact "
                "`torch.autograd._unsafe_preserve_version_counter` class. "
                "A different class changes the version-counter context."
            ),
        )
        return PreserveVersionContextVariable.constructor(builder.tx)
    if (
        # `value` must be a strict subclass of `torch.Tensor`
        issubclass(value, torch.Tensor)
        and value is not torch.Tensor
        # `TensorSubclassVariable` is not for subclass that overrides
        # `torch_dispatch`.
        and value.__torch_dispatch__ is torch.Tensor.__torch_dispatch__
        # `TensorSubclassVariable` would lead to construction of
        # `TensorWithTFOverrideVariable`, but we don't want that for
        # traceable wrapper subclasses (we wrap those subclass instances
        # into `TensorVariable`).
        and not is_traceable_wrapper_subclass_type(value)
    ):
        return TensorSubclassVariable(value, source=builder.source)

    if not is_from_closure_source(builder.source):
        # For closure source, the variable comes from LOAD_SUPER_ATTR,
        # which calls self.__class__. This is internal Cpython
        # implementation, and it is rare for the user to modify
        # self.__class__ manually.
        # For other cases, this is a userdefined class, so install an
        # ID_MATCH even if its a global variable.
        builder.install_guards(
            GuardBuilder.CLASS_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the exact "
                f"user-defined class `{get_display_name_no_user_code(value)}`. A different class "
                "changes construction, methods, or metaclass behavior."
            ),
        )

    if isinstance(value, type) and issubclass(value, enum.Enum):
        return UserDefinedClassVariable(
            value,
            source=builder.source,
        )

    if is_custom_class(value):
        return CustomClassVariable(
            value,
            source=builder.source,
        )

    result = UserDefinedClassVariable(
        value,
        source=builder.source,
    )

    # Only track user-defined classes for mutation, not torch
    # internals. Tracking torch classes (e.g. RemovableHandle) causes
    # side effects like next_id increments to be replayed incorrectly,
    # and source chains through C-level descriptors break guard
    # evaluation.
    mod = getattr(value, "__module__", None) or ""
    if mod != "torch" and not mod.startswith(("torch.", "torch_")):
        if value not in builder.tx.output.side_effects:
            return builder.tx.output.side_effects.track_object_existing(value, result)
    return result


def wrap_frozen_dataclass(builder: VariableBuilder, value: Any) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo compiled this call for "
            f"`{strip_local_scope(builder.source.name)}` as a "
            f"`{get_display_name_no_user_code(value)}`. Passing "
            "a different dataclass type would change which fields are read."
        ),
    )
    result = FrozenDataClassVariable(value, source=builder.source)
    return builder.tx.output.side_effects.track_object_existing(value, result)


def wrap_plain_object(builder: VariableBuilder, value: object) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as a plain "
            f"`{get_display_name_no_user_code(value)}` instance. Passing a different "
            "object type changes attribute access and method dispatch. "
            "Keep the same object type across calls."
        ),
    )
    return VariableTracker(value=value, source=builder.source)
