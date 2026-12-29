"""
SourcelessBuilder wraps values that have no source: objects that are created and
dropped while tracing, such as a list built inside the traced function. They are
not graph inputs, are not reconstructed from a source and get no guards.
VariableBuilder in builder.py wraps values that do have a source.
"""

import abc
import builtins
import collections
import dataclasses
import datetime
import enum
import gc
import importlib.machinery
import inspect
import random
import re
import sys
import types
from collections.abc import Callable
from typing import Any, overload, TYPE_CHECKING, TypeVar

import torch
from torch._library.opaque_object import (
    is_opaque_constant_type,
    is_opaque_symbolic_type,
)
from torch.fx.immutable_collections import immutable_dict, immutable_list
from torch.utils._ordered_set import OrderedSet

from .. import config, graph_break_hints, trace_rules
from ..exc import unimplemented
from ..side_effects import SideEffects
from ..utils import (
    common_constant_types,
    is_function_or_wrapper,
    is_namedtuple,
    is_pybind11_enum_member,
    is_torch_class,
    is_typing,
    istype,
    namedtuple_fields,
)
from .base import (
    AttributeMutationNew,
    ValueMutationNew,
    VariableTracker,
    VariableTrackerMeta,
)
from .builder import lookup_tracked_variable, VariableBuilder
from .builtin import BuiltinVariable
from .constant import ConstantVariable, FakeIdVariable, FakeValueKind
from .descriptors import (
    ClassMethodDescriptorVariable,
    GetSetDescriptorVariable,
    MemberDescriptorVariable,
    MethodDescriptorVariable,
    MethodWrapperVariable,
    PropertyVariable,
)
from .dicts import ConstDictVariable, MappingProxyVariable, OrderedDictVariable
from .exception import FrameSummaryVariable
from .functions import PyTreeGetNodeTypeFunctionVariable, UserFunctionVariable
from .iter import ItertoolsVariable
from .lists import ByteArrayVariable, ListVariable, SliceVariable
from .misc import (
    ConstantLikeVariable,
    GetAttrVariable,
    NumpyDTypeVariable,
    NumpyVariable,
    PythonModuleVariable,
    RandomClassVariable,
    StringFormatVariable,
    TypingVariable,
)
from .tuples import SizeVariable, TupleVariable


if sys.version_info >= (3, 15):
    from .misc import SentinelVariable

from .nn_module import UnspecializedNNModuleVariable
from .script_object import CustomClassObjectVariable
from .sets import OrderedSetVariable, SetVariable
from .tensor import SymNodeVariable
from .torch import (
    AllowInGraphKind,
    DispatchKeySetVariable,
    FuncTorchInterpreterVariable,
    TorchCtxManagerClassVariable,
    TorchInGraphFunctionVariable,
)
from .user_defined import (
    is_generic_ctx_manager_cls,
    is_reconstructable_decorator_ctx_manager_clone,
    SourcelessGraphModuleVariable,
    UserDefinedClassVariable,
    UserDefinedExceptionClassVariable,
    UserDefinedObjectVariable,
    UserDefinedTupleVariable,
)


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


T = TypeVar("T")


class SourcelessBuilder:
    """
    Like builder, but stateless and does not require a source. Useful for simple type->VT objects, or objects
    that are being created/evaporated during inlining (ex: consider a locally made list of tensors we then iterate over
    .), such a list should not show up as an artifact from inputs, nor in reconstruction, nor in the graph. However,
    there may be reasons to represent it as a ListVariable internally.

    NOTE - Objects produced here are born UNGUARDED due to the nature of sources!

    NOTE - This class is very new! It will have some rough edges, but it was created to stem the bleeding of giant
    if/else type->VariableTracker trees that were cropping up all over dynamo.
    """

    def __init__(self) -> None:
        raise AssertionError("Use SourcelessBuilder.create()")

    @staticmethod
    def create_internal_user_function(
        value: types.FunctionType | torch.jit.ScriptFunction,  # type: ignore[type-arg]
    ) -> UserFunctionVariable:
        return VariableBuilder.create_internal_user_function(value)

    @staticmethod
    def create_internal_pytree_get_node_type() -> PyTreeGetNodeTypeFunctionVariable:
        """Use Dynamo's exact internal pytree helper despite trace-rule overrides."""
        return PyTreeGetNodeTypeFunctionVariable(torch.utils._pytree._get_node_type)

    @staticmethod
    def create_internal_builtin(value: Callable[..., Any]) -> BuiltinVariable:
        r"""Wrap compiler-selected callables as exact BuiltinVariables.

        Includes exception types; no generic reclassification is applied.
        """
        return BuiltinVariable(value)

    @staticmethod
    def create_internal_fake_id(
        value: int, kind: FakeValueKind = FakeValueKind.ID
    ) -> FakeIdVariable:
        return FakeIdVariable(value, kind=kind)

    @staticmethod
    def create_internal_frame_summary(value: Any) -> FrameSummaryVariable:
        return FrameSummaryVariable(value)

    @staticmethod
    def create_internal_itertools(value: Any) -> ItertoolsVariable:
        return ItertoolsVariable(value)

    @staticmethod
    def create_internal_torch_ctx_manager(
        value: Any,
    ) -> TorchCtxManagerClassVariable:
        """Wrap a compiler-selected context manager without trace-rule overrides."""
        return TorchCtxManagerClassVariable(value)

    @staticmethod
    def create_internal_torch_function(
        value: Callable[..., Any], kind: AllowInGraphKind | None = None
    ) -> TorchInGraphFunctionVariable:
        return TorchInGraphFunctionVariable(value, kind=kind)

    @overload
    @staticmethod
    def create(
        tx: "InstructionTranslatorBase",
        value: type[set[Any]]
        | type[dict[Any, Any]]
        | type[tuple[Any, ...]]
        | type[list[Any]],
    ) -> BuiltinVariable: ...

    @overload
    @staticmethod
    def create(tx: "InstructionTranslatorBase", value: list[Any]) -> ListVariable: ...

    @overload
    @staticmethod
    def create(
        tx: "InstructionTranslatorBase", value: tuple[Any, ...]
    ) -> TupleVariable: ...

    @overload
    @staticmethod
    def create(
        tx: "InstructionTranslatorBase", value: bool | int | float | str
    ) -> ConstantVariable: ...

    @overload
    @staticmethod
    def create(tx: "InstructionTranslatorBase", value: object) -> VariableTracker: ...

    @staticmethod
    def create(tx: "InstructionTranslatorBase", value: object) -> VariableTracker:
        value_type = type(value)
        # type: ignore[attr-defined]
        fast_handler = SourcelessBuilder._type_handlers.get(value_type)
        if fast_handler:
            return fast_handler(tx, value)

        if isinstance(value, VariableTracker):
            # This is always valid to call, and useful for recursive calls.
            return value
        elif isinstance(value, torch._functorch.pyfunctorch.FuncTorchInterpreter):
            return FuncTorchInterpreterVariable(value, mutation_type=ValueMutationNew())
        elif (
            is_opaque_constant_type(type(value))
            and not isinstance(value, enum.Enum)
            and not is_pybind11_enum_member(value)
        ):
            return CustomClassObjectVariable.create(
                value,  # pyrefly: ignore[bad-argument-type]  # TODO: create() accepts opaque constants as proxies
                value,
                tx=tx,
            )
        elif is_opaque_symbolic_type(type(value)):
            # This is for handling opaque objects in custom ops
            fake_script_obj = torch._library.fake_class_registry.maybe_to_fake_obj(
                tx.output.fake_mode, value
            )
            return CustomClassObjectVariable.create(
                value,  # pyrefly: ignore[bad-argument-type]
                fake_script_obj,
                tx=tx,
            )
        # type: ignore[attr-defined]
        elif isinstance(value, dataclasses._HAS_DEFAULT_FACTORY_CLASS):
            return UserDefinedObjectVariable(value)
        elif ConstantVariable.is_literal(value):
            return ConstantVariable.create(value)
        elif is_typing(value) or isinstance(value, types.GenericAlias):
            return TypingVariable(value)
        elif callable(value) and trace_rules.is_numpy(value):
            return NumpyVariable(value)
        elif trace_rules.is_numpy_dtype(value):
            return NumpyDTypeVariable(value)
        elif trace_rules.is_numpy_type_info(value):
            return ConstantLikeVariable(value)
        elif (tracked := lookup_tracked_variable(tx, value)) is not None:
            return tracked
        elif callable(value) and trace_rules.lookup_callable(value) is not None:
            if trace_rules.is_callable_allowed(value):
                tx.output.has_user_defined_allowed_in_graph = True
            # pyrefly: ignore[not-callable, bad-argument-count]
            return trace_rules.lookup_callable(value)(value)
        elif callable(value) and UserDefinedClassVariable.is_supported_new_method(
            value
        ):
            # NamedTuple._make uses an alias of tuple.__new__
            # pyrefly: ignore[not-callable, bad-argument-count, missing-attribute]
            obj = trace_rules.lookup_callable(value.__self__)(value.__self__)
            return GetAttrVariable(obj, "__new__", py_type=type(value))
        elif is_function_or_wrapper(value):
            # pyrefly: ignore[not-callable, bad-argument-count]
            return trace_rules.lookup(value)(value)
        elif isinstance(
            value,
            (enum.Enum, torch.DispatchKey, torch._C._functorch.TransformType),
        ) or is_pybind11_enum_member(value):
            existing = tx.output.side_effects.id_to_variable.get(id(value))
            if existing is not None:
                return existing
            return tx.output.side_effects.track_mutable(
                value,
                UserDefinedObjectVariable(value),
                AttributeMutationNew,
            )
        elif isinstance(value, (type, abc.ABCMeta)):
            if issubclass(type(value), type) and issubclass(value, BaseException):
                return UserDefinedExceptionClassVariable(value)
            return UserDefinedClassVariable(value)
        elif isinstance(value, types.MethodWrapperType):
            descriptor = inspect.getattr_static(type(value.__self__), value.__name__)
            if not isinstance(descriptor, types.WrapperDescriptorType):
                raise AssertionError(
                    f"expected WrapperDescriptorType, got {type(descriptor)}"
                )
            return MethodWrapperVariable(
                descriptor, SourcelessBuilder.create(tx, value.__self__)
            )
        elif isinstance(value, types.MethodType):
            if isinstance(value.__self__, (type, abc.ABCMeta)):
                # value is a classmethod, looked up again on its class by
                # name. A non-function __func__ may have no __name__ (e.g. a
                # functools.partial) or one naming another attribute (e.g.
                # classmethod(len)); both reach the unsupported graph break.
                func_name = getattr(value.__func__, "__name__", None)
                if (
                    func_name is not None
                    and getattr(value.__self__, func_name, None) == value
                ):
                    cls_obj_vt = SourcelessBuilder.create(tx, value.__self__)
                    try:
                        # pyrefly: ignore[bad-argument-type]
                        return cls_obj_vt.tp_getattro_impl(tx, func_name)
                    except NotImplementedError:
                        pass  # failthrough to unimplemented branch
            else:
                # Instance method - look up the VT for __self__ via side
                # effects. Build a sourceless receiver only for allowlisted
                # clone/class pairs whose clone reconstruction does not read
                # or mutate it. inference_mode.clone is excluded because it
                # requires a source for self.mode.
                obj_vt = tx.output.side_effects.id_to_variable.get(id(value.__self__))
                if obj_vt is None and isinstance(
                    value.__self__, torch.utils._contextlib._DecoratorContextManager
                ):
                    if is_reconstructable_decorator_ctx_manager_clone(
                        value.__func__, type(value.__self__)
                    ) and (
                        value.__func__
                        is not torch.autograd.grad_mode.inference_mode.clone
                    ):
                        obj_vt = UserDefinedObjectVariable(value.__self__)
                    else:
                        unimplemented(
                            gb_type="Sourceless _DecoratorContextManager method reconstruction unsupported",
                            context=f"{type(value.__self__)}.{value.__func__.__name__}",
                            explanation=(
                                f"{type(value.__self__)} was reached without a "
                                "source (e.g. via a closure cell) and "
                                f"{value.__func__.__name__} cannot be "
                                "reconstructed safely, so "
                                "Dynamo cannot safely inline it without risking "
                                "a mutation on an object it can't track."
                            ),
                            hints=[*graph_break_hints.SUPPORTABLE],
                        )
                if obj_vt is not None:
                    return torch._dynamo.variables.UserMethodVariable(
                        torch._dynamo.variables.UserFunctionVariable(
                            value.__func__, source=None
                        ),
                        obj_vt,
                    )
        elif isinstance(value, torch.fx.graph_module.GraphModule):
            return SourcelessGraphModuleVariable(value)
        elif isinstance(
            value,
            (
                importlib.machinery.ModuleSpec,
                torch.utils._pytree.TreeSpec,
                datetime.date,
                datetime.time,
                datetime.timedelta,
                datetime.tzinfo,
            ),
        ):
            return UserDefinedObjectVariable(value)
        elif isinstance(value, (re.Pattern, re.Match)):
            return ConstantLikeVariable(value)
        elif type(value) is types.DynamicClassAttribute:
            # DynamicClassAttribute is a pure-Python descriptor. Instances created
            # while tracing (for example in a class body) are ephemeral and need no
            # source-backed reconstruction; model them as ordinary user objects so
            # raw __dict__ descriptor reads can follow their Python attributes.
            return UserDefinedObjectVariable(value)
        elif isinstance(value, torch._dynamo.variables.lazy.LazySymNodeFormatString):
            try:
                return ConstantVariable.create(str(value))
            # If we cannot create due to error in str() call, we should
            # try explicitly for string format variable
            except (
                torch._dynamo.exc.UserError,
                torch.fx.experimental.symbolic_shapes.GuardOnDataDependentSymNode,
            ):
                return StringFormatVariable.create(
                    tx,
                    value.fmt_var.as_python_constant(),
                    [value.sym_node_var],
                    {},
                )
        elif isinstance(value, type(torch._higher_order_ops.flex_attention_backward)):
            return torch._dynamo.variables.higher_order_ops.FlexAttentionBackwardHighOrderVariable(
                value
            )
        elif is_namedtuple(value):
            output = [
                SourcelessBuilder.create(tx, getattr(value, name))
                for name in namedtuple_fields(type(value))
            ]
            return UserDefinedTupleVariable.get_vt_cls(type(value))(
                value, items=output, mutation_type=ValueMutationNew()
            )
        elif (
            isinstance(value, torch.SymInt)
            and value.node.expr in tx.output.bound_symbols
        ):
            proxy = tx.output.bound_symbols[value.node.expr]
            return SymNodeVariable.create(tx, proxy)
        elif isinstance(value, slice):
            items = [
                SourcelessBuilder.create(tx, getattr(value, k))
                for k in ("start", "stop", "step")
            ]
            return SliceVariable(items, tx)  # pyrefly: ignore[bad-argument-type]
        elif isinstance(value, torch.nn.parallel.distributed.DistributedDataParallel):
            return UnspecializedNNModuleVariable(value)
        # A sourceless context manager cannot safely replay mutations.
        elif is_generic_ctx_manager_cls(type(value)):
            unimplemented(
                gb_type="Sourceless context manager without mutation support",
                context=f"{value_type.__module__}.{value_type.__qualname__}",
                explanation=(
                    f"{value_type} was reached without a source (e.g. via a "
                    "closure cell) and Dynamo cannot safely enter it or call "
                    "its methods without a way to replay any resulting "
                    "mutation on the real object."
                ),
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        elif istype(value, object):
            return VariableTracker(value=value)
        elif (
            sys.version_info >= (3, 15)
            and type(value) is builtins.sentinel  # pyrefly: ignore [missing-attribute]
        ):
            return SentinelVariable(value)
        elif (
            config.enable_trace_load_build_class
            and SideEffects.cls_supports_mutation_side_effects(value_type)
        ):
            # E.g. an object made by a class body that __build_class__ ran
            # during the trace. With no source, model it as read-only:
            # mutating or returning it graph breaks.
            return UserDefinedObjectVariable(value)
        unimplemented(
            gb_type="Unexpected type in sourceless builder",
            context=f"{value_type.__module__}.{value_type.__qualname__}",
            explanation=f"SourcelessBuilder.create does not know how to wrap {value_type}",
            hints=[*graph_break_hints.DYNAMO_BUG],
        )

    @staticmethod
    def wrap_constant_literal(value: object) -> VariableTracker:
        if not ConstantVariable.is_literal(value):
            raise AssertionError(f"Expected literal value, got {type(value)}")
        return ConstantVariable.create(value=value)

    @staticmethod
    def make_type_handlers() -> dict[
        type, Callable[["InstructionTranslatorBase", Any], VariableTracker]
    ]:
        create = SourcelessBuilder.create
        handlers: dict[
            type, Callable[[InstructionTranslatorBase, Any], VariableTracker]
        ] = {}
        for t in common_constant_types:
            handlers[t] = lambda tx, value: ConstantVariable.create(value)
        handlers[set] = lambda tx, value: SetVariable(
            [create(tx, x) for x in value], mutation_type=ValueMutationNew()
        )
        handlers[OrderedSet] = lambda tx, value: OrderedSetVariable(
            [create(tx, x) for x in value], mutation_type=ValueMutationNew()
        )
        handlers[dict] = lambda tx, value: ConstDictVariable(
            {create(tx, k): create(tx, v) for k, v in value.items()},
            mutation_type=ValueMutationNew(),
        )
        handlers[list] = lambda tx, value: ListVariable(
            [create(tx, x) for x in value], mutation_type=ValueMutationNew()
        )
        handlers[tuple] = lambda tx, value: TupleVariable(
            [create(tx, x) for x in value]
        )
        handlers[bytearray] = lambda tx, value: ByteArrayVariable(
            bytearray(value), mutation_type=ValueMutationNew()
        )
        handlers[torch.Size] = lambda tx, value: SizeVariable(
            [create(tx, x) for x in value]
        )
        handlers[collections.OrderedDict] = lambda tx, value: OrderedDictVariable(
            {create(tx, k): create(tx, v) for k, v in value.items()},
            mutation_type=ValueMutationNew(),
        )
        # immutable_dict is a dict subclass; represent it as a plain dict VT.
        handlers[immutable_dict] = handlers[dict]
        handlers[immutable_list] = handlers[list]
        # Sourceless MappingProxyType object can be encountered while tracing
        # type.__dict__["__dict__"].__get__
        handlers[types.MappingProxyType] = lambda tx, value: MappingProxyVariable(
            create(tx, gc.get_referents(value)[0])
        )
        handlers[types.GetSetDescriptorType] = (
            lambda tx, value: GetSetDescriptorVariable(value)
        )

        def method_descriptor_handler(
            tx: "InstructionTranslatorBase", value: types.MethodDescriptorType
        ) -> VariableTracker:
            # Torch method descriptors (e.g. torch.Tensor.add) keep their
            # trace-rule path.
            if is_torch_class(value.__objclass__):
                # pyrefly: ignore[not-callable, bad-argument-count]
                return trace_rules.lookup(value)(value)
            owner = SourcelessBuilder.create(tx, value.__objclass__)
            return MethodDescriptorVariable(value, owner=owner)

        handlers[types.MethodDescriptorType] = method_descriptor_handler
        handlers[types.ClassMethodDescriptorType] = (
            lambda tx, value: ClassMethodDescriptorVariable(value)
        )
        handlers[types.MemberDescriptorType] = (
            lambda tx, value: MemberDescriptorVariable(value)
        )
        handlers[property] = lambda tx, value: PropertyVariable(value)
        handlers[inspect.Parameter] = lambda tx, value: UserDefinedObjectVariable(
            value, mutation_type=ValueMutationNew()
        )
        handlers[random.Random] = lambda tx, value: RandomClassVariable()
        handlers[types.ModuleType] = lambda tx, value: PythonModuleVariable(value)

        handlers[torch.DispatchKeySet] = lambda tx, value: DispatchKeySetVariable(
            value, mutation_type=ValueMutationNew()
        )
        handlers[torch._functorch.pyfunctorch.FuncTorchInterpreter] = (
            lambda tx, value: FuncTorchInterpreterVariable(
                value, mutation_type=ValueMutationNew()
            )
        )
        handlers[torch._C._functorch.CInterpreter] = (
            lambda tx, value: UserDefinedObjectVariable(value)
        )

        handlers[torch.distributions.constraints._Real] = (
            lambda tx, value: UserDefinedObjectVariable(
                value, mutation_type=ValueMutationNew()
            )
        )
        handlers[torch.distributions.constraints._Interval] = (
            lambda tx, value: UserDefinedObjectVariable(
                value, mutation_type=ValueMutationNew()
            )
        )
        handlers[torch.distributions.constraints.Constraint] = (
            lambda tx, value: UserDefinedObjectVariable(
                value, mutation_type=ValueMutationNew()
            )
        )

        def passthrough(tx: "InstructionTranslatorBase", value: T) -> T:
            return value

        for cls in VariableTrackerMeta.all_subclasses:
            handlers[cls] = passthrough
        return handlers


SourcelessBuilder._type_handlers = SourcelessBuilder.make_type_handlers()


class SourcelessUserDefinedObjectBuilder:
    """
    SourceLessBuilder does not return a UserDefinedObjectVariable, but in some
    cases it might be ok to return UserDefinedObjects. In such case, use this
    builder.
    """

    def __init__(self) -> None:
        raise AssertionError("Use SourcelessUserDefinedObjectBuilder.create()")

    @staticmethod
    def create(
        tx: "InstructionTranslatorBase", value: object, **options: Any
    ) -> VariableTracker:
        if options.get("source") is not None:
            raise AssertionError("SourcelessUserDefinedObjectBuilder got a source")
        options["mutation_type"] = ValueMutationNew()
        if isinstance(value, torch.nn.Module):
            return UnspecializedNNModuleVariable(value, **options)
        else:
            return UserDefinedObjectVariable(value, **options)
