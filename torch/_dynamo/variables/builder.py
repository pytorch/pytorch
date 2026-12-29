"""
This module contains classes and utilities for building variable trackers in Dynamo.
Variable trackers are used to convert Python values into symbolic representations
that can be traced and transformed during graph capture.

The key classes are:

- VariableBuilder: Handles source-tracked objects that need guards and proper
  reconstruction in the output graph. Used for inputs, module attributes, etc.

- SourcelessBuilder: Handles ephemeral objects created during tracing that don't
  need source tracking or guards. Used for temporary lists, intermediate values, etc.

Variable trackers enable Dynamo to track the flow of values through the program,
maintain guards for dynamic properties, and reconstruct values in the output graph.
The builders in this module handle converting Python values into appropriate
VariableTracker instances based on their type and usage context.
"""

import abc
import builtins
import collections
import contextlib
import contextvars
import copy
import dataclasses
import datetime
import enum
import functools
import gc
import importlib.machinery
import inspect
import itertools
import logging
import math
import operator
import random
import re
import sys
import types
import weakref
from collections.abc import Callable
from types import ModuleType
from typing import Any, cast, NamedTuple, NoReturn, overload, TYPE_CHECKING, Union

import sympy

import torch
from torch import SymInt
from torch._custom_class_base import CustomClassBase
from torch._dispatch.python import enable_python_dispatcher
from torch._dynamo.graph_bytecode_inputs import (
    CURRENT_STREAM_INDEX,
    get_external_object_by_index,
    register_user_object,
)
from torch._dynamo.utils import (
    get_display_name_no_user_code,
    get_metrics_context,
    is_int_specialization_case,
    is_torch_sym,
    normalize_count_iter,
    set_feature_use,
)
from torch._functorch._aot_autograd.utils import is_async_collective_tensor_type
from torch._guards import TracingContext
from torch._higher_order_ops.flat_apply import flat_apply
from torch._higher_order_ops.torchbind import call_torchbind
from torch._library.opaque_object import (
    is_custom_class,
    is_opaque_constant_type,
    is_opaque_symbolic_type,
    should_hoist,
)
from torch._ops import HigherOrderOperator, OpOverload, OpOverloadPacket
from torch._subclasses.fake_tensor import (
    _non_traceable_tensor_types,
    CppFakeTensorMode,
    FakeTensor,
    FakeTensorMode,
    is_fake,
    is_fake_tensor,
    maybe_get_fake_mode,
    maybe_get_item_memo,
    unset_fake_temporarily,
    UnsupportedFakeTensorException,
)
from torch._subclasses.meta_utils import is_sparse_any, safe_grad
from torch.fx.experimental._backward_state import BackwardState
from torch.fx.experimental._dynamism import normalize_source_name
from torch.fx.experimental.dynamic_spec import IntVar, TensorSpec
from torch.fx.experimental.sym_node import _DynamicScalar, DynamicInt
from torch.fx.experimental.symbolic_shapes import (
    _constrain_range_for_size,
    _nested_int_aware_sort,
    _symbolic_context_from_shapes_spec,
    _wire_spec_slot,
    _wire_tensor_spec_dims,
    DimDynamic,
    RelaxedUnspecConstraint,
    StatefulSymbolicContext,
    SubclassSymbolicContext,
    SymbolicContext,
    SymIntSymbolicContext,
    TrackedFake,
)
from torch.fx.immutable_collections import immutable_dict, immutable_list
from torch.utils._ordered_set import OrderedSet
from torch.utils._python_dispatch import (
    is_traceable_wrapper_subclass,
    is_traceable_wrapper_subclass_type,
    TraceableWrapperSubclass,
)
from torch.utils._triton import (
    has_triton,
    has_triton_experimental_host_tma,
    has_triton_tensor_descriptor_host_tma,
)
from torch.utils.weak import TensorWeakRef

from .. import config, graph_break_hints, mutation_guard, replay_record, trace_rules
from ..device_interface import get_registered_device_interfaces
from ..exc import (
    InputRealizationFailure,
    InternalTorchDynamoError,
    raise_observed_exception,
    unimplemented,
    Unsupported,
)
from ..guards import GuardBuilder, install_guard, make_dupe_guard, strip_local_scope
from ..pgo import (
    auto_dynamic,
    auto_unset,
    FrameStateSizeEntry,
    InferStride,
    process_automatic_dynamic,
)
from ..side_effects import SideEffects
from ..source import (
    AttrProxySource,
    AttrSource,
    CallMethodItemSource,
    ChainedSource,
    ConstDictKeySource,
    ConvertIntSource,
    DictGetItemSource,
    DictSubclassGetItemSource,
    DynamicScalarSource,
    FloatTensorSource,
    FunctoolsPartialStateSource,
    get_local_source_name,
    GetItemSource,
    GlobalSource,
    GradSource,
    is_constant_source,
    is_from_attr_proxy_source,
    is_from_closure_source,
    is_from_global_source,
    is_from_local_source,
    is_from_nonlocal_source,
    is_from_optimizer_source,
    is_from_unspecialized_nn_module_source,
    is_from_unspecialized_param_buffer_source,
    ListGetItemSource,
    ListReverseIteratorBackingListSource,
    LocalSource,
    MappingProxyMappingSource,
    NonSerializableSetGetItemSource,
    NumpyTensorSource,
    OptimizerSource,
    RandomValueSource,
    SkipGuardSource,
    Source,
    SubclassAttrListSource,
    TupleIteratorGetItemSource,
    TypeDictSource,
    TypeMROSource,
    UnspecializedBuiltinNNModuleSource,
    UnspecializedNNModuleSource,
    UnwrapCollectiveTensorSource,
)
from ..utils import (
    _extract_tensor_dict,
    build_checkpoint_variable,
    build_invoke_subgraph_variable,
    bytecode_tracing_timed,
    clone_input,
    common_constant_types,
    dict_keys,
    enumerate_items_with_dict_position,
    fast_getattr_static,
    find_bound_builtin_method_descriptor,
    get_fake_value,
    get_locals_to_steal,
    get_static_address_type,
    get_type_dict_no_user_code,
    has_custom_metaclass_accessor,
    InvalidOrderedDict,
    is_frozen_dataclass,
    is_function,
    is_function_or_wrapper,
    is_invoke_subgraph,
    is_lru_cache_wrapped_function,
    is_namedtuple,
    is_parameter_freezing,
    is_pybind11_enum_member,
    is_torch_class,
    is_typing,
    is_utils_checkpoint,
    is_wrapper_or_member_descriptor,
    istype,
    iter_mro_static_attrs,
    list_reverseiterator,
    list_reverseiterator_backing_list,
    list_reverseiterator_len,
    namedtuple_fields,
    odict_values,
    proxy_args_kwargs,
    range_iterator,
    set_base_iter,
    set_example_value,
    tensor_always_has_static_shape,
    tuple_iterator,
    tuple_iterator_getitem,
    tuple_iterator_len,
    unwrap_with_attr_name_if_wrapper,
    wrap_fake_exception,
)
from ._shapes_spec_lookup import lookup_spec_from_dynamo_source
from .base import (
    AttributeMutationExisting,
    AttributeMutationNew,
    typestr,
    ValueAndAttributeMutationExisting,
    ValueMutationNew,
    VariableTracker,
    VariableTrackerMeta,
)
from .builtin import BuiltinVariable, FloatBuiltinVariable
from .constant import ConstantVariable, FakeIdVariable, FakeValueKind
from .ctx_manager import (
    AutocastModeVariable,
    CudagraphOverrideVariable,
    DynamoConfigPatchVariable,
    ErrorOnGraphBreakVariable,
    NullContextVariable,
    PreserveVersionContextVariable,
    RecordFunctionVariable,
)
from .deques import DequeVariable
from .descriptors import (
    BoundBuiltinMethodVariable,
    ClassMethodDescriptorVariable,
    GetSetDescriptorVariable,
    MemberDescriptorVariable,
    MethodDescriptorVariable,
    MethodWrapperVariable,
    PropertyVariable,
    WrapperDescriptorVariable,
)
from .dicts import (
    ConstDictVariable,
    DictKeysVariable,
    MappingProxyVariable,
    OrderedDictVariable,
)
from .distributed import WorldMetaClassVariable
from .exception import FrameSummaryVariable
from .functions import (
    CollectionsNamedTupleFunction,
    CollectiveFunctionRewriteVariable,
    CreateTMADescriptorExperimentalVariable,
    CreateTMADescriptorStableVariable,
    FunctionWrapperVariable,
    FunctoolsPartialVariable,
    LocalGeneratorFunctionVariable,
    LruCacheWrapperVariable,
    PolyfilledFunctionVariable,
    PyTreeGetNodeTypeFunctionVariable,
    SkipFunctionVariable,
    SysFunctionVariable,
    TritonKernelVariable,
    TritonSetAllocatorVariable,
    UserFunctionVariable,
    WrapperUserFunctionVariable,
)
from .higher_order_ops import (
    BaseHOPVariable,
    LocalMapWrappedHigherOrderVariable,
    TorchHigherOrderOperatorVariable,
)
from .iter import CountIteratorVariable, ItertoolsVariable
from .lazy import LazyConstantVariable, LazyVariableTracker
from .lists import (
    ByteArrayVariable,
    ListIteratorVariable,
    ListReverseIteratorVariable,
    ListVariable,
    sequence_cls_for,
    SliceVariable,
)
from .memory import CUDAMemPoolVariable
from .misc import (
    AutogradEngineVariable,
    AutogradFunctionContextVariable,
    AutogradFunctionVariable,
    ComptimeVariable,
    ConstantLikeVariable,
    DebuggingVariable,
    DelayGraphBreakVariable,
    GetAttrVariable,
    IgnoredFunctionVariable,
    LambdaVariable,
    LoggingLoggerVariable,
    NumpyDTypeVariable,
    NumpyVariable,
    PythonModuleVariable,
    RandomClassVariable,
    RandomVariable,
    SavedTensorBox,
    StringFormatVariable,
    TypingVariable,
    WeakRefVariable,
)
from .ranges import RangeVariable
from .tuples import SizeVariable, TupleIteratorVariable, TupleVariable


if sys.version_info >= (3, 15):
    from .misc import SentinelVariable

from .nn_module import (
    FSDPManagedNNModuleVariable,
    NNModuleVariable,
    UnspecializedBuiltinNNModuleVariable,
    UnspecializedNNModuleVariable,
)
from .optimizer import OptimizerVariable
from .script_object import CustomClassObjectVariable, CustomClassVariable
from .sdpa import SDPAParamsVariable
from .sets import (
    FrozensetVariable,
    OrderedSetClassVariable,
    OrderedSetVariable,
    SetVariable,
)
from .streams import EventVariable, StreamContextVariable, StreamVariable
from .tensor import (
    NumpyNdarrayVariable,
    supported_const_comparison_op_values,
    SymNodeVariable,
    TensorSpecializedProps,
    TensorSubclassVariable,
    TensorVariable,
    UnspecializedPythonVariable,
)
from .torch import (
    AllowInGraphKind,
    DispatchKeySetVariable,
    FuncTorchInterpreterVariable,
    TorchCtxManagerClassVariable,
    TorchInGraphFunctionVariable,
)
from .torch_function import (
    TensorWithTFOverrideVariable,
    torch_function_mode_stack_state_mgr,
    TorchFunctionModeVariable,
)
from .user_defined import (
    DefaultDictVariable,
    FrozenDataClassVariable,
    InspectVariable,
    IntWrapperVariable,
    is_generic_ctx_manager_cls,
    is_reconstructable_decorator_ctx_manager_clone,
    KeyedJaggedTensorVariable,
    ProtobufDescriptorMapVariable,
    SimpleNamespaceVariable,
    SourcelessGraphModuleVariable,
    UserDefinedClassVariable,
    UserDefinedConstantVariable,
    UserDefinedDefaultDictVariable,
    UserDefinedDequeVariable,
    UserDefinedDictVariable,
    UserDefinedExceptionClassVariable,
    UserDefinedFrozensetVariable,
    UserDefinedListVariable,
    UserDefinedObjectVariable,
    UserDefinedOrderedDictVariable,
    UserDefinedSetVariable,
    UserDefinedTupleVariable,
)


try:
    import numpy as np
except ModuleNotFoundError:
    np: ModuleType = None  # type: ignore[assignment]


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


log = logging.getLogger(__name__)
static_inputs_log = torch._logging.getArtifactLogger(
    __name__, "cudagraph_static_inputs"
)
symbolic_shape_log = logging.getLogger("torch.fx.experimental.symbolic_shapes")
from typing import TypeVar


# Placeholder for a VariableTracker to be used in proxy
# creation so that we don't type erase
VTTypeAlias = TypeVar("VTTypeAlias")
T = TypeVar("T")

DimList = list

_SCALAR_TENSOR_RECOMPILE_HINT = (
    " If tensor semantics are acceptable, pass a 0-d tensor; when using "
    "`dynamic_shapes`, give that input a matching `TensorSpec([])`."
)
_SOURCE_LIST_RECOMPILE_HINT = (
    ' Use canonical source names from `TORCH_LOGS="guards"` for source lists.'
)


def safe_has_grad(t: object) -> bool:
    with torch._logging.hide_warnings(torch._logging._internal.safe_grad_filter):
        return hasattr(t, "grad")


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


def _get_tensor_descriptor_class(
    factory: Any,
    tensor_descriptor_class: type[Any],
    tx: "InstructionTranslatorBase",
    source: Source,
) -> type[Any] | None:
    if not (is_function(factory) or isinstance(factory, types.MethodType)):
        return None
    if getattr(factory, "__name__", None) != "from_tensor":
        return None

    owner = getattr(factory, "__self__", None)
    if inspect.isclass(owner) and issubclass(owner, tensor_descriptor_class):
        return owner

    if isinstance(source, AttrSource) and source.member == "from_tensor":
        accessed_class = tx.output.resolve_source_value(source.base)
        if inspect.isclass(accessed_class) and issubclass(
            accessed_class, tensor_descriptor_class
        ):
            for candidate in accessed_class.__mro__:
                descriptor = candidate.__dict__.get("from_tensor")
                if (
                    isinstance(descriptor, staticmethod)
                    and descriptor.__func__ is factory
                ):
                    return candidate

    module = sys.modules.get(getattr(factory, "__module__", ""))
    if module is None:
        return None

    # A staticmethod alias does not retain its owner. Only recover it when the
    # defining module contains exactly one matching descriptor class.
    matches = set()
    for candidate in vars(module).values():
        if not inspect.isclass(candidate):
            continue
        try:
            is_descriptor_class = issubclass(candidate, tensor_descriptor_class)
        except TypeError:
            continue
        candidate_factory = candidate.__dict__.get("from_tensor")
        if isinstance(candidate_factory, (classmethod, staticmethod)):
            candidate_factory = candidate_factory.__func__
        if is_descriptor_class and candidate_factory is factory:
            matches.add(candidate)

    if len(matches) == 1:
        return matches.pop()
    # Ambiguous aliases may graph-break on the normal function path, but that
    # avoids guessing a class that would reconstruct the wrong descriptor.
    return None


class _missing:
    pass


@dataclasses.dataclass
class GraphArg:
    source: Source | None
    # TODO: storing a SymInt here but not a FakeTensor is a pretty strange
    # thing to do.  Probably should have example (which stores an int) and
    # fake_example
    _example: object
    # When True, this indicates that this GraphArg is a Python quantity (e.g.,
    # a float or int) which we pass to the FX graph as a Tensor.  This
    # controls how we codegen calls into the Dynamo graph: we will call
    # torch.as_tensor on the quantity before passing it in.
    #
    # Note that we typically do not pass dynamic integers as tensors, because
    # they will most frequently just be used for size computation.  But this
    # is a policy decision that we can change our mind on; in particular, when
    # an int comes from a random number generator (e.g., random.randint), we
    # DO pass it as a tensor.
    #
    # It's also worth noting that our current tracing rules for
    # pass_arg_as_tensor as subtly broken: we just pun the variable as a
    # 0d scalar Tensor and pray that the semantics are the same.  Which they
    # often are, but not necessarily.  ezyang(May 2024) plans to fix this
    # soon.
    pass_arg_as_tensor: bool
    fake_tensor: torch._subclasses.fake_tensor.FakeTensor | None
    # UnspecializedPythonVariable often masquerades as a tensor.
    # We MUST NOT generate shape guard code
    # that actually tries to access tensor properties on these values.
    # is_tensor lets us tell if this graph arg actually is a tensor
    # or not.
    is_tensor: bool = True
    # Sometimes, the Tensor we pass to example is freshly allocated (smh).
    # Then we cannot only keep a weak reference to it.  This lets you
    # stash a strong reference too.
    example_strong_ref: torch.Tensor | torch.SymInt | None = None

    def __setattr__(self, name: str, value: object) -> None:
        # Use object.__setattr__ to bypass Dynamo's STORE_ATTR interception.
        # This is needed because when PYTORCH_TEST_WITH_DYNAMO=1, even internal
        # GraphArg creation can be traced, and with replay_side_effects=False,
        # normal STORE_ATTR bytecode only records mutations without applying them.
        object.__setattr__(self, name, value)

    @property
    def example(self) -> torch.Tensor | torch.SymInt | BackwardState | None:
        if isinstance(self._example, TensorWeakRef):
            r = self._example()
            if r is None:
                raise AssertionError("TensorWeakRef expired unexpectedly")
            return r
        else:
            # The declared return type is known-incomplete: torch.ScriptObject
            # and list-of-tensor graphargs also reach here, and output_graph.py
            # reads them back (1827, 3424, 3441). Do not tighten `_example` to
            # this union without fixing those paths first.
            return cast("torch.SymInt | BackwardState | None", self._example)

    def __post_init__(self) -> None:
        if isinstance(self._example, torch.Tensor):
            self._example = TensorWeakRef(self._example)
            if not is_fake(self.fake_tensor):
                raise AssertionError("fake_tensor must be a FakeTensor")

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.source)

    def reconstruct_pycode(self, codegen) -> str:
        if self.source is None:
            raise AssertionError(
                "Expecting GraphArg to have source during python codegen."
            )
        return self.source.reconstruct_pycode(codegen)

    def erase(self) -> None:
        self._example = None
        self.example_strong_ref = None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GraphArg):
            return False
        if self.source is None:
            return other.source is None
        else:
            if other.source is None:
                return False
            return self.source.name == other.source.name


class BackwardStateGraphArg(GraphArg):
    def __init__(self) -> None:
        super().__init__(
            source=None,
            _example=BackwardState(),
            pass_arg_as_tensor=False,
            fake_tensor=None,
            is_tensor=False,
        )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if not codegen.tx.output.backward_state_var:
            raise AssertionError("backward_state_var must be set on output")
        codegen.add_push_null(
            lambda: codegen.load_import_from(BackwardState.__module__, "BackwardState")
        )
        codegen.call_function(0, False)
        codegen.dup_top()
        codegen.store(codegen.tx.output.backward_state_var)


# All class-based iterators in itertools
# NOTE: use id() because some objects are not hashable, it will raise error during lookup
ITERTOOLS_TYPE_IDS: frozenset[int] = frozenset(
    id(member)
    for name, member in vars(itertools).items()
    if not name.startswith("_") and inspect.isclass(member)
)
# Will be updated later in substitute_in_graph in torch/_dynamo/polyfills/itertools.py
ITERTOOLS_POLYFILLED_TYPE_IDS: set[int] = set()

# Capture fn pointer at import time
# This is to guard against trying to mark the iterated tensors
# as static in case user overrides fn ptr
og_module_named_buffers_fn_ptr = torch.nn.Module.named_buffers
og_module_named_parameters_fn_ptr = torch.nn.Module.named_parameters


def lookup_tracked_variable(
    tx: "InstructionTranslatorBase", value: object
) -> VariableTracker | None:
    """The VT side effects already track for `value`, if any. Every build of
    the same object must return it, or its pending mutations are missed."""
    if tx is None or value not in tx.output.side_effects:
        return None
    return tx.output.side_effects[value]


def _is_dim_dynamic_from_source_dynamism(
    source: Source, normalized_source_name: str, dim: int
) -> bool:
    if isinstance(source, ChainedSource):
        source = source.get_base()
    if not isinstance(source, LocalSource) or source.dynamism is None:
        return False

    source_dynamism = dict(source.dynamism)
    dim_dynamism = source_dynamism.get(normalized_source_name)
    return dim_dynamism is not None and dim < len(dim_dynamism) and dim_dynamism[dim]


def _dict_input_snapshot(value: dict[Any, Any]) -> list[tuple[int, Any, Any]]:
    try:
        return list(enumerate_items_with_dict_position(value))
    except InvalidOrderedDict:
        unimplemented(
            gb_type="OrderedDict storage differs from linked keys",
            context="OrderedDict input snapshot",
            explanation="Raw dict writes can leave storage entries without matching OrderedDict links; Dynamo cannot track their iteration order.",
            hints=[
                "Use OrderedDict methods instead of raw dict writes such as dict.__setitem__(mapping, key, value).",
                *graph_break_hints.FUNDAMENTAL,
            ],
            skip_frame=True,
            apply_to_code=False,
        )


def _safe_ordered_dict_key(key: object) -> bool:
    kind = type(key)
    if type(key) is tuple or type(key) is frozenset or type(key) is torch.Size:
        return all(_safe_ordered_dict_key(item) for item in key)
    if any(
        kind is t
        for t in (
            str,
            int,
            bool,
            bytes,
            float,
            complex,
            type(None),
            type,
            types.BuiltinMethodType,
            torch.dtype,
            torch.device,
        )
    ):
        return True
    return kind is torch.Tensor or (
        type(kind) is type
        and next(iter_mro_static_attrs(kind, "__hash__"), None) is object.__hash__
        and next(iter_mro_static_attrs(kind, "__eq__"), None) is object.__eq__
    )


def _dict_items_and_order(
    value: dict[Any, Any], source: Source
) -> tuple[list[tuple[int, Any, Any]], bool]:
    snapshot = _dict_input_snapshot(value)
    value_type: type[Any] = type(value)
    if not issubclass(value_type, collections.OrderedDict):
        return snapshot, False
    reordered = any(i != position for i, (position, _, _) in enumerate(snapshot))
    if not all(_safe_ordered_dict_key(key) for _, key, _ in snapshot):
        if reordered:
            # Rebuilding storage can change the order and number of key callbacks.
            # Leave the entire frame eager before any keys are wrapped or hashed.
            unimplemented(
                gb_type="Reordered OrderedDict input with callback-sensitive keys",
                context="OrderedDict input snapshot",
                explanation="Dynamo cannot restore an OrderedDict's storage order without potentially invoking user key hashing or equality.",
                hints=["Construct the OrderedDict inside the compiled function."],
                skip_frame=True,
                apply_to_code=False,
            )
        if not is_constant_source(source):
            install_guard(
                source.make_guard(GuardBuilder.ORDERED_DICT_ORDER_MATCH),
                recompile_hint=(
                    f"Dynamo captured the iteration order of "
                    f"`{strip_local_scope(source.name)}`. Changing "
                    "that order with `move_to_end()` or by adding/removing keys would "
                    "make the compiled graph read values in a different sequence."
                ),
            )
    return snapshot, reordered


def _build_dict_items(
    snapshot: list[tuple[int, Any, Any]],
    build_key_value: Callable[[int, object, object], tuple[T, VariableTracker]],
    *,
    reordered: bool,
) -> dict[T, VariableTracker]:
    if not reordered:
        return dict(build_key_value(i, key, item) for i, key, item in snapshot)
    entries = [
        (position, *build_key_value(position, key, item))
        for position, key, item in snapshot
    ]
    # Preserve both dict storage order and OrderedDict iteration order.
    items = collections.OrderedDict(
        (key, item) for _, key, item in sorted(entries, key=lambda entry: entry[0])
    )
    for _, key, _ in entries:
        items.move_to_end(key)
    return items


def _tensor_input_realization_failure(
    value: object, source: Source, member: str, guard: Callable[..., Any]
) -> InputRealizationFailure | None:
    if (
        type(value) is not torch.Tensor
        or type(source) not in (LocalSource, GetItemSource)
        or not is_from_local_source(source, only_allow_input=True)
    ):
        return None
    return InputRealizationFailure(
        source,
        value,
        (
            source.make_guard(GuardBuilder.TYPE_MATCH),
            AttrSource(source, member).make_guard(guard),
        ),
    )


# Cached because VariableBuilder needs these for every value it wraps, and
# creating the placeholder classes is slow.
@functools.cache
def _triton_runtime_objects(
    use_triton: bool, use_experimental_tma: bool, use_tensor_descriptor: bool
) -> tuple[Any, ...]:
    # Triton runtime types are shared across backends, including CPU.
    if use_triton:
        from triton.runtime.autotuner import Autotuner
        from triton.runtime.jit import JITFunction
    else:

        class JITFunction:
            pass

        class Autotuner:
            pass

    # default implementations, in case we don't have triton (or the wrong triton version)
    def create_1d_tma_descriptor() -> None:
        pass

    def create_2d_tma_descriptor() -> None:
        pass

    class TensorDescriptor:
        @staticmethod
        def from_tensor() -> None:
            pass

    def set_allocator() -> None:
        pass

    if use_experimental_tma:
        from triton.tools.experimental_descriptor import (
            create_1d_tma_descriptor,
            create_2d_tma_descriptor,
        )
    if use_tensor_descriptor:
        from triton.tools.tensor_descriptor import TensorDescriptor
    # The allocator hook is shared across Triton backends, including CPU.
    if use_triton:
        import triton as triton_mod

        if hasattr(triton_mod, "set_allocator"):
            set_allocator = triton_mod.set_allocator

    return (
        JITFunction,
        Autotuner,
        TensorDescriptor,
        create_1d_tma_descriptor,
        create_2d_tma_descriptor,
        set_allocator,
    )


class VariableBuilder:
    """Wrap a python value in a VariableTracker() instance"""

    @staticmethod
    def create_internal_user_function(
        value: types.FunctionType | torch.jit.ScriptFunction,  # type: ignore[type-arg]
        source: Source | None = None,
        **options: Any,
    ) -> UserFunctionVariable:
        """Wrap a caller-selected function without applying trace-rule overrides."""
        return UserFunctionVariable(value, source=source, **options)

    def wrap_polyfilled_function(
        self, value: Callable[..., Any]
    ) -> PolyfilledFunctionVariable:
        if not callable(value):
            raise AssertionError(f"Expected callable, got {type(value)}")
        if inspect.isclass(value):
            guard_type = GuardBuilder.CLASS_MATCH
            recompile_hint = (
                f"Dynamo traced `{strip_local_scope(self.source.name)}` as the polyfilled class "
                f"`{get_display_name_no_user_code(value)}`. A different class changes which "
                "replacement implementation the compiled graph uses."
            )
        elif inspect.ismodule(value):
            guard_type = GuardBuilder.MODULE_MATCH
            recompile_hint = (
                f"Dynamo traced `{strip_local_scope(self.source.name)}` as the polyfilled module "
                f"`{get_display_name_no_user_code(value)}`. A different module changes which functions "
                "or constants the compiled graph uses."
            )
        else:
            guard_type = GuardBuilder.ID_MATCH
            recompile_hint = (
                f"Dynamo traced `{strip_local_scope(self.source.name)}` as the polyfilled callable "
                f"`{get_display_name_no_user_code(value)}`. Replacing it changes which replacement "
                "implementation the compiled graph uses."
            )
        guards = self.install_guards(guard_type, recompile_hint=recompile_hint)
        if guards is None:
            raise AssertionError("install_guards returned None")
        return PolyfilledFunctionVariable(value, source=self.source, **guards)

    @staticmethod
    def create_internal_skip_function(
        value: Callable[..., Any], source: Source
    ) -> SkipFunctionVariable:
        """Wrap a compiler-generated function whose source is for reconstruction."""
        if not callable(value):
            raise AssertionError(f"Expected callable, got {type(value)}")
        return SkipFunctionVariable(value, source=source)

    @staticmethod
    def create_internal_nn_module(
        value: torch.nn.Module, module_key: str, **options: Any
    ) -> NNModuleVariable:
        """Wrap a module already registered under module_key."""
        if options.get("source") is None:
            raise AssertionError("Registered NNModuleVariable requires a source")
        return NNModuleVariable(type(value), module_key, value, **options)

    @staticmethod
    def create_internal_user_defined_object(
        value: object, source: Source | None = None
    ) -> UserDefinedObjectVariable:
        """Wrap a compiler-selected descriptor receiver without reclassification."""
        return UserDefinedObjectVariable(value, source=source)

    @staticmethod
    def create_internal_tensor_subclass(
        value: type[torch.Tensor], source: GlobalSource
    ) -> TensorSubclassVariable:
        """Wrap a compiler-installed tensor subclass global without reclassification."""
        if not isinstance(source, GlobalSource):
            raise AssertionError(f"Expected GlobalSource, got {type(source)}")
        if (
            not isinstance(value, type)
            or value is torch.Tensor
            or not issubclass(value, torch.Tensor)
        ):
            raise AssertionError(f"Expected tensor subclass, got {value}")
        return TensorSubclassVariable(value, source=source)

    @staticmethod
    def create_internal_base_hop(
        value: HigherOrderOperator,
        source: Source | None = None,
        **kwargs: Any,
    ) -> BaseHOPVariable:
        """Create the BaseHOP fallback selected by the HOP factory."""
        from torch._higher_order_ops import BaseHOP

        if not isinstance(value, BaseHOP):
            raise AssertionError(f"Expected BaseHOP, got {type(value)}")
        return BaseHOPVariable(value, source, **kwargs)

    @staticmethod
    def create_internal_method_descriptor(
        descriptor: types.MethodDescriptorType,
        owner: VariableTracker,
        source: Source | None = None,
    ) -> MethodDescriptorVariable:
        """Create a method descriptor with its already-built owner VT."""
        if not isinstance(descriptor, types.MethodDescriptorType):
            raise AssertionError(f"Expected method descriptor, got {type(descriptor)}")
        if not isinstance(owner, VariableTracker):
            raise AssertionError(f"Expected VariableTracker owner, got {type(owner)}")
        return MethodDescriptorVariable(descriptor, owner=owner, source=source)

    @staticmethod
    def create_internal_wrapper_descriptor(
        descriptor: types.WrapperDescriptorType,
        owner: VariableTracker,
        source: Source | None = None,
    ) -> WrapperDescriptorVariable:
        """Create a wrapper descriptor with its already-built owner VT."""
        if not isinstance(descriptor, types.WrapperDescriptorType):
            raise AssertionError(f"Expected wrapper descriptor, got {type(descriptor)}")
        if not isinstance(owner, VariableTracker):
            raise AssertionError(f"Expected VariableTracker owner, got {type(owner)}")
        return WrapperDescriptorVariable(descriptor, owner=owner, source=source)

    @staticmethod
    def create_internal_wrapper_user_function(
        wrapper_obj: Any,
        attr_to_trace: str,
        source: Source | None = None,
    ) -> WrapperUserFunctionVariable:
        """Create a wrapper function without applying trace-rule overrides."""
        if not (
            is_function_or_wrapper(wrapper_obj)
            or is_lru_cache_wrapped_function(wrapper_obj)
        ):
            raise AssertionError(
                f"Expected function or wrapper, got {type(wrapper_obj)}"
            )
        if is_lru_cache_wrapped_function(wrapper_obj):
            wrapper_cls = LruCacheWrapperVariable
        elif isinstance(wrapper_obj, types.FunctionType):
            wrapper_cls = FunctionWrapperVariable
        else:
            wrapper_cls = WrapperUserFunctionVariable
        return wrapper_cls(wrapper_obj, attr_to_trace, source=source)

    @staticmethod
    def create_internal_torch_function_mode_stack_entry(
        source: Source,
    ) -> TorchFunctionModeVariable:
        """Create the synthetic default-device mode-stack entry."""
        return TorchFunctionModeVariable(None, source=source)

    def __init__(
        self,
        tx: "InstructionTranslatorBase",
        source: Source,
        allow_lazy_constant: bool = True,
    ) -> None:
        if source is None:
            raise AssertionError(
                "Consider SourcelessBuilder for ephemeral objects, usually objects created locally."
            )
        if TracingContext.try_get() is None:
            raise AssertionError("Expected active TracingContext")
        super().__init__()
        self.tx = tx
        self.source = source
        self.name = source.name
        # allow_lazy_constant controls whether LazyConstantVariable can be returned
        # for int/float/bool/str. Set to False when called from LazyCache.realize()
        # to prevent double-wrapping (LazyVariableTracker containing LazyConstantVariable).
        self.allow_lazy_constant = allow_lazy_constant

    @bytecode_tracing_timed("variable_builder_call")
    def __call__(self, value: object) -> VariableTracker:
        self.tx.output.current_tracer.traced_sources.add(self.source)
        if (result := self._reuse_tracked_variable(value)) is not None:
            return result

        cached_vt = self.tx.output.variable_tracker_cache.get(self.source)
        if cached_vt:
            # If allow_lazy_constant=False but the cached VT is a lazy variable,
            # we need to rebuild to get a non-lazy version. This happens when
            # LazyConstantVariable.realize() calls VariableBuilder.
            if self.allow_lazy_constant or not isinstance(
                cached_vt, LazyVariableTracker
            ):
                return cached_vt

        vt = self._wrap(value)

        if vt.source is None:
            vt.source = self.source

        def _is_deduplicable_sym_variable(value: object, vt: VariableTracker) -> bool:
            # Constants like 0, 1, 2, etc. can be unspecialized as SymNodeVariables sometimes, but we
            # should NOT track them. If we use a single SymNodeVariable instance to track them
            # across multiple uses, then guards created for one usage will incorrectly apply to
            # all other usages of that constant, leading to unnecessary recompilations.
            return (
                is_torch_sym(value) or isinstance(value, _DynamicScalar)
            ) and isinstance(vt, SymNodeVariable)

        if (
            (
                self._can_lift_attrs_to_inputs(vt)
                or _is_deduplicable_sym_variable(value, vt)
            )
            and value not in self.tx.output.side_effects
            and not is_wrapper_or_member_descriptor(value)
        ):
            vt = self.tx.output.side_effects.track_object_existing(value, vt)

        # Skip caching for JVP_NESTING source because
        # JvpIncrementNestingCtxManagerVariable hides global JVP mutation from
        # Dynamo, resulting in stale value. We attempted a fix in
        # https://github.com/pytorch/pytorch/pull/174329 but it exposed other
        # issues.  This only affects cache hit rate, NOT correctness.
        if "JVP_NESTING" not in self.source.name:
            self.tx.output.variable_tracker_cache[self.source] = vt
        return vt

    def _reuse_tracked_variable(
        self,
        value: object,
    ) -> VariableTracker | None:
        result = lookup_tracked_variable(self.tx, value)
        if result is None:
            return None

        if self.source != result.source:
            dup_guard = make_dupe_guard(self.source, result.source)
            if dup_guard is not None:
                self.install_guards(
                    dup_guard,
                    recompile_hint=(
                        f"Dynamo saw {strip_local_scope(self.source.name)!r} and "
                        f"{(strip_local_scope(result.source.name) if result.source else 'another source')!r} "
                        "resolve to the same object and used one tracked value for both. It "
                        "guarded that those sources still resolve to the same object (`is`); "
                        "otherwise a cached graph could use one object where both were expected, "
                        "or replay a mutation on the wrong object."
                    ),
                )
            elif (
                is_from_attr_proxy_source(self.source)
                or isinstance(self.source, MappingProxyMappingSource)
                or (
                    result.source is not None
                    and (
                        is_from_attr_proxy_source(result.source)
                        or isinstance(result.source, MappingProxyMappingSource)
                    )
                )
            ):
                if result.source is None:
                    raise AssertionError("Tracked alias must have a source")
                # make_dupe_guard cannot relate local and global sources. Reusing
                # the tracker still requires both sources to resolve to the same
                # object (a base module, or the mapping behind a mappingproxy), so
                # pin each source to its compile-time object.
                install_guard(
                    self.source.make_guard(GuardBuilder.ID_MATCH),
                    result.source.make_guard(GuardBuilder.ID_MATCH),
                    recompile_hint=(
                        f"Dynamo reused one tracked value for "
                        f"{strip_local_scope(self.source.name)!r} and "
                        f"{strip_local_scope(result.source.name)!r} because both sources resolved to the same "
                        "object while tracing. Dynamo cannot relate a local and a global "
                        "source with one alias guard, so it pins each source to its "
                        "compile-time object with ID_MATCH. If possible, keep both source "
                        "expressions in the same scope (two locals or two globals) so "
                        "Dynamo can use one relational alias guard instead. Rebinding or "
                        "replacing either source with a different object forces a "
                        "recompile; otherwise the cached graph could read or mutate the "
                        "wrong object."
                    ),
                )

        if (
            isinstance(value, torch.nn.Module)
            and isinstance(result, UnspecializedNNModuleVariable)
            # WeakKeyDictionary internals are an implementation detail, not a
            # useful module path. Keep the existing source until a user-facing
            # source is observed.
            and not self.source.is_dict_key()
        ):
            # This means that two nn module instances with different sources
            # have the same id. NN modules are somewhat special objects,
            # because we have to track their nn_module_stack for ease of
            # use. But if we don't do anything, we will just return the
            # older variable tracker with the older nn_module_stack. So,
            # lets return the old variable tracker but update its
            # nn_module_stack
            result.set_nn_module_stack_source(self.source)
        return result

    def _can_lift_attrs_to_inputs(self, vt: VariableTracker) -> bool:
        return type(vt) in {
            TensorVariable,
            TensorWithTFOverrideVariable,
            UserDefinedObjectVariable,
            NumpyNdarrayVariable,
            CustomClassObjectVariable,
            UserFunctionVariable,
            SkipFunctionVariable,
            PolyfilledFunctionVariable,
        }

    def get_source(self) -> Source:
        return self.source

    def install_guards(
        self,
        *guards: Callable[..., Any],
        recompile_hint: str | None = None,
    ) -> dict[str, Any] | None:
        source = self.get_source()
        try:
            tmp = [source.make_guard(guard) for guard in guards]
        except NotImplementedError:
            return None
        install_guard(*tmp, skip=1, recompile_hint=recompile_hint)
        return {}

    @classmethod
    def _type_dispatch(cls) -> dict[object, Callable[..., Any]]:
        return cls._type_dispatch_impl(config.trace_numpy)

    @classmethod
    @functools.cache
    def _type_dispatch_impl(cls, trace_numpy: bool) -> dict[object, Callable[..., Any]]:
        # NB: Careful not to close over self to avoid ref cycle from lru_cache
        entries = [
            (
                (
                    torch.Tensor,
                    torch.nn.Parameter,
                    torch._subclasses.FakeTensor,
                    torch._subclasses.functional_tensor.FunctionalTensor,
                ),
                cls.wrap_tensor,
            ),
            (
                (tuple, list, odict_values, collections.deque, torch.Size),
                cls.wrap_listlike,
            ),
            (bytearray, cls.wrap_bytearray),
            (itertools.count, cls.wrap_itertools_count),
            (tuple_iterator, cls.wrap_tuple_iterator),
            (list_reverseiterator, cls.wrap_list_reverseiterator),
            (range_iterator, cls.wrap_range_iterator),
            ((slice, range), cls.wrap_slice_range),
            (tuple(common_constant_types), cls.wrap_literal),
            ((re.Pattern, re.Match), cls.wrap_regex_pattern),
            (weakref.ReferenceType, cls.wrap_weakref),
            (torch.utils.hooks.RemovableHandle, cls.wrap_removable_handle),
            (torch.jit.ScriptFunction, cls.wrap_jit_function),
            (types.MappingProxyType, cls.wrap_mapping_proxy),
        ]

        if trace_numpy and np:
            # pyrefly: ignore [bad-argument-type]
            entries.append((np.ndarray, cls.wrap_numpy_ndarray))

        # pyrefly: ignore [implicit-any]
        result = {}
        for ts, fn in entries:
            for t in ts if isinstance(ts, tuple) else (ts,):
                if t in result:
                    raise AssertionError(f"Duplicate type dispatch entry for {t}")
                result[t] = fn

        return result

    def wrap_regex_pattern(
        self, value: re.Pattern[Any] | re.Match[Any]
    ) -> ConstantLikeVariable:
        # TODO(jansel): something like a REPR_MATCH might be more robust here
        self.install_guards(
            GuardBuilder.ID_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(self.source.name)}` as the exact regex object "
                f"`{get_display_name_no_user_code(value)}`. Replacing it with another regex changes which text "
                "the compiled code matches. Keep the same regex object across "
                "calls."
            ),
        )
        return ConstantLikeVariable(value)

    def wrap_weakref(self, value: weakref.ReferenceType[Any]) -> WeakRefVariable:
        self.install_guards(
            GuardBuilder.TYPE_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(self.source.name)}` as a "
                f"`{get_display_name_no_user_code(value)}`. Passing a different weak-reference "
                "type changes how the referenced object is resolved. Keep the "
                "same weak-reference type across calls."
            ),
        )
        return WeakRefVariable.build(self.tx, value, source=self.source)

    def wrap_removable_handle(
        self, value: torch.utils.hooks.RemovableHandle
    ) -> NoReturn:
        # This means that the removable handle was created in some other frame.
        # Our current infra requires the hook to be registered and removed in
        # the same frame. So graph break.
        # Related test - PYTORCH_TEST_WITH_DYNAMO=1 python test/test_autograd.py -k TestAutograd.test_hooks
        unimplemented(
            gb_type="Attempted to represent unregistered RemovableHandle",
            context="",
            explanation="Dynamo attempted to build a representation of a torch.utils.hooks.RemovableHandle, "
            "which is not supported. This happens because the RemovableHandle was created in another frame.",
            hints=[],
        )

    def wrap_jit_function(self, value: Any) -> WrapperUserFunctionVariable:
        if not hasattr(value, "_torchdynamo_inline"):
            unimplemented(
                gb_type="wrap_jit_function: missing _torchdynamo_inline",
                context=f"type: {type(value).__name__}",
                explanation="Dynamo expected a JIT function with a _torchdynamo_inline attribute, "
                "but the object does not have one.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        self.install_guards(
            GuardBuilder.TYPE_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(self.source.name)}` as a "
                f"`{get_display_name_no_user_code(value)}`. Passing a different JIT-wrapper type "
                "changes how the wrapped function is invoked. Keep the same "
                "wrapper type across calls."
            ),
        )
        return WrapperUserFunctionVariable(
            value,
            "_torchdynamo_inline",
            source=self.source,
            mutation_type=AttributeMutationExisting(),
        )

    def wrap_mapping_proxy(self, value: Any) -> VariableTracker:
        self.install_guards(
            GuardBuilder.TYPE_MATCH,
            recompile_hint=(
                f"Dynamo traced {strip_local_scope(self.source.name)!r} as a `mappingproxy` and "
                "specialized its read-only mapping behavior. Replacing it with a "
                "different type forces a recompile."
            ),
        )
        # This might be suboptimal compared to dict guards. But mappingproxy is
        # not very common, so its ok to guard on all keys.
        self.install_guards(
            GuardBuilder.MAPPING_KEYS_CHECK,
            recompile_hint=(
                f"Dynamo snapshots every MappingProxyType key and its order in "
                f"{strip_local_scope(self.source.name)!r}. This full-key guard may be "
                "overconservative "
                "when the compiled code uses only some keys. Adding, removing, or "
                "reordering any key forces a recompile. If this is too restrictive "
                "for a real workload, please open a PyTorch issue."
            ),
        )
        all_const = all(ConstantVariable.is_literal(k) for k in value)

        if not all_const:
            unimplemented(
                gb_type="non-const keys in mappingproxy",
                context=f"non-const keys: {[k for k in value.keys() if not ConstantVariable.is_literal(k)]}",  # noqa: SIM118
                explanation="Dynamo expects mappingproxy keys to be constants.",
                hints=[
                    "Ensure your mappingproxy keys are constants (e.g. int, float, strings)",
                ],
            )

        mapping = gc.get_referents(value)[0]
        mapping_vt = VariableBuilder(self.tx, MappingProxyMappingSource(self.source))(
            mapping
        )
        result = MappingProxyVariable(mapping_vt, source=self.source)
        return self.tx.output.side_effects.track_mutable(value, result)

    @classmethod
    @functools.cache
    def _id_dispatch(
        cls,
    ) -> dict[int, Callable[["VariableBuilder", Any], VariableTracker]]:
        from ..comptime import comptime

        entries = [
            (comptime, lambda self, value: ComptimeVariable()),
            (
                dataclasses.fields,
                lambda self, value: LambdaVariable(
                    _dataclasses_fields_lambda,
                    source=self.source,
                    **self.install_guards(
                        GuardBuilder.CLOSURE_MATCH,
                        recompile_hint=(
                            f"Dynamo traced `{strip_local_scope(self.source.name)}` as "
                            "`dataclasses.fields`. Replacing it with another "
                            "function changes which fields the compiled graph "
                            "reads."
                        ),
                    ),
                ),
            ),
        ]

        # pyrefly: ignore [implicit-any]
        result = {}
        for ts, fn in entries:
            for t in ts if isinstance(ts, (tuple, list)) else (ts,):
                if t in result:
                    raise AssertionError(f"Duplicate id dispatch entry for {t}")
                result[id(t)] = fn

        return result

    def _wrap(self, value: object) -> VariableTracker:
        # import here to avoid circular dependencies
        from ..decorators import (
            CudagraphOverrideContextManager,
            DynamoConfigPatchProxy,
            ErrorOnGraphBreakDecoratorContextManager,
        )

        (
            JITFunction,
            Autotuner,
            TensorDescriptor,
            create_1d_tma_descriptor,
            create_2d_tma_descriptor,
            set_allocator,
        ) = _triton_runtime_objects(
            has_triton(include_cpu=True),
            has_triton_experimental_host_tma(),
            has_triton_tensor_descriptor_host_tma(),
        )

        # Handle exact type() match
        type_dispatch = self._type_dispatch().get(type(value))
        if type_dispatch is not None:
            return type_dispatch(self, value)

        # Handle exact id() match
        id_dispatch = self._id_dispatch().get(id(value))
        if id_dispatch is not None:
            return id_dispatch(self, value)

        # Everything else (NB: order matters!)
        if (
            isinstance(value, torch.Tensor)
            and type(value) not in _non_traceable_tensor_types()
            and type(value) not in config.nontraceable_tensor_subclasses
        ):
            if (
                type(value).__torch_dispatch__ is torch.Tensor.__torch_dispatch__
                or is_traceable_wrapper_subclass(value)
            ):
                return self.wrap_tensor(value)

        if isinstance(value, torch.profiler.record_function):
            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the profiler record "
                    f"object `{get_display_name_no_user_code(value)}`. Replacing it with a different record "
                    "object changes profiling scope and metadata. Keep the same "
                    "record object across calls."
                ),
            )
            return RecordFunctionVariable(value)
        if is_namedtuple(value):
            self.install_guards(
                GuardBuilder.SEQUENCE_LENGTH,
                recompile_hint=(
                    f"Dynamo unrolled {strip_local_scope(self.source.name)!r} as the exact "
                    "namedtuple "
                    f"type/layout. Passing a different "
                    "namedtuple class or a different-length sequence forces a "
                    "recompile."
                ),
            )
            output: list[VariableTracker] = [
                LazyVariableTracker.create(
                    getattr(value, name),
                    source=AttrSource(self.source, name),
                    tx=self.tx,
                )
                for name in namedtuple_fields(type(value))
            ]

            result = UserDefinedTupleVariable.get_vt_cls(type(value))(
                value,
                source=self.source,
                items=output,
            )
            return self.tx.output.side_effects.track_object_existing(value, result)
        elif istype(value, (dict, collections.defaultdict, collections.OrderedDict)):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo compiled this call for "
                    f"`{strip_local_scope(self.source.name)}` as a "
                    f"`{get_display_name_no_user_code(value)}`. Passing "
                    "a different mapping type would change lookup and mutation behavior."
                ),
            )
            snapshot, reordered = _dict_items_and_order(value, self.get_source())
            all_const = all(ConstantVariable.is_literal(k) for _, k, _ in snapshot)

            # For all_const, we don't have to guard on anything yet. We guard on
            # keys lazily by adding a dict_getitem entry for each accessed key.
            # For cases where we need to guard on all keys, we lazily put guards
            # during the dict call_method (check dicts.py)
            if not all_const:
                # Guard on the key order
                # This is not ideal, i.e., there is no need to guard on the key
                # order. But we guard on the key order because of the complexity
                #
                # 1) For non-constant objects, we can't save the key in the
                # guard context because it can be memory heavy. We can add
                # weakrefs but this complicates the accesses.
                #
                # 2) For non-constant objects, we also have to guard on the keys
                # (like TENSOR_MATCH on tensor). We might also have guards on
                # the attributes of the keys (like tensor.grad). To make this
                # work in tree structure is complicated.
                #
                # So, instead we guard on the key order. While guarding on key
                # order, we just save the indices and use it to access keys and
                # values. Indices are cheap to save.
                self.tx.output.guard_on_key_order.add(self.source)

            # We need all the keys to be hashable. We do this within the
            # HashableTracker class in hashable.py
            def build_key_value(
                i: int, k: object, v: object
            ) -> tuple[VariableTracker, VariableTracker]:
                base = self.get_source()
                if all_const:
                    key = ConstantVariable.create(k)
                    source_key = k
                else:
                    source_key = ConstDictKeySource(base, i)
                    key = LazyVariableTracker.create(k, source_key, tx=self.tx)
                source_value = DictGetItemSource(base, source_key)
                res_value = LazyVariableTracker.create(v, source_value, tx=self.tx)

                return key, res_value

            result = _build_dict_items(snapshot, build_key_value, reordered=reordered)

            if istype(value, collections.defaultdict):
                factory_source = AttrSource(self.source, "default_factory")
                result = DefaultDictVariable(
                    result,  # type: ignore[arg-type]
                    default_factory=VariableBuilder(self.tx, factory_source)(
                        value.default_factory
                    ),
                    source=self.source,
                )
                return self.tx.output.side_effects.track_object_existing(
                    value, result, mutation_type_cls=ValueAndAttributeMutationExisting
                )
            elif istype(value, collections.OrderedDict):
                result = OrderedDictVariable(
                    result,  # type: ignore[arg-type]
                    source=self.source,
                )
            else:
                # A lazy VT for a globals dict realized after a delete in the
                # trace hands out a stale model.
                self.tx.output.check_deleted_global_access(value, None)
                result = ConstDictVariable(
                    result,  # type: ignore[arg-type]
                    source=self.source,
                )

            return self.tx.output.side_effects.track_mutable(value, result)
        elif isinstance(value, torch.nn.Module):
            return self.wrap_module(value)
        elif ConstantVariable.is_literal(value):  # non-atomic literals
            return self.wrap_literal(value)
        elif isinstance(value, torch.overrides.TorchFunctionMode):
            var = TorchFunctionModeVariable(value, source=self.source)
            self.tx.output.side_effects.track_object_existing(value, var)
            return var
        elif istype(value, (set, OrderedSet)):
            if any(isinstance(x, torch.Tensor) for x in value):
                unimplemented(
                    gb_type="Attempted to wrap a set with tensors",
                    context="Python set containing torch.Tensor elements",
                    explanation=(
                        "Dynamo cannot trace sets of tensors. To get a stable ordering, "
                        "Dynamo needs to convert the set into a list and the order might not be "
                        "stable if the set contains tensors."
                    ),
                    hints=[
                        "Use a dictionary where the keys are tensors.",
                        *graph_break_hints.SUPPORTABLE,
                    ],
                )

            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo treats `{strip_local_scope(self.source.name)}` as a "
                    f"`{get_display_name_no_user_code(value)}`. "
                    "Passing a different set type would change how items are ordered "
                    "and looked up."
                ),
            )
            self.install_guards(
                GuardBuilder.SEQUENCE_LENGTH,
                recompile_hint=(
                    f"Dynamo captured `{strip_local_scope(self.source.name)}` with its item layout. A "
                    "different number of items would map positions to different values."
                ),
            )
            set_var_cls = SetVariable

            if istype(value, OrderedSet):
                # Guard on the internal dict of OrderedSet
                internal_dict_source = AttrSource(self.source, "_dict")
                install_guard(
                    internal_dict_source.make_guard(GuardBuilder.DICT_KEYS_MATCH),
                    recompile_hint=(
                        f"Dynamo captured the internal key order of "
                        f"`{strip_local_scope(self.source.name)}`. "
                        "Adding, removing, or reordering keys would change which items "
                        "the compiled code sees."
                    ),
                )
                self.tx.output.guard_on_key_order.add(internal_dict_source)
                set_var_cls = OrderedSetVariable

            # The list gives a ordering for the set items. The ordering is based
            # on the Python hash and it is not related to object ordering inside
            # the set object. The order being incorrect at runtime will lead to
            # a recompilation.
            L = list(value) if istype(value, OrderedSet) else list(set_base_iter(value))
            items = [
                LazyVariableTracker.create(
                    v,
                    source=NonSerializableSetGetItemSource(self.source, i),
                    tx=self.tx,
                )
                for i, v in enumerate(L)
            ]
            result = set_var_cls(items, source=self.source)
            # Value mutation, like the literal-set path through wrap_literal:
            # track_object_existing would give AttributeMutationExisting, which
            # SideEffects.mutation never flags, so add/discard/|= on a
            # passed-in set or OrderedSet would silently not reach the caller.
            return self.tx.output.side_effects.track_mutable(value, result)
        elif istype(value, frozenset) and all(
            (
                # For DBR quantization, we could get a frozenset of torch funcs.
                (type(x) is types.BuiltinMethodType and x.__module__ == "torch")
                or
                # Another commonly used frozenset of types.
                x in torch.utils._pytree.BUILTIN_TYPES
                or
                # For activation checkpointing, we could get a frozenset of torch ops.
                isinstance(x, (OpOverload, OpOverloadPacket))
            )
            for x in value
        ):
            # For the limited cases of frozenset here, we know the items won't
            # change across runs, so we can safely create sourceless VTs for
            # them and guard on the frozenset contents via EQUALS_MATCH.
            # TODO support source for sets and remove the special logics here.
            items = [SourcelessBuilder.create(self.tx, v) for v in value]
            self.install_guards(
                GuardBuilder.EQUALS_MATCH,
                recompile_hint=(
                    f"Dynamo captured the exact contents of the frozenset "
                    f"`{strip_local_scope(self.source.name)}` used by the traced operation. Replacing it "
                    "with a different frozenset would change which builtins or ops "
                    "the compiled graph uses."
                ),
            )
            return FrozensetVariable(items, source=self.source)
        elif isinstance(
            value,
            (enum.Enum, torch.DispatchKey, torch._C._functorch.TransformType),
        ) or is_pybind11_enum_member(value):
            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the enum-like value "
                    f"`{get_display_name_no_user_code(value)}`. Replacing it with another member changes the "
                    "branch or value the compiled code uses. Keep the same "
                    "member across calls."
                ),
            )
            # __call__ registers this object with SideEffects after _wrap returns,
            # so sourced enum members support attribute mutation.
            return UserDefinedObjectVariable(value, source=self.source)
        elif DebuggingVariable.is_reorderable_logging_function(value):
            # Put this above builtin_callable so that print() can be handled
            # along with other builtin debugging functions
            self.install_guards(
                GuardBuilder.BUILTIN_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the builtin "
                    f"`{get_display_name_no_user_code(value)}`. Using a different builtin changes the traced "
                    "operation or output."
                ),
            )
            return DebuggingVariable.create_reorderable(value, self.source)
        elif callable(value) and any(
            value is fn for fn in torch._dynamo.config.ignore_logging_functions
        ):
            # Treat ignored functions as full no-ops
            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the ignored "
                    f"function `{get_display_name_no_user_code(value)}`. Replacing it changes which function "
                    "Dynamo skips during tracing."
                ),
            )
            return IgnoredFunctionVariable(value, source=self.source)
        elif isinstance(value, logging.Logger):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as a `logging.Logger`. "
                    "Passing a different logger type changes how log records "
                    "are produced and handled. Keep the same logger type "
                    "across calls."
                ),
            )
            return LoggingLoggerVariable(value, source=self.source)
        elif is_utils_checkpoint(value):
            return build_checkpoint_variable(source=self.source)
        elif is_invoke_subgraph(value):
            return build_invoke_subgraph_variable(source=self.source)
        elif LocalMapWrappedHigherOrderVariable.should_wrap_in_hop(value):
            return LocalMapWrappedHigherOrderVariable.build(source=self.source)
        elif isinstance(value, functools.partial):
            func_src = AttrSource(self.get_source(), "func")
            func_obj = VariableBuilder(self.tx, func_src)(value.func)

            args = []
            args_source = AttrSource(self.get_source(), "args")
            for i, arg in enumerate(value.args):
                args.append(
                    VariableBuilder(self.tx, GetItemSource(args_source, i))(arg)
                )

            keywords: dict[str, VariableTracker] = {}
            keywords_source = AttrSource(self.get_source(), "keywords")
            for k, v in value.keywords.items():
                if not ConstantVariable.is_literal(k):
                    unimplemented(
                        gb_type="functools.partial() with non-literal keyword",
                        context=f"non-literal keyword: {k}",
                        explanation="functools.partial() expects literal/string keywords",
                        hints=[*graph_break_hints.USER_ERROR],
                    )
                keywords[k] = VariableBuilder(
                    self.tx, DictGetItemSource(keywords_source, k)
                )(v)

            install_guard(
                self.get_source().make_guard(GuardBuilder.TYPE_MATCH),
                keywords_source.make_guard(GuardBuilder.DICT_KEYS_MATCH),
                args_source.make_guard(GuardBuilder.SEQUENCE_LENGTH),
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as "
                    "`functools.partial` with "
                    "its positional arguments and keyword keys "
                    f"`{list(value.keywords)}`. Changing the partial's type, "
                    "argument count, or keyword set changes how the compiled "
                    "call is constructed."
                ),
            )
            # Preserve cache_hash for SAC context_fn caching
            original_cache_hash = getattr(value, "cache_hash", None)
            # CPython's partial_new unwraps value in partial(value, ...) only if
            # value's instance dict was never created. Subclasses qualify too,
            # before 3.13 only if they keep partial's __call__. Reading
            # value.__dict__ would create the dict, so read the state from
            # partial's own __reduce__, whose dict slot is None while it is
            # unset. CPython merges the native fields, so subclasses that
            # override func, args or keywords are not flattened.
            flattenable = False
            dict_state_source = None
            native_fields = None
            value_type = type(value)
            if all(
                getattr(value_type, name) is getattr(functools.partial, name)
                for name in ("func", "args", "keywords")
            ) and (
                sys.version_info >= (3, 13)
                or value_type.__call__ is functools.partial.__call__
            ):
                state = functools.partial.__reduce__(value)[2]
                state_source = FunctoolsPartialStateSource(self.get_source())
                flattenable = state[3] is None
                dict_state_source = GetItemSource(state_source, 3)
                native_keywords = VariableBuilder(
                    self.tx, GetItemSource(state_source, 2)
                )(state[2])
                if not isinstance(native_keywords, ConstDictVariable):
                    raise AssertionError("Expected dict for partial's native keywords")
                native_fields = (
                    VariableBuilder(self.tx, GetItemSource(state_source, 0))(state[0]),
                    VariableBuilder(self.tx, GetItemSource(state_source, 1))(
                        state[1]
                    ).unpack_var_sequence(self.tx),
                    native_keywords.keys_as_python_constant(),
                )
            return FunctoolsPartialVariable(
                func_obj,
                args,
                keywords,
                original_cache_hash=original_cache_hash,
                flattenable=flattenable,
                dict_state_source=dict_state_source,
                native_fields=native_fields,
            )
        elif is_typing(value):
            # typing.List, typing.Mapping, etc.
            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the typing form "
                    f"`{get_display_name_no_user_code(value)}`. Replacing it with another typing form "
                    "changes runtime type checks and annotations. Keep the "
                    "same typing object across calls."
                ),
            )
            return TypingVariable(
                value,
                source=self.source,
            )
        elif np is not None and isinstance(value, np.generic):
            # numpy array scalars: convert to 0D arrays
            return self.wrap_numpy_ndarray(np.asarray(value))
        elif trace_rules.is_numpy(value):
            if not np:
                raise AssertionError("numpy must be available for numpy tracing")
            if istype(value, types.MethodType):
                # Don't guard on cython functions as they don't change ids
                if inspect.isfunction(value.__func__):
                    install_guard(
                        AttrSource(self.source, "__func__").make_guard(
                            GuardBuilder.CLOSURE_MATCH
                        ),
                        recompile_hint=(
                            f"Dynamo traced `{strip_local_scope(self.source.name)}` as the NumPy "
                            f"method `{get_display_name_no_user_code(value)}`. Rebinding it to another NumPy "
                            "operation changes the compiled graph."
                        ),
                    )
            elif inspect.isclass(value):
                self.install_guards(
                    GuardBuilder.CLASS_MATCH,
                    recompile_hint=(
                        f"Dynamo traced `{strip_local_scope(self.source.name)}` as the exact NumPy "
                        f"class `{get_display_name_no_user_code(value)}`. Using a different class "
                        "changes the operation or dtype behavior."
                    ),
                )
            elif inspect.isfunction(value):
                self.install_guards(
                    GuardBuilder.CLOSURE_MATCH,
                    recompile_hint=(
                        f"Dynamo traced `{strip_local_scope(self.source.name)}` as the NumPy "
                        f"function `{get_display_name_no_user_code(value)}`. Replacing it with a "
                        "different function changes which operation the "
                        "compiled graph runs."
                    ),
                )
            elif callable(value):
                self.install_guards(
                    GuardBuilder.ID_MATCH,
                    recompile_hint=(
                        f"Dynamo traced `{strip_local_scope(self.source.name)}` as the NumPy "
                        f"callable `{get_display_name_no_user_code(value)}`. Replacing it with a different "
                        "callable changes which operation the compiled graph "
                        "runs."
                    ),
                )
            else:
                self.install_guards(
                    GuardBuilder.TYPE_MATCH,
                    recompile_hint=(
                        f"Dynamo traced `{strip_local_scope(self.source.name)}` as a "
                        f"`{get_display_name_no_user_code(value)}`. Passing a different NumPy "
                        "type changes how the value is interpreted."
                    ),
                )
            return NumpyVariable(value, source=self.source)
        elif trace_rules.is_numpy_dtype(value):
            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the NumPy dtype "
                    f"`{get_display_name_no_user_code(value)}`. Passing a different dtype changes the traced "
                    "operation and result."
                ),
            )
            return NumpyDTypeVariable(value, source=self.source)
        elif trace_rules.is_numpy_type_info(value):
            if isinstance(value, np.iinfo):
                self.install_guards(
                    GuardBuilder.TYPE_MATCH,
                    recompile_hint=(
                        f"Dynamo traced `{strip_local_scope(self.source.name)}` as a NumPy "
                        f"`{get_display_name_no_user_code(value)}`. Passing a different "
                        "type-info object changes how NumPy type metadata are read."
                    ),
                )
                dt_source = AttrSource(self.source, "dtype")
                install_guard(
                    dt_source.make_guard(GuardBuilder.ID_MATCH),
                    recompile_hint=(
                        f"Dynamo traced the dtype of `{strip_local_scope(self.source.name)}` as "
                        f"`{get_display_name_no_user_code(value.dtype)}`. A different dtype changes the "
                        "type metadata used by the compiled graph."
                    ),
                )
            else:
                self.install_guards(
                    GuardBuilder.ID_MATCH,
                    recompile_hint=(
                        f"Dynamo traced `{strip_local_scope(self.source.name)}` as the NumPy "
                        f"type-info object `{get_display_name_no_user_code(value)}`. Replacing "
                        "it changes the metadata and limits available to the "
                        "compiled graph."
                    ),
                )
            return ConstantLikeVariable(value, source=self.source)
        # NB: These can't be put in type_dispatch, they have to run later
        elif CollectiveFunctionRewriteVariable.can_rewrite(value):
            self.install_guards(
                GuardBuilder.CLOSURE_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the collective "
                    f"function `{get_display_name_no_user_code(value)}`. Replacing it changes the rewritten "
                    "collective operation."
                ),
            )
            return CollectiveFunctionRewriteVariable.create(
                self.tx,
                value,
                source=self.source,
            )
        elif istype(value, torch.autograd.function.FunctionMeta):
            self.install_guards(
                GuardBuilder.CLASS_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the exact "
                    f"autograd.Function class `{get_display_name_no_user_code(value)}`. A different "
                    "class changes forward/backward behavior."
                ),
            )
            return AutogradFunctionVariable(
                value,
                source=self.source,
            )
        elif isinstance(value, torch.autograd.function.FunctionCtx):
            actual_saved_tensors = None
            try:
                # type: ignore[attr-defined]
                actual_saved_tensors = value.saved_tensors
            except RuntimeError:
                pass

            saved_tensors = []
            guards = [self.source.make_guard(GuardBuilder.TYPE_MATCH)]
            if isinstance(actual_saved_tensors, tuple):
                saved_tensors_source = AttrSource(self.source, "saved_tensors")
                guards.append(
                    saved_tensors_source.make_guard(GuardBuilder.SEQUENCE_LENGTH)
                )
                for i, v in enumerate(actual_saved_tensors):
                    saved_tensors.append(
                        VariableBuilder(
                            self.tx, GetItemSource(saved_tensors_source, i)
                        )(v)
                    )
            install_guard(*guards)

            return self.tx.output.side_effects.track_object_existing(
                value,
                AutogradFunctionContextVariable(
                    value,
                    source=self.source,
                    saved_tensors=SavedTensorBox(saved_tensors),
                ),
            )
        elif (
            isinstance(value, types.MethodType)
            and istype(
                getattr(value, "__self__", None), torch.autograd.function.FunctionMeta
            )
            and getattr(value, "__name__", "") == "apply"
            and value == getattr(value.__self__, "apply", None)
        ):
            # handle aliased autograd function `apply` calls
            install_guard(
                AttrSource(self.get_source(), "__func__").make_guard(
                    GuardBuilder.CLOSURE_MATCH
                ),
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the autograd "
                    f"`apply` method `{get_display_name_no_user_code(value)}`. Rebinding it to another "
                    "autograd function changes forward/backward behavior."
                ),
            )
            return GetAttrVariable(
                AutogradFunctionVariable(
                    value.__self__,
                    source=AttrSource(self.source, member="__self__"),
                ),
                "apply",
                py_type=type(value),
            )
        elif (
            isinstance(value, types.MethodType)
            and getattr(value, "__name__", None) in ("shuffle", "sample", "seed")
            and isinstance(value.__self__, random.Random)
            and RandomVariable.is_supported_random_obj(value.__self__)
        ):
            # Module-level random.shuffle/random.sample/random.seed are methods
            # bound to the module-global random.Random instance. The
            # scalar-returning helpers (random.random/randint/randrange/uniform)
            # already have a dedicated RandomValueSource path in
            # UserDefinedObjectVariable; these return sequences or mutate the RNG
            # state instead, so route them through RandomVariable to model the
            # RNG state rather than skipping into the random module.
            random_self = value.__self__
            obj_source = self.source and AttrSource(self.source, "__self__")
            obj_vt = VariableTracker.build(self.tx, random_self, obj_source)
            return GetAttrVariable(obj_vt, value.__name__, py_type=type(value))
        elif (
            isinstance(value, types.BuiltinMethodType)
            and isinstance(value.__self__, random.Random)
            and RandomVariable.is_supported_random_obj(value.__self__)
            and value in UserDefinedObjectVariable._supported_random_functions()
        ):
            # Module-level random.random is a C builtin method bound to the
            # module-global random.Random instance (unlike randint/randrange/
            # uniform, which are Python-level methods). Route it through
            # UserDefinedObjectVariable so its call_random_fn / RandomValueSource
            # path models the RNG value instead of skipping into the C builtin.
            self.install_guards(
                GuardBuilder.FUNCTION_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the random method "
                    f"`{get_display_name_no_user_code(value)}`. Replacing it changes random-number "
                    "generation."
                ),
            )
            return UserDefinedObjectVariable(value, source=self.source)
        elif isinstance(value, torch._C._ImperativeEngine):
            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the autograd engine "
                    f"object `{get_display_name_no_user_code(value)}`. A different engine object changes "
                    "gradient execution."
                ),
            )
            return AutogradEngineVariable(value, source=self.source)
        elif (
            value
            is torch._dynamo.external_utils.FakeCompiledAutogradEngine._exec_final_callbacks_stub
        ):
            self.install_guards(
                GuardBuilder.CLOSURE_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the "
                    "compiled-autograd callback "
                    f"`{get_display_name_no_user_code(value)}`. Replacing it changes when compiled-autograd "
                    "callbacks run."
                ),
            )
            return LambdaVariable(
                lambda: UserFunctionVariable(
                    torch._dynamo.external_utils.FakeCompiledAutogradEngine.exec_final_callbacks,
                ).call_function(
                    self.tx,
                    [self.tx.output.side_effects.get_ca_final_callbacks_var()],
                    {},
                )
            )
        elif isinstance(value, DynamoConfigPatchProxy):
            return DynamoConfigPatchVariable(value.changes)
        elif isinstance(value, ErrorOnGraphBreakDecoratorContextManager):
            return ErrorOnGraphBreakVariable(value.error_on_graph_break)
        elif isinstance(value, CudagraphOverrideContextManager):
            return CudagraphOverrideVariable(value.fwd, value.bwd)
        elif callable(value) and trace_rules.lookup_callable(value) is not None:
            if trace_rules.is_callable_allowed(value):
                self.tx.output.has_user_defined_allowed_in_graph = True
            # type: ignore[attr-defined]
            return trace_rules.lookup_callable(value).create_with_source(
                value, source=self.source
            )
        elif np and isinstance(value, np.number):
            return self.wrap_unspecialized_primitive(value)
        elif isinstance(value, HigherOrderOperator):
            if value is torch._higher_order_ops.invoke_subgraph:
                unimplemented(
                    gb_type="Attempted to wrap torch._higher_order_ops.invoke_subgraph",
                    context="",
                    explanation="Directly using invoke_subgraph is not supported. Use nested_compile_region",
                    hints=[],
                )
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the higher-order "
                    f"operator type `{get_display_name_no_user_code(value)}`. Passing a different "
                    "operator type changes which captured computation the "
                    "compiled graph runs. Keep the same operator type across "
                    "calls."
                ),
            )
            return TorchHigherOrderOperatorVariable.make(value, source=self.source)
        elif isinstance(value, torch.cuda.StreamContext):
            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the stream context "
                    f"`{get_display_name_no_user_code(value)}`. Replacing it with another stream context "
                    "changes which stream kernels execute on. Keep the same "
                    "stream context across calls."
                ),
            )
            stream_source = AttrSource(self.source, "stream")
            stream_var = VariableBuilder(self.tx, stream_source)(value.stream)
            # type: ignore[arg-type]
            return StreamContextVariable.create(self.tx, stream_var)
        elif isinstance(value, torch.Stream):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as a "
                    f"`{get_display_name_no_user_code(value)}`. Passing a different stream type "
                    "changes synchronization and execution ordering. Keep the "
                    "same stream type across calls."
                ),
            )
            if self.source == self.tx.symbolic_stream_state.current_stream_source:
                # Reuse the index pre-allocated in SymbolicStreamState.__init__
                index = CURRENT_STREAM_INDEX
            else:
                index = register_user_object(value, self.source)
            stream_proxy = self.tx.output.create_proxy(
                "call_function", get_external_object_by_index, (index,), {}
            )
            set_example_value(stream_proxy.node, value)
            var = StreamVariable(
                stream_proxy, value, source=self.source, user_object_index=index
            )
            return self.tx.output.side_effects.track_object_existing(value, var)
        elif isinstance(value, torch.cuda.MemPool):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as a "
                    f"`{get_display_name_no_user_code(value)}`. Passing a different memory-pool "
                    "type changes allocator behavior. Keep the same pool type "
                    "across calls."
                ),
            )
            index = register_user_object(value, self.source)
            mempool_proxy = self.tx.output.create_proxy(
                "call_function", get_external_object_by_index, (index,), {}
            )
            set_example_value(mempool_proxy.node, value)
            var = CUDAMemPoolVariable(
                mempool_proxy, value, source=self.source, user_object_index=index
            )
            return self.tx.output.side_effects.track_object_existing(value, var)
        elif isinstance(value, (torch._C._SDPAParams)):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as a "
                    f"`{get_display_name_no_user_code(value)}`. Passing a different scaled-dot-"
                    "product-attention parameter type changes which attention "
                    "path the compiled graph uses. Keep the same parameter type "
                    "across calls."
                ),
            )
            return SDPAParamsVariable.create(self.tx, value, self.source)
        elif isinstance(value, torch._functorch.pyfunctorch.FuncTorchInterpreter):
            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the functorch "
                    f"interpreter `{get_display_name_no_user_code(value)}`. Replacing it with another "
                    "interpreter changes transform semantics. Keep the same "
                    "interpreter object across calls."
                ),
            )
            return FuncTorchInterpreterVariable(value)
        elif isinstance(value, torch.Event):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as a "
                    f"`{get_display_name_no_user_code(value)}`. Passing a different event type "
                    "changes synchronization behavior. Keep the same event type "
                    "across calls."
                ),
            )
            index = register_user_object(value, self.source)
            event_proxy = self.tx.output.create_proxy(
                "call_function",
                get_external_object_by_index,
                (index,),
                {},
            )
            set_example_value(event_proxy.node, value)
            return EventVariable(
                event_proxy,
                value,
                index,
                source=self.source,
            )
        elif (
            istype(value, contextlib.nullcontext)
            and inspect.getattr_static(value, "enter_result", None) is None
        ):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as a "
                    f"`{get_display_name_no_user_code(value)}`. Passing a different context-"
                    "manager type changes enter and exit behavior. Keep the "
                    "same context-manager type across calls."
                ),
            )
            return NullContextVariable(source=self.source)
        elif KeyedJaggedTensorVariable.is_matching_object(value):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as a "
                    f"`{get_display_name_no_user_code(value)}`. Passing a different keyed-jagged-"
                    "tensor type changes layout and operations. Keep the same "
                    "tensor type across calls."
                ),
            )
            result = KeyedJaggedTensorVariable(value, source=self.source)
            # TODO: this doing it manually is bad
            return self.tx.output.side_effects.track_object_existing(value, result)
        elif ProtobufDescriptorMapVariable.is_matching_object(value):
            self.install_guards(GuardBuilder.TYPE_MATCH)
            return ProtobufDescriptorMapVariable(value, source=self.source)
        elif isinstance(value, torch.optim.Optimizer):
            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the optimizer "
                    f"`{get_display_name_no_user_code(value)}`. Replacing it with another optimizer changes "
                    "parameter groups, state, and update behavior. Keep the "
                    "same optimizer object across calls."
                ),
            )
            self.source = OptimizerSource(self.source)
            return OptimizerVariable(
                value,
                source=self.source,
                mutation_type=AttributeMutationExisting(),
            )
        elif isinstance(value, torch.DispatchKeySet):
            self.install_guards(
                GuardBuilder.DISPATCH_KEY_SET_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the dispatch key "
                    f"set `{get_display_name_no_user_code(value)}`. A different key set selects different "
                    "kernels. Keep the same key set across calls."
                ),
            )
            return DispatchKeySetVariable(value)
        elif WorldMetaClassVariable.is_group_member_type(value):
            return WorldMetaClassVariable(value, source=self.source)
        elif value is OrderedSet:
            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the exact "
                    f"`{get_display_name_no_user_code(value)}` class. A different class changes set "
                    "ordering and lookup behavior."
                ),
            )
            return OrderedSetClassVariable()
        elif (
            id(value) in ITERTOOLS_TYPE_IDS
            and id(value) not in ITERTOOLS_POLYFILLED_TYPE_IDS
        ):
            self.install_guards(
                GuardBuilder.CLASS_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the exact itertools "
                    f"class `{get_display_name_no_user_code(value)}`. A different class changes which "
                    "iterator protocol the compiled code uses."
                ),
            )
            return ItertoolsVariable(value, source=self.source)
        elif isinstance(value, _DynamicScalar):
            is_int = isinstance(value, DynamicInt)
            source = DynamicScalarSource(self.source, is_int)
            if id(value) in self.tx.output.root_tracer.dynamic_scalar_nodes:
                # If we've already seen this dynamic scalar, reuse the existing
                # SymInt/SymFloat node.
                node = self.tx.output.root_tracer.dynamic_scalar_nodes[id(value)]
            else:
                sym = self.tx.output.shape_env.create_unspecified_symbol(
                    value.real,  # type: ignore[attr-defined]
                    source=source,
                    dynamic_dim=DimDynamic.DYNAMIC,
                )
                node = self.tx.output.shape_env.create_symintnode(
                    sym,
                    hint=value.real,  # type: ignore[attr-defined]
                    source=source,
                )
                if not isinstance(node, SymInt):
                    raise AssertionError(f"Expected SymInt, got {type(node)}")

            # Bind to graph input
            sym_node_proxy = self.tx.output.root_tracer.create_graph_input(
                re.sub(r"[^a-zA-Z0-9]+", "_", self.name),
                type(node),
                node,
                source=source,
            )
            sym_node_proxy.node.meta["grapharg"] = GraphArg(
                source,
                node,
                False,
                None,
                is_tensor=False,
                example_strong_ref=node,
            )
            sym_expr = node.node.expr
            if not isinstance(sym_expr, sympy.Symbol):
                raise AssertionError(f"{sym_expr} is not a basic Symbol.")
            self.tx.output.tracked_fakes.append(TrackedFake(node, source, None))
            return SymNodeVariable.create(self.tx, sym_node_proxy, node)
        elif is_torch_sym(value):
            # Note: this doesn't handle nested symints.
            # For SymBool input, we reuse the infra for SymInt by simulating SymBool with a SymInt in dynamo.

            # Concretely,
            # 1. We create a SymInt in dynamo's shape_env, whose source is constructed as ConvertIntSource(self.source).
            # so that guards on the SymInts can be effectively applied on the original SymBool in user program.
            # 2. We create a SymBool based on the SymInt in dynamo's ShapeEnv. Because the original user program
            # depends on the value being a SymBool. This allows dynamo to interpret the user's program correctly.
            source = (
                self.source
                if isinstance(value, torch.SymInt)
                else ConvertIntSource(self.source)
            )
            new_symint = None
            if value.node.has_hint():
                new_symint = (
                    self.tx.output.shape_env.create_unspecified_symint_and_symbol(
                        int(value.node.hint),  # type: ignore[bad-argument-type]
                        source,
                        dynamic_dim=DimDynamic.DYNAMIC,
                    )
                )
            else:
                if isinstance(value, torch.SymBool):
                    # We need to create an unbacked symint to replace the unbacked symbool.
                    new_symint = self.tx.output.shape_env.create_unbacked_symint()
                else:
                    shape_env = self.tx.output.shape_env
                    if not torch.compiler._is_non_strict_tracing():
                        # TODO: Need to enable this for Dynamo after broader
                        # verification. See
                        # test_raw_unbacked_symint_input_graph_breaks_outside_non_strict.
                        unimplemented(
                            gb_type="Attempted to wrap unbacked SymInt",
                            context="",
                            explanation="Unbacked SymInt input is not supported yet.",
                            hints=[*graph_break_hints.SUPPORTABLE],
                        )
                    if value.node.shape_env is shape_env:
                        # SymInt already belongs to this ShapeEnv; no
                        # transfer needed, reuse it directly.
                        new_symint = value
                    else:
                        new_expr = shape_env._transfer_foreign_expr_as_unbacked(
                            value, source=source
                        )
                        new_symint = shape_env.create_symintnode(
                            new_expr, hint=None, source=source
                        )
            if new_symint is None:
                raise AssertionError("new_symint must not be None after wrapping")
            if not isinstance(new_symint, SymInt):
                raise AssertionError(f"Expected SymInt, got {type(new_symint)}")
            sym_node_proxy = self.tx.output.root_tracer.create_graph_input(
                re.sub(r"[^a-zA-Z0-9]+", "_", self.name),
                type(new_symint),
                new_symint,
                source=source,
            )

            sym_node_proxy.node.meta["grapharg"] = GraphArg(
                source,
                new_symint,
                False,
                None,
                is_tensor=False,
                example_strong_ref=new_symint,
            )
            sym_expr = new_symint.node.expr
            if isinstance(sym_expr, sympy.Symbol):
                self.tx.output.tracked_fakes.append(
                    TrackedFake(new_symint, source, None)
                )

            tracing_symint = (
                new_symint if isinstance(value, torch.SymInt) else new_symint == 1
            )  # cast it back to symbool for tracing
            return SymNodeVariable(sym_node_proxy, tracing_symint)

        elif isinstance(value, (JITFunction, Autotuner)):
            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the Triton JIT "
                    f"function `{get_display_name_no_user_code(value)}`. A different kernel changes the "
                    "compiled graph."
                ),
            )
            return TritonKernelVariable(
                value,
                None,  # No kernel idx provided
                None,  # No grid provided
                source=self.source,
            )
        elif value is create_1d_tma_descriptor:
            return CreateTMADescriptorExperimentalVariable(rank=1)
        elif value is create_2d_tma_descriptor:
            return CreateTMADescriptorExperimentalVariable(rank=2)
        elif value is TensorDescriptor.from_tensor:
            self.install_guards(
                GuardBuilder.FUNCTION_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as `{get_display_name_no_user_code(value)}`. "
                    "Replacing it changes how tensor descriptors are created."
                ),
            )
            return CreateTMADescriptorStableVariable(
                descriptor_type=TensorDescriptor, factory=value
            )
        elif descriptor_class := _get_tensor_descriptor_class(
            value, TensorDescriptor, self.tx, self.source
        ):
            if isinstance(value, types.MethodType):
                install_guard(
                    AttrSource(self.source, "__func__").make_guard(
                        GuardBuilder.FUNCTION_MATCH
                    ),
                    recompile_hint=(
                        f"Dynamo traced `{strip_local_scope(self.source.name)}` as the "
                        f"tensor-descriptor method `{get_display_name_no_user_code(value)}`. Replacing it "
                        "changes descriptor creation."
                    ),
                )
                owner_source = AttrSource(self.source, "__self__")
                install_guard(
                    owner_source.make_guard(GuardBuilder.ID_MATCH),
                    recompile_hint=(
                        f"Dynamo traced the receiver of `{strip_local_scope(self.source.name)}` as "
                        f"`{get_display_name_no_user_code(value.__self__)}`. Replacing the receiver changes "
                        "which object the method operates on."
                    ),
                )
                VariableTracker.build(
                    self.tx,
                    value.__self__,
                    owner_source,
                ).realize()
            else:
                self.install_guards(
                    GuardBuilder.FUNCTION_MATCH,
                    recompile_hint=(
                        f"Dynamo traced `{strip_local_scope(self.source.name)}` as the descriptor "
                        f"factory `{get_display_name_no_user_code(value)}`. Replacing it changes descriptor "
                        "creation."
                    ),
                )
            return CreateTMADescriptorStableVariable(
                descriptor_type=descriptor_class,
                factory=value,
            )
        elif value is set_allocator:
            return TritonSetAllocatorVariable(value)
        elif isinstance(value, torch.amp.autocast_mode.autocast):
            if isinstance(value, torch.amp.autocast_mode._UnmanagedAutocast):
                return self.wrap_user_defined(value)
            else:
                # Guard the four fields the trace specializes on rather than the
                # object's address. An ID_MATCH here cannot be serialized, so a
                # precompile drops it and a sibling instance holding a DIFFERENT
                # autocast object silently selects this variant; these guards
                # also catch the object being mutated in place, which id() misses.
                self.install_guards(GuardBuilder.TYPE_MATCH)
                fields = ("device", "fast_dtype", "_enabled", "_cache_enabled")
                if not is_constant_source(self.source):
                    for field in fields:
                        install_guard(
                            AttrSource(self.source, field).make_guard(
                                GuardBuilder.EQUALS_MATCH
                            )
                        )
                return AutocastModeVariable(
                    target_values=[getattr(value, field) for field in fields],
                    source=self.source,
                )
        elif TorchCtxManagerClassVariable.is_matching_cls(value):
            if inspect.isclass(value):
                self.install_guards(
                    GuardBuilder.CLASS_MATCH,
                    recompile_hint=(
                        f"Dynamo traced `{strip_local_scope(self.source.name)}` as the "
                        f"context-manager class `{get_display_name_no_user_code(value)}`. A different "
                        "class changes enter/exit behavior."
                    ),
                )
            elif inspect.isfunction(value):
                self.install_guards(
                    GuardBuilder.CLOSURE_MATCH,
                    recompile_hint=(
                        f"Dynamo traced `{strip_local_scope(self.source.name)}` as the "
                        f"context-manager function `{get_display_name_no_user_code(value)}`. "
                        "Replacing it changes enter/exit behavior."
                    ),
                )
            return TorchCtxManagerClassVariable(value, source=self.source)
        elif isinstance(value, types.FunctionType) and value.__dict__.get(
            "__script_if_tracing_wrapper", False
        ):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as a "
                    f"`{get_display_name_no_user_code(value)}`. Passing a different wrapper type "
                    "changes how the wrapped function is invoked."
                ),
            )
            result = FunctionWrapperVariable(value, "__original_fn", source=self.source)
            return self.tx.output.side_effects.track_object_existing(value, result)
        elif is_lru_cache_wrapped_function(value):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as an `lru_cache`-"
                    f"wrapped function of type `{get_display_name_no_user_code(value)}`. A "
                    "different wrapper type changes how the function is called."
                ),
            )
            result = LruCacheWrapperVariable(value, "__wrapped__", source=self.source)
            return self.tx.output.side_effects.track_object_existing(value, result)
        elif value is sys.exc_info or value is sys.exception:
            return SysFunctionVariable(value, source=self.source)
        elif is_function_or_wrapper(value) and fast_getattr_static(
            value, "_torchdynamo_inline", False
        ):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as a "
                    f"`{get_display_name_no_user_code(value)}`. Passing a different inline-"
                    "wrapper type changes how the wrapped function is invoked."
                ),
            )
            wrapper_cls = (
                FunctionWrapperVariable
                if isinstance(value, types.FunctionType)
                else WrapperUserFunctionVariable
            )
            return wrapper_cls(
                value,
                "_torchdynamo_inline",
                source=self.source,
                mutation_type=AttributeMutationExisting(),
            )
        elif value is collections.namedtuple:
            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as "
                    "`collections.namedtuple`. Replacing it changes how "
                    "namedtuples are constructed."
                ),
            )
            return CollectionsNamedTupleFunction(value, source=self.source)
        elif (descriptor := bound_builtin_method_descriptor(value)) is not None:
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
            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the bound builtin "
                    f"method `{get_display_name_no_user_code(value)}`. Replacing it or its receiver makes "
                    "the runtime call disagree with the operation Dynamo "
                    "traced, so the compiled graph would no longer match the "
                    "original traced code."
                ),
            )
            obj_source = self.source and AttrSource(self.source, "__self__")
            obj_vt = VariableTracker.build(self.tx, method_self, obj_source)
            return BoundBuiltinMethodVariable(
                descriptor, obj_vt, value=value, source=self.source
            )
        elif isinstance(value, types.MethodDescriptorType) and not is_torch_class(
            value.__objclass__
        ):
            # Torch method descriptors (e.g. torch.Tensor.add) keep their
            # trace-rule path below.
            source = normalize_descriptor_source(self.tx, self.get_source(), value)
            install_guard(
                source.make_guard(GuardBuilder.BUILTIN_MATCH),
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the non-Torch builtin "
                    f"method descriptor `{get_display_name_no_user_code(value)}`. Replacing it makes the "
                    "runtime call use a different builtin method than the one "
                    "Dynamo traced."
                ),
            )
            owner_source = source and AttrSource(source, "__objclass__")
            owner = VariableTracker.build(self.tx, value.__objclass__, owner_source)
            return MethodDescriptorVariable(value, owner=owner, source=source)
        elif is_function(value) and value in (float.fromhex, float.hex):
            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as `{get_display_name_no_user_code(value)}`. "
                    "Replacing it makes the runtime call use a different float "
                    "conversion than the one Dynamo traced."
                ),
            )
            return GetAttrVariable(
                FloatBuiltinVariable(source=self.source),
                value.__name__,
                py_type=type(value),
            )
        elif is_function_or_wrapper(value):
            value, attr_name = unwrap_with_attr_name_if_wrapper(value)
            # For these wrappers, Dynamo points to the wrapped function,
            # so source needs to be updated as well.
            if attr_name is not None:
                self.source = AttrSource(self.source, attr_name)
            # type: ignore[attr-defined]
            return trace_rules.lookup(value).create_with_source(
                value, source=self.source
            )
        elif value is random.Random:
            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the exact "
                    "`random.Random` class. A different class makes the runtime "
                    "call use a different random-number implementation than the "
                    "one Dynamo traced."
                ),
            )
            return RandomClassVariable(source=self.source)
        elif istype(value, random.Random) and RandomVariable.is_supported_random_obj(
            value
        ):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as a "
                    f"`{get_display_name_no_user_code(value)}`. Passing a different random-number-"
                    "generator type changes how random values are produced. "
                    "Keep the same RNG type across calls."
                ),
            )
            result = RandomVariable(value, source=self.source)
            self.tx.output.side_effects.track_mutable(value, result)
            return result
        elif isinstance(value, replay_record.DummyModule):
            # Replay substitutes recorded modules with DummyModule instances.
            # Preserve their historical unguarded, immutable treatment: a
            # MODULE_MATCH guard requires an actual module.
            return PythonModuleVariable(
                value,  # type: ignore[arg-type]
                source=self.source,
            )
        # Don't use istype, since some python modules are not subclasses of types.ModuleType directly.
        # E.g, type(torch.ops) -> <class 'torch._ops._Ops'>,
        # type(torch.backends.cudnn) -> <class 'torch.backends.cudnn.CudnnModule'>
        elif isinstance(value, types.ModuleType):
            from torch.utils import _config_module

            if isinstance(value, _config_module.ConfigModule):
                self.install_guards(
                    GuardBuilder.MODULE_MATCH,
                    recompile_hint=(
                        f"Dynamo traced `{strip_local_scope(self.source.name)}` as the module "
                        f"`{get_display_name_no_user_code(value)}`. Replacing it with another module "
                        "makes runtime attribute lookups resolve in a different "
                        "namespace than the one Dynamo traced."
                    ),
                )
                return UserDefinedObjectVariable(value, source=self.source)
            self.install_guards(
                GuardBuilder.MODULE_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the module "
                    f"`{get_display_name_no_user_code(value)}`. Replacing it with another module "
                    "makes runtime attribute lookups resolve in a different "
                    "namespace than the one Dynamo traced."
                ),
            )
            result = PythonModuleVariable(value, source=self.source)
            self.tx.output.side_effects.track_object_existing(value, result)
            return result
        elif (
            istype(value, types.GeneratorType)
            and inspect.getgeneratorstate(value) == inspect.GEN_CREATED
        ):
            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the generator "
                    f"`{get_display_name_no_user_code(value)}`. Replacing it with another generator changes "
                    "which values are produced and where execution resumes. "
                    "Keep the same generator object across calls."
                ),
            )
            code = value.gi_code
            frame = value.gi_frame
            if frame is None:
                raise AssertionError("GEN_CREATED implies a live frame")
            frame_locals = frame.f_locals
            closure = tuple(types.CellType(frame_locals[n]) for n in code.co_freevars)
            fn = types.FunctionType(code, frame.f_globals, closure=closure)
            # The generator's names may differ from co_name/co_qualname (its
            # function was renamed before creating it, or it was renamed).
            fn.__name__, fn.__qualname__ = value.__name__, value.__qualname__
            for attr in ("__name__", "__qualname__"):
                install_guard(
                    AttrSource(self.source, attr).make_guard(
                        GuardBuilder.CONSTANT_MATCH
                    )
                )
            args = [
                VariableTracker.build(self.tx, frame_locals[n])
                for n in code.co_varnames[: code.co_argcount]
            ]
            genfn = LocalGeneratorFunctionVariable.create(
                VariableTracker.build(self.tx, fn)
            )
            return genfn.call_function(self.tx, args, {})
        elif isinstance(value, contextvars.ContextVar):
            from .misc import ContextVarVariable

            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the context variable "
                    f"`{get_display_name_no_user_code(value)}`. Replacing it with another `ContextVar` changes "
                    "which context value is read or set. Keep the same ContextVar "
                    "object across calls."
                ),
            )
            return ContextVarVariable(
                cv_obj=value,
                source=self.source,
            )
        elif isinstance(value, types.ClassMethodDescriptorType):
            source = normalize_descriptor_source(self.tx, self.get_source(), value)
            install_guard(
                source.make_guard(GuardBuilder.BUILTIN_MATCH),
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the classmethod "
                    f"descriptor `{get_display_name_no_user_code(value)}`. Replacing it makes the runtime "
                    "call use a different classmethod than the one Dynamo traced."
                ),
            )
            return ClassMethodDescriptorVariable(value, source=source)
        elif isinstance(value, types.GetSetDescriptorType):
            # GetSet descriptors are C functions attached to an attribute lookup
            # using PyGetSetDef. Python, on attribute lookup, can decide to
            # create a new object on the fly, and therefore the `id` of the
            # descriptors is not guaranteed to be same for different attribute
            # accesses. Since these are unlikely to change during the program
            # execution, we can skip guarding on them.
            return GetSetDescriptorVariable(value)
        elif isinstance(value, types.MemberDescriptorType):
            return MemberDescriptorVariable(value)
        elif type(value) is property:
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as a "
                    f"`{get_display_name_no_user_code(value)}`. Passing a different descriptor "
                    "type changes how attribute access is interpreted. Keep the "
                    "same descriptor type across calls."
                ),
            )
            result = PropertyVariable(value, source=self.source)
            return self.tx.output.side_effects.track_object_existing(value, result)
        elif isinstance(value, types.MethodWrapperType):
            # Attribute lookup can create a fresh method-wrapper. For descriptor
            # receivers, guard the receiver and operation instead of wrapper identity.
            descriptor = inspect.getattr_static(type(value.__self__), value.__name__)
            if not isinstance(descriptor, types.WrapperDescriptorType):
                raise AssertionError(
                    f"expected WrapperDescriptorType, got {type(descriptor)}"
                )
            obj_source = self.source and AttrSource(self.source, "__self__")
            if (
                obj_source is not None
                and not is_constant_source(obj_source)
                and isinstance(
                    value.__self__,
                    (types.GetSetDescriptorType, types.MemberDescriptorType),
                )
            ):
                self.install_guards(
                    GuardBuilder.TYPE_MATCH,
                    recompile_hint=(
                        f"Dynamo traced `{strip_local_scope(self.source.name)}` as a "
                        f"`{get_display_name_no_user_code(value)}`. Passing a different "
                        "method-wrapper type makes the runtime call dispatch "
                        "through a different CPython slot than the one Dynamo "
                        "traced."
                    ),
                )
                install_guard(
                    AttrSource(self.source, "__name__").make_guard(
                        GuardBuilder.EQUALS_MATCH
                    ),
                    recompile_hint=(
                        f"Dynamo traced the operation name of "
                        f"`{strip_local_scope(self.source.name)}` as `{get_display_name_no_user_code(value)}`. Changing "
                        "the method name makes the runtime call dispatch to a "
                        "different operation than the one Dynamo traced."
                    ),
                )
                install_guard(
                    obj_source.make_guard(GuardBuilder.ID_MATCH),
                    recompile_hint=(
                        f"Dynamo traced the receiver of `{strip_local_scope(self.source.name)}` as "
                        f"`{get_display_name_no_user_code(value.__self__)}`. Replacing the receiver makes "
                        "the runtime call operate on a different object than "
                        "the one Dynamo traced."
                    ),
                )
            obj_vt = VariableTracker.build(self.tx, value.__self__, obj_source)
            return MethodWrapperVariable(descriptor, obj_vt)
        elif issubclass(type(value), type) and issubclass(value, BaseException):
            # match user defined exceptions
            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the exception class "
                    f"`{get_display_name_no_user_code(value)}`. Replacing it with another class "
                    "changes exception construction and matching. Keep the same "
                    "class across calls."
                ),
            )
            return UserDefinedExceptionClassVariable(value)
        elif issubclass(type(value), type):
            if value in (
                torch.utils.hooks.BackwardHook,
                torch.nn.Parameter,
                torch.nn.Buffer,
                torch.backends.cuda.SDPAParams,
            ):
                # TODO(jansel): combine this case with the one above
                # type: ignore[attr-defined]
                return trace_rules.lookup(value).create_with_source(
                    value, source=self.source
                )
            if value is torch.autograd._unsafe_preserve_version_counter:
                self.install_guards(
                    GuardBuilder.CLASS_MATCH,
                    recompile_hint=(
                        f"Dynamo traced `{strip_local_scope(self.source.name)}` as the exact "
                        "`torch.autograd._unsafe_preserve_version_counter` class. "
                        "A different class changes the version-counter context."
                    ),
                )
                return PreserveVersionContextVariable.constructor(self.tx)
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
                return TensorSubclassVariable(value, source=self.source)

            if not is_from_closure_source(self.source):
                # For closure source, the variable comes from LOAD_SUPER_ATTR,
                # which calls self.__class__. This is internal Cpython
                # implementation, and it is rare for the user to modify
                # self.__class__ manually.
                # For other cases, this is a userdefined class, so install an
                # ID_MATCH even if its a global variable.
                self.install_guards(
                    GuardBuilder.CLASS_MATCH,
                    recompile_hint=(
                        f"Dynamo traced `{strip_local_scope(self.source.name)}` as the exact "
                        f"user-defined class `{get_display_name_no_user_code(value)}`. A different class "
                        "changes construction, methods, or metaclass behavior."
                    ),
                )

            if isinstance(value, type) and issubclass(value, enum.Enum):
                return UserDefinedClassVariable(
                    value,
                    source=self.source,
                )

            if is_custom_class(value):
                return CustomClassVariable(
                    value,
                    source=self.source,
                )

            result = UserDefinedClassVariable(
                value,
                source=self.source,
            )

            # Only track user-defined classes for mutation, not torch
            # internals. Tracking torch classes (e.g. RemovableHandle) causes
            # side effects like next_id increments to be replayed incorrectly,
            # and source chains through C-level descriptors break guard
            # evaluation.
            mod = getattr(value, "__module__", None) or ""
            if mod != "torch" and not mod.startswith(("torch.", "torch_")):
                if value not in self.tx.output.side_effects:
                    return self.tx.output.side_effects.track_object_existing(
                        value, result
                    )
            return result

        elif type(value) is torch._C.Generator:
            # Generator is registered as an opaque reference type for make_fx
            # tracing, but in dynamo we handle it as a regular object so that
            # trace_rules-based graph breaks (e.g. initial_seed, manual_seed)
            # work gracefully — allowing dynamo to compile code before and
            # after the generator call. CustomClassObjectVariable's tp_getattro_impl
            # and call_method are decorated with @_raise_hard_error_if_graph_break,
            # which turns any graph break into a hard error that falls back to
            # eager for the entire function. Generator methods intentionally
            # graph-break (they mutate/read RNG state), so they need the
            # UserDefinedObjectVariable path which supports graceful graph breaks.
            return self.wrap_user_defined(value)
        elif CustomClassObjectVariable.is_matching_cls(type(value)):
            from ..source import (
                FlattenScriptObjectSource,
                ScriptObjectQualifiedNameSource,
            )

            # Unwrap FakeScriptObject to the underlying real object so the
            # rest of this branch (guards, graph inputs, etc.) operates on
            # the real opaque object type.
            if isinstance(value, torch._library.fake_class_registry.FakeScriptObject):
                value = value.real_obj

            # type: ignore[arg-type]
            if torch._library.fake_class_registry.tracing_with_real(value):
                proxy = self.tx.output.root_tracer.create_graph_input(
                    re.sub(r"[^a-zA-Z0-9]+", "_", self.name),
                    type(value),
                    value,
                    source=self.source,
                )

                # setting is_unspecialized=False to not insert a as_tensor call in reconstruct by default
                # setting example to be real value because these example values will be used
                # as example_inputs for user compiler.
                proxy.node.meta["grapharg"] = GraphArg(
                    self.source,
                    value,
                    False,
                    None,
                    False,
                    value,  # type: ignore[arg-type]
                )
                return CustomClassObjectVariable.create(
                    proxy,
                    value,
                    source=self.source,
                    tx=self.tx,
                )

            if is_opaque_constant_type(type(value)):
                # Value-type: guard on equality (will use __eq__)
                self.install_guards(
                    GuardBuilder.CONSTANT_MATCH,
                    recompile_hint=(
                        f"Dynamo baked the exact {get_display_name_no_user_code(value)} "
                        f"`{strip_local_scope(self.source.name)}` into the graph. Changing its value "
                        "or identity would change opaque object behavior."
                    ),
                )
            elif is_opaque_symbolic_type(type(value)):
                # Symbolic-type: guard only on type, and registered guard_fn.
                # Use FAKE_SCRIPT_TYPE_MATCH because at runtime the source may
                # resolve to either a FakeScriptObject (during outer
                # AOTAutograd tracing) or the underlying real opaque object.
                self.install_guards(
                    GuardBuilder.FAKE_SCRIPT_TYPE_MATCH,
                    recompile_hint=(
                        f"Dynamo traced `{strip_local_scope(self.source.name)}` as an opaque custom "
                        f"object of type `{get_display_name_no_user_code(value)}`. Passing a "
                        "different registered type changes how the object is "
                        "represented in the compiled graph. Keep the same "
                        "registered type across calls."
                    ),
                )
                self.install_guards(
                    GuardBuilder.OPAQUE_OBJ_GUARD_FN_MATCH,
                    recompile_hint=(
                        f"Dynamo traced `{strip_local_scope(self.source.name)}` through its custom "
                        "opaque-object validity check. A different object whose "
                        "check returns false changes the semantics the compiled "
                        "graph relies on. Keep the same object semantics across "
                        "calls."
                    ),
                )
                if (
                    not self.tx.output.compile_on_one_rank
                    and not is_constant_source(self.source)
                    and torch.distributed.is_available()
                    and isinstance(value, torch.distributed.DeviceMesh)
                    and hasattr(value, "_coordinate_on_dim")
                ):
                    # Without compile_on_one_rank, tracing bakes this rank's
                    # coordinate into the graph (DeviceMesh._sym_get_coordinate),
                    # but the mesh's guard_fn is the same on every rank, so a
                    # graph serialized on one rank (e.g. by caching_precompile)
                    # would be served on another.
                    install_guard(
                        AttrSource(self.source, "_coordinate_on_dim").make_guard(
                            GuardBuilder.EQUALS_MATCH
                        ),
                        recompile_hint=(
                            "Graph was traced without "
                            "torch.compiler.config.compile_on_one_rank, so it "
                            "is specific to this rank's DeviceMesh coordinate. "
                            "Enable compile_on_one_rank to share it across ranks."
                        ),
                    )
            elif not hasattr(value, "__obj_flatten__"):
                # This exists to allow a smoother transition.
                # The implications are:
                # The script objects won't be tracked as proxies.
                # Methods on these objects won't show up in the graph.
                # The original script object might be mutated.
                return self.wrap_user_defined(value)
            else:
                # Install the guards on the fully qualified name of the script object
                LazyVariableTracker.realize_all(
                    VariableBuilder(
                        self.tx, ScriptObjectQualifiedNameSource(self.source)
                    )(
                        value._type().qualified_name()  # type: ignore[attr-defined]
                    )
                )
                # Install the guards on the content of the script object by setting the source
                # to be FlattenScriptObjectSource, which calls __obj_flatten__() to get the contents.
                LazyVariableTracker.realize_all(
                    VariableBuilder(self.tx, FlattenScriptObjectSource(self.source))(
                        value.__obj_flatten__()
                    )
                )

            fake_script_obj = torch._library.fake_class_registry.maybe_to_fake_obj(
                self.tx.output.fake_mode, value
            )
            if is_opaque_constant_type(type(value)) and not should_hoist(type(value)):
                fake_script_obj = value
                proxy = value

            elif config.install_free_tensors and (
                is_from_global_source(self.source)
                or is_from_nonlocal_source(self.source)
                or is_from_unspecialized_nn_module_source(self.source)
            ):
                return self.tx.output.register_attr_or_module(
                    value, self.name, source=self.source
                )

            else:
                proxy = self.tx.output.root_tracer.create_graph_input(
                    re.sub(r"[^a-zA-Z0-9]+", "_", self.name),
                    type(value),
                    fake_script_obj,
                    source=self.source,
                )
                # setting is_unspecialized=False to not insert a as_tensor call in reconstruct by default
                # setting example to be real value because these example values will be used
                # as example_inputs for user compiler.
                proxy.node.meta["grapharg"] = GraphArg(
                    self.source,
                    value,  # type: ignore[arg-type]
                    False,
                    None,
                    False,
                    fake_script_obj,  # type: ignore[arg-type]
                )

            return CustomClassObjectVariable.create(
                proxy,  # pyrefly: ignore[bad-argument-type]
                fake_script_obj,
                source=self.source,
                tx=self.tx,
            )
        elif isinstance(value, dict):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo compiled this call for a "
                    f"`{get_display_name_no_user_code(value)}`. Passing "
                    "a different mapping type would change lookup and mutation behavior."
                ),
            )
            self.install_guards(
                GuardBuilder.SEQUENCE_LENGTH,
                recompile_hint=(
                    f"Dynamo snapshotted the full mapping layout of "
                    f"{strip_local_scope(self.source.name)!r} with its key set. Adding or removing "
                    "a key changes that snapshot and forces a recompile, even when "
                    "this call only uses unrelated attributes."
                ),
            )

            # Guard on the key order
            self.tx.output.guard_on_key_order.add(self.source)

            # We need all the keys to be hashable. We do this within the
            # HashableTracker class in hashable.py
            def build_key_value(
                i: int, k: object, v: object
            ) -> tuple[VariableTracker, VariableTracker]:
                base = self.get_source()
                source_key = ConstDictKeySource(base, i)
                key = LazyVariableTracker.create(k, source_key, tx=self.tx)

                source_value = DictSubclassGetItemSource(base, source_key)
                res_value = LazyVariableTracker.create(v, source_value, tx=self.tx)

                return key, res_value

            snapshot, reordered = _dict_items_and_order(value, self.get_source())
            kv_items = _build_dict_items(snapshot, build_key_value, reordered=reordered)

            if issubclass(type(value), collections.defaultdict):
                factory_source = AttrSource(self.source, "default_factory")
                result = UserDefinedDefaultDictVariable(
                    value,
                    default_factory=VariableBuilder(self.tx, factory_source)(
                        value.default_factory
                    ),
                    items=kv_items,
                    source=self.source,
                )
            else:
                udf_cls = (
                    UserDefinedOrderedDictVariable
                    if issubclass(type(value), collections.OrderedDict)
                    else UserDefinedDictVariable
                )
                result = udf_cls(value, items=kv_items, source=self.source)
            return self.tx.output.side_effects.track_object_existing(
                value, result, mutation_type_cls=ValueAndAttributeMutationExisting
            )
        elif isinstance(value, tuple):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo compiled this call for "
                    f"`{strip_local_scope(self.source.name)}` as a "
                    f"`{get_display_name_no_user_code(value)}`. Passing "
                    "a different sequence type would change how items are indexed."
                ),
            )
            self.install_guards(
                GuardBuilder.SEQUENCE_LENGTH,
                recompile_hint=(
                    f"Dynamo unrolled {strip_local_scope(self.source.name)!r} positionally and captured "
                    f"its positional layout. For tensor indexing, this length "
                    "is part of the result shape; otherwise the full-layout guard "
                    "may be overconservative. Changing the length forces a recompile."
                ),
            )

            # NB - Be careful in not triggering user code. Guards also work on
            # the underlying tuple data structure.
            output = [
                LazyVariableTracker.create(
                    tuple.__getitem__(value, i),
                    source=GetItemSource(self.get_source(), i),
                    tx=self.tx,
                )
                for i in range(tuple.__len__(value))
            ]

            result = UserDefinedTupleVariable(
                value,
                items=output,  # type: ignore[arg-type]
                source=self.source,
            )
            return self.tx.output.side_effects.track_object_existing(value, result)
        elif isinstance(value, list):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo compiled this call for "
                    f"`{strip_local_scope(self.source.name)}` as a "
                    f"`{get_display_name_no_user_code(value)}`. Passing "
                    "a different sequence type would change how items are indexed."
                ),
            )
            self.install_guards(
                GuardBuilder.SEQUENCE_LENGTH,
                recompile_hint=(
                    f"Dynamo unrolled {strip_local_scope(self.source.name)!r} positionally and captured "
                    f"its positional layout. For tensor indexing, this length "
                    "is part of the result shape; otherwise the full-layout guard "
                    "may be overconservative. Changing the length forces a recompile."
                ),
            )

            # NB - Be careful in not triggering user code. Guards also work on
            # the underlying list data structure.
            output = [
                LazyVariableTracker.create(
                    list.__getitem__(value, i),
                    source=ListGetItemSource(self.get_source(), i),
                    tx=self.tx,
                )
                for i in range(list.__len__(value))
            ]
            result = UserDefinedListVariable(
                value,
                items=output,  # type: ignore[arg-type]
                source=self.source,
            )
            return self.tx.output.side_effects.track_object_existing(
                value, result, mutation_type_cls=ValueAndAttributeMutationExisting
            )
        elif isinstance(value, collections.deque):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo compiled this call for "
                    f"`{strip_local_scope(self.source.name)}` as a "
                    f"`{get_display_name_no_user_code(value)}`. Passing "
                    "a different sequence type would change how items are indexed."
                ),
            )
            self.install_guards(
                GuardBuilder.SEQUENCE_LENGTH,
                recompile_hint=(
                    f"Dynamo unrolled {strip_local_scope(self.source.name)!r} positionally and captured "
                    f"its positional layout. Changing the length forces a "
                    "recompile, even when the compiled code uses only part of the "
                    "deque."
                ),
            )
            # maxlen is baked into the DequeVariable as a constant, so guard on
            # it to recompile if a same-typed deque with a different maxlen
            # appears.
            install_guard(
                AttrSource(self.source, "maxlen").make_guard(GuardBuilder.EQUALS_MATCH),
                recompile_hint=(
                    f"Dynamo baked the maximum length of "
                    f"`{strip_local_scope(self.source.name)}` into the "
                    "compiled graph. A deque with a different `maxlen` would drop or "
                    "admit different elements."
                ),
            )

            output = [
                LazyVariableTracker.create(
                    collections.deque.__getitem__(value, i),
                    source=GetItemSource(self.get_source(), i),
                    tx=self.tx,
                )
                for i in range(collections.deque.__len__(value))
            ]
            result = UserDefinedDequeVariable(
                value,
                items=output,  # type: ignore[arg-type]
                maxlen=ConstantVariable.create(value.maxlen),
                source=self.source,
            )
            return self.tx.output.side_effects.track_object_existing(
                value, result, mutation_type_cls=ValueAndAttributeMutationExisting
            )
        elif isinstance(value, (set, frozenset)):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo compiled this call for "
                    f"`{strip_local_scope(self.source.name)}` as a "
                    f"`{get_display_name_no_user_code(value)}`. Passing "
                    "a different set type would change how items are ordered and looked up."
                ),
            )
            self.install_guards(
                GuardBuilder.SEQUENCE_LENGTH,
                recompile_hint=(
                    f"Dynamo snapshotted {strip_local_scope(self.source.name)!r} as a set. "
                    "Adding or removing any item changes that snapshot and "
                    "forces a recompile, even when the compiled code uses only part "
                    "of the set."
                ),
            )

            L = list(set_base_iter(value))
            output = [
                LazyVariableTracker.create(
                    list.__getitem__(L, i),
                    source=NonSerializableSetGetItemSource(self.get_source(), i),
                    tx=self.tx,
                )
                for i in range(list.__len__(L))
            ]
            if isinstance(value, set):
                result = UserDefinedSetVariable(value, items=output, source=self.source)
            else:
                if not isinstance(value, frozenset):
                    raise AssertionError(f"Expected frozenset, got {type(value)}")
                result = UserDefinedFrozensetVariable(
                    value, items=output, source=self.source
                )
            return self.tx.output.side_effects.track_object_existing(
                value, result, mutation_type_cls=ValueAndAttributeMutationExisting
            )
        elif is_frozen_dataclass(value):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo compiled this call for "
                    f"`{strip_local_scope(self.source.name)}` as a "
                    f"`{get_display_name_no_user_code(value)}`. Passing "
                    "a different dataclass type would change which fields are read."
                ),
            )
            result = FrozenDataClassVariable(value, source=self.source)
            return self.tx.output.side_effects.track_object_existing(value, result)
        elif isinstance(value, dict_keys):
            if all(ConstantVariable.is_literal(k) for k in value):
                # Model the view over its owning dict (the view's only gc
                # referent) so mutations of the dict are visible through it.
                dict_source = MappingProxyMappingSource(self.source)
                owner = gc.get_referents(value)[0]
                dict_vt = VariableBuilder(self.tx, dict_source)(owner)
                if not isinstance(dict_vt, ConstDictVariable):
                    raise AssertionError(f"Expected a dict, got {dict_vt}")
                # Same key guards as ConstDictVariable.dict_keys installs.
                install_guard(
                    dict_source.make_guard(GuardBuilder.DICT_KEYS_MATCH),
                    recompile_hint=(
                        f"Dynamo captured the exact keys and their order in "
                        f"`{strip_local_scope(self.source.name)}`. Adding, removing, or "
                        "reordering keys "
                        "would change which values the compiled code reads."
                    ),
                )
                self.tx.output.guard_on_key_order.add(dict_source)
                return DictKeysVariable(dict_vt, source=self.source)
            else:
                unimplemented(
                    gb_type="non-const keys in dict_keys",
                    context=f"non-const keys: {[k for k in value if not ConstantVariable.is_literal(k)]}",
                    explanation="Dynamo expects dict_keys keys to be constants.",
                    hints=[
                        "Ensure your dict_keys keys are constants (e.g. int, float, strings)",
                    ],
                )
        elif IntWrapperVariable.is_matching_object(value):
            from torch.export.dynamic_shapes import _DimHintType

            if value.dynamism is None or value.dynamism.type == _DimHintType.STATIC:
                return self.wrap_symint(value.val)
            elif value.dynamism.type == _DimHintType.DYNAMIC:
                log.debug(
                    "%s marked %s via IntWrapper",
                    self.source.name,
                    DimDynamic.DYNAMIC,
                )
                return self.wrap_symint(
                    value.val,
                    dynamism=DimDynamic.DYNAMIC,
                    context=SymIntSymbolicContext(
                        constraint=RelaxedUnspecConstraint(warn_only=False)
                    ),
                )
            elif value.dynamism.type == _DimHintType.AUTO:
                log.debug(
                    "%s marked %s via IntWrapper",
                    self.source.name,
                    DimDynamic.DYNAMIC,
                )
                return self.wrap_symint(value.val, dynamism=DimDynamic.DYNAMIC)
            else:
                raise RuntimeError(f"Undefined dynamism {value.dynamism}")
        elif istype(value, object):
            self.install_guards(
                GuardBuilder.TYPE_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as a plain "
                    f"`{get_display_name_no_user_code(value)}` instance. Passing a different "
                    "object type changes attribute access and method dispatch. "
                    "Keep the same object type across calls."
                ),
            )
            return VariableTracker(value=value, source=self.source)
        elif (
            sys.version_info >= (3, 15)
            and type(value) is builtins.sentinel  # pyrefly: ignore [missing-attribute]
        ):
            self.install_guards(
                GuardBuilder.ID_MATCH,
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(self.source.name)}` as the Python sentinel "
                    "object. Replacing it with another sentinel changes control "
                    "flow. Keep the same sentinel across calls."
                ),
            )
            return SentinelVariable(value, source=self.source)
        else:
            return self.wrap_user_defined(value)

    def wrap_user_defined(self, value: Any) -> VariableTracker:
        from .ctx_manager import GenericContextWrappingVariable
        from .user_defined import _CONSTANT_BASE_TYPES, is_generic_ctx_manager_cls

        self.install_guards(
            GuardBuilder.TYPE_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(self.source.name)}` as a user-defined object "
                f"of type `{get_display_name_no_user_code(value)}`. Passing a different object "
                "type changes attribute access, method dispatch, and mutation "
                "behavior. Keep the same object type across calls."
            ),
        )
        if InspectVariable.is_matching_object(value):
            # Skip guards on inspect related variable trackers because they are
            # not important for recompiles (something else will also change to
            # cause recompiles) and can cause a large number of OBJECT_ALIASING
            # guards.
            result = InspectVariable(value, source=SkipGuardSource(self.source))
        elif (
            # type(), not isinstance(): a __class__ property can claim int.
            issubclass(type(value), _CONSTANT_BASE_TYPES)
            and type(value) not in common_constant_types
        ):
            self.install_guards(
                GuardBuilder.CONSTANT_SUBCLASS_MATCH,
                recompile_hint=(
                    f"Dynamo specialized `{strip_local_scope(self.source.name)}` as a constant-like "
                    f"{get_display_name_no_user_code(value)}. Its underlying primitive value is "
                    "baked into the graph; a different value forces a recompile."
                ),
            )
            vt_cls = UserDefinedConstantVariable.cls_for(type(value))
            result = vt_cls(value, source=self.source)
        elif is_generic_ctx_manager_cls(type(value)):
            # A generic context manager built inside the compiled region (via
            # SideEffects.get_variable_cls) must wrap the same way when it is
            # reconstructed from a source across a graph break, so a `with` on
            # the reconstructed object can still be entered.
            result = GenericContextWrappingVariable(value, source=self.source)
        elif SimpleNamespaceVariable.is_matching_cls(type(value)):
            result = SimpleNamespaceVariable(value, source=self.source)
        else:
            result = UserDefinedObjectVariable(value, source=self.source)
        if not SideEffects.cls_supports_mutation_side_effects(type(value)):
            # don't allow STORE_ATTR mutation with custom __setattr__
            return result
        return self.tx.output.side_effects.track_object_existing(value, result)

    def wrap_bytearray(self, value: bytearray) -> VariableTracker:
        self.install_guards(GuardBuilder.TYPE_MATCH)
        self.install_guards(
            GuardBuilder.EQUALS_MATCH,
            recompile_hint=(
                f"Dynamo captured the contents of bytearray `{strip_local_scope(self.source.name)}`. "
                "Mutating it or passing a bytearray with different contents "
                "changes indexing and arithmetic."
            ),
        )
        result = ByteArrayVariable(value, source=self.source)
        return self.tx.output.side_effects.track_mutable(value, result)

    def wrap_listlike(
        self,
        value: Union[
            tuple[Any, ...], list[Any], collections.deque[Any], odict_values, NamedTuple
        ],
    ) -> VariableTracker:
        if config.specialize_int and type(value) is torch.Size:
            self.install_guards(
                GuardBuilder.CONSTANT_MATCH,
                recompile_hint=(
                    f"Dynamo specialized the torch.Size `{strip_local_scope(self.source.name)}` "
                    "because `torch._dynamo.config.specialize_int=True`. A different "
                    "size changes shape metadata and forces a recompile. Setting "
                    "`torch._dynamo.config.specialize_int=False` removes this "
                    "whole-Size guard, but length "
                    "changes and still-static dimensions can still force recompiles; "
                    "mark varying dimensions dynamic if you need symbolic sizes."
                ),
            )
            return ConstantVariable.create(value=value)

        # One can index a tensor with a list/tuple. Therefore, we need to
        # have a stricter match.
        self.install_guards(
            GuardBuilder.SEQUENCE_LENGTH,
            recompile_hint=(
                f"Dynamo unrolled {strip_local_scope(self.source.name)!r} positionally and captured its "
                f"positional layout. For list/tuple tensor indexing, this "
                "length is part of the result shape; for other uses, the "
                "full-layout guard may be overconservative. Changing the length "
                "forces a recompile."
            ),
        )

        # Tuples are immutable objects, so we should mark its items static. This
        # avoids wrapping of tuple items as symints. This helps for nn module
        # attributes like conv2d strides, dilations.
        if (
            istype(value, tuple)
            and all(ConstantVariable.is_literal(item) for item in value)
            and self.source.guard_source.is_unspecialized_nn_module()
        ):
            self.install_guards(
                GuardBuilder.CONSTANT_MATCH,
                recompile_hint=(
                    f"Dynamo specialized the nn.Module tuple `{strip_local_scope(self.source.name)}`. "
                    "Changing any item changes module "
                    "configuration and forces a recompile."
                ),
            )
            return TupleVariable([ConstantVariable.create(item) for item in value])

        list_source = self.get_source()
        first_item_source = None
        if (
            config.assume_dunder_attributes_remain_unchanged
            and isinstance(list_source, TypeMROSource)
            and isinstance(value, tuple)
            and value
        ):
            first_item = value[0]
            if (
                isinstance(first_item, type)
                and type.__getattribute__(first_item, "__mro__") is value
            ):
                first_item_source = list_source.base
        output = [
            LazyVariableTracker.create(
                item,
                # Reuse the type source when this really is the type's own
                # first MRO entry. A custom metaclass may return an MRO whose
                # first item is a different type.
                source=(
                    first_item_source
                    if i == 0 and first_item_source is not None
                    else GetItemSource(list_source, i)
                ),
                tx=self.tx,
            )
            for i, item in enumerate(value)
        ]

        maybe_gm = self.tx.output.local_scope.get("self")
        if isinstance(
            self.source, LocalSource
        ) and self.source.local_name in get_locals_to_steal(maybe_gm):
            # The input tensor list to dynamo from compiled autograd may contain activations
            # which are freed as they are used in inductor. Dynamo's default behavior is to
            # lift all tensors to the graph inputs, but this will cause dynamo to hold an
            # extra reference to the activation tensors and increase peak memory usage.
            # To allow freeing ASAP, we keep the list as graph argument to the dynamo output
            # graph, and unpack it locally.
            # e.g. instead of `def forward(self, L_inputs_0_, L_inputs_1_, ...):`, we have
            # `def forward(self, L_inputs_):`
            source = self.source
            if not isinstance(value, list):
                raise AssertionError(f"Expected list for steal_arg, got {type(value)}")
            tensor_list_proxy = self.tx.output.root_tracer.create_graph_input(
                re.sub(r"[^a-zA-Z0-9]+", "_", self.name),
                type(value),
                value,
                source=source,
            )
            tensor_list_proxy.node.meta["steal_arg"] = True

            list_variable = wrap_fx_proxy_cls(
                target_cls=TensorVariable,
                tx=self.tx,
                proxy=tensor_list_proxy,
                example_value=value,
                subclass_type=None,
                source=source,
            )

            # Apply relevant logic from `VariableTracker.build(value[i])`
            # (except for the `create_graph_input` stuff).
            guards = []
            # type: ignore[attr-defined]
            for i, tensor_variable in enumerate(list_variable.items):
                source_i = GetItemSource(base=source, index=i, index_is_slice=False)
                # access unpacked tensor from this list instead of from a lifted arg
                self.tx.output.input_source_to_var[source_i] = tensor_variable
                tensor_variable.proxy.node.meta["tensor_dict"] = _extract_tensor_dict(
                    value[i]
                )
                guard = functools.partial(
                    GuardBuilder.TENSOR_MATCH, value=TensorWeakRef(value[i])
                )
                guards.append(source_i.make_guard(guard))

            install_guard(*guards, skip=1)

            grapharg = GraphArg(
                source,
                value,
                pass_arg_as_tensor=False,
                fake_tensor=None,
                is_tensor=False,
            )
            tensor_list_proxy.node.meta["grapharg"] = grapharg

            # The following is very important for maintaining the "python object
            # <==> variable tracker" 1-to-1 mapping, which is mainly handled via
            # `side_effects`. Note that constructing `tensor_variable` above
            # already adds it to graph arg, but we never registered it with
            # `side_effects`. The preemptive `realize` calls here basically
            # does that registration (at the end of `self.__call__`).
            #
            # A slightly cleaner alternative is to register the
            # `tensor_variable`s above with `side_effects` directly, and just
            # return the `list_variable`, but that breaks some tensor-subclass
            # related tests like `test_inputs_aliasing_bytecode_stack_restore`,
            # because `tensor_variable` is constructed via
            # `handle_traced_output`, which doesn't really expect/handle tensor
            # subclass.
            #
            # Eventually, we expect to fix remove all of these by having Dynamo
            # auto-boxing inputs to the compiled graph, see
            # https://github.com/pytorch/pytorch/issues/153701.
            for vt in output:
                vt.realize()
        if isinstance(value, collections.deque):
            install_guard(
                AttrSource(self.source, "maxlen").make_guard(GuardBuilder.EQUALS_MATCH),
                recompile_hint=(
                    f"Dynamo baked the maximum length of "
                    f"`{strip_local_scope(self.source.name)}` into the "
                    "compiled graph. A deque with a different `maxlen` would drop or "
                    "admit different elements."
                ),
            )
            result = DequeVariable(
                output,
                maxlen=ConstantVariable.create(value.maxlen),
                source=self.source,
            )
        else:
            result = sequence_cls_for(type(value))(output, source=self.source)
        if istype(value, (list, collections.deque)):
            return self.tx.output.side_effects.track_mutable(value, result)
        return result

    def wrap_tuple_iterator(self, value: tuple_iterator) -> VariableTracker:
        self.install_guards(GuardBuilder.TUPLE_ITERATOR_LEN)
        output = [
            VariableBuilder(self.tx, TupleIteratorGetItemSource(self.get_source(), i))(
                tuple_iterator_getitem(value, i)
            )
            for i in range(tuple_iterator_len(value))
        ]
        result = TupleIteratorVariable(output, source=self.source)
        return self.tx.output.side_effects.track_mutable(value, result)

    def wrap_list_reverseiterator(self, value: Any) -> VariableTracker:
        self.install_guards(
            GuardBuilder.LIST_REVERSEITERATOR_LEN,
            recompile_hint=(
                f"Dynamo captured how many items "
                f"`{strip_local_scope(self.source.name)}` had left. Calling "
                "`next()` or passing an iterator with a different remaining count would "
                "change which items the compiled code sees."
            ),
        )
        length = list_reverseiterator_len(value)
        backing_list = list_reverseiterator_backing_list(value)
        backing_source = ListReverseIteratorBackingListSource(self.get_source())
        backing_vt = VariableBuilder(self.tx, backing_source)(backing_list)
        result = ListReverseIteratorVariable(
            source_seq=backing_vt,
            it_index=length - 1,
            source=self.source,
        )
        return self.tx.output.side_effects.track_mutable(value, result)

    def wrap_range_iterator(self, value: range_iterator) -> VariableTracker:
        self.install_guards(
            GuardBuilder.RANGE_ITERATOR_MATCH,
            recompile_hint=(
                f"Dynamo captured the exact "
                f"`{strip_local_scope(self.source.name)}` range iterator. A "
                "different range would produce different items."
            ),
        )
        # Get all the values from the range iterator; no need to install guards
        # on items since `RANGE_ITERATOR_MATCH` guarantees the same items.
        items: list[VariableTracker] = [
            ConstantVariable.create(v) for v in copy.deepcopy(value)
        ]
        result = ListIteratorVariable(items, source=self.source)
        return self.tx.output.side_effects.track_mutable(value, result)

    def wrap_itertools_count(self, value: Any) -> VariableTracker:
        current_item, step = normalize_count_iter(value)
        if not (
            ConstantVariable.is_literal(current_item)
            and ConstantVariable.is_literal(step)
        ):
            return self.wrap_user_defined(value)

        self.install_guards(
            GuardBuilder.COUNT_ITERATOR_MATCH,
            recompile_hint=(
                f"Dynamo captured the starting value and step of "
                f"`{strip_local_scope(self.source.name)}`. "
                "A different count iterator would produce different values."
            ),
        )
        result = CountIteratorVariable(
            ConstantVariable.create(current_item),
            ConstantVariable.create(step),
            source=self.source,
        )
        return self.tx.output.side_effects.track_mutable(value, result)

    def wrap_slice_range(self, value: slice | range) -> SliceVariable | RangeVariable:
        items = [
            VariableBuilder(self.tx, AttrSource(self.get_source(), k))(
                getattr(value, k)
            )
            for k in ("start", "stop", "step")
        ]
        self.install_guards(
            GuardBuilder.TYPE_MATCH,
            recompile_hint=(
                f"Dynamo traced {strip_local_scope(self.source.name)!r} as a "
                f"{get_display_name_no_user_code(value)!r}. Replacing it with a different type forces "
                "a recompile."
            ),
        )
        if isinstance(value, slice):
            return SliceVariable(items, self.tx, source=self.source)
        else:
            return RangeVariable(items, source=self.source)

    def mark_static_input(self, value: torch.Tensor, guard: bool) -> None:
        from ..decorators import mark_static_address

        static_inputs_log.debug(
            "Marking static input %s, id: %s)", self.source.name, id(value)
        )
        mark_static_address(value, guard=guard)

        # Check if we've seen this tensor before and update graph metadata if needed
        # As long as this runs before AOT this is sound
        if value in self.tx.output.side_effects:
            var = self.tx.output.side_effects[value]
            # A tensor-subclass parameter (e.g. under torch.nn.utils.parametrize)
            # can be tracked as a UserDefinedObjectVariable, which has no graph
            # proxy node to annotate. mark_static_address above still marks it,
            # so only stamp the metadata when there is a real tensor proxy node.
            if isinstance(var, TensorVariable):
                var.proxy.node.meta["tensor_dict"]["_dynamo_static_input_type"] = (
                    value._dynamo_static_input_type  # type: ignore[attr-defined]
                )

    def wrap_module(self, value: torch.nn.Module) -> VariableTracker:
        from ..eval_frame import OptimizedModule

        if len(value.__dict__) == 0:
            unimplemented(
                gb_type="Uninitialized nn.Module",
                context=typestr(value),
                explanation=f"Attempted to trace an uninitialized nn.Module of type {typestr(value)}.",
                hints=[
                    *graph_break_hints.USER_ERROR,
                    "Ensure your nn.Module instance has called `super().__init__()`.",
                ],
            )
        if istype(value, OptimizedModule):
            # Check if the optimized module was disabled
            if inspect.getattr_static(value.forward, "_torchdynamo_disable", False):
                # This bytecode is mostly of kind LOAD_ATTR or LOAD_METHOD. If
                # we graph break here, Dynamo does not know how to create
                # continuation functions for such bytecodes. So, we delay the
                # graph break to CALL_FUNCTION.
                msg = inspect.getattr_static(
                    value.forward, "_torchdynamo_disable_msg", None
                )
                return DelayGraphBreakVariable(
                    source=self.source,
                    msg=f"Optimized `nn.Module` is wrapped with `torch.compiler.disable` (reason: {msg})",
                )

            self.install_guards(GuardBuilder.TYPE_MATCH)
            self.source = AttrSource(self.source, "_orig_mod")
            return self.wrap_module(value._orig_mod)

        if type(value) is torch.jit._script.RecursiveScriptModule:
            unimplemented(
                gb_type="torch.jit.script/freeze modules unsupported",
                context=str(value),
                explanation="Dynamo does not support tracing into torch.jit.script or "
                "torch.jit.freeze modules because they execute in the TorchScript "
                "runtime, not Python. Replace the ScriptModule submodule with the "
                "original eager nn.Module.",
                hints=[
                    *graph_break_hints.FUNDAMENTAL,
                ],
            )

        if (
            isinstance(value, (torch.nn.RNN, torch.nn.GRU, torch.nn.LSTM))
            and not config.allow_rnn
        ):
            return DelayGraphBreakVariable(
                source=self.source,
                msg=(
                    "Dynamo does not support RNN, GRU, or LSTM. "
                    "Set torch._dynamo.config.allow_rnn=True to enable "
                    "experimental support for RNN, GRU, and LSTM in Dynamo"
                ),
            )

        if inspect.getattr_static(value, "_is_fsdp_managed_module", False):
            # See note [Dynamo treats FSDP wrapped modules as UnspecializedNNModule]
            # in fully_sharded_data_parallel.py for more information

            # we can't do this assert inside FSDP constructor,
            # since we don't know yet whether dynamo will be used
            if not inspect.getattr_static(value, "_fsdp_use_orig_params", False):
                unimplemented(
                    gb_type="FSDP with use_orig_params=False",
                    context="",
                    explanation="Dynamo only supports FSDP with use_orig_params=True",
                    hints=[],
                )

            # Note on FSDP guarding
            # Eager FSDP already assumes (requires, but without enforcement)
            # that users don't mutate their model parameters/structure after
            # FSDP wrapping, because FSDP wouldn't notice or update its
            # FlatParams.
            #
            # Therefore, torch.compile can skip guarding on params or submodule
            # structure of fsdp_managed modules, by using FSDPNNModuleSource as
            # the guard source.  This behavior is gated on
            # config.skip_fsdp_guards.
            self.install_guards(GuardBuilder.TYPE_MATCH)
            result = FSDPManagedNNModuleVariable(value, source=self.get_source())
            if not SideEffects.cls_supports_mutation_side_effects(type(value)):
                # don't allow STORE_ATTR mutation with custom __setattr__
                return result
            return self.tx.output.side_effects.track_object_existing(value, result)
        elif mutation_guard.is_dynamic_nn_module(value, self.tx.export):
            # created dynamically, don't specialize on it

            # Note [Tracing a torch.compiled function]
            # when make_fx tracing a compiled function, we need
            if isinstance(value, torch.fx.experimental.proxy_tensor._AttrProxy):
                # type: ignore[attr-defined]
                value = value.get_base()
                self.source = AttrProxySource(self.source)
                # __call__ checked the AttrProxy identity, while side effects
                # track the unwrapped module. Check again after normalization.
                if (result := self._reuse_tracked_variable(value)) is not None:
                    return result

            freezing = is_parameter_freezing()

            # Guard against the case where user may overwrite named parameters
            # / named buffers
            # NOTE: This is not likely to happen but worth guarding to avoid
            # exception
            if (
                callable(value.named_parameters)
                # type: ignore[attr-defined]
                and value.named_parameters.__func__ is og_module_named_parameters_fn_ptr
            ):
                try:  # catch TypeErrors in named_parameters() from unserializable nn modules
                    # type: ignore[attr-defined]
                    for _, p in value.named_parameters():
                        self.mark_static_input(p, guard=freezing)
                except TypeError as e:
                    raise_observed_exception(type(e), self.tx, args=list(e.args))

            if (
                callable(value.named_buffers)
                # type: ignore[attr-defined]
                and value.named_buffers.__func__ is og_module_named_buffers_fn_ptr
            ):
                try:  # catch TypeErrors in named_parameters() from unserializable nn modules
                    # type: ignore[attr-defined]
                    for _, b in value.named_buffers():
                        self.mark_static_input(b, guard=freezing)
                except TypeError as e:
                    raise_observed_exception(type(e), self.tx, args=list(e.args))

            if freezing:
                # we need to add the module to tracing context
                # in order to allow its params to get invalidated
                # this will get cleaned up once compile ends
                self.tx.output.nn_modules[self.name] = value

            if (
                value.__module__.startswith(("torch.nn.modules", "torch.ao."))
                and not value.__module__.startswith("torch.nn.modules.container")
            ) or getattr(value.__class__, "_dynamo_marked_static", False):
                new_source = self.source
                if not self.tx.output.export or config.install_free_tensors:
                    new_source = UnspecializedBuiltinNNModuleSource(self.source)
                result = UnspecializedBuiltinNNModuleVariable(value, source=new_source)
                install_guard(new_source.make_guard(GuardBuilder.TYPE_MATCH))
            else:
                new_source = self.source
                if not self.tx.output.export or config.install_free_tensors:
                    new_source = UnspecializedNNModuleSource(self.source)
                result = UnspecializedNNModuleVariable(value, source=new_source)
                install_guard(new_source.make_guard(GuardBuilder.TYPE_MATCH))

            self.tx.output.add_fqn_info_for_inlined_modules(value, self.source)

            if not SideEffects.cls_supports_mutation_side_effects(type(value)):
                # don't allow STORE_ATTR mutation with custom __setattr__
                return result
            return self.tx.output.side_effects.track_object_existing(value, result)
        elif issubclass(
            value.__class__, torch.nn.parallel.distributed.DistributedDataParallel
        ):
            self.install_guards(GuardBuilder.TYPE_MATCH)
            return UnspecializedNNModuleVariable(value, source=self.get_source())
        else:
            return self.tx.output.register_attr_or_module(
                value,
                self.name,
                source=self.get_source(),
                # Guards are added inside register_attr_or_module
            )

    def wrap_literal(self, value: object) -> VariableTracker:
        # NOTE: DynamicInt (subclass of int) and SymInt inputs never reach here
        # because ConstantVariable.is_literal() rejects non-exact types.
        # They are handled later in __call__ and always treated as dynamic.
        if type(value) is int:
            # Check for user-provided spec from shapes_spec.
            if config._dynamic_shapes_spec is not None:
                int_spec = lookup_spec_from_dynamo_source(
                    self.source, config._dynamic_shapes_spec
                )
                if int_spec is None:
                    # shapes_spec is set but this int has no spec → force static
                    self.install_guards(
                        GuardBuilder.CONSTANT_MATCH,
                        recompile_hint=(
                            f"Dynamo specialized the integer `{strip_local_scope(self.source.name)}` "
                            f"to `{value!r}` because no dynamic shape was declared "
                            "for it. Changing the value changes the traced "
                            "computation. Declare varying integer inputs with an "
                            "IntVar/SymInt in `dynamic_shapes`; for sources not "
                            "reachable from an input, pass the value as an input "
                            f"first.{_SCALAR_TENSOR_RECOMPILE_HINT}"
                        ),
                    )
                    return ConstantVariable.create(value=value, source=self.source)
                elif isinstance(int_spec, int):
                    # Explicit static value — verify the actual matches.
                    if value != int_spec:
                        raise ValueError(
                            f"shapes_spec declared {self.source.name} as static "
                            f"with value {int_spec}, but got {value} at trace time"
                        )
                    self.install_guards(
                        GuardBuilder.CONSTANT_MATCH,
                        recompile_hint=(
                            f"Dynamo specialized the integer `{strip_local_scope(self.source.name)}` "
                            f"to the static value `{value!r}` declared by the "
                            "shape spec. Passing a different value violates that "
                            "spec and raises an error when Dynamo retraces. Use "
                            "an IntVar/SymInt in the shape spec if this value "
                            f"should vary.{_SCALAR_TENSOR_RECOMPILE_HINT}"
                        ),
                    )
                    return ConstantVariable.create(value=value, source=self.source)
                elif isinstance(int_spec, (IntVar, torch.SymInt)):
                    result = self.wrap_symint(value, dynamism=DimDynamic.UNBACKED)
                    sym_val = result.sym_num  # type: ignore[attr-defined]
                    _wire_spec_slot(int_spec, sym_val)
                    return result
                else:
                    raise ValueError(
                        f"shapes_spec for {self.source.name}: unexpected value "
                        f"{int_spec!r} (expected int, IntVar, or None)"
                    )

            # Precedence, highest first: static-sources, dynamic-sources,
            # unbacked-sources, dynamic-values.
            if is_static_source(self.source.name):
                log.debug("%s marked static via static-sources list", self.source.name)
                self.install_guards(
                    GuardBuilder.CONSTANT_MATCH,
                    recompile_hint=(
                        f"Dynamo specialized the integer `{strip_local_scope(self.source.name)}` to "
                        f"`{value!r}` because this source is marked static. "
                        "Changing it changes the traced computation. Remove "
                        "the matching `torch.compiler.config.static_sources` "
                        "entry and use `torch.compiler.config.dynamic_sources` "
                        "or `torch.compiler.config.unbacked_sources` if this "
                        f"value should vary.{_SOURCE_LIST_RECOMPILE_HINT}"
                        f"{_SCALAR_TENSOR_RECOMPILE_HINT}"
                    ),
                )
                return ConstantVariable.create(value=value, source=self.source)
            elif is_dynamic_source(self.source.name):
                log.debug(
                    "%s marked dynamic via dynamic-sources list", self.source.name
                )
                return self.wrap_symint(value, dynamism=DimDynamic.DYNAMIC)
            elif is_unbacked_source(self.source.name):
                log.debug(
                    "%s marked unbacked via unbacked-sources list", self.source.name
                )
                return self.wrap_symint(value, dynamism=DimDynamic.UNBACKED)
            elif is_dynamic_value(value):
                log.debug(
                    "%s marked dynamic via dynamic-values list (value=%s)",
                    self.source.name,
                    value,
                )
                return self.wrap_symint(value, dynamism=DimDynamic.DYNAMIC)

            if not config.specialize_int:
                # unspecializing int by default, but still
                # specialize for the following conditions
                if is_int_specialization_case(value, self.source):
                    recompile_hint = None
                    if (
                        self.source.guard_source.is_unspecialized_builtin_nn_module()
                        or self.source.guard_source.is_unspecialized_nn_module()
                    ):
                        # This means that it is an integer from a NN module.
                        # Dynamo considers nn module int attributes to be static
                        # (a good heuristic). But a user might want to mark the
                        # int attribute to be a symint, so track this integer
                        # for recompilation later.
                        recompile_hint = (
                            f"Dynamo specialized the nn.Module integer "
                            f"`{strip_local_scope(self.source.name)}` to `{value!r}` as module "
                            "configuration. Changing it invalidates the traced "
                            "computation. Setting "
                            "`torch._dynamo.config.allow_unspec_int_on_nn_module=True` "
                            "with `torch._dynamo.config.specialize_int=False` "
                            "removes module-specific specialization; other "
                            "specialization rules and the usual dynamic-shape "
                            f"policy still apply.{_SCALAR_TENSOR_RECOMPILE_HINT}"
                        )

                    process_automatic_dynamic(
                        self.tx,
                        self.source.name,
                        FrameStateSizeEntry.make_scalar(value),
                        is_unspecialized_nn_module=self.source.guard_source.is_unspecialized_nn_module(),
                    )
                    self.install_guards(
                        functools.partial(
                            GuardBuilder.EQUALS_MATCH, recompile_hint=recompile_hint
                        )
                    )
                    return ConstantVariable.create(value=value, source=self.source)

                return self._wrap_lazy_constant(value, self._wrap_symint_for_lazy)

            return self._wrap_lazy_constant(value)
        elif type(value) is float:
            if not isinstance(value, float):
                raise AssertionError(f"Expected float, got {type(value)}")
            if not config.specialize_float:
                return self._wrap_lazy_constant(value, self._wrap_symfloat_for_lazy)

            return self._wrap_lazy_constant(value)
        elif type(value) in (bool, str):
            if not isinstance(value, (bool, str)):
                raise AssertionError(f"Expected bool or str, got {type(value)}")
            return self._wrap_lazy_constant(value)
        else:
            self.install_guards(
                GuardBuilder.CONSTANT_MATCH,
                recompile_hint=(
                    f"Dynamo baked the exact value from `{strip_local_scope(self.source.name)}` "
                    "into the graph. Changing any part of "
                    "it changes the traced computation."
                ),
            )
            result = ConstantVariable.create(value=value, source=self.source)
            if isinstance(value, (list, set)):
                return self.tx.output.side_effects.track_mutable(value, result)
            return result

    def _wrap_symint_for_lazy(self, value: int) -> VariableTracker:
        return self.wrap_symint(value)

    def _wrap_symfloat_for_lazy(self, value: float) -> VariableTracker:
        return self.wrap_symfloat(value)

    @overload
    def _wrap_lazy_constant(
        self,
        value: int,
        wrap_fn: Callable[[int], VariableTracker],
    ) -> VariableTracker: ...

    @overload
    def _wrap_lazy_constant(
        self,
        value: float,
        wrap_fn: Callable[[float], VariableTracker],
    ) -> VariableTracker: ...

    @overload
    def _wrap_lazy_constant(
        self,
        value: int | float | bool | str,
        wrap_fn: None = None,
    ) -> VariableTracker: ...

    def _wrap_lazy_constant(
        self,
        value: int | float | bool | str,
        wrap_fn: Callable[[Any], VariableTracker] | None = None,
    ) -> VariableTracker:
        """Wrap a primitive constant, deferring guard installation if allowed."""
        if not self.allow_lazy_constant:
            if wrap_fn is not None:
                return wrap_fn(value)
            if type(value) is int:
                recompile_hint = (
                    f"Dynamo specialized the integer `{strip_local_scope(self.source.name)}` to "
                    f"`{value!r}` because `torch._dynamo.config.specialize_int=True`. "
                    "Changing it forces a recompile. Mark this source with "
                    "`torch.compiler.config.dynamic_sources` or "
                    "`torch.compiler.config.unbacked_sources`, or declare a "
                    "varying integer input with an IntVar/SymInt in "
                    "`dynamic_shapes`; these make the source symbolic and "
                    "override `torch._dynamo.config.specialize_int`."
                    f"{_SOURCE_LIST_RECOMPILE_HINT}{_SCALAR_TENSOR_RECOMPILE_HINT}"
                )
            elif type(value) is float:
                recompile_hint = (
                    f"Dynamo specialized the float `{strip_local_scope(self.source.name)}` to "
                    f"`{value!r}` because `torch._dynamo.config.specialize_float=True`. "
                    "Changing it forces a recompile. Set "
                    "`torch._dynamo.config.specialize_float=False` and use "
                    "`torch.compile(dynamic=True)` to request symbolic tracing "
                    "from the first compile. `dynamic_shapes` does not make "
                    "Python floats symbolic, and "
                    "`torch.compiler.config.dynamic_sources`/"
                    "`torch.compiler.config.unbacked_sources` do not apply to "
                    "them. NaN/Infinity, cudagraphs, and torch.func grad tracking "
                    f"still specialize.{_SCALAR_TENSOR_RECOMPILE_HINT}"
                )
            else:
                recompile_hint = (
                    f"Dynamo specialized the constant `{strip_local_scope(self.source.name)}`. "
                    "A different value changes the traced computation."
                )
            self.install_guards(
                GuardBuilder.CONSTANT_MATCH, recompile_hint=recompile_hint
            )
            return ConstantVariable.create(value=value, source=self.source)
        return LazyConstantVariable.create(value, source=self.source)

    def assert_not_wrapped_by_this_graph(self, value: torch.Tensor) -> None:
        if is_fake(value) and maybe_get_fake_mode(value) is self.tx.fake_mode:
            raise InternalTorchDynamoError(
                "Cannot wrap a Tensor that has already been",
                "wrapped by this instance of Dynamo",
            )

    def wrap_tensor(self, value: torch.Tensor) -> VariableTracker:
        source = self.get_source()

        # We cannot already be tracking the tensor, which implies
        # it would have already been wrapped
        if value in self.tx.output.side_effects:
            raise AssertionError("Tensor is already tracked in side effects")

        is_static_input = get_static_address_type(value) is not None

        # When a shapes_spec is provided for this tensor, we must skip the
        # fast paths below that would freeze the tensor as a graph constant.
        # Those paths bypass _automatic_dynamic where the spec is applied.
        # Without this check, specifying TensorSpec on an nn.Parameter would
        # be silently ignored.
        # At tensor builder callsites, shapes_spec for this source can only be TensorSpec or None.
        _tensor_spec = cast(
            TensorSpec | None,
            lookup_spec_from_dynamo_source(source, config._dynamic_shapes_spec),
        )
        _has_spec = _tensor_spec is not None

        if (
            not _has_spec
            and not is_static_input
            and (
                isinstance(value, torch.nn.Parameter)
                # mark tensor attributes of nn modules static
                or (source and source.guard_source.is_unspecialized_nn_module())
            )
        ):
            self.mark_static_input(value, guard=is_parameter_freezing())
            is_static_input = True

        # Install any tensors which are "free" variables; that is:
        # 1. Globals
        # 2. NonLocals
        # 3. tensors that are attributes of nn module
        should_install_free_tensor = config.install_free_tensors and (
            is_from_global_source(source)
            or is_from_nonlocal_source(source)
            or is_from_unspecialized_nn_module_source(source)
        )

        make_graph_attribute = is_static_input and (
            is_parameter_freezing() or torch._dynamo.config.prepare_freezing
        )

        if not _has_spec and (
            should_install_free_tensor
            or (
                (source.guard_source.is_specialized_nn_module() or make_graph_attribute)
                and not source.guard_source.is_fsdp_module()
            )
        ):
            self.assert_not_wrapped_by_this_graph(value)
            return self.tx.output.register_attr_or_module(
                value, self.name, source=source
            )

        if get_static_address_type(value) == "guarded":
            # If it's a guarded tensor, we can install the parameter directly
            # into  the Fx graph instead of lifting it as an input. Lifting
            # offers no benefit,  such as regional compilation, since we still
            # guard on the tensor's ID.  Moreover, installing it in the Fx graph
            # eliminates the pre-graph bytecode  required to extract the tensor
            # from locals/globals, reducing overhead.  This can lead to
            # significant cost savings, especially for optimizers  handling many
            # tensors.
            self.install_guards(GuardBuilder.ID_MATCH)
            self.assert_not_wrapped_by_this_graph(value)
            return self.tx.output.register_attr_or_module(
                value, self.name, source=source
            )

        if is_constant_source(source):
            self.assert_not_wrapped_by_this_graph(value)
            return self.tx.output.register_attr_or_module(
                value,
                re.sub(r"[^a-zA-Z0-9]+", "_", self.name),
                source=source,
                # Guards are added inside register_attr_or_module
            )

        # NB: this just says we accessed a tensor from the same source again
        # (e.g., a tensor lives in a global foo, and we LOAD_GLOBAL it twice).
        # This is distinct from two distinct sources mapping to the same
        # Tensor (per id())!  No guard is necessary here.  See below for the
        # other case.
        is_duplicate_tensor = source in self.tx.output.input_source_to_var
        if is_duplicate_tensor:
            return self.tx.output.input_source_to_var[source]

        options = {}
        subclass_type = infer_subclass_type(value)
        if subclass_type is not None:
            self.install_guards(GuardBuilder.TYPE_MATCH)

        if get_static_address_type(value) == "guarded":
            self.install_guards(GuardBuilder.ID_MATCH)

        # By this point, we should have deduplicated all tensors
        self.assert_not_wrapped_by_this_graph(value)

        if (
            isinstance(value, torch.Tensor)
            and value.is_nested
            and not isinstance(value, torch.nested._internal.nested_tensor.NestedTensor)
        ):
            unimplemented(
                gb_type="Attempted to wrap strided NestedTensor",
                context="",
                explanation="torch.compile does not support strided NestedTensor",
                hints=[],
            )

        # TODO(pearu,sparse-team) - Add the corresponding SPARSE_TENSOR_MATCH guards
        if (
            isinstance(value, torch.Tensor)
            and is_sparse_any(value)
            and (not self.tx.export or not config.capture_sparse_compute)
        ):
            # A hot fix for sparse tensors + torch.compile. Support for
            # export + sparsity is being added but we need to create
            # SPARSE_TENSOR_GUARDS for guards to work properly.
            unimplemented(
                gb_type="Attempted to wrap sparse Tensor",
                context="",
                explanation="torch.compile does not support sparse Tensors",
                hints=[*graph_break_hints.SPARSE_TENSOR],
                input_realization_failure=_tensor_input_realization_failure(
                    value, source, "layout", GuardBuilder.ID_MATCH
                ),
            )

        if (
            isinstance(value, torch.Tensor)
            and torch._C._functorch.peek_interpreter_stack() is None
        ):
            try:
                tangent = torch.autograd.forward_ad.unpack_dual(value).tangent
            except RuntimeError:
                tangent = None
            if tangent is not None:
                unimplemented(
                    gb_type="Attempted to wrap a dual tensor input",
                    context="",
                    explanation="torch.compile does not support input tensors that "
                    "carry a forward-mode AD tangent; compiled code would silently "
                    "drop the tangent.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )

        if (
            safe_has_grad(value)
            and safe_grad(value) is not None
            # type: ignore[attr-defined]
            and value.dtype != safe_grad(value).dtype
        ):
            safe_grad_val = safe_grad(value)
            grad_str = str(safe_grad_val.dtype) if safe_grad_val is not None else "None"
            unimplemented(
                gb_type="dtype mismatch between tensor and its gradient",
                context=f"tensor dtype: {value.dtype}; grad dtype: {grad_str}",
                explanation="Inconsistent dtype between tensor and its gradient. "
                "This can happen in FSDP and crashes meta tensor creation.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )

        # tx.output has multiple tracers if we're introspecting HigherOrderOperator.
        # When we've discovered an untracked tensor, then we actually need
        # to get Dynamo to track the tensor (which is what this function does)
        # and put it as a graph input on the root tracer. Later on,
        # if the input is actually used in the body of the HigherOrderOperator,
        # then the relevant SubgraphTracer will lift it to being an input of
        # the subgraph.
        # See NOTE [HigherOrderOperator tracing design] for more details.

        example_value = wrap_to_fake_tensor_and_record(
            value, tx=self.tx, is_tensor=True, source=source, tensor_spec=_tensor_spec
        )

        tensor_proxy = self.tx.output.root_tracer.create_graph_input(
            re.sub(r"[^a-zA-Z0-9]+", "_", self.name),
            type(value),
            example_value,
            source=source,
        )
        cache_real_value_when_export(self.tx, tensor_proxy, value)

        tensor_variable = wrap_fx_proxy(
            tx=self.tx,
            proxy=tensor_proxy,
            example_value=example_value,
            subclass_type=subclass_type,
            source=source,
            **options,
        )

        # Track input tensors for attribute mutation, matching how
        # handle_traced_output tracks intermediate tensors with AttributeMutationNew.
        # This enables setattr on input tensors (e.g. tensor.custom_attr = val)
        # without graph breaking.
        self.tx.output.side_effects.track_object_existing(value, tensor_variable)

        if value._is_view():
            # If value is a view, add its base tensor to the tracked fakes list.
            # This is so we are able to access the correct source for its symbolic
            # shape values, in case we need them.
            wrap_to_fake_tensor_and_record(
                value._base,
                tx=self.tx,
                source=AttrSource(source, "_base"),
                is_tensor=True,
            )

        guard_type = GuardBuilder.TENSOR_MATCH

        if isinstance(source, GradSource) and is_from_optimizer_source(source):
            guard_type = GuardBuilder.NOT_NONE_MATCH

        is_dtensor = torch.distributed.is_available() and isinstance(
            value, torch.distributed.tensor.DTensor
        )

        # An AsyncCollectiveTensor (ACT) flattens to a single inner tensor whose
        # metadata mirrors the wrapper, and the AOTAutograd runtime wrapper
        # unwraps ACT inputs before the compiled graph. So a graph traced on an
        # ACT is equivalent to one traced on its resolved plain Tensor. Guard on
        # the unwrapped inner tensor (via UnwrapCollectiveTensorSource) instead
        # of the ACT-locked type/metadata guards, so the ACT class no longer
        # forces a recompile when the runtime value alternates between an
        # un-awaited ACT and an awaited Tensor. Type-introspecting code stays
        # sound because observation sites reinstall the class guard on demand
        # (see BuiltinVariable.call_isinstance and TensorVariable.var_getattr).
        # Caveat: ACT-only member access (e.g. w.wait()) is not a class-observation
        # channel and does not reinstall the guard, so such code reuses the
        # ACT-traced graph for a resolved plain Tensor. It stays numerically
        # correct (ACT desugars ops to the inner tensor), but a compiled region
        # can succeed where eager would raise AttributeError on the plain Tensor;
        # that only bites user code already broken in eager on the resolved input.
        is_polymorphic_act = not is_dtensor and is_async_collective_tensor_type(
            type(value)
        )

        if not is_dtensor and not is_polymorphic_act:
            # We guard on the _local_tensor and the _spec, and therefore we don't
            # have to guard on the outer DTensor.
            self.install_guards(
                functools.partial(
                    guard_type,
                    value=(
                        value
                        if isinstance(source, NumpyTensorSource)
                        else TensorWeakRef(value)
                    ),
                )
            )

        # We install TYPE_MATCH guards for traceable wrapper subclass object,
        # and recursively install corresponding guard for each inner attribute.
        if is_traceable_wrapper_subclass(value):
            # Tensor subclass guards are very expensive because they are
            # implemented in Python. Since DTensor is PyTorch-maintained class,
            # we can skip a lot of these guards.
            if is_dtensor:
                self.install_guards(GuardBuilder.TYPE_MATCH)

                inner_attrs = value.__tensor_flatten__()[0]
                if inner_attrs != ["_local_tensor", "device_mesh"]:
                    raise RuntimeError(
                        "Expecting DTensor inner attrs to be ['_local_tensor', 'device_mesh']"
                    )

                flattening_ctx = value.__tensor_flatten__()[1]
                if not (
                    len(flattening_ctx) == 4
                    and flattening_ctx[0] == value._spec.placements
                    and flattening_ctx[1] == value.dtype
                    and flattening_ctx[2] == value._spec.shard_order
                    and flattening_ctx[3] == value.requires_grad
                ):
                    raise RuntimeError(
                        "Expecting DTensor flattening ctx to be (placements, dtype, shard_order, requires_grad)"
                    )
                # Guard on the dtensor spec
                install_guard(
                    AttrSource(self.source, "_spec").make_guard(
                        GuardBuilder.DTENSOR_SPEC_MATCH
                    )
                )
                # Move this to C++
                install_guard(
                    AttrSource(self.source, "requires_grad").make_guard(
                        GuardBuilder.EQUALS_MATCH
                    )
                )
            elif is_polymorphic_act:
                # Guard only on the unwrapped inner tensor (inner_source below).
                # Installing no type/metadata guard on the ACT wrapper is what
                # lets the resolved plain Tensor reuse this cache entry.
                pass
            else:
                self.install_guards(GuardBuilder.TENSOR_SUBCLASS_METADATA_MATCH)
                self.install_guards(GuardBuilder.TYPE_MATCH)
                install_guard(
                    SubclassAttrListSource(source).make_guard(GuardBuilder.EQUALS_MATCH)
                )

            attrs, _ = value.__tensor_flatten__()
            if is_polymorphic_act and attrs != ["elem"]:
                # The unwrap accessor below assumes ACT's single inner tensor.
                # Unreachable today (ACT always flattens to ["elem"]); if that
                # ever changes we fail hard rather than misguard -- the wrapper's
                # type/metadata guards were already skipped above, so there is no
                # safe fallback left at this point.
                raise RuntimeError(
                    f"Expected AsyncCollectiveTensor to flatten to ['elem'], "
                    f"got {attrs}"
                )
            for attr in attrs:
                inner_value = getattr(value, attr)
                # FakeScriptObject wraps the real opaque object during
                # fake-mode tracing; unwrap before the type check.
                inner_type = type(inner_value)
                if isinstance(
                    inner_value,
                    torch._library.fake_class_registry.FakeScriptObject,
                ):
                    inner_type = type(inner_value.real_obj)
                if not isinstance(
                    inner_value, torch.Tensor
                ) and not is_opaque_symbolic_type(inner_type):
                    raise RuntimeError(
                        f"{type(inner_value).__name__!r} found in tensor attrs of "
                        f"{type(value).__name__}.__tensor_flatten__(). "
                        "Only tensors and reference-type opaques are allowed "
                        "in tensor attrs."
                    )
                if is_polymorphic_act:
                    # ACT flattens to the single attr "elem"; guard it through
                    # an unwrap accessor so a plain Tensor at runtime (the
                    # resolved collective) matches the same guard.
                    inner_source = UnwrapCollectiveTensorSource(self.source)
                else:
                    inner_source = AttrSource(self.source, attr)
                LazyVariableTracker.realize_all(
                    VariableBuilder(self.tx, inner_source)(inner_value)
                )

        self.tx.output.input_source_to_var[source] = tensor_variable
        if "tensor_dict" in tensor_proxy.node.meta:
            raise AssertionError("tensor_dict already exists in tensor_proxy node meta")
        tensor_proxy.node.meta["tensor_dict"] = _extract_tensor_dict(value)

        # Note: this information is conveyed via subclass_type now
        # type: ignore[attr-defined]
        fake_tensor_value = tensor_variable.proxy.node.meta["example_value"]
        if maybe_get_fake_mode(fake_tensor_value) is not self.tx.fake_mode:
            raise InternalTorchDynamoError("Wrapped Tensor must be this graph's fake")

        grapharg = GraphArg(source, value, False, fake_tensor_value)
        tensor_proxy.node.meta["grapharg"] = grapharg
        return tensor_variable

    def wrap_numpy_ndarray(self, value: Any) -> VariableTracker:
        if np is None:
            raise AssertionError("numpy must be available to wrap ndarray")
        if not isinstance(value, np.ndarray):
            raise AssertionError(f"Expected np.ndarray, got {type(value)}")

        source = NumpyTensorSource(self.get_source())

        from torch._numpy import _util

        readonly = not value.flags.writeable
        if readonly:
            try:
                value.flags.writeable = True
            except ValueError:
                # One can not easily make nditer elements writable,
                # but warning is not the end of the world
                if not isinstance(value.base, np.nditer):
                    raise AssertionError(
                        f"Expected np.nditer base, got {type(value.base)}"
                    ) from None
        tensor_value = None
        with torch_function_mode_stack_state_mgr.temp_restore_stack():
            try:
                tensor_value = _util._try_convert_to_tensor(value)
                if readonly:
                    from torch._prims_common import clone_preserve_strides

                    tensor_value = clone_preserve_strides(tensor_value)
            except NotImplementedError as e:
                # failed to convert to tensor, graph break
                unimplemented(
                    gb_type="failed to convert numpy.ndarray to Tensor",
                    context=str(value),
                    explanation="Exception encountered when attempting to convert numpy.ndarray to Tensor",
                    hints=[],
                    from_exc=e,
                )
        if tensor_value is None:
            raise AssertionError("Failed to convert numpy ndarray to tensor")

        # We do this because we want the full behavior of guarding the numpy ndarray as if it were
        # a tensor. It's a little annoying to make a VT to throw out, but there's so many side effects here
        # that there's not another great way to do this atm.
        # This creates the right graphargs, as well as registration for guards in tensor names and shape env.
        LazyVariableTracker.realize_all(VariableBuilder(self.tx, source)(tensor_value))
        example_value = wrap_to_fake_tensor_and_record(
            tensor_value,
            tx=self.tx,
            is_tensor=False,
            source=source,
        )
        proxy = self.tx.output.root_tracer.create_graph_input(
            re.sub(r"[^a-zA-Z0-9]+", "_", self.name),
            type(tensor_value),
            example_value,
            source=source,
        )
        cache_real_value_when_export(self.tx, proxy, tensor_value)
        options = {"source": source}
        numpy_ndarray_variable = wrap_fx_proxy_cls(
            target_cls=NumpyNdarrayVariable,
            tx=self.tx,
            proxy=proxy,
            example_value=example_value,
            subclass_type=None,
            **options,
        )

        self.tx.output.input_source_to_var[source] = numpy_ndarray_variable
        # type: ignore[attr-defined]
        example_value = numpy_ndarray_variable.proxy.node.meta["example_value"]

        # pass_arg_as_tensor should be true because we are wrapping a np.ndarray as argument input, and it needs to be
        # converted to a tensor.
        grapharg = GraphArg(
            source,
            tensor_value,
            pass_arg_as_tensor=True,
            fake_tensor=example_value,
            is_tensor=True,
            example_strong_ref=tensor_value,
        )
        proxy.node.meta["grapharg"] = grapharg

        # TODO - Why do we need to set the source of the np ndarray vt back to
        # original source. Many tests fails.
        numpy_ndarray_variable.source = self.source

        return numpy_ndarray_variable

    def wrap_symint(
        self,
        value: int,
        dynamism: DimDynamic | None = None,
        context: SymIntSymbolicContext | None = None,
    ) -> VariableTracker:
        if type(value) is not int:
            raise AssertionError(f"Expected exact int type, got {type(value)}")

        if self.name in self.tx.output.unspec_variable_map:
            return self.tx.output.unspec_variable_map[self.name]

        shape_env = self.tx.output.shape_env
        frame_state_entry: FrameStateSizeEntry | None = None
        if TracingContext.get().force_unspec_int_unbacked_size_like:
            wrapped_value = shape_env.create_unbacked_symint()
            _constrain_range_for_size(wrapped_value)
            self.tx.output.tracked_fakes.append(
                TrackedFake(wrapped_value, self.source, None)
            )

        # NB: We do not do float.  For motivation, see
        # https://docs.google.com/document/d/1INSCdYu1PxXcr43HrD82OudeEuS-qxQe1yZmLg2wy6A/edit
        # but the general idea is that we generate kernels that can
        # take unspecialized floats and use them in sizevar computation
        elif not is_constant_source(self.get_source()):
            if dynamism is None and torch._dynamo.config.specialize_int:
                # If specialize_int is False, also return
                # a constant (but this should have been handled
                # in the caller, TBH). But if `dynamism` is set, then actually
                # turn it into a symint
                self.install_guards(GuardBuilder.CONSTANT_MATCH)
                return ConstantVariable.create(value=value, source=self.source)

            name = self.source.name

            frame_state_entry = process_automatic_dynamic(
                self.tx,
                name,
                FrameStateSizeEntry.make_scalar(value),
                is_unspecialized_nn_module=self.source.guard_source.is_unspecialized_nn_module(),
            )

            # TODO: This should be dynamic, as we in general do not
            # know if bare integers are actually going to be sizevars
            # and it is inappropriate to eagerly duck size them with
            # real sizevars
            normalized_source_name = normalize_source_name(self.source.name)

            if dynamism is not None:
                dynamic_dim = dynamism
            elif (
                config.automatic_dynamic_shapes
                and frame_state_entry.scalar is auto_dynamic
            ):
                set_feature_use("dynamo.automatic_dynamic_shapes", True)
                dynamic_dim = get_automatic_dynamic_shapes_mark_as()
            elif (
                _is_dim_dynamic_from_source_dynamism(
                    self.source, normalized_source_name, 0
                )
            ) or not config.assume_static_by_default:
                symbolic_shape_log.info(
                    "marking %s as dynamic (from assume_static_by_default = False)",
                    name,
                )
                dynamic_dim = DimDynamic.DYNAMIC
            else:  # assume_static_by_default
                # TODO: dynamic_dim = DimDynamic.STATIC should work but
                # for some reason it doesn't
                if frame_state_entry.scalar is auto_dynamic:
                    set_feature_use("dynamo.automatic_dynamic_shapes", False)
                self.install_guards(
                    GuardBuilder.CONSTANT_MATCH,
                    recompile_hint=(
                        f"Dynamo specialized the integer `{strip_local_scope(self.source.name)}` to "
                        f"`{value!r}` because unmarked integers are static by "
                        "default. Use `torch.compile(dynamic=True)`, mark this "
                        "source with `torch.compiler.config.dynamic_sources` or "
                        "`torch.compiler.config.unbacked_sources`, or declare a "
                        "varying integer input with an IntVar/SymInt in "
                        "`dynamic_shapes` to make it symbolic. "
                        + (
                            "Automatic dynamic shapes can promote it after a "
                            "changed value, requiring an initial recompile."
                            if config.automatic_dynamic_shapes
                            else "Automatic dynamic shapes are disabled for this compile."
                        )
                        + _SOURCE_LIST_RECOMPILE_HINT
                        + _SCALAR_TENSOR_RECOMPILE_HINT
                    ),
                )
                return ConstantVariable.create(value=value)

            excluded_scalar = (
                frame_state_entry.excluded_scalar
                if config.automatic_dynamic_exclusion_guard
                and frame_state_entry is not None
                else None
            )
            wrapped_value = shape_env.create_unspecified_symint_and_symbol(
                value,
                source=self.source,
                dynamic_dim=dynamic_dim,
                excluded_value=excluded_scalar,
            )
            if not isinstance(wrapped_value, SymInt):
                raise AssertionError(f"Expected SymInt, got {type(wrapped_value)}")

            self.tx.output.tracked_fakes.append(
                TrackedFake(wrapped_value, self.source, context)
            )
        else:
            if not is_constant_source(self.get_source()):
                raise AssertionError(
                    f"Expected constant source, got {self.get_source()}"
                )
            # TODO: Do I actually need guard for constant source?
            self.install_guards(GuardBuilder.CONSTANT_MATCH)
            return ConstantVariable.create(value=value, source=self.source)

        if isinstance(self.get_source(), RandomValueSource):
            raise AssertionError(
                "RandomValueSource is not supported for symint wrapping"
            )
        install_guard(
            self.get_source().make_guard(GuardBuilder.TYPE_MATCH),
            recompile_hint=(
                f"Dynamo wrapped `{strip_local_scope(self.source.name)}` as a symbolic integer and "
                "guards that it remains an int. Changing the Python type changes "
                "graph construction and forces a recompile; changing only the "
                "integer value does not fail this guard. If tensor semantics are "
                "acceptable, pass a tensor instead."
            ),
        )

        options = {"source": self.get_source()}

        proxy = self.tx.output.root_tracer.create_graph_input(
            re.sub(r"[^a-zA-Z0-9]+", "_", self.name),
            type(wrapped_value),
            wrapped_value,
            source=self.get_source(),
        )

        sym_expr = wrapped_value.node.expr
        if not isinstance(sym_expr, sympy.Symbol):
            raise AssertionError(f"{sym_expr} is not a basic Symbol.")
        self.tx.output.root_tracer.bound_symbols[sym_expr] = proxy
        unspec_var = SymNodeVariable.create(self.tx, proxy, wrapped_value, **options)
        # type: ignore[assignment]
        self.tx.output.unspec_variable_map[self.name] = unspec_var

        if not is_constant_source(self.get_source()):
            proxy.node.meta["grapharg"] = GraphArg(
                self.get_source(),
                wrapped_value,
                pass_arg_as_tensor=False,
                fake_tensor=None,
                is_tensor=False,
                example_strong_ref=wrapped_value,
            )

        return unspec_var

    def wrap_symfloat(self, value: float) -> VariableTracker:
        # SymFloat wrapping is special.  We first wrap it in the same way we
        # do an unspecialized primitive, and then we item() it into a
        # SymFloat.  Removal of the item() call is left to a later FX pass,
        # mostly because that pass is more easily done after we have lowered
        # to ATen ops.  (Dynamo doesn't do decomposition right now).

        if self.name in self.tx.output.unspec_variable_map:
            return self.tx.output.unspec_variable_map[self.name]

        frame_state_entry = process_automatic_dynamic(
            self.tx,
            self.source.name,
            # type: ignore[arg-type]
            FrameStateSizeEntry.make_scalar(value),
            is_unspecialized_nn_module=self.source.guard_source.is_unspecialized_nn_module(),
        )

        # NB: we specialize on nan input, because our guard modeling in
        # ShapeEnv cannot deal with nan
        if (
            torch._dynamo.config.specialize_float
            or is_constant_source(self.get_source())
            or math.isnan(value)
            or math.isinf(value)
            # We don't support cudagraphs for now. Without this cudagraphs
            # break because they expect all cuda inputs but our tensorified
            # float will be a f64[] cpu tensor. Fixes the following test
            # when specialize_float=False
            # python test/inductor/test_compiled_optimizers.py CompiledOptimizerTests.test_rmsprop_weight_decay_maximize_capturable_cuda
            or torch._inductor.config.triton.cudagraphs
            or (
                config.assume_static_by_default
                and frame_state_entry.scalar is not auto_dynamic
            )
        ):
            self.install_guards(
                GuardBuilder.CONSTANT_MATCH,
                recompile_hint=(
                    f"Dynamo specialized the float `{strip_local_scope(self.source.name)}` to "
                    f"`{value!r}` because it is static on this path "
                    "(float specialization, NaN/Infinity, cudagraphs, or "
                    "static-by-default). Set "
                    "`torch._dynamo.config.specialize_float=False` and use "
                    "`torch.compile(dynamic=True)` to request symbolic tracing "
                    "from the first compile for finite Python floats. "
                    + (
                        "Automatic dynamic shapes can promote finite values "
                        "after a changed value, requiring an initial recompile. "
                        if config.automatic_dynamic_shapes
                        else "Automatic dynamic shapes are disabled for this compile. "
                    )
                    + "`torch.compiler.config.dynamic_sources`/"
                    "`torch.compiler.config.unbacked_sources` do not apply to "
                    "Python floats. NaN/Infinity and cudagraphs still specialize."
                    + _SCALAR_TENSOR_RECOMPILE_HINT
                ),
            )
            return ConstantVariable.create(value=value, source=self.source)

        # NB: At the point we've gotten here, we don't assume static by
        # default.  Since we have a guard mechanism, there isn't really any
        # downside to trying to be dynamic for float all the time.  Unlike
        # ints, this won't make codegen perf worse.  Modest cost to compile
        # time.

        wrapped_value = torch.tensor(value, dtype=torch.float64)

        # We don't support symbolic floats for torch.func grad-tracking tensors
        # See https://github.com/pytorch/pytorch/pull/140828 for more
        # context.
        if torch._C._functorch.is_gradtrackingtensor(wrapped_value):
            self.install_guards(
                GuardBuilder.CONSTANT_MATCH,
                recompile_hint=(
                    f"Dynamo specialized the float `{strip_local_scope(self.source.name)}` to "
                    f"`{value!r}` because torch.func grad tracking tensorifies "
                    "the value. There is no dynamic-shape setting for this path; "
                    "keep the value stable or move the computation out of the "
                    f"torch.func grad-tracking region.{_SCALAR_TENSOR_RECOMPILE_HINT}"
                ),
            )
            return ConstantVariable.create(value=value, source=self.source)

        # TODO: Switch RandomValueSource over to use this, this is more
        # accurate
        if isinstance(self.get_source(), RandomValueSource):
            raise AssertionError(
                "RandomValueSource is not supported for symfloat wrapping"
            )
        install_guard(
            self.get_source().make_guard(GuardBuilder.TYPE_MATCH),
            recompile_hint=(
                f"Dynamo wrapped `{strip_local_scope(self.source.name)}` as a symbolic float and "
                "guards that it remains a float. Changing only the value does "
                "not fail this guard; changing the Python type changes graph "
                "construction and forces a recompile. If tensor semantics are "
                "acceptable, pass a tensor instead."
            ),
        )

        # The FloatTensorSource here is just for pedantic correctness: if you
        # guard against an UnspecializedPythonVariable, you need to guard
        # against the tensor-ified version of the local, otherwise it's not a
        # Tensor.  However, we never let the UnspecializedPythonVariable escape
        # here, so there should never actually be any guards against this
        # source.
        source = FloatTensorSource(self.get_source())
        options = {"source": source, "raw_value": value}

        # TODO: Maybe the tensor-ification should be built into the source,
        # rather than by special pattern match
        example_value = wrap_to_fake_tensor_and_record(
            wrapped_value, tx=self.tx, is_tensor=False, source=source
        )
        proxy = self.tx.output.root_tracer.create_graph_input(
            re.sub(r"[^a-zA-Z0-9]+", "_", self.name),
            type(wrapped_value),
            example_value,
            source=source,
        )
        cache_real_value_when_export(self.tx, proxy, wrapped_value)

        unspec_var = wrap_fx_proxy_cls(
            UnspecializedPythonVariable,
            tx=self.tx,
            proxy=proxy,
            example_value=example_value,
            subclass_type=None,
            **options,
        )
        if not isinstance(unspec_var, UnspecializedPythonVariable):
            raise AssertionError(
                f"Expected UnspecializedPythonVariable, got {type(unspec_var)}"
            )
        self.tx.output.unspec_variable_map[self.name] = unspec_var

        if self.tx.export and not isinstance(self.get_source(), LocalSource):
            raise AssertionError(
                f"Dynamo attempts to add additional input during export: value={wrapped_value}, source={self.get_source()}"
            )
        fake_tensor_value = None
        example_value = unspec_var.proxy.node.meta["example_value"]
        if not is_fake(example_value):
            raise AssertionError(
                f"Expected fake tensor example_value, got {type(example_value)}"
            )

        fake_tensor_value = example_value
        fake_mode = maybe_get_fake_mode(fake_tensor_value)
        if fake_mode is not self.tx.fake_mode:
            raise AssertionError(
                f"fake mode ({fake_mode}) from fake tensor metadata doesn't match mode"
                "({self.tx.fake_mode}) from InstructionTranslator"
            )

        # There's something a bit incoherent about pass_arg_as_tensor,
        # specifically regarding sources.
        #
        # Specifically, suppose we have "x: float" local argument.  We
        # eventually end up with an UnspecializedPythonVariable denoting
        # torch.as_tensor(x)... but it's source is still L['x'] (which if you
        # accessed it directly is a float!)  So you gotta be careful when
        # setting up your guards, because it's still going to be a float at
        # this point, the conversion happens only precisely at the point we're
        # actually calling the FX graph.  This happens to be what we want for
        # shape guard generation, but it's kind of unintuitive.
        proxy.node.meta["grapharg"] = GraphArg(
            self.get_source(),
            wrapped_value,
            pass_arg_as_tensor=True,
            # type: ignore[arg-type]
            fake_tensor=fake_tensor_value,
            is_tensor=False,
            example_strong_ref=wrapped_value,
        )

        # Directly do item to bypass capture_scalar_outputs
        #
        # Must use root_tracer, not output.create_proxy (current tracer):
        # this VariableTracker (and the proxy it wraps) gets reused across
        # every later reference to the same source, via
        # output.variable_tracker_cache. If it's first built while tracing a
        # HOP body (e.g. torch.utils.checkpoint), a sibling HOP subgraph
        # reusing the same source later gets the cached proxy back verbatim
        # but can't reach it via its own tracer's parent chain.
        # See https://github.com/pytorch/pytorch/issues/193194.
        r = wrap_fx_proxy(
            self.tx,
            self.tx.output.root_tracer.create_proxy(
                "call_method",
                "item",
                *proxy_args_kwargs([unspec_var], {}),
            ),
        )
        # type: ignore[attr-defined]
        self.tx.output.tracked_fakes.append(TrackedFake(r.sym_num, self.source, None))

        get_metrics_context().set("tensorify_float_attempt", True, overwrite=True)

        return r

    def wrap_unspecialized_primitive(self, value: Any) -> VariableTracker:
        if self.name in self.tx.output.unspec_variable_map:
            return self.tx.output.unspec_variable_map[self.name]

        # Match the runtime calling convention: codegen passes graph args with
        # pass_arg_as_tensor=True through torch._as_tensor_fullprec.
        wrapped_value = torch._as_tensor_fullprec(value)
        if not isinstance(self.get_source(), RandomValueSource):
            install_guard(self.get_source().make_guard(GuardBuilder.TYPE_MATCH))

        options = {"source": self.get_source()}
        options.update({"raw_value": value})

        example_value = wrap_to_fake_tensor_and_record(
            wrapped_value, tx=self.tx, is_tensor=False, source=self.get_source()
        )
        proxy = self.tx.output.root_tracer.create_graph_input(
            re.sub(r"[^a-zA-Z0-9]+", "_", self.name),
            type(wrapped_value),
            example_value,
            source=self.get_source(),
        )
        cache_real_value_when_export(self.tx, proxy, wrapped_value)

        unspec_var = wrap_fx_proxy_cls(
            UnspecializedPythonVariable,
            tx=self.tx,
            proxy=proxy,
            example_value=example_value,
            subclass_type=None,
            **options,
        )
        # type: ignore[assignment]
        self.tx.output.unspec_variable_map[self.name] = unspec_var
        if not is_constant_source(self.get_source()):
            if self.tx.export and not isinstance(self.get_source(), LocalSource):
                raise AssertionError(
                    f"Dynamo attempts to add additional input during export: value={wrapped_value}, source={self.get_source()}"
                )
            fake_tensor_value = None
            if unspec_var.is_python_constant():
                # TODO: when can this happen?
                example_value = unspec_var.as_python_constant()
            else:
                # type: ignore[attr-defined]
                example_value = unspec_var.proxy.node.meta["example_value"]
            if not is_fake(example_value):
                raise AssertionError(
                    f"Expected fake tensor example_value, got {type(example_value)}"
                )

            fake_tensor_value = example_value
            fake_mode = maybe_get_fake_mode(fake_tensor_value)
            if fake_mode is not self.tx.fake_mode:
                raise AssertionError(
                    f"fake mode ({fake_mode}) from fake tensor metadata doesn't match mode"
                    "({self.tx.fake_mode}) from InstructionTranslator"
                )

            proxy.node.meta["grapharg"] = GraphArg(
                self.get_source(),
                wrapped_value,
                pass_arg_as_tensor=True,
                # type: ignore[arg-type]
                fake_tensor=fake_tensor_value,
                is_tensor=False,
                example_strong_ref=wrapped_value,
            )
        return unspec_var


def _dataclasses_fields_lambda(obj: VariableTracker) -> TupleVariable:
    value = None
    if isinstance(obj, UserDefinedObjectVariable):
        value = obj.value
    else:
        unimplemented(
            gb_type="dataclass fields failure",
            context=f"obj: {obj}; variable type: {type(obj)}",
            explanation=f"Dataclass fields handling fails for {obj}. Expected it to be a user-defined object.",
            hints=[],
        )
    if value is None:
        raise AssertionError("dataclasses.fields requires a non-None value")
    items = []
    # type: ignore[arg-type]
    for field in dataclasses.fields(value):
        source = None
        if obj.source:
            base_src = AttrSource(obj.source, "__dataclass_fields__")
            source = DictGetItemSource(base_src, field.name)
        items.append(UserDefinedObjectVariable(field, source=source))
    # pyrefly: ignore [bad-argument-type]
    return TupleVariable(items)


def _clone_input(
    value: Any, fake_mode: FakeTensorMode | CppFakeTensorMode | None
) -> Any:
    if isinstance(value, torch.Tensor):
        # tensor subclasses will not be converted to FakeTensors and need to be cloned
        if not (
            is_fake_tensor(value)
            or (
                # Is functional tensor fakeified by this instance of Dynamo
                torch._is_functional_tensor(value)
                and maybe_get_fake_mode(value) is fake_mode
            )
            or value.is_nested
        ):
            # NB: ensure strides are preserved
            with unset_fake_temporarily():
                value = clone_input(value)

    return value


def wrap_fx_proxy(
    tx: "InstructionTranslatorBase",
    proxy: Any,
    example_value: Any | None = None,
    subclass_type: type | None = None,
    **options: Any,
) -> VariableTracker:
    kwargs = {
        "tx": tx,
        "proxy": proxy,
        "example_value": example_value,
        "subclass_type": subclass_type,
        **options,
    }
    if subclass_type is None:
        # pyrefly: ignore[bad-argument-type]
        return wrap_fx_proxy_cls(target_cls=TensorVariable, **kwargs)
    else:
        # pyrefly: ignore[bad-argument-type]
        result = wrap_fx_proxy_cls(target_cls=TensorWithTFOverrideVariable, **kwargs)
        # type: ignore[attr-defined]
        result.install_global(tx)
        return result


def cache_real_value_when_export(
    tx: "InstructionTranslatorBase", proxy: Any, example_value: Any
) -> None:
    if tx.export:
        # The legacy behavior for real value cache with subclasses was
        # to perform a clone WITHOUT preserving the subclass.  It's
        # not entirely clear this is what you actually want though.
        with torch._C.DisableTorchFunctionSubclass():
            proxy.tracer.real_value_cache[proxy.node] = _clone_input(
                example_value, tx.fake_mode
            )


# Note: Unfortunate split due to some gross classes existing that subclass TensorVariable
# Should be compositional instead
#
# This is a horribly complicated function that does too many things, to
# explain what it does, let's first talk about the classic usage wrap_fx_proxy
# for a TensorVariable.  There are two primary modes of use:
#
#   1. Wrapping a pre-existing Tensor.  In this case, example_value is set
#      to the pre-existing Tensor.  (Note that this example_value will NOT
#      be the final example_value we put into node.meta['example_value'],
#      instead it is converted into a fake tensor using
#      wrap_to_fake_tensor_and_record and registered as a graph input.)
#
#   2. "Wrapping" the result of some Tensor operation Dynamo traced over. In
#      this case, example_value is None (and we are going to figure it out
#      ourselves using FakeTensors, via get_fake_value, which will run
#      the operation represented by the (singular!) FX node referenced by
#      the passed in proxy.)
#
# The expectation is you end up with a Tensor output, and everything is
# straightforwardly traced into the graph.
#
# In all cases, the returned `TensorVariable` subclass will have an `example_value`
# and that `example_value` must be a `FakeTensor` produced by the currently running
# instance of Dynamo.
#
# Upon closer inspection, you may notice that there are a slurry of non-Tensor
# output cases in handle_traced_output.  What gives?  Well, we sometimes trace operations into the
# graph that don't involve tensors.
#
#   * Some operators return tuples; we need to recursively handle their
#     contents
#
#   * Some operators have side effects that will affect subsequent AOTAutograd
#     tracing but don't otherwise return anything.
#
#   * Some operators return symbolic ints/floats/bools which can go in the
#     graph and be traced (but only if they're actually symbolic!  If they're
#     static you don't want to put them in the graph, which means you
#     shouldn't call this function.)
#
# The common theme is that you only use this function WHEN YOU ARE TRACING
# SOMETHING INTO THE GRAPH.  This is sort of obvious, because you can't call
# this function without a proxy.
def wrap_fx_proxy_cls(
    target_cls: type[VTTypeAlias],
    tx: "InstructionTranslatorBase",
    proxy: Any,
    example_value: Any | None = None,
    subclass_type: type | None = None,
    **options: Any,
) -> VTTypeAlias:
    if example_value is None:
        out: VTTypeAlias = _wrap_fx_proxy(
            target_cls, tx, proxy, example_value, subclass_type, **options
        )
    elif isinstance(example_value, torch.Tensor):
        out = _wrap_fx_preexisting_tensor(
            target_cls, tx, proxy, example_value, subclass_type, **options
        )
    else:
        # This will skip tracing an op and recursively reinvoke wrap_fx_proxy_cls on supported
        # data structures. In essence this just handles tracing some other value which may
        # contain Fake Tensors or is otherwise proxyable.
        # pyrefly: ignore[bad-assignment]
        out = handle_traced_output(
            example_value, tx, proxy, options, subclass_type, target_cls
        )

    if (
        isinstance(
            out,
            (
                torch._dynamo.variables.TensorVariable,
                torch._dynamo.variables.SymNodeVariable,
            ),
        )
        and proxy.node.op != "placeholder"
    ):
        tx.output.current_tracer.record_proxyable_vt(out)
    return out


# This is 1 above (wrapping a preexisting tensor)
def _wrap_fx_preexisting_tensor(
    target_cls: type[VTTypeAlias],
    tx: "InstructionTranslatorBase",
    proxy: torch.fx.Proxy,
    tensor: torch.Tensor,
    subclass_type: type | None = None,
    **options: Any,
) -> VTTypeAlias:
    from ..symbolic_convert import InstructionTranslatorBase

    if not isinstance(tensor, torch.Tensor):
        raise AssertionError(
            f"_wrap_fx_preexisting_tensor expected tensor, got {type(tensor)}"
        )

    if not isinstance(tx, InstructionTranslatorBase):
        raise AssertionError(f"Expected InstructionTranslatorBase, got {type(tx)}")
    if "guards" in options and options["guards"] is not None:
        tx.output.guards.update(options["guards"])

    # Placeholders always carry example_value in node.meta.
    # non-placeholders always have no example_value in node.meta
    if proxy.node.op == "placeholder":
        if "example_value" not in proxy.node.meta:
            raise AssertionError(
                f"placeholder {proxy} doesn't have 'example_value' in node.meta"
            )
    else:
        if "example_value" in proxy.node.meta:
            raise AssertionError(f"{proxy.node.meta['example_value']}")

    # See NOTE: [Deferring tensor pack/unpack hooks until runtime]
    with torch._dynamo.utils._disable_saved_tensors_hooks_during_tracing():
        # Handle recursive calls here
        if maybe_get_fake_mode(tensor) is tx.fake_mode:
            pass
        else:
            cache_real_value_when_export(tx, proxy, tensor)
            if tx.export:
                # The legacy behavior for real value cache with subclasses was
                # to perform a clone WITHOUT preserving the subclass.  It's
                # not entirely clear this is what you actually want though.
                with torch._C.DisableTorchFunctionSubclass():
                    # type: ignore[attr-defined]
                    proxy.tracer.real_value_cache[proxy.node] = _clone_input(
                        tensor, tx.fake_mode
                    )
            # NB: If we're ignoring subclass, then the expectation is you will
            # take the returned TensorVariable and wrap it into a more
            # accurate TensorVariable that is able to track subclass-ness;
            # otherwise this is wrong!
            kwargs = {
                "is_tensor": target_cls
                in (TensorVariable, TensorWithTFOverrideVariable),
            }
            if "source" not in options:
                raise AssertionError("source must be provided in options")
            if options["source"] is None:
                raise AssertionError("source must not be None in options")
            kwargs["source"] = options["source"]
            # pyrefly: ignore [missing-argument]
            tensor = wrap_to_fake_tensor_and_record(tensor, tx=tx, **kwargs)

        if tensor.device.type != "meta" and (
            maybe_get_fake_mode(tensor) is not tx.fake_mode
        ):
            raise InternalTorchDynamoError(
                "`tensor` needs to be a `FakeTensor`"
                f"wrapped by this instance of Dynamo. Found: {tensor}"
            )

    return construct_tensor_variable(
        target_cls, tx, proxy, tensor, subclass_type, options
    )


# This is 2 in the above comment (wrapping the output of a traced op)
def _wrap_fx_proxy(
    target_cls: type[VTTypeAlias],
    tx: "InstructionTranslatorBase",
    proxy: torch.fx.Proxy,
    example_value: Any | None = None,
    subclass_type: type | None = None,
    **options: Any,
) -> VTTypeAlias:
    from ..symbolic_convert import InstructionTranslatorBase

    if not isinstance(tx, InstructionTranslatorBase):
        raise AssertionError(f"Expected InstructionTranslatorBase, got {type(tx)}")
    if "guards" in options and options["guards"] is not None:
        tx.output.guards.update(options["guards"])

    if "example_value" in proxy.node.meta:
        raise AssertionError(f"{proxy.node.meta['example_value']}")

    # See NOTE: [Deferring tensor pack/unpack hooks until runtime]
    with torch._dynamo.utils._disable_saved_tensors_hooks_during_tracing():
        # with preserve_rng_state():
        # only allow_non_graph_fake in this instance because we handle the non-fake
        # cases properly below.
        example_value = get_fake_value(proxy.node, tx, allow_non_graph_fake=True)

    # pyrefly: ignore[bad-return]
    return handle_traced_output(
        # type: ignore[arg-type]
        example_value,
        tx,
        proxy,
        options,
        subclass_type,
        target_cls,
    )


# This handles wrapping of the output of an op traced into the graphs
def handle_traced_output(
    example_value: Any,
    tx: "InstructionTranslatorBase",
    proxy: torch.fx.Proxy,
    options: dict[str, Any],
    subclass_type: type | None,
    target_cls: type[VTTypeAlias],
) -> VariableTracker:
    import torch._functorch.vmap
    import torch._subclasses.fake_tensor
    import torch._utils

    if isinstance(example_value, torch.Tensor):
        # Check if the result is a sparse tensor -
        # We generally don't support sparse tensor so better to graph break here
        if is_sparse_any(example_value) and (
            not tx.export or not config.capture_sparse_compute
        ):
            # Avoid calling str() on FakeTensors with unbacked symints as it triggers
            # _tensor_str machinery which can cause GuardOnDataDependentSymNode errors
            context = f"sparse tensor with layout={example_value.layout}, shape={example_value.shape}"
            unimplemented(
                gb_type="Attempted to wrap sparse Tensor with VariableTracker",
                context=context,
                explanation="torch.compile does not support sparse Tensors with VariableTracker",
                hints=[*graph_break_hints.SPARSE_TENSOR],
            )
        var = construct_tensor_variable(
            target_cls, tx, proxy, example_value, subclass_type, options
        )
        # NOTE: [Side effect tracking for newly constructed tensor]
        # For newly constructed objects that have mutable attributes, we usually
        # construct their VariableTracker via `track_object_new`, but since
        # tensor variable construction is a bit different, we handle them
        # specially here. This ensures that codegen will actually generate the
        # attribute mutations on this tensor.
        #
        # NOTE we pass a dummy object as the `item` argument to avoid
        # constructing a dummy _tensor_ object. The object isn't used for
        # newly constructed VTs anyways.
        if not isinstance(var, VariableTracker):
            raise AssertionError(f"Expected VariableTracker, got {type(var)}")
        tx.output.side_effects._track_obj(
            proxy, var, mutation_type_cls=AttributeMutationNew
        )
        return var
    elif (
        hasattr(proxy.node.target, "__name__")
        and proxy.node.target.__name__ == "set_state"
        # type: ignore[attr-defined]
        and isinstance(proxy.node.target.__self__, torch._C.Generator)
        or proxy.node.target is torch.random.set_rng_state
    ):
        if type(proxy.node.target) is str:
            raise AssertionError("proxy.node.target must not be a string")
        # pyrefly: ignore[bad-argument-type]
        return TorchInGraphFunctionVariable(proxy.node.target)
    elif (
        proxy.node.target is torch._C._DisableFuncTorch
        or proxy.node.target is torch.cuda._is_in_bad_fork
    ):
        return UserDefinedObjectVariable(example_value)
    elif istype(example_value, torch.Size) and all(
        isinstance(x, int) for x in example_value
    ):
        sizes = [ConstantVariable.create(x) for x in example_value]
        return SizeVariable(sizes, **options)
    elif isinstance(example_value, (tuple, list)):
        set_example_value(proxy.node, example_value)
        output_tensor_counts = collections.Counter(
            id(value)
            for value in torch.utils._pytree.tree_leaves(example_value)
            if isinstance(value, torch.Tensor)
        )
        input_tensor_ids = {
            id(value)
            for input_node in proxy.node.all_input_nodes
            for value in torch.utils._pytree.tree_leaves(
                input_node.meta.get("example_value")
            )
            if isinstance(value, torch.Tensor)
        }
        unpacked = []
        for i, val in enumerate(example_value):
            if val is None:
                # nn.MultiheadAttention() can return None, see issue #175
                unpacked.append(
                    ConstantVariable.create(None, **options),
                )
            else:
                proxy_i = proxy.tracer.create_proxy(
                    kind="call_function",
                    target=operator.getitem,
                    args=(proxy, i),
                    kwargs={},
                )

                if "source" in options:
                    # This path should only trigger for list stealing, so it's
                    # safe to use `GetItemSource`.
                    if not isinstance(example_value, list):
                        raise AssertionError(
                            f"Expected list for source path, got {type(example_value)}"
                        )
                    source = options["source"]
                    options_i = options.copy()
                    options_i["source"] = GetItemSource(
                        base=source,
                        index=i,
                        index_is_slice=False,
                    )
                else:
                    # use the same options object as parent
                    options_i = options

                # WARNING: this assumes the same target_cls as this tuple/list call
                item = wrap_fx_proxy_cls(
                    # pyrefly: ignore[bad-argument-type]
                    target_cls=target_cls,
                    tx=tx,
                    proxy=proxy_i,
                    example_value=val,
                    **options_i,
                )
                if not isinstance(item, VariableTracker):
                    raise AssertionError(f"Expected VariableTracker, got {type(item)}")
                # Direct sourceless Tensor children with unique wrapper identities
                # can replay attrs independently. Leave repeated Tensor objects and
                # exact input Tensor objects untracked so setattr graph breaks.
                if (
                    isinstance(val, torch.Tensor)
                    and item.is_tensor()
                    and item.source is None
                    and output_tensor_counts[id(val)] == 1
                    and id(val) not in input_tensor_ids
                ):
                    tx.output.side_effects._track_obj(
                        proxy_i, item, mutation_type_cls=AttributeMutationNew
                    )
                unpacked.append(item)
        if isinstance(example_value, torch.Size):
            # NB: Keep the old proxy around.  See SizeVariable for an
            # explanation why
            return SizeVariable(unpacked, proxy, **options)
        elif istype(example_value, tuple):
            return TupleVariable(unpacked, **options)
        elif istype(example_value, (list, immutable_list)):
            return ListVariable(unpacked, **options)
        else:
            if not is_namedtuple(example_value):
                raise AssertionError(
                    f"expected namedtuple or structseq but got {type(example_value)}"
                )
            return UserDefinedTupleVariable.get_vt_cls(type(example_value))(
                example_value,
                items=unpacked,
                # options may carry mutation_type; default matches the old
                # sourceless tuple_vt.
                **{"mutation_type": ValueMutationNew(), **options},  # type: ignore[arg-type]
            )
    elif example_value is None or proxy.node.target is torch.manual_seed:
        return ConstantVariable.create(None, **options)
    elif isinstance(example_value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        tx.output.current_tracer.track_produced_symints(example_value, proxy)
        set_example_value(proxy.node, example_value)
        return SymNodeVariable.create(tx, proxy, example_value, **options)
    elif (
        isinstance(example_value, torch.Stream)
        and proxy.node.target is get_external_object_by_index
    ) or proxy.node.target in [
        device_interface.current_stream
        for _, device_interface in get_registered_device_interfaces()
    ]:
        set_example_value(proxy.node, example_value)
        index = None
        if proxy.node.target is get_external_object_by_index:
            index = proxy.node.args[0]
        # type: ignore[arg-type]
        return StreamVariable(proxy, example_value, index, **options)
    elif (
        isinstance(example_value, torch.Event)
        and proxy.node.target is get_external_object_by_index
    ) or proxy.node.target in [
        device_interface.current_stream
        for _, device_interface in get_registered_device_interfaces()
    ]:
        index = None
        if proxy.node.target is get_external_object_by_index:
            index = proxy.node.args[0]
        set_example_value(proxy.node, example_value)
        # type: ignore[arg-type]
        return EventVariable(proxy, example_value, index, **options)
    elif (
        inspect.isclass(proxy.node.target)
        and issubclass(proxy.node.target, torch.Event)
    ) or proxy.node.target in [
        device_interface.Event
        for _, device_interface in get_registered_device_interfaces()
    ]:
        set_example_value(proxy.node, example_value)
        return EventVariable(proxy, example_value, None, **options)
    elif proxy.node.target == "query" and proxy.node.op == "call_method":
        set_example_value(proxy.node, example_value)
        return ConstantVariable.create(example_value, **options)
    elif (
        example_value is not None
        and isinstance(example_value, torch.Event)
        and proxy.node.target == "record_event"
        and proxy.node.op == "call_method"
    ):
        set_example_value(proxy.node, example_value)
        return EventVariable(proxy, example_value, None, **options)
    elif isinstance(example_value, int) and (
        proxy.node.target
        in [
            torch.sym_int,
            torch.sym_max,
            torch.sym_min,
            getattr,
            operator.getitem,
            torch._utils._element_size,
            torch.seed,
            operator.mod,
            torch._functorch.vmap._validate_and_get_batch_size,
            torch._functorch.predispatch._vmap_increment_nesting,
            torch._functorch.predispatch._vmap_decrement_nesting,
            # some mac builds are missing torch.distributed.get_rank()
            getattr(torch.distributed, "get_rank", _missing),
            getattr(torch.distributed, "get_world_size", _missing),
            # This always wants to be in the graph, even if the constraint
            # results in a constant int
            torch._constrain_as_size,
        ]
        or (
            # TODO: this is a little sus, because we didn't check what the self is
            proxy.node.op == "call_method"
            and proxy.node.target in {"bit_length", "__index__"}
        )
    ):
        set_example_value(proxy.node, example_value)
        return ConstantVariable.create(example_value, **options)
    elif isinstance(example_value, torch.backends.cuda.SDPAParams):
        from .sdpa import SDPAParamsVariable

        set_example_value(proxy.node, example_value)
        return SDPAParamsVariable(proxy, **options)
    elif isinstance(example_value, bool) and (
        proxy.node.target
        in [
            torch._C._are_functorch_transforms_active,
            torch._C._functorch.is_batchedtensor,
            torch.backends.cuda.is_flash_attention_available,
            torch.backends.cuda.can_use_flash_attention,
            torch.backends.cuda.can_use_efficient_attention,
            torch._C._get_cudnn_sdp_enabled,
            torch._C._get_flash_sdp_enabled,
            torch._C._get_mem_efficient_sdp_enabled,
            torch._C._get_math_sdp_enabled,
            torch._C._get_overrideable_sdp_enabled,
            torch._C._is_autocast_available,
            "is_integer",
        ]
        + list(supported_const_comparison_op_values.keys())
    ):
        set_example_value(proxy.node, example_value)
        return ConstantVariable.create(example_value, **options)
    elif isinstance(example_value, (int, float, bool)) and (
        proxy.node.target is call_torchbind
        or proxy.node.target is flat_apply
        or (proxy.node.op == "call_method" and proxy.node.target == "item")
    ):
        set_example_value(proxy.node, example_value)
        return ConstantVariable.create(example_value, **options)
    elif isinstance(example_value, float) or proxy.node.target in ["hex", "__round__"]:
        set_example_value(proxy.node, example_value)
        return ConstantVariable.create(example_value, **options)
    elif isinstance(example_value, torch._library.fake_class_registry.FakeScriptObject):
        # example_value is already a FakeScriptObject (e.g. returned by getitem
        # on a container whose fake kernel returns a FakeScriptObject).  No need
        # to convert it — just wrap the proxy directly.
        return CustomClassObjectVariable.create(
            proxy,
            example_value,
            tx=tx,
        )
    elif is_custom_class(type(example_value)):
        # This is for handling opaque objects in custom ops
        if is_opaque_constant_type(type(example_value)):
            return CustomClassObjectVariable.create(
                example_value,  # pyrefly: ignore[bad-argument-type]
                example_value,
                tx=tx,
            )
        fake_script_obj = torch._library.fake_class_registry.maybe_to_fake_obj(
            tx.output.fake_mode, example_value
        )
        return CustomClassObjectVariable.create(
            proxy,
            fake_script_obj,
            tx=tx,
        )
    else:
        unimplemented(
            gb_type="torch.* op returned non-Tensor",
            context=f"example_value type: {typestr(example_value)}; op: {proxy.node.op}; target: {proxy.node.target}",
            explanation="torch.* ops that return a non-Tensor cannot be traced into the Dynamo FX graph output",
            hints=[],
        )


def infer_subclass_type(value: T) -> type[T] | None:
    if type(value) in (
        torch.Tensor,
        torch.nn.Parameter,
        torch._subclasses.fake_tensor.FakeTensor,
        torch._subclasses.functional_tensor.FunctionalTensor,
    ) or is_traceable_wrapper_subclass(value):
        # Ordinarily, we would fakeify a tensor so that it can get dynamic
        # shapes and be computed on without triggering actual operations.
        # However, how can we fakeify a tensor subclass?  Ordinary
        # inheritance (nor multiple inheritance) won't work.
        #
        # Instead, our plan is to *manually simulate* the tensor subclass
        # inheriting from a fake tensor with dynamo.  This means our
        # data representation for a tensor subclass will be a fake tensor
        # + tensor subclass type + any extra data the subclass may have
        # been storing on the tensor.  Because all Python accesses are
        # mediated through TensorWithTFOverrideVariable, we can ensure
        # that we dispatch differently, e.g., according to
        # __torch_function__
        #
        # To simplify things for now, the __dict__ tracking bits haven't
        # been implemented yet, but they can be added into this design at
        # a later point in time.
        return None
    else:
        return type(value)


def get_specialized_props(
    target_cls: Any,
    tx: "InstructionTranslatorBase",
    example_value: Any,
    subclass_type: type | None,
) -> TensorSpecializedProps:
    specialized_props = target_cls.specialize(example_value)
    # TODO: not sure about this fake mode test
    if (
        is_fake_tensor(example_value)
        and maybe_get_fake_mode(example_value) is tx.fake_mode
    ):
        if subclass_type:
            tensor_type = subclass_type
        elif isinstance(example_value, torch.nn.Parameter):
            tensor_type = torch.nn.Parameter
        elif isinstance(example_value, torch.nn.Buffer):
            tensor_type = torch.nn.Buffer
        else:
            tensor_type = torch.Tensor
        specialized_props["class_type"] = tensor_type

    return specialized_props


def construct_tensor_variable(
    target_cls: type[VTTypeAlias],
    tx: "InstructionTranslatorBase",
    proxy: torch.fx.Proxy,
    example_value: Any,
    subclass_type: type | None,
    options: dict[str, Any],
) -> VTTypeAlias:
    """
    Actually construct a tensor variable after all the pre-processing from
    wrapping a pre-existing or newly created tensor value.
    """
    # NB: In most (all?) cases, this does not actually do a clone.
    # (WARNING: this means that if we mutate metadata on the fake
    # tensor, the stored example value will update too!)
    example_value = _clone_input(example_value, tx.fake_mode)
    set_example_value(proxy.node, example_value)
    # We bind the unbacked symints in sizes/trdies of tensor lazily.
    # So that subgraphs can access the unbacked symbol's proxy in parent graph
    # when lifting unbacked symbols of input tensors to subgraph inputs.
    # We do it lazily because the tensor may not be used in subgraphs.
    if proxy.node.op != "placeholder":
        tx.output.current_tracer.track_produced_symints(example_value, proxy)
    options.update(get_specialized_props(target_cls, tx, example_value, subclass_type))
    # pyrefly: ignore [bad-argument-count]
    return target_cls(proxy, **options)


def get_automatic_dynamic_shapes_mark_as() -> DimDynamic:
    if config.automatic_dynamic_shapes_mark_as == "dynamic":
        return DimDynamic.DYNAMIC
    elif config.automatic_dynamic_shapes_mark_as == "unbacked":
        return DimDynamic.UNBACKED
    else:
        raise ValueError(
            f"invalid automatic_dynamic_shapes_mark_as = {config.automatic_dynamic_shapes_mark_as}"
        )


# Each entry is (pattern, dim) where dim is None for "all dims" or an int
# for a single dim. The optional ":N" suffix on a source list entry restricts
# the match to dim N of the matched tensor. List the same source multiple
# times (e.g. "L['x']:0, L['x']:2") to target multiple specific dims.
_DYNAMIC_SOURCES: list[tuple[str, int | None]] | None = None
_DYNAMIC_SOURCES_CONFIG_HASH: int | None = None

_DIM_SUFFIX_RE: re.Pattern[str] = re.compile(r"^(.+):(\d+)$")


def _parse_source_entry(entry: str) -> tuple[str, int | None]:
    """Parse a source list entry into (pattern, dim).

    Entries may end with an optional ``:N`` suffix where ``N`` is a literal
    non-negative integer (the dim portion is not part of the name regex).
    """
    m = _DIM_SUFFIX_RE.match(entry)
    if m:
        return m.group(1), int(m.group(2))
    return entry, None


def get_dynamic_sources() -> list[tuple[str, int | None]]:
    global _DYNAMIC_SOURCES, _DYNAMIC_SOURCES_CONFIG_HASH

    current_hash = hash(torch.compiler.config.dynamic_sources)

    # If we have already calculated the sources and the config hasn't changed, return cached result
    if _DYNAMIC_SOURCES is not None and _DYNAMIC_SOURCES_CONFIG_HASH == current_hash:
        return _DYNAMIC_SOURCES

    # Config has changed or first time, (re)calculate the sources
    _DYNAMIC_SOURCES = [
        _parse_source_entry(s)
        for s in torch.compiler.config.dynamic_sources.replace(" ", "").split(",")
        if s
    ]
    _DYNAMIC_SOURCES_CONFIG_HASH = current_hash

    return _DYNAMIC_SOURCES


def _match_source_list(
    sources: list[tuple[str, int | None]], source_name: str, dim: int | None
) -> str | None:
    """Return the matching entry, pretty printed, or None if nothing matches.

    Unlike the ``is_*_source`` wrappers this does not log, so it is safe to call
    when merely resolving precedence between the source lists.
    """
    for pattern, pat_dim in sources:
        if pattern == source_name or re.match(pattern, source_name):
            if dim is None or pat_dim is None or pat_dim == dim:
                return pattern if pat_dim is None else f"{pattern}:{pat_dim}"
    return None


def is_dynamic_source(source_name: str, dim: int | None = None) -> bool:
    """Check whether ``source_name`` is in the dynamic-sources list.

    If ``dim`` is None, returns True if any entry matches the source
    name (regardless of any per-dim qualifier). This is the right semantics for
    callers that ask "is this source dynamic at all?" (e.g. the static-shapes
    early return, or non-tensor int sources which have no dim).

    If ``dim`` is given, returns True only when a matching entry either has no
    dim qualifier ("all dims dynamic") or its dim qualifier equals ``dim``.
    """
    entry = _match_source_list(get_dynamic_sources(), source_name, dim)
    if entry is None:
        return False
    log.debug(
        "%s was marked dynamic due to dynamic-sources entry: %s", source_name, entry
    )
    symbolic_shape_log.info(
        "%s was marked dynamic due to dynamic-sources entry: %s", source_name, entry
    )
    return True


def record_automatic_dynamic(
    tx: "InstructionTranslatorBase", name: str, e: torch.Tensor
) -> FrameStateSizeEntry:
    # This mimics stride inference algorithm in _create_symbolic_sizes_strides_storage_offset
    ex_size = e.size()
    if not is_sparse_any(e):
        ex_stride = e.stride()
        dim = e.dim()

        stride = [None] * dim
        pending = [(ex_stride[i], -i) for i in range(dim)]
        pending.sort(key=_nested_int_aware_sort)
        candidates = {}
        for i_stride, neg_i in pending:
            i = -neg_i
            # pyrefly: ignore [unsupported-operation]
            stride[i] = candidates.get(i_stride, i_stride)
            # pyrefly: ignore [no-matching-overload]
            candidates.setdefault(i_stride * ex_size[i], InferStride(i))
    else:
        # pyrefly: ignore [implicit-any]
        stride = []

    return process_automatic_dynamic(
        # type: ignore[arg-type]ks
        tx,
        name,
        # type: ignore[arg-type]
        FrameStateSizeEntry.make_tensor(tuple(ex_size), tuple(stride)),
    )


# Same per-dim suffix syntax as _DYNAMIC_SOURCES: optional ":N" restricts the
# match to dim N of the matched tensor.
_UNBACKED_SOURCES: list[tuple[str, int | None]] | None = None
_UNBACKED_SOURCES_CONFIG_HASH: int | None = None


def get_unbacked_sources() -> list[tuple[str, int | None]]:
    global _UNBACKED_SOURCES, _UNBACKED_SOURCES_CONFIG_HASH

    current_hash = hash(torch.compiler.config.unbacked_sources)

    # If we have already calculated the sources and the config hasn't changed, return cached result
    if _UNBACKED_SOURCES is not None and _UNBACKED_SOURCES_CONFIG_HASH == current_hash:
        return _UNBACKED_SOURCES

    # Config has changed or first time, (re)calculate the sources
    _UNBACKED_SOURCES = [
        _parse_source_entry(s)
        for s in torch.compiler.config.unbacked_sources.replace(" ", "").split(",")
        if s
    ]
    _UNBACKED_SOURCES_CONFIG_HASH = current_hash

    return _UNBACKED_SOURCES


def is_unbacked_source(source_name: str, dim: int | None = None) -> bool:
    """Check whether ``source_name`` is in the unbacked-sources list.

    See :func:`is_dynamic_source` for the ``dim`` argument semantics.
    """
    entry = _match_source_list(get_unbacked_sources(), source_name, dim)
    if entry is None:
        return False
    log.debug(
        "%s was marked unbacked due to unbacked-sources entry: %s", source_name, entry
    )
    return True


# Same per-dim suffix syntax as _DYNAMIC_SOURCES: optional ":N" restricts the
# match to dim N of the matched tensor.
_STATIC_SOURCES: list[tuple[str, int | None]] | None = None
_STATIC_SOURCES_CONFIG_HASH: int | None = None


def get_static_sources() -> list[tuple[str, int | None]]:
    global _STATIC_SOURCES, _STATIC_SOURCES_CONFIG_HASH

    current_hash = hash(torch.compiler.config.static_sources)

    # If we have already calculated the sources and the config hasn't changed, return cached result
    if _STATIC_SOURCES is not None and _STATIC_SOURCES_CONFIG_HASH == current_hash:
        return _STATIC_SOURCES

    # Config has changed or first time, (re)calculate the sources
    _STATIC_SOURCES = [
        _parse_source_entry(s)
        for s in torch.compiler.config.static_sources.replace(" ", "").split(",")
        if s
    ]
    _STATIC_SOURCES_CONFIG_HASH = current_hash

    return _STATIC_SOURCES


def is_static_source(source_name: str, dim: int | None = None) -> bool:
    """Check whether ``source_name`` is in the static-sources list.

    Precedence against the dynamic-/unbacked-sources lists is resolved by the
    callers, which check static-sources first.

    See :func:`is_dynamic_source` for the ``dim`` argument semantics.
    """
    entry = _match_source_list(get_static_sources(), source_name, dim)
    if entry is None:
        return False
    log.debug(
        "%s was marked static due to static-sources entry: %s", source_name, entry
    )
    symbolic_shape_log.info(
        "%s was marked static due to static-sources entry: %s", source_name, entry
    )
    return True


# Cache for the parsed `torch.compiler.config.dynamic_values` config.
_DYNAMIC_VALUES: set[int] | None = None
_DYNAMIC_VALUES_CONFIG_HASH: int | None = None


def get_dynamic_values() -> set[int]:
    global _DYNAMIC_VALUES, _DYNAMIC_VALUES_CONFIG_HASH

    current_hash = hash(torch.compiler.config.dynamic_values)

    if _DYNAMIC_VALUES is not None and _DYNAMIC_VALUES_CONFIG_HASH == current_hash:
        return _DYNAMIC_VALUES

    _DYNAMIC_VALUES = {
        int(s)
        for s in torch.compiler.config.dynamic_values.replace(" ", "").split(",")
        if s
    }
    _DYNAMIC_VALUES_CONFIG_HASH = current_hash

    return _DYNAMIC_VALUES


def is_dynamic_value(value: int) -> bool:
    """Return True if ``value`` matches an entry in the dynamic-values list."""
    dynamic_values = get_dynamic_values()
    if not dynamic_values:
        return False
    if isinstance(value, bool):
        raise TypeError(
            f"is_dynamic_value got a bool ({value}); callers must pass an int"
        )
    return value in dynamic_values


def _is_batch_invariant_auto_target_source(
    source: Source, tx: "InstructionTranslatorBase"
) -> bool:
    """True when `source` is a forward input (a local argument or an element of
    one) rather than an nn.Module attribute, parameter or buffer, a global, a
    closure, or a view base. After a graph break, every local live across it is
    an input of the resume frame, so a tensor held in one (e.g. `b = self.buf`)
    counts as an input there."""
    if isinstance(source, AttrSource) and source.member == "_base":
        return False
    local_name = get_local_source_name(source, only_allow_input=True)
    if local_name is None:
        return False
    guard_source = source.guard_source
    if (
        guard_source.is_specialized_nn_module()
        or guard_source.is_unspecialized_nn_module()
        or guard_source.is_fsdp_module()
        or is_from_unspecialized_param_buffer_source(source)
    ):
        return False
    # An FSDP-managed module keeps its own LOCAL source, so reads such as
    # type(m).x or m.__dict__[k] on it carry no module guard source.
    root = tx.output.root_tx.f_locals.get(local_name)
    return not isinstance(root, torch.nn.Module)


# Performs automatic dynamic dim determination.
# Returns a SymbolicContext
def _automatic_dynamic(
    e: Any,
    tx: "InstructionTranslatorBase",
    source: Source,
    static_shapes: bool,
    outer_only: bool = False,
    tensor_spec: TensorSpec | None = None,
    _is_subclass_inner: bool = False,
) -> SymbolicContext:
    from ..decorators import _dim_range_to_value_ranges, _get_dim_range

    # strided NT not supported
    if e.is_nested and not isinstance(
        e, torch.nested._internal.nested_tensor.NestedTensor
    ):
        unimplemented(
            gb_type="Encountered strided NestedTensor in automatic dynamic dim determination",
            context="",
            explanation="torch.compile does not support strided NestedTensor",
            hints=[],
        )

    name = source.name
    prior_policy = tx.output.tracing_context.tensor_to_context.get(e, None)
    shape_env_to_source_to_symbol_cache = (
        prior_policy.shape_env_to_source_to_symbol_cache if prior_policy else {}
    )

    # Get base context if the tensor is a view
    view_base_context: SymbolicContext | None = None
    if e._is_view():
        base_source = AttrSource(source, "_base")
        view_base_context = _automatic_dynamic(e._base, tx, base_source, static_shapes)

    if is_traceable_wrapper_subclass(e) and not outer_only:
        # Get symbolic context for outer tensor
        outer_context = _automatic_dynamic(
            e, tx, source, static_shapes, outer_only=True
        )
        if not isinstance(outer_context, StatefulSymbolicContext):
            raise AssertionError(
                f"Expected StatefulSymbolicContext, got {type(outer_context)}"
            )

        # Get symbolic contexts for inner tensors
        inner_contexts = {}  # mapping from attr -> symbolic context
        attrs, _ = type(e).__tensor_flatten__(e)
        for attr in attrs:
            match getattr(e, attr):
                case torch.Tensor() as inner_value:
                    inner_source = AttrSource(source, attr)
                    inner_contexts[attr] = _automatic_dynamic(
                        inner_value,
                        tx,
                        inner_source,
                        static_shapes,
                        _is_subclass_inner=True,
                    )
                case CustomClassBase():
                    pass
                case unexpected:
                    raise AssertionError(
                        f"expected Tensor or CustomClassBase, got {type(unexpected)}"
                    )

        return SubclassSymbolicContext(
            dynamic_sizes=outer_context.dynamic_sizes,
            dynamic_strides=outer_context.dynamic_strides,
            constraint_sizes=outer_context.constraint_sizes,
            constraint_strides=outer_context.constraint_strides,
            view_base_context=view_base_context,
            tensor_source=outer_context.tensor_source,
            shape_env_to_source_to_symbol_cache=outer_context.shape_env_to_source_to_symbol_cache,
            hint_overrides=outer_context.hint_overrides,
            unbacked_bounds=outer_context.unbacked_bounds,
            inner_contexts=inner_contexts,
            track_outer_size_stride=not isinstance(
                e, torch.nested._internal.nested_tensor.NestedTensor
            ),
        )

    # We preserve the dynamism of inputs. For example, when users call
    # make_fx(torch.cond, tracing_mode="symbolic")(*args), inputs have SymInt sizes.
    from torch.fx.experimental.symbolic_shapes import has_guarding_hint, is_nested_int

    if any(isinstance(s, SymInt) and not is_nested_int(s) for s in e.size()):

        def _classify_symint(s: object) -> DimDynamic:
            if not isinstance(s, SymInt):
                return DimDynamic.STATIC
            if not has_guarding_hint(s):
                return DimDynamic.UNBACKED
            return DimDynamic.DYNAMIC

        return StatefulSymbolicContext(
            dynamic_sizes=[_classify_symint(s) for s in e.size()],
            dynamic_strides=[DimDynamic.INFER_STRIDE] * e.dim(),
            constraint_sizes=[None] * e.dim(),
            constraint_strides=[None] * e.dim(),
            view_base_context=view_base_context,
            tensor_source=source,
            shape_env_to_source_to_symbol_cache=shape_env_to_source_to_symbol_cache,
        )

    # Fast path: when the tensor must be static (and not in the dynamic-source
    # whitelist), short-circuit to a fully-STATIC StatefulSymbolicContext.
    # Important: this must run BEFORE record_automatic_dynamic so that PGO
    # frame_state is not polluted by sizes of tensors we are forcing static
    # (e.g. nn.Parameter shapes when force_parameter_static_shapes=True).
    # Otherwise PGO would later "learn" those dims as dynamic and bypass the
    # progressive PGO warm-up that consumers (e.g. test_pgo_dynamic_params) rely on.
    if (
        config._dynamic_shapes_spec is None
        and static_shapes
        and not is_dynamic_source(name)
    ):
        return StatefulSymbolicContext(
            dynamic_sizes=[DimDynamic.STATIC] * e.dim(),
            dynamic_strides=[DimDynamic.INFER_STRIDE] * e.dim(),
            constraint_sizes=[None] * e.dim(),
            constraint_strides=[None] * e.dim(),
            view_base_context=view_base_context,
            tensor_source=source,
            shape_env_to_source_to_symbol_cache=shape_env_to_source_to_symbol_cache,
        )

    # Prep for automatic dynamic
    frame_state_entry = record_automatic_dynamic(tx, name, e)

    # TODO: index export_constraints ahead of time so we don't have to
    # do a linear scan every time here
    t_id = id(e)
    # pyrefly: ignore [implicit-any]
    dim2constraint = {}

    def update_dim2constraint(
        dim: int, constraint_range: "StrictMinMaxConstraint", name: str
    ) -> None:
        if dim in dim2constraint:
            from torch.fx.experimental.symbolic_shapes import StrictMinMaxConstraint

            old_constraint_range, old_name = dim2constraint[dim]
            new_constraint_range = StrictMinMaxConstraint(
                vr=constraint_range.vr & old_constraint_range.vr,
                warn_only=False,
            )
            # It is possible for (non-None) old_name and name to be different
            # but this will only happen the corresponding Dims can be derived equal.
            new_name = old_name or name
            dim2constraint[dim] = new_constraint_range, new_name
        else:
            dim2constraint[dim] = constraint_range, name

    from torch.export.dynamic_shapes import _RelaxedConstraint

    if tx.output.export_constraints is not None:
        # type: ignore[iterable]
        for constraint in tx.output.export_constraints:
            if isinstance(constraint, _RelaxedConstraint):
                continue
            if constraint.t_id == t_id:
                update_dim2constraint(
                    constraint.dim, constraint.constraint_range, constraint.name
                )

    if config._dynamic_shapes_spec is not None:
        return _symbolic_context_from_shapes_spec(
            e,
            source,
            tensor_spec,
            view_base_context,
            shape_env_to_source_to_symbol_cache,
        )

    dynamic_sizes = []
    dynamic_strides = []
    constraint_sizes = []
    constraint_strides = []
    specialize_on = []

    import torch._inductor.config as inductor_config

    from ..compiled_autograd import in_compiled_autograd_region

    # torch.export ignores batch_invariant and mark_batch_invariant. The legacy
    # strict capture sets tx.output.export, the others only is_exporting().
    exporting = tx.output.export or torch.compiler.is_exporting()
    explicit_bi_dims = (
        () if exporting else getattr(e, "_dynamo_batch_invariant_dims", ())
    )
    auto_bi_dim0 = (
        inductor_config.batch_invariant
        and not exporting
        and not _is_subclass_inner
        and not isinstance(e, torch.nn.Parameter)
        and not is_traceable_wrapper_subclass(e)
        and e.dim() > 0
        and e.size()[0] > 0
        and not static_shapes
        and not in_compiled_autograd_region
        and not is_constant_source(source)
        and _is_batch_invariant_auto_target_source(source, tx)
    )
    ctx_hint_overrides: dict[int, int] = {}
    tensor_hint_overrides = getattr(e, "_dynamo_hint_overrides", {})
    bi_hints = getattr(e, "_dynamo_batch_invariant_hints", {})
    existing_unbacked_bounds = getattr(e, "_dynamo_unbacked_bounds", None)
    ctx_unbacked_bounds: dict[int, tuple[int | None, int | None]] | None = (
        dict(existing_unbacked_bounds) if existing_unbacked_bounds is not None else None
    )

    for i in range(e.dim()):
        # NB: mark dynamic has precedence over static
        marked_strict_unbacked = i in getattr(e, "_dynamo_strict_unbacked_indices", ())
        marked_unbacked = i in getattr(e, "_dynamo_unbacked_indices", ())
        marked_dynamic = i in getattr(e, "_dynamo_dynamic_indices", ())
        if marked_dynamic:
            symbolic_shape_log.info("marking %s as dynamic (from mark_dynamic)", name)
        marked_weak_dynamic = i in getattr(
            e, "_dynamo_weak_dynamic_indices", ()
        ) or i in getattr(e, "_dynamo_propagated_dynamic_indices", ())
        marked_static = i in getattr(e, "_dynamo_static_indices", ())

        specialize_on.append(getattr(e, "_specialize_on", {}).get(i, []))

        # Reflect the user directive in the frame_state
        # For dynamic, apply None always

        normalized_source_name = normalize_source_name(source.name)

        if marked_dynamic or (
            _is_dim_dynamic_from_source_dynamism(source, normalized_source_name, i)
        ):
            # TODO: This can be batched
            # TODO: Doing this here is kind of sus, maybe better to set this
            # up when we initially created the FrameStateSizeEntry to bong
            # into the mutable state
            log.debug("automatic dynamic %s marked dynamic", name)
            mark_size = [auto_unset] * e.dim()
            # pyrefly: ignore [unsupported-operation]
            mark_size[i] = auto_dynamic
            # pyrefly: ignore [bad-argument-type]
            frame_state_entry |= FrameStateSizeEntry.make_size(size=mark_size)

        # NB: both static and dynamic have precedence over
        automatic_dynamic_size = (
            config.automatic_dynamic_shapes and frame_state_entry.is_size_dynamic(i)
        )
        # NB: previously, if size was dynamic, we wouldn't make its stride
        # dynamic.  But now, because of InferStride concept, we will properly
        # not make stride dynamic even if it's wobbling
        automatic_dynamic_stride = (
            config.automatic_dynamic_shapes and frame_state_entry.is_stride_dynamic(i)
        )

        # Precedence, highest first: static-sources, dynamic-sources,
        # unbacked-sources, dynamic-values.
        unbacked_via_source = False
        if is_static_source(name, i):
            log.debug("%s dim %d marked static via static-sources list", name, i)
            marked_static = True
            automatic_dynamic_size = False
            automatic_dynamic_stride = False
            # Weak/propagated dynamism is a hint (maybe_mark_dynamic, or AOTAutograd
            # propagating dynamism across a graph break), so the explicit static
            # request wins. A hard mark_dynamic still takes precedence, matching
            # the precedence mark_static has.
            marked_weak_dynamic = False
        elif is_dynamic_source(name, i):
            log.debug("%s dim %d marked dynamic via dynamic-sources list", name, i)
            automatic_dynamic_size = True
        elif is_unbacked_source(name, i):
            log.debug("%s dim %d marked unbacked via unbacked-sources list", name, i)
            unbacked_via_source = True
            automatic_dynamic_size = True
        elif is_dynamic_value(e.size(i)):
            log.debug(
                "%s dim %d marked dynamic via dynamic-values list (value=%s)",
                name,
                i,
                e.size(i),
            )
            automatic_dynamic_size = True

        automatic_dynamic = automatic_dynamic_size or automatic_dynamic_stride

        # Constraint policy has two independent axes, do not conflate them:
        #
        #   kind                        what it requires
        #   --------------------------  ------------------------------------------------
        #   None                        nothing, the dim may be narrowed or even fully
        #                               specialized, silently
        #   RelaxedUnspecConstraint     weak, the dim must not collapse to a single
        #                               value, any further narrowing by guards is fine
        #   StrictMinMaxConstraint(vr)  strong, no guard is allowed unless vr already
        #                               implies it, so narrowing below vr violates it
        #
        #   warn_only                   reaction when the requirement is violated
        #   --------------------------  ------------------------------------------------
        #   False                       raise ConstraintViolationError
        #   True                        log a warning and keep compiling
        #
        # The two axes are orthogonal: RelaxedUnspecConstraint(warn_only=False), what
        # mark_dynamic uses without min/max, is a loose requirement that is strictly
        # enforced, while StrictMinMaxConstraint(vr, warn_only=True) is a tight
        # requirement that is only advisory.
        #
        # A constraint only controls enforcement. Whether the dim is symbolic at all is
        # decided further down from marked_dynamic / marked_weak_dynamic, and
        # constraint_stride is what picks DimDynamic.DYNAMIC for a stride (its own
        # symbol) over DimDynamic.INFER_STRIDE (stride derived from the sizes).
        #
        # TODO: the chain below leans on the automatic dynamic fall-through for dims that
        # do not match any branch, which is fragile: that branch also decides
        # constraint_stride and records automatic_dynamic_shapes feature usage for dims
        # that are dynamic because the user marked them. Refactor to handle every case
        # explicitly, each with its own constraint_size/constraint_stride, and document
        # the resulting DimDynamic per case in a table here:
        #   mark_dynamic, with and without a range
        #   mark_dynamic under config.allow_ignore_mark_dynamic, which today drops a
        #     declared range entirely instead of degrading it to warn_only
        #   maybe_mark_dynamic, with and without a range
        #   dims that are only _dynamo_propagated_dynamic_indices, which should keep
        #     plain automatic dynamic behavior and no user constraint
        #   pure automatic dynamic, and no marking at all
        # Until then the automatic_dynamic_shapes feature usage recorded below is skewed:
        # a weakly marked dim with a declared range takes its own branch and records
        # nothing, while the same dim without a range falls through and records usage,
        # even though neither is dynamic because of automatic dynamic shapes.
        #
        # We will process constraints first, as they will imply that we
        # have a dynamic dimension
        # Precedence: export constraints > eager constraints
        constraint = dim2constraint.get(i)
        if constraint is None:
            constraint_size = None
            constraint_stride = None
            if marked_dynamic and not config.allow_ignore_mark_dynamic:
                # constraint_stride is deliberaly kept None because no easy way to provide value ranges for mark dynamic
                constraint_stride = None
                dim_range = _get_dim_range(e, i)
                if dim_range is None:
                    constraint_size = RelaxedUnspecConstraint(warn_only=False)
                else:
                    from torch.fx.experimental.symbolic_shapes import (
                        StrictMinMaxConstraint,
                    )

                    constraint_size = StrictMinMaxConstraint(
                        vr=_dim_range_to_value_ranges(dim_range),
                        warn_only=False,
                    )
            elif (
                marked_weak_dynamic and (dim_range := _get_dim_range(e, i)) is not None
            ):
                # Only dims with a declared range are handled here. A weakly dynamic dim
                # without one, which includes every dim that is weakly dynamic only
                # because of _dynamo_propagated_dynamic_indices, keeps taking the
                # automatic dynamic branch below as it did before ranges existed.
                from torch.fx.experimental.symbolic_shapes import StrictMinMaxConstraint

                constraint_size = StrictMinMaxConstraint(
                    vr=_dim_range_to_value_ranges(dim_range),
                    warn_only=True,
                )
                # Strides are unrelated to the declared range, so decide them exactly as
                # they would be for this dim if no range had been declared.
                # TODO this is hazy, marked_static loses to a weak marking for the size
                # yet still suppresses the stride constraint here. Maintaining existing
                # behavior for now, the refactor above should settle it.
                if not marked_static and automatic_dynamic_stride:
                    constraint_stride = RelaxedUnspecConstraint(warn_only=True)
            elif marked_strict_unbacked:
                constraint_size = RelaxedUnspecConstraint(warn_only=False)
            elif not marked_static and automatic_dynamic:
                if not marked_weak_dynamic:
                    # A weakly marked dim is dynamic because it was marked, automatic
                    # dynamic shapes only supplies its constraints, so its usage is not
                    # recorded. Keeps the reporting independent of whether the marking
                    # declared a range.
                    set_feature_use("dynamo.automatic_dynamic_shapes", True)
                if automatic_dynamic_size:
                    constraint_size = RelaxedUnspecConstraint(warn_only=True)
                if automatic_dynamic_stride:
                    constraint_stride = RelaxedUnspecConstraint(warn_only=True)
            else:
                if not marked_static and not config.automatic_dynamic_shapes:
                    set_feature_use("dynamo.automatic_dynamic_shapes", False)
                constraint_size = None
                constraint_stride = None
        else:
            constraint_size, name_ = constraint
            constraint_stride = None
            dim_name = f"{name}.size()[{i}]"
            tx.output.shape_env.source_name_to_debug_name[dim_name] = name_
        constraint_sizes.append(constraint_size)
        constraint_strides.append(constraint_stride)

        is_explicit_bi = i in explicit_bi_dims
        is_auto_bi = auto_bi_dim0 and i == 0
        # Explicit mark_batch_invariant matches mark_unbacked precedence (takes
        # priority over static); auto-marking respects mark_static opt-out.
        auto_unbacked_bi = is_explicit_bi or (is_auto_bi and not marked_static)

        if auto_unbacked_bi:
            ctx_hint_overrides[i] = (
                bi_hints[i]
                if i in bi_hints
                else tensor_hint_overrides.get(
                    i, inductor_config.batch_invariant_size_hint
                )
            )
            if e.size()[i] > 0:
                if ctx_unbacked_bounds is None:
                    ctx_unbacked_bounds = {}
                cur_min, cur_max = ctx_unbacked_bounds.get(i, (None, None))
                if cur_min is None:
                    ctx_unbacked_bounds[i] = (1, cur_max)
            # Clear backed constraint_size when auto-promoting dim 0 to unbacked
            # (e.g. user also called mark_dynamic(x, 0) under batch_invariant=True),
            # while preserving strict unbacked constraints.
            if not marked_strict_unbacked:
                constraint_sizes[-1] = None

        if marked_unbacked or unbacked_via_source or auto_unbacked_bi:
            dynamic_size = DimDynamic.UNBACKED
        elif (
            constraint_size is not None
            or marked_dynamic
            or marked_weak_dynamic
            or is_nested_int(e.size()[i])
        ):
            # NB: We could assert static_shapes is False here, but it
            # seems better to allow the user to override symbolic_context in this
            # case
            if automatic_dynamic:
                dynamic_size = get_automatic_dynamic_shapes_mark_as()
            else:
                dynamic_size = DimDynamic.DYNAMIC
        elif static_shapes or config.assume_static_by_default or marked_static:
            dynamic_size = DimDynamic.STATIC
        else:
            # TODO: When does this show up?
            if not config.assume_static_by_default:
                symbolic_shape_log.info(
                    "marking %s as dynamic (from assume_static_by_default = False)",
                    name,
                )
            dynamic_size = DimDynamic.DUCK

        if constraint_stride is not None:
            dynamic_stride = DimDynamic.DYNAMIC
        else:
            dynamic_stride = DimDynamic.INFER_STRIDE

        dynamic_sizes.append(dynamic_size)
        dynamic_strides.append(dynamic_stride)

    return StatefulSymbolicContext(
        dynamic_sizes=dynamic_sizes,
        dynamic_strides=dynamic_strides,
        constraint_sizes=constraint_sizes,
        # pyrefly: ignore [bad-argument-type]
        constraint_strides=constraint_strides,
        specialize_on=specialize_on,
        view_base_context=view_base_context,
        tensor_source=source,
        shape_env_to_source_to_symbol_cache=shape_env_to_source_to_symbol_cache,
        shape_ids=getattr(e, "_dynamo_shape_ids", None),
        unbacked_bounds=ctx_unbacked_bounds,
        hint_overrides=ctx_hint_overrides or None,
        excluded_sizes=frame_state_entry.excluded_sizes,
    )


def _coor_check_tensor_device(
    e: torch.Tensor | TraceableWrapperSubclass, source: Source
) -> None:
    """Refuse a tensor on a non-current accelerator under compile-on-one-rank.

    Its index is the tracing rank's, so no guard on it can be rank-portable and the
    artifact could not be shared. The make_fx backends already refuse such a graph
    (_coor_check_current_accelerator), but Dynamo builds the tensor guards before any
    backend runs, so a backend that never traces -- "eager" -- would otherwise reach
    the guard with a device only the tracing rank has. Refusing here is what lets
    TENSOR_MATCH decide relative-vs-exact from the device type alone, identically on
    every rank, instead of recording the decision and replaying it.
    """
    from torch.fx.experimental.proxy_tensor import _coor_enabled

    if not _coor_enabled():
        return
    device = e.device
    if device.type in ("cpu", "meta"):
        return
    acc = torch.accelerator.current_accelerator()
    cur = None
    if acc is not None and device.type == acc.type:
        cur = torch.device(acc.type, torch.accelerator.current_device_index())
        if device.index is None or device.index == cur.index:
            return
    raise RuntimeError(
        f"device_as_parameter: {source.name} is on {device}, which is not the "
        f"current accelerator ({cur or acc}); the traced graph cannot be made "
        f"device-agnostic for compile-on-one-rank."
    )


# See note [Tensor Fakification and Symbol Caching]
@bytecode_tracing_timed("wrap_to_fake_tensor_and_record")
def wrap_to_fake_tensor_and_record(
    e: Any,
    tx: "InstructionTranslatorBase",
    *,
    source: Source | None,
    is_tensor: bool,
    parent_context: Any | None = None,
    tensor_spec: TensorSpec | None = None,
) -> Any:
    if (
        type(e) in (torch.Tensor, torch.nn.Parameter, FakeTensor)
        or isinstance(e, torch.Tensor)
        or is_traceable_wrapper_subclass(e)
    ):
        if source is None:
            raise AssertionError("source must not be None for tensor wrapping")
        _coor_check_tensor_device(e, source)
        static_shapes, _reason = tensor_always_has_static_shape(
            e,
            is_tensor,
            tensor_source=source,
        )

        if not parent_context:
            symbolic_context = _automatic_dynamic(
                e, tx, source, static_shapes, tensor_spec=tensor_spec
            )
        else:
            # Parent contexts are passed in when we are recursively creating
            # fake tensors for subclasses. A better design would be not to create a
            # parent/child relationship, but to recursively call _automatic_dynamic
            # as we recursively call wrap_to_fake_tensor_and_record. This runs
            # into bugs around how meta_utils knows and works to create fake tensors
            # with tensor subclasses. Ideally, dynamo would drive both the recursive
            # wrap_to_fake_tensor_and_record and _automatic_dynamic policy creation.
            if not isinstance(source, AttrSource):
                raise AssertionError(
                    f"Expected AttrSource for parent context, got {type(source)}"
                )
            inner_context_name = source.member
            symbolic_context = parent_context.inner_contexts[inner_context_name]

        log.debug(
            "wrap_to_fake %s %s %s %s",
            source.name,
            tuple(e.shape),
            symbolic_context,
            type(e),
        )

        # Note [enable_python_dispatcher in dynamo]
        # Dynamo disables itself when it runs fake tensor prop, which means that tensor subclasses
        # have no way to know (purely based off of global state) if they are currently being run under compile or not.
        # we use enable_python_dispatcher mainly to tweak the DispatchKeyState so that subclass authors
        # can check it to know if they are running in an eager context or not
        with enable_python_dispatcher():
            if tx.fake_mode is None:
                raise AssertionError("tx.fake_mode must not be None")
            try:
                fake_e = wrap_fake_exception(
                    lambda: tx.fake_mode.from_tensor(
                        e,  # type: ignore[arg-type]
                        source=source,
                        symbolic_context=symbolic_context,
                    )
                )
            except Unsupported as error:
                cause = error.__cause__
                if (
                    isinstance(cause, UnsupportedFakeTensorException)
                    and cause.quantized_input
                    and type(e) is torch.Tensor
                    and e.is_quantized
                ):
                    error.input_realization_failure = _tensor_input_realization_failure(
                        e, source, "is_quantized", GuardBuilder.CONSTANT_MATCH
                    )
                raise
        if tensor_spec is not None:
            _wire_tensor_spec_dims(tensor_spec, fake_e)
        if source is not None and (sym_val := maybe_get_item_memo(fake_e)) is not None:
            # Match the peephole in FakeTensorConverter.from_real_tensor that
            # strips FloatTensorSource before calling create_symbol.  Without
            # this, the tracked fake source name won't match source_to_var and
            # produce_guards_verbose will report "(unknown source)".
            if isinstance(source, FloatTensorSource):
                item_source = source.base
            else:
                item_source = CallMethodItemSource(source)
            # Typed like FakeTensor.item_memo (SymNumberMemoDescriptor.__get__)
            sym_val = cast(torch.SymInt | torch.SymFloat, sym_val)
            tx.output.tracked_fakes.append(
                TrackedFake(sym_val, item_source, symbolic_context)
            )

        if is_traceable_wrapper_subclass(fake_e):
            attrs, _ = fake_e.__tensor_flatten__()
            for attr in attrs:
                fake_inner = getattr(fake_e, attr)
                inner = getattr(e, attr)
                inner_source = AttrSource(source, attr)
                wrap_to_fake_tensor_and_record(
                    inner,
                    tx,
                    source=inner_source,
                    is_tensor=isinstance(fake_inner, torch.Tensor),
                    parent_context=symbolic_context,
                )

        tx.output.tracing_context.tensor_to_context[e] = symbolic_context
        if is_sparse_any(fake_e):
            # TODO: for TensorGuards, this eventually may need more
            #       fields for the size/stride of any other constituents
            values = fake_e._values() if fake_e.is_sparse else fake_e.values()
            tx.output.input_source_to_sizes_strides[source] = {
                "size": fake_e.size(),
                # TODO: revise this, but for now this stride instead of ()
                #       avoids SegFault with PYTORCH_TEST_WITH_DYNAMO=1
                "stride": (1,) * fake_e.ndim,
                "values_size": values.size(),
                "values_stride": values.stride(),
            }
        else:
            tx.output.input_source_to_sizes_strides[source] = {
                "size": fake_e.size(),
                "stride": fake_e.stride(),
            }

        if (
            is_tensor
            and not (static_shapes and source.is_specialized_nn_module())
            and not is_constant_source(source)
        ):
            tx.output.tracked_fakes.append(
                TrackedFake(fake_e, source, symbolic_context)
            )
            tx.output.tracked_fakes_id_to_source[id(e)].append(source)

        return fake_e
    else:
        return e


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
