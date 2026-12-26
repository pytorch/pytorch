"""
Core graph building functionality for PyTorch's Dynamo system. This module contains
the essential components for constructing and managing FX graphs during compilation:

- OutputGraph: Manages the overall graph construction and compilation process. It owns
  a SubgraphTracer and handles graph compilation, execution, and state management.
  OutputGraph also manages features like graph deduplication, symbolic shape handling,
  and tracking of side effects.

- SubgraphTracer: Handles the actual FX graph construction by tracing Python code.
  It supports advanced features like higher-order operators through nested tracers,
  lifting of free variables, and handling of symbolic shapes.

The module supports key Dynamo features including:
- Higher-order operators through nested SubgraphTracers
- Graph deduplication for optimization
- Symbolic shape handling and propagation
- Side effect tracking and management
- Guard insertion and management
"""

import collections
import contextlib
import copy
import functools
import inspect
import itertools
import linecache
import logging
import operator
import re
import sys
import time
import traceback
import types
import warnings
import weakref
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field as dc_field
from types import CodeType
from typing import (
    Any,
    cast,
    Literal,
    NamedTuple,
    NoReturn,
    NotRequired,
    Optional,
    TYPE_CHECKING,
    TypedDict,
    Union,
)
from typing_extensions import ParamSpec, TypeVar

import sympy

import torch._guards
import torch._logging
import torch.distributed as dist
import torch.nn
import torch.utils._pytree as pytree
from torch import fx, Tensor
from torch._C._dynamo import guards
from torch._dynamo import graph_break_hints
from torch._dynamo.exc import ShortenTraceback, TensorifyScalarRestartAnalysis
from torch._guards import (
    CompileContext,
    CompileId,
    GlobalContextCheckpointState,
    Guard,
    ReconstructionStatus,
    Source,
    tracing,
    TracingContext,
)
from torch._library.fake_class_registry import FakeScriptObject
from torch._library.opaque_object import is_custom_class
from torch._subclasses.fake_tensor import (
    CppFakeTensorMode,
    maybe_get_fake_device,
    maybe_get_item_memo,
    maybe_set_fake_device,
)
from torch._utils_internal import signpost_event
from torch.export.dynamic_shapes import _ConstraintTarget
from torch.fx._lazy_graph_module import _make_graph_module  # type: ignore[attr-defined]
from torch.fx.experimental._backward_state import BackwardState
from torch.fx.experimental.symbolic_shapes import (
    free_symbols,
    guard_scalar,
    is_symbolic,
    ShapeEnv,
    Specialization,
    uninteresting_files,
)
from torch.fx.node import Target
from torch.fx.passes.runtime_assert import insert_deferred_runtime_asserts
from torch.utils._ordered_set import OrderedSet
from torch.utils._python_dispatch import is_traceable_wrapper_subclass
from torch.utils.weak import WeakIdKeyDictionary

from . import config, exc, logging as torchdynamo_logging, variables
from ._pt2_compliant_ops import check_pt2_compliant_op
from ._source_range_format import get_instruction_source_311
from .backends.registry import CompiledFn, CompilerFn
from .bytecode_analysis import livevars_analysis
from .bytecode_transformation import (
    create_binary_slice,
    create_binary_subscr,
    create_build_tuple,
    create_call_function,
    create_dup_top,
    create_instruction,
    create_load_const,
    create_rot_n,
    create_swap,
    Instruction,
    make_compiled_fn_name,
    unique_id_unbound_in,
)
from .code_context import code_context
from .codegen import PyCodegen
from .current_scope_id import enter_new_scope
from .device_interface import get_interface_for_device
from .exc import (
    BackendCompilerFailed,
    exceptions_allowed_to_be_fallback,
    SkipFrame,
    unimplemented,
    unimplemented_with_warning,
)
from .graph_bytecode_inputs import UserObjectRegistry
from .graph_deduplication import apply_graph_deduplication
from .graph_id_filter import (
    get_backend_override_for_compile_id,
    get_inductor_config_override_for_compile_id,
)
from .graph_region_tracker import GraphRegionTracker
from .guards import GuardBuilder, install_guard
from .mutation_guard import is_dynamic_nn_module
from .resume_execution import ContinueExecutionCache
from .side_effects import (
    AttributeMutationExisting,
    AttributeMutationNew,
    GeneratorReconstructionMode,
    SideEffects,
    ValueMutationExisting,
)
from .source import (
    _get_source_debug_name,
    AttrSource,
    BackwardStateSource,
    ConstantSource,
    DictGetItemSource,
    GetItemSource,
    GlobalStateSource,
    is_constant_source,
    is_from_local_source,
    LocalSource,
    NumpyTensorSource,
    ParamBufferSource,
    ShapeEnvSource,
    SyntheticLocalSource,
    TempLocalSource,
    TensorProperty,
    TensorPropertySource,
)
from .utils import (
    _extract_tensor_dict,
    _get_cudagraph_override,
    bytecode_tracing_timed,
    checkpoint_params,
    CleanupHook,
    clone_inputs,
    compilation_time_metrics,
    count_calls,
    counters,
    dynamo_timed,
    get_chromium_event_logger,
    get_locals_to_steal,
    get_static_address_type,
    get_unique_name_wrt,
    graph_break_reasons,
    increment_op_count,
    istype,
    lazy_format_graph_code,
    LazyString,
    nn_module_proxy,
    same,
    set_example_value,
    temporarily_clear_torch_function_mode_stack,
)
from .variables.builder import (
    BackwardStateGraphArg,
    GraphArg,
    SourcelessUserDefinedObjectBuilder,
    TrackedFake,
    VariableBuilder,
    wrap_fx_proxy,
)
from .variables.ctx_manager import ContextWrappingVariable
from .variables.functions import ClosureConversionError, VariableTracker
from .variables.misc import NullVariable
from .variables.tensor import (
    NumpyNdarrayVariable,
    SymNodeVariable,
    UnspecializedPythonVariable,
)
from .variables.torch_function import TensorWithTFOverrideVariable
from .variables.user_defined import RandomCallOnSource, UserDefinedDictVariable


if TYPE_CHECKING:
    from torch._dynamo.dynamo_profiler import DynamoProfilerState
    from torch._dynamo.package import CompilePackage
    from torch._dynamo.symbolic_convert import (
        InstructionTranslatorBase,
        SpeculationEntry,
    )
    from torch._dynamo.variables.functions import LocalGeneratorObjectVariable
    from torch._inductor import _CudagraphAnnotation
    from torch.multiprocessing.reductions import StorageWeakRef

log = logging.getLogger(__name__)
graph_tabular_log = torch._logging.getArtifactLogger(__name__, "graph")
graph_code_log = torch._logging.getArtifactLogger(__name__, "graph_code")
graph_sizes_log = torch._logging.getArtifactLogger(__name__, "graph_sizes")
trace_call_log = torch._logging.getArtifactLogger(__name__, "trace_call")

RootGuardManager = guards.RootGuardManager

TensorMetadataDim = int | torch.SymInt | None
TensorMetadataSequence = Sequence[TensorMetadataDim]
OutputReturnKind = Literal["graph_out", "input", "constant"]


class SizesStridesInfo(TypedDict):
    size: TensorMetadataSequence
    stride: TensorMetadataSequence
    values_size: NotRequired[TensorMetadataSequence]
    values_stride: NotRequired[TensorMetadataSequence]


class CodeOptions(TypedDict):
    co_argcount: int
    co_posonlyargcount: int
    co_kwonlyargcount: int
    co_nlocals: int
    co_stacksize: int
    co_flags: int
    co_code: bytes
    co_consts: tuple[object, ...]
    co_names: tuple[str, ...]
    co_varnames: tuple[str, ...]
    co_filename: str
    co_name: str
    co_qualname: NotRequired[str]
    co_firstlineno: int
    co_linetable: bytes
    co_exceptiontable: NotRequired[bytes]
    co_freevars: tuple[str, ...]
    co_cellvars: tuple[str, ...]


class OutputReturnInfo(NamedTuple):
    kind: OutputReturnKind
    value: object


# Capture fn pointer at import time
# This is to guard against trying to mark the iterated tensors
# as static in case user overrides fn ptr
og_module_named_buffers_fn_ptr = torch.nn.Module.named_buffers
og_module_named_parameters_fn_ptr = torch.nn.Module.named_parameters


def _wrap_with_inductor_config(
    compiler_fn: Any, config_patches: dict[str, Any]
) -> Callable[..., Any]:
    """
    Wrap a compiler function to apply inductor config patches during compilation.

    Passes config_patches as a keyword argument so that compile_fx can
    propagate them to backward compilation via its inner_compile wrapping.
    """

    def wrapped(gm: Any, example_inputs: Any) -> Any:
        return compiler_fn(gm, example_inputs, config_patches=config_patches)

    # Preserve function metadata for logging
    wrapped.__name__ = getattr(compiler_fn, "__name__", "<wrapped>")
    wrapped.__wrapped__ = compiler_fn  # type: ignore[attr-defined]
    return wrapped


@dataclass(frozen=True)
class AliasingInfo:
    has_aliasing: bool
    msg: str


@dataclass(frozen=True)
class MutationInfo:
    has_mutation: bool
    msg: str
    mutated_input_indices: tuple[int, ...] = ()


def collect_reachable_grad_fns(
    tensors_with_sources: list[tuple[torch.Tensor, str | None]],
    stop_at: set[torch.autograd.graph.Node] | None = None,
) -> set[torch.autograd.graph.Node]:
    """Collect all grad_fns reachable from tensors' autograd graphs.

    Performs a DFS traversal and collects all visited grad_fns.
    Optionally stops traversal nodes in stop_at set. This signals the
    autograd.grad boundary.

    Args:
        tensors_with_sources: List of (tensor, source_name) tuples to start search from.
        stop_at: Optional set of grad_fns where traversal should stop (excluded from result).

    Returns:
        Set of all reachable grad_fns.
    """
    if stop_at is None:
        stop_at = set()

    visited: set[torch.autograd.graph.Node] = set()
    stack: list[torch.autograd.graph.Node] = []

    for tensor, _ in tensors_with_sources:
        if isinstance(tensor, torch.Tensor):
            grad_fn = tensor.grad_fn
            if grad_fn is not None:
                stack.append(grad_fn)

    while stack:
        node = stack.pop()
        if node in visited:
            continue
        # Stop traversal at stop_at nodes and don't include them
        # in consumed grad_fn list.
        if node in stop_at:
            continue
        visited.add(node)
        for next_fn, _ in node.next_functions:
            if next_fn is not None:
                stack.append(next_fn)
    return visited


@functools.cache
def _step_logger() -> Any:
    return torchdynamo_logging.get_step_logger(log)


@dataclass
class GraphCompileReason:
    """Stores why a given output graph was compiled; i.e. what caused the graph break."""

    reason: str
    user_stack: list[traceback.FrameSummary]

    # Indicates if this was a graph break reason due to graph break.
    graph_break: bool = True

    def __post_init__(self) -> None:
        if self.graph_break:
            graph_break_reasons.append(self)


def _get_gen_rand_values_fn(random_calls: Any) -> Callable[..., list[Any]]:
    # replay_objs holds the runtime random.Random objects for the
    # RandomCallOnSource entries, in random_calls order.
    def _gen_rand_values(*replay_objs: Any) -> list[Any]:
        objs = iter(replay_objs)
        values = []
        for fn, args, kwargs in random_calls:
            if isinstance(fn, RandomCallOnSource):
                fn = getattr(next(objs), fn.method_name)
            values.append(fn(*args, **kwargs))
        return values

    return _gen_rand_values


class FakeRootModule(torch.nn.Module):
    """Trick the constructor of fx.GraphModule"""

    def __init__(self, nn_modules: dict[str, torch.nn.Module]) -> None:
        super().__init__()
        for k, v in nn_modules.items():
            setattr(self, k, v)

    def __repr__(self) -> str:
        return "FakeRootModule(...)"

    def add_nn_modules(self, nn_modules: dict[str, torch.nn.Module]) -> None:
        for k, v in nn_modules.items():
            setattr(self, k, v)


class WrapperBackend:
    def __init__(self, backend: CompilerFn) -> None:
        self.backend: CompilerFn = backend

    def __call__(
        self, gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]
    ) -> CompiledFn:
        self.restore = checkpoint_params(gm)
        self.gm = gm
        copy_gm = copy.deepcopy(self.gm)
        self.candidate = self.backend(copy_gm, example_inputs)

        if self.candidate is None or self.candidate is self.gm.forward:
            return self.gm.forward

        if not config.verify_correctness:
            return self.candidate

        # if verify_correctness=True
        try:
            correct = self.gm.forward(*clone_inputs(example_inputs))
            result = self.candidate(*clone_inputs(example_inputs))

            # TODO: replace `same` function with the one in testing
            if same(correct, result):
                return self.candidate

            raise RuntimeError(f"incorrect results of backend {self}")

        except Exception:
            log.exception("error in verify_correctness")
            raise
        finally:
            self.restore()


Scope = dict[str, object]


class BytecodeTracingTimings:
    """Wall-clock time (ns) accumulated during Dynamo bytecode tracing by the
    functions decorated with ``torch._dynamo.utils.bytecode_tracing_timed``,
    keyed by timer name. To add a timer, decorate the function."""

    def __init__(self) -> None:
        # The totals live in C, where the decorated functions add to them.
        self.c_timings = torch._C._dynamo.bytecode_tracing_timed.Timings()

    def report_and_reset(self) -> None:
        """Flush accumulated timings to the bytecode_tracing chromium event
        and to compilation_time_metrics, then reset all counters."""
        chromium_log = get_chromium_event_logger()
        # pyrefly: ignore [implicit-any]
        event_data = {}
        for key, ns_val in self.c_timings.flush().items():
            event_data[f"{key}_time_s"] = ns_val / 1e9
            compilation_time_metrics.setdefault(key, []).append(ns_val / 1e9)
        if event_data:
            chromium_log.try_add_event_data("bytecode_tracing", **event_data)


@dataclass
class OutputGraphGuardsState:
    """
    A base class containing fields that are considered "persistent" when we
    want to save all the important state for reconstrucing guards in a different
    process. Normally we don't need to add states here, but we may have to when
    the information is needed to serialize the guards, so the fields here are
    supposed to be serializable as a requirement.
    """

    local_scope: Scope
    global_scope: Scope
    # This records the initial torch function mode stack for guarding
    torch_function_mode_stack: list[torch.overrides.TorchFunctionMode]
    guard_on_key_order: set[Source]
    # Map from graph input's `Source` to sizes / strides metadata
    input_source_to_sizes_strides: dict[Source, SizesStridesInfo]
    dual_level: int
    functorch_layers: list[torch._functorch.pyfunctorch.FuncTorchInterpreter]
    current_device: torch.device | None
    global_state_guard: torch._C._dynamo.guards.GlobalStateGuard
    _guards: torch._guards.GuardsSet
    _aotautograd_guards: list[torch._guards.GuardEnvExpr]

    # Whether or not the guards should be checked for correctness

    export: bool = False
    skip_guards_check: bool = False
    export_constraints: bool = False
    name_of_builtins_dict_key_in_fglobals: str | None = None
    # [device-as-parameter] whether compile_on_one_rank was on while tracing.
    # Recorded rather than re-read at guard-build time: a guard built under CooR
    # checks the device index against the runtime current device, and one built
    # without it pins the index. Deserializing has to rebuild whichever kind was
    # saved, not whichever the loading process happens to be configured for.
    compile_on_one_rank: bool = False
    # torch.fx.traceback annotation active when the frame started tracing
    fx_annotation: dict[str, Any] | None = None
    # ___unnamed_scope_* key -> source of the namespace it was minted for
    unnamed_scope_sources: dict[str, Source] = dc_field(default_factory=dict)

    @property
    def shape_env(self) -> ShapeEnv:
        raise AssertionError(f"shape_env shouldn't be accessed from {type(self)}")

    @property
    def guards(self) -> torch._guards.GuardsSet:
        return self._guards

    @property
    def aotautograd_guards(self) -> list[torch._guards.GuardEnvExpr]:
        return self._aotautograd_guards

    def dump_guards_state(self) -> "OutputGraphGuardsState":
        # Dump a serializable version of self without extras
        return OutputGraphGuardsState(
            local_scope=self.local_scope,
            global_scope=self.global_scope,
            torch_function_mode_stack=self.torch_function_mode_stack,
            guard_on_key_order=self.guard_on_key_order,
            input_source_to_sizes_strides=self.input_source_to_sizes_strides,
            dual_level=self.dual_level,
            functorch_layers=self.functorch_layers,
            current_device=self.current_device,
            global_state_guard=self.global_state_guard,
            fx_annotation=self.fx_annotation,
            unnamed_scope_sources=self.unnamed_scope_sources,
            name_of_builtins_dict_key_in_fglobals=self.name_of_builtins_dict_key_in_fglobals,
            export=self.export,
            export_constraints=self.export_constraints,
            _guards=self.guards,
            _aotautograd_guards=self.aotautograd_guards,
            skip_guards_check=self.skip_guards_check,
            compile_on_one_rank=self.compile_on_one_rank,
        )


def _is_nested_resume_call(tx: "InstructionTranslatorBase") -> bool:
    if tx.current_instruction.opname != "CALL_FUNCTION_EX":
        return False
    meta = ContinueExecutionCache.generated_code_metadata.get(tx.f_code)
    return (
        meta is not None
        and meta.nested_resume_call_offset is not None
        and meta.nested_resume_call_offset == tx.current_instruction.offset
    )


def _failed_lazy_input(
    value: VariableTracker, inputs: dict[Source, exc.InputRealizationFailure]
) -> exc.InputRealizationFailure | None:
    if (
        type(value) is variables.LazyVariableTracker
        and not value.is_realized()
        and value.source is not None
        and value.mutation_type is None
    ):
        failure = inputs.get(value.source)
        if failure is not None and value.peek_value() is failure.value:
            return failure
    return None


@dataclass
class StackLocalsMetadata:
    """
    Stores metadata for a frame's stack and locals for the purposes of building resume functions
    """

    num_stack: int = 0  # number of stack elements, minus removed NULLs
    locals_names: dict[str, int] = dc_field(
        default_factory=dict
    )  # order of locals codegen'd to the stack
    stack_null_idxes: list[int] = dc_field(default_factory=list)
    locals_null_keys: list[str] = dc_field(default_factory=list)
    stack_ctx_args: list[tuple[int, tuple[object, ...]]] = dc_field(
        default_factory=list
    )
    stack_ctx_idxes_orig: list[int] = dc_field(default_factory=list)
    locals_ctx_args: list[tuple[str, tuple[object, ...]]] = dc_field(
        default_factory=list
    )


# TODO we should expand this to make it work for atribtrary in/out
@dataclass
class ExportMetaData:
    # maps graph input index to its' source which is later
    # used in export to map to correct user input. In its' flat form,
    # just looks like GetItem(base=LocalSource("foo", idx=0))
    graph_input_idx_to_local_source: dict[int, Source | None] = dc_field(
        default_factory=dict
    )
    # maps user output idx to what type of output it is. There are 3 options:
    # 1) graph out
    # 2) user input
    # 3) constants
    output_return_type: dict[int, OutputReturnInfo] = dc_field(default_factory=dict)
    # output spec of the traced function
    out_spec: torch.utils._pytree.TreeSpec | torch.utils._pytree.LeafSpec = (
        torch.utils._pytree._LEAF_SPEC
    )
    module_call_spec: dict[
        str,
        dict[str, torch.utils._pytree.TreeSpec | torch.utils._pytree.LeafSpec],
    ] = dc_field(default_factory=dict)


def _canonical_key(node: fx.Node, canonical_idx: dict[fx.Node, int]) -> object:
    """Canonical heap key for Dynamo output graph nodes.

    Placeholders are sorted by grapharg source name; all other ops delegate
    to the shared ``_canonical_node_key``.
    """
    if node.op == "placeholder":
        grapharg = node.meta.get("grapharg")
        if grapharg is not None and grapharg.source is not None:
            source_name = grapharg.source.name
        else:
            source_name = ""
        return (0, source_name)
    from torch.fx.passes.canonicalize import _canonical_node_key

    return _canonical_node_key(node, canonical_idx)


def _canonicalize_graph(graph: fx.Graph) -> None:
    """Canonicalize a Dynamo output graph's node order and names.

    Delegates to ``torch.fx.passes.canonicalize.canonicalize_graph`` with
    Dynamo-specific key generation and barrier detection.
    """
    from torch.fx.passes.canonicalize import _is_safe_to_reorder, canonicalize_graph

    canonicalize_graph(graph, _canonical_key, _is_safe_to_reorder)


def get_builtins_dict(global_scope: Scope) -> dict[str, Any]:
    # f_globals["__builtins__"] can be a dict or a module. This is an
    # implementation detail -
    # https://docs.python.org/3/library/builtins.html.

    # This makes guarding on any builtin messy because the guard check_fn
    # has to check if the __builtins__ is a module or dict, and then access
    # by either using getattr or getitem respectively.

    # To solve this problem, we insert a new entry in f_globals which points
    # to the builtins __dict__ and then we guard any builtin on this dict.
    # To avoid any collision with the pre-existing keys, we use the
    # install_global to give us a unique dict key.

    f_builtins = global_scope["__builtins__"]
    if not isinstance(f_builtins, dict):
        f_builtins = f_builtins.__dict__
    return f_builtins


class OutputGraphCommon(OutputGraphGuardsState):
    """
    A minimal interface for full graph capture. It is intended to be
    the target of any tracer that feeds into backends.

    Currently dynamo's OutputGraph is the only known implementation
    of this interface, used by (aot) precompile and (strict) export.
    Importantly, that implementation also contains many other fields
    that are using during tracing but not included in this interface
    because they are not used once tracing is complete.

    It should be safe to assume that (caching) precompile also uses
    this interface.

    In the future, we want make_fx, used by (non-strict) export, to
    also implement this interface.

    The serializable part of this interface is OutputGraphGuardsState.
    We do not need to serialize other parts; however it will pay to
    be disciplined about what those other parts are, especially since
    we want other tracers to be able to meaningfully implement them,
    and we should generally try to cut them down when possible.
    """

    def __init__(
        self,
        output_graph_guards_state: OutputGraphGuardsState,
        import_sources: dict[str, str] | None = None,
        shape_env: ShapeEnv | None = None,
        export_metadata: ExportMetaData | None = None,
        tracked_fakes_id_to_source: dict[int, list[Source]] | None = None,
        output_pycode: list[list[str] | None] | None = None,
    ) -> None:
        super().__init__(
            output_graph_guards_state.local_scope,
            output_graph_guards_state.global_scope,
            output_graph_guards_state.torch_function_mode_stack,
            output_graph_guards_state.guard_on_key_order,
            output_graph_guards_state.input_source_to_sizes_strides,
            output_graph_guards_state.dual_level,
            output_graph_guards_state.functorch_layers,
            output_graph_guards_state.current_device,
            output_graph_guards_state.global_state_guard,
            output_graph_guards_state._guards,
            output_graph_guards_state._aotautograd_guards,
            output_graph_guards_state.export,
            output_graph_guards_state.skip_guards_check,
            output_graph_guards_state.export_constraints,
            output_graph_guards_state.name_of_builtins_dict_key_in_fglobals,
            output_graph_guards_state.compile_on_one_rank,
            fx_annotation=output_graph_guards_state.fx_annotation,
            unnamed_scope_sources=output_graph_guards_state.unnamed_scope_sources,
        )

        self.import_sources = import_sources or {}
        # The following fields are currently known to be used by clients.
        # In particular, we need:
        # - shape_env, for building guards
        # - export_metadata, for un/flattening inputs and outputs
        # - tracked_fakes_id_to_source, for processing tensor dim constraints
        self._shape_env = shape_env or ShapeEnv()  # private for inheritance
        self.export_metadata = export_metadata or ExportMetaData()
        self.tracked_fakes_id_to_source: dict[int, list[Source]] = (
            tracked_fakes_id_to_source or {}
        )
        self.output_pycode = output_pycode or []

    @property
    def shape_env(self) -> ShapeEnv:
        return self._shape_env

    def bypass_package(self, reason: str = "", **kwargs: Any) -> None:
        # NOTE: currently there are no tests for this but it is reachable
        # when building guards, so technically necessary to include here.
        # It is unclear whether we should include packaging altogether.
        raise NotImplementedError


def is_noop_graph(gm: torch.fx.GraphModule) -> bool:
    """True if the graph runs nothing and returns nothing.

    Weaker than OutputGraph.is_empty_graph, which wants no nodes at all: a graph
    that only holds an empty output node computes nothing either.
    """
    if count_calls(gm.graph) != 0:
        return False
    for node in gm.graph.find_nodes(op="output"):
        if pytree.tree_leaves(node.args) != []:
            return False
    return True


def noop_graph_call(*args: Any, **kwargs: Any) -> tuple[Any, ...]:
    return ()


class _OptimizerTensorLifetime:
    """Kept alive until all optimizers sharing a tensor group are destroyed."""


class OutputGraph(OutputGraphCommon):
    """
    Wrapper class to hold outputs of InstructionTranslator.  Mainly the
    generated fx.Graph.

    OutputGraph is 1:1 with a frame being processed. Each frame is associated
    with some root InstructionTranslator. When user code calls a function,
    we construct a InliningInstructionTranslator that continues to write into
    the root InstructionTranslator's OutputGraph.
    """

    reconstruction_guards: frozenset[Guard] = frozenset()

    side_effects: SideEffects

    def __init__(
        self,
        code_options: CodeOptions,
        compiler_fn: CompilerFn | None,
        root_tx: "InstructionTranslatorBase",
        export: bool,
        export_constraints: Sequence[_ConstraintTarget],
        frame_state: Any,
        local_scope: Scope,
        global_scope: Scope,
        f_code: CodeType,
        torch_function_mode_stack: list[torch.overrides.TorchFunctionMode],
        package: Optional["CompilePackage"],
        one_graph: bool = False,
    ) -> None:
        OutputGraphGuardsState.__init__(
            self,
            local_scope,
            global_scope,
            torch_function_mode_stack,
            guard_on_key_order=set(),
            input_source_to_sizes_strides={},
            dual_level=torch.autograd.forward_ad._current_level,
            functorch_layers=torch._functorch.pyfunctorch.retrieve_all_functorch_interpreters(),
            current_device=torch.utils._device.CURRENT_DEVICE,
            fx_annotation=torch.fx.traceback._get_current_annotation(),
            # initial_global_state is only None during NopTest.
            global_state_guard=torch._dynamo.convert_frame.initial_global_state
            or torch._C._dynamo.guards.GlobalStateGuard(),
            # These are set by @property instead, just initialize them as blank
            _guards=torch._guards.GuardsSet(),
            _aotautograd_guards=[],
            compile_on_one_rank=torch.fx.experimental.proxy_tensor._coor_enabled(),
        )
        # Generator reconstruction is a frame-wide dynamic scope. Keep it on
        # OutputGraph so nested higher-order-op tracers observe the same mode.
        self.generator_reconstruction_mode = GeneratorReconstructionMode.OFF
        self.tracers = [SubgraphTracer(self, is_export=export)]
        # Map from graph input's `Source` to its `VariableTracker` to
        # de-duplicate graph inputs by source and reuse the tracker
        self.input_source_to_var: dict[Source, VariableTracker] = {}
        # List of TensorVariables that are leaf tensors created in-graph
        # (e.g., nn.Parameter via tracable_create_parameter). These need to be
        # tracked separately from input_source_to_var for backward() auto-detection.
        self.leaf_var_creation_order: list[VariableTracker] = []
        self.export = export
        self.export_constraints = export_constraints  # type: ignore[assignment]
        self.frame_state = frame_state
        self.cleanup_hooks: list[Callable[[], Any]] = []
        # compile_id is an id number for the current torch.compile
        self.compile_id: int = next(_compile_id_counter)
        # Set of globals installed via install_global* APIs
        self.installed_globals: set[str] = set()

        # TODO: maybe should just pass the entire f_code in here?  Not
        # sure...
        self.co_fields = {
            "co_name": f_code.co_name,
            "co_filename": f_code.co_filename,
            "co_firstlineno": f_code.co_firstlineno,
        }

        # The cudagraph annotation is normally set while tracing an
        # `override_cudagraphs` context manager / decorator within this
        # frame (see CudagraphOverrideVariable). Seed it here from any
        # runtime-active override so a callee compiled as a separate frame
        # (e.g. because it contains a graph break and cannot be inlined)
        # inherits the override that lives lexically in a caller's frame.
        # NOTE: we intentionally do not guard on the override state, so the
        # override is sticky per code object (first compile wins): a function
        # reached both inside and outside an override keeps whichever override
        # was active when it first compiled.
        self.cudagraph_annotation: _CudagraphAnnotation | None = None
        if (_override := _get_cudagraph_override()) is not None:
            from torch._inductor import _CudagraphAnnotation as _CGA

            self.cudagraph_annotation = _CGA(fwd=_override[0], bwd=_override[1])

        self.region_tracker = GraphRegionTracker()
        # Read once: config attribute access is slow, and this is checked for every node.
        self.track_nodes_for_deduplication: bool = (
            config.use_graph_deduplication or config.track_nodes_for_deduplication
        )
        self._emit_debugger_breakpoint: bool = False
        self._failed_reconstruction: weakref.ReferenceType[exc.Unsupported] | None = (
            None
        )
        self._shallow_copy_placeholder_snapshots: dict[torch.fx.Node, torch.Tensor] = {}

        # tracked_fakes says where any tensor that was wrapped to fake came
        # from.  It is similar to GraphArg, in that all GraphArgs will get
        # will get added to TrackedFakes, but TrackedFakes also contains
        # GraphArgs that got pruned, and things like Tensor attributes which
        # aren't explicit graph inputs.  Used by shape guard
        self.tracked_fakes: list[TrackedFake] = []

        shape_env = ShapeEnv(
            # Reference Cycle!
            # Share a reference to the list of TrackedFake.
            #
            # ShapeEnv needs this in order to be able to reproduce the call
            # to produce_guards at an arbitrary time point. That is because
            # TrackedFake instances may have its metadata changed throughout
            # the program execution.
            tracked_fakes=self.tracked_fakes,
            # We want to allow capture scalar outputs and allow_dynamic_output_shape_ops when fullgraph=True
            allow_scalar_outputs=one_graph or config.capture_scalar_outputs,
            allow_dynamic_output_shape_ops=one_graph
            or config.capture_dynamic_output_shape_ops,
            prefer_deferred_runtime_asserts_over_guards=config.prefer_deferred_runtime_asserts_over_guards,
            co_fields=self.co_fields,
        )

        # In export mode, we force the shape_env to strictly disallow any constraining
        # of the user marked dynamic dims
        import torch._functorch.config as _config

        with _config.patch(fake_tensor_allow_unsafe_data_ptr_access=False):
            fake_mode = torch._subclasses.FakeTensorMode(
                shape_env=shape_env,
                # TODO (tmanlaibaatar) Remove this once we always lift params and buffers
                allow_non_fake_inputs=bool(self.export),
                export=self.export,
            )
        self.tracing_context: TracingContext = TracingContext(fake_mode)
        self.tracing_context.traced_code.append(f_code)
        self.tracing_context.cudagraph_annotation = self.cudagraph_annotation
        self.traced_code = self.tracing_context.traced_code
        self.dynamo_compile_id: CompileId | None = CompileContext.current_compile_id()
        self.init_ambient_guards()

        # Wire ShapesSpec.assumptions BEFORE any input is processed. Each
        # assumption is appended to `_shape_spec_pending_assumptions`;
        if config._dynamic_shapes_spec is not None:
            from torch.fx.experimental.symbolic_shapes import _wire_spec_assumptions

            _wire_spec_assumptions(self.shape_env, config._dynamic_shapes_spec)

        # Map each tensor id to a list of sources. This is necessary because
        # tensor ids cannot be recovered from tracked fakes (in general).
        # We use this map to interpret (i.e., check for violations of) constraints,
        # specifically equality constraints, which have shared tensor ids in them.
        # This map should also be generally useful, e.g., for (de)serialization.
        self.tracked_fakes_id_to_source: dict[int, list[Source]] = (
            collections.defaultdict(list)
        )
        # Stores the full fqn of a param or buffer to the relevant source.
        self.param_name_to_source: dict[str, Source] | None = {}
        self.side_effects = SideEffects(self)
        self.user_objects = UserObjectRegistry()
        # Generators created while tracing this frame. Tracked here (not on
        # SideEffects) because SideEffects is cloned/swapped during HOP
        # speculation and graph-break restore; the OutputGraph is the single
        # instance that lives for the whole frame. Closed in compile_subgraph.
        self.local_generators: list[LocalGeneratorObjectVariable] = []
        # Cached variable trackers. This makes symbolic analysis of LOAD_GLOBAL
        # and LOAD_ATTR for same python objects free.
        self.variable_tracker_cache: dict[Source, VariableTracker] = {}
        # Cache for sources resolved via MRO walk, keyed by (id(owning class),
        # name). When the same descriptor (e.g. property) is reached from
        # multiple instances or subclasses, we reuse the first source to avoid
        # redundant guards.
        # We thought of rolling this in variable_tracker_cache but here
        # different sources point to the same object, we also don't want it to
        # go through the side effects cache because even though these objects
        # are same, we don't want OBJECT_ALIASING guards on them. For these
        # objects, we have DICT_CONTAINS absent guards on the mro walk, so there
        # is no need of the OBJECT_ALIASING guards.
        # Keyed on the owner rather than the descriptor: one descriptor object
        # can sit in several unrelated classes, and a source through one of
        # them does not notice the attribute being reassigned on another.
        self.mro_source_cache: dict[tuple[int, str], DictGetItemSource] = {}
        # Tracks (id(klass), mro_index, attr_name) for the DICT_NOT_CONTAINS
        # absent guards installed while walking klass.__mro__. Keyed on the
        # walked class rather than the entry: the caller's guards pin klass but
        # not its MRO, so a base shared by two classes needs a guard through
        # each, since either can reassign __bases__.
        self.guarded_mro_absent_keys: set[tuple[int, int, str]] = set()
        # Cache for inspect.signature results: function -> VariableTracker
        self.signature_cache: dict[Any, VariableTracker] = {}
        self.unique_var_id = itertools.count()
        self.code_options: CodeOptions = cast(CodeOptions, dict(code_options))
        self.output_instructions: list[Instruction] = []
        self.output_pycode: list[list[str] | None] = []
        # used to track nodes that are added between calls of copy_graphstate
        # and restore_graphstate
        self.timestamp = 0

        # Maps stream id (id(stream_value)) → user stack trace for input
        # mutations on that stream.  Used to error when an event records on a
        # stream that already has an input mutation (the epilogue copy_()
        # wouldn't be captured).  We key by id() of the underlying
        # torch.Stream so we can peek lazy variables without realizing them.
        self._input_mutation_streams: dict[int, traceback.StackSummary] = {}
        self._last_checked_input_versions: dict[int, int] | None = None
        # Record-after-input-mutation violations for events constructed
        # during tracing.  Such an event is only observable outside the
        # compiled region if it escapes (is returned, survives a graph
        # break, or is stored to reachable state), so the error is
        # deferred until compile_subgraph can run that escape analysis.
        # Each entry is (handles, msg).  handles[0] is the recorded event;
        # the rest are objects that would expose the same violation if they
        # escaped -- a stream that waited on the event is ordered after the
        # record, which is still before the epilogue copy, so an outside
        # sync on it observes the same stale state, as does an event later
        # recorded on that stream.  The recording stream itself is seeded as
        # a handle for the same reason; see
        # check_event_record_after_input_mutation.  The
        # list holds strong refs so the identity checks stay meaningful.
        self._pending_event_record_violations: list[tuple[list[Any], str]] = []

        # A list of register_finalizer_fns to apply to the output graph module
        self.register_finalizer_fns: list[Callable[[fx.GraphModule], None]] = []

        # Not checkpointed
        self.compiler_fn: CompilerFn | None = compiler_fn
        self.root_tx = root_tx

        # Profiler state for tracking function trace timings
        self.profiler_state: DynamoProfilerState | None = None

        self.package = package
        # Given a source, what are the user stacks of all locations that
        # accessed it?
        #
        # For efficiency, we only populate this:
        #   - During export, and
        #   - If the source could potentially lead to a spurious export input
        #
        # Feel free to populate this more frequently if other use-cases arise,
        # but be aware that we have to generate full stacks for each
        # recording!
        self.source_to_user_stacks: dict[Source, list[traceback.StackSummary]] = {}

        self._current_tx: list[InstructionTranslatorBase] = []
        self.cleanups: list[CleanupHook] = []
        self.should_exit = False
        self.unspec_variable_map: dict[str, UnspecializedPythonVariable] = {}

        # This returns false if TF Overall (both mode and subclass) is disabled OR that TF Mode stack is empty
        self.torch_function_mode_enabled = torch._C._is_torch_function_mode_enabled()

        # Used to prevent inlined subclass __torch_function__ dispatch from
        # running again when the compiled graph executes.
        self.torch_function_subclass_inlined = False

        # Tracks if the output graph has a user defined allowed function in the
        # graph. This is used later to determine if we should fallback to eager
        # for certain exceptions. THe idea is that if the user has applied
        # allow_in_graph, they would like to see the error instead of falling
        # back for backend errors.
        self.has_user_defined_allowed_in_graph = False

        # Tracks ALL grad_fn nodes that are consumed by torch.autograd.grad(outputs, inputs).
        # This is the set of all nodes reachable from outputs' grad_fns, excluding inputs' grad_fns
        # (since autograd.grad stops at inputs without consuming them).
        # Used to detect returning tensors connected to consumed grad_fns (would cause
        # "backward through graph a second time" error in aot_autograd).
        self.autograd_grad_consumed_grad_fns: set[torch.autograd.graph.Node] = set()

        # Tracks a list of called ops that were not tagged with "pt2_compliant_tag".
        # This information is useful for logging.
        self.non_compliant_ops: set[torch._ops.OpOverload] = set({})

        # Tracks a list of called custom ops that were tagged with "pt2_compliant_tag".
        # This information is useful for logging.
        self.compliant_custom_ops: set[torch._ops.OpOverload] = set({})

        # We save the global torch state here to be restored in case of graph
        # breaks. The relevant issue is seen here
        # https://github.com/pytorch/pytorch/pull/100570#issuecomment-1543427086
        # where inlining of a function changes the global state (because of the
        # presence of torch.no_grad) and there is a graph break.
        self.save_global_state()

        # Tracks the original FQNs of the constant tensors from the original graph,
        # i.e. buffers and parameters.
        self.dynamo_flat_name_to_original_fqn: dict[str, str] = {}

        # All calls to random() are replaced with a single call to __gen_rand_values
        # functions that returns a tuple of random values for each original call.
        # random_calls tracks calls to random() and random_values_var stores the name of
        # the variable that stores __gen_rand_values results.
        self.random_calls: list[
            tuple[
                Callable[..., object] | RandomCallOnSource,
                tuple[object, ...],
                dict[str, object],
            ]
        ] = []
        self.random_values_var: Any = None

        # Bytecode to insert right before we call the graph
        self.pregraph_bytecode: list[Instruction] = []

        # Maps SyntheticLocalSource → (fn, args, arg_sources) for hoisted
        # graph inputs created by synthetic_graph_input, so invoke_subgraph
        # reuse can recreate them on cache hit. arg_sources allows stamp-out
        # to resolve new ctor arg values via source replacement.
        self.synthetic_source_ctor_info: dict[
            SyntheticLocalSource,
            tuple[
                Callable[..., Any], tuple[Any, ...], tuple[Source | None, ...] | None
            ],
        ] = {}

        # Use to pass values to backward hooks when using compiled autograd
        self.backward_state: dict[str, VariableTracker] = {}
        self.backward_state_proxy: torch.fx.Proxy | None = None
        self.backward_state_var: str | None = None

        # pyrefly: ignore [bad-override]
        self.name_of_builtins_dict_key_in_fglobals: str = (
            self.install_builtins_dict_in_fglobals()
        )

        self.compiler_trace_stack = contextlib.ExitStack()

        self.bytecode_tracing_timings = BytecodeTracingTimings()

        # These are the ambient, currently-global saved_tensor_hooks stashed in autograd,
        # that are set for the entire duration of the compiled region.
        # This is an invariant today because we graph break on the saved_tensor_hook
        # context manager inside a compiled region
        self.saved_tensors_hooks_subgraph_names: list[str] | None = (
            self.maybe_install_saved_tensors_hooks_subgraphs()
        )

        # mangled alias -> module fqn name
        self.import_sources: dict[str, str] = {}

        self.export_metadata = ExportMetaData()

        # Set of inlined unspecialized modules names to generate the
        # dynamo_flat_name_to_original_fqn mapping.
        self.used_inlined_inbuilt_modules_names: OrderedSet[str] = OrderedSet()

        self.attr_source_cache: dict[tuple[Source, str], AttrSource] = {}
        self._cached_replayed_side_effect_source_refs: tuple[str, ...] | None = None

    # TODO(follow-up): replace this break with real support, ordering the
    # module-object access against the replayed global delete.
    def deleted_global_access_unsupported(self, context: str) -> NoReturn:
        unimplemented(
            gb_type="DELETE_GLOBAL with a module namespace access",
            context=context,
            explanation=(
                "A module object or module __dict__ access in the same trace as a "
                "global delete would race the delete, which is replayed after "
                "the graph. Eager resume has to order them instead."
            ),
            hints=[*graph_break_hints.SUPPORTABLE],
        )

    def check_deleted_global_access(self, globals_dict: Any, name: str | None) -> None:
        """Graph-break if this trace deleted `name` from `globals_dict`; with
        name=None (a view of the whole dict), if it deleted any name."""
        entry = self.side_effects.deleted_globals_by_dict.get(id(globals_dict))
        if entry is not None and (name is None or name in entry[1]):
            self.deleted_global_access_unsupported(f"name: {name}")

    def track_generator(self, gen: "LocalGeneratorObjectVariable") -> None:
        self.local_generators.append(gen)

    def close_local_generators(self, tx: "InstructionTranslatorBase") -> None:
        from .symbolic_convert import temporarely_allow_writes_to_output_graph

        with temporarely_allow_writes_to_output_graph(tx):
            for gen in list(self.local_generators):
                gen.call_method(tx, "close", [], {})

    def get_replayed_side_effect_source_refs(
        self, *, populate_export_metadata: bool = False
    ) -> list[str]:
        """Return Python-side effect sources that Dynamo replays outside the FX graph."""
        if (
            not populate_export_metadata
            and not self.side_effects.id_to_variable
            and self._cached_replayed_side_effect_source_refs is not None
        ):
            return list(self._cached_replayed_side_effect_source_refs)

        from torch.export._trace import _ExportModuleSpecTrackerDict

        potential_side_effects = []
        for var in self.side_effects._get_modified_vars():
            if hasattr(var, "mutation_type"):
                mut_type = var.mutation_type
                # Skip codegen-specific mutations that never materialize as
                # externally visible Python side effects.
                if isinstance(
                    mut_type, (AttributeMutationExisting, ValueMutationExisting)
                ):
                    if isinstance(var, UserDefinedDictVariable) and isinstance(
                        var.value, _ExportModuleSpecTrackerDict
                    ):
                        if populate_export_metadata:
                            for (
                                k,
                                v,
                            ) in (
                                var.items.items()  # pyrefly: ignore[missing-attribute]
                            ):
                                # pyrefly: ignore [implicit-any]
                                specs = {}
                                # pyrefly: ignore[missing-attribute]
                                for k_spec, val in v.items.items():
                                    specs[k_spec.vt.as_python_constant()] = (
                                        val.as_python_constant()
                                    )
                                if ["in_spec", "out_spec"] != list(specs.keys()):
                                    raise AssertionError(
                                        f"Expected specs keys to be ['in_spec', 'out_spec'], got {list(specs.keys())}"
                                    )
                                self.export_metadata.module_call_spec[
                                    # pyrefly: ignore[missing-attribute]
                                    k.vt.as_python_constant()
                                ] = specs
                    # export uses tracepoint pass to dump submodule inp/out spec
                    # into global state, so we filter it here
                    if not (
                        isinstance(var, UserDefinedDictVariable)
                        and isinstance(var.value, _ExportModuleSpecTrackerDict)
                    ):
                        potential_side_effects.append(var)

        return [_get_source_debug_name(var.source) for var in potential_side_effects]

    def get_chained_attr_source(self, base: Source, path: str) -> AttrSource:
        parts = path.split(".")
        key = (base, parts[0])
        if key not in self.attr_source_cache:
            self.attr_source_cache[key] = AttrSource(base, parts[0])
        result = self.attr_source_cache[key]
        for part in parts[1:]:
            key = (result, part)
            if key not in self.attr_source_cache:
                self.attr_source_cache[key] = AttrSource(result, part)
            result = self.attr_source_cache[key]
        return result

    def get_chained_param_buffer_source(
        self, base: Source, path: str
    ) -> "ParamBufferSource":
        parts = path.rsplit(".", 1)
        if len(parts) == 1:
            return ParamBufferSource(base, path)
        intermediate_base = self.get_chained_attr_source(base, parts[0])
        return ParamBufferSource(intermediate_base, parts[1])

    def mark_bytecode_tracing_start(self) -> None:
        # Make this pass's timings the target of bytecode_tracing_timed on this
        # thread. mark_bytecode_tracing_stop closes the stack (closing twice is
        # a no-op), which restores the enclosing pass's timings. An ExitStack
        # callback, unlike a generator context manager, never runs from GC.
        btt = torch._C._dynamo.bytecode_tracing_timed
        self.compiler_trace_stack.callback(
            btt.set_active, btt.set_active(self.bytecode_tracing_timings.c_timings)
        )
        self.compiler_trace_stack.enter_context(
            dynamo_timed(
                "bytecode_tracing",
                log_pt2_compile_event=True,
            )
        )
        # Start profiler timing for the root function
        if config.dynamo_profiler:
            from torch._dynamo.dynamo_profiler import DynamoProfilerState

            if self.profiler_state is None:
                self.profiler_state = DynamoProfilerState()
            code = self.root_tx.f_code
            self.profiler_state.push(
                code.co_name,
                code.co_filename,
                code.co_firstlineno,
                time.time_ns(),
            )

    def mark_bytecode_tracing_stop(self) -> None:
        self.bytecode_tracing_timings.report_and_reset()
        self.compiler_trace_stack.close()
        # Record profiler timing for the root function and dump stats
        if config.dynamo_profiler and self.profiler_state is not None:
            from torch._dynamo.dynamo_profiler import FunctionTraceTiming

            stack_entry = self.profiler_state.pop()
            trace_end_ns = time.time_ns()
            if stack_entry is not None:
                cumtime_ns = trace_end_ns - stack_entry.start_time_ns
                tottime_ns = cumtime_ns - stack_entry.child_time_ns
                timing = FunctionTraceTiming(
                    func_name=stack_entry.func_name,
                    filename=stack_entry.filename,
                    firstlineno=stack_entry.firstlineno,
                    cumtime_ns=cumtime_ns,
                    tottime_ns=tottime_ns,
                    bytecode_count=len(self.root_tx.f_code.co_code),
                    inline_depth=0,
                    caller_func_name=None,
                    caller_filename=None,
                    caller_firstlineno=None,
                    is_primitive_call=stack_entry.is_primitive_call,
                    call_stack=(),
                )
                self.profiler_state.record_timing(timing)

            # Dump profiler stats
            output_file = None
            if isinstance(config.dynamo_profiler, str):
                output_file = config.dynamo_profiler
            self.profiler_state.dump_stats(output_file)

    def install_builtins_dict_in_fglobals(self) -> str:
        f_builtins = get_builtins_dict(self.global_scope)
        return self.install_global("__builtins_dict__", f_builtins)

    def add_backward_state_hook(
        self, hook: VariableTracker, prefix: str = "hook"
    ) -> tuple[str, torch.fx.Proxy]:
        name = f"{prefix}{len(self.backward_state)}"
        if name in self.backward_state:
            raise AssertionError(
                f"backward_state hook name '{name}' already registered"
            )
        self.backward_state[name] = hook
        return name, self.get_backward_state_proxy()

    def get_backward_state_proxy(self) -> torch.fx.Proxy:
        if self.backward_state_proxy is None:
            if self.export:
                unimplemented(
                    gb_type="backward_state does not support export",
                    context="",
                    explanation="Compiled autograd doesn't work with `torch.export`.",
                    hints=[],
                )
            example_value = BackwardState()
            self.backward_state_proxy = self.root_tracer.create_graph_input(
                "dynamo_backward_state",
                type(example_value),
                example_value,
                source=BackwardStateSource(),
            )
            self.backward_state_proxy.node.meta["grapharg"] = BackwardStateGraphArg()
            self.backward_state_var = self.new_var()
        return self.backward_state_proxy

    # This gets its own helper function so guards DEBUG logs are more informative
    def init_ambient_guards(self) -> None:
        # Register a SHAPE_ENV guard to make sure we setup shape guards
        # that show up in ShapeEnv
        self.guards.add(ShapeEnvSource().make_guard(GuardBuilder.SHAPE_ENV))

        self.guards.add(
            GlobalStateSource().make_guard(GuardBuilder.DETERMINISTIC_ALGORITHMS)
        )

        self.guards.add(GlobalStateSource().make_guard(GuardBuilder.GRAD_MODE))

        self.guards.add(GlobalStateSource().make_guard(GuardBuilder.DEFAULT_DEVICE))

        self.guards.add(GlobalStateSource().make_guard(GuardBuilder.FX_ANNOTATION))

        self.guards.add(GlobalStateSource().make_guard(GuardBuilder.GLOBAL_STATE))
        self.guards.add(
            GlobalStateSource().make_guard(GuardBuilder.TORCH_FUNCTION_STATE)
        )

        ci = torch._C._functorch.peek_interpreter_stack()
        if ci is not None:
            self.guards.add(
                GlobalStateSource().make_guard(GuardBuilder.FUNCTORCH_STACK_MATCH)
            )
        if not torch._dynamo.compiled_autograd.in_compiled_autograd_region:
            self.guards.add(
                GlobalStateSource().make_guard(
                    GuardBuilder.AUTOGRAD_SAVED_TENSORS_HOOKS
                )
            )

    def maybe_install_saved_tensors_hooks_subgraphs(self) -> list[str] | None:
        if torch._dynamo.compiled_autograd.in_compiled_autograd_region:
            return None

        get_hooks = torch._functorch._aot_autograd.utils.top_saved_tensors_hooks
        are_inline_hooks = (
            torch._functorch._aot_autograd.utils.saved_tensors_hooks_are_inlineable
        )
        hooks = get_hooks()
        if not are_inline_hooks(hooks):
            return None

        # If GraphModule provided by user contains fx.wrap,
        # We can only rely on user provided cache hash in this case.
        # If user did not provide cache hash - then we always bypass cache.

        pack_gm, unpack_gm = hooks
        pack_subgraph_name = self.install_subgraph(
            "saved_tensors_hooks_pack",
            torch.fx.GraphModule(self.nn_modules, pack_gm.graph),
        )
        unpack_subgraph_name = self.install_subgraph(
            "saved_tensors_hooks_unpack",
            torch.fx.GraphModule(self.nn_modules, unpack_gm.graph),
        )
        if pack_subgraph_name != "saved_tensors_hooks_pack_0":
            raise AssertionError(
                f"Expected pack_subgraph_name to be 'saved_tensors_hooks_pack_0', got '{pack_subgraph_name}'"
            )
        if unpack_subgraph_name != "saved_tensors_hooks_unpack_0":
            raise AssertionError(
                f"Expected unpack_subgraph_name to be 'saved_tensors_hooks_unpack_0', got '{unpack_subgraph_name}'"
            )
        return [pack_subgraph_name, unpack_subgraph_name]

    def synthetic_graph_input(
        self,
        fn: Callable[..., Any],
        args: tuple[Any, ...],
        ctor_arg_sources: tuple[Source | VariableTracker | None, ...] | None = None,
    ) -> VariableTracker:
        """
        call fn(*args) before the graph runs and turn the result into a fake input.
        Each arg is codegen'd from its entry in ctor_arg_sources (a Source, or a
        VariableTracker that reconstructs it), or as a constant if that is None.
        """
        example_value = fn(*args)
        varname = self.new_var()
        cg = PyCodegen(self.root_tx)
        cg.add_push_null(
            lambda: cg.load_import_from(
                fn.__module__,
                fn.__name__,
            )
        )
        if ctor_arg_sources:
            cg.foreach(
                src if src is not None else variables.ConstantVariable.create(val)
                for val, src in zip(args, ctor_arg_sources)
            )
        else:
            cg.foreach(map(variables.ConstantVariable.create, args))
        cg.call_function(len(args), False)
        cg.store(varname)
        self.pregraph_bytecode.extend(cg.get_instructions())
        source = SyntheticLocalSource(varname)
        # invoke_subgraph re-creates synthetic inputs from these sources, which it
        # can't do for a VariableTracker.
        if not any(isinstance(s, VariableTracker) for s in ctor_arg_sources or ()):
            sources = cast(tuple[Source | None, ...] | None, ctor_arg_sources)
            self.synthetic_source_ctor_info[source] = (fn, args, sources)
        result = VariableTracker.build(self.root_tx, example_value, source)
        # Realize the VT because we will delete the guards on it in the next line.
        result = result.realize()
        TracingContext.get().guards_context.dynamo_guards.remove_guards_with_source(
            source
        )
        return result

    def add_cleanup_hook(self, fn: Callable[[], Any]) -> None:
        self.cleanup_hooks.append(fn)

    def call_cleanup_hooks(self) -> None:
        for hook in reversed(self.cleanup_hooks):
            hook()
        self.cleanup_hooks.clear()

    @property
    def root_tracer(self) -> "SubgraphTracer":
        return self.tracers[0]

    @property
    def current_tracer(self) -> "SubgraphTracer":
        return self.tracers[-1]

    def is_root_tracer(self) -> bool:
        # Helper to tell if we are inside the higher order operator tracing.
        return len(self.tracers) == 1

    def check_input_mutation_on_current_stream(
        self, tx: "InstructionTranslatorBase"
    ) -> None:
        """Record which stream index has input mutations by comparing current
        tensor versions against the versions captured at graph input creation."""
        if not hasattr(tx, "symbolic_stream_state"):
            return
        if not tx.symbolic_stream_state.in_stream_context():
            return

        tracer = self.root_tracer
        if self._last_checked_input_versions is None:
            self._last_checked_input_versions = dict(
                enumerate(tracer._input_versions_at_beginning)
            )

        cur_stream_index = tx.symbolic_stream_state.cur_stream_id()
        input_idx = 0
        for node in tracer.graph.nodes:
            if node.op != "placeholder":
                break
            example_value = node.meta.get("example_value")
            if not isinstance(example_value, torch.Tensor):
                continue
            prev_version = self._last_checked_input_versions.get(input_idx)
            cur_version = example_value._version
            if prev_version is not None and cur_version > prev_version:
                if cur_stream_index not in self._input_mutation_streams:
                    self._input_mutation_streams[cur_stream_index] = (
                        TracingContext.extract_stack()
                    )
                self._last_checked_input_versions[input_idx] = cur_version
            input_idx += 1

    _EVENT_INPUT_MUTATION_FIX = (
        "To fix this, either:\n"
        "  1. Move the input mutation after the event.record() call.\n"
        "  2. Record the event outside the compiled region:\n"
        "       compiled_fn(x)\n"
        "       event.record(stream)  # after torch.compile returns\n"
        "  3. Insert a graph break before recording:\n"
        "       torch._dynamo.graph_break()\n"
        "       event.record(stream)\n"
        "  4. Record the event on a stream that has no input mutations."
    )

    def check_event_record_after_input_mutation(
        self,
        stream_value: Any,
        *,
        event_value: Any,
        event_has_source: bool,
    ) -> None:
        """Error if an event is being recorded on a stream that already has
        an input mutation. Called at record time so ordering is naturally
        respected — records before mutations won't trigger this.

        The hazard needs an observer outside the compiled region: a waiter
        that syncs on the event and then reads the mutated input's real
        storage, which the epilogue copy_() has not yet updated (in-graph
        waits only see the functionalized dataflow, which is correct
        regardless).  An event constructed during tracing can only gain
        such an observer by escaping the region, so for those
        (``event_has_source=False``) the error is deferred: the violation
        records the event and the recording stream as its first handles and
        is raised either by
        :meth:`raise_pending_event_record_violations_if_escaping` when any
        handle escapes, or by
        :meth:`_add_event_record_violation_handle` as soon as a handle that
        is reachable from outside by construction picks it up.  Pre-existing
        events (reachable from outside by construction) error immediately.
        """
        mutation_stack = self._input_mutation_streams.get(id(stream_value))
        if mutation_stack is None:
            return

        record_stack = TracingContext.extract_stack()

        msg = (
            "An event was recorded on a stream where a graph input was "
            "previously mutated. The input mutation is applied via copy_() "
            "in the runtime epilogue after the graph executes, so the event "
            "would not capture the mutation, leading to incorrect "
            "synchronization.\n\n"
            "Input mutation occurred here:\n"
            f"{''.join(mutation_stack.format())}\n"
            "Event record occurred here:\n"
            f"{''.join(record_stack.format())}\n" + self._EVENT_INPUT_MUTATION_FIX
        )
        if not event_has_source:
            # The recording stream is a handle too.  It only covers the
            # epilogue copy while it remains the last stream to write the
            # input: a later mutation on another stream moves the copy there,
            # leaving a sync on this stream ordered after the record but still
            # before the input is updated.  Which stream ends up owning the
            # copy is a backend scheduling decision, not visible here, so the
            # stream is treated as exposed either way.
            self._pending_event_record_violations.append(
                ([event_value, stream_value], msg)
            )
            return
        raise RuntimeError(msg)

    def _add_event_record_violation_handle(
        self, carrier: Any, exposed_by: Any, carrier_has_source: bool
    ) -> None:
        for handles, msg in self._pending_event_record_violations:
            if not any(h is exposed_by for h in handles):
                continue
            if carrier_has_source:
                # Came from outside the region, so it is reachable there by
                # construction and no escape analysis is needed -- the same
                # reason a pre-existing event errors at record time.
                # Deliberately conservative: whether the caller ever
                # synchronizes on it is not knowable from in here, so a handle
                # that reaches outside errors even if it is never used that way.
                raise RuntimeError(msg)
            if not any(h is carrier for h in handles):
                handles.append(carrier)
            return

    def note_stream_waited_on_event(
        self, stream_value: Any, event_value: Any, stream_has_source: bool
    ) -> None:
        """Waiting on an event orders the waiting stream after that event, so
        if the event has a deferred violation the stream becomes another way to
        observe it from outside the compiled region."""
        self._add_event_record_violation_handle(
            stream_value, event_value, stream_has_source
        )

    def note_stream_waited_on_stream(
        self, waiting_value: Any, waited_on_value: Any, waiting_has_source: bool
    ) -> None:
        """wait_stream orders the waiting stream after everything already queued
        on the waited-on stream, so if that stream exposes a deferred violation
        the waiting stream becomes another way to observe it."""
        self._add_event_record_violation_handle(
            waiting_value, waited_on_value, waiting_has_source
        )

    def note_event_recorded_on_stream(
        self, event_value: Any, stream_value: Any, event_has_source: bool
    ) -> None:
        """Recording onto a stream that already exposes a deferred violation
        makes the new event expose it too."""
        self._add_event_record_violation_handle(
            event_value, stream_value, event_has_source
        )

    def raise_pending_event_record_violations_if_escaping(
        self,
        tx: "InstructionTranslatorBase",
        all_stack_values: list[list[VariableTracker]],
    ) -> None:
        """Escape analysis for deferred record-after-input-mutation
        violations (see :meth:`check_event_record_after_input_mutation`).

        A violation escapes if the VariableTracker of any of its handles --
        the recorded event, or a stream or event that later picked the
        violation up -- is reachable from the values reconstructed at
        subgraph exit (return values and locals live across a graph break,
        via ``all_stack_values``) or from surviving side effects (attribute
        stores etc.; dead sourceless objects have already been pruned by the
        caller).
        """
        if not self._pending_event_record_violations:
            return
        from .variables.streams import EventVariable, StreamVariable

        # id() of each handle -> index of the violation it would expose.  Safe
        # to snapshot: handles are only appended while tracing, never during a
        # scan, and the violations list keeps each one alive for the lookup.
        handle_to_violation = {
            id(handle): i
            for i, (handles, _) in enumerate(self._pending_event_record_violations)
            for handle in handles
        }
        escaped: set[int] = set()

        def _check(var: VariableTracker) -> None:
            # type.__instancecheck__ avoids realizing lazy
            # VariableTrackers, which would install guards inside
            # compile_subgraph.  Skipping unrealized lazy VTs cannot hide a
            # handle: every handle is sourceless (see
            # check_event_record_after_input_mutation and
            # _add_event_record_violation_handle, which raise rather than
            # defer once a source is involved) and a lazy VT always has one.
            if type.__instancecheck__(EventVariable, var):
                value = cast(EventVariable, var).value
            elif type.__instancecheck__(StreamVariable, var):
                value = cast(StreamVariable, var).value
            else:
                return
            violation = handle_to_violation.get(id(value))
            if violation is not None:
                escaped.add(violation)

        roots: list[Any] = [all_stack_values]
        # Attribute stores AND value mutations on tracked objects (list
        # appends, dict inserts, ...) both replay at subgraph exit, so a
        # pending event reachable from either is observable outside.
        # store_attr_mutations also retains entries that only exist so
        # close_local_generators can trace a generator's finally block; those
        # are never reconstructed, so nothing outside can observe them.  Mirror
        # prune_dead_object_new's liveness test to drop them: it removes dead
        # new objects from id_to_variable, and anything else is live by
        # definition there.  A generator that does escape is covered by
        # all_stack_values instead.
        live_vars = {id(v) for v in self.side_effects.id_to_variable.values()}
        roots.extend(
            k
            for k in self.side_effects.store_attr_mutations
            if not isinstance(k.mutation_type, AttributeMutationNew)
            or id(k) in live_vars
        )
        roots.extend(self.side_effects._get_modified_vars())
        # backward_state and tensor_hooks can also keep objects alive across
        # the subgraph boundary; include them so the escape scan sees any
        # event reachable from them.
        #
        # save_for_backward is excluded: an Event handed to it never comes
        # back out.  _get_tensors_to_save (a static helper in
        # torch/csrc/autograd/python_function.cpp, so it will not turn up in
        # a Python grep) keeps only Tensors, erroring on anything else when
        # is_executable and silently dropping it otherwise, and clears
        # to_save either way, so ctx.saved_tensors can never hand the event
        # to an outside waiter.
        #
        # local_generators is excluded: a directly returned generator
        # is rewritten to a ListIteratorVariable before compile_subgraph
        # (so its items are already in all_stack_values), and one
        # surviving a graph break is itself in all_stack_values with
        # remaining_items populated by codegen_suffix before the second
        # (post-codegen_suffix) call to this method in compile_subgraph
        # -- see the comment there.
        roots.append(self.backward_state)
        roots.append(self.side_effects.tensor_hooks)
        # tx.debug_locals holds args to reorderable logging calls (e.g.
        # print).  This method and codegen_suffix are always called with
        # the same tx within one compile_subgraph invocation, and
        # codegen_suffix iterates exactly tx.debug_locals -- with the fast
        # path that skips codegen_suffix entirely gated on
        # `not tx.debug_locals` -- so this root always matches what
        # actually gets emitted.  A different frame's own debug_locals
        # (relevant only under nested_graph_breaks) is a separate,
        # pre-existing gap: see the TODO on the codegen_suffix loop
        # below.
        roots.extend(args for _, args in tx.debug_locals)
        # visit() walks dict keys as well as values, so events stored as set
        # elements or dict keys (wrapped in HashableTracker) are reached.
        VariableTracker.visit(_check, roots, side_effects=self.side_effects)

        escaped_violations = [
            msg
            for i, (_, msg) in enumerate(self._pending_event_record_violations)
            if i in escaped
        ]
        # Violations that did not escape stay pending rather than being
        # cleared: close_local_generators and codegen_suffix run between the
        # two scans in compile_subgraph and can make one escape through a
        # mutation this scan cannot see yet.  Anything still pending after
        # the final scan never escaped and is correctly never raised.
        if escaped_violations:
            raise RuntimeError("\n\n".join(escaped_violations))

    @property
    def graph(self) -> torch.fx.Graph:
        return self.current_tracer.graph

    # TODO(rzou): can delete after we refactor speculate_subgraph to use nested GraphTracer.
    @graph.setter
    def graph(self, value: torch.fx.Graph) -> None:
        self.current_tracer.graph = value

    @property
    def input_name_to_proxy(self) -> dict[str, fx.Proxy]:
        return self.current_tracer.input_name_to_proxy

    @property
    def real_value_cache(self) -> dict[fx.Node, torch.Tensor]:
        return self.current_tracer.real_value_cache

    @property
    def bound_symbols(self) -> dict[sympy.Symbol, Union[torch.fx.Proxy, "LazyProxy"]]:
        return self.current_tracer.bound_symbols

    # If you are here, and you're looking for create_graph_input,
    # to avoid ambiguity, please call one of the following:
    # - self.current_tracer.create_graph_input
    # - self.root_tracer.create_graph_input
    # See NOTE [HigherOrderOperator tracing design] for more context.

    def create_proxy(self, *args: Any, **kwargs: Any) -> torch.fx.Proxy:
        return self.current_tracer.create_proxy(*args, **kwargs)

    def create_node(self, *args: Any, **kwargs: Any) -> torch.fx.Node:
        return self.current_tracer.create_node(*args, **kwargs)

    def remove_node(self, *args: Any, **kwargs: Any) -> None:
        return self.current_tracer.remove_node(*args, **kwargs)

    @contextlib.contextmanager
    def subtracer(
        self,
        source_target: Target | None,
        prior_tracer: Optional["SubgraphTracer"],
        description: str | None = None,
    ) -> Generator["SubgraphTracer", None, None]:
        new_scope_ctx = enter_new_scope()
        try:
            if prior_tracer:
                # Lineage MUST stay preserved
                if prior_tracer.parent is not self.current_tracer:
                    raise AssertionError(
                        "prior_tracer.parent must be the current tracer to preserve lineage"
                    )
            new_scope_ctx.__enter__()
            tracer = (
                prior_tracer
                if prior_tracer
                else SubgraphTracer(
                    self,
                    parent=self.current_tracer,
                    source_target=source_target,
                    is_export=self.current_tracer.is_export,
                    description=description,
                )
            )
            self.tracers.append(tracer)
            yield tracer
        finally:
            new_scope_ctx.__exit__(None, None, None)
            self.tracers.pop()

    @property
    def output(self) -> "OutputGraph":
        return self

    @property
    def fake_mode(self) -> torch._subclasses.FakeTensorMode | CppFakeTensorMode:
        if self.tracing_context.fake_mode is None:
            raise AssertionError("tracing_context.fake_mode must not be None")
        return self.tracing_context.fake_mode

    @property
    def shape_env(self) -> ShapeEnv:
        if self.tracing_context.fake_mode is None:
            raise AssertionError("tracing_context.fake_mode must not be None")
        if self.tracing_context.fake_mode.shape_env is None:
            raise AssertionError("tracing_context.fake_mode.shape_env must not be None")
        return self.tracing_context.fake_mode.shape_env

    @property
    def guards(self) -> torch._guards.GuardsSet:
        return self.tracing_context.guards_context.dynamo_guards

    @property
    def nn_modules(self) -> dict[str, Any]:
        return self.tracing_context.module_context.nn_modules

    @property
    def aotautograd_guards(self) -> list[torch._guards.GuardEnvExpr]:
        return self.tracing_context.guards_context.aotautograd_guards

    def save_global_state(
        self, out: dict[str, tuple[Callable[..., Any], bool]] | None = None
    ) -> None:
        """
        Saves to out if it is provided. Else saves to the tracing context's global_state.
        """
        global_state = cast(
            dict[str, tuple[Callable[..., Any], bool]],
            (
                out
                if out is not None
                else self.tracing_context.global_context.global_state
            ),
        )

        global_state["grad_enabled"] = (torch.set_grad_enabled, torch.is_grad_enabled())

        gpu_type = (
            acc.type if (acc := torch.accelerator.current_accelerator()) else "cuda"
        )
        global_state["autocast_enabled"] = (
            functools.partial(torch.set_autocast_enabled, gpu_type),
            torch.is_autocast_enabled(gpu_type),
        )
        global_state["autocast_cpu_enabled"] = (
            functools.partial(torch.set_autocast_enabled, "cpu"),
            torch.is_autocast_enabled("cpu"),
        )
        global_state["autocast_gpu_dtype"] = (  # type:ignore[assignment]
            functools.partial(torch.set_autocast_dtype, gpu_type),
            torch.get_autocast_dtype(gpu_type),
        )
        global_state["autocast_cpu_dtype"] = (  # type:ignore[assignment]
            functools.partial(torch.set_autocast_dtype, "cpu"),
            torch.get_autocast_dtype("cpu"),
        )
        global_state["autocast_cache_enabled"] = (
            torch.set_autocast_cache_enabled,
            torch.is_autocast_cache_enabled(),
        )

    def push_tx(self, tx: "InstructionTranslatorBase") -> None:
        self._current_tx.append(tx)

    def pop_tx(self) -> "InstructionTranslatorBase":
        return self._current_tx.pop()

    @property
    def current_tx(self) -> "InstructionTranslatorBase":
        return self.root_tx if not self._current_tx else self._current_tx[-1]

    def resolve_source_value(self, source: Source) -> Any:
        """
        Resolve the runtime value a Source points to using root_tx's frame.

        Useful to inspect the python object associated with the source during
        debugging. Will also be used by invoke subgraph caching later on.
        """
        return source.get_value(
            {"G": self.root_tx.f_globals, "L": self.root_tx.f_locals},
            {},
            {},  # type: ignore[arg-type]
        )

    def count_calls(self) -> int:
        return count_calls(self.graph)

    def is_empty_graph(self) -> bool:
        return len(list(self.graph.nodes)) == 0

    def has_outputs(self) -> bool:
        return len([x for x in self.graph.nodes if x.op == "output"]) > 0

    def get_submodule(self, keys: str) -> torch.nn.Module | Any:
        if not keys:
            raise AssertionError("keys must be a non-empty string")
        obj: torch.nn.Module | dict[str, torch.nn.Module] = self.nn_modules
        for k in keys.split("."):
            if isinstance(obj, dict):
                obj = obj[k]
            else:
                obj = getattr(obj, k)
        return obj

    def new_var(self, name: str = "tmp") -> str:
        existing = set(self.code_options["co_varnames"])
        # In common case, this will be O(1)
        while True:
            var = f"{name}_{next(self.unique_var_id)}"
            if var not in existing:
                self.code_options["co_varnames"] += (var,)
                return var

    def update_co_names(self, name: str) -> None:
        """Ensure self.code_options.co_names contains name"""
        if name not in self.code_options["co_names"]:
            self.code_options["co_names"] += (name,)

    @staticmethod
    def module_key_name(*names: Any) -> str:
        # create a new unique name
        name = "_".join(map(str, names))
        # Strip _buffers[..]/_parameters[..]/_modules[..] names
        name = re.sub(
            r"\._(?:modules|parameters|buffers)\[(['\"])([^'\"\]]+)\1\]", r".\2", name
        )
        # Replace getattr(a, b) with a.b
        name = re.sub(
            r"getattr\(\s*([^,]+?)\s*,\s*(['\"])([^'\"]+)\2\s*\)", r"\1.\3", name
        )
        # Strip the guard lookup L/G access
        name = re.sub(r"^[GL]\['?(.*?)'?\]$", r"\1", name)
        # e.g. replace abc.xyz[123].qkv with abc.xyz_123.qkv
        name = re.sub(r"\[(\d+)\]", r"_\g<1>", name)
        # e.g. replace abc.xyz_123.qkv with abc_xyz_123_qkv
        name = re.sub(r"[^a-zA-Z0-9]", "_", name)

        if not name or not name[0].isalpha():
            name = "sub" + name

        return name

    def register_static_attr_and_return_proxy(
        self, attr_prefix: str, attr_value: object
    ) -> fx.Proxy:
        # Check if the module already exists, if it does, return the already
        # added proxy. This is important for executorch tests.
        if isinstance(attr_value, torch.nn.Module):
            for name, mod in self.nn_modules.items():
                if mod is attr_value:
                    proxy = self.create_proxy("get_attr", name, (), {})
                    return proxy

        attr_name = get_unique_name_wrt(attr_prefix, self.nn_modules)
        # TODO `nn_modules` has been historically overloaded to store a lot more
        # than just nn module objects, fix that.
        self.nn_modules[attr_name] = attr_value
        proxy = self.create_proxy("get_attr", attr_name, (), {})
        set_example_value(proxy.node, attr_value)
        return proxy

    def register_attr_or_module(
        self,
        target: torch.nn.Module | torch.Tensor | Any,
        *names: Any,
        **options: Any,
    ) -> VariableTracker:
        if is_dynamic_nn_module(target, self.export):
            # Instead of returning UnspecializedNNModuleVariable, call
            # VariableTracker.build so that it is tracked for mutation.
            return VariableTracker.build(self.current_tx, target, **options)

        options = dict(options)
        if "source" not in options:
            raise AssertionError("'source' must be provided in options")
        source = options["source"]
        if isinstance(source, ParamBufferSource):
            raise AssertionError(
                f"source must not be a ParamBufferSource, got {source}"
            )

        if isinstance(target, torch.Tensor):
            tracer = self.current_tracer
            if not self.is_root_tracer():
                # For higher order ops, we don't want to insert the get_attr in
                # innermost graph. Instead, we want to raise the params/buffers
                # as inputs to the higher-order graph, and register them as
                # get_attrs in the root tracer.

                # Note that Dynamo will still call lift_tracked_freevar_to_input
                # when these inputs are encountered for the inner graph. The
                # only difference is what happens at the root tracer for
                # nn.Parameters vs free inputs. The free inputs are registered
                # as placeholders in the root graph, whereas the nn.Parameters
                # are registered as get_attr nodes in the root graph.
                tracer = self.root_tracer

            def wrap_name(module_key: str) -> VariableTracker:
                if self.param_name_to_source is None:
                    raise AssertionError("param_name_to_source must not be None")
                self.param_name_to_source[module_key] = source

                # Check if the attr has already been registered. This can happen
                # when two different sources point to the same tensor.
                if self.root_tx is None:
                    raise AssertionError("root_tx must not be None")
                if target in self.root_tx.output.side_effects:
                    return self.root_tx.output.side_effects[target]

                if get_static_address_type(target) == "guarded" and not isinstance(
                    source, NumpyTensorSource
                ):
                    install_guard(source.make_guard(GuardBuilder.ID_MATCH))
                elif not is_constant_source(source):
                    install_guard(source.make_guard(GuardBuilder.TENSOR_MATCH))

                vt = wrap_fx_proxy(
                    self.root_tx,
                    tracer.create_proxy("get_attr", module_key, (), {}),
                    example_value=target,
                    **options,
                )

                # Track the object so to avoid duplicate registration in case of
                # different sources pointing to the same tensor object.
                vt = self.root_tx.output.side_effects.track_object_existing(target, vt)

                if "tensor_dict" in vt.as_proxy().node.meta:
                    raise AssertionError(
                        "'tensor_dict' already exists in proxy node meta"
                    )
                # pyrefly: ignore [bad-argument-type]
                vt.as_proxy().node.meta["tensor_dict"] = _extract_tensor_dict(target)

                return vt

        elif isinstance(target, torch.nn.Module):
            if not isinstance(target, torch.nn.Module):
                raise AssertionError(
                    f"target must be a torch.nn.Module, got {type(target)}"
                )

            if source:
                install_guard(source.make_guard(GuardBuilder.NN_MODULE))

                def wrap_name(module_key: str) -> VariableTracker:
                    return VariableBuilder.create_internal_nn_module(
                        target, module_key, **options
                    )

            else:
                # This is Dynamo created graph module, e.g., graph module coming
                # from higher order ops. NNModuleVariable tracker can't be
                # sourceless, so let's return a unspecializedNNModule variable
                # tracker.
                def wrap_name(module_key: str) -> VariableTracker:
                    return SourcelessUserDefinedObjectBuilder.create(
                        self.current_tx, target, **options
                    )

        elif isinstance(target, (torch.SymInt, torch.SymFloat)):
            # HACKY CODE REGION BEGIN
            # WE ARE PIGGYBACKING ON EXISTING INFRA TO REGISTER ATTRS
            # This ultimately gets written to self.nn_modules, which is unfortunate
            # Attrs that are tensors and symints and such need to be migrated to have their
            # own storage
            # alas, this is like this for now

            def wrap_name(module_key: str) -> VariableTracker:
                return SymNodeVariable.create(
                    self.root_tx,
                    self.create_proxy("get_attr", module_key, (), {}),
                    sym_num=target,
                    **options,
                )

            # HACKY CODE REGION END
        elif is_custom_class(type(target)):
            # HACKY CODE REGION BEGIN
            # Same as SymInt/SymFloat above: piggybacking on self.nn_modules
            # to store opaque objects as graph attributes.

            tracer = self.current_tracer
            if not self.is_root_tracer():
                tracer = self.root_tracer

            def wrap_name(module_key: str) -> VariableTracker:
                fake_script_obj = torch._library.fake_class_registry.maybe_to_fake_obj(
                    self.fake_mode, target
                )
                proxy = tracer.create_proxy("get_attr", module_key, (), {})
                set_example_value(proxy.node, fake_script_obj)
                return torch._dynamo.variables.script_object.CustomClassObjectVariable.create(
                    proxy, fake_script_obj, tx=self.root_tx, **options
                )

            # HACKY CODE REGION END

        else:

            def wrap_name(module_key: str) -> VariableTracker:
                self.output.update_co_names(module_key)
                self.global_scope[module_key] = target
                return VariableTracker.build(
                    self,  # type: ignore[arg-type]
                    target,
                    ConstantSource(source_name=module_key),
                )

        for k, v in self.nn_modules.items():
            if v is target:
                # it already exists
                return wrap_name(k)

        name = OutputGraph.module_key_name(*names)
        name = get_unique_name_wrt(name, self.nn_modules, self.global_scope)
        self.nn_modules[name] = target
        if isinstance(target, torch.nn.Module):

            def register_leaf_name(leaf_name: str) -> None:
                if self.param_name_to_source is None:
                    raise AssertionError("param_name_to_source must not be None")
                new_source = self.get_chained_param_buffer_source(source, leaf_name)
                new_name = f"{name}.{leaf_name}"
                self.param_name_to_source[new_name] = new_source
                if isinstance(source, LocalSource):
                    self.dynamo_flat_name_to_original_fqn[
                        OutputGraph.module_key_name(new_source.name)
                    ] = leaf_name

            # annoying, but there are cases when we do not have parameters
            # see test_nn_moduledict_contains
            if hasattr(target, "_parameters"):
                for leaf_name, _ in target.named_parameters():
                    register_leaf_name(leaf_name)
            if hasattr(target, "_buffers"):
                for leaf_name, _ in target.named_buffers():
                    register_leaf_name(leaf_name)

        return wrap_name(name)

    def handle_aliases_for_stolen_lists(
        self,
        tx: "InstructionTranslatorBase",
        stack_values: list[VariableTracker],
    ) -> tuple[list[Instruction], dict[Source, Source]]:
        # If list inputs are stolen, but still needed after the function call, create aliases to keep them alive
        maybe_gm = self.local_scope.get("self")
        stolen_list_names = get_locals_to_steal(maybe_gm)
        if not stolen_list_names:
            return [], {}

        alias_insts = []
        needs_alias: dict[str, list[VariableTracker]] = {}

        # Match codegen_suffix's reconstruction roots, including inlined frames.
        reconstruct_values: list[Any] = [
            stack_values,
            self.side_effects._get_modified_vars(),
            self.side_effects.save_for_backward,
            self.side_effects.tensor_hooks,
            self.backward_state,
            tx.debug_locals,
        ]
        cur_tx = tx
        while cur_tx.parent is not None:
            reconstruct_values.append(cur_tx.post_prune_cell_and_freevars)
            cur_tx = cur_tx.parent

        def visit(x: VariableTracker) -> None:
            if not (
                (
                    x not in self.side_effects.store_attr_mutations
                    or isinstance(x.mutation_type, AttributeMutationExisting)
                )
                and isinstance(x.source, GetItemSource)
                and isinstance(x.source.base, LocalSource)
                and x.source.base.local_name in stolen_list_names
            ):
                return

            stolen_name = x.source.base.local_name
            if stolen_name not in needs_alias:
                needs_alias[stolen_name] = []
            needs_alias[stolen_name].append(x)

        VariableTracker.visit(visit, reconstruct_values, side_effects=self.side_effects)

        # pyrefly: ignore [implicit-any]
        visited = {}
        overridden_sources: dict[Source, Source] = {}
        for arg in self.graphargs:
            if not (
                isinstance(arg._example, list)
                and isinstance(arg.source, LocalSource)
                and arg.source.local_name in needs_alias
            ):
                continue

            # arg is a list that will be cleared by the compiled function
            list_name = arg.source.local_name
            if list_name not in self.code_options["co_varnames"]:
                raise AssertionError(f"'{list_name}' not found in co_varnames")
            for x in needs_alias[list_name]:
                # Skip if already handled.
                if x.source in overridden_sources:
                    continue

                # A small codegen optimization because we might have different
                # VariableTrackers that share the same source.
                if x.source is None:
                    raise AssertionError("x.source must not be None")
                list_idx = x.source.index  # type: ignore[attr-defined]
                if list_idx not in visited:
                    alias_name = self.new_var(
                        f"{list_name}_ref"
                    )  # self.new_var already adds unique id suffix

                    visited[list_idx] = alias_name
                    # bytecode of `alias_name = list_name[list_idx]`
                    alias_insts.extend(
                        [
                            create_instruction("LOAD_FAST", argval=list_name),
                            create_load_const(list_idx),
                            create_binary_subscr(),
                            create_instruction("STORE_FAST", argval=alias_name),
                        ]
                    )

                # operate on alias, handled by suffix codegen
                if x.source is None:
                    raise AssertionError("x.source must not be None")
                old_source = x.source
                overridden_sources[old_source] = LocalSource(visited[list_idx])

        # NOTE: we need `overridden_sources` because (1) we want to codegen for
        # these list items to use the new local source, but (2) we want to avoid
        # updating `source` in place because that might break invariants in
        # other parts of Dynamo like guards.
        return alias_insts, overridden_sources

    def _get_stack_values_to_restore(
        self,
        tx: "InstructionTranslatorBase",
        stack_pops: int,
        eager_resume_args: VariableTracker | None = None,
        keep_lazy: dict[int, tuple[Any, Any]] | None = None,
    ) -> tuple[list[VariableTracker], StackLocalsMetadata]:
        """
        Gets the stack + locals values belonging to tx that need to be restored.

        Also prunes dead tx locals and realizes all VTs in the tx's stack.

        NullVariables in stack/locals will NOT be restored, unless they are the top `stack_pops`
        elements of the stack - it is expected that the next instruction to run will pop the top
        `stack_pops` elements of the stack, so we should codegen NULLs.

        Returns:
            - stack_values: stack and locals values that need to be restored
            - meta: locations of NULLs and ContextWrappingVariables in the stack/locals
                (ignores the top `stack_pops` values on the stack)
        """
        tx.prune_dead_locals()

        stack_values = []
        meta = StackLocalsMetadata()

        def ctx_exit_check(var: VariableTracker) -> None:
            if type.__instancecheck__(variables.WithExitFunctionVariable, var):
                raise AssertionError(
                    "Attempted to reconstruct WithExitFunctionVariable outside the stack"
                )

        # realize any unrealized tensor VTs in case they
        # need to be added to self.nn_modules as attributes
        for i, value in enumerate(tx.stack):
            # Allow lazy constants through for values being returned (top of stack)
            allow_lazy_constant = len(tx.stack) - i <= stack_pops
            variables.LazyVariableTracker.realize_all(
                value,
                keep_lazy if value is eager_resume_args else None,
                allow_lazy_constant=allow_lazy_constant,
            )
            # Do not allow non-stack WithExitFunctionVariable reconstructions
            if not isinstance(value, variables.WithExitFunctionVariable):
                VariableTracker.visit(ctx_exit_check, value)
            # ignore top `stack_pops` values on the stack
            if allow_lazy_constant:
                stack_values.append(value)
                continue
            if isinstance(value, NullVariable):
                meta.stack_null_idxes.append(i)
            else:
                stack_values.append(value)
            if isinstance(value, ContextWrappingVariable):
                target_values = (
                    () if value.target_values is None else tuple(value.target_values)
                )
                # NOTE: track index in stack after NULLs have been removed
                meta.stack_ctx_args.append((len(stack_values) - 1, target_values))
                meta.stack_ctx_idxes_orig.append(i)

        meta.num_stack = len(stack_values)

        # Cells are codegen'd by codegen_cells from the symbolic_cellvars
        # registry. A symbolic_locals entry whose name is also a cell/free var
        # is either the cell itself (shared slot) or a colliding fast local
        # (e.g. an inlined comprehension iteration variable shadowing a
        # nonlocal); both are skipped here, consistent with resume argname
        # generation in create_call_resume_at.
        cell_and_freevars = set(tx.cellvars() + tx.freevars())

        # NB: Typically (i.e., for graph compile from RETURN_VALUE),
        # symbolic_locals will be empty at this point, as prune_dead_locals
        # will clear out all of symbolic_locals because RETURN_VALUE is the
        # last instruction and no more locals are used.  The fanciness here
        # is only needed for partial graphs.
        # NOTE: All cell and free variables are represented as CellVariable,
        # so checks for NULLs and context managers in the case of codegen'ing resume
        # functions will not be performed on them. This is expected behavior.
        for k, v in tx.symbolic_locals.items():
            # Do not reconstruct WithExitFunctionVariable!
            VariableTracker.visit(ctx_exit_check, v)
            # Note! this explicitly uses .local_name for matching
            # Failure to do so will cause spurious registrations in val_to_names.
            # This will in turn result in spurious variables showing up in the graph.
            # This was very tricky to debug. For an example, dump the graph at call_user_compiler
            # while running test_subgraphs.py
            # Do not include top-frame unmodified locals here - otherwise, the compiled graph may
            # erroneously include them as part of the return. We manually codegen them afterward.
            if (
                isinstance(v.source, LocalSource)
                and v.source.local_name == k
                and tx is self.root_tx
            ):
                continue
            # Do not load cell/free vars (real cells are handled by
            # codegen_cells; a colliding fast local sharing a cell's name is
            # skipped to match resume argname generation).
            if k in cell_and_freevars:
                continue
            # Do not load variable if it is NULL.
            if sys.version_info >= (3, 12):
                # NOTE: do not use isinstance, since it realizes lazy VT's
                # Continuation function will load the NULL for v.
                if type.__instancecheck__(NullVariable, v):
                    meta.locals_null_keys.append(k)
                    continue
            else:
                # A variable should never be NULL in < 3.12
                if type.__instancecheck__(NullVariable, v):
                    raise AssertionError(
                        "variable should never be NULL in Python < 3.12"
                    )
            meta.locals_names[k] = len(meta.locals_names)
            if isinstance(v, ContextWrappingVariable):
                target_values = (
                    () if v.target_values is None else tuple(v.target_values)
                )
                meta.locals_ctx_args.append((k, target_values))
            stack_values.append(v)

        return stack_values, meta

    def _eager_resume_args(
        self, tx: "InstructionTranslatorBase", stack_pops: int
    ) -> tuple[VariableTracker | None, dict[int, tuple[Any, Any]] | None]:
        inputs = tx.speculation_log.reconstruction_inputs
        args_depth = 2 if sys.version_info >= (3, 14) else 1
        if (
            tx is self.root_tx
            and stack_pops >= args_depth
            and inputs
            and _is_nested_resume_call(tx)
        ):
            args = tx.stack[-args_depth]
            if type(args) is variables.ListVariable and args.source is None:
                keep_lazy: dict[int, tuple[Any, Any]] = {}
                # The first two arguments hold the rest of the resume chain.
                for arg in args.items[2:]:
                    failure = _failed_lazy_input(arg, inputs)
                    if failure is not None:
                        keep_lazy[id(arg)] = (arg, arg)
                        self.reconstruction_guards = self.reconstruction_guards.union(
                            failure.guards
                        )
                if keep_lazy:
                    return args, keep_lazy
        return None, None

    def compile_subgraph(
        self,
        tx: "InstructionTranslatorBase",
        reason: GraphCompileReason,
        stack_pops: int = 0,
    ) -> list[StackLocalsMetadata]:
        """
        Compiles the current subgraph, with inputs w.r.t. self.root_tx, and codegens:
            - Call the compiled subgraph
            - Apply side effects
            - Codegen stack and locals
            - Store the locals

        Python does not allow NULL to be an arg to a function, so we do not codegen NULLs on the stack,
        unless the value is one of the top `stack_pops` values on the stack (these values are expected to be
        popped immediately after this generated code. The prologue of the resume function is expected to restore
        any dropped NULLs.

        Returns stack indices and locals keys where we dropped NULLs, and where we found inactive context manager objects.
        """

        if self.root_tx is None:
            raise AssertionError("root_tx must not be None")

        self._failed_reconstruction = None

        # Finalize shapes_spec wiring: errors if any spec assumption/derived
        # check still has unbound IntVar dependencies (i.e. an IntVar
        # appears in an expression but never as a bare-IntVar input slot).
        if config._dynamic_shapes_spec is not None:
            from torch.fx.experimental.symbolic_shapes import _finalize_spec_wiring

            _finalize_spec_wiring(self.shape_env)

        if not config.nested_graph_breaks:
            # expect to only compile 1 frame
            if self.root_tx is not tx:
                raise AssertionError(
                    "root_tx must be tx when nested_graph_breaks is disabled"
                )

        # bytecode tracing has finished. Pop the context manager for dynamo_timed
        self.mark_bytecode_tracing_stop()

        self.compile_subgraph_reason = reason
        self.should_exit = True
        eager_resume_args, keep_lazy = self._eager_resume_args(tx, stack_pops)

        log.debug("COMPILING GRAPH due to %s", reason)

        # prefix instructions (Python 3.11+)
        prefix_insts: list[Instruction] = []
        for inst in self.root_tx.prefix_insts:
            if inst.opname == "COPY_FREE_VARS":
                prefix_insts.append(
                    create_instruction(
                        "COPY_FREE_VARS",
                        arg=len(self.root_tx.code_options["co_freevars"]),
                    )
                )
            else:
                inst_copy = copy.copy(inst)
                # Prefix instructions are copied without the original
                # exception table range; generated bytecode owns a new body.
                inst_copy.exn_tab_entry = None
                prefix_insts.append(inst_copy)

        # stack values and restore vars for each frame are pushed in reverse order
        # i.e. last element corresponds to root frame (1),
        # first element corresponds to current frame (N)
        all_stack_values = []
        # pyrefly: ignore [implicit-any]
        all_stack_locals_metas = []
        cur_tx: InstructionTranslatorBase | None = tx
        while cur_tx is not None:
            # this should have been checked by the caller
            if not all(block.can_restore() for block in cur_tx.block_stack):
                raise AssertionError(
                    "all blocks in cur_tx.block_stack must be restorable"
                )

            try:
                stack_values, meta = self._get_stack_values_to_restore(
                    cur_tx,
                    stack_pops if cur_tx is tx else 0,
                    eager_resume_args,
                    keep_lazy,
                )
            except exc.Unsupported as error:
                if error.input_realization_failure is not None:
                    self.record_reconstruction_failure(
                        tx,
                        error,
                        graph_break=reason.graph_break,
                        input_failure_only=True,
                    )
                raise
            all_stack_values.append(stack_values)
            all_stack_locals_metas.append(meta)

            # Exit from all context manager variables to make sure global state is restored
            for block in reversed(cur_tx.block_stack):
                block.exit(cur_tx, is_graph_break=reason.graph_break)

            cur_tx = cur_tx.parent

        # "Garbage collect the heap".
        self.side_effects.prune_dead_object_new(tx)

        # Deferred record-after-input-mutation errors: raise only if the
        # recorded event escapes the compiled region (must run after the
        # prune so dead sourceless stores don't count as escapes).
        self.raise_pending_event_record_violations_if_escaping(tx, all_stack_values)

        self.add_output_instructions(prefix_insts)

        if self._emit_debugger_breakpoint:
            from .bytecode_transformation import create_breakpoint

            self.add_output_instructions(create_breakpoint())
            self._emit_debugger_breakpoint = False

        if self.pregraph_bytecode and self.export:
            raise AssertionError("export does not support pregraph_bytecode")
        self.add_output_instructions(self.pregraph_bytecode)

        stack_values_flat = [val for vals in all_stack_values for val in vals]
        alias_insts, overridden_sources = self.handle_aliases_for_stolen_lists(
            tx, stack_values_flat
        )
        self.add_output_instructions(alias_insts)

        self.cleanup_graph()

        # Use nn.Module "proxies" in the constructed GraphModule so that
        # the resulting GM does not hold additional strong references to the original modules.
        # This prevents a strong ref cycle where Dynamo created code holds on to references
        # to modules that also have Dynamo code cache invalidation checks.
        # When cache invalidation runs, the generated GM will be invalidated, which also deletes
        # the proxies.
        nn_modules_proxies = {
            name: nn_module_proxy(mod) for name, mod in self.nn_modules.items()
        }
        root = FakeRootModule(nn_modules_proxies)

        from .decorators import disable

        # to handle random calls
        if len(self.random_calls) > 0:
            random_calls_instructions = []
            self.random_values_var = self.new_var("random_values")
            rand_fn = disable(
                _get_gen_rand_values_fn(self.random_calls),
                reason="do not trace into Dynamo rng recovery function",
            )
            rand_fn_name = self.install_global("__gen_rand_values", rand_fn)
            codegen = PyCodegen(
                self.root_tx, root, overridden_sources=overridden_sources
            )
            random_calls_instructions.extend(
                codegen.load_function_name(rand_fn_name, True)
            )
            replay_sources = [
                fn.source
                for fn, _, _ in self.random_calls
                if isinstance(fn, RandomCallOnSource)
            ]
            for source in replay_sources:
                codegen(source)
            random_calls_instructions.extend(codegen.get_instructions())
            random_calls_instructions.extend(
                create_call_function(len(replay_sources), False)
            )
            random_calls_instructions.append(
                codegen.create_store(self.random_values_var),
            )
            self.add_output_instructions(random_calls_instructions)

        # Codegen stack convention before the unsupported instruction
        # NOTE: in these comment blocks, "locals" EXCLUDE free and cell vars.
        # NOTE: stack/locals/cells must be codegen'd BEFORE the unsupported instruction, since the latter
        # can arbitrarily mutate the former.
        # [frame N cells, .., frame 1 cells],
        # [
        #   frame N locals,
        #   frame N-1 stack + locals,
        #   ...,
        #   frame 1 stack + locals,
        # ], frame N stack

        # see symbolic_convert.py for
        # codegen stack convention after the unsupported instruction
        # NOTE: cells will be loaded into continuation functions directly by symbolic_convert

        # this determines the order that values are codegen'd to the stack
        stored_graph_output_var = False
        graph_output_var = None

        # call compiled fx graph and codegen all values - stack and locals
        can_use_fast_path = (
            self.root_tx is tx  # single frame
            and stack_values_flat
            and all(
                not isinstance(
                    v,
                    (
                        UnspecializedPythonVariable,
                        NumpyNdarrayVariable,
                        TensorWithTFOverrideVariable,
                    ),
                )
                and not (isinstance(v, SymNodeVariable) and v.python_type() is float)
                for v in stack_values_flat
            )
            and all(x.is_tensor() for x in stack_values_flat)
            and len(set(stack_values_flat)) == len(stack_values_flat)
            and self.side_effects.is_empty()
            and not tx.debug_locals
            and not self.backward_state
            and not all_stack_locals_metas[-1].stack_null_idxes
            and not all_stack_locals_metas[-1].locals_null_keys
        )

        # Generators that don't escape the frame must still have their finally
        # blocks run at frame exit (CPython does this via tp_finalize on GC).
        if can_use_fast_path and self.local_generators:
            self.close_local_generators(tx)
            can_use_fast_path = self.side_effects.is_empty()

        if can_use_fast_path:
            # optimization to generate better code in a common case

            # codegen cells
            # no side effects, so no new cells created - no need to call side_effects.codegen_save_tempvars
            cell_cg = PyCodegen(self.root_tx)
            self.codegen_cells(tx, cell_cg)
            instructions, pycode = self.compile_and_call_fx_graph(
                tx, list(reversed(stack_values_flat)), root
            )
            self.add_output_instructions(
                [
                    # load in reverse since UNPACK_SEQUENCE will reverse
                    *instructions,
                    *cell_cg.get_instructions(),
                    *create_swap(2),
                    create_instruction("UNPACK_SEQUENCE", arg=len(stack_values_flat)),
                ],
                pycode=pycode,
            )
            # function output will be moved to the correct places below
        else:
            graph_output_var = self.new_var("graph_out")
            # load stack values in a flat manner - we will codegen bytecode to place them correctly
            # according to our convention above
            pass1 = PyCodegen(
                self.root_tx,
                root,
                graph_output_var,
                overridden_sources=overridden_sources,
                eager_resume_args=eager_resume_args,
            )
            self.codegen_suffix(tx, stack_values_flat, pass1, False)

            # Close all generators opened while tracing. Needs to be done after
            # pass1, as PyCodegen might try to reconstruct the generator, which
            # sets LocalGeneratorObjectVariable.remaining_items
            self.close_local_generators(tx)

            # Use `pass1.uses` to selectively cache multi-user variables into a
            # temporary local source. This (a). speeds up loading VTs with long
            # chained source, and (b). avoids redundantly saving single-user VT
            # into a temporary local.
            tempvars = {}  # type: ignore[var-annotated]
            for val, count in pass1.uses.items():
                # If it's already a local source, no need to cache it
                if count > 1 and not istype(val, (SyntheticLocalSource, LocalSource)):
                    tempvars[val] = None
            pass2 = PyCodegen(
                self.root_tx,
                root,
                graph_output_var,
                tempvars=tempvars,
                overridden_sources=overridden_sources,
                eager_resume_args=eager_resume_args,
            )
            self.codegen_suffix(tx, stack_values_flat, pass2, True)

            if (
                torch._dynamo.config.log_graph_in_out_metadata
                and stack_values_flat
                and len(stack_values_flat) == 1
            ):
                vt = stack_values_flat[0]
                if (
                    isinstance(vt, torch._dynamo.variables.NamedTupleVariable)
                    and vt.tuple_cls
                    is torch._dynamo.functional_export.ExportTracerOutput
                ):
                    flat_returns = vt.items[0]
                    out_spec = vt.items[1]
                    if not isinstance(
                        flat_returns, torch._dynamo.variables.ListVariable
                    ):
                        raise AssertionError("flat_returns must be a ListVariable")

                    vt_to_graph_out_idx: dict[VariableTracker, int] = {}
                    for value in pass2.graph_outputs.values():
                        if not isinstance(
                            value, torch._dynamo.codegen.GraphOutputEntry
                        ):
                            raise AssertionError(
                                f"graph output value must be a GraphOutputEntry, got {type(value)}"
                            )
                        variable: VariableTracker = value.variable
                        vt_to_graph_out_idx[variable] = value.index

                    output_return_type = self.export_metadata.output_return_type
                    for idx, vt in enumerate(flat_returns.items):
                        if vt in vt_to_graph_out_idx:
                            output_return_type[idx] = OutputReturnInfo(
                                "graph_out", vt_to_graph_out_idx[vt]
                            )
                        elif (
                            vt.source is not None
                            and (source := getattr(vt.source, "base", None))  # type: ignore[assignment]
                            and getattr(source, "is_input", False)
                        ):
                            output_return_type[idx] = OutputReturnInfo(
                                "input", vt.source
                            )
                        elif vt.is_python_constant():
                            output_return_type[idx] = OutputReturnInfo(
                                "constant", vt.as_python_constant()
                            )
                        else:
                            raise AssertionError(
                                f"Encountered unrecognized type {vt} at output {idx}"
                            )
                    try:
                        self.export_metadata.out_spec = out_spec.as_python_constant()
                    except ClosureConversionError as e:
                        unimplemented(
                            gb_type="nested function with non-constructible closure in output",
                            context=f"as_python_constant for out_spec {out_spec}",
                            explanation=(
                                "Cannot return a nested function with closure from a compiled function. "
                                "Dynamo failed to construct the function defined in the compiled region with closure objects."
                            ),
                            hints=[
                                "Define the function at module scope instead of inside another function ",
                                "Ensure that all closure variables are constants.",
                            ],
                            from_exc=e,
                        )

            output = []
            subgraph_pycode = None
            if count_calls(self.graph) != 0 or len(pass2.graph_outputs) != 0:
                instructions, subgraph_pycode = self.compile_and_call_fx_graph(
                    tx, pass2.graph_output_vars(), root
                )
                output.extend(instructions)

                if len(pass2.graph_outputs) != 0:
                    output.append(pass2.create_store(graph_output_var))
                    stored_graph_output_var = True
                else:
                    output.append(create_instruction("POP_TOP"))
            else:
                # NB: Important to run compiler collective even when there is
                # a graph break
                self.run_compiler_collective()
            self.add_output_instructions(output, pycode=subgraph_pycode)
            self.add_output_instructions(
                pass2.get_instructions(), pycode=pass2.get_pycode()
            )

        # store all stack and locals for each frame
        # current state of the stack:
        # all cells,
        # *(frame N stack), *(frame N locals),
        # ...,
        # *(frame 1 stack), *(frame 1 locals)

        self.add_output_instructions(
            [
                create_instruction(
                    "BUILD_LIST",
                    arg=len(stack_values_flat) - all_stack_locals_metas[0].num_stack,
                ),
            ]
        )

        # current state of the stack:
        # all cells,
        # *(frame N stack), [
        #     *(frame N locals),
        #     *(frame N-1 stack), *(frame N-1 locals),
        #     ...
        #     *(frame 1 stack), *(frame 1 locals),
        # ]
        # iterate current frame (N) to root frame (1)
        # sliding window over frame stack/locals
        start_idx = 0
        end_idx = 0
        for i, meta in enumerate(all_stack_locals_metas):
            # do not pack frame N's stack into the value list
            n_vals = len(meta.locals_names)
            if i != 0:
                n_vals += meta.num_stack
            if n_vals == 0:
                self.add_output_instructions(
                    [
                        create_instruction("BUILD_LIST", arg=0),
                        *create_swap(2),
                    ]
                )
                # [], stack_values_flat
            else:
                end_idx += n_vals
                self.add_output_instructions(
                    [
                        create_dup_top(),
                        *create_binary_slice(start_idx, end_idx),
                        *create_swap(2),
                    ]
                )
                start_idx += n_vals
                # stack_values_flat[x:y], stack_values_flat

            # add root frame's unmodified locals here
            if i == len(all_stack_locals_metas) - 1:
                root_cg = PyCodegen(self.root_tx)
                unmodified_locals_names: dict[str, int] = {}
                for k, v in self.root_tx.symbolic_locals.items():
                    if isinstance(v.source, LocalSource) and v.source.local_name == k:
                        root_cg.append_output(root_cg.create_load(k))
                        unmodified_locals_names[k] = len(meta.locals_names) + len(
                            unmodified_locals_names
                        )
                self.add_output_instructions(
                    root_cg.get_instructions()
                    + [
                        create_instruction(
                            "BUILD_LIST", arg=len(unmodified_locals_names)
                        ),
                        # arg=2 because we already swapped the locals list back
                        create_instruction("LIST_EXTEND", arg=2),
                    ]
                )
                meta.locals_names.update(unmodified_locals_names)

            # *(frame N stack), metas[0] stack + locals, ..., metas[i] stack + locals, stack_values_flat

        # current state of the stack:
        # all cells,
        # *(frame N stack),
        # frame N locals,
        # frame N-1 stack, frame N-1 locals,
        # ...
        # frame 1 stack, frame 1 locals,
        # stack_values_flat
        #

        self.add_output_instructions(
            [
                create_instruction("POP_TOP"),
                create_instruction("BUILD_LIST", arg=len(all_stack_locals_metas)),
                *create_rot_n(all_stack_locals_metas[0].num_stack + 1),
            ]
        )

        # final state of the stack before running the unsupported bytecode:
        # all cells,
        # [
        #   [frame N locals],
        #   [frame N-1 stack + locals],
        #   ...,
        #   [frame 1 stack + locals],
        # ], *(frame N stack)

        if graph_output_var and stored_graph_output_var:
            self.add_output_instructions(
                [create_instruction("DELETE_FAST", argval=graph_output_var)]
            )

        if torch._dynamo.config.side_effect_replay_policy in ["warn", "error"]:
            side_effect_refs = self.get_replayed_side_effect_source_refs(
                populate_export_metadata=True
            )
            if side_effect_refs:
                if torch._dynamo.config.side_effect_replay_policy == "warn":
                    warnings.warn(
                        f"While compiling, we found certain side effects happened in the model.forward. "
                        f"Here are the list of potential sources you can double check: {side_effect_refs}"
                    )
                else:
                    raise RuntimeError(
                        f"While compiling, we found certain side effects happened in the model.forward. "
                        f"Here are the list of potential sources you can double check: {side_effect_refs}"
                    )

        # close_local_generators and generator reconstruction during
        # codegen_suffix trace generator finally bytecode after the
        # scan above and can append new violations.  Re-run the escape
        # scan (rather than raising unconditionally) so a non-escaping
        # event recorded in a finally block still compiles.
        if self._pending_event_record_violations:
            # Objects the finally block created were never liveness-checked,
            # so re-prune before scanning to drop those nothing can reach.
            self.side_effects.prune_dead_object_new(tx)
        self.raise_pending_event_record_violations_if_escaping(tx, all_stack_values)

        if self.reconstruction_guards:
            install_guard(*self.reconstruction_guards)
        return all_stack_locals_metas

    def codegen_cells(self, tx: "InstructionTranslatorBase", cg: PyCodegen) -> None:
        # no need to codegen if reason.graph_break is False (since we won't resume)
        if self.compile_subgraph_reason.graph_break:
            tx_cnt = 0
            cur_tx: InstructionTranslatorBase | None = tx
            while cur_tx is not None:
                # NOTE: we generate cells in the same order as resume_execution.py: sorted freevars + cellvars
                # Emitting `LOAD_FAST/LOAD_CLOSURE` with names in `co_freevars`
                # requires that in the generated bytecode, these cells would keep
                # their original local names, which we ensure via
                # `CellVariable.local_name`.
                freevars = tuple(sorted(cur_tx.cell_and_freevars()))
                for cell in freevars:
                    if cur_tx is self.root_tx:  # root frame
                        cg.append_output(cg.create_load_closure(cell))
                    else:  # nested frame
                        if not cur_tx.post_prune_cell_and_freevars:
                            raise AssertionError(
                                "cur_tx.post_prune_cell_and_freevars must be set for nested frames"
                            )
                        var = cur_tx.post_prune_cell_and_freevars[cell]
                        if isinstance(var, NullVariable):
                            raise AssertionError("Can't codegen null cell")
                        cg(var)
                cg.append_output(create_build_tuple(len(freevars)))
                cur_tx = cur_tx.parent
                tx_cnt += 1
            cg.append_output(create_instruction("BUILD_LIST", arg=tx_cnt))
        else:
            cg.append_output(create_instruction("BUILD_LIST", arg=0))

    def codegen_suffix(
        self,
        tx: "InstructionTranslatorBase",
        stack_values: list[VariableTracker],
        cg: PyCodegen,
        log_side_effects: bool,
    ) -> None:
        try:
            # NOTE: `codegen_save_tempvars` must run first to update `source` fields
            # for variables with `AttributeMutationNew`, as they don't implement
            # `reconstruct` themselves.
            self.side_effects.codegen_save_tempvars(cg)
            if self.backward_state:
                if self.export:
                    raise AssertionError(
                        "backward_state is not supported in export mode"
                    )
                for name, val in self.backward_state.items():
                    cg(val)
                    if self.backward_state_var is None:
                        raise AssertionError(
                            "backward_state_var must not be None when backward_state is set"
                        )
                    cg.append_output(cg.create_load(self.backward_state_var))
                    cg.store_attr(name)
            if config.replay_side_effects:
                self.side_effects.codegen_hooks(cg)

            # TODO get debug_locals working for nested graph breaks
            # Return variables used for logging at the end
            for debug_var, args in tx.debug_locals:
                cg.add_push_null(lambda: cg(debug_var))
                for arg in args:
                    cg(arg)
                cg.extend_output(create_call_function(len(args), False))
                cg.extend_output([create_instruction("POP_TOP")])

            # codegen cells before we apply side effects
            self.codegen_cells(tx, cg)

            cg.restore_stack(stack_values, value_from_source=not tx.export)
            self.side_effects.codegen_update_mutated(cg, log_side_effects)
        except exc.Unsupported as error:
            self.record_reconstruction_failure(
                tx, error, graph_break=self.compile_subgraph_reason.graph_break
            )
            raise

    def _validated_input_failure(
        self, error: exc.Unsupported
    ) -> exc.InputRealizationFailure | None:
        failure = error.input_realization_failure
        if (
            failure is None
            # Packaged guards need a meta snapshot of the guarded input.
            or self.package is not None
            or config.generate_pycode
            or self.root_tx.f_code not in ContinueExecutionCache.generated_code_metadata
        ):
            return None

        source = failure.source
        if type(source) is LocalSource and source.is_input:
            if self.local_scope.get(source.local_name) is failure.value:
                return failure
        elif (
            type(source) is GetItemSource
            and type(source.index) is int
            and type(source.base) is GetItemSource
            and type(source.base.index) is int
            and type(source.base.base) is LocalSource
            and source.base.base.is_input
            and source.base.base.local_name == "__nested_frame_values"
        ):
            frames = self.local_scope.get("__nested_frame_values")
            if type(frames) is list:
                try:
                    frame = frames[source.base.index]
                    if type(frame) is list and frame[source.index] is failure.value:
                        return failure
                except IndexError:
                    pass
        return None

    def record_reconstruction_failure(
        self,
        tx: "InstructionTranslatorBase",
        error: exc.Unsupported,
        *,
        graph_break: bool,
        input_failure_only: bool = False,
    ) -> bool:
        if (
            not config.nested_graph_breaks
            or tx.parent is None
            or not graph_break
            or error.skip_frame
            or tx.one_graph
            or tx.error_on_graph_break
        ):
            return False
        failed_input = self._validated_input_failure(error)
        if input_failure_only and failed_input is None:
            return False
        self._failed_reconstruction = weakref.ref(error)
        inputs: dict[Source, exc.InputRealizationFailure] | None = (
            tx.speculation_log.reconstruction_inputs
        )
        if inputs is None or (
            failed_input is not None and failed_input.source not in inputs
        ):
            if inputs is None:
                inputs = {}
                tx.speculation_log.reconstruction_inputs = inputs
            if failed_input is not None:
                inputs[failed_input.source] = failed_input
            error.remove_from_stats()
            raise exc.SpeculationRestartAnalysis(
                restart_reason="collecting reconstructible graph-break checkpoints"
            )
        return True

    def checkpoint_reconstruction(
        self, tx: "InstructionTranslatorBase", entry: "SpeculationEntry"
    ) -> None:
        # Stack values need variable trackers even when their sources can emit
        # bytecode. The generated eager call's own arguments can be forwarded.
        inputs = tx.speculation_log.reconstruction_inputs
        current = tx
        while inputs and current is not None:
            for value in current.stack:
                failure = _failed_lazy_input(value, inputs)
                if failure is not None:
                    tx.reconstruction_checkpoints[id(entry)] = (
                        entry,
                        ReconstructionStatus.IMPOSSIBLE,
                        failure.guards,
                    )
                    return
            current = current.parent
        tx.reconstruction_checkpoints[id(entry)] = (
            entry,
            self.can_reconstruct_continuation(tx),
            (),
        )

    def can_reconstruct_continuation(
        self, tx: "InstructionTranslatorBase"
    ) -> ReconstructionStatus:
        """Inspect the current continuation without pruning or realizing its values."""
        if self.local_generators:
            return ReconstructionStatus.UNKNOWN
        # Continuation codegen supplies graph outputs before restoring these values.
        cg = PyCodegen(self.root_tx, reconstruction_graph_outputs=True)
        values: list[VariableTracker] = []
        cells: set[VariableTracker] = set()
        result = ReconstructionStatus.PROVEN
        current = tx
        while current is not None:
            if (
                current.block_stack
                or current.active_generic_context_managers
                or current.debug_locals
                or current.exn_vt_stack
                or current.export
            ):
                return ReconstructionStatus.UNKNOWN
            reads = livevars_analysis(current.instructions, current.current_instruction)
            reads = {
                r.replace(".", "implicit") if r.startswith(".") else r for r in reads
            }
            cell_names = current.cellvars() + current.freevars()
            values.extend(current.stack)
            for name, value in current.symbolic_locals.items():
                if name not in reads or name in cell_names:
                    continue
                if (
                    current is self.root_tx
                    and type(value.source) is LocalSource
                    and value.source.local_name == name
                ):
                    continue
                values.append(value)
            for name in cell_names:
                cell = current.symbolic_locals.get(name)
                if not type.__instancecheck__(variables.CellVariable, cell):
                    cell = current.symbolic_cellvars.get(name)
                if cell is None:
                    result = ReconstructionStatus.UNKNOWN
                    continue
                cells.add(cell)
                if current is not self.root_tx:
                    values.append(cell)
            current = current.parent

        if (
            self.backward_state
            or self.side_effects.tensor_hooks
            or self.side_effects.save_for_backward
        ):
            result = ReconstructionStatus.UNKNOWN
        for value in values:
            status = cg.can_reconstruct(value)
            if status is ReconstructionStatus.IMPOSSIBLE:
                return ReconstructionStatus.IMPOSSIBLE
            if status is ReconstructionStatus.UNKNOWN:
                result = ReconstructionStatus.UNKNOWN
        for var in self.side_effects._get_modified_vars():
            if isinstance(var.mutation_type, AttributeMutationNew):
                if (
                    type(var) is variables.TensorVariable
                    and var.class_type is torch.Tensor
                    and not self.side_effects.store_attr_mutations.get(var)
                    and cg.can_reconstruct(var, allow_cache=False)
                    is ReconstructionStatus.PROVEN
                ):
                    continue
                # Codegen can prune new objects or assign their reconstruction sources.
                result = ReconstructionStatus.UNKNOWN
                continue
            # New objects are handled above because codegen_save_tempvars can
            # assign them a TempLocalSource before mutation replay.
            if not config.replay_side_effects and not isinstance(
                var.source, TempLocalSource
            ):
                continue
            if type(var) in (variables.ListVariable, variables.ConstDictVariable):
                status = cg.can_reconstruct(var, allow_cache=False)
                if status is ReconstructionStatus.IMPOSSIBLE:
                    return ReconstructionStatus.IMPOSSIBLE
                if status is ReconstructionStatus.UNKNOWN or var.source is None:
                    result = ReconstructionStatus.UNKNOWN
                elif cg.can_reconstruct(var.source) is not ReconstructionStatus.PROVEN:
                    result = ReconstructionStatus.UNKNOWN
            elif type(var) is variables.CellVariable and (
                var.source is not None or var in cells
            ):
                if (
                    var.source is None
                    or cg.can_reconstruct(var.source) is not ReconstructionStatus.PROVEN
                ):
                    result = ReconstructionStatus.UNKNOWN
                contents = self.side_effects.store_attr_mutations.get(var, {}).get(
                    "cell_contents"
                )
                if (
                    contents is not None
                    and type(contents) is not variables.DeletedVariable
                ):
                    status = cg.can_reconstruct(contents)
                    if status is ReconstructionStatus.IMPOSSIBLE:
                        return ReconstructionStatus.IMPOSSIBLE
                    if status is ReconstructionStatus.UNKNOWN:
                        result = ReconstructionStatus.UNKNOWN
            else:
                result = ReconstructionStatus.UNKNOWN
        return result

    def should_reject_reconstruction_checkpoint(
        self,
        tx: "InstructionTranslatorBase",
        entry: "SpeculationEntry",
        error: BaseException,
    ) -> bool:
        if (
            not isinstance(error, exc.Unsupported)
            or error.skip_frame
            or tx.one_graph
            or tx.error_on_graph_break
            or tx.output is not self
        ):
            return False
        failure = self._failed_reconstruction
        if failure is None or error is not failure():
            failed_input = error.input_realization_failure
            if (
                failed_input is None
                or type(failed_input.source) is not GetItemSource
                or not _is_nested_resume_call(self.root_tx)
                or not self.record_reconstruction_failure(
                    tx, error, graph_break=True, input_failure_only=True
                )
            ):
                return False
        checkpoint = tx.reconstruction_checkpoints.get(id(entry))
        if (
            checkpoint is not None
            and checkpoint[0] is entry
            and checkpoint[1] is ReconstructionStatus.IMPOSSIBLE
        ):
            if checkpoint[2]:
                self.reconstruction_guards = self.reconstruction_guards.union(
                    checkpoint[2]
                )
            return True
        return False

    def cleanup_graph(self) -> None:
        """
        Remove "creation_timestamp" from node meta

        Remove this pattern from the graph:
            torch._C._set_grad_enabled(False)
            torch._C._set_grad_enabled(True)
        """
        if not self.should_exit:
            raise AssertionError("should_exit must be True before cleanup_graph")
        nodes = list(self.graph.nodes)
        for node in nodes:
            node.meta.pop("creation_timestamp", None)

        grad_enabled = torch.is_grad_enabled()
        for node1, node2 in itertools.pairwise(nodes):
            if (
                node1.target is torch._C._set_grad_enabled
                and tuple(node1.args) == (not grad_enabled,)
                and not node1._erased
            ):
                grad_enabled = node1.args[0]
                if (
                    node2.target is torch._C._set_grad_enabled
                    and tuple(node2.args) == (not grad_enabled,)
                    and not node2._erased
                ):
                    grad_enabled = node2.args[0]
                    self.graph.erase_node(node1)
                    self.graph.erase_node(node2)

    def bypass_package(self, reason: str = "", **kwargs: Any) -> None:
        """
        Do not save this output graph to the CompilePackage
        """
        if not self.package:
            return
        if torch._dynamo.config.strict_precompile:
            raise torch._dynamo.exc.PackageError(
                "Detected a package bypass: %s", reason
            )
        log.warning("Detected a package bypass: %s", reason)
        torch._logging.trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "precompile_cache_bypass",
                "encoding": "json",
            },
            payload_fn=lambda: {
                # precede with underscore so it always appear first in JSON in tlparse
                "_reason": reason,
                **kwargs,
            },
        )
        self.package.bypass_current_compile()
        self.package = None

    def get_graph_sizes_structured(self) -> dict[str, list[int | str]]:
        ret: dict[str, list[int | str]] = {}
        for node in self.graph.nodes:
            example_value = node.meta.get("example_value", None)
            if torch._subclasses.fake_tensor.is_fake_tensor(example_value):
                size = example_value.shape
                ret[node.name] = [s if isinstance(s, int) else repr(s) for s in size]
        return ret

    def get_graph_sizes(self, name: str) -> str:
        graph_sizes_str = "TRACED GRAPH TENSOR SIZES\n"
        graph_sizes_str += f"===== {name} =====\n"
        for node in self.graph.nodes:
            example_value = node.meta.get("example_value", None)
            if torch._subclasses.fake_tensor.is_fake_tensor(example_value):
                size = example_value.shape
                graph_sizes_str += f"{node.name}: {tuple(size)}\n"
                concrete_size = []
                has_symint = False
                for sz in size:
                    if isinstance(sz, int):
                        concrete_size.append(sz)
                    elif isinstance(sz, torch.SymInt):
                        has_symint = True
                        concrete_size.append(sz.node.hint)
                    else:
                        break
                else:
                    if has_symint:
                        graph_sizes_str += (
                            f"{node.name} (concrete): {tuple(concrete_size)}\n"
                        )
        return graph_sizes_str

    @contextlib.contextmanager
    def restore_global_state(self) -> Any:
        """
        Momentarily restores the global state to what it was prior to tracing the current output
        """
        prior_global_state = self.tracing_context.global_context.copy_graphstate()
        current_global_state: dict[str, tuple[Any, bool]] = {}
        self.save_global_state(out=current_global_state)
        try:
            # Set to state prior to tracing the graph
            self.tracing_context.global_context.restore_graphstate(prior_global_state)
            yield
        finally:
            # Reset to state at the current time (e.g. before calling the user compiler)
            self.tracing_context.global_context.restore_graphstate(
                GlobalContextCheckpointState(current_global_state)
            )

    def run_compiler_collective(self) -> None:
        tx = self.root_tx
        if tx is None:
            raise AssertionError("root_tx must not be None")
        if (ds := tx.distributed_state) is not None and ds.all_states is None:
            compile_pg = ds.compile_pg

            log.info("compiler_collective %s", ds.local_state)
            torch._logging.trace_structured(
                "artifact",
                metadata_fn=lambda: {
                    "name": "compiler_collective",
                    "encoding": "string",
                },
                payload_fn=lambda: ds.local_state.render(),
            )
            device_types = compile_pg._device_types
            if len(device_types) != 1:
                raise AssertionError(
                    "Expect only one device type but got {}".format(
                        "+".join(device_types)
                    )
                )
            with (
                get_interface_for_device(device_types.pop()).device(  # type: ignore[attr-defined]
                    compile_pg.rank() % torch.accelerator.device_count()
                ),
                dynamo_timed("compiler_collective", log_pt2_compile_event=True),
            ):
                all_states: list[Any] = [None] * compile_pg.size()

                dist.all_gather_object(all_states, ds.local_state, group=compile_pg)

                ds.all_states = all_states
            # Clear speculation log, because are tracing may diverge due to
            # this information from the compiler collective
            tx.speculation_log.clear()
            raise exc.CompileCollectiveRestartAnalysis

    def _validate_outputs_safe_for_autograd_nodes(
        self, rv: list["VariableTracker"], tx: "InstructionTranslatorBase"
    ) -> None:
        """
        Validate that if torch.autograd.grad is used in the graph and outputs
        require grad, we trigger AutogradGradRestartAnalysis only if the output is connected
        to the autograd.grad computation.

        rv here refers to list of variables that are being returned from dynamo graph.

        See Note [Tracing autograd.grad in dynamo]
        """
        if not self.autograd_grad_consumed_grad_fns:
            return

        from .variables.tensor import TensorVariable

        for var in rv:
            if not isinstance(var, TensorVariable) or not var.requires_grad:
                continue

            fake_tensor = var.as_proxy().node.meta.get("example_value")
            if not torch._subclasses.fake_tensor.is_fake_tensor(fake_tensor):
                raise AssertionError(
                    f"expected example_value to be a FakeTensor, got {type(fake_tensor)}"
                )
            if fake_tensor.grad_fn is None:
                continue

            # Traverse the entire autograd graph of the returned tensor to check
            # if any node was consumed by autograd.grad
            reachable_grad_fns = collect_reachable_grad_fns([(fake_tensor, None)])
            if reachable_grad_fns & self.autograd_grad_consumed_grad_fns:
                # Record info about the leaked tensor for the error message
                tensor_name = str(var.source) if var.source else var.proxy.node.name
                tx.speculation_log.autograd_grad_leaked_tensors.append(tensor_name)

        if tx.speculation_log.autograd_grad_leaked_tensors:
            # Set the flag to graph break at autograd.grad on retry
            tx.speculation_log.graph_break_on_autograd_grad = True
            raise exc.AutogradGradRestartAnalysis(
                restart_reason="autograd.grad consumed grad_fns of returned tensors"
            )

    def _check_requires_grad_intermediate_outputs(
        self, rv: list["VariableTracker"], tx: "InstructionTranslatorBase"
    ) -> None:
        """Skip frame if a source-less requires_grad_() intermediate leaks as output.

        AOTAutograd's functionalization drops requires_grad_() on intermediates,
        so returning them (or tensors derived from them) produces wrong results.
        We detect this via FX graph reachability: find the requires_grad_() nodes
        for source-less intermediates, then check if any output is downstream.
        """
        from .variables.tensor import TensorVariable

        # Collect FX nodes for source-less requires_grad_() intermediates
        tainted_nodes: set[torch.fx.Node] = set()
        for v in self.leaf_var_creation_order:
            if isinstance(v, TensorVariable) and not v.source:
                tainted_nodes.add(v.as_proxy().node)

        if not tainted_nodes:
            return

        # Propagate taint forward through the FX graph
        for node in self.graph.nodes:
            if node in tainted_nodes:
                continue
            if any(inp in tainted_nodes for inp in node.all_input_nodes):
                tainted_nodes.add(node)

        # Check leaked outputs: tainted + requires_grad means the output
        # carries autograd state that AOTAutograd would silently drop.
        # Detached outputs (requires_grad=False) are fine — no autograd to lose.
        for var in rv:
            if (
                isinstance(var, TensorVariable)
                and var.requires_grad
                and var.as_proxy().node in tainted_nodes
            ):
                msg = (
                    "An intermediate tensor that had requires_grad_() called "
                    "on it (or a tensor derived from it) is being returned "
                    "from the compiled region. AOTAutograd's functionalization "
                    "drops the requires_grad_() effect on graph outputs, "
                    "producing wrong results. If you only need the tensor "
                    "values without gradients, call .detach() before returning."
                )
                if tx.one_graph:
                    unimplemented(
                        gb_type="returning intermediate with requires_grad_()",
                        context="graph output depends on source-less requires_grad_()",
                        explanation=msg,
                        hints=[
                            "If you only need the tensor values without gradients, "
                            "call .detach() before returning.",
                            "Consume the gradient inside the compiled function "
                            "(call backward() and use .grad), "
                            "or move requires_grad_() outside torch.compile.",
                        ],
                    )
                else:
                    tx.speculation_log.graph_break_on_requires_grad_ = True
                    raise exc.RequiresGradRestartAnalysis(
                        restart_reason="source-less requires_grad_() intermediate leaked as output"
                    )

    def compile_and_call_fx_graph(
        self,
        tx: "InstructionTranslatorBase",
        rv: list[VariableTracker],
        root: FakeRootModule,
    ) -> tuple[list[Instruction], list[str] | None]:
        """
        Generate code from self.graph and return the Instruction()s to
        call that generated code.

        Code is generated w.r.t. self.root_tx.
        tx is only used for preserving GraphModule metadata

        Returns a tuple of (instructions, pycode) where pycode is a string
        representation of the generated Python code if generate_pycode_prologue
        is enabled, otherwise None.
        """
        with torch._guards.TracingContext.clear_frame():
            from .eval_frame import _disable_compiled_graph

            if not self.should_exit:
                raise AssertionError(
                    "should_exit must be True before call_user_compiler"
                )

            self.run_compiler_collective()
            if count_calls(self.graph) == 0 and len(rv) == 0:
                return [], None

            name = make_compiled_fn_name()

            if not isinstance(rv, list):
                raise AssertionError(f"rv must be a list, got {type(rv)}")
            if not isinstance(root, FakeRootModule):
                raise AssertionError(f"root must be a FakeRootModule, got {type(root)}")

            # Error on source-less requires_grad_() outputs.
            # Must run before autograd validation since detaching resolves the
            # "consumed grad_fn" conflict for backward-consumed intermediates.
            self._check_requires_grad_intermediate_outputs(rv, tx)

            # Check if autograd.grad is used with outputs that require grad
            # This would cause double backward issues in aot_autograd
            self._validate_outputs_safe_for_autograd_nodes(rv, tx)

            output_node = self.create_node(
                "output",
                "output",
                (self.current_tracer.create_arg(tuple(x.as_proxy() for x in rv)),),
                {},
            )
            sub_gms = self.dedup_pass()
            root.add_nn_modules(sub_gms)  # type: ignore[arg-type]

            self.current_tracer._maybe_preserve_original_meta(tx, output_node)
            if not config.do_not_emit_runtime_asserts:
                # There is a rare scenario where codegen_suffix adds a new entry
                # to self.nn_modules while `root` knows only about the
                # nn_modules at the time of its creation. This causes failures
                # while creating the graph module because self.graph and root
                # are out of sync. This only happens for `get_attr` nodes, so
                # here we clean up the get_attr nodes that are unused.
                with dynamo_timed("insert_deferred_runtime_asserts"):
                    for _, subgraph in sorted(root._modules.items()):
                        if isinstance(subgraph, fx.GraphModule):
                            insert_deferred_runtime_asserts(
                                subgraph,
                                self.shape_env,
                                name,
                                export=self.export,
                            )
                    self.remove_unused_get_attr_nodes()
                    insert_deferred_runtime_asserts(
                        _make_graph_module(root, self.graph),
                        self.shape_env,
                        name,
                        export=self.export,
                    )
            # NB: deferred runtime asserts can keep graphargs live, so make sure
            # those are inserted before pruning
            self.remove_unused_graphargs()
            ncalls = count_calls(self.graph)
            counters["stats"]["calls_captured"] += ncalls

            self.remove_tensorify_specialized_graphargs()

            # free a bit of memory
            self.real_value_cache.clear()

            # CA backward graphs have side-effecting ops (call_accumulate_grad,
            # call_hook) that is_impure() doesn't flag, and a fixed positional
            # placeholder layout that must not be reordered.
            #
            # Export canonicalizes in torch.export._trace._produce_aten_artifact
            # so both strict and non-strict export produce the same node order.
            if (
                config.canonicalize_output_graph_node_order
                and not self.export
                and not torch.compiler.is_exporting()
                and not torch._dynamo.compiled_autograd.in_compiled_autograd_region
            ):
                _canonicalize_graph(self.graph)

            gm = _make_graph_module(root, self.graph)

            from .dce_extra_outputs import dce_hop_extra_outputs

            dce_hop_extra_outputs(gm)

            # Saved tensors hooks are not used by the graph.
            # GraphModule by default only copies used in the graph submodules.
            # Copying them into the result graph manually.
            if self.saved_tensors_hooks_subgraph_names:
                for subgraph_name in self.saved_tensors_hooks_subgraph_names:
                    setattr(gm, subgraph_name, getattr(root, subgraph_name))

            for register_finalizer in self.register_finalizer_fns:
                register_finalizer(gm)

            if next(gm.parameters(), None) is not None:
                # If dynamo produces a graph with parameters, skip package stuff
                # Bypass output graph
                if self.package is not None:
                    self.package.note_compute()
                self.bypass_package(
                    "Graph contains named parameters due to static addresses.",
                    gm=gm.print_readable(
                        print_output=False, include_stride=True, include_device=True
                    ),
                )

            if self.package is not None:
                gm._backend_id = name  # pyrefly: ignore[bad-argument-type]
                self.package.add_backend_graph(name, gm)

            # pyrefly: ignore[bad-argument-type]
            gm.compile_subgraph_reason = self.compile_subgraph_reason
            # pyrefly: ignore[bad-argument-type]
            gm.meta["dynamo_flat_name_to_original_fqn"] = (
                self.dynamo_flat_name_to_original_fqn.copy()
            )
            gm.meta["dynamo_compile_id"] = self.dynamo_compile_id
            gm.meta["backend_id"] = name

            if self.cudagraph_annotation is not None:
                gm.meta["cudagraph_annotation"] = self.cudagraph_annotation

            graph_code_log.debug(
                "%s",
                lazy_format_graph_code(
                    name, gm, include_stride=True, include_device=True, colored=True
                ),
            )
            torch._logging.trace_structured(
                "dynamo_output_graph",
                lambda: {"sizes": self.get_graph_sizes_structured()},
                payload_fn=lambda: gm.print_readable(
                    print_output=False, include_stride=True, include_device=True
                ),
            )
            self.call_cleanup_hooks()
            old_fake_mode = self.tracing_context.fake_mode
            if old_fake_mode is None:
                raise AssertionError("old_fake_mode must not be None")
            # Store old_fake_mode so it can be cleared at end of compile
            self._old_fake_mode = old_fake_mode
            if not self.export:
                import torch._functorch.config as _config

                with _config.patch(fake_tensor_allow_unsafe_data_ptr_access=False):
                    # TODO(voz): The way export uses gm, and fake tensors, is not supported with us resetting

                    # Why create a new FakeTensorMode?
                    #
                    # The reason this needs to be done is because when we do Dynamo tracing, fake
                    # tensors can have their metadata mutated. Thus, the fake tensor we allocated
                    # for any given tensor may no longer be valid for the beginning trace of the
                    # graph. Nor is it convenient to "clone" the input tensors before mutating them,
                    # since you have to preserve aliasing. So we just reconstruct the FakeTensorMode
                    # from scratch when we go to AOTAutograd. But the ShapeEnv must be preserved as
                    # Dynamo made decisions about what is dynamic or not / guards from the user code
                    # that is not in graph.
                    backend_fake_mode = torch._subclasses.FakeTensorMode(
                        shape_env=old_fake_mode.shape_env,
                    )
                # TODO(voz): Ostensibly, this should be scoped and
                # restore back to old_fake_mode, but doing so currently violates
                # a lot of fake_tensor ownership assumptions and runs afoul of detect_fake_mode
                self.tracing_context.fake_mode = backend_fake_mode

            example_inputs = self.example_inputs()

            # Restore placeholder metadata mutated by
            # in-graph shallow_copy_data_.
            if self._shallow_copy_placeholder_snapshots:
                placeholders = gm.graph.find_nodes(op="placeholder")
                placeholder_to_idx = {n: i for i, n in enumerate(placeholders)}
                for node, snapshot in self._shallow_copy_placeholder_snapshots.items():
                    node.meta["example_value"] = snapshot
                    idx = placeholder_to_idx[node]
                    snapshot_device = maybe_get_fake_device(snapshot)
                    if snapshot_device is None:
                        raise AssertionError("expected a fake tensor device")
                    maybe_set_fake_device(example_inputs[idx], snapshot_device)

            gm.graph.lint()
            try:
                if is_noop_graph(gm):
                    # The graph can still be empty here even though the early check
                    # in this function passed: we decided to compile because there
                    # were outputs, and pruning then established that every one of
                    # them is an input or a constant that codegen emits directly.
                    # Handing that to the backend costs a metadata pass, a joint
                    # trace and a cache miss for a function with nothing in it.
                    compiled_fn = noop_graph_call
                else:
                    with self.restore_global_state():
                        compiled_fn = self.call_user_compiler(gm, example_inputs)
            except BaseException:
                try:
                    self.register_optimizer_finalizers(gm, register_guards=False)
                except Exception:
                    log.debug(
                        "Failed to register optimizer finalizers after backend error",
                        exc_info=True,
                    )
                raise
            self.register_optimizer_finalizers(gm)

            from torch.fx._lazy_graph_module import _LazyGraphModule

            if isinstance(compiled_fn, _LazyGraphModule) or (
                isinstance(getattr(compiled_fn, "__self__", None), _LazyGraphModule)
                and compiled_fn.__name__ == "_lazy_forward"  # type: ignore[attr-defined]
            ):
                # Since dynamo will run the forward method for the GraphModule shortly
                # anyways, it does not hurt to do the real recompilation here if
                # this is a _LazyGraphModule. This makes it easier for dynamo to
                # optimize a _LazyGraphModule.

                lazy_gm = (
                    compiled_fn
                    if isinstance(compiled_fn, _LazyGraphModule)
                    else compiled_fn.__self__  # type: ignore[attr-defined]
                )

                _LazyGraphModule.force_recompile(lazy_gm)

                if not isinstance(compiled_fn, _LazyGraphModule):
                    # replace compiled_fn with the real forward method
                    compiled_fn = lazy_gm.forward

            if not self.export:
                # Run after every non-export backend compile, not only the
                # registered backends covered by convert_frame weakref cleanup.
                # Backends have already consumed the graph, so non-CPU Dynamo
                # tracing constants no longer need to keep real tensors alive.
                old_fake_mode.clear_non_cpu_constants()

            if self.package is not None:
                self.package.add_backend_id(name, compiled_fn)

            # Clear the compile-time mode stack while running the graph so its
            # effects are not applied twice. Keep mode dispatch enabled because
            # the backend may install its own modes while the graph runs.
            if self.torch_function_mode_stack:
                mode_compiled_fn = compiled_fn

                def _clear_modes_wrapper(*args, **kwargs):
                    with temporarily_clear_torch_function_mode_stack():
                        return mode_compiled_fn(*args, **kwargs)

                compiled_fn = _clear_modes_wrapper

            if self.torch_function_subclass_inlined:
                # Subclass inputs would otherwise re-trigger the override that
                # the graph already handles.
                subclass_compiled_fn = compiled_fn

                def _tf_subclass_disabled_wrapper(*args, **kwargs):
                    with torch._C.DisableTorchFunctionSubclass():
                        return subclass_compiled_fn(*args, **kwargs)

                compiled_fn = _tf_subclass_disabled_wrapper

            compiled_fn = _disable_compiled_graph(
                compiled_fn, reason="do not trace Dynamo-compiled graph"
            )

            counters["stats"]["unique_graphs"] += 1
            if old_fake_mode.shape_env is None:
                raise AssertionError("old_fake_mode.shape_env must not be None")
            if specializations := old_fake_mode.shape_env.specializations:
                specialization_guards = []
                specialization_cache: dict[Specialization, Callable[[Any], Any]] = {}
                sources = [a.source for a in self.graphargs]
                for specialization in specializations:
                    source_index = sources.index(specialization.source)
                    check_fn_source = inspect.getsource(specialization.check_fn).strip()
                    # Required because the LABDA_GUARD API requires a root guard manager
                    unused_root_guard_manager = RootGuardManager()
                    check_fn = guards.LAMBDA_GUARD(  # type: ignore[attr-defined]  # noqa: LAMBDA_GUARD
                        unused_root_guard_manager,
                        specialization.check_fn,
                        [check_fn_source],
                        None,  # user_stack
                    )

                    log.debug(
                        "Compiling backend specialized graph with specialization=%s",
                        check_fn_source,
                    )

                    specialization_guards.append(
                        (
                            functools.partial(
                                lambda idx, args, check_fn=check_fn: check_fn(
                                    args[idx]
                                ),
                                source_index,
                            ),
                            specialization,
                        )
                    )

                @torch._dynamo.disable(reason="do not trace Dynamo-compiled graph")  # type: ignore[misc]
                def specialized_dispatch(*args: Any, **kwargs: Any) -> Any:
                    for check_fn, specialization in specialization_guards:
                        if check_fn(args):
                            if specialization in specialization_cache:
                                return specialization_cache[specialization](
                                    *args, **kwargs
                                )

                            with self.shape_env.patch_source_specialization(
                                specialization.source, specialization.check_fn
                            ):
                                # Modify gm so AOTAutogradCache key changes per specialization
                                gm.meta["specialization"] = specialization
                                example_inputs: list[Tensor] = list(args)
                                with tracing(self.tracing_context):
                                    specialization_cache[specialization] = (
                                        self.call_user_compiler(gm, example_inputs)
                                    )

                            return specialization_cache[specialization](*args, **kwargs)
                    return compiled_fn(*args, **kwargs)

                # This is safe because we pre-process name to be unique
                self.install_global_unsafe(name, specialized_dispatch)
            else:
                # This is safe because we pre-process name to be unique
                self.install_global_unsafe(name, compiled_fn)

            if self.root_tx is None:
                raise AssertionError("root_tx must not be None")
            cg = PyCodegen(self.root_tx)

            if self.user_objects.needs_pre_graph_store():
                # NB: This is where we store possible user objects before running the graph
                # index_to_user_object_weakref is the function used in the graph to translate
                # the dynamo-generated index into the actual object passed to the compiled function.
                # We generate bytecode to store all user objects at the proper index in the below
                # call.
                cg.add_push_null(
                    lambda: cg.load_import_from(
                        torch._dynamo.graph_bytecode_inputs.__name__,
                        "store_user_object_weakrefs",
                    )
                )

                tmp_vars = []
                for constructor in self.user_objects.bytecode_constructors:
                    constructor(cg)
                    var_name = (
                        self.new_var()
                    )  # keep alive any user objects for the rest of the frame
                    # TODO: we could omit this for objects we create but shouldn't be too much overhead for now
                    cg.store(var_name)
                    tmp_vars.append(var_name)

                for var_name in tmp_vars:
                    cg.append_output(cg.create_load(var_name))

                cg.call_function(len(tmp_vars), False)
                cg.pop_top()

            for idx, arg in enumerate(self.graphargs):
                self.export_metadata.graph_input_idx_to_local_source[idx] = arg.source

            cg.make_call_generated_code(name)

            return cg.get_instructions(), cg.get_pycode()

    @property
    def placeholders(self) -> list[fx.Node]:
        return self.graph.find_nodes(op="placeholder")

    @property
    def graphargs(self) -> list[GraphArg]:
        return [node.meta["grapharg"] for node in self.placeholders]

    def call_user_compiler(
        self, gm: fx.GraphModule, example_inputs: list[Tensor]
    ) -> CompiledFn:
        with dynamo_timed(
            "OutputGraph.call_user_compiler",
            phase_name="backend_compile",
            log_pt2_compile_event=True,
            log_waitcounter=True,
            waitcounter_name_override="compile_aot_autograd",
            dynamo_compile_column_us="aot_autograd_cumulative_compile_time_us",
        ):
            return self._call_user_compiler(gm, example_inputs)

    def _call_user_compiler(
        self, gm: fx.GraphModule, example_inputs: list[Tensor]
    ) -> CompiledFn:
        if self.compiler_fn is None:
            raise AssertionError("compiler_fn must not be None")
        tot = 0
        placeholders = []
        for node in gm.graph.nodes:
            if node.op in ("call_function", "call_method", "call_module"):
                tot += 1
            if node.op == "placeholder":
                placeholders.append(node)
        increment_op_count(tot)
        for pl in placeholders:
            if not hasattr(pl, "_dynamo_source"):
                arg = pl.meta["grapharg"]
                # TODO: Why isn't this stored in meta :think:
                # NOTE: can't move these into meta: https://github.com/pytorch/pytorch/issues/141640
                pl._dynamo_source = arg.source

        # NOTE: can't move these into meta: https://github.com/pytorch/pytorch/issues/141640
        gm._param_name_to_source = self.param_name_to_source  # type: ignore[assignment]
        gm._source_to_user_stacks = self.source_to_user_stacks  # type: ignore[assignment]

        # Check for per-graph backend override (for debugging/bisecting)
        compiler_fn = (
            get_backend_override_for_compile_id(
                self.dynamo_compile_id, config.debug_backend_override
            )
            or self.compiler_fn
        )

        # Check for per-graph inductor config override (for debugging/bisecting)
        inductor_config_override = get_inductor_config_override_for_compile_id(
            self.dynamo_compile_id, config.debug_inductor_config_override
        )
        if inductor_config_override:
            compiler_fn = _wrap_with_inductor_config(
                compiler_fn, inductor_config_override
            )

        name = (
            compiler_fn.__name__
            if hasattr(compiler_fn, "__name__")
            else "<unknown compiler_fn>"
        )
        from torch._higher_order_ops.passes.inline_invoke_subgraph import (
            inline_invoke_subgraph,
            inline_single_use_invoke_subgraph,
        )

        if config.inline_invoke_subgraph:
            gm = inline_invoke_subgraph(gm)
        elif config.inline_single_use_invoke_subgraph:
            gm = inline_single_use_invoke_subgraph(gm)

        try:
            _step_logger()(logging.INFO, f"calling compiler function {name}")
            if config.verify_correctness:
                compiler_fn = WrapperBackend(compiler_fn)
            compiled_fn = compiler_fn(gm, example_inputs)
            _step_logger()(logging.INFO, f"done compiler function {name}")
            if not callable(compiled_fn):
                raise AssertionError("compiler_fn did not return callable")
        except (TensorifyScalarRestartAnalysis, ShortenTraceback, IndexError):
            # Re-raise IndexError so dim out-of-range errors from tensor ops
            # propagate to the user as IndexError, not BackendCompilerFailed.
            raise
        except exceptions_allowed_to_be_fallback as e:
            if self.has_user_defined_allowed_in_graph:
                raise BackendCompilerFailed(
                    self.compiler_fn, e, inspect.currentframe()
                ).with_traceback(e.__traceback__) from None
            unimplemented_with_warning(
                e,
                self.root_tx.f_code,
                gb_type="Backend compiler exception",
                context=f"Backend: {name}\nException:{str(e)}\nTraceback:\n{self.root_tx.format_frame_summary()}",
                explanation=f"Backend compiler `{name}` failed with {str(e)}. Adding a graph break.",
                hints=[
                    "Set `fullgraph=False` to allow this backend fallback to run eagerly.",
                ],
                # These exceptions are allowed backend fallbacks, not hard
                # backend failures. Keep graph-break debug artifacts without
                # warning users for every fallback graph.
                log_warning=False,
            )
        except SkipFrame:
            # The backend compiler has requested that we skip the frame, instead of
            # aborting execution.
            raise
        except Exception as e:
            raise BackendCompilerFailed(
                self.compiler_fn, e, inspect.currentframe()
            ).with_traceback(e.__traceback__) from None

        signpost_event(
            "dynamo",
            "OutputGraph.call_user_compiler",
            {
                **self.co_fields,
                "op_count": tot,
                "node_count": len(gm.graph.nodes),
                "input_count": len(placeholders),
            },
        )

        # pyrefly: ignore [bad-return]
        return compiled_fn

    def dedup_pass(self) -> dict[str, torch.fx.GraphModule]:
        if torch._dynamo.config.use_graph_deduplication:
            return apply_graph_deduplication(self)
        else:
            return {}

    def install_subgraph(self, name: str, sub_gm: torch.fx.GraphModule) -> str:
        next_name = get_unique_name_wrt(name, self.nn_modules, requires_suffix=True)
        sub_gm.__name__ = next_name  # type: ignore[assignment]
        sub_gm.torchdynamo_force_dynamic = False  # type: ignore[assignment]
        # This graph module is not present in the user space, so it can't be
        # accessed by a source. Set source=None.
        self.register_attr_or_module(sub_gm, next_name, source=None)
        return next_name

    def example_inputs(self) -> list[torch.Tensor]:
        result = [arg.example for arg in self.graphargs]
        # pyrefly: ignore[bad-return]
        return result

    def remove_unused_get_attr_nodes(self) -> None:
        for node in sorted(self.graph.find_nodes(op="get_attr"), reverse=True):
            if len(list(node.users)) == 0:
                self.remove_node(node)

    def remove_unused_graphargs(self) -> None:
        # NB: It's OK to drop GraphArg for symbols that ended up being
        # specialized iff they are not used in runtime assertions.  You don't
        # even have to make a guard for it, because ShapeEnv produce_guards
        # operates on tracked_fakes, which never gets pruned.
        # That being said, you'll get marginally better generated
        # guard code if you promote the guard into a Dynamo guard (since that
        # allows for the guard to be done using C++ guards.)  If we get
        # ShapeEnv guards to go into C++ guards, this will stop being a thing
        # though!

        if not self.should_exit:
            raise AssertionError("should_exit must be True before finalize")

        # Miniature DCE pass, but only for obviously trivial operations
        def is_static_true(b_node: fx.node.Argument) -> bool:
            if b_node is True:
                return True
            if not isinstance(b_node, fx.Node):
                return False
            b = b_node.meta.get("example_value")
            if b is None:
                return False
            if b is True:
                return True
            if (
                isinstance(b, torch.SymBool)
                and (r := b.node.maybe_as_bool()) is not None
            ):
                return r
            # TODO: We can also technically remove all cases when the input
            # doesn't have unbacked inputs, since it's all in the ShapeEnv
            return False

        def is_symnode_arg(a: fx.node.Argument) -> bool:
            from torch.fx.experimental.sym_node import SymTypes

            if isinstance(a, (int, float, bool)):
                return True
            if isinstance(a, fx.Node):
                return isinstance(a.meta.get("example_value"), SymTypes)
            return False

        # NB: We assume that you cannot do mutations on int/float/bool,
        # because they are immutable types, and therefore is always safe to
        # DCE.
        def is_symnode_compute_node(node: fx.Node) -> bool:
            from torch.fx.experimental.sym_node import SymTypes

            if node.op != "call_function":
                return False
            # TODO: I don't think it's possible to have a bare int/float here?
            if not isinstance(node.meta.get("example_value"), SymTypes):
                return False
            # TODO: This will bail here if you ever end up with a more complicated
            # computation function, like sum(list_of_ints), even though it
            # should be DCE'able
            if not all(is_symnode_arg(a) for a in node.args):
                return False
            if not all(is_symnode_arg(a) for a in node.kwargs.values()):
                return False
            return True

        from torch.fx.experimental.symbolic_shapes import is_accessor_node

        for node in reversed(list(self.graph.nodes)):
            if len(list(node.users)) == 0:
                if (
                    node.op == "get_attr"
                    or (node.op == "call_function" and node.target is operator.getitem)
                    or (
                        node.op == "call_function"
                        and node.target is torch._check
                        and is_static_true(node.args[0])
                    )
                    or is_symnode_compute_node(node)
                    or is_accessor_node(node)
                ):
                    self.remove_node(node)

        def placeholder_binds_symbol(node: fx.Node) -> sympy.Symbol | None:
            arg = node.meta["grapharg"]
            example = arg.example
            if isinstance(example, torch.SymInt) and isinstance(
                example.node.expr, sympy.Symbol
            ):
                return example.node.expr
            return None

        def remove_unused(node: fx.Node) -> None:
            log.debug("REMOVE UNUSED GRAPHARG %s", node.meta["grapharg"].source.name)
            # I'm not really sure why you need to delete these from the
            # node since the node is going to get removed
            del node.meta["grapharg"]
            self.remove_node(node)
            self.real_value_cache.pop(node, None)

        used_symbols: set[sympy.Symbol] = set()

        def update_used_symbols(
            used_symbols: set[sympy.Symbol], fake: torch.SymInt | torch.Tensor
        ) -> None:
            used_symbols |= free_symbols(fake)

        recheck_placeholders = []
        for node in self.placeholders:
            binds_symbol = placeholder_binds_symbol(node) is not None
            # Don't delete symbol bindings yet
            if binds_symbol:
                if not node.users:
                    recheck_placeholders.append(node)
            else:
                if not node.users and not isinstance(
                    node.meta["grapharg"], BackwardStateGraphArg
                ):
                    remove_unused(node)
                else:
                    # Register the free symbols as uses
                    arg = node.meta["grapharg"]
                    if isinstance(arg, BackwardStateGraphArg):
                        continue
                    if isinstance(node.meta["grapharg"].example, torch.ScriptObject):
                        real_script_obj = node.meta["grapharg"].example
                        fake_script_obj = node.meta["grapharg"].example_strong_ref
                        if not torch._library.fake_class_registry.tracing_with_real(
                            real_script_obj
                        ):
                            flat_dict = dict(real_script_obj.__obj_flatten__())  # type: ignore[attr-defined]
                            for attr in flat_dict:
                                fake_attr_val = getattr(
                                    fake_script_obj.wrapped_obj, attr
                                )
                                pytree.tree_map_only(
                                    (torch.SymInt, torch.Tensor),
                                    lambda t: update_used_symbols(used_symbols, t),
                                    fake_attr_val,
                                )
                        continue
                    if is_custom_class(type(node.meta["grapharg"].example)):
                        continue
                    fake = (
                        arg.fake_tensor if arg.fake_tensor is not None else arg.example
                    )
                    update_used_symbols(used_symbols, fake)

        # After removing unused graphargs, prune unused binds_symbol
        for node in recheck_placeholders:
            symbol = placeholder_binds_symbol(node)
            if symbol is not None:
                if symbol not in used_symbols:
                    remove_unused(node)
                else:
                    # Make sure we delete later occurrences of the same symbol
                    used_symbols.remove(symbol)

    def remove_tensorify_specialized_graphargs(self) -> None:
        # This is a pretty interesting function. Basically we have this problem
        # where our compiler tends to choke when we have unused inputs. The way
        # we support dynamic float arguments is by doing a joint fx pass and
        # tensorifying away as many symfloats as we can. For the remaining symfloats
        # we have no choice but to specialize... HOWEVER at that point in time
        # we can no longer remove graph inputs. So our sledgehammer solution is to
        # save the state of what inputs we should have specialized in dynamo and
        # restart analysis. This function incorporates this "view from the future"
        # state and specializes inputs that we know we won't be able to tensorify
        # away in the joint pass. In principle we shouldn't choke on unused inputs
        # and so this shouldn't be necessary. In practice CUDA graphs choke on
        # unused inputs so we need this for now.

        # Import here to prevent circular import
        from torch._dynamo.symbolic_convert import TensorifyState

        for node in self.graph.nodes:
            example_value = node.meta.get("example_value")
            # Typed like FakeTensor.item_memo (SymNumberMemoDescriptor.__get__)
            item_memo = cast(
                torch.SymInt | torch.SymFloat | None, maybe_get_item_memo(example_value)
            )
            if (
                item_memo is not None
                and hasattr(item_memo.node._expr, "name")
                and all(u.target == "item" for u in node.users)
                and TensorifyState.should_specialize(
                    # We use _expr instead of expr b/c we want the symbol not the replacement
                    item_memo.node._expr.name
                )
            ):
                for u in list(node.users):
                    u.replace_all_uses_with(guard_scalar(item_memo))
                    self.remove_node(u)
                self.remove_node(node)

    def add_output_instructions(
        self, prefix: list[Instruction], pycode: list[str] | None = None
    ) -> None:
        """
        We call this on the creation of a new compiled subgraph that is inserted
        before user code.
        An optional pycode argument can be passed to add python codegen along with
        the bytecode. The generated python code should match the bytecode behavior
        from the `prefix` argument.
        """
        self.output_instructions.extend(prefix)
        if not isinstance(pycode, (list, type(None))):
            raise AssertionError("pycode must be a list of python code or None")
        self.output_pycode.append(pycode)
        self.should_exit = True

    def install_resume_function_global(
        self,
        name: str,
        code: types.CodeType,
        f_globals: dict[str, Any],
    ) -> None:
        """Install a resume function as a global.

        When the code has freevars, installs a factory that creates the
        function with correct globals and closure (since MAKE_FUNCTION
        inherits the current frame's globals, which is wrong for resume
        functions from inlined frames). Otherwise installs the function
        directly.
        """
        if code.co_freevars:

            def _make_fn(
                closure: tuple[types.CellType, ...],
            ) -> types.FunctionType:
                return types.FunctionType(code, f_globals, name, None, closure)

            self.install_global_unsafe(name, _make_fn)
        else:
            self.install_global_unsafe(
                name,
                types.FunctionType(code, f_globals, name),
            )

    def install_global_unsafe(self, name: str, value: object) -> None:
        """
        WARNING: prefer the safer `install_global_by_id/install_global`.
        torch.compile instances should be independent of each other;
        one footgun is to have one instance depend on the existence of
        a global installed by another instance. This can happen if we mangle
        a global the same way across both instances.
        """
        if name in self.installed_globals:
            raise AssertionError(f"global '{name}' is already installed")
        self.installed_globals.add(name)
        self.cleanups.append(CleanupHook.create(self.global_scope, name, value))

    def install_global_by_id(self, prefix: str, value: object) -> str:
        """
        Installs a global if it hasn't been installed already.
        This is determined by (prefix, id(value)) pair.

        Returns the name of the newly installed global.
        """
        # NB: need self.compile_id to distinguish this global
        # from another global created in a different torch.compile instance
        name = f"{prefix}_{id(value)}_c{self.compile_id}"
        if name in self.installed_globals:
            return name
        self.install_global_unsafe(name, value)
        return name

    def install_global(self, prefix: str, value: object) -> str:
        """
        Installs a global, generating a unique name for it.

        Returns the name of the newly installed global.
        """
        name = unique_id_unbound_in(prefix, self.global_scope)
        self.install_global_unsafe(name, value)
        return name

    def cleanup(self) -> None:
        # There is a reference cycle between tracer and OutputGraph, causing
        # some of the tensor objects to be held alive for longer than necessary.
        self.root_tx = None  # type: ignore[assignment]
        self._failed_reconstruction = None
        # A generator left suspended by a failed frame keeps its tracer's .parent
        # pointing at the frame's tracer, a cycle that holds the frame's inputs
        # until a full GC. Unlink it so they are freed by refcount.
        for gen in self.local_generators:
            gen.inline_tracer.parent = None  # type: ignore[assignment]
        self.local_generators.clear()
        self.nn_modules.clear()
        self.used_inlined_inbuilt_modules_names.clear()
        self.param_name_to_source = None

        for node in self.graph.nodes:
            if "grapharg" in node.meta:
                del node.meta["grapharg"]
        self.real_value_cache.clear()
        self.input_name_to_proxy.clear()
        self._cached_replayed_side_effect_source_refs = tuple(
            self.get_replayed_side_effect_source_refs()
        )
        self.side_effects.clear()
        self.variable_tracker_cache.clear()
        self.mro_source_cache.clear()
        self.guarded_mro_absent_keys.clear()
        self.signature_cache.clear()
        self.register_finalizer_fns.clear()
        self.dynamo_flat_name_to_original_fqn.clear()
        self.tracing_context.clear()
        self.input_source_to_var.clear()
        self.leaf_var_creation_order.clear()
        self.unspec_variable_map.clear()
        self.backward_state.clear()
        self._pending_event_record_violations.clear()

    def register_optimizer_finalizers(
        self, gm: fx.GraphModule, *, register_guards: bool = True
    ) -> None:
        """Release captured tensors after their last registered optimizer owner dies.

        Run after the backend, including on failure, because AOTAutograd populates
        the TracingContext parameter lists during compilation. Clear owned slots
        in place to preserve the positions of tensors belonging to other owners.
        """
        from .variables.optimizer import _optimizer_tensor_owners

        if not _optimizer_tensor_owners:
            return

        tc = self.tracing_context
        groups: dict[
            tuple[int, ...],
            tuple[list[torch.optim.Optimizer], set[str], WeakIdKeyDictionary],
        ] = {}
        for name, tensor in itertools.chain(
            gm._parameters.items(),
            gm._buffers.items(),
            ((None, tensor) for tensor in tc.params_flat or ()),
        ):
            if tensor is None:
                continue
            owners = list(_optimizer_tensor_owners.get(tensor, ()))
            if not owners:
                continue
            key = tuple(sorted(id(owner) for owner in owners))
            if key not in groups:
                groups[key] = (owners, set(), WeakIdKeyDictionary())
            _, names, tensors = groups[key]
            if name is not None:
                names.add(name)
            tensors[tensor] = None

        if not groups:
            return
        root_tx = self.root_tx
        if register_guards and root_tx is None:
            raise AssertionError("root_tx must not be None")

        def get_params_ref(
            params: list[Any] | None,
        ) -> Callable[[], list[Any] | None]:
            try:
                return weakref.ref(params)
            except TypeError:
                # Custom backends can still provide ordinary, non-weakrefable lists.
                return lambda: params

        gm_ref = weakref.ref(gm)
        params_flat_ref = get_params_ref(tc.params_flat)
        unwrapped_params_ref = get_params_ref(tc.params_flat_unwrap_subclasses)
        original_indices = tc.params_unwrapped_to_flat_index
        for owners, names, tensors in groups.values():
            flat_indices = {
                index
                for index, tensor in enumerate(tc.params_flat or ())
                if tensor in tensors
            }
            unwrapped_indices = {
                index
                for index, tensor in enumerate(tc.params_flat_unwrap_subclasses or ())
                if tensor in tensors
                or (
                    original_indices is not None
                    and original_indices[index] in flat_indices
                )
            }
            lifetime: torch.optim.Optimizer | _OptimizerTensorLifetime
            if len(owners) == 1:
                lifetime = owners[0]
                prefix = f"__optimizer_{id(lifetime)}"
            else:
                lifetime = _OptimizerTensorLifetime()
                prefix = "__optimizer_tensor_lifetime"
                # Each owner retains the shared lifetime until it is destroyed.
                for owner in owners:
                    weakref.finalize(owner, [lifetime].clear)
            if register_guards and root_tx is not None:
                root_tx.store_global_weakref_by_id(prefix, lifetime)

            def clear_static_tensor_refs(
                names: set[str] = names,
                flat_indices: set[int] = flat_indices,
                unwrapped_indices: set[int] = unwrapped_indices,
            ) -> None:
                if (graph := gm_ref()) is not None:
                    for name in names:
                        graph._buffers.pop(name, None)
                        graph._parameters.pop(name, None)
                if (params_flat := params_flat_ref()) is not None:
                    for index in flat_indices:
                        if index < len(params_flat):
                            params_flat[index] = None
                if (unwrapped_params := unwrapped_params_ref()) is not None:
                    for index in unwrapped_indices:
                        if index < len(unwrapped_params):
                            unwrapped_params[index] = None

            weakref.finalize(lifetime, clear_static_tensor_refs)

    def add_graph_finalizer(
        self, register_finalizer: Callable[[fx.GraphModule], None]
    ) -> None:
        self.register_finalizer_fns.append(register_finalizer)

    def example_value_from_input_node(self, node: torch.fx.Node) -> Any:
        """Extract the non-fake example tensor"""
        if node.op == "placeholder":
            return node.meta["grapharg"].example
        if node.op != "get_attr":
            raise AssertionError(f"expected node.op to be 'get_attr', got '{node.op}'")
        return self.nn_modules[node.target]  # type: ignore[index]

    def add_fqn_info_for_inlined_modules(
        self, inlined_module: torch.nn.Module, source: Source
    ) -> None:
        name = OutputGraph.module_key_name(source.name)
        name = get_unique_name_wrt(
            name, self.used_inlined_inbuilt_modules_names, self.global_scope
        )
        self.used_inlined_inbuilt_modules_names.add(name)

        def register_leaf_name(leaf_name: str) -> None:
            if self.param_name_to_source is None:
                raise AssertionError("param_name_to_source must not be None")
            new_source = self.get_chained_param_buffer_source(source, leaf_name)
            new_name = f"{name}.{leaf_name}"
            self.param_name_to_source[new_name] = new_source
            if isinstance(source, LocalSource):
                self.dynamo_flat_name_to_original_fqn[
                    OutputGraph.module_key_name(new_source.name)
                ] = leaf_name

        # annoying, but there are cases when we do not have parameters
        # see test_nn_moduledict_contains
        if hasattr(inlined_module, "_parameters"):
            if (
                callable(inlined_module.named_parameters)
                and inlined_module.named_parameters.__func__  # type: ignore[attr-defined]
                is og_module_named_parameters_fn_ptr
            ):
                for leaf_name, _ in inlined_module.named_parameters():
                    register_leaf_name(leaf_name)
        if hasattr(inlined_module, "_buffers"):
            if (
                callable(inlined_module.named_buffers)
                and inlined_module.named_buffers.__func__  # type: ignore[attr-defined]
                is og_module_named_buffers_fn_ptr
            ):
                for leaf_name, _ in inlined_module.named_buffers():
                    register_leaf_name(leaf_name)


class DynamoTracerOutput:
    error_on_graph_break: bool
    is_tracing_resume_prologue: bool
    output_graph: OutputGraph | None
    # output_graph_for_cleanup is set even when there's an error, to allow
    # cleanup of graph nodes to break reference cycles
    output_graph_for_cleanup: OutputGraph | None
    closure: tuple[Any, ...] | None
    f_globals: dict[str, Any]

    def __init__(
        self, tracer: "InstructionTranslatorBase", error: Any | None = None
    ) -> None:
        self.error_on_graph_break = tracer.error_on_graph_break
        self.is_tracing_resume_prologue = tracer.is_tracing_resume_prologue
        self.closure = tracer.closure
        self.f_globals = tracer.f_globals
        self.output_graph_for_cleanup = tracer.output
        if error:
            self.output_graph = None
        else:
            self.output_graph = tracer.output

    def _cleanup_output_graph(self) -> None:
        output_graph = self.output_graph_for_cleanup
        if output_graph:
            # Failed tracing attempts never transfer these hooks to
            # CleanupManager, so run them here to remove installed globals.
            for cleanup in reversed(output_graph.cleanups):
                cleanup()
            output_graph.cleanups.clear()

            # Lazy import to avoid a circular import (convert_frame imports
            # output_graph at module load time).
            from .convert_frame import _clear_fake_mode_weakrefs

            # A discarded restart/skip attempt fakified real tensors and built
            # guards on them, leaving weakrefs on the real params that block
            # torch.utils.swap_tensors after compile (issue #186796): guard
            # create_fn partials hold a TensorWeakRef, and tensor_to_context /
            # the describer memos / grapharg examples hold WeakIdRef/weakref.
            # The end-of-compile clear_compile_context_weakrefs only clears the
            # final attempt's tracing_context, never these discarded attempts,
            # and never touches guards. Unlike that final clear (which is gated
            # by config.invalidate_compile_context_weakrefs), the discard-path
            # clear is unconditional: a discarded attempt has no consumers, so
            # dropping its weakrefs can never break anything downstream.
            # Drop grapharg examples first, before clearing nodes drops the meta.
            for node in output_graph.graph.nodes:
                if "grapharg" in node.meta:
                    del node.meta["grapharg"]
            for tracer in output_graph.tracers:
                tracer.graph._clear_nodes()
            output_graph.guards.clear()
            tc = output_graph.tracing_context
            tc.tensor_to_context.clear()
            # Clear the describer weakrefs from both the current tracing_context
            # fake_mode and the _old_fake_mode saved during compile: on a
            # backend-raised restart (e.g. TensorifyScalarRestartAnalysis),
            # tracing_context.fake_mode has already been swapped to a fresh
            # empty backend fake_mode, so the real-param weakrefs live on
            # _old_fake_mode instead.
            _clear_fake_mode_weakrefs(tc.fake_mode)
            if hasattr(output_graph, "_old_fake_mode"):
                _clear_fake_mode_weakrefs(output_graph._old_fake_mode)
            # Also clear tracked_fakes to break the
            # FakeTensorMode -> ShapeEnv -> TrackedFake -> FakeTensor cycle.
            if tc.fake_mode and tc.fake_mode.shape_env:
                tc.fake_mode.shape_env.tracked_fakes = None


_compile_id_counter = itertools.count()

P = ParamSpec("P")
R = TypeVar("R")


class LazyProxy:
    def __init__(
        self,
        tracer: "SubgraphTracer",
        fn: Callable[P, R],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> None:
        self.tracer = tracer
        # pyrefly: ignore [invalid-type-var]
        self.fn = fn
        self.args = args
        self.kwargs = kwargs

    def __call__(self) -> Any:
        return self.fn(*self.args, **self.kwargs)


class SubgraphTracer(fx.Tracer):
    """
    Holds an FX graph that is being traced. OutputGraph owns a SubgraphTracer
    and the separation of responsibilities is that SubgraphTracer is
    responsible for building the graph while OutputGraph is responsible for
    compiling and executing the graph.
    """

    def __init__(
        self,
        output_graph: "OutputGraph",
        parent: Optional["SubgraphTracer"] = None,
        is_export: bool = False,
        source_target: Target | None = None,
        description: str | None = None,
    ) -> None:
        super().__init__()
        self.output_graph = weakref.proxy(output_graph)
        self.graph = torch.fx.Graph()
        self._non_empty_graph_calls: tuple[fx.Node, fx.Node] | None = None

        # See note [Export inputs must be explicitly passed in]
        self.is_export = is_export
        # Map from graph input name to its placeholder proxy object, where the
        # map's keys give all current placeholder node names and can be used to
        # create unique node names
        self.input_name_to_proxy: dict[str, fx.Proxy] = {}
        # Node => computed real value (see utils.get_real_value)
        self.real_value_cache: dict[fx.Node, torch.Tensor] = {}
        # [device-as-parameter] the single coor::current_device_index observation
        # for this tracer, mirroring _current_device_edge's node cache. Per-tracer
        # rather than per-graph: a HOP gives each subgraph its own tracer, and a
        # proxy belonging to a sibling cannot be lifted into this one.
        self.coor_current_device_index_var: VariableTracker | None = None

        # SubgraphTracers can be nested. See NOTE [HigherOrderOperator tracing design]
        self.parent = parent
        self.source_target = source_target
        self.description = description
        # A dict mapping previously free variables (Proxy objects)
        # to new Proxy objects that wrap inputs to this subgraph.
        #
        # This dict maps proxies in outer graphs to placeholders in current graph.
        # It serves two purposes:
        # - Proxies are associated with VariableTrackers. If we see
        # the same VariableTracker twice (and it is a free variable),
        # then we want to use the same Proxy in the current subgraph to
        # record the tracing.
        # - If we are tracing a HigherOrderOperator's body_fn, then we
        # need to keep track of what free variables were lifted so we can
        # rewrite the HigherOrderOperator call using the traced body_fn.
        # Dicts maintain the order of args for the HigherOrderOperator call.
        self.lifted_freevars: dict[fx.Proxy, fx.Proxy] = {}

        # map basic symbols (unbacked and unbacked) to their bound proxies.
        # There are only two cases where bound_symbols will be recorded:
        # 1. when we create_graph_input for a backed SymInt that's basic symbol
        # 2. when we track_produced_symints for intermediate results
        # bound_symbols always map the symbol to the proxy whose
        # tracer is the current tracer that's readily accessible in current tracer's graph.
        self.bound_symbols: dict[sympy.Symbol, torch.fx.Proxy | LazyProxy] = {}

        # Maps _DynamicScalar object ids to allocated SymInt nodes, for symbol reuse
        self.dynamic_scalar_nodes: dict[int, torch.SymInt] = {}

        self.prev_inst = None
        self.stack_trace_cache: dict[tuple[tuple[object, ...], ...], str] = {}
        # True if we want to allow externally visible side-effects (doesn't throw error on their existence)
        # during this tracer's tracing. This is currently only used by experimental AC out-of-tree
        # via torch._dynamo.utils._disable_side_effect_safety_checks_for_current_subtracer.
        # Note: Externally visible side-effects are allowed if this flag OR the above flag is True.
        self.unsafe_allow_externally_visible_side_effects = False
        self.traced_with_externally_visible_side_effects = False
        # True if we want to allow side effects by returning them as extra outputs from the subgraph.
        # This is set when enable_side_effects_in_hop=True for HOPs like invoke_subgraph
        # and checkpoint (when skip_fwd_side_effects_in_bwd_under_checkpoint config is True).
        self.allow_side_effects_in_hop = False
        # User code stack at the point where an externally-visible side effect
        # was first detected and allowed (not raised).  None means no side
        # effect; non-None means one occurred.
        self.side_effect_stack: traceback.StackSummary | None = None
        # All sources accessed via VariableBuilder (and cell loads) during
        # this subtracer's trace. Used by invoke_subgraph reuse to collect
        # guards and detect mutations on captured variables.
        self.traced_sources: OrderedSet[Source] = OrderedSet()

        self.debug_level: int = parent.debug_level + 1 if parent is not None else 0

        self._cur_code = None
        self._orig_gm_meta: list[Any] | None = None
        self._orig_gm_lineno_map: dict[int, int | None] | None = None
        self._orig_gm_firstlineno: int | None = None
        # Each SubgraphTracer is associated with a source target, which indicates
        # which operator this subgraph is attached to. We compute a source_fn_stack
        # based on the source target. For the root tracer, it's set to [].
        # This is useful for debugging and transforming the exported graph.
        if self.parent is None:
            self.source_fn_stack: list[Any] = []
        elif source_target is None:
            self.source_fn_stack = self.parent.source_fn_stack[:]
        else:
            self.source_fn_stack = self.parent.source_fn_stack + [
                (self.graph._target_to_str(source_target), source_target)
            ]

        # This is used to create a unique name for the placeholder
        self._used_names: OrderedSet[str] = OrderedSet()
        # Stores the versions of the input tensors at the time they are inserted
        # as placeholders in the graph. This is used to track input mutation.
        self._input_versions_at_beginning: list[int] = []
        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                "Inference mode is supposed to be disabled during compilation. Please open an issue."
            )

        self.tracked_proxyable_vt: OrderedSet[VariableTracker] = OrderedSet()

    def record_proxyable_vt(self, vt: VariableTracker) -> None:
        self.tracked_proxyable_vt.add(vt)

    # preserve original meta if it is available
    def _maybe_preserve_original_meta(
        self, tx: "InstructionTranslatorBase", node: fx.Node
    ) -> None:
        if (
            self._orig_gm_meta
            and self._orig_gm_lineno_map
            and self._orig_gm_firstlineno
        ):
            lineno = tx.current_instruction.starts_line
            node_idx = None
            if lineno is not None:
                node_idx = self._orig_gm_lineno_map.get(
                    lineno - self._orig_gm_firstlineno, None
                )
            if node_idx is not None:
                meta = self._orig_gm_meta[node_idx]
                for field in fx.proxy._COPY_META_FIELDS:
                    if field in meta:
                        node.meta[field] = meta[field]
                if "stack_trace" in meta:
                    node.meta["stack_trace"] = meta["stack_trace"]

    @bytecode_tracing_timed("create_proxy")
    def create_proxy(
        self,
        kind: str,
        target: Any,
        args: Any,
        kwargs: Any,
        name: str | None = None,
        type_expr: Any | None = None,
        proxy_factory_fn: Callable[[fx.Node], fx.Proxy] | None = None,
    ) -> fx.Proxy:
        # NOTE: [Nested SubgraphTracer and free_variable handling]
        # --------------------------------------------------------
        # Read NOTE [HigherOrderOperator tracing design] first.
        #
        # Let's say we're in the middle of introspecting the body of a possibly
        # nested HigherOrderOperator, and we see a free variable.
        #
        # There are two cases:
        # 1. We see a free variable that is already tracked by Dynamo.
        # 2. We see a free variable that has not been tracked by Dynamo
        #
        # In case 1, we call `maybe_lift_tracked_freevar_to_input` (below)
        # which will lift the freevar to be an input of this subgraph
        # and also recursively lift it to be an input on the parent(s).
        #
        # In case 2, before the call to `create_proxy`, the InstructionTranslator
        # will see the freevar when it gets loaded by Python bytecode.
        # E.g. for Python 3.11 the bytecodes that may do this are LOAD_DEREF or
        # LOAD_GLOBAL.
        # There, the InstructionTranslator asks Dynamo to begin tracking the
        # freevar by building a new Variable.
        # Building a new Variable automatically lifts the freevar to be an
        # input of the root SubgraphTracer.
        #
        # The implications for the code below are:
        # - We will always be in Case 1 when we get to this code.
        # - Any "free variable" we encounter here is guaranteed to already be
        #   bound, that is, it is either a graph input of the root graph, or
        #   some local variable of the root graph or a subgraph.
        # - The additional work we need to do here is *only* that we need to
        #   lift this free variable into inputs (recursively) of each nested
        #   higher-order-op subgraph until we hit the subgraph where the free
        #   variable is bound
        if self.parent is not None:
            flat_args, tree_spec = pytree.tree_flatten((args, kwargs))
            new_flat_args = []
            for arg in flat_args:
                maybe_new_arg = self.maybe_lift_tracked_freevar_to_input(arg)
                new_flat_args.append(maybe_new_arg)

            args, kwargs = pytree.tree_unflatten(new_flat_args, tree_spec)

        rv = super().create_proxy(
            kind,
            target,
            args,
            kwargs,
            name,
            type_expr,
            proxy_factory_fn,  # type: ignore[arg-type]
        )

        # append stack trace to fx node
        tx = self.output_graph.current_tx

        # log detailed location of line of code
        if kind in ("call_function", "call_method", "call_module"):
            cur_inst = tx.current_instruction
            if (
                cur_inst is not self.prev_inst
                and cur_inst.positions is not None
                and cur_inst.positions.lineno is not None
            ):
                tx_code = tx.f_code
                header = tx.get_line_of_code_header(lineno=cur_inst.positions.lineno)

                def get_trace_call_log_str() -> str:
                    line = get_instruction_source_311(tx_code, cur_inst).rstrip()
                    return f"TRACE FX call {rv.node.name} from {header}\n{line}"

                trace_call_log.debug("%s", LazyString(get_trace_call_log_str))
                self.prev_inst = cur_inst

        # update reference to original meta if we're tracing a new code object
        is_retracing = False
        if tx.f_code is not self._cur_code:
            orig_graphmodule_maybe = code_context.get_context(tx.f_code).get(
                "orig_graphmodule", lambda: None
            )()
            if isinstance(orig_graphmodule_maybe, torch.fx.GraphModule):
                is_retracing = True
                self._orig_gm_meta = [
                    nd.meta for nd in orig_graphmodule_maybe.graph.nodes
                ]
                self._orig_gm_lineno_map = orig_graphmodule_maybe._lineno_map
                self._orig_gm_firstlineno = (
                    orig_graphmodule_maybe.forward.__code__.co_firstlineno
                )
            else:
                self._orig_gm_meta = None
                self._orig_gm_lineno_map = None
                self._orig_gm_firstlineno = None
        nn_module_stack = tx.nn_module_stack
        if nn_module_stack:
            rv.node.meta["nn_module_stack"] = nn_module_stack.copy()

        if kind in {"call_function", "call_method"}:
            stack = (rv.node.name, target)
            if nn_module_stack:
                # Current codebase assumes that the nn_module_stack has the
                # builtin modules in the stack.
                current_nn_module = list(rv.node.meta["nn_module_stack"].values())[-1][
                    1
                ]
                if current_nn_module.__module__.startswith(
                    ("torch.nn.modules", "torch.ao.")
                ) and not current_nn_module.__module__.startswith(
                    "torch.nn.modules.container"
                ):
                    stack = (rv.node.name, current_nn_module)

            rv.node.meta["source_fn_stack"] = self.source_fn_stack + [stack]
        elif kind == "call_module":
            if self.parent is not None:
                unimplemented(
                    gb_type="Invoking an nn.Module inside a higher order operator",
                    context=f"Higher order op name: {self.source_target}",
                    explanation="This is not supported.",
                    hints=[],
                )
            # For modules we store the class
            rv.node.meta["source_fn_stack"] = self.source_fn_stack + [
                (
                    rv.node.name,
                    next(
                        ty
                        for k, (_, ty) in rv.node.meta["nn_module_stack"].items()
                        if k.split("@")[0] == target
                    ),
                )
            ]

        self._maybe_preserve_original_meta(tx, rv.node)

        if not is_retracing:
            if "nn_module_stack" not in rv.node.meta:
                nn_module_stack = tx.nn_module_stack
                if nn_module_stack:
                    rv.node.meta["nn_module_stack"] = nn_module_stack.copy()

            if "source_fn_stack" not in rv.node.meta:
                if kind in {"call_function", "call_method"}:
                    rv.node.meta["source_fn_stack"] = self.source_fn_stack + [
                        (rv.node.name, target)
                    ]
                elif kind == "call_module":
                    if self.parent is not None:
                        unimplemented(
                            gb_type="Invoking an nn.Module inside a HigherOrderOperator",
                            context="",
                            explanation="This is not supported.",
                            hints=[],
                        )
                    # For modules we store the class
                    rv.node.meta["source_fn_stack"] = self.source_fn_stack + [
                        (
                            rv.node.name,
                            rv.node.meta["nn_module_stack"][target][1],
                        )
                    ]

        if "stack_trace" not in rv.node.meta:
            frame_summaries: list[traceback.FrameSummary] = []
            while tx:
                # Avoid frame summaries from inside the torch/nn/modules. This ensures that we keep the stack trace of
                # the user code.
                if not tx.is_co_filename_from_nn_modules():
                    frame_summaries.append(tx.frame_summary())
                tx = getattr(tx, "parent", None)

            filtered_frame_summaries = [
                frame
                for frame in frame_summaries
                if frame.filename not in uninteresting_files()
            ]

            # Reverse the frame_summaries, such that the innermost frame is at the last
            filtered_frame_summaries.reverse()

            frame_keys = []
            for frame in filtered_frame_summaries:
                end_lineno = getattr(frame, "end_lineno", None)
                start_lineno = frame.lineno
                if start_lineno is None:
                    source_lines = ()
                else:
                    # Traceback formats multiline source spans starting in Python 3.13.
                    last_source_line = (
                        end_lineno
                        if sys.version_info >= (3, 13) and end_lineno is not None
                        else start_lineno
                    )
                    source_lines = tuple(
                        linecache.getline(frame.filename, lineno)
                        for lineno in range(start_lineno, last_source_line + 1)
                    )
                frame_keys.append(
                    (
                        frame.filename,
                        frame.lineno,
                        frame.name,
                        end_lineno,
                        getattr(frame, "colno", None),
                        getattr(frame, "end_colno", None),
                        source_lines,
                    )
                )
            cache_key = tuple(frame_keys)
            stack_trace = self.stack_trace_cache.get(cache_key)
            if stack_trace is None:
                # official from_list stub doesn't have new-style type
                msgs = traceback.StackSummary.from_list(
                    filtered_frame_summaries
                ).format()
                stack_trace = "".join(msgs)
                self.stack_trace_cache[cache_key] = stack_trace
            rv.node.stack_trace = stack_trace

        if self.output_graph.track_nodes_for_deduplication:
            self.output_graph.region_tracker.track_node(
                self.output_graph.current_tx, rv.node
            )
        return rv

    def create_node(
        self,
        kind: str,
        target: Target,
        args: Any = None,
        kwargs: Any = None,
        name: str | None = None,
        type_expr: Any | None = None,
    ) -> fx.Node:
        check_pt2_compliant_op(self.output_graph, kind, target, args, kwargs)
        if self.parent is not None:
            flat_args = pytree.arg_tree_leaves(*args, **kwargs)
            for arg in flat_args:
                if not isinstance(arg, torch.fx.Node):
                    continue
                if arg.graph != self.graph:
                    raise AssertionError(
                        "create_node using arg not from this SubgraphTracer"
                    )

        node = super().create_node(kind, target, args, kwargs, name, type_expr)
        node.meta["creation_timestamp"] = self.output_graph.timestamp
        self._used_names.add(node.name)
        return node

    # Note: we did not override erase_node since
    # we call self.graph.erase_node elsewhere
    def remove_node(self, node: fx.Node) -> None:
        if len(node.users) > 0:
            user_graph_nodes: list[torch.fx.Node] = []
            for user in node.users:
                # For the case where user.graph == self.graph, that is a real bug and will raise
                # properly.
                if user.graph != self.graph:
                    # This is a nested graph, which needs to be deleted.
                    # If we do not do this, we will raise on attempting to remove this.
                    # As we only get here during restoration cleanup, this is sound.
                    user_graph_nodes.extend(reversed(list(user.graph.nodes)))
            for other_graph_node in user_graph_nodes:
                other_graph_node.graph.erase_node(other_graph_node)
        self.graph.erase_node(node)
        self.input_name_to_proxy.pop(node.name, None)

    # when before=True, we will insert this input before the most recent
    # inserted proxy.  This is a hack to get around an ordering problem,
    # where we first insert a tensor argument, and then insert bindings
    # for SymInts that may occur in the tensor argument.
    # Remove this if https://github.com/pytorch/pytorch/issues/99007 gets
    # fixed.
    def create_graph_input(
        self,
        name: str,
        type_expr: Any,
        example_value: Any,
        before: bool = False,
        source: Source | None = None,
    ) -> fx.Proxy:
        if isinstance(example_value, torch.Tensor):
            self._input_versions_at_beginning.append(example_value._version)
        log.debug(
            "create_graph_input %s %s %s at debug_level %s before=%s",
            name,
            source.name if source is not None else "(none)",
            example_value,
            self.debug_level,
            before,
        )
        if source is None:
            if self.parent is None:
                raise AssertionError(
                    f"you are required to provide a source for inputs {name} example_val {example_value} on the root tracer"
                )

        # Note [Export inputs must be explicitly passed in]
        # In eager, we are generally OK with adding graph inputs whenever we
        # want, because we take care of writing the bytecode that knows how
        # to source all the inputs.
        #
        # In export, this is bad, because you want a self-contained export
        # object which only depends on the inputs you explicitly passed to it.
        # So we are a bit more strict about what sources can become inputs
        # in export
        if self.is_export and self.parent is None:
            if source is None:
                raise AssertionError(
                    "source must not be None for export root tracer inputs"
                )
            if not is_from_local_source(source, only_allow_input=True):
                self.output_graph.source_to_user_stacks.setdefault(source, []).append(
                    TracingContext.extract_stack()
                )

        # _used_names contains the names of all the nodes in the graph,
        # including intermediates. This ensures that we do not have a name
        # collision.
        name = get_unique_name_wrt(name, self._used_names)
        if self.input_name_to_proxy:
            prev_name = next(reversed(self.input_name_to_proxy))
            node = self.input_name_to_proxy[prev_name].node
            if before:
                ctx = self.graph.inserting_before(node)
            else:
                ctx = self.graph.inserting_after(node)
        else:
            ctx = self.graph.inserting_before(None)
        with ctx:
            proxy = self.create_proxy("placeholder", name, (), {}, type_expr=type_expr)
            set_example_value(proxy.node, example_value)
            if self.input_name_to_proxy and before:
                k, v = self.input_name_to_proxy.popitem()
                self.input_name_to_proxy[name] = proxy
                self.input_name_to_proxy[k] = v
            else:
                self.input_name_to_proxy[name] = proxy

            # For placeholder nodes, `name` is passed as a str to the target,
            # and then torch.fx decides the node.name. So, record the `target`
            # name as well in the _used_names to prevent any collision.
            self._used_names.add(name)

            # NOTE: [Auto lift basic free symbols when create_graph_input]
            # There are two sources of basic symbols:
            #
            # - They can come from inputs, e.g. when an input tensor is specified as dynamic. We handle
            # this case by intercepting at create_graph_input. Whenever we call create_graph_input, we
            # try to also lift the basic symbols in example values as graph input.
            #
            #  1. When create_graph_input for a tensor that has symbolic shapes,
            #     we look for basic symbols in its size and stride, we check if the symbol is bound
            #     in current graph (i.e. bound_symbols), if it's not bound, we'll create a placeholder
            #     for it then recursively check its parent, creates ph if not bound at parent until.
            #     reachting the top-level, where we require a source is attached to the proxy.
            #
            #  2. When create_graph_input for a tensor that contains compound exprs,
            #     for example, if an input to subgraph takes size [s1+s2//8], we'll look for the
            #     the free basic symbols in the sizes and lift all of them following 1.
            #
            #  3. When create_graph_input for a symint. The following invariants hold:
            #     a. if symint's expr is a basic symbol, we only lift it once.
            #     b. if symint's expr is compuned, we lift the expr as a single input. We won't lift The basic symbols
            #       in the compuned expr are NOT lifted. Because if the basic symbols are used inside the subgraph
            #       they will be lifted according to 3.a
            #
            # - They can come from intermediate results:
            # For example, data-dependent operators such as t.item(), t.nonzero(), where basic symbols
            # might be created. For this purpose, we track the basic symbols of intermediate results
            # immediately after they're created at wrap_fx_proxy with track_produced_symints. Notice
            # that for basic symbols that're already tracked by create_graph_input, we won't track it again.
            #
            # Also see NOTE: [Export inputs must be explicitly passed in]
            is_strict_export = self.is_export
            # Use is_exporting() (not is_compiling()) to detect non-strict
            # export. is_compiling() is now also True during regular
            # torch.compile sessions, but only export sets is_exporting().
            is_non_strict_export = torch.compiler.is_exporting()
            if not is_strict_export and not is_non_strict_export:
                if isinstance(example_value, torch.Tensor):
                    self._lift_basic_symbols(example_value, source)
                elif isinstance(example_value, (list, tuple)):
                    for i, e in enumerate(example_value):
                        if not isinstance(e, torch.Tensor):
                            continue

                        e_source = None
                        if source:
                            e_source = GetItemSource(
                                base=source,
                                index=i,
                                index_is_slice=False,
                            )

                        self._lift_basic_symbols(e, e_source)

            # Bound the symbol to ph if example_value is a SymInt with basic symbol.
            if isinstance(example_value, torch.SymInt) and isinstance(
                example_value.node.expr, sympy.Symbol
            ):
                self.bound_symbols[example_value.node.expr] = proxy
            return proxy

    # See NOTE: [Nested SubgraphTracer and free_variable handling] for more details
    def lift_tracked_freevar_to_input(self, proxy: fx.Proxy) -> LazyProxy | fx.Proxy:
        # You're doing something wrong if we are the root SubgraphTracer because
        # Dynamo adds tensors to graph inputs before creating a proxy for them.
        # (A stale cross-tracer cached proxy used to reach this via
        # wrap_symfloat; see the fix in
        # https://github.com/pytorch/pytorch/issues/193194.)
        if self.parent is None:
            raise AssertionError(
                "lift_tracked_freevar_to_input should not be called on root SubgraphTracer"
            )

        example_value = proxy.node.meta["example_value"]

        # To avoid lifting the same symbol twice, we check whether basic symbols has been tracked.
        # For example, the basic symbols may have already been lifted for current subgraph when
        # we automatically lift basic symbols in the sizes/strides of a tensor t.
        # Suppose parent graph calls sz = t.size()[0], it creates
        # a proxy in parent and the subgraph accesses sz via closure. sz's proxy is not tracked
        # in current sub-tracer so we may lift the same symbol twice.
        if (
            isinstance(example_value, torch.SymInt)
            and example_value.node.expr in self.bound_symbols
        ):
            return self.bound_symbols[example_value.node.expr]

        # Proxies are associated with VariableTracker.
        # It is possible that we've already lifted the Proxy to be an input.
        # If that is the case, just return the already lifted Proxy.
        if proxy in self.lifted_freevars:
            return self.lifted_freevars[proxy]

        # We first lift proxy to parent's graph then lift to current graph's input
        # so that when we bind symints of the sizes in current graph, those symints
        # would already be lifted as inputs to parent graph.
        if proxy.tracer != self.parent:
            self.parent.lift_tracked_freevar_to_input(proxy)

        # Wrapper subclasses (e.g. DTensor) from dynamo-disabled regions may not
        # have had track_produced_symints called, causing _lift_basic_symbols to
        # hit "Source of 'sN' is None" when lifting inner tensor symbols.
        if (
            isinstance(example_value, torch.Tensor)
            and is_traceable_wrapper_subclass(example_value)
            and proxy.tracer is self.parent
        ):
            self.parent.track_produced_symints(example_value, proxy)

        example_value = proxy.node.meta["example_value"]
        type_expr = (
            type(example_value.real_obj)
            if isinstance(example_value, FakeScriptObject)
            else type(example_value)
        )
        new_proxy = self.create_graph_input(proxy.node.name, type_expr, example_value)
        self.lifted_freevars[proxy] = new_proxy
        return new_proxy

    def maybe_lift_tracked_freevar_to_input(self, arg: Any) -> Any:
        """
        If arg is a free variable, then lift it to be an input.
        Returns the new lifted arg (if arg was a freevar), else the
        original arg.
        """
        if not isinstance(arg, torch.fx.Proxy):
            # Note: arg can be a python built-in slice type e.g.
            # x[:max_seq] is represented as get_item(t, (slice(None, max_seq, None)))
            # we need to also look into the slice variable itself to lift the
            # proxies there.
            if isinstance(arg, slice):
                return slice(
                    *(
                        self.maybe_lift_tracked_freevar_to_input(sub_arg)
                        for sub_arg in (arg.start, arg.stop, arg.step)
                    )
                )
            else:
                return arg
        elif arg.tracer == self:
            return arg
        return self.lift_tracked_freevar_to_input(arg)

    # See NOTE: [Auto lift basic free symbols when create_graph_input] for overall design
    # You MUST call this API every time when creating a proxy in wrap_fx_proxy for a call
    # that produced symints or tensors with unbacked symint shapes.
    # This function is used to track the symints with its proxies created during
    # dynamo tracing so that subgraph knows how to bind a symbol input with parent's proxy.
    # LazyProxy are created for tensor shapes that're unbacked so that we don't create proxies
    # for symbols that're not going to be used, the LazyProxy will be turned into a proxy
    # when it's lifted as input to subgraph.
    def track_produced_symints(
        self, example_value: Any, e_proxy: LazyProxy | torch.fx.Proxy
    ) -> None:
        # When binding the symbols in an example_value, we bind the symbols
        # to the proxy's associated Tracer instead of current tracer.
        # This is because:
        # 1. We may be calling wrap_tensors during speculate_subgraph because
        # the variables are lazily realized. The proxy are top-level phs but
        # current tracer is a subtracer.
        # 2. For autograd.Function, we trace the backward graph with a new tracer
        # whose parent is the forward tracer, but we're using all the proxies created
        # in forward tracer to trace the backward.
        # For example, forward calls save_for_backward for a input tensor t.
        # Backward calls t.tolist(). In this case, all the proxies that backward tracer
        # sees are from parent tracer (i.e. the forward tracer). (e.g. t[0].item())
        # See test_validate_outputs_unbacked for repro on 2.
        tracer = e_proxy.tracer
        if not isinstance(tracer, SubgraphTracer):
            raise AssertionError(f"tracer must be a SubgraphTracer, got {type(tracer)}")

        def need_bind(s: Any) -> bool:
            from torch.fx.experimental.symbolic_shapes import is_symbolic

            return (
                is_symbolic(s)
                and isinstance(s.node.expr, sympy.Symbol)
                and s.node.expr not in self.bound_symbols
            )

        def _proxy_with_example_value(
            example_value: Any, *args: Any, **kwargs: Any
        ) -> fx.Proxy:
            # We need to insert proxy for creating sym_size/sym_stride/sym_storage right after e_proxy
            nonlocal e_proxy
            e_proxy = e_proxy() if isinstance(e_proxy, LazyProxy) else e_proxy
            if not isinstance(e_proxy, torch.fx.Proxy):
                raise AssertionError(
                    f"e_proxy must be an fx.Proxy, got {type(e_proxy)}"
                )
            with tracer.graph.inserting_after(e_proxy.node):
                proxy = tracer.create_proxy(*args, **kwargs)
                set_example_value(proxy.node, example_value)
                return proxy

        if isinstance(example_value, torch.Tensor):
            for i, s in enumerate(example_value.size()):
                if need_bind(s):
                    log.debug(
                        "track_produced_symints %s for %s.size()[%s] at debug_level %s",
                        s,
                        e_proxy,
                        i,
                        tracer.debug_level,
                    )
                    lazy_proxy = LazyProxy(
                        tracer,
                        _proxy_with_example_value,
                        s,
                        "call_function",
                        torch.ops.aten.sym_size.int,
                        (e_proxy, i),
                        {},
                        type_expr=type(s),
                    )
                    self.track_produced_symints(s, lazy_proxy)

            storage_offset = example_value.storage_offset()
            if need_bind(storage_offset):
                log.debug(
                    "track_produced_symints %s for %s.storage_offset() at debug_level %s",
                    storage_offset,
                    e_proxy,
                    tracer.debug_level,
                )
                lazy_proxy = LazyProxy(
                    tracer,
                    _proxy_with_example_value,
                    storage_offset,
                    "call_function",
                    torch.ops.aten.sym_storage_offset,
                    (e_proxy,),
                    {},
                    type_expr=type(storage_offset),
                )
                self.track_produced_symints(storage_offset, lazy_proxy)

            if example_value.layout is torch.strided:
                for i, s in enumerate(example_value.stride()):
                    if need_bind(s):
                        log.debug(
                            "track_produced_symints %s for %s.stride()[%s] at debug_level %s",
                            s,
                            e_proxy,
                            i,
                            tracer.debug_level,
                        )
                        lazy_proxy = LazyProxy(
                            tracer,
                            _proxy_with_example_value,
                            s,
                            "call_function",
                            torch.ops.aten.sym_stride.int,
                            (e_proxy, i),
                            {},
                            type_expr=type(s),
                        )
                        self.track_produced_symints(s, lazy_proxy)

            elif example_value.layout is torch.sparse_coo:
                self.track_produced_symints(example_value._indices(), e_proxy)
                self.track_produced_symints(example_value._values(), e_proxy)
            elif example_value.layout in {torch.sparse_csr, torch.sparse_bsr}:
                self.track_produced_symints(example_value.crow_indices(), e_proxy)
                self.track_produced_symints(example_value.col_indices(), e_proxy)
            elif example_value.layout in {torch.sparse_csc, torch.sparse_bsc}:
                self.track_produced_symints(example_value.ccol_indices(), e_proxy)
                self.track_produced_symints(example_value.row_indices(), e_proxy)
            if is_traceable_wrapper_subclass(example_value):
                attrs, ctx = example_value.__tensor_flatten__()
                for attr in attrs:
                    inner_t = getattr(example_value, attr)
                    self.track_produced_symints(inner_t, getattr(e_proxy, attr))
        elif isinstance(example_value, torch.SymInt):
            if need_bind(example_value):
                expr = example_value.node.expr
                tracer.bound_symbols[expr] = e_proxy

    # See Note [Auto lift basic free symbols when create_graph_input]
    def _lift_basic_symbols(
        self, example_value: torch.SymInt | torch.Tensor, src: Source | None
    ) -> None:
        # The before arg is for inserting symints in the sizes/strides of a tensor
        # before the tensor. This ordering ensures that when we look at the tensor's
        # symbols, they're already lifted/tracked. E.g. this assumption is used
        # in insert_deferred_runtime_asserts.
        def _lift_symbols_in_symint(
            s: int | torch.SymInt,
            source: Source | None,
            before: bool = False,
        ) -> None:
            if not is_symbolic(s):
                return

            if not isinstance(s, torch.SymInt):
                raise AssertionError(f"s must be a SymInt, got {type(s)}")
            self_to_be_bound = self.lookup_unbound_symbols(s)
            if len(self_to_be_bound) == 0:
                return

            # For subgraph
            if self.parent is not None:
                # Recursively lift symbols in symint until top-level.
                self.parent._lift_basic_symbols(s, source)
                for s0 in self_to_be_bound:
                    parent_proxy = self.parent.bound_symbols[s0]
                    example_val = parent_proxy.node.meta["example_value"]  # type: ignore[union-attr]
                    if not isinstance(example_val, torch.SymInt):
                        raise AssertionError(
                            f"example_val must be a SymInt, got {type(example_val)}"
                        )
                    ph = self.create_graph_input(
                        str(s0),
                        type(example_val),
                        example_val,
                        before=before,
                        source=source,
                    )
                    log.debug(
                        "_lift_symbols_in_symint %s from %s at debug_level %s",
                        s0,
                        source.name if source is not None else "subgraph inputs",
                        self.debug_level,
                    )
                    self.lifted_freevars[parent_proxy] = ph  # type: ignore[index]
            # For root_tracer:
            else:
                if len(self_to_be_bound) != 1:
                    raise AssertionError(
                        f"For root tracer, we only expect to bind basic symbols (compound symbols "
                        f"should be cached before) but got unbound symbols {self_to_be_bound} in {s}"
                    )
                if source is None:
                    raise AssertionError(
                        f"Source of '{s}' is None when lifting it to input of top-level. If it's an unbacked symbol, "
                        "this could be because it's not tracked with lazy_bind_unbacked_symbols. "
                        f"Otherwise, should provide a source when create_graph_input for `{s}` at root tracer."
                    )
                s0 = next(iter(self_to_be_bound))
                ph = self.create_graph_input(
                    str(s0),
                    type(s),
                    s,
                    before=before,
                    source=source,
                )
                log.debug(
                    "_lift_symbols_in_symint %s from %s at debug_level %s",
                    s,
                    source.name if source is not None else "subgraph inputs",
                    self.debug_level,
                )
                ph.node.meta["grapharg"] = GraphArg(
                    source,
                    s,
                    pass_arg_as_tensor=False,
                    fake_tensor=None,
                    is_tensor=False,
                )

        if isinstance(example_value, torch.Tensor):
            for i, s in enumerate(example_value.size()):
                _lift_symbols_in_symint(
                    s,
                    (
                        TensorPropertySource(src, TensorProperty.SIZE, i)
                        if src is not None
                        else None
                    ),
                    before=True,
                )
            if example_value.layout is torch.strided:
                for i, s in enumerate(example_value.stride()):
                    _lift_symbols_in_symint(
                        s,
                        (
                            TensorPropertySource(src, TensorProperty.STRIDE, i)
                            if src is not None
                            else None
                        ),
                        before=True,
                    )
                _lift_symbols_in_symint(
                    example_value.storage_offset(),
                    (
                        TensorPropertySource(src, TensorProperty.STORAGE_OFFSET)
                        if src is not None
                        else None
                    ),
                    before=True,
                )
            elif example_value.layout is torch.sparse_coo:
                self._lift_basic_symbols(example_value._indices(), src)
                self._lift_basic_symbols(example_value._values(), src)
            elif example_value.layout in {torch.sparse_csr, torch.sparse_bsr}:
                self._lift_basic_symbols(example_value.crow_indices(), src)
                self._lift_basic_symbols(example_value.col_indices(), src)
            elif example_value.layout in {torch.sparse_csc, torch.sparse_bsc}:
                self._lift_basic_symbols(example_value.ccol_indices(), src)
                self._lift_basic_symbols(example_value.row_indices(), src)
            if is_traceable_wrapper_subclass(example_value):
                attrs, ctx = example_value.__tensor_flatten__()
                for attr in attrs:
                    inner_t = getattr(example_value, attr)
                    self._lift_basic_symbols(
                        inner_t, AttrSource(src, attr) if src is not None else None
                    )
        elif isinstance(example_value, torch.SymInt):
            _lift_symbols_in_symint(
                example_value,
                src,
            )

    # Lookup the proxy in current tracer for each symbol in expressions of s,
    # See Note [Auto lift basic free symbols when create_graph_input]
    def lookup_unbound_symbols(self, s: torch.SymInt) -> list[sympy.Symbol]:
        free_symbols = s.node.expr.free_symbols
        if len(free_symbols) == 0:
            return []

        to_be_bound = []
        for s0 in free_symbols:
            if s0 not in self.bound_symbols:
                to_be_bound.append(s0)
                continue

            proxy = self.bound_symbols[s0]
            if isinstance(proxy, LazyProxy):
                proxy = proxy()
                self.bound_symbols[s0] = proxy
            if not isinstance(proxy, torch.fx.Proxy) or proxy.tracer is not self:
                raise AssertionError(
                    f"The proxy of symbol {s0} doesn't belong to current tracer."
                )
        # Sort the symbols so that we can have a deterministic lifting order
        return sorted(to_be_bound, key=lambda s: s.name)

    def has_input_mutation(self) -> MutationInfo:
        input_versions_at_beginning = self._input_versions_at_beginning
        input_nodes = []
        tensor_placeholder_indices = []

        input_versions_at_end = []
        for placeholder_idx, node in enumerate(self.graph.nodes):
            if node.op == "placeholder":
                example_value = node.meta["example_value"]
                if isinstance(example_value, torch.Tensor):
                    input_versions_at_end.append(example_value._version)
                    input_nodes.append(node)
                    tensor_placeholder_indices.append(placeholder_idx)
            else:
                break

        mutated_inputs = [
            i
            for i, (v1, v2) in enumerate(
                zip(input_versions_at_beginning, input_versions_at_end)
            )
            if v1 != v2
        ]

        if mutated_inputs:
            mutated_nodes = [input_nodes[i] for i in mutated_inputs]
            mutated_input_indices = tuple(
                tensor_placeholder_indices[i] for i in mutated_inputs
            )
            msg = f"Input mutation detected at {mutated_nodes}"
            return MutationInfo(True, msg, mutated_input_indices)

        return MutationInfo(False, "", ())

    def has_aliased_input_mutation(self) -> MutationInfo:
        from torch._dynamo.variables.higher_order_ops import get_tensor_storages
        from torch._higher_order_ops.utils import _collect_fake_inputs

        # Functionalization treats each subgraph input as an independent tensor,
        # so aliased inputs are only safe if none of them is written.
        placeholders = self.graph.find_nodes(op="placeholder")
        storages: dict[int, set[StorageWeakRef]] = {}
        storage_counts: collections.Counter[StorageWeakRef] = collections.Counter()
        for idx, node in enumerate(placeholders):
            example_value = _collect_fake_inputs([node])[0]
            if isinstance(example_value, torch.Tensor):
                storages[idx] = get_tensor_storages(example_value)
                storage_counts.update(storages[idx])

        mutated_indices = tuple(
            i
            for i in self.has_input_mutation().mutated_input_indices
            if any(storage_counts[s] > 1 for s in storages[i])
        )
        if mutated_indices:
            mutated_nodes = [placeholders[i] for i in mutated_indices]
            msg = f"Mutation of aliased input detected at {mutated_nodes}"
            return MutationInfo(True, msg, mutated_indices)
        return MutationInfo(False, "", ())

    def has_aliasing(self, *, allow_input_input_aliasing: bool = False) -> AliasingInfo:
        from torch._dynamo.variables.higher_order_ops import get_tensor_storages
        from torch._higher_order_ops.utils import _collect_fake_inputs

        input_storages: dict[StorageWeakRef, torch.fx.Node] = dict()

        for node in self.graph.nodes:
            if node.op == "placeholder":
                example_value = _collect_fake_inputs([node])[0]
                if isinstance(example_value, torch.Tensor):
                    for storage in get_tensor_storages(example_value):
                        if storage in input_storages:
                            # input-input aliasing
                            if not allow_input_input_aliasing:
                                msg = f"Input-to-input aliasing detected at nodes {input_storages[storage]} and {node}"
                                return AliasingInfo(True, msg)
                        else:
                            input_storages[storage] = node
            else:
                break

        output_storages: dict[StorageWeakRef, torch.fx.Node] = dict()
        out_nodes = self.graph.find_nodes(op="output")[0]
        for out_node in pytree.tree_leaves(out_nodes.args[0]):
            if out_node:
                example_value = _collect_fake_inputs([out_node])[0]
                if isinstance(example_value, list):
                    raise AssertionError("example_value must not be a list")
                if isinstance(example_value, torch.Tensor):
                    for storage in get_tensor_storages(example_value):
                        if storage in output_storages:
                            # output-output aliasing
                            msg = f"Output-to-output aliasing detected at nodes {output_storages[storage]} and {out_node}"
                            return AliasingInfo(True, msg)
                        output_storages[storage] = out_node

        intersected_storages = input_storages.keys() & output_storages.keys()
        if len(intersected_storages) > 0:
            # input-output aliasing
            aliased = [
                (input_storages[s], output_storages[s]) for s in intersected_storages
            ]
            aliased = ", ".join([f"{i} and {o}" for i, o in aliased])
            msg = f"Input-to-output aliasing detected at nodes {aliased}"
            return AliasingInfo(True, msg)

        return AliasingInfo(False, "")


# NOTE: [HigherOrderOperator tracing design]
# Ignoring HigherOrderOperators for a moment,
# OutputGraph represents the graph being built by Dynamo that may be compiled
# and executed. It holds a root SubgraphTracer where the FX graph is built.
#
# HigherOrderOperators are operators that take functions as their arguments.
# When Dynamo encounters a HigherOrderOperator, then it attempts to introspect
# the function passed to it (call this the "body function"), capture it into a
# GraphModule, and rewrite the call to the HigherOrderOperator to use the
# GraphModule.
#
# The way we handle the capture of body functions is through having
# (possibly nested) SubgraphTracers, one per body function.
#
# Mechanically, we do the introspection by:
# - Creating a new SubgraphTracer via OutputGraph.subtracer
# - Executing the body function.
# This constructs the graph of the body function in the new SubgraphTracer
# while modifying the state of the OutputGraph. For example:
# - the OutputGraph can receive new GraphArgs (if we discover any new
#   untracked Tensors)
# - side effects from the body function get accumulated into
#   OutputGraph.side_effects
# - guards produced by the body function get accumulated into OutputGraph.guards
#
# The traced function has some special properties that make it easier for us
# to transform later down the line:
# - we lift all free variables to being inputs.
#
# If the introspection fails (due to the existence of graph breaks), then
# we roll back the current OutputGraph state and graph break on the
# HigherOrderOperator.
