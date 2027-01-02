from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import itertools
import logging
import math
import operator
import textwrap
import threading
import traceback
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from contextlib import AbstractContextManager, nullcontext
from enum import Enum
from functools import partial
from numbers import Number
from typing import (
    Any,
    assert_never,
    cast,
    ClassVar,
    Literal,
    NamedTuple,
    Never,
    overload,
    Protocol,
    Self,
    SupportsFloat,
    SupportsInt,
    TYPE_CHECKING,
    TypeAlias,
    TypeVar,
    Union,
)
from typing_extensions import override, ParamSpec, TypedDict, TypeIs
from unittest.mock import patch

import sympy
from sympy import Expr, Integer, Symbol

import torch._export.serde.schema as export_schema
import torch._library.custom_ops as custom_ops
import torch._library.utils as library_utils
import torch._logging
import torch.fx
import torch.fx.experimental._config as symbolic_shapes_config
import torch.utils._pytree as pytree
from torch._dispatch.python import enable_python_dispatcher
from torch._dynamo.utils import identity
from torch._export.serde.serialize import GraphModuleSerializer
from torch._higher_order_ops.auto_functionalize import can_auto_functionalize
from torch._inductor import metrics
from torch._inductor.utils import get_free_symbols
from torch._library.fake_class_registry import FakeScriptObject, maybe_to_fake_obj
from torch._library.opaque_object import get_opaque_obj_repr, is_custom_class_obj
from torch._native.ops.reductions import inner_tree_plan
from torch._prims_common import (
    compute_required_storage_length,
    is_boolean_dtype,
    is_contiguous_for_memory_format_or_false,
    is_float_dtype,
    make_channels_last_strides_for,
    StrideType,
)
from torch.fx.experimental.symbolic_shapes import (
    _remove_effect_token_unbacked_bindings,
    compute_unbacked_bindings,
    free_symbols,
    free_unbacked_symbols,
    GuardOnDataDependentSymNode,
    has_free_unbacked_symbols,
    IterateExprs,
    rebind_unbacked,
    resolve_unbacked_bindings,
    ShapeEnv,
    SymTypes,
)
from torch.fx.node import Node
from torch.utils._ordered_set import OrderedSet
from torch.utils._python_dispatch import _disable_current_modes
from torch.utils._sympy.functions import (
    CleanDiv,
    FloorDiv,
    Max,
    Min,
    Mod,
    ModularIndexing,
)
from torch.utils._sympy.symbol import SymT
from torch.utils._sympy.value_ranges import bound_sympy, ValueRanges
from torch.utils._triton import get_triton_version

from . import config, dependencies
from .codegen.common import (
    BackendFeature,
    CodegenSymbol,
    get_aten_c_shim_ops,
    get_scheduling_for_device,
    index_prevent_reordering,
    Kernel,
)
from .dependencies import (
    Dep,
    extract_free_symbols,
    extract_input_node_reduction_ranges,
    extract_read_writes,
    SymbolUsageCollectorOpsHandler,
    var_builder,
)
from .fx_utils import get_node_storage
from .loop_body import LoopBody
from .ops_handler import (
    OpCounterCSE,
    OpCountResult,
    ReductionType,
    SimpleCSEHandler,
    StoreMode,
)
from .runtime.benchmarking import benchmarker
from .runtime.hints import DeviceProperties, ReductionHint
from .sizevars import is_range_bound
from .utils import (
    argsort,
    argsort_sym,
    cache_on_self,
    cache_on_self_and_args,
    ceildiv,
    convert_shape_to_inductor,
    convert_shape_to_symint,
    developer_warning,
    do_bench_using_profiling,
    dtype_from_size,
    get_dtype_size,
    get_kernel_metadata,
    GPU_ALIGN_BYTES,
    ir_dataclass,
    is_affine_indexing,
    is_dynamic,
    is_gpu,
    ModularIndexingUse,
    sympy_dot,
    sympy_index_symbol,
    sympy_index_symbol_with_prefix,
    sympy_product,
    sympy_subs,
    tensor_is_aligned,
    VarRanges,
)
from .virtualized import ops, OpsValue, V


if TYPE_CHECKING:
    from torch.fx.experimental.symbolic_shapes import SympyBoolean
    from torch.fx.node import Argument
    from torch.types import IntLikeType

    from .codegen.cpp_template import CppTemplate
    from .codegen.cutlass.template import CUTLASSTemplate
    from .codegen.wrapper import PythonWrapperCodegen
    from .graph import GraphLowering
    from .kernel.gemm_epilogue import GemmEpiloguePlan, GemmReductionPlan
    from .scheduler import BaseSchedulerNode
    from .utils import IndentedBuffer

else:
    CUTLASSTemplate: TypeAlias = object


_P = ParamSpec("_P")
_T = TypeVar("_T")
_U = TypeVar("_U")
_V = TypeVar("_V")

_IntLike: TypeAlias = int | Expr
_NumLike: TypeAlias = int | float | Expr

_OpOverloads: TypeAlias = torch._ops.OpOverload | torch._ops.HigherOrderOperator


class ArgProperty(TypedDict, total=False):
    name: str
    type: torch.JitType
    default_value: object


log = logging.getLogger(__name__)
indent = functools.partial(textwrap.indent, prefix="  ")
aten = torch.ops.aten

""" [Note: Inductor IR]

Inductor's IR is produced by executing 'lowering' code (see lowering.py).  Each
lowering is registered to a particular aten operator, and expects inputs that
correspond to the aten schema.  However, in place of torch Tensor inputs, lowerings
expect Inductor TensorBox inputs.

TensorBox IR represents torch tensors.  Tensors are sometimes single objects owning
storage, and sometimes views of another Tensor's storage.  Mutating tensor operations
(such as add_()) affect the underlying storage and any associated views.  Other operations
(such as .t_()) update metadata about the current view but don't modify the underlying storage.

To model this in Inductor, the IR distinguishes between TensorBox, View, StorageBox and Buffer.

TensorBox is the top level IR construct that any lowering should produce and maps to a torch.Tensor
output from an operation.  But just as torch.Tensors take different forms, TensorBox IR can
reference View IR or directly reference StorageBox IRs.

Some Inductor lowerings produce new sets of 'Box'es, while others (such as .t() or other view ops)
may take an existing TensorBox and point it to a new underlying View IR.

Tensors that directly own storage are represented as a chain of:
TensorBox -> StorageBox -> Buffer
where Buffer is a simple (1D) allocation, and StorageBox introduces the concept of a Layout.

If you mutate the data of such a tensor, we swing the StorageBox pointer to point to a new buffer
(leaving the old buffer unmodified and functionalizing the operation).

Tensors backed by views add one more indirection to the IR.
TensorBox -> View -> StorageBox -> Buffer
In these cases, the underlying StorageBox/Buffer will be shared with the pre-view TensorBox.

Computation is represented by Operation nodes, with each operation producing 1
or more output Buffers. In the case of mutations, these will be new Buffers that have the
mutated buffer listed in its get_mutation_names().

It is also possible to have an InputBuffer for which there is no corresponding Operation,
e.g. it may be a graph input or compile time constant.

"""


_NodeOrNodes: TypeAlias = Union[
    int,
    "TensorBox",
    dict[str, "TensorBox"],
    "Symbol",
    "IRNode",
    Sequence[
        Union[int, dict[str, "TensorBox"], "TensorBox", "Symbol", "IRNode"] | None
    ],
]


def _is_static(x: object) -> TypeIs[int | Integer]:
    return isinstance(x, (int, Integer))


@dataclasses.dataclass(frozen=True)
class GraphPartitionSignature:
    # symbol inputs that are necessary for codegen
    symbol_inputs: OrderedSet[sympy.Symbol]

    # mapping from partition input name to IRNode or Expr. Need the name str since
    # we cannot get name from Expr.
    input_nodes: dict[str, IRNode | Expr | TorchBindObject]
    output_nodes: list[IRNode]

    # mapping from partition input name to a boolean for whether deallocating it
    # in the partition function
    input_deallocation: dict[str, bool]
    skip_cudagraph: bool

    # name of constants read/written by the graph partition
    constant_names: list[str]


def validate_ir(node_or_nodes: _NodeOrNodes | None) -> None:
    def _check_tensorbox(nodes: _NodeOrNodes | None) -> None:
        # Could expand this to check deeper properties
        # (e.g. TensorBox points to View or StorageBox)
        if nodes is None:
            pass
        elif isinstance(nodes, (list, tuple)):
            for node in nodes:
                _check_tensorbox(node)
        elif isinstance(nodes, dict):
            for node in nodes.values():
                _check_tensorbox(node)
        else:
            if not isinstance(
                nodes,
                (
                    ExpandView,
                    DynamicScalar,
                    AssertScalar,
                    TensorBox,
                    sympy.logic.boolalg.Boolean,
                    Expr,
                    int,
                    EffectfulKernel,
                    ShapeAsConstantBuffer,
                    OpaqueMultiOutput,
                ),
            ):
                raise AssertionError(
                    f"Found {type(nodes)}, which is not a supported top level IR node. See [Note: Inductor IR]"
                )

    # Be picky about the accepted data structure (don't use pytree here)
    _check_tensorbox(node_or_nodes)


def ops_wrapper(name: str) -> Callable[..., OpsValue]:
    if not isinstance(name, str):
        raise AssertionError(type(name))

    def fn(*args: object, **kwargs: object) -> OpsValue:
        return getattr(ops, name)(*args, **kwargs)

    return fn


def inverse_reorder(order: Sequence[int]) -> Callable[[Sequence[_T]], Sequence[_T]]:
    inv_order = dict(zip(order, range(len(order))))

    def reindex(index: Sequence[_T]) -> Sequence[_T]:
        if len(index) != len(inv_order):
            raise AssertionError("Expected len(index) == len(inv_order)")
        return [index[inv_order[i]] for i in range(len(index))]

    return reindex


def same_reorder(order: Sequence[int]) -> Callable[[Sequence[_T]], Sequence[_T]]:
    def reindex(index: Sequence[_T]) -> Sequence[_T]:
        if len(index) != len(order):
            raise AssertionError("Expected len(index) == len(order)")
        return [index[order[i]] for i in range(len(index))]

    return reindex


def fuse_reindexing(
    reindex1: Callable[[Sequence[_U]], Sequence[_V]],
    reindex2: Callable[[Sequence[_T]], Sequence[_U]],
) -> Callable[[Sequence[_T]], Sequence[_V]]:
    def reindex(index: Sequence[_T]) -> Sequence[_V]:
        return reindex1(reindex2(index))

    return reindex


NHWC_STRIDE_ORDER = [3, 0, 2, 1]
NHWDC_STRIDE_ORDER = [4, 0, 3, 2, 1]


def _get_shape_env_for_symbolic_stride_order(
    seq: Sequence[int | torch.SymInt | Expr],
) -> ShapeEnv | None:
    for s in seq:
        # ConstantIntNode and other non-ShapeEnv SymNodes have no shape_env.
        if isinstance(s, torch.SymInt):
            shape_env = getattr(s.node, "shape_env", None)
            if shape_env is not None:
                return shape_env

    try:
        graph = V.graph
    except (AttributeError, RuntimeError):
        return None

    sizevars = getattr(graph, "sizevars", None)
    shape_env = getattr(sizevars, "shape_env", None)
    if shape_env is None:
        shape_env = getattr(graph, "_shape_env", None)
    return shape_env


def get_fill_order(
    seq: Sequence[int | torch.SymInt | Expr], shape_env: ShapeEnv | None = None
) -> Sequence[int]:
    """
    Convert strides to fill order (argsort)
    """
    if shape_env is None:
        if all(isinstance(s, (int, sympy.Integer)) for s in seq):
            return argsort(seq)
        shape_env = _get_shape_env_for_symbolic_stride_order(seq)
    elif all(isinstance(s, (int, sympy.Integer)) for s in seq):
        return argsort(seq)

    if shape_env is None:
        sorted_idx: Sequence[int] = argsort(seq)
    else:
        # argsort_sym handles unbacked symints (with the help of the shape_env)
        sorted_idx = argsort_sym(shape_env, seq)
    return sorted_idx


def stride_order2fill_order(order: Sequence[int | Integer]) -> Sequence[int]:
    """
    Convert stride order to fill order
    For channel last format,

    stride order = [3, 0, 2, 1] and fill order = [1, 3, 2, 0]
    """
    lookup = {pos: idx for idx, pos in enumerate(order)}
    fill_order = [lookup[i] for i in range(len(order))]
    return fill_order


def get_stride_order(
    seq: Sequence[int | torch.SymInt | Expr], shape_env: ShapeEnv | None = None
) -> Sequence[int]:
    """
    Convert strides to stride order
    """
    sorted_idx: Sequence[int] = get_fill_order(seq, shape_env)
    out = [0 for _ in range(len(seq))]
    for i, elem in enumerate(sorted_idx):
        out[elem] = i
    return out


@overload
def ir_node_to_tensor(x: None, replace_symbols_with_hints: bool = False) -> None: ...


@overload
def ir_node_to_tensor(
    x: IRNode, replace_symbols_with_hints: bool = False
) -> torch.Tensor: ...


def ir_node_to_tensor(
    x: IRNode | None, replace_symbols_with_hints: bool = False
) -> torch.Tensor | None:
    # When replace_symbols_with_hints=False (default), sizes/strides remain as
    # symbolic expressions, so downstream operations on the resulting tensor (e.g.,
    # shape comparisons inside a kernel's meta function) may install guards. When
    # True, symbolic expressions are replaced with concrete integer hints via
    # size_hint, preventing any downstream guards.
    if x is None:
        return None

    shape_fn: Callable[[int | Expr], int | Expr]
    if replace_symbols_with_hints:
        shape_fn = V.graph.sizevars.optimization_hint
    else:
        shape_fn = identity
    size = [shape_fn(s) for s in x.get_size()]
    stride: StrideType
    if is_storage_and_layout(x):
        stride = [shape_fn(s) for s in x.get_layout().stride]
    else:
        stride = FlexibleLayout.contiguous_strides(size)
    dtype = x.get_dtype()
    device = x.get_device()
    size = convert_shape_to_symint(size)
    # pyrefly: ignore [bad-assignment]
    stride = convert_shape_to_symint(stride)
    with V.graph.sizevars.shape_env.suppress_guards():
        t = torch.empty_strided(
            size=size, stride=stride, dtype=dtype, device=device
        ).zero_()
    return t


def may_convert_to_optional(
    value: Sequence[_T] | None,
) -> Sequence[_T | None] | None:
    if isinstance(value, list) and not value:
        # [None] makes sure the cpp wrapper codegen will generate something like
        # {std::nullopt} instead of {}
        return [None]
    return value


def get_device_type(
    x: IRNode | OutputSpec | torch.device | None | str,
) -> str | None:
    if isinstance(x, str) or x is None:
        return x
    elif isinstance(x, torch.device):
        return x.type
    elif isinstance(x, (IRNode, OutputSpec)):
        return get_device_type(x.get_device())
    # pyrefly: ignore [bad-argument-type]
    assert_never(f"get_device_type({x}: {type(x).__name__})")


def is_triton(x: IRNode | torch.device | None | str) -> bool:
    device = get_device_type(x)
    # Special case cpu and cuda as using the method below
    # to determine if the scheduler is a triton scheduler subclass
    # requires instantiating a scheduler for them
    if device in ["cpu", "cuda", "xpu"]:
        if getattr(config, f"{device}_backend") == "triton":
            return True
        return False
    if (
        device is None
        or (device_scheduling := get_scheduling_for_device(device)) is None
    ):
        return False
    from .codegen.triton import TritonScheduling

    if not isinstance(device_scheduling, type):
        raise AssertionError(type(device_scheduling))
    return issubclass(device_scheduling, TritonScheduling)


def is_cpu(x: IRNode | torch.device | None | str) -> bool:
    return get_device_type(x) == "cpu"


def is_aligned_realized_tensor(x: Buffer | TensorBox, alignment: int) -> bool:
    if (
        not isinstance(x, IRNode)
        or x.maybe_get_stride() is None
        # FlexibleLayout strides are provisional: the layout can still be frozen in a
        # different order (e.g. by decide_layout() in ExternKernel.process_kernel).
        or isinstance(x.maybe_get_layout(), FlexibleLayout)
        or free_unbacked_symbols(x.get_stride())
        or free_unbacked_symbols(x.get_size())
    ):
        return False

    aligned_strides = sympy.And(
        *(sympy.Eq(Mod(s, alignment), 0) for s in x.get_stride()[:-1])
    )
    aligned_last_dim = sympy.Or(
        sympy.Eq(x.get_stride()[-1], 1), sympy.Le(x.get_size()[-1], 1)
    )
    is_aligned = sympy.And(aligned_strides, aligned_last_dim)

    # Make sure to guard to recompile when necessary.
    return V.graph.sizevars.guard_or_false(is_aligned)


def significant_strides_equal(
    strides1: Sequence[_IntLike],
    strides2: Sequence[_IntLike],
    shape: Sequence[_IntLike],
) -> bool:
    """
    Returns true if the strides are equal, ignoring dimensions of size 0 or 1.
    If any dimension is size 0, all strides are insignificant since the tensor
    is empty.
    """
    if not (len(shape) == len(strides1) and len(strides1) == len(strides2)):
        raise AssertionError(
            "Expected len(shape) == len(strides1) and len(strides1) == len(strides2)"
        )
    if any(V.graph.sizevars.statically_known_equals(dim, 0) for dim in shape):
        return True
    for dim, s1, s2 in zip(shape, strides1, strides2):
        if V.graph.sizevars.statically_known_leq(dim, 1):
            continue

        if not V.graph.sizevars.guard_or_false(sympy.Eq(s1, s2)):
            return False
    return True


def try_match_insignificant_strides(
    tensor: IRNode,
    strides: Sequence[int | torch.SymInt],
) -> IRNode:
    """
    Tries to match the strides of the tensor to those in the meta_strides. Strides of insignificant
    dimensions - size 0 or 1 - will be updated.

    If there are real stride differences (NHWC vs NCHW), or the tensor is not realized, then the input will be returned
    """
    if not is_storage_and_layout(tensor):
        return tensor

    if all(
        V.graph.sizevars.statically_known_equals(s1, s2)
        for s1, s2 in zip(strides, tensor.get_stride())
    ):
        return tensor

    if not significant_strides_equal(strides, tensor.get_stride(), tensor.get_size()):
        return tensor

    storage, old_layout = as_storage_and_layout(tensor)
    new_stride = [*old_layout.stride]
    is_empty = tensor.is_zero_elements()
    for i, s in enumerate(tensor.get_size()):
        if is_empty or V.graph.sizevars.statically_known_leq(s, 1):
            new_stride[i] = strides[i]

    new_layout = FixedLayout(
        old_layout.device,
        old_layout.dtype,
        old_layout.size,
        new_stride,
        old_layout.offset,
        old_layout.is_pinned,
    )
    return TensorBox(ReinterpretView(data=storage, layout=new_layout))


def gm_original_output_strides(gm: torch.fx.GraphModule) -> None:
    output_node = gm.graph.find_nodes(op="output")[0]
    output_node.meta["user_visible_output_idxs"] = [
        idx for idx, _ in enumerate(output_node.args)
    ]
    from torch._inductor.compile_fx import record_original_output_strides

    record_original_output_strides(gm)


def get_symbolic_inputs(inputs: Sequence[IRNode]) -> list[Expr]:
    sym_vars: OrderedSet[Expr] = OrderedSet()
    for inp in inputs:
        sym_vars |= get_free_symbols(inp.get_size(), unbacked_only=False)
        sym_vars |= get_free_symbols(inp.get_stride_hint(), unbacked_only=False)

    return list(sym_vars)


def try_get_name(x):
    if isinstance(x, TensorBox):
        x = x.data
    if isinstance(x, BaseView):
        x = x.unwrap_view()
    if isinstance(x, StorageBox):
        x = x.data
    return x.get_name() if isinstance(x, Buffer) else None


# Compute-node tracking for FQN annotation of fused kernels.
# When active, every Loops.inner_fn that executes records its lowering_fx_node
# into the sink. Tracing a fused buffer's inner_fn therefore collects ALL the
# original FX nodes inlined into it, one per original layer that was fused.
# Realized inputs are read via ops.load (not inner_fn descent), so they are
# natural boundaries with no transitive cascade. Thread-local so concurrent
# compiles don't share a sink; the sink is None when collection is off.
_compute_sink_tls = threading.local()


def _get_compute_sink() -> OrderedSet[Any] | None:
    return getattr(_compute_sink_tls, "sink", None)


@contextlib.contextmanager
def collect_compute_nodes(
    sink: OrderedSet[Any],
) -> Generator[None, None, None]:
    prev = _get_compute_sink()
    _compute_sink_tls.sink = sink
    try:
        yield
    finally:
        _compute_sink_tls.sink = prev


class IRNode:
    """Base class for all intermediate representation (IR) nodes in TorchInductor.

    Note:
        This is an abstract base class. Most methods raise NotImplementedError
        and must be overridden by concrete subclasses.
    """

    _current_origins: ClassVar[OrderedSet[Any]] = OrderedSet()
    _current_stream_idx: ClassVar[int | None] = None
    _current_mempool: ClassVar[tuple[int, int] | None] = None

    # NB: These are kinda weird,
    origins: OrderedSet[Any] = dataclasses.field(init=False)
    # traces back to where the IRNode is created in Inductor
    traceback: list[str] | None = dataclasses.field(init=False)
    origin_node: torch.fx.Node | None = dataclasses.field(init=False)
    # Annotations dict for storing metadata (e.g., KernelTemplateChoice)
    annotations: dict[str, object] = dataclasses.field(init=False)
    # User-annotated stream index from FX node metadata (set during lowering)
    stream_idx: int | None = dataclasses.field(init=False)
    # User-annotated CUDA MemPool from FX node metadata (set during lowering)
    mempool: tuple[int, int] | None = dataclasses.field(init=False)
    # The FX node that is being lowered when this IRNode is created.
    # Set from V.current_node; None outside of lowering.
    lowering_fx_node: torch.fx.Node | None = dataclasses.field(init=False)

    @staticmethod
    @contextlib.contextmanager
    def current_origins(origins: OrderedSet[Node]) -> Generator[None, None, None]:
        old = IRNode._current_origins
        IRNode._current_origins = old | origins
        try:
            yield
        finally:
            IRNode._current_origins = old

    @staticmethod
    @contextlib.contextmanager
    def current_stream_idx(
        stream_idx: int | None,
    ) -> Generator[None, None, None]:
        old = IRNode._current_stream_idx
        IRNode._current_stream_idx = stream_idx
        try:
            yield
        finally:
            IRNode._current_stream_idx = old

    @staticmethod
    @contextlib.contextmanager
    def current_mempool(
        mempool: tuple[int, int] | None,
    ) -> Generator[None, None, None]:
        old = IRNode._current_mempool
        IRNode._current_mempool = mempool
        try:
            yield
        finally:
            IRNode._current_mempool = old

    @staticmethod
    def is_realized_node(node: IRNode) -> bool:
        return isinstance(
            node,
            (
                ComputedBuffer,
                InputsKernel,
                InputBuffer,
                ReinterpretView,
                TemplateBuffer,
            ),
        )

    def wrap_for_lowering(self) -> IRNode:
        return TensorBox.create(self)

    def _post_init_setattr(self, attr: str, value: object) -> None:
        # Intended for use in __post_init__ for enforcing an invariant on a dataclass
        # If you must, can also be used for setting provenance info
        # We would like to try and minimize these usages though
        object.__setattr__(self, attr, value)

    def __post_init__(self) -> None:
        origins = OrderedSet(self._current_origins)
        self._post_init_setattr("origins", origins)
        self._post_init_setattr(
            "traceback", traceback.format_stack() if config.debug_ir_traceback else None
        )
        self._post_init_setattr("origin_node", None)
        # Annotations dict for storing metadata (e.g., KernelTemplateChoice)
        self._post_init_setattr("annotations", {})
        self._post_init_setattr("stream_idx", self._current_stream_idx)
        self._post_init_setattr("mempool", self._current_mempool)
        current = V.get_current_node()
        self._post_init_setattr(
            "lowering_fx_node",
            current if isinstance(current, torch.fx.Node) else None,
        )

    def get_read_names(self) -> OrderedSet[str]:
        return OrderedSet(dep.name for dep in self.get_reads())

    def get_traceback(self) -> list[str] | None:
        return self.traceback

    def get_origin_node(self) -> torch.fx.Node | None:
        return self.origin_node

    def get_lowering_fx_node(self) -> torch.fx.Node | None:
        return self.lowering_fx_node

    def get_defining_op(self) -> Operation | None:
        return None

    def get_subgraphs(self) -> list[Subgraph]:
        """Return subgraphs contained in this node"""
        return []

    def get_stack_traces(self) -> OrderedSet[str]:
        # Return stack traces to user model code
        # A single IRNode could correspond to multiple lines of code
        stack_traces: OrderedSet[str] = OrderedSet()
        origins = self.origins
        if isinstance(self, ExternKernel):
            origin_node = self.get_origin_node()
            if self.origin_node:
                origins = OrderedSet([origin_node])
        for node in origins:
            if hasattr(node, "stack_trace") and node.stack_trace:
                # nodes in the backward graph don't have mapping to pre_grad_graph
                stack_traces.add(node.stack_trace)
            else:
                pre_grad_nodes = (
                    torch._inductor.debug._inductor_post_to_pre_grad_nodes.get(
                        "postToPre",
                        {},
                        # pyrefly: ignore [missing-attribute]
                    ).get(node.name, [])
                )
                if not isinstance(pre_grad_nodes, list):
                    continue
                for node_name in pre_grad_nodes:
                    stack_trace = (
                        torch._inductor.debug._inductor_pre_grad_node_stack_trace.get(
                            node_name, None
                        )
                    )
                    if stack_trace:
                        stack_traces.add(stack_trace)
        return stack_traces

    def common_repr(self, shorten: bool = True) -> Sequence[str]:
        origins = f"origins={getattr(self, 'origins', '')}"
        if shorten and len(origins) > 64:
            # this can get *very* long
            origins = f"{origins[:61]}..."
        if not self.get_stack_traces():
            return [origins]

        stack_trace_str = []
        for stack_trace in self.get_stack_traces():
            stack_trace_str.append("stack_traces = {")
            stack_trace_str += stack_trace.split("\n")
            stack_trace_str.append("}")
        return [origins] + stack_trace_str

    def str_helper(
        self, lines: Sequence[object], shorten: bool = True, multiline: bool = True
    ) -> str:
        lines = list(lines) + list(self.common_repr(shorten))
        lines = list(map(str, lines))
        if multiline:
            # pyrefly: ignore [no-matching-overload]
            new_lines = indent(",\n".join(lines))
            return f"{type(self).__name__}(\n{new_lines}\n)"
        else:
            return f"{type(self).__name__}({lines})"

    def get_dtype(self) -> torch.dtype:
        return self.dtype

    def maybe_get_dtype(self) -> torch.dtype | None:
        try:
            return self.get_dtype()
        except NotImplementedError:
            return None

    def get_layout(self) -> Layout:
        raise NotImplementedError(f"get_layout() is not implemented by {type(self)}!")

    def maybe_get_layout(self) -> Layout | None:
        try:
            return self.get_layout()
        except NotImplementedError:
            return None

    def get_output_spec(self) -> OutputSpec:
        return self.get_layout()

    def maybe_get_output_spec(self) -> OutputSpec | None:
        try:
            return self.get_output_spec()
        except NotImplementedError:
            return None

    def has_tensor_output(self) -> bool:
        """True for single tensor output (excludes MultiOutput)"""
        return isinstance(self.maybe_get_output_spec(), Layout)

    def get_size(self) -> Sequence[_IntLike]:
        raise NotImplementedError(f"get_size() is not implemented by {type(self)}!")

    def maybe_get_size(self) -> Sequence[_IntLike] | None:
        try:
            return self.get_size()
        except NotImplementedError:
            return None

    @property
    def shape(self) -> _IntLike | sympy.Rel | Sequence[_IntLike]:
        return self.get_size()

    def get_numel(self) -> Expr:
        return sympy_product(self.get_size())

    def is_zero_elements(self) -> bool:
        return V.graph.sizevars.statically_known_equals(self.get_numel(), 0)

    def realize(self) -> str | None:
        """
        If the IRNode refers to data which has not been materialized (e.g.,
        it is a Pointwise/Reduction that could potentially have more
        compute fused into it), realize the IRNode into physical memory,
        ending the possibility of fusing into it, but allowing, e.g., multiple
        users to access the data without having to recompute.

        Check StorageBox.realize for a particularly notable implementation.

        TODO(ezyang): I think, in principle, every IRNode should have an
        implementation of this, and most of the time no-op is OK, but you
        really do have to audit each IRNode for this, so for now, raise
        an error if it's not implemented.  Note that some code in graph.py
        will catch this thrown error and suppress it with a warning.
        """
        raise NotImplementedError(f"realize NYI on {type(self)}")

    def codegen_reference(self, writer: IndentedBuffer | None = None) -> str:
        raise NotImplementedError(f"codegen_reference NYI on {type(self)}")

    def get_device(self) -> torch.device | None:
        return None

    def get_device_or_error(self) -> torch.device:
        device = self.get_device()
        if device is None:
            raise AssertionError("Expected device is not None")
        return device

    def has_exceeded_max_reads(self) -> bool:
        return False

    def make_loader(self) -> Callable[[Sequence[Expr]], OpsValue]:
        raise NotImplementedError(type(self).__name__)

    def make_indexer(self) -> Callable[[Sequence[Expr]], Expr]:
        raise NotImplementedError(type(self).__name__)

    def get_stride(self) -> Sequence[_IntLike]:
        raise NotImplementedError(type(self).__name__)

    def maybe_get_stride(self) -> Sequence[_IntLike] | None:
        try:
            return self.get_stride()
        except NotImplementedError:
            return None

    def get_stride_hint(self) -> Sequence[_IntLike]:
        """get_stride(), but allowed on an unfrozen FlexibleLayout; for heuristics
        only. See Note [FlexibleLayout strides]."""
        return self.get_stride()

    def maybe_get_stride_hint(self) -> Sequence[_IntLike] | None:
        try:
            return self.get_stride_hint()
        except NotImplementedError:
            return None

    def get_name(self) -> str:
        raise NotImplementedError(type(self).__name__)

    def maybe_get_name(self) -> str | None:
        try:
            return self.get_name()
        except NotImplementedError:
            return None

    def is_input_buffer(self) -> bool:
        try:
            return self.get_name() in V.graph.graph_inputs
        except NotImplementedError:
            return False

    def has_large_inner_fn(self, threshold: int | None = None) -> bool:
        return False

    def mark_reuse(self, users: int, *, graph_reuse: bool = True) -> None:
        """
        Hint that this node's value will be reused.

        `users` estimates the reuse count. When `graph_reuse` is true, this
        represents graph fanout and can trigger fanout-based realization
        heuristics. When false, the reuse comes from loop-level indexing, such
        as a broadcast expand, and should not be treated as graph fanout.
        """

    def realize_hint(self) -> None:
        pass

    def unwrap_view(self) -> IRNode:
        raise NotImplementedError(type(self).__name__)

    def freeze_layout(self) -> None:
        raise NotImplementedError(type(self).__name__)

    def freeze_layout_with_stride_order(
        self, order: Sequence[int], allow_padding: bool = False
    ) -> None:
        raise NotImplementedError(type(self).__name__)

    def freeze_layout_with_fill_order(self, order: Sequence[int]) -> None:
        raise NotImplementedError(type(self).__name__)

    def freeze_layout_with_same_order(self, stride: Sequence[_IntLike]) -> None:
        raise NotImplementedError(type(self).__name__)

    def freeze_layout_with_exact_strides(
        self, exact_strides: Sequence[_IntLike], allow_padding: bool = False
    ) -> None:
        raise NotImplementedError(type(self).__name__)

    def get_read_writes(self) -> dependencies.ReadWrites:
        raise NotImplementedError(type(self).__name__)

    def get_reads(self) -> OrderedSet[Dep]:
        return self.get_read_writes().reads

    def num_reads(self) -> int:
        return len(self.get_reads())

    def get_storage_numel(self) -> _IntLike:
        raise NotImplementedError(type(self).__name__)

    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        raise NotImplementedError(type(self).__name__)

    def get_reduction_type(self) -> str | None:
        raise NotImplementedError(type(self).__name__)

    def get_reduction_size(self) -> Sequence[Expr]:
        raise NotImplementedError(type(self).__name__)

    def is_extern(self) -> bool:
        return False

    def is_no_op(self) -> bool:
        return False

    def constant_to_device(self, device: torch.device) -> IRNode:
        raise NotImplementedError(type(self).__name__)

    def get_mutation_names(self) -> Sequence[str]:
        raise NotImplementedError(type(self).__name__)

    def get_operation_name(self) -> str:
        raise NotImplementedError(type(self).__name__)

    def get_inputs_that_alias_output(self) -> Sequence[str]:
        raise NotImplementedError(type(self).__name__)

    if TYPE_CHECKING:

        @property
        def dtype(self) -> torch.dtype: ...


@ir_dataclass(frozen=False)
class Operation:
    def __post_init__(self) -> None:
        self.operation_name: str | None = None
        self._config_patches: dict[str, Any] = {}

    def get_device(self) -> torch.device | None:
        raise NotImplementedError

    def get_origin_node(self) -> torch.fx.Node | None:
        if not hasattr(self, "origin_node"):
            raise AssertionError('Expected hasattr(self, "origin_node")')
        return self.origin_node

    def get_origins(self) -> OrderedSet[Any]:
        if not hasattr(self, "origins"):
            raise AssertionError('Expected hasattr(self, "origins")')
        return self.origins

    def get_stream_idx(self) -> int | None:
        if not hasattr(self, "stream_idx"):
            raise AssertionError('Expected hasattr(self, "stream_idx")')
        return self.stream_idx

    def get_mempool(self) -> tuple[int, int] | None:
        if not hasattr(self, "mempool"):
            raise AssertionError('Expected hasattr(self, "mempool")')
        return self.mempool

    def get_operation_name(self) -> str:
        if self.operation_name is None:
            raise AssertionError("Expected self.operation_name is not None")
        return self.operation_name

    def get_buffer_name(self) -> str | None:
        return None

    def get_config_patches(self) -> dict[str, Any]:
        """Get config patches for this operation (e.g., coordinate_descent_tuning)."""
        return self._config_patches

    def set_config_patches(self, patches: dict[str, Any]) -> None:
        """Set config patches for this operation."""
        self._config_patches = patches

    def is_extern(self) -> bool:
        return False

    def is_no_op(self) -> bool:
        return False

    def get_read_writes(self) -> dependencies.ReadWrites:
        raise NotImplementedError

    def is_user_of(self, name: str) -> bool:
        return name in self.get_read_names()

    def get_read_names(self) -> OrderedSet[str]:
        return OrderedSet(dep.name for dep in self.get_reads())

    def get_reads(self) -> OrderedSet[Dep]:
        return self.get_read_writes().reads

    def get_outputs(self) -> list[Buffer]:
        raise NotImplementedError

    def get_unbacked_symbol_defs(self) -> OrderedSet[sympy.Symbol]:
        return OrderedSet()

    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        """
        When unbacked_only=True:
        Returns the unbacked symbols which are required to be in scope in
        order to successfully perform codegen for this buffer.  For example,
        a buffer that corresponds to an extern kernel call that takes i0 as
        an argument would return {i0} here.  This is used to generate necessary
        dependencies that ensure we actually bind i0 in codegen before you
        try to use it.

        Note that this is NOT transitive; in particular, if this buffer takes
        in as input another buffer with dynamic shape (e.g., (i0,)), we will
        not report it here, because you will already have a dependency
        on that buffer, which will eventually have a dependency on i0 if
        necessary.

        When unbacked_only=False:
        Similar to `unbacked_only=True` but including all free symbols
        instead of only free unbacked symbols.
        """
        return OrderedSet()

    def get_workspace_size(self) -> int:
        """
        Gets extra global memory size needed by this buffer.
        Some algorithms (e.g. group gemm) may require extra global memory in the generated code.
        """
        return 0


@ir_dataclass
class Loops(IRNode):
    """Base class for pointwise and reduction loop-body IR nodes."""

    device: torch.device
    dtype: torch.dtype
    inner_fn: Callable[..., Any]
    ranges: Sequence[_IntLike]

    def __post_init__(self) -> None:
        super().__post_init__()
        # Wrap inner_fn so executing it under an active collect_compute_nodes
        # sink records this node's lowering_fx_node. When a fused kernel's
        # outer inner_fn is traced, it calls each inlined Loops's inner_fn,
        # which records that Loops's original layer FX node. This gives the
        # complete set of original layers fused into the kernel.
        # Only installed when cudagraph_kernel_annotations is on.
        if not config.triton.cudagraph_kernel_annotations:
            return
        orig_inner_fn = self.inner_fn

        def _tracking_inner_fn(*args: Any, **kwargs: Any) -> Any:
            sink = _get_compute_sink()
            if sink is not None:
                node = self.lowering_fx_node
                if node is not None:
                    sink.add(node)
            return orig_inner_fn(*args, **kwargs)

        self._post_init_setattr("inner_fn", _tracking_inner_fn)

    @cache_on_self_and_args("Loops")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        return OrderedSet().union(
            *(get_free_symbols(e, unbacked_only) for e in self.ranges),
            self.inner_fn_free_symbols(unbacked_only),
        )

    def _to_str(self, names: Sequence[str]) -> str:
        return self.str_helper(
            [
                f"'{self.device.type}'",
                str(self.dtype),
                self.inner_fn_str(),
            ]
            + [f"{name}={getattr(self, name)}" for name in names]
            + [f"origin_node={self.origin_node!r}"]
        )

    def __str__(self) -> str:
        return self._to_str(("ranges",))

    __repr__ = __str__

    def get_device(self) -> torch.device | None:
        return self.device

    def get_origin_node(self) -> torch.fx.Node | None:
        return self.origin_node

    def get_size(self) -> Sequence[_IntLike]:
        return self.ranges

    def get_pointwise_size(self) -> Sequence[_IntLike]:
        return self.ranges

    @classmethod
    def create(cls, *args: Any, **kwargs: Any) -> TensorBox:
        origin_node = kwargs.pop("origin_node", None)
        tb = kwargs.pop("traceback", None)
        r = cls(*args, **kwargs)
        # Need to explicitly set origin_node here to propagate it down.
        # todo(chilli): I think it would be better for IRNode to directly set
        # origin_node
        r._post_init_setattr("origin_node", origin_node)
        r._post_init_setattr("traceback", tb or r.traceback)
        return TensorBox.create(r)

    @staticmethod
    def _index(ranges: Sequence[_IntLike], prefix: SymT = SymT.INDEX) -> Sequence[Expr]:
        return [
            sympy.S.Zero if s == 1 else sympy_index_symbol_with_prefix(prefix, n)
            for n, s in enumerate(ranges)
        ]

    @cache_on_self
    def inner_fn_opcount(self) -> OpCountResult:
        opcounter = OpCounterCSE(V.MockHandler())
        with (
            V.set_ops_handler(opcounter),
            allow_accessing_flexible_strides(),
        ):
            self.inner_fn(*self.inner_fn_args())
            return opcounter.getvalue()

    def collect_compute_fx_nodes(self) -> OrderedSet[torch.fx.Node]:
        """Return all FX nodes whose compute is inlined into this loop body.

        Traces inner_fn under MockHandler with an active sink. Each inlined
        Loops's _tracking_inner_fn fires and records its lowering_fx_node,
        giving the complete set of original-layer FX nodes fused into this
        kernel. Reads of realized buffers go through ops.load (not inner_fn
        descent) so are natural boundaries; no transitive cascade.
        """
        sink: OrderedSet[torch.fx.Node] = OrderedSet()
        with (
            collect_compute_nodes(sink),
            V.set_ops_handler(V.MockHandler()),
            allow_accessing_flexible_strides(),
        ):
            self.inner_fn(*self.inner_fn_args())
        return sink

    def inner_fn_args(self) -> Sequence[Sequence[_IntLike]]:
        return (self._index(self.ranges),)

    @cache_on_self
    def inner_fn_str(self) -> str:
        return V.KernelFormatterHandler.ir_to_string(
            self.inner_fn, *self.inner_fn_args()
        )

    def get_realize_opcount_threshold(self, threshold: int | None = None) -> int:
        if threshold is None:
            threshold = 0
        realize_opcount_threshold = config.realize_opcount_threshold
        if realize_opcount_threshold is None:
            if is_cpu(self):
                realize_opcount_threshold = config.realize_cpu_opcount_threshold
            else:
                realize_opcount_threshold = config._realize_opcount_threshold_default
        else:
            if not isinstance(realize_opcount_threshold, int):
                raise AssertionError(
                    f"expected int realize_opcount_threshold, got {type(realize_opcount_threshold)}"
                )
        return max(threshold, realize_opcount_threshold)

    def has_large_inner_fn(self, threshold: int | None = None) -> bool:
        return self.inner_fn_opcount().num_ops > self.get_realize_opcount_threshold(
            threshold
        )

    def inner_fn_free_symbols(self, unbacked_only: bool = False) -> OrderedSet[Symbol]:
        index = self._index(self.ranges)
        return extract_free_symbols(self.inner_fn, index, unbacked_only=unbacked_only)

    # returns a list of op names which references the symbol
    def collect_inner_fn_symbol_usage(self, symbol: Symbol) -> OrderedSet[str]:
        index = self._index(self.ranges)
        handler = SymbolUsageCollectorOpsHandler(symbol)
        with (
            V.set_ops_handler(handler),
        ):
            self.inner_fn(index)
        return handler.usages

    def get_reads(self) -> OrderedSet[Dep]:
        with allow_accessing_flexible_strides():
            if self.get_reduction_type():
                return extract_read_writes(
                    self.make_loader(),
                    self.get_size(),
                    self.get_reduction_size(),
                ).reads
            else:
                return extract_read_writes(
                    self.make_loader(),
                    self.get_size(),
                ).reads

    def get_read_names(self) -> OrderedSet[str]:
        return OrderedSet(self.inner_fn_opcount().read_buffers)

    def num_reads(self) -> int:
        return len(self.inner_fn_opcount().read_buffers)

    def get_reduction_size(self) -> Sequence[Expr]:
        raise NotImplementedError(
            f"get_reduction_size() is not implemented by {type(self)}!"
        )

    def get_reduction_type(self) -> str | None:
        raise NotImplementedError(
            f"get_reduction_type() is not implemented by {type(self)}!"
        )

    def constant_to_device(self, device: torch.device) -> IRNode:
        raise NotImplementedError(
            f"constant_to_device() is not implemented by {type(self)}!"
        )


def nop_loader_fn(idx: Expr | Sequence[Expr], *, dtype: torch.dtype) -> OpsValue:
    if dtype.is_floating_point:
        return ops.constant(float("nan"), dtype)
    else:
        return ops.constant(0, dtype)


@ir_dataclass
class Pointwise(Loops):
    def make_loader(self) -> Callable[[Sequence[Expr]], OpsValue]:
        # Make zero-element loops into a no-op
        if self.is_zero_elements():
            return partial(nop_loader_fn, dtype=self.dtype)

        return self.inner_fn

    def __str__(self) -> str:
        return self._to_str(("ranges",))

    __repr__ = __str__

    def get_reduction_size(self) -> Sequence[_IntLike]:
        return []

    def get_reduction_type(self) -> str | None:
        return None

    def store_output(
        self,
        output_name: str | None,
        indexer: Callable[[Sequence[Expr]], Never],
        vars: Sequence[Expr],
    ) -> None:
        loader = self.make_loader()
        return ops.store(output_name or "unnamed", indexer(vars), loader(vars))

    def constant_to_device(self, device: torch.device) -> IRNode:
        """Move this to a given device. Requires that all reads are to constants."""
        loader = self.make_loader()
        loader = patch.object(ConstantBuffer, "override_device", device)(loader)
        return Pointwise(
            device=device,
            dtype=self.dtype,
            inner_fn=loader,
            ranges=self.ranges,
        )


@ir_dataclass
class Scatter(Pointwise):
    output_indexer: Callable[[Sequence[Expr]], Expr]
    scatter_mode: StoreMode = None

    def constant_to_device(self, device: torch.device) -> IRNode:
        """Move this to a given device. Requires that all reads are to constants."""
        loader = self.make_loader()
        loader = patch.object(ConstantBuffer, "override_device", device)(loader)
        return Scatter(
            device=device,
            dtype=self.dtype,
            inner_fn=loader,
            ranges=self.ranges,
            output_indexer=self.output_indexer,
            scatter_mode=self.scatter_mode,
        )

    def inner_fn_free_symbols(self, unbacked_only: bool = False) -> OrderedSet[Symbol]:
        # output_indexer runs ops to compute the scatter index (e.g. the inlined
        # computation of an unrealized index tensor), which can use symbols.
        index = self._index(self.ranges)
        output_symbols = extract_free_symbols(
            self.output_indexer, index, unbacked_only=unbacked_only
        )
        return super().inner_fn_free_symbols(unbacked_only) | output_symbols

    def store_output(
        self,
        output_name: str | None,
        indexer: Callable[[Sequence[Expr]], Never],
        vars: Sequence[Expr],
    ) -> Any:
        loader = self.make_loader()
        if output_name is None:
            output_name = "unnamed"
        return ops.store(
            output_name,
            indexer(self.output_indexer(vars)),
            loader(vars),
            mode=self.scatter_mode,
        )


REDUCTION_COMBINE_FN: dict[str, Callable[..., OpsValue]] = {
    "any": ops_wrapper("logical_or"),
    "max": ops_wrapper("maximum"),
    "fmax": ops_wrapper("fmaximum"),
    "min": ops_wrapper("minimum"),
    "prod": ops_wrapper("mul"),
    "sum": ops_wrapper("add"),
    "dot": ops_wrapper("add"),
    "xor_sum": ops_wrapper("bitwise_xor"),
}


def get_reduction_combine_fn(
    reduction_type: str, dtype: torch.dtype, arg_break_ties_left: bool = True
) -> Callable[..., object]:
    if reduction_type in REDUCTION_COMBINE_FN:
        combine_fn = REDUCTION_COMBINE_FN[reduction_type]

        if (
            config.strict_signed_zero
            and reduction_type in ("max", "min")
            and is_float_dtype(dtype)
        ):

            def strict_signed_zero_combine_fn(a: object, b: object) -> OpsValue:
                value = combine_fn(a, b)
                return ops.where(ops.eq(a, b), b, value)

            return strict_signed_zero_combine_fn

        return combine_fn

    elif reduction_type in (
        "argmax",
        "argmin",
        "argmax_value",
        "argmin_value",
        "argmax_with_value",
        "argmin_with_value",
    ):

        def argmax_combine_fn(
            a: tuple[object, object], b: tuple[object, object]
        ) -> tuple[OpsValue, OpsValue]:
            a_value, a_index = a
            b_value, b_index = b

            if reduction_type in ("argmin", "argmin_value", "argmin_with_value"):
                mask = ops.lt(a_value, b_value)
            else:
                mask = ops.gt(a_value, b_value)

            equal = ops.eq(a_value, b_value)
            if is_float_dtype(dtype):
                a_isnan = ops.ne(a_value, a_value)
                b_isnan = ops.ne(b_value, b_value)
                mask = ops.logical_or(mask, ops.gt(a_isnan, b_isnan))
                equal = ops.logical_or(equal, ops.logical_and(a_isnan, b_isnan))

            tie = (
                ops.lt(a_index, b_index)
                if arg_break_ties_left
                else ops.gt(a_index, b_index)
            )
            mask = ops.logical_or(mask, ops.logical_and(equal, tie))
            return (
                ops.where(mask, a_value, b_value),
                ops.where(mask, a_index, b_index),
            )

        return argmax_combine_fn

    elif reduction_type == "welford_combine":

        def welford_combine_fn(
            a: tuple[OpsValue, OpsValue, OpsValue],
            b: tuple[OpsValue, OpsValue, OpsValue],
        ) -> tuple[OpsValue, OpsValue, OpsValue]:
            a_mean, a_m2, a_weight = a
            b_mean, b_m2, b_weight = b

            # Guard against inf - inf = NaN when both means are infinite and
            # equal. This occurs during FP16/BF16 LayerNorm when inputs
            # overflow to inf.
            delta = ops.where(
                ops.logical_and(ops.isinf(a_mean), ops.eq(a_mean, b_mean)),
                ops.constant(0.0, torch.float32),
                b_mean - a_mean,
            )
            new_weight = a_weight + b_weight
            w2_over_w = b_weight / new_weight
            return (
                a_mean + delta * w2_over_w,
                a_m2 + b_m2 + delta * delta * a_weight * w2_over_w,
                new_weight,
            )

        return welford_combine_fn

    else:
        raise NotImplementedError(f"unknown reduction_type={reduction_type}")


class AlignedSplit(NamedTuple):
    """
    A split of a multi-dim reduction at a dim boundary
    (Reduction._split_reduction_ranges): the first stage reduces over
    inner_ranges for each index of [*ranges, *outer_ranges].
    """

    # a prefix of the reduction dims plus the chunk count of the boundary dim
    outer_ranges: list[Integer]
    # the chunk size of the boundary dim plus the remaining dims
    inner_ranges: list[Integer]
    boundary_size: Integer
    # the reduction dims were permuted so the dense dim is reduced innermost
    perm: list[int] | None

    @property
    def split(self) -> Integer:
        return sympy_product(self.outer_ranges)

    @property
    def need_mask(self) -> bool:
        # the last chunk is partial unless the chunks cover the dim exactly
        return self.outer_ranges[-1] * self.inner_ranges[0] != self.boundary_size

    def map_index(
        self,
        num_ranges: int,
        index: Sequence[Expr],
        reduction_index: Sequence[Expr],
    ) -> tuple[list[Expr], list[Expr], OpsValue | None]:
        """
        Map an index of the first stage to the original reduction's index,
        plus the mask of the boundary dim's tail (None when no chunk
        overshoots it).
        """
        outer = index[num_ranges:]
        boundary = self.inner_ranges[0] * outer[-1] + reduction_index[0]
        reduction = [*outer[:-1], boundary, *reduction_index[1:]]
        if self.perm is not None:
            permuted = reduction
            reduction = [sympy.S.Zero] * len(permuted)
            for j, i in enumerate(self.perm):
                reduction[i] = permuted[j]
        mask = None
        if self.need_mask:
            index_dtype = dtype_from_size(self.boundary_size)
            mask = ops.lt(
                ops.index_expr(boundary, index_dtype),
                ops.index_expr(self.boundary_size, index_dtype),
            )
        return list(index[:num_ranges]), reduction, mask

    def wrap_loader(
        self,
        loader: Callable[..., OpsValue],
        num_ranges: int,
        default: _NumLike | Sequence[_NumLike],
    ) -> Callable[..., OpsValue]:
        def wrapper_fn(
            index: Sequence[Expr], reduction_index: Sequence[Expr]
        ) -> OpsValue:
            new_index, new_reduction_index, mask = self.map_index(
                num_ranges, index, reduction_index
            )
            if mask is None:
                return loader(new_index, new_reduction_index)
            return ops.masked(
                mask, lambda: loader(new_index, new_reduction_index), default
            )

        return wrapper_fn


def grid_split_chunk(extent: _IntLike, split: _IntLike) -> Expr:
    """Compute ceil(extent / split) without overflowing for positive extents."""
    return FloorDiv(extent - 1, split) + 1


@ir_dataclass
class Reduction(Loops):
    r"""IR node representing a reduction over one or more iteration dimensions."""

    reduction_ranges: Sequence[_IntLike]
    reduction_type: ReductionType
    # self.dtype represents the dst dtype
    src_dtype: torch.dtype
    reduction_hint: ReductionHint
    # Exact eager tile; rblock 1 is the split final stage.
    strict_reduction_multirow: bool = False
    strict_reduction_rblock: int | None = None

    def __str__(self) -> str:
        return self._to_str(("ranges", "reduction_ranges", "reduction_type"))

    __repr__ = __str__

    @cache_on_self_and_args("Reduction")
    def get_free_symbol_uses(self, unbacked_only: bool = False) -> OrderedSet[Symbol]:
        return super().get_free_symbol_uses(unbacked_only) | OrderedSet().union(
            *(get_free_symbols(e, unbacked_only) for e in self.reduction_ranges)
        )

    def get_reduction_size(self) -> Sequence[_IntLike]:
        return self.reduction_ranges

    def get_reduction_type(self) -> str | None:
        return self.reduction_type

    def store_reduction(
        self,
        output_name: str | None,
        indexer: Callable[[Sequence[Expr]], Never],
        vars: Sequence[Expr],
        reduction_vars: Sequence[Symbol],
    ) -> None:
        value = ops.reduction(
            self.dtype,
            self.src_dtype,
            self.reduction_type,
            self.inner_fn(vars, reduction_vars),
        )
        ops.store_reduction(output_name or "unnamed", indexer(vars), value)

    def index_length(self) -> int:
        return len(self.ranges) + len(self.reduction_ranges)

    def inner_fn_args(self) -> Sequence[Sequence[Expr]]:
        index = self._index(self.ranges)
        rindex = self._index(self.reduction_ranges, SymT.R0_INDEX)
        return (index, rindex)

    def inner_fn_free_symbols(self, unbacked_only: bool = False) -> OrderedSet[Symbol]:
        index = self._index(self.ranges)
        rindex = self._index(self.reduction_ranges, SymT.R0_INDEX)
        return extract_free_symbols(
            self.inner_fn, index, rindex, unbacked_only=unbacked_only
        )

    def constant_to_device(self, device: torch.device) -> IRNode:
        """Move this to a given device. Requires that all reads are to constants."""
        loader = self.make_loader()
        loader = patch.object(ConstantBuffer, "override_device", device)(loader)
        return Reduction(
            device=device,
            dtype=self.dtype,
            inner_fn=loader,
            ranges=self.ranges,
            reduction_ranges=self.reduction_ranges,
            reduction_type=self.reduction_type,
            src_dtype=self.src_dtype,
            reduction_hint=ReductionHint.DEFAULT,
            strict_reduction_multirow=self.strict_reduction_multirow,
            strict_reduction_rblock=self.strict_reduction_rblock,
        )

    @staticmethod
    def num_splits(
        device: torch.device,
        dst_dtype: torch.dtype,
        src_dtype: torch.dtype,
        inner_fn: Callable[_P, OpsValue],
        ranges: Sequence[_IntLike],
        reduction_ranges: Sequence[_IntLike],
        reduction_type: ReductionType | Literal["scan"],
        reduction_numel: Expr,
        input_node: IRNode | None = None,
    ) -> tuple[ReductionHint, _IntLike]:
        """
        Choose the reduction hint and split count from shape and input stride information.
        """
        # Use optimization_hint when all unbacked symbols have explicit hints,
        # otherwise fall back conservatively.
        exprs = [reduction_numel, sympy_product(ranges)]
        if not V.graph.sizevars.all_unbacked_explicitly_hinted(exprs):
            return ReductionHint.DEFAULT, 1
        reduction_numel_hint = V.graph.sizevars.optimization_hint(reduction_numel)
        numel = sympy_product(ranges)
        numel_hint = V.graph.sizevars.optimization_hint(numel)

        # The Triton backend adds REDUCE_TO_SINGLE_ELEMENT unconditionally if the
        # cooperative_reductions feature flag is enabled, but we should still use a
        # split scan if we don't actually do a cooperative reduction.
        should_reduce_to_single_element = V.graph.has_feature(
            device, BackendFeature.REDUCE_TO_SINGLE_ELEMENT
        ) and (
            not is_triton(device)
            or V.choices.should_use_cooperative_reduction(
                device, numel, reduction_numel
            )
        )
        arg_reduction_types = (
            "argmax",
            "argmin",
            "argmax_value",
            "argmin_value",
            "argmax_with_value",
            "argmin_with_value",
        )

        should_split = reduction_type == "scan" or (
            not should_reduce_to_single_element
            and reduction_type not in arg_reduction_types
            and config.split_reductions
        )

        if reduction_type == "dot":
            # Don't split when doing native matmul
            return ReductionHint.DEFAULT, 1

        props = DeviceProperties.create(device)
        num_sm = props.multi_processor_count
        min_elements_per_thread = 32
        if should_split:
            inner_reduction_splits: Callable[[int, int], int] = functools.partial(
                V.choices.reduction_split_factor, device, inner_reduction=True
            )
            outer_reduction_splits: Callable[[int, int], int] = functools.partial(
                V.choices.reduction_split_factor, device, inner_reduction=False
            )
        else:

            def inner_reduction_splits(
                reduction_numel_hint: int,
                numel_hint: int,
            ) -> int:
                return 1

            outer_reduction_splits = inner_reduction_splits

        # easy cases
        if numel_hint == 1:
            split = inner_reduction_splits(reduction_numel_hint, numel_hint)
            if split == 1:
                # No need to split.
                return ReductionHint.INNER, split
            # The reuse loader requires statically proven unit output ranges,
            # not merely an optimization hint of 1.
            if (
                input_node is not None
                and isinstance(input_node, TensorBox)
                and all(V.graph.sizevars.statically_known_equals(r, 1) for r in ranges)
            ):
                with allow_accessing_flexible_strides():
                    (
                        new_ranges,
                        new_reduction_ranges,
                    ) = extract_input_node_reduction_ranges(input_node)
                if new_ranges is not None and new_reduction_ranges is not None:
                    extracted_numel = sympy_product(new_ranges + new_reduction_ranges)
                    # Reuse changes iteration-space indexing; equal optimization
                    # hints cannot prove equal extents. A hint-only choice would
                    # need a guard, so require static equality to keep reuse guardless.
                    if V.graph.sizevars.statically_known_equals(
                        reduction_numel, extracted_numel
                    ):
                        log.debug(
                            "Use previous IRNode's range and reduction_ranges instead of split. "
                            "current ranges: %s, current reduction ranges: %s, current split: %d, "
                            "new ranges: %s, new reduction ranges: %s",
                            ranges,
                            reduction_ranges,
                            split,
                            new_ranges,
                            new_reduction_ranges,
                        )
                        # If the input_node or its dependent nodes are also Reduction nodes,
                        # use reduction_sizes of this node or its dependent nodes directly.
                        return ReductionHint.INNER, -1
            return ReductionHint.INNER, split
        if (
            reduction_numel_hint <= min_elements_per_thread
            or numel_hint >= num_sm * 2 * 32
        ):
            return ReductionHint.DEFAULT, 1

        r = Reduction(
            device=device,
            dtype=dst_dtype,
            inner_fn=inner_fn,
            ranges=ranges,
            reduction_ranges=reduction_ranges,
            reduction_type=reduction_type if reduction_type != "scan" else "sum",
            src_dtype=src_dtype,
            reduction_hint=ReductionHint.DEFAULT,
        )

        def stride_of(layout: OutputSpec) -> Sequence[Expr] | None:
            if isinstance(layout, Layout):
                return layout.stride_hint()
            return getattr(layout, "stride", None)

        def get_read_indices(r: Reduction) -> tuple[Sequence[Expr], bool]:
            device = r.get_device()
            if device is None:
                raise AssertionError("Expected device is not None")
            cb = ComputedBuffer(
                name=None,
                layout=FlexibleLayout(
                    device=device,
                    dtype=r.get_dtype(),
                    size=r.get_size(),
                ),
                data=r,
            )
            read_writes = cb.get_read_writes()
            # try finding the full size producer
            # TODO this will fail for something like ((1, N) * (N, 1)).sum()
            # this would also possibly be wrong for producers with the different contiguity but we hope those cases are rare
            if read_writes.range_vars is None:
                raise AssertionError("Expected read_writes.range_vars is not None")
            range_vars = [
                var
                for var in read_writes.range_vars
                if isinstance(var, Expr) and not isinstance(var, sympy.Number)
            ]
            (_, reduction_vars), _ = dependencies.index_vars_squeeze(
                r.get_size(), r.get_reduction_size()
            )
            reduction_vars = [
                var
                for var in reduction_vars
                if isinstance(var, Expr) and not isinstance(var, sympy.Number)
            ]
            indices = []
            broadcasted_reduction_indices = []
            changed = False
            for md in sorted(read_writes.reads, key=lambda x: x.name):
                free_symbols = md.index.free_symbols
                is_full_size_read = all(var in free_symbols for var in range_vars)
                # Prefer full-size reads, but fall back to reads that still
                # vary across the reduction.  Missing reduction vars are
                # zero-stride broadcasts, not proof of an inner reduction.
                is_broadcasted_reduction_read = not is_full_size_read and any(
                    var in free_symbols for var in reduction_vars
                )
                if is_full_size_read:
                    indices.append(md.index)
                elif is_broadcasted_reduction_read:
                    broadcasted_reduction_indices.append(md.index)
                if is_full_size_read or is_broadcasted_reduction_read:
                    if md.name in V.graph.name_to_buffer:
                        buf = V.graph.name_to_buffer[md.name]
                        # hint read: comparing pre- vs post-freeze strides
                        original_stride = stride_of(buf.layout)
                        buf.decide_layout()
                        if stride_of(buf.layout) != original_stride:
                            changed = True
            return indices or broadcasted_reduction_indices, changed

        indices, changed = get_read_indices(r)
        if changed:
            indices, _ = get_read_indices(r)

        if len(indices) == 0:
            # TODO determine splits when all inputs are broadcast
            return ReductionHint.DEFAULT, 1

        (_, reduction_vars), ranges1 = dependencies.index_vars_squeeze(
            r.get_size(), r.get_reduction_size()
        )
        num_outer = 0
        num_inner = 0
        for i in indices:
            j = V.graph.sizevars.simplify_with_ranges(i, ranges1)
            strides = V.graph.sizevars.stride_hints(
                j, reduction_vars, list(ranges1.keys())
            )
            # A read that doesn't move over the first reduction steps (e.g. a
            # per-group mask broadcast within each group) abstains instead of
            # voting OUTER. Step 1 alone is not enough: x.t() repeat-interleaved
            # by 2 doesn't move at step 1 but jumps a full row at step 2.
            zero = dict.fromkeys(ranges1, sympy.S.Zero)
            if all(s == 0 for s in strides) and all(
                sympy_subs(j, {**zero, v: 2}) == sympy_subs(j, zero)
                for v in reduction_vars
            ):
                continue
            # A 0 stride does not make a reduction contiguous.
            # This can happen when the reduction ranges contains a 1.
            outer = all(s == 0 or s > 1 for s in strides)
            if outer:
                num_outer += 1
            else:
                num_inner += 1
        if num_inner > num_outer:
            return ReductionHint.INNER, inner_reduction_splits(
                reduction_numel_hint, numel_hint
            )
        else:
            return ReductionHint.OUTER, outer_reduction_splits(
                reduction_numel_hint, numel_hint
            )

    @staticmethod
    def _unroll_reduction_fn(
        inner_fn: Callable[[Sequence[_IntLike], Sequence[_IntLike]], OpsValue],
        reduction_ranges: Sequence[_IntLike],
        reduction_type: str,
        src_dtype: torch.dtype,
    ) -> Callable[[Sequence[_IntLike]], OpsValue]:
        """Convert inner_fn from a reduction to an pointwise"""
        reduction_ranges = V.graph.sizevars.guard_int_seq(reduction_ranges)

        combine_fn = get_reduction_combine_fn(reduction_type, src_dtype)

        def fn(index: Sequence[_IntLike]) -> Any:
            return functools.reduce(
                combine_fn,
                (
                    value_fn(index, rindex)
                    for rindex in itertools.product(
                        *[range(x) for x in reduction_ranges]
                    )
                ),
            )

        value_fn: Callable[[Sequence[_IntLike], Sequence[_IntLike]], Any]
        if reduction_type in (
            "argmin",
            "argmax",
            "argmin_value",
            "argmax_value",
            "argmin_with_value",
            "argmax_with_value",
        ):
            flatten_index = _fixed_indexer(
                reduction_ranges,
                FlexibleLayout.contiguous_strides(reduction_ranges),
            )

            def value_fn(
                index: Sequence[_IntLike], rindex: Sequence[_IntLike]
            ) -> tuple[OpsValue, OpsValue]:
                rindex = [sympy.expand(i) for i in rindex]
                value = inner_fn(index, rindex)
                if isinstance(value, tuple):
                    return value
                return (
                    value,
                    ops.index_expr(flatten_index(rindex), torch.int64),
                )

            if reduction_type in ("argmin_with_value", "argmax_with_value"):
                return fn
            if reduction_type in ("argmin_value", "argmax_value"):
                return lambda index: fn(index)[0]
            return lambda index: fn(index)[1]
        else:
            value_fn = inner_fn
            return fn

    _STRIDED_UNROLL_MIN_CONTIGUOUS_RUN = 8
    _STRIDED_UNROLL_MAX_DIRECT_BYTES = 64
    # Ops whose unrolled PTX/libdevice expansions increase register pressure
    # enough to spill vs a reduction kernel.
    # TODO: replace this name list with a cost/register-pressure gate; some
    # libdevice ops such as lgamma (K>=16) and tan (K=32) can also spill.
    _STRIDED_UNROLL_BLOCKED_OPS = ("sin", "cos", "pow")

    @classmethod
    def _should_unroll_strided_reduction(
        cls,
        device: torch.device,
        dst_dtype: torch.dtype,
        src_dtype: torch.dtype,
        inner_fn: Callable[..., OpsValue],
        ranges: Sequence[_IntLike],
        reduction_ranges: Sequence[_IntLike],
        reduction_type: ReductionType,
        reduction_numel: int,
    ) -> bool:
        """Whether a small strided or gathered reduction should unroll into a pointwise kernel.

        Example:
            x[T, K, D].sum(1) (bf16, K<=32, D>=8)  True   K strided by D
            x[T, K, 256, 4].sum(1) (bf16, K<=32)   True   contiguous run 1024 >= 8
            x[T, K, D].sum(1) (fp32, K<=16, D>=8)  True   16 * 4 = 64 bytes
            x[T, K, D].sum(1) (fp32, K=24, D>=8)   False  24 * 4 > 64 bytes
            x[T, K, D].sum(1) (int64, K=16, D>=8)  False  16 * 8 > 64 bytes
            x[T, K, 3].sum(1)                      False  contiguous run 3 < 8
            rows[idx[T, K]].sum(1) (K<=32, D>=8)   True   K gathered
            rows_fp32[idx[T, K]].sum(1) (K=32)     True   gathers have no byte cap
            (t[idx[T], None] + x_fp64).sum(1)      False  t ignores K; 32 * 8 > 64
            (x * s[T, K, None]).sum(1)             True   s ignores D: no vote
            x[T, K, D].sin().sum(1)                False  sin, cos, pow: heavy ops
            x_bf16.sum(1), no fp32 upcast          False  adds in bf16
            y[N, K].sum(-1)                        False  K contiguous
            x.transpose(0, 2).sum(1)               False  D strided
            (x.transpose(0, 2) * w[K, D]).sum(1)   False  bulk x is D-strided
            y = x * 2; return y, y.sum(1)          False  y is computed in graph
        """
        # Triton reductions accumulate bf16/fp16 in fp32. Without
        # codegen_upcast_to_fp32, the unrolled sum would add K values in bf16/fp16.
        if (
            not config.triton.codegen_upcast_to_fp32
            and src_dtype in (torch.float16, torch.bfloat16)
            and reduction_type in ("sum", "prod")
        ):
            return False

        reduction = Reduction(
            device=device,
            dtype=dst_dtype,
            inner_fn=inner_fn,
            ranges=ranges,
            reduction_ranges=reduction_ranges,
            reduction_type=reduction_type,
            src_dtype=src_dtype,
            reduction_hint=ReductionHint.DEFAULT,
        )

        used_ops = reduction.inner_fn_opcount().used_ops
        if any(op in used_ops for op in cls._STRIDED_UNROLL_BLOCKED_OPS):
            return False

        (raw_range_vars, raw_reduction_vars), var_ranges = (
            dependencies.index_vars_squeeze(
                reduction.get_size(), reduction.get_reduction_size()
            )
        )

        # Size-1 dims come back as the constant 0.
        range_vars = [
            var for var in raw_range_vars if not isinstance(var, sympy.Number)
        ]
        reduction_vars = [
            var for var in raw_reduction_vars if not isinstance(var, sympy.Number)
        ]
        if not range_vars or not reduction_vars:
            return False

        # Track which indirect_indexing symbols depend on reduction_vars so a
        # gather counts as moving along K only when its own index expression does.
        class _KDepRecordLoadStore(dependencies.RecordLoadStore):
            def __init__(self) -> None:
                super().__init__(var_ranges, normalize=False)
                self.k_symbols: OrderedSet[sympy.Symbol] = OrderedSet(reduction_vars)
                self.k_vars: OrderedSet[str] = OrderedSet()

            def _depends_on_k(self, obj: Any) -> bool:
                if isinstance(obj, str):
                    return obj in self.k_vars
                if isinstance(obj, sympy.Expr):
                    return any(sym in self.k_symbols for sym in obj.free_symbols)
                return False

            def load(self, name: str, index: sympy.Expr) -> Any:
                result = super()._default("load", (name, index), {})
                if self._depends_on_k(index) and isinstance(result, str):
                    self.k_vars.add(result)
                return result

            def masked(self, mask: Any, body: Callable[[], Any], other: Any) -> Any:
                body_uses_k = False

                def tracked_body() -> Any:
                    nonlocal body_uses_k
                    val = body()
                    body_uses_k = any(
                        self._depends_on_k(v) for v in pytree.tree_leaves(val)
                    )
                    return val

                result = super()._default("masked", (mask, tracked_body, other), {})
                if body_uses_k or self._depends_on_k(mask) or self._depends_on_k(other):
                    for var in pytree.tree_leaves(result):
                        if isinstance(var, str):
                            self.k_vars.add(var)
                return result

            def indirect_indexing(self, *args: Any, **kwargs: Any) -> sympy.Symbol:
                sym = super().indirect_indexing(*args, **kwargs)
                index_var = args[0] if args else kwargs.get("index_var")
                if self._depends_on_k(index_var):
                    self.k_symbols.add(sym)
                return sym

            def _default(
                self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]
            ) -> Any:
                result = super()._default(name, args, kwargs)
                if any(
                    self._depends_on_k(v) for v in pytree.tree_leaves((args, kwargs))
                ):
                    for var in pytree.tree_leaves(result):
                        if isinstance(var, str):
                            self.k_vars.add(var)
                return result

        # Read at the producers' current strides. No decide_layout() here: this
        # check must not freeze a producer's layout.
        rw = _KDepRecordLoadStore()
        with (
            V.set_ops_handler(rw),
            patch.object(FlexibleLayout, "allow_indexing", True),
        ):
            reduction.inner_fn(raw_range_vars, raw_reduction_vars)
        reads = rw.parent_handler._reads  # type: ignore[attr-defined]

        innermost = range_vars[-1]
        coalesced = False
        max_direct_itemsize = 0
        for dep in reads:
            if not isinstance(dep, dependencies.MemoryDep):
                continue

            index = V.graph.sizevars.simplify_with_ranges(dep.index, var_ranges)
            if innermost not in index.free_symbols:
                continue

            # A read contiguous along K (stride 1) stays a reduction. A gather's
            # K stride is 0, so it passes.
            strides = V.graph.sizevars.stride_hints(
                index, reduction_vars, list(var_ranges)
            )
            if any(abs(stride) == 1 for stride in strides):
                return False

            # Broadcast operands (direct w[D] or a gather whose index ignores K)
            # do not vote on unrolling.
            if not any(sym in rw.k_symbols for sym in index.free_symbols):
                continue

            is_full_bulk = False
            if not dep.is_indirect():
                # A direct producer realized in this graph would fuse into the
                # reduction kernel but stays separate next to an unrolled sum.
                # Indirectly gathered ComputedBuffers stay separate either way.
                buf = V.graph.try_get_buffer(dep.name)
                if isinstance(buf, ComputedBuffer):
                    return False

                # Only full-size bulk reads count toward the per-output byte budget;
                # small broadcast weights (e.g. w_fp32[K, D]) do not cap bf16 data.
                is_full_bulk = all(var in index.free_symbols for var in range_vars)
                if buf is not None and is_full_bulk:
                    max_direct_itemsize = max(
                        max_direct_itemsize, buf.get_dtype().itemsize
                    )

            # Length of the contiguous output run this load reads back to back
            # (e.g. 1024 for x[T, K, 256, 4], 3 for x[T, K, 3]).
            run = 1
            for var in reversed(range_vars):
                if V.graph.sizevars.stride_hints(index, [var], list(var_ranges)) != [
                    run
                ]:
                    break
                run *= V.graph.sizevars.optimization_hint(var_ranges[var], fallback=0)

            if run >= cls._STRIDED_UNROLL_MIN_CONTIGUOUS_RUN:
                coalesced = True
            elif is_full_bulk:
                # A D-strided full-size read stays a reduction even alongside a
                # contiguous broadcast weight (e.g. w[K, D]).
                return False

        if not coalesced:
            return False

        # Cap direct reads per output to avoid register spills vs persistent
        # reductions (even when the reduction also gathers). Gathers themselves
        # stay unrolled up to the config cap.
        if reduction_numel * max_direct_itemsize > cls._STRIDED_UNROLL_MAX_DIRECT_BYTES:
            return False

        return True

    @classmethod
    # pyrefly: ignore [bad-override]
    def create(
        cls,
        device: torch.device,
        dst_dtype: torch.dtype,
        src_dtype: torch.dtype,
        inner_fn: Callable[..., Any],
        ranges: Sequence[_IntLike],
        reduction_ranges: Sequence[_IntLike],
        reduction_type: ReductionType,
        reduction_hint: ReductionHint = ReductionHint.DEFAULT,
        input_node: IRNode | None = None,
        *,
        strict_reduction: bool = False,
        allow_split: bool = True,
    ) -> TensorBox:
        """
        Create a reduction node. May split the reduction to multiple layers to expose
        more parallelism.
        """
        reduction_numel = V.graph.sizevars.simplify(sympy_product(reduction_ranges))

        if reduction_numel == 0:
            # N.B. This is a hack to generate the literal of the given type
            # Ideally, we should be fixing `def constant` in triton.py
            # but it breaks due to hardcoded dtypes in other places
            def py_cnst(val: object) -> bool | float | int:
                if dst_dtype == torch.bool:
                    return bool(val)
                elif dst_dtype.is_floating_point:
                    if not isinstance(val, SupportsFloat):
                        raise AssertionError(type(val))
                    return float(val)
                else:
                    if not isinstance(val, SupportsInt):
                        raise AssertionError(type(val))
                    return int(val)

            rtypes_to_inits = {
                "sum": py_cnst(0),
                "xor_sum": py_cnst(0),
                "prod": py_cnst(1),
                "any": py_cnst(0),
                # "all" is desugared to `!any(!val)`
            }

            if reduction_type not in rtypes_to_inits:
                raise AssertionError(
                    f"{reduction_type} not supported for zero-dimension tensors!"
                )

            def const_fn(index: int) -> OpsValue:
                return ops.constant(rtypes_to_inits[reduction_type], dst_dtype)

            return Pointwise.create(
                device=device,
                dtype=src_dtype,
                inner_fn=const_fn,
                ranges=list(ranges),
            )

        strict_split = None
        strict_reduction_multirow = False
        strict_reduction_rblock = None
        if strict_reduction and reduction_hint in (
            ReductionHint.DEFAULT,
            ReductionHint.INNER,
        ):
            num_outputs = sympy_product(ranges)
            if V.graph.sizevars.all_unbacked_explicitly_hinted(
                [reduction_numel, num_outputs]
            ):
                guarded_reduction_numel = V.graph.sizevars.guard_int(reduction_numel)
                vector_size = inner_tree_plan.vec_size(src_dtype.itemsize)
                num_batches_ub = ceildiv(guarded_reduction_numel, 32 * vector_size)
                int32_max = 2**31 - 1
                indexing_safe = (
                    guarded_reduction_numel <= int32_max
                    and V.graph.sizevars.evaluate_expr(
                        sympy.And(
                            sympy.Gt(num_outputs, 0),
                            sympy.Le(num_outputs, int32_max),
                            sympy.Le(num_outputs * num_batches_ub, int32_max),
                        ),
                        fallback_value=False,
                    )
                )
                if indexing_safe:
                    strict_split = 1
                    strict_reduction_multirow = (
                        guarded_reduction_numel
                        <= vector_size * inner_tree_plan._K_MULTIROW_MAX_LOADS
                    )
                    if strict_reduction_multirow:
                        num_loads = ceildiv(guarded_reduction_numel, vector_size)
                        num_loads = 1 << (num_loads - 1).bit_length()
                        strict_reduction_rblock = num_loads * vector_size
                    else:
                        params = inner_tree_plan.compute_inner_tree_params(
                            guarded_reduction_numel,
                            1,
                            vector_size,
                        )
                        strict_reduction_rblock = params.batch_total_elements
                        if (
                            params.num_batches > inner_tree_plan._K_TWO_KERNEL_THRESHOLD
                            and guarded_reduction_numel % strict_reduction_rblock == 0
                        ):
                            strict_split = params.num_batches
        strict_reduction = strict_split is not None

        if strict_reduction_multirow:
            if strict_reduction_rblock is None:
                raise AssertionError(
                    "strict multirow reduction requires a reduction block"
                )
            actual_reduction_numel = reduction_numel
            original_inner_fn = inner_fn
            default = cls.default_value(reduction_type, dst_dtype)

            def padded_inner_fn(
                index: Sequence[Symbol], reduction_index: Sequence[Symbol]
            ) -> OpsValue:
                (rindex,) = reduction_index

                index_dtype = dtype_from_size(actual_reduction_numel)
                mask = ops.lt(
                    ops.index_expr(rindex, index_dtype),
                    ops.index_expr(actual_reduction_numel, index_dtype),
                )
                body = functools.partial(original_inner_fn, index, reduction_index)
                return ops.masked(mask, body, default)

            inner_fn = cast(Callable[..., Any], padded_inner_fn)
            reduction_ranges = [sympy.Integer(strict_reduction_rblock)]
            reduction_numel = sympy.Integer(strict_reduction_rblock)

        if reduction_numel == 1 and not strict_reduction:
            # this reduction is actually a pointwise op
            if reduction_type in ("argmin", "argmax"):

                def fn(index: int) -> OpsValue:
                    return ops.constant(0, dst_dtype)

            else:

                def fn(index: int) -> OpsValue:
                    reduction_index = [sympy.S.Zero for _ in reduction_ranges]
                    return inner_fn(index, reduction_index)

            return Pointwise.create(
                device=device, dtype=dst_dtype, inner_fn=fn, ranges=ranges
            )

        if (
            isinstance(reduction_numel, Integer)
            and (sympy_product(ranges) != 1 or is_gpu(device.type))
            and reduction_type != "dot"
            and not strict_reduction
            and (
                int(reduction_numel) < config.unroll_reductions_threshold
                or (
                    config.unroll_reductions_threshold > 1
                    # The check reads the output's contiguous run, which changes with batch size.
                    and not config.batch_invariant
                    and int(reduction_numel) <= config.unroll_outer_reductions_max_numel
                    and is_gpu(device.type)
                    and is_triton(device)
                    and cls._should_unroll_strided_reduction(
                        device,
                        dst_dtype,
                        src_dtype,
                        inner_fn,
                        ranges,
                        reduction_ranges,
                        reduction_type,
                        int(reduction_numel),
                    )
                )
            )
        ):
            # When native matmul, don't unroll the dot reduction.

            # NB: This works around https://github.com/pytorch/pytorch/issues/140457
            # since turning reductions into pointwise ops can exacerbate this problem
            return Pointwise.create(
                device=device,
                dtype=dst_dtype,
                inner_fn=cls._unroll_reduction_fn(
                    inner_fn, reduction_ranges, reduction_type, src_dtype
                ),
                ranges=ranges,
            )

        # triton doesn't support reduce to single element well, so break it up
        if strict_split is None:
            hint, split = cls.num_splits(
                device,
                dst_dtype,
                src_dtype,
                inner_fn,
                ranges,
                reduction_ranges,
                reduction_type,
                reduction_numel,
                input_node,
            )
        else:
            hint, split = ReductionHint.INNER, strict_split

        def _maybe_increase_split(split: int) -> int:
            # don't apply min_num_split constraint for static shape case.
            if _is_static(reduction_numel):
                return split
            if split > 1:
                return max(split, config.min_num_split)
            else:
                return split

        if strict_split is None:
            split = _maybe_increase_split(split)
        if not allow_split:
            split = 1

        # intermediate reduction in split can contain complex indexing,
        # and num_splits will fail to correctly set the hint
        # reuse the passed hint if available
        if reduction_hint == ReductionHint.DEFAULT:
            reduction_hint = hint
        if split == -1:
            if input_node is None:
                raise AssertionError("Expected input_node is not None")
            with allow_accessing_flexible_strides():
                new_ranges, new_reduction_ranges = extract_input_node_reduction_ranges(
                    input_node
                )
            if new_ranges is None:
                raise AssertionError("Expected new_ranges is not None")
            if new_reduction_ranges is None:
                raise AssertionError("Expected new_reduction_ranges is not None")
            return cls.create_multilayer_existing_ranges(
                device,
                dst_dtype,
                src_dtype,
                inner_fn,
                ranges,
                reduction_ranges,
                new_ranges,
                new_reduction_ranges,
                reduction_type,
                reduction_hint,
            )
        elif split > 1:
            # triton doesn't support reduce to single element well, so break it up
            out = cls.create_multilayer(
                device,
                dst_dtype,
                src_dtype,
                inner_fn,
                ranges,
                reduction_ranges,
                reduction_type,
                split,
                reduction_hint,
                input_node,
                strict_reduction=strict_reduction,
            )

            # Find the reduction that get split
            split_reduction = None
            if config.triton.mix_order_reduction and isinstance(out, TensorBox):

                def _find_split_reduction(
                    cur_node: TensorBox,
                ) -> ComputedBuffer | None:
                    read_names = cur_node.get_read_names()
                    if len(read_names) != 1:
                        return None

                    bufname = next(iter(read_names))
                    if bufname not in V.graph.name_to_buffer:
                        return None
                    buf = V.graph.name_to_buffer[bufname]
                    if not isinstance(buf, ComputedBuffer):
                        return None

                    if buf.data.get_reduction_type() is None:
                        raise AssertionError(
                            "Expected buf.data.get_reduction_type() is not None"
                        )

                    return buf

                split_reduction = _find_split_reduction(out)
                if (
                    split_reduction is not None
                    and split_reduction._grid_split_factor is not None
                ):
                    split_reduction = None

            if split_reduction:
                # If a reduction is split to more than 2 layers,
                # say there are 3 layers,
                # we always have the correct setting for layer1 (top layer).
                # The setting on layer2 may be incorrect but it's fine
                # since they are never get used.
                # TODO: should we skip setting these fields for layer2
                if not isinstance(split_reduction.data, Reduction):
                    raise AssertionError(f"{type(split_reduction.data)}")
                split_reduction._split_size = split_reduction.data.reduction_ranges[0]
                split_reduction._original_inner_fn = inner_fn
                split_reduction._original_ranges = ranges
                split_reduction._original_reduction_ranges = reduction_ranges
            return out

        out = TensorBox.create(
            Reduction(
                device=device,
                dtype=dst_dtype,
                inner_fn=inner_fn,
                ranges=ranges,
                reduction_ranges=reduction_ranges,
                reduction_type=reduction_type,
                src_dtype=src_dtype,
                reduction_hint=reduction_hint,
                strict_reduction_multirow=strict_reduction_multirow,
                strict_reduction_rblock=strict_reduction_rblock,
            )
        )
        return out

    @staticmethod
    def default_accumulator(
        reduction_type: str, dtype: torch.dtype
    ) -> _NumLike | Sequence[_NumLike]:
        if reduction_type in (
            "max",
            "fmax",
            "argmax",
            "argmax_value",
            "argmax_with_value",
        ):
            if is_float_dtype(dtype):
                return float("-inf")
            elif is_boolean_dtype(dtype):
                return False
            else:
                return torch.iinfo(dtype).min
        if reduction_type in ("min", "argmin", "argmin_value", "argmin_with_value"):
            if is_float_dtype(dtype):
                return float("inf")
            elif is_boolean_dtype(dtype):
                return True
            else:
                return torch.iinfo(dtype).max

        zero = False if is_boolean_dtype(dtype) else 0
        one = True if is_boolean_dtype(dtype) else 1
        return {
            "sum": zero,
            "prod": one,
            "dot": zero,
            "xor_sum": zero,
            "any": zero,
            "welford_reduce": (zero, zero, zero),
            "welford_combine": (zero, zero, zero),
            "online_softmax_reduce": (float("-inf"), zero),
        }[reduction_type]

    @staticmethod
    def default_value(
        reduction_type: str, dtype: torch.dtype
    ) -> _NumLike | Sequence[_NumLike]:
        if reduction_type == "welford_reduce":
            return 0
        return Reduction.default_accumulator(reduction_type, dtype)

    @staticmethod
    def _multilayer_second_step_hint(
        split: _IntLike, numel_hint: int, reduction_hint: ReductionHint
    ) -> ReductionHint:
        if split == -1:
            return reduction_hint
        if split <= 512 and numel_hint <= 512 and reduction_hint == ReductionHint.OUTER:
            return ReductionHint.OUTER_TINY
        if (
            split <= 1024
            and numel_hint <= 256
            and reduction_hint == ReductionHint.OUTER
        ):
            return ReductionHint.OUTER_TINY

        return reduction_hint

    @classmethod
    def check_for_split_dense_dim_reindexing(
        cls, reduction_numel: _IntLike, input_node: IRNode | None
    ) -> int | None:
        """
        If we are reducing over the full tensor, and it is non-dense in the last dimension,
        reindex so we reduce over the dense dimension. initially just handle complete
        reduction case
        """
        if input_node is None:
            return None

        if not V.graph.sizevars.statically_known_equals(
            input_node.get_numel(), reduction_numel
        ):
            return None

        input_node.realize()
        try:
            # finalize layout
            as_storage_and_layout(input_node)
        except NotImplementedError:
            return None

        strides = input_node.get_stride()

        for i, s in enumerate(strides[:-1]):
            if V.graph.sizevars.statically_known_equals(s, 1):
                return i

        return None

    @classmethod
    def _multilayer_wrap_loader(
        cls,
        loader: Callable[..., OpsValue],
        reduction_ranges: Sequence[_IntLike],
        reduction_numel: _IntLike,
        split: _IntLike,
        block_size: _IntLike,
        default: _NumLike | Sequence[_NumLike],
        input_node: IRNode | None = None,
    ) -> Callable[..., object]:
        dense_index = cls.check_for_split_dense_dim_reindexing(
            reduction_numel, input_node
        )
        reindex = View.dynamic_reshape_indexer(
            reduction_ranges, [reduction_numel], dense_index
        )
        need_mask = not V.graph.sizevars.statically_known_true(
            sympy.Eq(Mod(reduction_numel, split), 0)
        )

        def wrapper_fn(
            index: Sequence[Symbol], reduction_index: Sequence[Symbol]
        ) -> OpsValue:
            (reduction_index,) = reduction_index
            *new_index, reduction_block = index
            indices = block_size * reduction_block + reduction_index

            def body() -> OpsValue:
                return loader(new_index, reindex([indices]))

            if need_mask:
                index_dtype = dtype_from_size(reduction_numel)
                mask = ops.lt(
                    ops.index_expr(indices, index_dtype),
                    ops.index_expr(reduction_numel, index_dtype),
                )
                return ops.masked(mask, body, default)
            else:
                return body()

        return wrapper_fn

    @classmethod
    def _dense_reduction_dim(
        cls, reduction_sizes: list[int], input_node: IRNode | None
    ) -> int | None:
        """
        The reduction dim to reduce innermost in a full reduction over
        input_node: its dense dim, mapped from the input's dims to the
        reduction dims (kept size-1 dims are not reduction dims). None when
        there is none or it is the last reduction dim already.
        """
        dense = cls.check_for_split_dense_dim_reindexing(
            sympy_product(reduction_sizes), input_node
        )
        if dense is None or input_node is None:
            return None
        input_size = input_node.get_size()
        if not all(_is_static(s) for s in input_size):
            return None
        input_sizes = [int(s) for s in input_size]
        if input_sizes == reduction_sizes:
            pos = dense
        else:
            # the non-unit dims appear in the same order on both sides
            input_dims = [i for i, s in enumerate(input_sizes) if s != 1]
            reduction_dims = [i for i, s in enumerate(reduction_sizes) if s != 1]
            if dense not in input_dims or [input_sizes[i] for i in input_dims] != [
                reduction_sizes[i] for i in reduction_dims
            ]:
                return None
            pos = reduction_dims[input_dims.index(dense)]
        return None if pos == len(reduction_sizes) - 1 else pos

    @classmethod
    def _flat_reduction_reads(
        cls,
        inner_fns: Sequence[Callable[..., Any]],
        ranges: Sequence[_IntLike],
        reduction_ranges: Sequence[_IntLike],
        input_node: IRNode | None,
    ) -> tuple[bool, list[str]]:
        """
        Whether inner_fns load with affine indices through the flattened
        reduction index (the reduced dims are row-major contiguous in every
        operand, so the flat split leaves at most the modulus of its masked
        tail in the kernel), and the buffers they read.
        """
        numel = sympy_product(reduction_ranges)
        dense = cls.check_for_split_dense_dim_reindexing(numel, input_node)
        reindex = View.dynamic_reshape_indexer(reduction_ranges, [numel], dense)

        def flat(index: Sequence[Expr], reduction_index: Sequence[Expr]) -> None:
            for fn in inner_fns:
                fn(index, reindex(reduction_index))

        with allow_accessing_flexible_strides():
            rw = dependencies.extract_read_writes(flat, ranges, [numel])
        var_ranges = rw.var_ranges or {}
        simplify = V.graph.sizevars.simplify_with_ranges
        reads = [dep for dep in rw.reads if isinstance(dep, dependencies.MemoryDep)]
        affine = all(is_affine_indexing(simplify(d.index, var_ranges)) for d in reads)
        return affine, list(dict.fromkeys(dep.name for dep in reads))

    @classmethod
    def _split_reduction_ranges(
        cls,
        device: torch.device,
        inner_fns: Sequence[Callable[..., Any]],
        ranges: Sequence[_IntLike],
        reduction_ranges: Sequence[_IntLike],
        split: _IntLike,
        input_node: IRNode | None = None,
    ) -> AlignedSplit | None:
        """
        Split reduction_ranges at a dim boundary, dividing the boundary dim
        into chunks, so that both layers of the split reduction index the
        input linearly instead of through a flattened reduction index. Picks
        the outer numel closest to split, preferring an even division (an
        uneven one needs a mask). Like the flat split, a full reduction over
        an input whose dense dim is not the last one reduces the dense dim
        innermost. Returns None when the flat split stays: the backend keeps
        it, a range is symbolic, there is one reduction dim, whose flat split
        is affine as it is, or the backend keeps it for reduced dims that are
        row-major contiguous in every operand. Reductions over the same ranges
        that read a common buffer take the decision of the first one lowered.
        """
        use_modular_indexing = functools.partial(
            V.choices.use_modular_indexing,
            device,
            numel=sympy_product([*ranges, *reduction_ranges]),
            reduction_numel=sympy_product(reduction_ranges),
        )
        if use_modular_indexing(kind="reduction"):
            return None
        if not all(_is_static(r) for r in [*reduction_ranges, split]):
            return None
        sizes = [int(r) for r in reduction_ranges]
        if sum(s != 1 for s in sizes) <= 1:
            return None
        if use_modular_indexing(kind="reduction_linear"):
            args = (inner_fns, ranges, reduction_ranges, input_node)
            keeps_flat, reads = cls._flat_reduction_reads(*args)
            # Reductions over the same ranges that read a common buffer split
            # alike, so that their first stages still fuse with each other and
            # join one mix-order kernel: the first one lowered decides.
            shape = (device, tuple(ranges), tuple(reduction_ranges))
            decided = V.graph.reductions_keeping_flat_split
            earlier = [decided[shape, r] for r in reads if (shape, r) in decided]
            keeps_flat = earlier[0] if earlier else keeps_flat
            for name in reads:
                decided[shape, name] = keeps_flat
            if keeps_flat:
                return None
        perm = None
        dense = cls._dense_reduction_dim(sizes, input_node)
        if dense is not None:
            perm = [i for i in range(len(sizes)) if i != dense] + [dense]
            sizes = [sizes[i] for i in perm]
        best: tuple[float, list[int], list[int]] | None = None
        prefix = 1
        for k, size in enumerate(sizes):
            uneven = min(max(round(int(split) / prefix), 1), size)
            for candidate in {*sympy.divisors(size), uneven}:
                # chunks of this size cover the dim with no empty chunk; the
                # last one is partial (masked) unless d * chunk == size
                chunk = ceildiv(size, candidate)
                d = ceildiv(size, chunk)
                inner = [chunk, *sizes[k + 1 :]]
                # Reduction.create unrolls tiny reductions into a pointwise,
                # which would no longer be a split reduction.
                if (
                    prefix * d == 1
                    or math.prod(inner) < config.unroll_reductions_threshold
                ):
                    continue
                uneven_penalty = 0.5 if d * chunk != size else 0.0
                score = abs(math.log(prefix * d / int(split))) + uneven_penalty
                if best is None or score < best[0]:
                    best = (score, [*sizes[:k], d], inner)
            prefix *= size
        if best is None:
            return None
        return AlignedSplit(
            [Integer(s) for s in best[1]],
            [Integer(s) for s in best[2]],
            Integer(sizes[len(best[1]) - 1]),
            perm,
        )

    @classmethod
    def _multilayer_wrap_loader_existing_ranges(
        cls,
        loader: Callable[[Sequence[Expr], Sequence[Expr]], OpsValue],
        original_ranges: Sequence[Expr],
        original_reduction_ranges: Sequence[Expr],
        new_ranges: Sequence[Integer],
        new_reduction_ranges: Sequence[Integer],
    ) -> Callable[[Sequence[Expr], Sequence[Expr]], OpsValue]:
        if not all(
            V.graph.sizevars.statically_known_equals(r, 1) for r in original_ranges
        ):
            raise AssertionError(
                f"Only enabled for statically unit output ranges, found {original_ranges=}"
            )
        reindex = View.dynamic_reshape_indexer(
            original_reduction_ranges, tuple(new_ranges) + tuple(new_reduction_ranges)
        )

        def wrapper_fn(
            merged_index: Sequence[Expr],
            new_reduction_index: Sequence[Expr],
        ) -> OpsValue:
            original_idx = merged_index[: len(original_ranges)]
            new_index = merged_index[len(original_ranges) :]
            return loader(
                original_idx,
                reindex(tuple(new_index) + tuple(new_reduction_index)),
            )

        return wrapper_fn

    @classmethod
    def create_multilayer_helper(
        cls,
        device: torch.device,
        dst_dtype: torch.dtype,
        src_dtype: torch.dtype,
        wrapper_fn: Callable[..., Any],
        original_ranges: Sequence[Expr],
        original_reduction_ranges: Sequence[Expr],
        new_ranges: list[Expr],
        new_reduction_ranges: list[Integer],
        reduction_type: ReductionType,
        split: _IntLike,
        reduction_hint: ReductionHint,
        strict_reduction: bool = False,
        *,
        split_first_stage: bool = True,
        grid_split: _IntLike | None = None,
    ) -> TensorBox:
        """
        Break a large reduction up into multiple smaller reductions
        recursively. With `grid_split`, stage 1 is built as is and tagged with
        the split factor (see create_multilayer_split_as_grid).
        """
        # triton will automatically compute reductions in fp32 if reducing over fp16/bf16
        # within the kernel. keep the intermediate in fp32 so as to keep the whole reduction
        # in fp32 and not reduce precision by breaking up the kernel into multiple layers
        intermediate_dtype = (
            dst_dtype
            if dst_dtype not in (torch.float16, torch.bfloat16)
            else torch.float
        )
        if grid_split is None:
            intermediate = Reduction.create(
                device,
                intermediate_dtype,
                src_dtype,
                wrapper_fn,
                new_ranges,
                new_reduction_ranges,
                reduction_type,
                reduction_hint,
                strict_reduction=strict_reduction,
                allow_split=split_first_stage,
            )
        else:
            intermediate = TensorBox.create(
                Reduction(
                    device=device,
                    dtype=intermediate_dtype,
                    inner_fn=wrapper_fn,
                    ranges=new_ranges,
                    reduction_ranges=new_reduction_ranges,
                    reduction_type=reduction_type,
                    src_dtype=src_dtype,
                    reduction_hint=reduction_hint,
                )
            )
        intermediate.realize()
        if grid_split is not None:
            stage1_buf = V.graph.name_to_buffer.get(intermediate.get_name())
            if not isinstance(stage1_buf, ComputedBuffer):
                raise AssertionError(
                    "split-as-grid stage-1 must realize to a ComputedBuffer, got "
                    f"{type(stage1_buf).__name__}"
                )
            stage1_buf._grid_split_factor = grid_split
        intermediate_loader = intermediate.make_loader()

        def intermediate_fn(
            index: Sequence[_IntLike], reduction_index: Sequence[_IntLike]
        ) -> OpsValue:
            return intermediate_loader([*index, *reduction_index])

        numel_hint = V.graph.sizevars.optimization_hint(sympy_product(original_ranges))
        reduction_hint = cls._multilayer_second_step_hint(
            split, numel_hint, reduction_hint
        )

        if original_ranges != new_ranges[: len(original_ranges)]:
            raise AssertionError(
                "Expected original_ranges == new_ranges[: len(original_ranges)]"
            )
        return TensorBox.create(
            Reduction(
                device=device,
                dtype=dst_dtype,
                inner_fn=intermediate_fn,
                ranges=original_ranges,
                reduction_ranges=new_ranges[len(original_ranges) :],
                reduction_type=reduction_type,
                src_dtype=src_dtype,
                reduction_hint=reduction_hint,
                strict_reduction_rblock=1 if strict_reduction else None,
            )
        )

    @classmethod
    def create_multilayer(
        cls,
        device: torch.device,
        dst_dtype: torch.dtype,
        src_dtype: torch.dtype,
        inner_fn: Callable[..., Any],
        ranges: Sequence[_IntLike],
        reduction_ranges: Sequence[_IntLike],
        reduction_type: ReductionType,
        split: _IntLike,
        reduction_hint: ReductionHint,
        input_node: IRNode | None = None,
        *,
        strict_reduction: bool = False,
    ) -> TensorBox:
        """
        Break a large reduction up into multiple smaller reductions
        recursively
        """
        aligned = (
            None
            if strict_reduction
            else cls._split_reduction_ranges(
                device, [inner_fn], ranges, reduction_ranges, split, input_node
            )
        )
        if aligned is not None:
            return cls.create_multilayer_helper(
                device,
                dst_dtype,
                src_dtype,
                aligned.wrap_loader(
                    inner_fn, len(ranges), cls.default_value(reduction_type, dst_dtype)
                ),
                ranges,
                reduction_ranges,
                [*ranges, *aligned.outer_ranges],
                aligned.inner_ranges,
                reduction_type,
                aligned.split,
                reduction_hint,
                strict_reduction,
                # The split count of an inner reduction makes each partial
                # one kernel's worth, but the chunks of the boundary dim can
                # leave the first stage above that size, and splitting it
                # again would only add a kernel. An outer reduction over few
                # outputs is split recursively by design.
                split_first_stage=reduction_hint != ReductionHint.INNER,
            )

        # strict_reduction needs the classic lowering's fixed summation order.
        if (
            config.triton.split_reductions_as_grid
            and is_triton(device)
            and not strict_reduction
            and sum(
                not V.graph.sizevars.statically_known_equals(rng, 1)
                for rng in reduction_ranges
            )
            == 1
        ):
            return cls.create_multilayer_split_as_grid(
                device,
                dst_dtype,
                src_dtype,
                inner_fn,
                ranges,
                reduction_ranges,
                reduction_type,
                split,
                reduction_hint,
            )

        # TODO(jansel): realize the reduction so we can do dynamic indexing
        reduction_numel = sympy_product(reduction_ranges)
        block_size = FloorDiv(reduction_numel + (split - 1), split)
        default = cls.default_value(reduction_type, dst_dtype)
        wrapper_fn = cls._multilayer_wrap_loader(
            inner_fn,
            reduction_ranges,
            reduction_numel,
            split,
            block_size,
            default,
            input_node,
        )

        return cls.create_multilayer_helper(
            device,
            dst_dtype,
            src_dtype,
            wrapper_fn,
            ranges,
            reduction_ranges,
            [*ranges, split],
            [block_size],
            reduction_type,
            split,
            reduction_hint,
            strict_reduction,
        )

    @classmethod
    def create_multilayer_split_as_grid(
        cls,
        device: torch.device,
        dst_dtype: torch.dtype,
        src_dtype: torch.dtype,
        inner_fn: Callable[..., Any],
        ranges: Sequence[_IntLike],
        reduction_ranges: Sequence[_IntLike],
        reduction_type: ReductionType,
        split: _IntLike,
        reduction_hint: ReductionHint,
    ) -> TensorBox:
        """
        Split a reduction using an extra grid dimension for the split factor.

        Stage-1 keeps the reduction axis at its true extent, with a mask selecting
        one contiguous chunk for each split slot. Loads retain their real extent
        for block pointers. Codegen can narrow the loop to the selected chunk;
        stage-2 combines over the appended split axis.
        """
        reduction_numel = sympy_product(reduction_ranges)
        chunk = grid_split_chunk(reduction_numel, split)
        reduction_strides = [
            sympy_product(reduction_ranges[i + 1 :])
            for i in range(len(reduction_ranges))
        ]
        index_dtype = dtype_from_size(split * chunk)
        default = cls.default_value(reduction_type, src_dtype)
        if not isinstance(default, (int, float)):
            raise AssertionError(
                f"split-as-grid needs a scalar identity for {reduction_type}, "
                f"got {default!r}"
            )

        def wrapper_fn(
            index: Sequence[Symbol], reduction_index: Sequence[Symbol]
        ) -> OpsValue:
            *new_index, split_block = index
            # One index_expr over both r and the split slot: an expression in the
            # grid-only split dim alone has no tensor dim, which codegen's shape
            # tracking treats as a scalar while the kernel holds it as a [1] block.
            chunk_offset = ops.index_expr(
                sympy_dot(reduction_index, reduction_strides) - split_block * chunk,
                index_dtype,
            )
            mask = ops.logical_and(
                ops.ge(chunk_offset, ops.constant(0, index_dtype)),
                ops.lt(chunk_offset, ops.index_expr(chunk, index_dtype)),
            )
            return ops.where(
                mask,
                inner_fn(new_index, reduction_index),
                ops.constant(default, src_dtype),
            )

        return cls.create_multilayer_helper(
            device,
            dst_dtype,
            src_dtype,
            wrapper_fn,
            ranges,
            reduction_ranges,
            [*ranges, split],
            [*reduction_ranges],
            reduction_type,
            split,
            reduction_hint,
            grid_split=split,
        )

    @classmethod
    def create_multilayer_existing_ranges(
        cls,
        device: torch.device,
        dst_dtype: torch.dtype,
        src_dtype: torch.dtype,
        inner_fn: Callable[..., Any],
        original_ranges: Sequence[_IntLike],
        original_reduction_ranges: Sequence[_IntLike],
        new_ranges: list[Integer],
        new_reduction_ranges: list[Integer],
        reduction_type: ReductionType,
        reduction_hint: ReductionHint,
    ) -> TensorBox:
        """
        Break a large reduction up into multiple smaller reductions
        recursively
        """
        wrapper_fn = cls._multilayer_wrap_loader_existing_ranges(
            inner_fn,
            original_ranges,
            original_reduction_ranges,
            new_ranges,
            new_reduction_ranges,
        )
        return cls.create_multilayer_helper(
            device,
            dst_dtype,
            src_dtype,
            wrapper_fn,
            original_ranges,
            original_reduction_ranges,
            [*original_ranges, *new_ranges],
            new_reduction_ranges,
            reduction_type,
            -1,
            reduction_hint,
        )


def _fixed_indexer(
    size: Sequence[_IntLike],
    stride: Sequence[_IntLike] | None = None,
    offset: Expr = Integer(0),
) -> Callable[[Sequence[_IntLike]], Expr]:
    """A closure containing math to read a given element"""

    def indexer(index: Sequence[_IntLike]) -> Expr:
        if not (stride is not None and len(index) == len(stride)):
            raise AssertionError(
                "Expected stride is not None and len(index) == len(stride)"
            )
        if len(index) != len(size):
            raise AssertionError("Expected len(index) == len(size)")
        result = offset
        for idx, st, sz in zip(index, stride, size):
            if sz != 1:
                result = result + idx * st
        return result

    return indexer


INNER_FN_TY: TypeAlias = Callable[[Sequence[Expr], Sequence[Expr]], OpsValue]


class MultiOutputReduction(Reduction):
    output_index: int

    def __init__(
        self,
        device: torch.device,
        dst_dtype: torch.dtype,
        inner_fns: INNER_FN_TY | Sequence[INNER_FN_TY],
        ranges: Sequence[Integer],
        reduction_ranges: Sequence[Integer],
        reduction_type: ReductionType,
        src_dtype: torch.dtype,
        reduction_hint: ReductionHint,
        output_index: int,
    ):
        if callable(inner_fns):
            inner_fns = (inner_fns,)

        loader: Callable[[Sequence[Expr], Sequence[Expr]], Any]
        if len(inner_fns) == 1:
            loader = inner_fns[0]
        else:

            def loader(
                idx: Sequence[Expr], reduction_idx: Sequence[Expr]
            ) -> tuple[OpsValue, ...]:
                return tuple(fn(idx, reduction_idx) for fn in inner_fns)

        super().__init__(
            device=device,
            dtype=dst_dtype,
            inner_fn=loader,
            ranges=ranges,
            reduction_ranges=reduction_ranges,
            reduction_type=reduction_type,
            src_dtype=src_dtype,
            reduction_hint=reduction_hint,
        )
        self.output_index = output_index

    def store_reduction(
        self,
        output_name: str | None,
        indexer: Callable[[Sequence[Expr]], Never],
        vars: Sequence[Expr],
        reduction_vars: Sequence[Symbol],
    ) -> Any:
        values = ops.reduction(
            self.dtype,
            self.src_dtype,
            self.reduction_type,
            self.inner_fn(vars, reduction_vars),
        )
        if not isinstance(values, (tuple, list)):
            raise AssertionError(type(values))
        value = values[self.output_index]
        return ops.store_reduction(output_name or "unnamed", indexer(vars), value)


class ArgReduction(MultiOutputReduction):
    """Multi-output arg reduction that returns both the selected value and index."""

    @classmethod
    def create(  # type: ignore[override]
        cls,
        device: torch.device,
        dst_dtype: torch.dtype,
        src_dtype: torch.dtype,
        inner_fn: Callable[..., Any],
        ranges: Sequence[Expr],
        reduction_ranges: Sequence[Expr],
        reduction_type: ReductionType,
        reduction_hint: ReductionHint = ReductionHint.DEFAULT,
        input_node: IRNode | None = None,
    ) -> Sequence[TensorBox]:
        if reduction_type not in ("argmax_with_value", "argmin_with_value"):
            raise AssertionError(f"unexpected reduction_type {reduction_type!r}")
        reduction_numel = V.graph.sizevars.simplify(sympy_product(reduction_ranges))
        if reduction_numel == 0:
            raise AssertionError(
                f"{reduction_type} not supported for zero-dimension tensors!"
            )

        if reduction_numel == 1:

            def value_fn(index: Sequence[Expr]) -> OpsValue:
                reduction_index = [sympy.S.Zero for _ in reduction_ranges]
                value = inner_fn(index, reduction_index)
                if isinstance(value, tuple):
                    return value[0]
                return value

            def index_fn(index: Sequence[Expr]) -> OpsValue:
                return ops.constant(0, torch.int64)

            return (
                Pointwise.create(
                    device=device,
                    dtype=dst_dtype,
                    inner_fn=value_fn,
                    ranges=list(ranges),
                ),
                Pointwise.create(
                    device=device,
                    dtype=torch.int64,
                    inner_fn=index_fn,
                    ranges=list(ranges),
                ),
            )

        if (
            isinstance(reduction_numel, Integer)
            and int(reduction_numel) < config.unroll_reductions_threshold
            and (sympy_product(ranges) != 1 or is_gpu(device.type))
        ):
            unrolled_fn = Reduction._unroll_reduction_fn(
                inner_fn, reduction_ranges, reduction_type, src_dtype
            )

            def project(index: Sequence[Expr], output_index: int) -> OpsValue:
                result = unrolled_fn(index)
                if not isinstance(result, tuple):
                    raise AssertionError(f"expected tuple result, got {type(result)}")
                return result[output_index]

            return tuple(
                Pointwise.create(
                    device=device,
                    dtype=dtype,
                    inner_fn=partial(project, output_index=output_index),
                    ranges=list(ranges),
                )
                for output_index, dtype in enumerate((dst_dtype, torch.int64))
            )

        hint, split = Reduction.num_splits(
            device,
            dst_dtype,
            src_dtype,
            inner_fn,
            ranges,
            reduction_ranges,
            reduction_type,
            reduction_numel,
            input_node,
        )
        if split != 1:
            raise AssertionError("arg reductions do not support split reductions")
        if reduction_hint == ReductionHint.DEFAULT:
            reduction_hint = hint

        results = tuple(
            TensorBox.create(
                cls(
                    device,
                    dtype,
                    inner_fn,
                    ranges,
                    reduction_ranges,
                    reduction_type,
                    src_dtype,
                    reduction_hint,
                    output_index,
                )
            )
            for output_index, dtype in enumerate((dst_dtype, torch.int64))
        )
        for result in results:
            result.realize()
        return results


class OnlineSoftmaxReduction(MultiOutputReduction):
    """Multi-output reduction that computes softmax max/sum in one pass."""

    @classmethod
    def _create_no_split(
        cls,
        device: torch.device,
        dst_dtype: torch.dtype,
        src_dtype: torch.dtype,
        inner_fn: Callable[..., Any],
        ranges: Sequence[Expr],
        reduction_ranges: Sequence[Expr],
        num_output: int,
        reduction_hint: ReductionHint = ReductionHint.DEFAULT,
        input_node: IRNode | None = None,
    ) -> Sequence[TensorBox]:
        results = tuple(
            TensorBox.create(
                MultiOutputReduction(
                    device,
                    dst_dtype,
                    inner_fn,
                    ranges,
                    reduction_ranges,
                    "online_softmax_reduce",
                    src_dtype,
                    reduction_hint,
                    output_idx,
                )
            )
            for output_idx in range(num_output)
        )
        for t in results:
            t.realize()
        return results

    @classmethod
    def create(  # type: ignore[override]
        cls,
        device: torch.device,
        dst_dtype: torch.dtype,
        src_dtype: torch.dtype,
        inner_fn: Callable[..., Any],
        ranges: Sequence[Expr],
        reduction_ranges: Sequence[Expr],
        num_output: int,
        reduction_hint: ReductionHint = ReductionHint.DEFAULT,
        input_node: IRNode | None = None,
    ) -> Sequence[TensorBox]:
        reduction_numel = V.graph.sizevars.simplify(sympy_product(reduction_ranges))
        hint, split = Reduction.num_splits(
            device,
            dst_dtype,
            src_dtype,
            inner_fn,
            ranges,
            reduction_ranges,
            reduction_type="online_softmax_reduce",
            reduction_numel=reduction_numel,
            input_node=input_node,
        )
        if reduction_hint == ReductionHint.DEFAULT:
            reduction_hint = hint
        if split > 1:
            return cls.create_multilayer(
                device,
                dst_dtype,
                src_dtype,
                inner_fn,
                ranges,
                reduction_ranges,
                num_output,
                split,
                reduction_hint,
                input_node,
            )
        return cls._create_no_split(
            device,
            dst_dtype,
            src_dtype,
            inner_fn,
            ranges,
            reduction_ranges,
            num_output,
            reduction_hint,
            input_node,
        )

    @classmethod
    def create_multilayer(
        cls,
        device: torch.device,
        dst_dtype: torch.dtype,
        src_dtype: torch.dtype,
        inner_fn: Callable[..., Any],
        ranges: Sequence[Expr],
        reduction_ranges: Sequence[Expr],
        num_output: int,
        split: _IntLike,
        reduction_hint: ReductionHint,
        input_node: IRNode | None = None,
    ) -> Sequence[TensorBox]:
        reduction_numel = sympy_product(reduction_ranges)
        aligned = cls._split_reduction_ranges(
            device, [inner_fn], ranges, reduction_ranges, split, input_node
        )
        if aligned is not None:
            aligned_split = aligned

            def wrapper_fn(
                index: Sequence[Symbol], reduction_index: Sequence[Symbol]
            ) -> tuple[OpsValue, OpsValue]:
                new_index, new_reduction_index, mask = aligned_split.map_index(
                    len(ranges), index, reduction_index
                )
                one = ops.constant(1, src_dtype)
                if mask is None:
                    return inner_fn(new_index, new_reduction_index), one
                return (
                    ops.masked(
                        mask,
                        lambda: inner_fn(new_index, new_reduction_index),
                        float("-inf"),
                    ),
                    ops.where(mask, one, ops.constant(0, src_dtype)),
                )

            new_ranges: list[Expr] = [*ranges, *aligned.outer_ranges]
            new_reduction_ranges: list[Expr] = list(aligned.inner_ranges)
            split = aligned.split
        else:
            block_size = FloorDiv(reduction_numel + (split - 1), split)
            dense_index = cls.check_for_split_dense_dim_reindexing(
                reduction_numel, input_node
            )
            reindex = View.dynamic_reshape_indexer(
                reduction_ranges, [reduction_numel], dense_index
            )
            need_mask = not V.graph.sizevars.statically_known_true(
                sympy.Eq(Mod(reduction_numel, split), 0)
            )

            def wrapper_fn(
                index: Sequence[Symbol], reduction_index: Sequence[Symbol]
            ) -> tuple[OpsValue, OpsValue]:
                (reduction_index,) = reduction_index
                *new_index, reduction_block = index
                indices = block_size * reduction_block + reduction_index

                def body() -> OpsValue:
                    return inner_fn(new_index, reindex([indices]))

                one = ops.constant(1, src_dtype)
                if need_mask:
                    index_dtype = dtype_from_size(reduction_numel)
                    mask = ops.lt(
                        ops.index_expr(indices, index_dtype),
                        ops.index_expr(reduction_numel, index_dtype),
                    )
                    return (
                        ops.masked(mask, body, float("-inf")),
                        ops.where(mask, one, ops.constant(0, src_dtype)),
                    )
                else:
                    return body(), one

            new_ranges = [*ranges, split]
            new_reduction_ranges = [block_size]

        intermediate_dtype = (
            dst_dtype
            if dst_dtype not in (torch.float16, torch.bfloat16)
            else torch.float
        )
        intermediates = cls._create_no_split(
            device,
            intermediate_dtype,
            src_dtype,
            wrapper_fn,
            new_ranges,
            new_reduction_ranges,
            num_output,
            reduction_hint,
        )
        for i in intermediates:
            i.realize()

        intermediate_loaders = tuple(i.make_loader() for i in intermediates)

        def intermediate_fn(
            index: Sequence[_IntLike], reduction_index: Sequence[_IntLike]
        ) -> tuple[OpsValue, ...]:
            return tuple(
                loader([*index, *reduction_index]) for loader in intermediate_loaders
            )

        numel_hint = V.graph.sizevars.optimization_hint(sympy_product(ranges))
        reduction_hint = cls._multilayer_second_step_hint(
            split, numel_hint, reduction_hint
        )

        return cls._create_no_split(
            device,
            dst_dtype,
            intermediate_dtype,
            intermediate_fn,
            ranges,
            new_ranges[len(ranges) :],
            num_output,
            reduction_hint,
        )


class WelfordReduction(MultiOutputReduction):
    """Reduction producing (mean, m2, weight) with Welford's algorithm."""

    @classmethod
    def create(  # type: ignore[override]
        cls,
        device: torch.device,
        dtype: torch.dtype,
        inner_fns: Sequence[Callable[..., Any]],
        ranges: list[Integer],
        reduction_ranges: list[Integer],
        reduction_type: ReductionType,
        reduction_hint: ReductionHint = ReductionHint.DEFAULT,
        *,
        allow_split: bool = True,
    ) -> Sequence[TensorBox]:
        if reduction_type not in ("welford_reduce", "welford_combine"):
            raise AssertionError(
                'Expected reduction_type in ("welford_reduce", "welford_combine")'
            )
        if config.mtia.disable_welford_reduction:
            raise AssertionError(
                "welford reduction usage is explicitly disabled, please check you config"
            )

        reduction_numel = V.graph.sizevars.simplify(sympy_product(reduction_ranges))

        def const(val: int) -> TensorBox:
            def inner_fn(idx: Sequence[Expr]) -> OpsValue:
                return ops.constant(
                    val,
                    dtype,
                )

            return Pointwise.create(
                device=device,
                dtype=dtype,
                inner_fn=inner_fn,
                ranges=list(ranges),
            )

        if reduction_numel == 0:
            mean = const(0)
            m2 = const(0)
            weight = const(0)
            return mean, m2, weight

        if reduction_numel == 1:

            def copy(
                loader: Callable[[Sequence[Expr], Sequence[Expr]], OpsValue],
            ) -> TensorBox:
                def inner_fn(idx: Sequence[Expr]) -> OpsValue:
                    reduction_index = [sympy.S.Zero for _ in reduction_ranges]
                    return loader(idx, reduction_index)

                return Pointwise.create(
                    device=device,
                    dtype=dtype,
                    inner_fn=inner_fn,
                    ranges=list(ranges),
                )

            if reduction_type == "welford_reduce":
                return copy(inner_fns[0]), const(0), const(1)
            else:
                return tuple(copy(fn) for fn in inner_fns)

        # TODO: Unrolled reduction
        # if (
        #     isinstance(reduction_numel, Integer)
        #     and int(reduction_numel)
        #     < config.unroll_reductions_threshold
        #     and sympy_product(ranges) != 1
        # ):
        #     return Pointwise.create(
        #         device,
        #         dst_dtype,
        #         cls._unroll_reduction_fn(
        #             inner_fn, reduction_ranges, reduction_type, src_dtype,
        #         ),
        #         ranges,
        #     )

        # triton doesn't support reduce to single element well, so break it up
        hint, split = Reduction.num_splits(
            device,
            dtype,
            dtype,
            inner_fns[0],
            ranges,
            reduction_ranges,
            reduction_type=reduction_type,
            reduction_numel=reduction_numel,
        )
        # intermediate reduction in split can contain complex indexing,
        # and num_splits will fail to correctly set the hint
        # reuse the passed hint if available
        if reduction_hint == ReductionHint.DEFAULT:
            reduction_hint = hint
        if split > 1 and allow_split:
            # triton doesn't support reduce to single element well, so break it up
            return cls.create_multilayer(
                device,
                dtype,
                inner_fns,
                ranges,
                reduction_ranges,
                reduction_type,
                split,
                reduction_hint,
            )

        results = [
            TensorBox.create(
                WelfordReduction(
                    device,
                    dtype,
                    inner_fns,
                    ranges,
                    reduction_ranges,
                    reduction_type,
                    dtype,
                    reduction_hint,
                    output_idx,
                )
            )
            for output_idx in range(3)
        ]
        for t in results:
            t.realize()
        return results

    @staticmethod
    def default_value(
        reduction_type: str, dtype: torch.dtype
    ) -> _NumLike | Sequence[_NumLike]:
        return (0, 0, 0)

    @classmethod
    def create_multilayer(  # type: ignore[override]
        cls,
        device: torch.device,
        dtype: torch.dtype,
        inner_fns: Sequence[Callable[..., Any]],
        ranges: list[Integer],
        reduction_ranges: list[Integer],
        reduction_type: ReductionType,
        split: _IntLike,
        reduction_hint: ReductionHint,
    ) -> Sequence[TensorBox]:
        """
        Break a large reduction up into multiple smaller reductions
        recursively
        """
        reduction_numel = sympy_product(reduction_ranges)
        aligned = cls._split_reduction_ranges(
            device, inner_fns, ranges, reduction_ranges, split
        )
        if aligned is not None:
            need_mask = aligned.need_mask
        else:
            need_mask = not V.graph.sizevars.statically_known_true(
                sympy.Eq(Mod(reduction_numel, split), 0)
            )

        if need_mask and reduction_type != "welford_combine":
            # If we need mask, then "welford_reduce" doesn't work because
            # masked inputs shouldn't count towards the welford weight

            def constant(
                idx: Sequence[Expr], reduction_idx: Sequence[Expr], value: int
            ) -> OpsValue:
                return ops.constant(value, dtype)

            return cls.create_multilayer(
                device=device,
                dtype=dtype,
                inner_fns=(
                    inner_fns[0],
                    partial(constant, value=0),
                    partial(constant, value=1),
                ),
                ranges=ranges,
                reduction_ranges=reduction_ranges,
                reduction_type="welford_combine",
                split=split,
                reduction_hint=reduction_hint,
            )

        if aligned is not None:
            new_ranges: list[Expr] = [*ranges, *aligned.outer_ranges]
            new_reduction_ranges = list(aligned.inner_ranges)
            split = aligned.split
            loaders = tuple(
                aligned.wrap_loader(loader, len(ranges), 0) for loader in inner_fns
            )
        else:
            block_size = FloorDiv(reduction_numel + (split - 1), split)
            new_ranges = [*ranges, split]
            new_reduction_ranges = [block_size]
            loaders = tuple(
                cls._multilayer_wrap_loader(
                    loader,
                    reduction_ranges,
                    reduction_numel,
                    split,
                    block_size,
                    default=0,
                )
                for loader in inner_fns
            )
        intermediates = WelfordReduction.create(
            device,
            dtype,
            loaders,
            new_ranges,
            new_reduction_ranges,
            reduction_type,
            reduction_hint,
            # like Reduction.create_multilayer
            allow_split=aligned is None or reduction_hint != ReductionHint.INNER,
        )
        for i in intermediates:
            i.realize()

        def intermediate_loader_fn(
            index: Sequence[Expr],
            reduction_index: Sequence[Expr],
            loader: Callable[[Sequence[Expr]], OpsValue],
        ) -> OpsValue:
            return loader([*index, *reduction_index])

        # numel_hint is only used to choose between ReductionHint.OUTER vs
        # OUTER_TINY, which is a performance heuristic, not a correctness decision.
        numel_hint = V.graph.sizevars.optimization_hint(sympy_product(ranges))
        reduction_hint = cls._multilayer_second_step_hint(
            split, numel_hint, reduction_hint
        )
        return WelfordReduction.create(
            device,
            dtype,
            tuple(
                partial(intermediate_loader_fn, loader=i.make_loader())
                for i in intermediates
            ),
            ranges,
            new_ranges[len(ranges) :],
            # welford_reduce turns one input into three outputs, which are combined with welford_combine
            "welford_combine",
            reduction_hint,
        )


def _inner_fns_symbols(node: Scan | Sort, unbacked_only: bool) -> OrderedSet[Symbol]:
    # inner_fn is only inner_fns[output_index]; store_reduction evaluates them all
    (idx,) = node.inner_fn_args()
    symbols: OrderedSet[Symbol] = OrderedSet()
    for fn in node.inner_fns:
        symbols |= extract_free_symbols(fn, idx, unbacked_only=unbacked_only)
    return symbols


@ir_dataclass
class Scan(Loops):
    scan_ranges: list[Integer]
    size: list[Integer]
    combine_fn: Callable[[tuple[Any, ...], tuple[Any, ...]], tuple[Any, ...]]
    reindex: Callable[[Sequence[_IntLike], Sequence[_IntLike]], Sequence[_IntLike]]
    reduction_hint: ReductionHint
    output_index: int
    # output_index indexes the following tuples
    dtypes: tuple[torch.dtype, ...]
    inner_fns: tuple[Callable[..., Any], ...]

    # HACK we mimic reduction

    @cache_on_self_and_args("Scan")
    def get_free_symbol_uses(self, unbacked_only: bool = False) -> OrderedSet[Symbol]:
        # TODO: Can combine_fn/reindex close over unbacked symbols? If so, we
        # need to explicitly represent the closure so we can pull out unbacked
        # symbols here
        return (
            super().get_free_symbol_uses(unbacked_only)
            | OrderedSet().union(
                *(get_free_symbols(e, unbacked_only) for e in self.scan_ranges)
            )
            | OrderedSet().union(
                *(get_free_symbols(e, unbacked_only) for e in self.size)
            )
        )

    def __post_init__(self) -> None:
        if len(self.ranges) + len(self.scan_ranges) != len(self.size):
            raise AssertionError(
                "Expected len(self.ranges) + len(self.scan_ranges) == len(self.size)"
            )
        super().__post_init__()

    def store_reduction(
        self,
        output_name: str | None,
        indexer: Callable[[Sequence[_IntLike]], Never],
        vars: Sequence[Expr],
        scan_vars: Sequence[Symbol],
    ) -> Any:
        idx = self.reindex(vars, scan_vars)
        values = tuple(inner_fn(idx) for inner_fn in self.inner_fns)
        result = ops.scan(self.dtypes, self.combine_fn, values)
        return ops.store(
            output_name or "unnamed", indexer(idx), result[self.output_index]
        )

    def get_reduction_type(self) -> str | None:
        # return self.scan_op
        return "custom"

    def get_reduction_size(self) -> Sequence[Expr]:
        return self.scan_ranges

    def get_size(self) -> Sequence[Expr]:
        return self.size

    def get_pointwise_size(self) -> Sequence[Expr]:
        return self.ranges

    def index_length(self) -> int:
        return len(self.ranges) + len(self.scan_ranges)

    def inner_fn_args(self) -> Sequence[Sequence[_IntLike]]:
        index = self._index(self.ranges)
        rindex = self._index(self.scan_ranges, SymT.R0_INDEX)
        idx = self.reindex(index, rindex)
        return (idx,)

    def inner_fn_free_symbols(self, unbacked_only: bool = False) -> OrderedSet[Symbol]:
        return _inner_fns_symbols(self, unbacked_only)

    @classmethod
    def create(  # type: ignore[override]
        cls,
        device: torch.device,
        dtypes: tuple[torch.dtype, ...],
        inner_fns: tuple[Callable[[Sequence[Expr]], Any], ...],
        size: list[Integer],
        axis: int,
        combine_fn: Callable[[tuple[Any, ...], tuple[Any, ...]], tuple[Any, ...]],
        reduction_hint: ReductionHint = ReductionHint.DEFAULT,
        *,
        # Whether we have the option to fallback to aten
        can_fallback_to_aten: bool = True,
        **kwargs: Any,
    ) -> Sequence[TensorBox | None]:
        pointwise_ranges = [*size[:axis], *size[axis + 1 :]]
        scan_ranges = [size[axis]]

        if not V.graph.has_feature(device, BackendFeature.SCAN):
            return [None] * len(dtypes)

        if len(dtypes) > 1 and not V.graph.has_feature(
            device, BackendFeature.TUPLE_REDUCTION
        ):
            return [None] * len(dtypes)

        sizevars = V.graph.sizevars
        scan_numel = sizevars.simplify(sympy_product(scan_ranges))

        if len(dtypes) != len(inner_fns):
            raise AssertionError("Expected len(dtypes) == len(inner_fns)")

        # Scan with a single element is just a copy
        if sizevars.statically_known_true(sympy.Le(scan_numel, 1)):
            return [
                Pointwise.create(
                    device=device,
                    dtype=dtypes[output_index],
                    inner_fn=inner_fns[output_index],
                    ranges=size,
                )
                for output_index in range(len(dtypes))
            ]

        reduction_hint, num_splits = cls.num_splits(
            device=device,
            dtype=dtypes[0],
            inner_fn=inner_fns[0],
            axis=axis,
            pointwise_ranges=pointwise_ranges,
            scan_ranges=scan_ranges,
            combine_fn=combine_fn,
            scan_numel=scan_numel,
        )
        scan_type = Scan
        if num_splits > 1:
            triton_supports_split = (
                torch.version.hip is None or get_triton_version() >= (3, 3)
            )
            supports_split = (
                triton_supports_split
                and len(dtypes) == 1
                and not torch.are_deterministic_algorithms_enabled()
            )
            if not supports_split:
                if can_fallback_to_aten:
                    # Fallback to ATen
                    return [None] * len(dtypes)
                else:
                    num_splits = 1
            else:
                scan_type = SplitScan

        def reindex(index: Sequence[Expr], scan_index: Sequence[Expr]) -> list[Expr]:
            if len(scan_index) != len(scan_ranges):
                raise AssertionError("Expected len(scan_index) == len(scan_ranges)")
            if len(index) != len(pointwise_ranges):
                raise AssertionError("Expected len(index) == len(pointwise_ranges)")
            return [*index[:axis], *scan_index, *index[axis:]]

        results = [
            TensorBox.create(
                scan_type(
                    device=device,
                    dtype=dtypes[output_index],
                    dtypes=dtypes,
                    inner_fn=inner_fns[output_index],
                    inner_fns=inner_fns,
                    size=size,
                    ranges=pointwise_ranges,
                    scan_ranges=scan_ranges,
                    combine_fn=combine_fn,
                    reindex=reindex,
                    reduction_hint=reduction_hint,
                    output_index=output_index,
                    **kwargs,
                )
            )
            for output_index in range(len(dtypes))
        ]

        for result in results:
            result.realize()

        return results

    @classmethod
    def num_splits(
        cls,
        device: torch.device,
        dtype: torch.dtype,
        inner_fn: Callable[[Sequence[Expr]], OpsValue],
        axis: int,
        pointwise_ranges: list[Integer],
        scan_ranges: list[Integer],
        combine_fn: Callable[[tuple[Any, ...], tuple[Any, ...]], tuple[Any, ...]],
        scan_numel: Expr,
    ) -> tuple[ReductionHint, _IntLike]:
        # TODO: custom splitting heuristic for scan
        def wrapper_fn(idx: Sequence[Expr], reduction_idx: Sequence[Expr]) -> OpsValue:
            return inner_fn([*idx[:axis], *reduction_idx, *idx[axis:]])

        return Reduction.num_splits(
            device=device,
            dst_dtype=dtype,
            src_dtype=dtype,
            inner_fn=wrapper_fn,
            ranges=pointwise_ranges,
            reduction_ranges=scan_ranges,
            reduction_type="scan",
            reduction_numel=scan_numel,
        )


# This signifies a scan op that should go through TritonSplitScanKernel codegen on CUDA.
@ir_dataclass
class SplitScan(Scan):
    pass


@ir_dataclass
class Sort(Loops):
    # Sorts a tuple of key, value pairs
    sort_ranges: list[Integer]
    size: list[Integer]
    reindex: Callable[[Sequence[Expr], Sequence[Expr]], Sequence[Expr]]
    reduction_hint: ReductionHint
    output_index: int
    # output_index indexes the following tuples
    dtypes: tuple[torch.dtype, ...]
    inner_fns: tuple[Callable[..., Any], ...]

    stable: bool
    descending: bool

    # HACK we mimic reduction

    @cache_on_self_and_args("Sort")
    def get_free_symbol_uses(self, unbacked_only: bool = False) -> OrderedSet[Symbol]:
        return (
            super().get_free_symbol_uses(unbacked_only)
            | OrderedSet().union(
                *(get_free_symbols(e, unbacked_only) for e in self.sort_ranges)
            )
            | OrderedSet().union(
                *(get_free_symbols(e, unbacked_only) for e in self.size)
            )
        )

    def __post_init__(self) -> None:
        if len(self.ranges) + len(self.sort_ranges) != len(self.size):
            raise AssertionError(
                "Expected len(self.ranges) + len(self.sort_ranges) == len(self.size)"
            )
        super().__post_init__()

    def store_reduction(
        self,
        output_name: str | None,
        indexer: Callable[[Sequence[Expr]], Expr],
        vars: Sequence[Expr],
        reduction_vars: Sequence[Expr],
    ) -> Any:
        idx = self.reindex(vars, reduction_vars)
        values = tuple(inner_fn(idx) for inner_fn in self.inner_fns)
        result = ops.sort(self.dtypes, values, self.stable, self.descending)
        return ops.store(
            output_name or "unnamed", indexer(idx), result[self.output_index]
        )

    def get_reduction_type(self) -> str | None:
        return "sort"

    def get_reduction_size(self) -> Sequence[Integer]:
        return self.sort_ranges

    def get_size(self) -> Sequence[Integer]:
        return self.size

    def get_pointwise_size(self) -> Sequence[_IntLike]:
        return self.ranges

    def index_length(self) -> int:
        return len(self.ranges) + len(self.sort_ranges)

    def inner_fn_args(self) -> Sequence[Sequence[Expr]]:
        index = self._index(self.ranges)
        rindex = self._index(self.sort_ranges, SymT.R0_INDEX)
        idx = self.reindex(index, rindex)
        return (idx,)

    def inner_fn_free_symbols(self, unbacked_only: bool = False) -> OrderedSet[Symbol]:
        return _inner_fns_symbols(self, unbacked_only)

    @classmethod
    def create(  # type: ignore[override]
        cls,
        device: torch.device,
        dtypes: tuple[torch.dtype, ...],
        inner_fns: tuple[Callable[[list[Expr]], Any], ...],
        size: list[Integer],
        axis: int,
        stable: bool,
        descending: bool,
        reduction_hint: ReductionHint = ReductionHint.DEFAULT,
        **kwargs: Any,
    ) -> Sequence[TensorBox | None]:
        pointwise_ranges = [*size[:axis], *size[axis + 1 :]]
        sort_ranges = [size[axis]]

        if not V.graph.has_feature(device, BackendFeature.SORT):
            return [None] * len(dtypes)

        sizevars = V.graph.sizevars
        sort_numel = sizevars.simplify(sympy_product(sort_ranges))

        # Heuristic, smallest rblock where triton usually outperforms aten.sort.
        # It also isn't bandwidth bound so fusion is unlikely to help.
        # When decompose_sort_ops is enabled, skip the size limit to always
        # attempt Triton sort (index dtype is widened to int32 in lowering).
        if config.triton.decompose_sort_ops:
            is_persistent_kernel = config.triton.persistent_reductions
        else:
            max_rblock = 512
            is_persistent_kernel = (
                config.triton.persistent_reductions
                and sizevars.statically_known_true(sympy.Le(sort_numel, max_rblock))
            )
        if not is_persistent_kernel:
            # We only support persistent triton kernels
            return [None] * len(dtypes)

        if len(dtypes) != len(inner_fns):
            raise AssertionError("Expected len(dtypes) == len(inner_fns)")

        # Sort with a single element is just a copy
        if sizevars.statically_known_true(sympy.Le(sort_numel, 1)):
            return [
                Pointwise.create(
                    device=device,
                    dtype=dtypes[output_index],
                    inner_fn=inner_fns[output_index],
                    ranges=size,
                )
                for output_index in range(len(dtypes))
            ]

        def reindex(index: Sequence[Expr], sort_index: Sequence[Expr]) -> list[Expr]:
            if len(sort_index) != len(sort_ranges):
                raise AssertionError("Expected len(sort_index) == len(sort_ranges)")
            if len(index) != len(pointwise_ranges):
                raise AssertionError("Expected len(index) == len(pointwise_ranges)")
            return [*index[:axis], *sort_index, *index[axis:]]

        results = [
            TensorBox.create(
                Sort(
                    device=device,
                    dtype=dtypes[output_index],
                    dtypes=dtypes,
                    inner_fn=inner_fns[output_index],
                    inner_fns=inner_fns,
                    size=size,
                    ranges=pointwise_ranges,
                    sort_ranges=sort_ranges,
                    reindex=reindex,
                    reduction_hint=reduction_hint,
                    output_index=output_index,
                    stable=stable,
                    descending=descending,
                    **kwargs,
                )
            )
            for output_index in range(len(dtypes))
        ]

        for result in results:
            result.realize()

        return results


def is_storage_and_layout(x: IRNode) -> bool:
    try:
        as_storage_and_layout(x, freeze=False)
        return True
    except NotImplementedError:
        return False


def is_contiguous_storage_and_layout(x: IRNode) -> bool:
    try:
        _buffer, layout = as_storage_and_layout(x, freeze=False)
        # pad the stride here so we will NOT claim a tensor as contiguous
        # if a padding is gonna happen.
        if layout.should_pad_strides():
            if not isinstance(layout, FlexibleLayout):
                raise AssertionError(type(layout))
            layout = FixedLayout(
                layout.device,
                layout.dtype,
                layout.size,
                layout._pad_strides(layout.stride_hint(), layout.size, layout.dtype),
                layout.offset,
                layout.is_pinned,
            )
        return layout.is_contiguous()
    except NotImplementedError:
        return False


def is_dense_contiguous_storage_and_layout(x: IRNode) -> bool:
    try:
        _buffer, layout = as_storage_and_layout(x, freeze=False)
        if not layout.is_contiguous():
            return False
        return V.graph.sizevars.statically_known_equals(
            layout.storage_size(), layout.offset + sympy_product(layout.size)
        )
    except NotImplementedError:
        return False


def as_storage_and_layout(
    x: IRNode,
    freeze: bool = True,
    want_contiguous: bool = False,
    stride_order: Sequence[int | Integer] | None = None,
    allow_padding: bool = False,
    exact_strides: Sequence[int | Integer] | None = None,
) -> tuple[StorageBox, Layout]:
    """
    Try to simplify x into a StorageBox and a Layout.

    allow_padding only affect how we apply stride_order. When allow_padding
    is True, we have the freedom to add padding when applying the stride_order.
    """
    if isinstance(x, TensorBox):
        return as_storage_and_layout(
            x.data,
            freeze=freeze,
            want_contiguous=want_contiguous,
            stride_order=stride_order,
            allow_padding=allow_padding,
            exact_strides=exact_strides,
        )
    if isinstance(x, StorageBox):
        _, layout = as_storage_and_layout(
            x.data,
            freeze=freeze,
            want_contiguous=want_contiguous,
            stride_order=stride_order,
            allow_padding=allow_padding,
            exact_strides=exact_strides,
        )
        return x, x.data.get_layout()
    if isinstance(x, Buffer):
        if freeze:
            if want_contiguous:
                x.freeze_layout()
                if not x.get_layout().is_contiguous():
                    raise AssertionError("Expected x.get_layout().is_contiguous()")
            elif stride_order is not None:
                x.freeze_layout_with_stride_order(
                    stride_order, allow_padding=allow_padding
                )
            elif exact_strides is not None:
                x.freeze_layout_with_exact_strides(
                    exact_strides, allow_padding=allow_padding
                )
            else:
                x.decide_layout()
        return StorageBox(x), x.get_layout()
    if isinstance(x, ReinterpretView):
        # making the base of x contiguous or stride_ordered will not necessarily make
        # the ReinterpretView either, so don't pass along those arguments
        buffer, _ = as_storage_and_layout(
            x.data,
            freeze=freeze,
        )
        return buffer, x.layout
    raise NotImplementedError


def freeze_storage_layout(x: IRNode) -> None:
    """
    Freeze the layout of the storage backing x, looking through boxes and
    views. Required before reading strides/offsets from x for anything that
    outlives layout freezing; a flexible layout's strides may still change
    (stride reordering, comprehensive padding).
    """
    if isinstance(x, MutableBox):
        freeze_storage_layout(x.data)
    elif isinstance(x, BaseView):
        freeze_storage_layout(x.unwrap_view())
    elif isinstance(x.maybe_get_layout(), MutationLayoutSHOULDREMOVE):
        # strides delegate to the mutation target's layout; freeze that
        freeze_storage_layout(x.get_layout().target)  # type: ignore[attr-defined]
    else:
        as_storage_and_layout(x)


def is_stride_order_storage_and_layout(
    x: IRNode, stride_order: Sequence[int | Integer]
) -> bool:
    try:
        _buffer, layout = as_storage_and_layout(x, freeze=False)
        return layout.is_stride_ordered(stride_order)
    except NotImplementedError:
        return False


def is_unaligned(node: IRNode) -> bool:
    if isinstance(node, (TensorBox, StorageBox)):
        return is_unaligned(node.data)

    if isinstance(node, ReinterpretView):
        layout = node.layout
        has_unaligned_layout = not V.graph.sizevars.statically_known_multiple_of(
            layout.offset * get_dtype_size(layout.dtype), GPU_ALIGN_BYTES
        )
        return is_unaligned(node.data) or has_unaligned_layout

    if isinstance(node, Buffer):
        return node.get_name() in V.graph.unaligned_buffers

    # assume to be aligned otherwise
    return False


@ir_dataclass
class BaseView(IRNode):
    data: IRNode

    @cache_on_self_and_args("BaseView")
    def get_free_symbol_uses(self, unbacked_only: bool = False) -> OrderedSet[Symbol]:
        return self.data.get_free_symbol_uses(unbacked_only)

    def make_reindexer(self) -> Callable[[Sequence[Expr]], Sequence[Expr]]:
        raise NotImplementedError(f"make_reindexer NYI on {self}")

    def make_indexer(self) -> Callable[[Sequence[Expr]], Expr]:
        inner = self.data.make_indexer()
        reindex = self.make_reindexer()

        def indexer(idx: Sequence[Expr]) -> Expr:
            return inner(reindex(idx))

        return indexer

    def make_loader(self) -> Callable[[Sequence[Expr]], OpsValue]:
        inner = self.data.make_loader()
        reindex = self.make_reindexer()

        def loader(idx: Sequence[Expr]) -> OpsValue:
            return inner(reindex(idx))

        return loader

    @property
    def dtype(self) -> torch.dtype:
        return self.data.get_dtype()

    def get_layout(self) -> Layout:
        return self.data.get_layout()

    def get_device(self) -> torch.device | None:
        return self.data.get_device()

    def get_origin_node(self) -> torch.fx.Node | None:
        return None

    def get_name(self) -> str:
        return self.data.get_name()

    def get_pointwise_size(self) -> Sequence[Expr]:
        return self.get_size()

    def mark_reuse(self, users: int, *, graph_reuse: bool = True) -> None:
        return self.data.mark_reuse(users, graph_reuse=graph_reuse)

    def has_exceeded_max_reads(self) -> bool:
        return self.data.has_exceeded_max_reads()

    def realize(self) -> str | None:
        return self.data.realize()

    def realize_hint(self) -> None:
        self.data.realize_hint()

    def get_storage_numel(self) -> _IntLike:
        return self.data.get_storage_numel()

    def is_extern(self) -> bool:
        return self.data.is_extern()

    def is_module_buffer(self) -> bool:
        if not isinstance(self.data, BaseView):
            raise AssertionError(type(self.data))
        return self.data.is_module_buffer()

    def get_read_names(self) -> OrderedSet[str]:
        return self.data.get_read_names()

    def get_reads(self) -> OrderedSet[Dep]:
        with allow_accessing_flexible_strides():
            return extract_read_writes(
                self.make_loader(),
                self.get_size(),
            ).reads

    def unwrap_view(self) -> IRNode:
        x: IRNode = self
        while isinstance(x, BaseView):
            x = x.data
        return x

    def constant_to_device(self, device: torch.device) -> IRNode:
        """Move this to a given device. Requires that all reads are to constants."""
        loader = self.make_loader()
        loader = patch.object(ConstantBuffer, "override_device", device)(loader)
        return Pointwise(
            device=device,
            dtype=self.get_dtype(),
            inner_fn=loader,
            ranges=self.get_size(),
        )


@ir_dataclass
class ExpandView(BaseView):
    """Broadcast `data` to `size`; input dims of size 1 always read index 0."""

    size: Sequence[Expr]

    @staticmethod
    def _normalize_size(x: IRNode, new_size: Sequence[_IntLike]) -> Sequence[_IntLike]:
        """Replace `-1` with correct sizes"""
        sizevars = V.graph.sizevars
        new_size = [sympy.expand(s) for s in new_size]
        old_size = x.get_size()
        old_size = [None] * (len(new_size) - len(old_size)) + list(old_size)
        if len(new_size) != len(old_size):
            raise AssertionError("Expected len(new_size) == len(old_size)")
        for i in range(len(new_size)):
            if new_size[i] == -1:
                if old_size[i] is None:
                    raise AssertionError("Expected old_size[i] is not None")
                new_size[i] = old_size[i]
            elif old_size[i] is None or V.graph.sizevars.is_size_one_or_false(
                old_size[i]
            ):
                pass
            elif not has_free_unbacked_symbols(
                old_size
            ) and not has_free_unbacked_symbols(new_size):
                # Sanity check: Expect broadcast compatibility
                #
                # NB: new_size[i] == old_size[i] is expected to already be
                # guarded because the meta formula was expected to have taught
                # us this equality.
                v1 = new_size[i]
                v2 = old_size[i]
                if v1 is None:
                    raise AssertionError("Expected v1 is not None")
                if v2 is None:
                    raise AssertionError("Expected v2 is not None")
                diff = v1 - v2
                if (
                    sizevars.optimization_hint(
                        diff,
                        fallback=0,
                    )
                    != 0
                ):
                    raise AssertionError(
                        f"Broadcast failed in ExpandView({x.get_size()}, {new_size}) on dimension {i}"
                    )
        return new_size

    @classmethod
    def create(cls, x: IRNode, new_size: Sequence[_IntLike]) -> BaseView:
        new_size = cls._normalize_size(x, new_size)

        if is_storage_and_layout(x):
            storage, old_layout = as_storage_and_layout(x)
            skip = len(new_size) - len(old_layout.size)
            if skip < 0:
                raise AssertionError("Expected skip >= 0")
            new_stride = [sympy.S.Zero] * skip
            for stride, size in zip(old_layout.stride, old_layout.size):
                new_stride.append(
                    stride
                    if not V.graph.sizevars.is_size_one_or_false(size)
                    else sympy.S.Zero
                )
            new_layout = FixedLayout(
                old_layout.device,
                old_layout.dtype,
                list(new_size),
                new_stride,
                old_layout.offset,
                old_layout.is_pinned,
            )
            return ReinterpretView(data=storage, layout=new_layout)

        return ExpandView(data=x, size=new_size)

    def get_size(self) -> Sequence[Expr]:
        return self.size

    def make_reindexer(
        self,
    ) -> Callable[[Sequence[Expr]], Sequence[Expr]]:
        target = self.get_size()
        actual = self.data.get_size()
        skip = len(target) - len(actual)
        # A symbolic size such as TruncToInt(s0/300) can be known to be 1 by
        # the shape env without being the literal 1, so decide broadcast dims
        # the same way create() does when zeroing strides.
        broadcast = [V.graph.sizevars.is_size_one_or_false(s) for s in actual]

        def reindex(
            index: Sequence[Expr],
        ) -> Sequence[Expr]:
            index = list(index[skip:])
            if len(index) != len(actual):
                raise AssertionError("Expected len(index) == len(actual)")
            for i in range(len(actual)):
                if broadcast[i]:
                    # zero out broadcast dimension
                    index[i] = sympy.S.Zero
            return index

        return reindex


@ir_dataclass
class PermuteView(BaseView):
    dims: list[Expr]

    @classmethod
    def create(cls, x: IRNode, dims: Sequence[int]) -> BaseView:
        dims = cls._map_neg_dims(dims)
        if OrderedSet(dims) != OrderedSet(range(len(dims))):
            raise AssertionError(
                "Expected OrderedSet(dims) == OrderedSet(range(len(dims)))"
            )

        if is_storage_and_layout(x):
            storage, old_layout = as_storage_and_layout(x)
            new_layout = FixedLayout(
                old_layout.device,
                old_layout.dtype,
                [old_layout.size[i] for i in dims],
                [old_layout.stride[i] for i in dims],
                old_layout.offset,
                old_layout.is_pinned,
            )
            return ReinterpretView(data=storage, layout=new_layout)

        return PermuteView(data=x, dims=dims)

    @classmethod
    def _map_neg_dims(cls, dims: Sequence[int]) -> list[int]:
        return [dim if dim >= 0 else len(dims) + dim for dim in dims]

    def get_size(self) -> Sequence[Expr]:
        if OrderedSet(self._map_neg_dims(self.dims)) != OrderedSet(
            range(len(self.dims))
        ):
            raise AssertionError(
                "Expected OrderedSet(self._map_neg_dims(self.dims)) == OrderedSet( range(len(self.dims)) )"
            )
        size = self.data.get_size()
        return [size[i] for i in self.dims]

    def get_stride(self) -> Sequence[Expr]:
        if not (
            OrderedSet(self._map_neg_dims(self.dims))
            == OrderedSet(range(len(self.dims)))
        ):
            raise AssertionError("dims must be a permutation of range(len(dims))")
        stride = self.data.get_stride()
        return [stride[i] for i in self.dims]

    def get_stride_hint(self) -> Sequence[Expr]:
        stride = self.data.get_stride_hint()
        return [stride[i] for i in self.dims]

    def make_reindexer(
        self,
    ) -> Callable[[Sequence[Expr]], Sequence[Expr]]:
        inv = {j: i for i, j in enumerate(self.dims)}
        inv = [inv[i] for i in range(len(self.dims))]
        if OrderedSet(inv) != OrderedSet(range(len(self.dims))):
            raise AssertionError(
                "Expected OrderedSet(inv) == OrderedSet(range(len(self.dims)))"
            )

        def reindex(
            index: Sequence[Expr],
        ) -> Sequence[Expr]:
            return [index[i] for i in inv]

        return reindex


@ir_dataclass
class SqueezeView(BaseView):
    @classmethod
    def create(cls, x: IRNode, *, dim: int | None = None) -> IRNode:
        if is_storage_and_layout(x):
            storage, old_layout = as_storage_and_layout(x)
            new_size = []
            new_stride = []
            if dim is not None:
                if not isinstance(dim, int):
                    raise AssertionError(type(dim))
                if not (0 <= dim and dim < len(old_layout.size)):
                    raise AssertionError(
                        "Expected 0 <= dim and dim < len(old_layout.size)"
                    )

            for i, (size, stride) in enumerate(zip(old_layout.size, old_layout.stride)):
                if dim is None:
                    # Only append if dim is not squeezed out
                    if not V.graph.sizevars.is_size_one_or_false(size):
                        new_size.append(size)
                        new_stride.append(stride)
                else:
                    if i != dim:
                        new_size.append(size)
                        new_stride.append(stride)
                    else:
                        if size != 1:
                            raise AssertionError("expected squeezed size to be 1")

            new_layout = FixedLayout(
                old_layout.device,
                old_layout.dtype,
                new_size,
                new_stride,
                old_layout.offset,
                old_layout.is_pinned,
            )
            return ReinterpretView(data=storage, layout=new_layout)

        if dim is None:
            return View.create(
                x,
                [
                    s
                    for s in x.get_size()
                    if not V.graph.sizevars.is_size_one_or_false(s)
                ],
            )
        else:
            if x.get_size()[dim] != 1:
                raise AssertionError("Expected x.get_size()[dim] == 1")
            return View.create(x, [s for i, s in enumerate(x.get_size()) if i != dim])

    @staticmethod
    def squeezer(
        size: Sequence[Expr],
    ) -> tuple[list[int], Callable[[Sequence[Expr]], tuple[Expr, ...]]]:
        new_size = [s for s in size if s != 1]
        not_one = [i for i, s in enumerate(size) if s != 1]
        length = len(size)

        def reindex(index: Sequence[Expr]) -> tuple[Expr, ...]:
            if len(index) != len(not_one):
                raise AssertionError(f"{index} {not_one}")
            new_index: list[Expr] = [sympy.S.Zero] * length
            for idx, s in zip(not_one, index):
                new_index[idx] = s
            return tuple(new_index)

        return new_size, reindex

    def __init__(self, data: object) -> None:
        raise AssertionError("use SqueezeView.create()")


@ir_dataclass
class GenericView(BaseView):
    size: Sequence[Expr]
    reindex: Callable[[Sequence[Expr]], Sequence[Expr]]

    def make_reindexer(
        self,
    ) -> Callable[[Sequence[Expr]], Sequence[Expr]]:
        return self.reindex

    def reindex_str(self) -> str:
        index_old = [
            sympy_index_symbol_with_prefix(SymT.INDEX, n) for n in range(len(self.size))
        ]
        index_new = list(self.reindex(index_old))
        return f"lambda {', '.join(map(str, index_old))}: {index_new}"

    def __str__(self) -> str:
        return self.str_helper(
            [self.data, f"size={self.size}", f"reindex={self.reindex_str()}"]
        )

    __repr__ = __str__

    @classmethod
    def create(
        cls,
        x: IRNode,
        new_size: Sequence[Expr],
        reindex: Callable[[Sequence[Expr]], Sequence[Expr]],
    ) -> BaseView:
        return cls(data=x, size=list(new_size), reindex=reindex)

    def get_size(self) -> Sequence[Expr]:
        return self.size


@ir_dataclass
class View(GenericView):
    """
    This class handles tensor reshaping by computing appropriate index transformations
    to map the new shape back to the original storage layout.
    """

    @staticmethod
    def handle_negative_index(idx: Expr, size: Expr) -> Expr:
        idx = sympy.expand(idx)
        size = sympy.expand(size)
        evaluate_expr = V.graph.sizevars.shape_env.evaluate_expr
        if evaluate_expr(sympy.Lt(idx, 0)):
            idx = idx + size
        return idx

    @classmethod
    @override
    def create(cls, x: IRNode, new_size: Sequence[Expr]) -> IRNode:  # type: ignore[override]
        if not isinstance(new_size, Sequence):
            raise AssertionError(type(new_size))
        old_size, new_size = cls.resolve_negative_size(x.get_size(), new_size)

        # Skip pointless views
        if V.graph.sizevars.statically_known_list_equals(old_size, new_size):
            return x

        unbacked_symbols_in_sizes = (
            len(free_unbacked_symbols(old_size)) > 0
            or len(free_unbacked_symbols(new_size)) > 0
        )
        is_contiguous = is_dense_contiguous_storage_and_layout(x)

        def create_reinterpret_view(
            inp: IRNode, new_size: Sequence[Expr], new_stride: Sequence[Expr]
        ) -> ReinterpretView:
            inp = ExternKernel.require_exact_strides(
                inp, FlexibleLayout.contiguous_strides(inp.get_size())
            )
            storage, old_layout = as_storage_and_layout(inp)
            new_layout = FixedLayout(
                old_layout.device,
                old_layout.dtype,
                new_size,
                new_stride,
                old_layout.offset,
                old_layout.is_pinned,
            )
            return ReinterpretView(data=storage, layout=new_layout)

        def handle_unbacked_or_dynamic_reshape(
            x: IRNode,
        ) -> IRNode:
            """
            Handle the case where view is not possible with current strides.
            Try dynamic_reshape_indexer first; if it fails with unbacked
            symbols (guard_or_false can't resolve comparisons), fall back
            to making the tensor contiguous.
            """
            nonlocal old_size, new_size
            try:
                reindex = cls.dynamic_reshape_indexer(old_size, new_size)
            except GuardOnDataDependentSymNode:
                # dynamic_reshape_indexer cannot handle unbacked SymInts
                # because guard_or_false can't resolve size comparisons.
                # https://github.com/pytorch/pytorch/issues/145561
                reindex = None
            if reindex is not None and (
                all(map(is_affine_indexing, reindex(cls._view_symbols(new_size))))
                or V.choices.use_modular_indexing(
                    x.get_device(),
                    numel=sympy_product(new_size),
                    kind=lambda: cls._merge_kind(x, new_size, reindex),
                )
            ):
                return cls(data=x, size=list(new_size), reindex=reindex)
            # Merging dims needs ModularIndexing, and consumers may offset the
            # index (cat, pad, slice), so even a merge that simplifies over the
            # view's own range is not safe to inline. Make the input contiguous
            # (a copy unless its layout is still flexible) and reinterpret it.
            x = ExternKernel.require_contiguous(x)
            return create_reinterpret_view(
                x, new_size, FlexibleLayout.contiguous_strides(new_size)
            )

        if 0 in new_size:

            def fake_reindex(index: Any) -> tuple[int, ...]:
                return tuple([0] * len(old_size))

            return cls(data=x, size=list(new_size), reindex=fake_reindex)

        # TODO: a new class for FixedTransferLayout that output layout is constrained by input layout
        elif is_contiguous:
            # Input is contiguous, output can use contiguous strides
            return create_reinterpret_view(
                x, new_size, FlexibleLayout.contiguous_strides(new_size)
            )

        # Input is non-contiguous. Check if we can get storage/layout.
        if not is_storage_and_layout(x):
            # Can't get storage/layout (e.g., for Pointwise nodes)
            return handle_unbacked_or_dynamic_reshape(x)

        # Try to compute valid output strides.
        # ReinterpretView stores an index map derived from this layout, so the
        # backing storage must not remain flexible after the view is created.
        storage, old_layout = as_storage_and_layout(x)

        old_stride = old_layout.stride

        # Convert sympy exprs to SymInt for _compute_stride, then convert back
        old_size_symint = V.graph.sizevars.to_symints_or_ints(old_size)
        old_stride_symint = V.graph.sizevars.to_symints_or_ints(old_stride)
        new_size_symint = V.graph.sizevars.to_symints_or_ints(new_size)

        from torch._subclasses.fake_impls import _compute_stride

        # Use size_oblivious=True for unbacked symbols to avoid DDE errors
        new_stride_symint = _compute_stride(
            old_size_symint,
            old_stride_symint,
            new_size_symint,
            size_oblivious=unbacked_symbols_in_sizes,
        )

        if new_stride_symint is not None:
            # Convert SymInt back to sympy expressions
            new_stride = [
                s.node.expr if hasattr(s, "node") else sympy.Integer(s)
                for s in new_stride_symint
            ]
            # View is possible with computed strides
            new_layout = FixedLayout(
                old_layout.device,
                old_layout.dtype,
                new_size,
                new_stride,
                old_layout.offset,
                old_layout.is_pinned,
            )
            return ReinterpretView(data=storage, layout=new_layout)

        # View not possible with current strides
        return handle_unbacked_or_dynamic_reshape(x)

    @staticmethod
    def resolve_negative_size(
        old_size: Sequence[Expr], new_size: Sequence[Expr]
    ) -> tuple[list[Expr], list[Expr]]:
        new_size = [V.graph.sizevars.simplify(x) for x in new_size]
        old_size = [V.graph.sizevars.simplify(x) for x in old_size]

        new_size = list(new_size)
        for i in range(len(new_size)):
            if new_size[i] == -1:
                new_size[i] = sympy.S.One
                new_size[i] = CleanDiv(sympy_product(old_size), sympy_product(new_size))
                break

        V.graph.sizevars.check_equals(sympy_product(old_size), sympy_product(new_size))
        return old_size, new_size

    _COPY_LIKE_OPS = OrderedSet(["load", "to_dtype", "constant", "index_expr"])

    @classmethod
    def _merge_kind(
        cls,
        x: IRNode,
        new_size: Sequence[Expr],
        reindex: Callable[[Sequence[Expr]], Sequence[Expr]],
    ) -> ModularIndexingUse:
        """
        Classify a view that merges dims of x for
        InductorChoices.use_modular_indexing:
        "view_linear" when the loads are affine once the view is inlined (a
        row-major merge of row-major loads) or the only non-affine loads touch
        far fewer elements than the view (labels or position tables broadcast
        over the merged dims, whose index arithmetic is negligible next to the
        affine traffic), "view_copy" when realizing x only copies an existing
        buffer (x is realized, or a load/cast of one), and, for fresh compute
        whose inlined loads need ModularIndexing, "view" when realizing x
        costs no extra pass (_realized_view_fuses) and "view_pass" when it
        does.
        """
        if is_storage_and_layout(x):
            return "view_copy"
        loader = x.make_loader()
        with allow_accessing_flexible_strides():
            rw = dependencies.extract_read_writes(
                lambda index: loader(reindex(index)), new_size
            )
        # the raw loads carry the reindex's FloorDiv/ModularIndexing; a
        # row-major merge of row-major loads simplifies back to affine, which
        # is what the kernel will see
        var_ranges = rw.var_ranges or {}
        sizevars = V.graph.sizevars

        def spans_modulus(e: Expr) -> bool:
            # A merged dim whose size is its own symbol (x.view(y.shape))
            # equals the product of the dims it merges only through the
            # view's size guard, which the range simplification does not
            # use: the modulus is left over, the load is still row-major.
            return (
                isinstance(e, ModularIndexing)
                and e.args[1] == 1
                and e.args[0] in var_ranges
                and sizevars.statically_known_leq(var_ranges[e.args[0]], e.args[2])
            )

        modular = [
            index
            for dep in rw.reads
            if isinstance(dep, dependencies.MemoryDep)
            and not is_affine_indexing(
                index := sizevars.simplify_with_ranges(dep.index, var_ranges).replace(
                    spans_modulus, lambda e: e.args[0]
                )
            )
        ]
        if not modular:
            return "view_linear"
        # the value range of an index bounds the elements the load touches
        # (a table indexed by d0 % 8 spans 8 rows, not the merged range);
        # symbolic sizes and indirect indices count as large
        if all(isinstance(s, (int, sympy.Integer)) for s in var_ranges.values()):
            bounds = {v: ValueRanges(0, int(s) - 1) for v, s in var_ranges.items()}
            spans: list[int] = []
            for index in modular:
                if not index.free_symbols <= bounds.keys():
                    break
                b = bound_sympy(index, bounds)
                span = b.upper - b.lower + 1
                if not isinstance(span, sympy.Integer):
                    break  # int_oo is not an Integer
                spans.append(int(span))
            else:
                hint = V.graph.sizevars.optimization_hint
                if 4 * sum(spans) <= hint(sympy_product(new_size)):
                    return "view_linear"
        inner = x
        while isinstance(inner, (MutableBox, BaseView)) and not isinstance(
            inner, ReinterpretView
        ):
            inner = inner.data
        # a view chain over a realized buffer, or a load/cast of one
        if isinstance(inner, (ReinterpretView, Buffer)) or (
            isinstance(inner, Pointwise)
            and inner.inner_fn_opcount().used_ops <= cls._COPY_LIKE_OPS
        ):
            return "view_copy"
        return "view" if cls._realized_view_fuses(x, new_size) else "view_pass"

    @staticmethod
    def _realized_view_fuses(x: IRNode, new_size: Sequence[Expr]) -> bool:
        """
        Whether realizing x, the fresh compute under a dim-merging view of
        new_size, is expected to cost no pass of its own. Realizing cuts the
        kernel at the view. The cut is free when x reads its large inputs in
        row-major order, so that it shares their loop order, and either the
        view has several users (those of the FX node being lowered: x is
        computed once instead of once per user) or x reads the result of a
        reduction that iterates over as many elements as x has (that
        reduction's kernel can store x). Otherwise the realized buffer needs
        its own kernel, a transposing one when x permutes its inputs, and its
        users read it in one more pass.
        """
        node = V.graph.current_node
        fuses = node is not None and len(node.users) > 1
        with allow_accessing_flexible_strides():
            rw = dependencies.extract_read_writes(x.make_loader(), x.get_size())
        var_ranges = rw.var_ranges or {}
        sizevars = V.graph.sizevars
        hint = sizevars.optimization_hint
        numel = sympy_product(new_size)
        reads_large_input = False
        for dep in rw.reads:
            buf = V.graph.try_get_buffer(dep.name)
            if not isinstance(dep, dependencies.MemoryDep) or buf is None:
                continue
            if isinstance(buf, ComputedBuffer) and isinstance(buf.data, Reduction):
                loops = [*buf.data.ranges, *buf.data.reduction_ranges]
                if sizevars.statically_known_equals(sympy_product(loops), numel):
                    fuses = True
            if 4 * hint(buf.get_numel()) < hint(numel):
                continue  # a table or per-row operand broadcast over the view
            index = sizevars.simplify_with_ranges(dep.index, var_ranges)
            if dep.is_indirect() or not is_affine_indexing(index):
                return False
            strides = sizevars.stride_vars(index, list(var_ranges))
            # a stride without a hint (unbacked) cannot be ordered
            hints = [abs(hint(s, fallback=0)) for s in strides if s != 0]
            if 0 in hints or hints != sorted(hints, reverse=True):
                return False
            reads_large_input = True
        return fuses and reads_large_input

    @staticmethod
    def _view_symbols(new_size: Sequence[_IntLike]) -> list[sympy.Symbol]:
        return [
            sympy_index_symbol_with_prefix(SymT.VIEW, i) for i in range(len(new_size))
        ]

    @classmethod
    def dynamic_reshape_indexer(
        cls,
        old_size: Sequence[_IntLike],
        new_size: Sequence[_IntLike],
        dense_dim: int | None = None,
    ) -> Callable[[Sequence[_T]], Sequence[_V]]:
        try:
            reindex = cls._dynamic_reshape_indexer(old_size, new_size, dense_dim)
        except (AssertionError, GuardOnDataDependentSymNode, IndexError):
            # optimistic algorithm failed, lets do a fallback
            flat = [sympy_product(old_size)]
            reindex1 = cls._dynamic_reshape_indexer(old_size, flat)
            reindex2 = cls._dynamic_reshape_indexer(flat, new_size)
            reindex = fuse_reindexing(reindex1, reindex2)
        return reindex

    @staticmethod
    def _dynamic_reshape_indexer(
        old_size: Sequence[Expr],
        new_size: Sequence[Expr],
        dense_dim: int | None = None,
    ) -> Callable[[Sequence[Expr]], Sequence[Expr]]:
        """
        Perform a reshape entirely by modifying indexing math
        """
        guard_or_false = V.graph.sizevars.guard_or_false

        def compare_sizes(a: Expr, b: Expr) -> int:
            """
            Compare two symbolic sizes, returning -1 if a < b, 0 if a == b, 1 if a > b.

            For unbacked symbols, guard_or_false returns False, so we fall back
            to divisibility checks.
            """
            if guard_or_false(sympy.Eq(a, b)):
                return 0
            if guard_or_false(sympy.Lt(a, b)):
                return -1
            if guard_or_false(sympy.Gt(a, b)):
                return 1

            # Divisibility fallback for unbacked symbols:
            # e.g. comparing u0 vs u0*u1, statically_known_multiple_of(u0*u1, u0)
            # returns True so we take the merge path (return -1).
            # The merge reindex for old=[u0, u1] -> new=[u0*u1] is:
            #   for k in range(u0 * u1):
            #     i = k // u1
            #     j = k % u1
            #     z[k] = x[i, j] + 1
            # Two cases where this could seem wrong but is still safe:
            #   u1=1: the merge reindex is correct since the extra dim is
            #         size 1 (a no-op). e.g. k // 1 = k, k % 1 = 0.
            #   u0=0: loop is range(0), no kernel runs, result doesn't matter.

            if V.graph.sizevars.statically_known_multiple_of(b, a):
                return -1
            if V.graph.sizevars.statically_known_multiple_of(a, b):
                return 1

            raise GuardOnDataDependentSymNode(sympy.Eq(a, b))

        def check_equals_or_raise(a: Expr, b: Expr) -> None:
            if V.graph.sizevars.statically_known_equals(a, b):
                return
            # For unbacked symbols check_equals() adds a runtime assert instead
            # of raising. That is only safe when both stacks are empty: every
            # other size has been matched, and for a valid reshape the total
            # sizes must match, so a == b must hold.
            if stack_old or stack_new:
                raise GuardOnDataDependentSymNode(sympy.Eq(a, b))
            V.graph.sizevars.check_equals(a, b)

        # TODO: These symbols may not escape, if they don't assert so and
        # treat them as temporary
        vars = View._view_symbols(new_size)

        stack_new = list(zip(vars, new_size))
        stack_old = list(old_size)

        # process the dense dim first
        reordering_dense_dim = (
            dense_dim is not None
            and dense_dim != len(stack_old) - 1
            and len(new_size) == 1
        )
        if reordering_dense_dim:
            if dense_dim is None:  # mypy
                raise AssertionError("Expected dense_dim is not None")
            old_dim = stack_old.pop(dense_dim)
            stack_old.append(old_dim)

        view_expr = []
        while stack_new and stack_old:
            size_old = stack_old.pop()
            var, size_new = stack_new.pop()
            if size_old == 1:
                view_expr.append(sympy.S.Zero)
                stack_new.append((var, size_new))  # re-add
            elif size_new == 1:
                stack_old.append(size_old)  # re-add
            elif compare_sizes(size_new, size_old) == 0:
                view_expr.append(var)
            elif compare_sizes(size_new, size_old) < 0:
                while compare_sizes(size_new, size_old) < 0:
                    var2, size_new2 = stack_new.pop()
                    var = var2 * size_new + var
                    size_new = size_new * size_new2
                view_expr.append(var)
                check_equals_or_raise(size_new, size_old)
            elif compare_sizes(size_new, size_old) > 0:
                divisor = sympy.S.One
                modulus = size_old
                view_expr.append(ModularIndexing(var, divisor, modulus))
                divisor = divisor * modulus
                while compare_sizes(size_new, size_old) > 0:
                    modulus = stack_old.pop()
                    view_expr.append(ModularIndexing(var, divisor, modulus))
                    divisor = divisor * modulus
                    size_old = size_old * modulus
                check_equals_or_raise(size_new, size_old)
            else:
                raise AssertionError

        while stack_old:
            size_old = stack_old.pop()
            V.graph.sizevars.check_equals(size_old, 1)
            view_expr.append(sympy.S.Zero)

        while stack_new:
            var, size_new = stack_new.pop()
            V.graph.sizevars.check_equals(size_new, 1)

        if dense_dim is not None and len(new_size) == 1:
            view_expr.reverse()
            # Move the last expression (dense dim) to its original position
            dense_expr = view_expr.pop()
            view_expr.insert(dense_dim, dense_expr)
        else:
            view_expr.reverse()

        if len(view_expr) != len(old_size):
            raise AssertionError("Expected len(view_expr) == len(old_size)")

        def reindex(
            index: Sequence[Expr],
        ) -> Sequence[Expr]:
            if len(index) != len(vars):
                raise AssertionError((len(index), len(vars)))
            replacements = dict(zip(vars, index))
            return tuple(sympy_subs(x, replacements) for x in view_expr)

        return reindex


@ir_dataclass
class ReinterpretView(BaseView):
    """Pretend our storage has a different layout (a view over raw storage)"""

    layout: Layout

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.data, BaseView):
            object.__setattr__(self, "data", self.data.unwrap_view())
        # self.layout indexes raw storage, so it is only valid if the base
        # buffer's strides can no longer change. A flexible base can still be
        # reordered or padded at freeze time (e.g. comprehensive padding),
        # which would silently invalidate this view. See #192575.
        base_layout = self.data.maybe_get_layout()
        if config.test_configs.strict_flexible_layout_strides and isinstance(
            base_layout, FlexibleLayout
        ):
            raise AssertionError(
                f"ReinterpretView created over a flexible layout: {base_layout}. "
                "Freeze the base first, e.g. via as_storage_and_layout(x). "
                "(Strict mode: config.test_configs.strict_flexible_layout_strides.)"
            )

    def __str__(self) -> str:
        return self.str_helper(
            [
                self.data,
                self.layout,
            ]
        )

    __repr__ = __str__

    def get_name(self) -> str:
        return self.data.get_name()

    def get_read_names(self) -> OrderedSet[str]:
        return OrderedSet([self.get_name()])

    def get_device(self) -> torch.device | None:
        return self.layout.device

    def get_origin_node(self) -> torch.fx.Node | None:
        return None

    @property
    def dtype(self) -> torch.dtype:
        return self.layout.dtype

    def get_size(self) -> Sequence[Expr]:
        return list(self.layout.size)

    def get_stride(self) -> Sequence[Expr]:
        return list(self.layout.stride)

    def make_loader(self) -> Callable[[Sequence[Expr]], OpsValue]:
        def loader(index: Sequence[Expr]) -> OpsValue:
            indexer = self.layout.make_indexer()
            name = self.get_name()
            device = ConstantBuffer.override_device
            if device is not None and name in V.graph.constants:
                name = V.graph.constant_name(name, device)
            tmp_loader = ops.load(name, indexer(index))
            if self.layout.dtype != self.data.dtype:
                return ops.to_dtype_bitcast(tmp_loader, self.dtype, self.data.dtype)
            else:
                return tmp_loader

        return loader

    def make_indexer(self) -> Callable[[Sequence[Expr]], Expr]:
        return self.layout.make_indexer()

    def get_layout(self) -> Layout:
        return self.layout

    def freeze_layout(self) -> None:
        pass

    @cache_on_self_and_args("ReinterpretView")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        return (
            get_free_symbols(self.layout.size, unbacked_only)
            | get_free_symbols(self.layout.stride, unbacked_only)
            | get_free_symbols(self.layout.offset, unbacked_only)
        )

    def codegen_reference(self, writer: IndentedBuffer | None = None) -> str:
        # reinterpret_tensor is similar to as_strided except:
        # - offset is added to the existing offset (rather than replacing it)
        # - view tracking is disabled similar to unsafe_view
        return V.graph.wrapper_code.codegen_reinterpret_view(
            self.data,
            self.layout.size,
            self.layout.stride,
            self.layout.offset,
            writer.writeline if writer is not None else V.graph.wrapper_code.writeline,
            dtype=self.layout.dtype,
        )

    def num_reads(self) -> int:
        return 1


@ir_dataclass
class DtypeView(BaseView):
    """Pretend our storage has a different type"""

    target_dtype: torch.dtype

    @classmethod
    def create(cls, x: IRNode, new_dtype: torch.dtype) -> BaseView:
        if is_storage_and_layout(x):
            storage, old_layout = as_storage_and_layout(x)
            new_layout = FixedLayout(
                old_layout.device,
                new_dtype,
                old_layout.size,
                old_layout.stride,
                old_layout.offset,
                old_layout.is_pinned,
            )
            return ReinterpretView(data=storage, layout=new_layout)
        return DtypeView(data=x, target_dtype=new_dtype)

    def __str__(self) -> str:
        return self.str_helper([self.data, self.target_dtype])

    __repr__ = __str__

    @property
    def dtype(self) -> torch.dtype:
        return self.target_dtype

    def get_size(self) -> Sequence[Expr]:
        return self.data.get_size()

    def make_reindexer(self) -> Callable[[Sequence[Expr]], Sequence[Expr]]:
        def reindex(index: Sequence[Expr]) -> Sequence[Expr]:
            return index

        return reindex

    def make_loader(self) -> Callable[[Sequence[Expr]], OpsValue]:
        inner = self.data.make_loader()

        def loader(idx: Sequence[Expr]) -> OpsValue:
            return ops.to_dtype_bitcast(inner(idx), self.target_dtype, self.data.dtype)

        return loader


class SliceView(View):
    """View that represents a slice along a single dimension.

    Corresponds to tensor[..., start:end:step, ...].
    """

    @classmethod
    def create_with_size(
        cls,
        x: IRNode,
        dim: int,
        start: Expr,
        size: Expr,
        step: Expr,
    ) -> IRNode:
        new_size = list(x.get_size())
        new_size[dim] = size

        def reindex(
            index: Sequence[Expr],
        ) -> Sequence[Expr]:
            if len(index) != len(new_size):
                raise AssertionError(f"wrong ndim {index} {new_size}")
            index = list(index)
            index[dim] = index[dim] * step + start
            return index

        return cls(data=x, size=new_size, reindex=reindex)

    @classmethod
    def normalize_start_end(
        cls, x: IRNode, dim: int, start: int, end: int
    ) -> tuple[int, int]:
        """
        Normalize start and end such that both are in the range
        [0, x.get_size()[dim]] and start <= end.
        """
        sizevars = V.graph.sizevars
        dim_size = x.get_size()[dim]

        if (
            symbolic_shapes_config.backed_size_oblivious
            or any(free_unbacked_symbols(x) for x in (start, end, dim_size))
            or any(
                x.has(sympy.Min, sympy.Max, Min, Max)
                for x in (start, end, dim_size)
                if isinstance(x, Expr)
            )
        ):
            # Avoid hint-based comparisons for size-oblivious and unbacked bounds;
            # preserve symbolic Min/Max already present in the inputs.
            min_func = Min
            max_func = Max
        else:
            min_func = sizevars.evaluate_min
            max_func = sizevars.evaluate_max

        def clamp(x: Expr, lower: int, upper: int) -> Expr:
            clamped_lower = (
                x if sizevars.statically_known_geq(x, lower) else max_func(x, lower)
            )
            clamped_full = (
                clamped_lower
                if sizevars.statically_known_leq(clamped_lower, upper)
                else min_func(clamped_lower, upper)
            )
            return clamped_full

        def clamp_wrap(
            val: int | None, lower: int, upper: int, default: Expr | int
        ) -> Expr | int:
            if val is None:
                # TODO(rec): can this really happen?
                return default
            val = cls.handle_negative_index(val, dim_size)
            return clamp(val, lower, upper)

        start = clamp_wrap(start, 0, dim_size, 0)
        end = clamp_wrap(end, start, dim_size, dim_size)
        return start, end

    @classmethod
    def create(  # type: ignore[override]
        cls,
        x: IRNode,
        dim: int,
        start: int,
        end: int,
        step: int = 1,
        clamp: bool = True,
    ) -> IRNode:
        step = sympy.expand(step)
        if not (isinstance(step, Expr) or step > 0):
            raise AssertionError(step)
        try:
            if start == 0 and end >= 2**63 - 1 and step == 1:
                return x
        except TypeError:
            pass

        new_size = list(x.get_size())

        # NB: Ordinarily we default to clamping.
        # We only don't clamp for split_with_sizes. For split_with_sizes, sizes should be already valid
        # failing in this situation is ok, since invalid sizes could trigger silent errors.
        if clamp:
            start, end = cls.normalize_start_end(x, dim, start, end)

        new_size[dim] = FloorDiv(end - start + (step - 1), step)

        if is_storage_and_layout(x):
            # Fast path
            storage, old_layout = as_storage_and_layout(x)
            new_stride = list(old_layout.stride)
            new_stride[dim] = new_stride[dim] * step
            new_layout = FixedLayout(
                old_layout.device,
                old_layout.dtype,
                new_size,
                new_stride,
                old_layout.offset + old_layout.stride[dim] * start,
                old_layout.is_pinned,
            )
            return ReinterpretView(data=storage, layout=new_layout)

        # redirect to a generic view
        return cls.create_with_size(x, dim, start, new_size[dim], step)


@ir_dataclass
class BaseConstant(IRNode):
    dtype: torch.dtype
    device: torch.device

    def get_size(self) -> Sequence[Expr]:
        return ()

    def get_device(self) -> torch.device | None:
        return self.device

    def get_origin_node(self) -> torch.fx.Node | None:
        return None

    def get_reads(self) -> OrderedSet[Dep]:
        return OrderedSet()


@ir_dataclass
class Constant(BaseConstant):
    value: Any
    dtype: torch.dtype
    device: torch.device

    def make_loader(self) -> Callable[[Sequence[Expr]], OpsValue]:
        def loader(index: Sequence[Expr]) -> OpsValue:
            return ops.constant(self.value, self.dtype)

        return loader

    def realize(self) -> str | None:
        pass

    def constant_to_device(self, device: torch.device) -> IRNode:
        return Constant(value=self.value, dtype=self.dtype, device=device)


@ir_dataclass
class IndexingConstant(BaseConstant):
    index: Any
    dtype: torch.dtype
    device: torch.device

    def make_loader(self) -> Callable[[Sequence[Expr]], OpsValue]:
        def loader(index: Sequence[Expr]) -> OpsValue:
            return ops.index_expr(self.index, self.dtype)

        return loader

    def constant_to_device(self, device: torch.device) -> IRNode:
        return IndexingConstant(index=self.index, dtype=self.dtype, device=device)


def is_contiguous_strides_for_shape(
    stride: Sequence[_IntLike], shape: Sequence[_IntLike]
) -> bool:
    expected_stride = 1
    expected_stride_max = 1
    for x, y in reversed(tuple(zip(shape, stride))):
        if x == 1:
            continue

        if not V.graph.sizevars.statically_known_equals(
            y, expected_stride
        ) and not V.graph.sizevars.statically_known_equals(y, expected_stride_max):
            return False

        expected_stride_max *= Max(1, x)
        expected_stride *= x

    return True


def get_align_for_dtype(dtype: torch.dtype) -> int:
    return max(1, config.padding_alignment_bytes // dtype.itemsize)


class OutputSpec:
    """Abstract base for Layout, MultiOutputLayout, NoneLayout.
    Represents the memory layout of the output of an Operation."""

    def get_device(self) -> torch.device | None:
        raise NotImplementedError(type(self).__name__)

    def storage_size(self) -> int:
        raise NotImplementedError(type(self).__name__)

    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        raise NotImplementedError(type(self).__name__)


@ir_dataclass
class Layout(OutputSpec):
    """
    Layout base class

    Carries tensor meta-information including offset and
    whether it is pinned.
    """

    def __init__(
        self,
        device: torch.device,
        dtype: torch.dtype,
        size: Sequence[_IntLike],
        stride: Sequence[Expr] | None = None,
        offset: Expr = Integer(0),
        is_pinned: bool = False,
    ) -> None:
        if stride is None:
            stride = FlexibleLayout.contiguous_strides(size)
        # pyrefly: ignore [read-only]
        self.device = device
        self.dtype = dtype
        if len(size) != len(stride):
            raise AssertionError(f"size={size}, stride={stride}")
        if not all(isinstance(s, _IntLike) for s in size):
            raise AssertionError("Expected all(isinstance(s, _IntLike) for s in size)")
        self._size = size
        self._stride = stride
        self._offset = offset
        self.is_pinned = is_pinned
        # is_pinned implies cpu
        if not ((not self.is_pinned) or (self.device.type == "cpu")):
            raise AssertionError("Only CPU tensors can be pinned")

    @property
    def size(self) -> Sequence[_IntLike]:
        return self._size

    @size.setter
    def size(self, value: Sequence[_IntLike]) -> None:
        self._size = value

    @property
    def stride(self) -> Sequence[Expr]:
        return self._stride

    @stride.setter
    def stride(self, value: Sequence[Expr]) -> None:
        self._stride = value

    def stride_hint(self) -> Sequence[Expr]:
        """
        Like .stride, but allowed on an unfrozen FlexibleLayout; for heuristics
        only. See Note [FlexibleLayout strides].
        """
        return self.stride

    @property
    def offset(self) -> Expr:
        return self._offset

    @offset.setter
    def offset(self, value: Expr) -> None:
        self._offset = value

    def __str__(self) -> str:
        offset = ""
        if self.offset != 0:
            offset = f", offset={self.offset}"

        device_index_str = "" if self.device.index is None else f":{self.device.index}"
        is_pinned_str = ""
        if self.is_pinned:
            is_pinned_str = f", is_pinned={self.is_pinned}"
        return (
            f"{type(self).__name__}('{self.device.type}{device_index_str}', {self.dtype}, "
            f"size={self.size}, stride={self.stride_hint()}{offset}{is_pinned_str})"
        )

    __repr__ = __str__

    def get_device(self) -> torch.device:
        return self.device

    def get_example(self) -> torch.Tensor:
        with V.fake_mode:
            return torch.empty_strided(
                convert_shape_to_symint(self.size),
                convert_shape_to_symint(self.stride_hint()),
                dtype=self.dtype,
                device=self.device,
                pin_memory=self.is_pinned,
            )

    def is_contiguous(self) -> bool:
        return is_contiguous_strides_for_shape(self.stride_hint(), self.size)

    @staticmethod
    def is_channels_last_contiguous(
        shape: Sequence[_IntLike], strides: Sequence[_IntLike]
    ) -> bool:
        ndim = len(shape)
        if ndim not in [4, 5] or shape[1] == 1:
            return False
        for left, right, size in zip(
            # pyrefly: ignore [bad-specialization]
            strides,
            # pyrefly: ignore [bad-specialization]
            make_channels_last_strides_for(shape),
            shape,
        ):
            if size != 1 and left != right:
                return False
        return True

    def is_transposed(self) -> bool:
        for left, right, size in zip(
            self.stride_hint(),
            reversed(FlexibleLayout.contiguous_strides(list(reversed(self.size)))),
            self.size,
        ):
            if size != 1 and left != right:
                return False
        return True

    @staticmethod
    def _stride_expr_ge_or_false(
        left: _IntLike, right: _IntLike, *, layout_sizes: Sequence[_IntLike] = ()
    ) -> bool:
        """
        Returns true if left is symbolically greater than or equal to right,
        assuming both expressions are tensor strides. layout_sizes must describe
        this same layout; the ordering need only hold for its nonempty instances,
        whose dimensions are positive.
        """
        sizevars = V.graph.sizevars
        if sizevars.guard_or_false(sympy.Eq(right, 0)):
            return True
        if sizevars.guard_or_false(sympy.Eq(left, 0)):
            return False
        # Prove unbacked divisibility structurally, and keep SymPy from
        # introducing reciprocal powers into any backed-symbol guard.
        if sizevars.guard_or_false(sympy.Ge(left, right)):
            return True
        if sizevars.statically_known_multiple_of(left, right):
            quotient = FloorDiv(left, right)
            # Stronger divisibility proofs must not imply stronger ordering facts.
            # For left=256*u0 and right=256, divisibility holds even when u0=0,
            # but left >= right does not. Require a positive quotient unless it
            # equals a dimension of this same tensor. Then u0=0 makes it empty,
            # where stride ordering is irrelevant: there are no elements to access.
            # Every nonempty instance has u0>=1, so left >= right holds.
            if sizevars.statically_known_gt(quotient, 0) or any(
                sizevars.statically_known_equals(quotient, size)
                for size in layout_sizes
            ):
                return True
        return sizevars.statically_known_gt(left, 0) and sizevars.guard_or_false(
            sympy.Eq(Mod(left, right), 0)
        )

    def is_stride_ordered(self, order: Sequence[int]) -> bool:
        stride_hint = self.stride_hint()
        if len(stride_hint) != len(order):
            raise AssertionError("Expected len(self.stride) == len(order)")

        # ignore dimensions of size 1, they don't affect layout
        non_1_indices = [
            i
            for i, dim in enumerate(self.size)
            if not V.graph.sizevars.statically_known_equals(dim, 1)
        ]

        stride = [stride_hint[i] for i in non_1_indices]
        order: Sequence[int] = [order[i] for i in non_1_indices]

        def sorted_indices(arr: Sequence[int]) -> Sequence[int]:
            sorted_arr = sorted(arr)
            return [sorted_arr.index(element) for element in arr]

        # since we may have removed dimensions, need to re-sort & re-index order
        order = sorted_indices(order)

        # reorder the stride given order
        stride_ordered = [-1] * len(order)
        for i in range(len(order)):
            stride_ordered[order[i]] = stride[i]
        # check if it is in ascending order
        for i in range(len(order) - 1):
            left = stride_ordered[i]
            right = stride_ordered[i + 1]
            if V.graph.sizevars.guard_or_false(sympy.Eq(left, right)):
                continue
            if self._stride_expr_ge_or_false(left, right, layout_sizes=self.size):
                return False
            if not self._stride_expr_ge_or_false(right, left, layout_sizes=self.size):
                return False
        return True

    def is_channels_last_stride_ordered(self) -> bool:
        # create channels_last order(NCHW, NCDHW, the C is the first order).
        order = [0] + list(reversed(range(1, len(self.stride_hint()) - 1)))
        order = [len(order)] + order
        return self.is_stride_ordered(order)

    @staticmethod
    def _pad_strides(
        in_strides: Sequence[int], size: Sequence[Expr], dtype: torch.dtype
    ) -> Sequence[int]:
        """
        The padding does not change stride order but makes sure all strides larger
        than the threshold are multiple of align.
        """
        align = get_align_for_dtype(dtype)
        if len(in_strides) == 0:
            return in_strides

        if not config.pad_channels_last and Layout.is_channels_last_contiguous(
            size, in_strides
        ):
            return in_strides

        current_fx_node = V.get_current_node()
        if hasattr(current_fx_node, "meta") and current_fx_node.meta.get(
            "dislike_padding", False
        ):
            return in_strides

        # Skip padding the strides for dynamic shapes based on config.pad_dynamic_shape
        # Checking both shape and strides, as there are cases where only one is dynamic
        is_dynamic = not all(
            isinstance(s, (int, sympy.Integer))
            for s in itertools.chain(in_strides, size)
        )
        if not config.pad_dynamic_shapes and is_dynamic:
            return in_strides

        shape_env = V.graph._shape_env if hasattr(V.graph, "_shape_env") else None

        def contains_unbacked_symints(expr: Expr | int) -> bool:
            if shape_env is None:
                return False
            if not isinstance(expr, Expr):
                return False
            return any(shape_env.is_unbacked_symint(s) for s in expr.free_symbols)

        # Skip padding the strides when it contains unbacked symints for now.
        if shape_env and any(contains_unbacked_symints(s) for s in in_strides):
            return in_strides

        stride_order = get_stride_order(in_strides, shape_env)
        fill_order = stride_order2fill_order(stride_order)

        new_strides = [0 for _ in range(len(in_strides))]
        # since we pad when the layout is flexible, we can decide the
        # smallest stride to be 1.
        new_strides[fill_order[0]] = 1

        padded = False
        for rank, idx in enumerate(fill_order[1:], start=1):
            prev_idx = fill_order[rank - 1]
            stride = new_strides[prev_idx] * size[prev_idx]
            # Static stride and meets padding conditions OR
            # Dynamic stride and config.pad_dynamic_shape=True
            require_padding = (
                isinstance(stride, (int, sympy.Integer))
                and stride > config.padding_stride_threshold
                and stride % align != 0
            ) or (isinstance(stride, Expr) and config.pad_dynamic_shapes)
            new_strides[idx] = stride
            if require_padding:
                new_strides[idx] = ceildiv(stride, align) * align
                padded = True

        if not padded:
            # Consider a tensor with shape [256, 1, 5, 5]
            # Avoid strides like [25, 5, 5, 1] being padded to equivalent strides
            # [25, 25, 5, 1].
            return in_strides

        # pyrefly: ignore [bad-assignment]
        metrics.num_comprehensive_padding += 1
        return new_strides

    def pad_strides(self) -> None:
        if not isinstance(self, FlexibleLayout):
            raise AssertionError(type(self))
        if self._stride is None:
            raise AssertionError("Expected self.stride is not None")
        self.stride = self._pad_strides(self._stride, self.size, self.dtype)

    def should_pad_strides(self) -> bool:
        return config.comprehensive_padding and isinstance(self, FlexibleLayout)

    def as_fixed(self) -> FixedLayout:
        if isinstance(self, FixedLayout):
            return self

        if self.should_pad_strides():
            self.pad_strides()
        return FixedLayout(
            self.device,
            self.dtype,
            self.size,
            self.stride_hint(),
            self.offset,
            self.is_pinned,
        )

    def make_indexer(self) -> Callable[[Sequence[Expr]], Expr]:
        if not FlexibleLayout.allow_indexing:
            raise AssertionError(f"convert {type(self).__name__} to FixedLayout first")
        return self.as_fixed().make_indexer()

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Layout)
            and self.device == other.device
            and self.dtype == other.dtype
            and self.size == other.size
            and self.stride_hint() == other.stride_hint()
            and self.offset == other.offset
            and self.is_pinned == other.is_pinned
        )

    def storage_size(self) -> Expr:
        stride = self.stride_hint()
        return compute_required_storage_length(self.size, stride, self.offset)  # type: ignore[arg-type]

    @cache_on_self_and_args("Layout")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        return (
            get_free_symbols(self.size, unbacked_only)
            | get_free_symbols(self.stride_hint(), unbacked_only)
            | get_free_symbols(self.offset, unbacked_only)
        )


class FixedLayout(Layout):
    """A Tensor layout we cannot change"""

    def make_indexer(self) -> Callable[[Sequence[Expr]], Expr]:
        """A closure containing math to read a given element"""
        return _fixed_indexer(self.size, self.stride, self.offset)


# Note [FlexibleLayout strides]
# A FlexibleLayout's strides can still change until it is frozen: freezing may
# reorder them (decide_layout, require_stride_order) or pad them (comprehensive
# padding). Code whose result outlives freezing (a view, a kernel argument, a
# decision that is never rechecked) must freeze first, e.g. via
# as_storage_and_layout(x). Heuristics that tolerate a stale value use
# stride_hint() / get_stride_hint(); code that only analyzes a loop body runs
# under allow_accessing_flexible_strides(). Strict mode
# (config.test_configs.strict_flexible_layout_strides) raises on any other read.
class FlexibleLayout(Layout):
    """
    A Tensor layout that we are allowed to change

    Assumption: layout change should NOT add or remove free symbols
    """

    # Permit indexing and stride reads without freezing or erroring; only set
    # inside allow_accessing_flexible_strides().
    allow_indexing = False

    def stride_hint(self) -> Sequence[Expr]:
        return self._stride

    def get_fixed_layout_without_freezing(self) -> FixedLayout:
        """
        Compute what the strides would be if this layout were frozen,
        without actually modifying the layout. This is used for speculative
        stride computation during Triton template code generation.
        """
        # Create a temporary copy and use as_fixed to keep freezing path in sync
        return copy.deepcopy(self).as_fixed()

    # WARNING!  This doesn't handle zero size tensors correctly
    @staticmethod
    def contiguous_strides(sizes: Sequence[int]) -> list[Expr]:
        if len(sizes) == 0:
            return []
        reversed_strides = [sympy.S.One]
        for size in reversed(sizes[1:]):
            reversed_strides.append(size * reversed_strides[-1])
        return list(reversed(reversed_strides))

    @staticmethod
    def fill_ordered(sizes: Sequence[int], order: Sequence[int]) -> list[Expr]:
        """
        Create a stride based on the order the dimensions should be filled in.

        In this format, channels last would be:
            [1, 3, 2, 0]
        """
        if OrderedSet(range(len(sizes))) != OrderedSet(order):
            raise AssertionError((sizes, order))
        next_stride = sympy.S.One
        strides = [None] * len(order)

        for i in order:
            strides[i] = next_stride
            next_stride = next_stride * sizes[i]
        return strides

    @staticmethod
    def stride_ordered(sizes: Sequence[int], order: Sequence[int]) -> Sequence[Expr]:
        """
        Create a stride based on the sorted order of a permuted range.

        In this format, channels last would be:
            [3, 0, 2, 1]
        """
        if OrderedSet(range(len(sizes))) != OrderedSet(order):
            raise AssertionError(
                "Expected OrderedSet(range(len(sizes))) == OrderedSet(order)"
            )
        fill_order = stride_order2fill_order(order)
        return FlexibleLayout.fill_ordered(sizes, fill_order)

    @staticmethod
    def stride_ordered_for_memory_format(
        sizes: Sequence[int], memory_format: torch.memory_format
    ) -> Sequence[Expr]:
        """
        Create a stride based on a memory format.

        Memory format is translasted into a stride order,
        so channels_last is the same as:
            FlexibleLayout.stride_ordered(sizes, [3, 0, 2, 1])

        This interface does not support memory_format `torch.preserve_format`
        which should be used to deduce a format from another source
        """
        if memory_format == torch.channels_last:
            return FlexibleLayout.stride_ordered(sizes, NHWC_STRIDE_ORDER)
        elif memory_format == torch.channels_last_3d:
            return FlexibleLayout.stride_ordered(sizes, NHWDC_STRIDE_ORDER)
        elif memory_format == torch.contiguous_format:
            return FlexibleLayout.contiguous_strides(sizes)
        else:
            log.debug(
                "stride_ordered_for_memory_format, unsuppored memory_format: %s",
                memory_format,
            )
            raise NotImplementedError

    @staticmethod
    def same_ordered(
        sizes: Sequence[int], stride: Sequence[_IntLike]
    ) -> Sequence[Expr]:
        """
        Create a stride that has the same stride order as given stride

        For example, if given stride is [1000, 1, 100, 10],
        the fill order should be [1, 3, 2, 0]
        """
        if len(sizes) != len(stride):
            raise AssertionError("Expected len(sizes) == len(stride)")
        stride = V.graph.sizevars.guarding_hints_or_throw(stride)
        fill_order = sorted(range(len(stride)), key=stride.__getitem__)
        return FlexibleLayout.fill_ordered(sizes, fill_order)

    @property
    def size(self) -> Sequence[Expr]:
        return self._size

    @size.setter
    def size(self, value: Sequence[Expr]) -> None:
        self.assert_free_symbol_uses_unchanged("size", value)
        self._size = value

    @property
    def stride(self) -> Sequence[Expr]:
        # 0-dim layouts have no strides that freezing could change, so reading
        # them is always safe (e.g. scalar carried inputs of while_loop).
        if (
            config.test_configs.strict_flexible_layout_strides
            and not FlexibleLayout.allow_indexing
            and len(self._stride) > 0
        ):
            raise AssertionError(
                "Reading strides of an unfrozen FlexibleLayout. They can still "
                "change when the layout is frozen (reordering, padding); "
                "persisting them causes silent wrong results. Freeze first via "
                "as_storage_and_layout(x), or use stride_hint() in heuristics "
                "that tolerate stale values. (Strict mode: "
                "config.test_configs.strict_flexible_layout_strides.)"
            )
        return self._stride

    @stride.setter
    def stride(self, value: Sequence[Expr]) -> None:
        self.assert_free_symbol_uses_unchanged("stride", value)
        self._stride = value

    @property
    def offset(self) -> Expr:
        return self._offset

    @offset.setter
    def offset(self, value: Expr) -> None:
        self.assert_free_symbol_uses_unchanged("offset", value)
        self._offset = value

    def as_stride_order(
        self, order: Sequence[int], allow_padding: bool = False
    ) -> FixedLayout:
        new_stride = self.stride_ordered(self.size, order)
        if self.should_pad_strides() and allow_padding:
            new_stride = self._pad_strides(new_stride, self.size, self.dtype)

        return FixedLayout(
            self.device,
            self.dtype,
            self.size,
            new_stride,
            self.offset,
            self.is_pinned,
        )

    def as_exact_strides(
        self, exact_strides: Sequence[_IntLike], allow_padding: bool = False
    ) -> FixedLayout:
        new_stride = exact_strides
        if self.should_pad_strides() and allow_padding:
            new_stride = self._pad_strides(new_stride, self.size, self.dtype)

        return FixedLayout(
            self.device,
            self.dtype,
            self.size,
            new_stride,
            self.offset,
            self.is_pinned,
        )

    def as_fill_order(self, order: Sequence[int]) -> FixedLayout:
        new_stride: Sequence[int] = self.fill_ordered(self.size, order)
        if self.should_pad_strides():
            new_stride = self._pad_strides(new_stride, self.size, self.dtype)
        return FixedLayout(
            self.device,
            self.dtype,
            self.size,
            new_stride,
            self.offset,
            self.is_pinned,
        )

    def as_same_order(self, stride: Sequence[_IntLike]) -> FixedLayout:
        new_stride = self.same_ordered(self.size, stride)
        if self.should_pad_strides():
            new_stride = self._pad_strides(new_stride, self.size, self.dtype)
        return FixedLayout(
            self.device,
            self.dtype,
            self.size,
            new_stride,
            self.offset,
            self.is_pinned,
        )

    def get_initial_free_symbol_uses(self) -> dict[tuple[str, bool], sympy.Symbol]:
        initial_free_symbols = {}
        values = {"size": self.size, "stride": self._stride, "offset": self.offset}
        for name, value in values.items():
            for unbacked_only in [True, False]:
                key = (name, unbacked_only)
                initial_free_symbols[key] = OrderedSet(
                    get_free_symbols(value, unbacked_only)
                )

        return initial_free_symbols

    def assert_free_symbol_uses_unchanged(self, name: str, value: IterateExprs) -> None:
        for unbacked_only in [True, False]:
            old_free_symbols = self.initial_free_symbols[(name, unbacked_only)]
            new_free_symbols = OrderedSet(get_free_symbols(value, unbacked_only))
            if new_free_symbols != old_free_symbols:
                raise AssertionError(
                    f"Expected free symbols unchanged, but got {new_free_symbols} vs {old_free_symbols}"
                )

    def __init__(
        self,
        device: torch.device,
        dtype: torch.dtype,
        size: Sequence[Expr],
        stride_order: Sequence[int | Integer] | None = None,
        is_pinned: bool = False,
    ) -> None:
        if stride_order:
            strides = FlexibleLayout.fill_ordered(size, stride_order)
        else:
            strides = FlexibleLayout.contiguous_strides(size)
        super().__init__(device, dtype, size, strides, is_pinned=is_pinned)

        # record the initial free symbols to check that we do not add new free symbols
        # later when modifying sizes, strides, and offsets.
        self.initial_free_symbols = self.get_initial_free_symbol_uses()


@contextlib.contextmanager
def allow_accessing_flexible_strides() -> Iterator[None]:
    """
    Allow indexing and stride reads on unfrozen FlexibleLayouts without fixing
    the layout. The caller is responsible for ensuring that the accesses do not
    affect correctness (such as for op counting), or that the surrounding code
    handles the layout's subsequent changes. See Note [FlexibleLayout strides].
    """
    prior = FlexibleLayout.allow_indexing
    FlexibleLayout.allow_indexing = True
    try:
        yield
    finally:
        FlexibleLayout.allow_indexing = prior


class NonOwningLayout(Layout):
    """Layout for a named buffer that aliases another tensor or view.

    This layout does not add a view transformation. ``view`` is the logical
    tensor being aliased and carries any view-specific layout metadata.
    """

    def __init__(self, view: BaseView | TensorBox) -> None:
        layout = view.get_layout()
        super().__init__(
            layout.device,
            layout.dtype,
            layout.size,
            layout.stride,
        )
        self.view = view

    def make_indexer(self) -> Callable[[Sequence[Expr]], Expr]:
        return self.as_fixed().make_indexer()

    def maybe_guard_aligned(self) -> bool:
        offset = self.view.get_layout().offset
        if offset == 0:
            return True
        from .utils import ALIGNMENT

        return V.graph.sizevars.statically_known_multiple_of(offset, ALIGNMENT)

    @cache_on_self_and_args("NonOwningLayout")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        if not isinstance(self.view, ReinterpretView):
            raise AssertionError("Expected isinstance(self.view, ReinterpretView)")
        box = self.view.data
        if not isinstance(box, StorageBox):
            raise AssertionError(type(box))
        input_buffer = box.data
        if not isinstance(input_buffer, Buffer):
            raise AssertionError(type(box))
        return input_buffer.layout.get_free_symbol_uses(unbacked_only)


class CommBufferType(Enum):
    SYMM_MEM = "symm_mem"


class CommBufferLayout(FixedLayout):
    """
    A layout that signifies the buffer is a comm buffer.
    In terms of striding, the layout is identical to `FixedLayout`.

    Buffers with this layout do not participate in in-place reuse - it can be
    neither the source nor the target for in-place reuse.

    For detailed motivation and usage of this layout, see
    NOTE [lowering-time collective optimization].
    """

    comm_buffer_type: CommBufferType
    group_name: str

    def __init__(
        self,
        layout: FlexibleLayout | FixedLayout,
        comm_buffer_type: CommBufferType,
        group_name: str,
    ):
        fixed = layout.as_fixed() if isinstance(layout, FlexibleLayout) else layout
        super().__init__(
            device=fixed.device,
            dtype=fixed.dtype,
            size=fixed.size,
            stride=fixed.stride,
            offset=fixed.offset,
            is_pinned=fixed.is_pinned,
        )
        self.comm_buffer_type = comm_buffer_type
        self.group_name = group_name


@ir_dataclass
class NoneLayout(OutputSpec):
    # This is janky, I figured out what fields to populate by just running
    # the model I was interested in and adding properties/methods as needed.
    # This doesn't inherit from Layout because Layout assumes you have stuff
    # like sizes, but I don't really have anything here.
    #
    # If you have an ir.Node with NoneLayout, you probably need to setup
    # dependencies manually in scheduler

    device: torch.device | None
    size: list[int] = dataclasses.field(default_factory=lambda: [0])
    stride: list[int] = dataclasses.field(default_factory=lambda: [0])

    def storage_size(self) -> int:
        return 0

    def as_fixed(self) -> OutputSpec:
        return self

    def get_device(self) -> torch.device | None:
        return self.device


def reads_only_where_it_writes(
    dst: IRNode | TensorBox,
    loader: Callable[[Sequence[Expr]], OpsValue],
    ranges: Sequence[Expr],
    output_indexer: Callable[[Sequence[Expr]], Sequence[Expr]] = lambda i: i,
) -> bool:
    """
    Whether a kernel that stores loader(index) into dst at output_indexer(index),
    for index over ranges, reads dst's buffer only at the element it writes:
    x + y does, x + x.flip(0) does not. This is the same index rule that
    Scheduler.fusable_weak_dep applies to a read and a later in-place write of
    the same buffer. It compares one element's reads with that element's write,
    so for a scatter the caller must also know that no two elements write the
    same position.
    """
    name = dst.get_name()

    def body(index: Sequence[Expr]) -> None:
        # Tracing names every load anew. CSE gives the index tensor loads in
        # loader and output_indexer one name, so x[idx] matches a write to x[idx].
        with V.set_ops_handler(SimpleCSEHandler(V.get_ops_handler())):
            value, write_index = loader(index), output_indexer(index)
        ops.store(name, dst.make_indexer()(write_index), value)

    with allow_accessing_flexible_strides():
        read_writes = extract_read_writes(body, ranges)
    (write,) = read_writes.writes
    return all(
        isinstance(read, dependencies.MemoryDep) and read.index == write.index
        for read in read_writes.reads
        if read.name == name
    )


class MutationLayoutSHOULDREMOVE(Layout):
    """Layout for an operation that writes into an existing tensor or view.

    A buffer with this layout does not own a new allocation or add a view
    transformation. ``target`` is the logical mutation destination and carries
    any view-specific layout metadata. ``get_buffer()`` unwraps it to the buffer
    whose storage is mutated.
    """

    def __init__(self, target: IRNode) -> None:
        super().__init__(
            target.get_device_or_error(),
            target.get_dtype(),
            target.get_size(),
            None,
        )
        self.target = target
        name = self.get_buffer().get_name()
        V.graph.mark_buffer_mutated(name)

    @property
    def stride(self) -> Sequence[Expr]:  # type: ignore[override]
        return self.real_layout().stride

    @stride.setter  # type: ignore[override]
    def stride(self, value: Never) -> None:
        pass  # ignore setting of stride

    def stride_hint(self) -> Sequence[Expr]:
        return self.real_layout().stride_hint()

    def storage_size(self) -> Expr:
        return self.real_layout().storage_size()

    def get_buffer(self) -> Buffer:
        def unwrap_views(target: object) -> object:
            if isinstance(target, MutationLayoutSHOULDREMOVE):
                return unwrap_views(target.target)
            if isinstance(target, BaseView):
                return unwrap_views(target.unwrap_view())
            if isinstance(target, MutableBox):
                return unwrap_views(target.data)
            return target

        result = unwrap_views(self.target)
        if not isinstance(result, Buffer):
            raise AssertionError(type(result))
        return result

    def real_layout(self) -> Layout:
        layout = self.get_buffer().layout
        if not isinstance(layout, Layout):
            raise AssertionError("Expected isinstance(layout, Layout)")
        return layout

    @classmethod
    def realize_into(
        cls, src: IRNode, dst: IRNode, unsafe_alias: bool = False
    ) -> IRNode:
        dst.realize()
        # NOTE: We must realize users of `dst` before we realize `src`, since
        # realization order determines scheduling order. Otherwise, src's
        # mutation would be scheduled before the existing users of dst!
        V.graph.mark_buffer_mutated(dst.get_name())

        if isinstance(src, TensorBox):
            src = src.data

        # We copy the contents of src into dst. In most cases this should
        # be fused into a single kernel by the scheduler.
        # NOTE: We cannot change src's layout to mutate dst directly as this
        # would alias src to dst, which is not correct as further mutations to
        # dst would effect users of src. However if there are no more users of
        # dst, we can alias src to dst.
        src.realize_hint()

        if unsafe_alias:
            # The kernel that computes src would write dst itself. Unless it is
            # a pointwise one that reads dst only where it writes, compute src
            # into a buffer of its own and copy that into dst.
            loops = src.data if isinstance(src, StorageBox) else src
            if isinstance(loops, ComputedBuffer):
                loops = loops.data
            if not (
                isinstance(loops, Pointwise)
                and reads_only_where_it_writes(
                    dst, loops.make_loader(), loops.get_size()
                )
            ):
                src.realize()
                unsafe_alias = False

        if not unsafe_alias:
            node = Pointwise.create(
                device=src.get_device(),
                dtype=src.get_dtype(),
                inner_fn=src.make_loader(),
                ranges=[
                    V.graph.sizevars.check_equals_and_simplify(a, b)
                    for a, b in zip(src.get_size(), dst.get_size())
                ],
            )
            if not isinstance(node, (BaseView, MutableBox)):
                raise AssertionError(
                    "Expected isinstance(node, (BaseView, MutableBox))"
                )
            src = node.data

        src.realize()
        if not hasattr(src, "data"):
            raise AssertionError(src)
        if not isinstance(src.data.layout, FlexibleLayout):
            raise AssertionError(type(src.data.layout))
        src.data.layout = MutationLayoutSHOULDREMOVE(dst)
        return src.data

    def as_fixed(self) -> Self:  # type: ignore[override]
        return self

    def make_indexer(self) -> Callable[[Sequence[Expr]], Expr]:
        return self.target.make_indexer()


@ir_dataclass(frozen=False)
class Buffer(IRNode, CodegenSymbol):
    # Name is sometimes None; e.g., ForceInPlace, where there isn't
    # a meaningful name
    name: str | None
    layout: OutputSpec
    ordering_only: ClassVar[bool] = False

    # Multi-output buffers will define 'outputs: List[Buffer]'. Confusingly,
    # MultiOutput does NOT define this!

    def __post_init__(self) -> None:
        super().__post_init__()
        self._post_init_setattr("origin_node", None)

    def make_indexer(self) -> Callable[[Sequence[Expr]], Expr]:
        return self.get_layout().make_indexer()

    def get_name(self) -> str:
        if not self.name:
            raise AssertionError(self)
        return self.name

    def get_buffer_name(self) -> str | None:
        return self.name

    def get_example(self) -> torch.Tensor | torch.SymInt:
        if isinstance(self.layout, Layout):
            return self.layout.get_example()
        raise NotImplementedError(type(self.layout).__name__)

    def get_device(self) -> torch.device | None:
        return self.get_output_spec().get_device()

    def get_defining_op(self) -> Operation | None:
        return None

    @property
    def dtype(self) -> torch.dtype:
        return self.get_layout().dtype

    def get_size(self) -> Sequence[Expr]:
        return [*self.get_layout().size]

    def get_stride(self) -> list[Expr]:
        return [*self.get_layout().stride]

    def get_stride_hint(self) -> list[Expr]:
        return [*self.get_layout().stride_hint()]

    def get_offset(self) -> Expr:
        return self.get_layout().offset

    def get_layout(self) -> Layout:
        if isinstance(self.layout, Layout):
            return self.layout
        raise NotImplementedError(type(self.layout).__name__)

    def get_output_spec(self) -> OutputSpec:
        return self.layout

    def get_storage_numel(self) -> int:
        return self.get_numel()

    def get_is_pinned(self) -> bool:
        return self.get_layout().is_pinned

    def freeze_layout(self) -> None:
        if isinstance(self.layout, Layout) and not isinstance(
            self.layout, NonOwningLayout
        ):
            self.layout = self.layout.as_fixed()

    def freeze_layout_with_stride_order(
        self, order: Sequence[int], allow_padding: bool = False
    ) -> None:
        if not isinstance(self.layout, FlexibleLayout):
            raise AssertionError(type(self.layout))
        self.layout = self.layout.as_stride_order(order, allow_padding=allow_padding)

    def freeze_layout_with_fill_order(self, order: Sequence[int]) -> None:
        if not isinstance(self.layout, FlexibleLayout):
            raise AssertionError(type(self.layout))
        self.layout = self.layout.as_fill_order(order)

    def freeze_layout_with_same_order(self, stride: Sequence[int]) -> None:
        if not isinstance(self.layout, FlexibleLayout):
            raise AssertionError(type(self.layout))
        self.layout = self.layout.as_same_order(stride)

    def freeze_layout_with_exact_strides(
        self, exact_strides: Sequence[int], allow_padding: bool = False
    ) -> None:
        if not isinstance(self.layout, FlexibleLayout):
            raise AssertionError(type(self.layout))
        self.layout = self.layout.as_exact_strides(
            exact_strides, allow_padding=allow_padding
        )

    def is_zero_elements(self) -> bool:
        return V.graph.sizevars.statically_known_equals(self.get_numel(), 0)

    def make_loader(self) -> Callable[[Sequence[Expr]], OpsValue]:
        # Loading from a zero-element buffer is a no-op
        if self.is_zero_elements():
            return partial(nop_loader_fn, dtype=self.get_dtype())

        def loader(index: Sequence[Expr]) -> OpsValue:
            indexer = self.make_indexer()
            return ops.load(self.name or "unnamed", indexer(index))

        return loader

    def codegen_reference(self, writer: IndentedBuffer | None = None) -> str:
        return self.get_name()

    def decide_layout(self) -> None:
        pass

    def get_inputs_that_alias_output(self) -> Sequence[str]:
        if isinstance(self.layout, NonOwningLayout):
            return [self.layout.view.get_name()]
        return ()

    def get_mutation_names(self) -> Sequence[str]:
        if isinstance(self.layout, MutationLayoutSHOULDREMOVE):
            return [self.layout.target.get_name()]
        return ()

    def get_read_names(self) -> OrderedSet[str]:
        return OrderedSet([self.get_name()])

    @cache_on_self_and_args("Buffer")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        return OrderedSet()

    def get_unbacked_symbol_defs(self) -> OrderedSet[sympy.Symbol]:
        return OrderedSet()

    def realize(self) -> str | None:
        pass

    def should_allocate(self) -> bool:
        # Returns False by default.
        return False


@ir_dataclass(frozen=False)
class OperationBuffer(Buffer, Operation):
    # An operation that produces a single output buffer
    def get_outputs(self) -> list[Buffer]:
        return [self]

    def get_defining_op(self) -> Operation:
        return self

    # Skip implementation in Buffer
    get_operation_name = Operation.get_operation_name

    def __post_init__(self) -> None:
        Buffer.__post_init__(self)
        Operation.__post_init__(self)


class InputBuffer(Buffer):
    def num_reads(self) -> int:
        return 1


class DonatedBuffer(InputBuffer):
    """
    Represents a donated buffer which is a saved tensor that is not alias to any
    fwd inputs, fwd user outputs, and bwd outputs. We generally cannot inplace
    reuse the input tensor memory during backward since it might be used in another
    function. However, donated buffer can be inplace reused during backward
    to save memory.
    """


class ConstantBuffer(InputBuffer):
    override_device: torch.device | None = None

    def make_loader(self) -> Callable[[Sequence[Expr]], OpsValue]:
        def loader(index: Sequence[Expr]) -> OpsValue:
            indexer = self.get_layout().make_indexer()
            return ops.load(
                V.graph.constant_name(self.get_name(), self.override_device),
                indexer(index),
            )

        return loader

    def constant_to_device(self, device: torch.device) -> IRNode:
        return ConstantBuffer(
            name=V.graph.constant_name(self.get_name(), device), layout=self.layout
        )


@ir_dataclass
class NoneAsConstantBuffer(IRNode):
    def get_reads(self) -> OrderedSet[Dep]:
        return OrderedSet()

    @cache_on_self_and_args("NoneAsConstantBuffer")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        return OrderedSet()

    def codegen_reference(self, writer: IndentedBuffer | None = None) -> str:
        return V.graph.wrapper_code.none_str

    def get_output_spec(self) -> OutputSpec:
        return NoneLayout(device=None)

    def has_tensor_output(self) -> bool:
        return False


@ir_dataclass
class ShapeAsConstantBuffer(IRNode):
    expr: Expr

    @cache_on_self_and_args("ShapeAsConstantBuffer")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        return get_free_symbols(self.expr, unbacked_only)

    def codegen_reference(self, writer: IndentedBuffer | None = None) -> str:
        return V.graph.wrapper_code.codegen_sizevar(self.expr)

    def has_tensor_output(self) -> bool:
        return False


@dataclasses.dataclass(frozen=True)
class ExtraIndexingConstraints:
    """Extra indexing constraints appended during simplify_and_reorder.

    Produced by the cpp fusion path to force compatible index/reduce ranges
    across scheduler nodes, then threaded through simplify_and_reorder and
    recompute_size_and_body. Replaces a bare tuple[VarRanges, list[Expr]].
    """

    ranges: VarRanges
    exprs: list[sympy.Expr]


@ir_dataclass(frozen=False)
class ComputedBuffer(OperationBuffer):
    """
    Represents a buffer that is computed during kernel execution rather than being an input.
    """

    data: Loops
    _force_realize: ClassVar[bool] = False

    # fields for split reduction
    _split_size: int | None = None
    _original_inner_fn: Callable[..., Any] | None = None
    _original_ranges: Sequence[_IntLike] | None = None
    _original_reduction_ranges: Sequence[_IntLike] | None = None
    # See Reduction.create_multilayer_split_as_grid.
    _grid_split_factor: int | None = None

    @contextlib.contextmanager
    def with_original_inner_fn(self, layout: Layout) -> Iterator[None]:
        if self._split_size is None:
            raise AssertionError("Expected self._split_size is not None")
        if self._original_inner_fn is None:
            raise AssertionError("Expected self._original_inner_fn is not None")
        if self._original_ranges is None:
            raise AssertionError("Expected self._original_ranges is not None")
        if self._original_reduction_ranges is None:
            raise AssertionError("Expected self._original_reduction_ranges is not None")
        if not V.graph.sizevars.statically_known_list_equals(
            layout.size, self._original_ranges
        ):
            raise AssertionError(
                f"Expected layout size {self._original_ranges}, got {layout.size}"
            )

        if not isinstance(self.data, Reduction):
            raise AssertionError(f"{type(self.data)}")
        old_data = self.data
        old_layout = self.layout
        try:
            new_data = Reduction(
                device=old_data.device,
                dtype=old_data.dtype,
                inner_fn=self._original_inner_fn,
                ranges=self._original_ranges,
                reduction_ranges=self._original_reduction_ranges,
                reduction_type=old_data.reduction_type,
                src_dtype=old_data.src_dtype,
                reduction_hint=old_data.reduction_hint,
                strict_reduction_multirow=old_data.strict_reduction_multirow,
                strict_reduction_rblock=old_data.strict_reduction_rblock,
            )
            self.data = new_data
            # Give the reconstructed store the second stage's output layout.
            self.layout = FixedLayout(
                old_data.device,
                old_data.dtype,
                self._original_ranges,
                layout.stride,
                layout.offset,
            )
            self.get_default_sizes_body.clear_cache(self)
            yield
        finally:
            self.data = old_data
            self.layout = old_layout
            self.get_default_sizes_body.clear_cache(self)

    @staticmethod
    @contextlib.contextmanager
    def force_realize() -> Iterator[None]:
        old_value = ComputedBuffer._force_realize
        try:
            ComputedBuffer._force_realize = True
            yield
        finally:
            ComputedBuffer._force_realize = old_value

    def get_computed_buffer_name(self) -> str | None:
        """
        Returns self.name if it exists, otherwise returns the name of the data node if that exists.
        If neither exist, returns None.
        """
        if self.name is not None:
            return self.name
        if hasattr(self.data, "name"):
            return self.data.name
        return None

    def num_reads(self) -> int:
        return self.data.num_reads()

    def get_reads(self) -> OrderedSet[Dep]:
        return self.data.get_reads()

    def get_read_names(self) -> OrderedSet[str]:
        return self.data.get_read_names()

    def get_read_writes(self) -> dependencies.ReadWrites:
        if not isinstance(self.data, (Reduction, Scan, Sort, Pointwise)):
            return dependencies.ReadWrites(
                reads=OrderedSet(),
                writes=OrderedSet(),
                index_exprs=OrderedSet(),
            )

        with allow_accessing_flexible_strides():
            if self.data.get_reduction_type():
                return extract_read_writes(
                    self.get_store_function(),
                    self.data.get_pointwise_size(),
                    self.data.get_reduction_size(),
                )
            else:
                return extract_read_writes(
                    self.get_store_function(),
                    self.data.get_size(),
                )

    @cache_on_self_and_args("ComputedBuffer")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        # Ordinarily, we'd like to just peek at the arguments list,
        # but ComputedBuffers have no argument list.
        #
        # Morally, this logic needs to be synchronized with the
        # KernelArgs.size calls, which are responsible for making symbols make
        # there way as kernel arguments (and it is precisely passing in one of
        # those symbols that establishes a dependency).  However, we haven't
        # started codegen yet so we can't directly reuse that logic.
        #
        # One thing you might wonder is if this is enough for a ComputedBuffer
        # denoting a reduction over i0.  Empirically, it is enough, but for an
        # unusual reason: we only need accurate dependencies for item() call,
        # but it's impossible to end up with a reduction over i0 from an
        # item() call without a regular non-reduction buffer first.
        result = self.layout.get_free_symbol_uses(
            unbacked_only
        ) | self.data.get_free_symbol_uses(unbacked_only)

        if self.has_store_function():
            result |= self.get_read_writes().get_free_symbol_uses(unbacked_only)
        return result

    def make_loader(self) -> Callable[[Sequence[Expr]], OpsValue]:
        if (
            not self.get_reduction_type()
            and self.name not in V.graph.mutated_buffers
            and self.num_reads() == 0
            and not self._force_realize
        ):
            # inline this op rather than generating ops.load()
            return self.data.make_loader()
        return super().make_loader()

    def has_store_function(self) -> bool:
        return isinstance(self.data, (Reduction, Scan, Sort, Pointwise))

    def get_store_function(self) -> Callable[..., None]:
        indexer = self.get_layout().as_fixed().make_indexer()
        if isinstance(self.data, (Reduction, Scan, Sort)):
            return partial(self.data.store_reduction, self.name, indexer)
        else:
            if not isinstance(self.data, Pointwise):
                raise AssertionError(type(self.data))
            return partial(self.data.store_output, self.name, indexer)

    def get_fill_order(self) -> list[int] | None:
        """
        If our layout is still flexible, try to determine the stride order based on stride orders of reads.

        TODO(jansel): A better algorithm here would look at downstream consumers of this
                      value and try to do global graph-level layout optimization.
                      This is also something just begging to be autotuned.
        """
        if isinstance(self.layout, FlexibleLayout):
            (index_vars, reduction_vars), _ = dependencies.index_vars_squeeze(
                self.data.get_pointwise_size(), self.data.get_reduction_size()
            )
            reads = self.get_read_writes().reads
            # only consider reads to buffer of same size
            # ignore StarDeps because they don't contribute stride information
            if not all(
                isinstance(r, (dependencies.StarDep, dependencies.MemoryDep))
                for r in reads
            ):
                raise AssertionError(
                    "Expected all( isinstance(r, (dependencies.StarDep, dependencies.MemoryDep)) for r in reads )"
                )
            reads = [
                sympy_subs(r.index, {v: sympy.S.Zero for v in reduction_vars if v != 0})
                for r in reads
                if isinstance(r, dependencies.MemoryDep)
            ]

            if reads:
                if isinstance(self.data, (Scan, Sort)):
                    indices = self.data.reindex(index_vars, reduction_vars)
                else:
                    indices = index_vars
                stride_lengths = [
                    V.graph.sizevars.stride_hints(expr, indices) for expr in reads
                ]
                from .scheduler import pick_loop_order

                return pick_loop_order(stride_lengths, self.get_size())

        return None

    def decide_layout(self) -> None:
        if isinstance(self.layout, FlexibleLayout):
            order = self.get_fill_order()
            if order:
                self.freeze_layout_with_fill_order(order)
            else:
                self.freeze_layout()

    @cache_on_self
    def get_default_sizes_body(
        self,
    ) -> tuple[
        tuple[list[Expr], list[Expr]],
        LoopBody,
        tuple[list[Expr], list[Expr]],
    ]:
        args, var_ranges = dependencies.index_vars_squeeze(
            self.get_pointwise_size(), self.get_reduction_size(), prefix="q"
        )
        device = self.get_device_or_error()
        with patch.object(ConstantBuffer, "override_device", device):
            body = LoopBody(
                self.get_store_function(),
                (args if self.get_reduction_type() else args[:1]),
                var_ranges,
                *args,
                device=device,
            )
        index_vars = []
        reduce_vars: list[Any] = []
        index_size = []
        reduce_size = []
        for v, s in var_ranges.items():
            if v in args[0]:
                if reduce_vars:
                    raise AssertionError("Expected not reduce_vars")
                index_vars.append(v)
                index_size.append(s)
            else:
                if v not in args[1]:
                    raise AssertionError("Expected v in args[1]")
                reduce_vars.append(v)
                reduce_size.append(s)
        return (index_size, reduce_size), body, (index_vars, reduce_vars)

    def simplify_and_reorder(
        self,
        extra_indexing_constraints: ExtraIndexingConstraints | None = None,
        recompute_sizes_body_func: Callable[..., Any] | None = None,
    ) -> tuple[tuple[list[Expr], list[Expr]], LoopBody | None]:
        """
        This is a main place where we do loop transformations in a
        backend-agnostic way.

        Here we:
            1) Remove any 1 dimensions
            2) Fuse contiguous dimensions together
            3) Reorder dimensions based on stride orders

        Optional argument extra_indexing_constraints can be used to append additional
        indexing expressions to existing ones derived from buffer's body. This can be useful
        to fuse scheduler nodes with compatible ranges, e.g. (s0*s1*...,) and (s0, s1, s2, ...)
        on CPU by preventing indexing simplifications and obtaining index/reduce ranges for
        the scheduler node compatible with other nodes.
        Optional argument recompute_sizes_body_func can be used to recompute sizes and body
        on the default body. This can be useful to append additional loop transformations.
        """
        (
            (index_size, reduce_size),
            body,
            (index_vars, reduce_vars),
        ) = self.get_default_sizes_body()

        if recompute_sizes_body_func:
            (
                (index_size, reduce_size),
                body,
                (index_vars, reduce_vars),
            ) = recompute_sizes_body_func(
                (index_size, reduce_size), body, (index_vars, reduce_vars)
            )

        index_formulas = [*body.indexing_exprs.values()]
        if extra_indexing_constraints is not None:
            expected_var_ranges = body.var_ranges
            if expected_var_ranges != extra_indexing_constraints.ranges:
                raise AssertionError(
                    (
                        expected_var_ranges,
                        extra_indexing_constraints.ranges,
                    )
                )
            # remove already existing expressions
            extra_indexing_expr = [
                e for e in extra_indexing_constraints.exprs if e not in index_formulas
            ]
            index_formulas += extra_indexing_expr

        memory_addrs = [*body.get_write_exprs()]
        if not V.graph.has_feature(self, BackendFeature.PREFER_STORE_LOOP_ORDER):
            memory_addrs.extend(body.get_read_exprs())

        def simplify_and_reorder(
            x_vars: Sequence[sympy.Symbol],
            support_vars: Sequence[sympy.Symbol],
            sizes: Sequence[int],
            simplify_loops: bool,
        ) -> tuple[
            list[int],
            Callable[[Sequence[int]], Sequence[int]],
            Callable[[Sequence[int]], Sequence[int]],
        ]:
            newsizes, reindex0, reindex1 = self._apply_loop_reordering(
                x_vars, support_vars, sizes, memory_addrs
            )

            # When using native matmul, the codegen assumes the following loop order,
            # regardless of the stride of A and B:
            #
            #   for z -> y -> x -> r:  C[z, y, x] += A[z, y, r] * B[z, r, x]
            # or
            #   for z -> x -> y -> r:  C[z, y, x] += A[z, y, r] * B[z, r, x]
            #
            # The critical point is the position of the "z" (batch) axis in bmm.
            # It is fine to swap the y and x axes (e.g., (z, y, x, r) or (z, x, y, r)),
            # but reordering the z axis (e.g., (y, x, z, r)) breaks codegen.
            #
            # Therefore, if loop reordering changes the "z" location in bmm,
            # it should be reverted to the default.
            # This may not always produce the optimal loop order when strides
            # do not align with the default assumption.
            #
            # TODO: Consider extending tl.dot codegen to support arbitrary loop orders.
            if self.get_reduction_type() == "dot" and len(sizes) == 3:
                order = list(range(len(sizes)))  # default order

                # if z axis is not the outermost, use the default reorder.
                if reindex0(order)[0] != 0:
                    newsizes = [sizes[i] for i in order]
                    reindex0 = same_reorder(order)
                    reindex1 = inverse_reorder(order)

            # for NHWC: reindex0([0,1,2,3]) = [0,2,3,1], reindex1([0,1,2,3]) = [0,3,2,1]
            x_vars = reindex0(x_vars)

            if simplify_loops:
                newsizes, reindex2, _prune = V.graph.sizevars._simplify_loops(
                    x_vars,
                    newsizes,
                    index_prevent_reordering(index_formulas, x_vars, newsizes),
                )
                reindex = fuse_reindexing(reindex1, reindex2)
            else:
                reindex = reindex1
            return newsizes, reindex, reindex1

        support_vars = index_vars + reduce_vars
        should_merge_loops = (
            not is_gpu(get_device_type(self)) or not config.loop_ordering_after_fusion
        )
        iter_ranges, iter_reindex, _ = simplify_and_reorder(
            index_vars,
            support_vars,
            index_size,
            should_merge_loops,
        )

        # Like iteration dimensions, we may also want to delay merging reduction dimensions.
        # E.g., if we reduce a tensor [M, N, K] for its M and N dimensions followed by a pointwise
        # kernel, merging M and N dimension too early makes it hard to decide what loop order
        # we should pick for the piontwise kernel so that it is fusible with the reduction.
        reduce_ranges, reduce_reindex, _ = simplify_and_reorder(
            reduce_vars, support_vars, reduce_size, should_merge_loops
        )

        # retrace the loop body with simplification and reordering applied
        (iter_vars, reduce_vars), var_ranges = dependencies.index_vars_no_squeeze(
            iter_ranges,
            reduce_ranges,
            prefix="p",
        )
        body = LoopBody(
            body,
            [iter_reindex(iter_vars), reduce_reindex(reduce_vars)],
            var_ranges,
            iter_vars,
            reduce_vars,
        )
        return (iter_ranges, reduce_ranges), body

    @staticmethod
    def _apply_loop_reordering(
        index_vars: Sequence[sympy.Symbol],
        support_vars: Sequence[sympy.Symbol],
        sizes: Sequence[int],
        memory_addrs: list[Expr],
        priority_idx: list[int] | None = None,
    ) -> tuple[
        list[int],
        Callable[[Sequence[int]], Sequence[int]],
        Callable[[Sequence[int]], Sequence[int]],
    ]:
        """
        Shuffle the order of loops around to hopefully improve performance.
        """
        from .scheduler import pick_loop_order

        if priority_idx is None:
            priority_idx = []

        try:
            strides = [
                V.graph.sizevars.stride_hints(expr, index_vars, support_vars)
                for expr in memory_addrs
            ]
            if not (
                len(strides) == len(memory_addrs) and len(strides[0]) == len(index_vars)
            ):
                raise AssertionError(
                    "Expected len(strides) == len(memory_addrs) and len(strides[0]) == len( index_vars )"
                )
            order = list(reversed(pick_loop_order(strides, sizes, priority_idx)))
        except Exception:
            if config.debug:
                log.warning(
                    "Did not simplify complex index:\n%s\n%s",
                    dict(zip(index_vars, sizes)),
                    memory_addrs,
                )
            order = list(range(len(sizes)))
        sizes = [sizes[i] for i in order]
        return sizes, same_reorder(order), inverse_reorder(order)

    def get_pointwise_size(self) -> Sequence[Expr]:
        return self.data.get_pointwise_size()

    def get_reduction_size(self) -> Sequence[Expr]:
        return self.data.get_reduction_size()

    def get_reduction_type(self) -> str | None:
        return self.data.get_reduction_type()

    def is_no_op(self) -> bool:
        return self.data.is_zero_elements()

    def should_allocate(self) -> bool:
        return True

    def constant_to_device(self, device: torch.device) -> IRNode:
        """Move this to a given device. Requires that all reads are to constants."""
        return self.data.constant_to_device(device)


@dataclasses.dataclass(frozen=True)
class FinalizeCodegenResult:
    """Structured result from TemplateBuffer._finalize_codegen for external backends."""

    source: str
    imports: list[str]
    call_preamble: list[str]
    call_args: list[str]


class _HasAliasingOrMutation(Protocol):
    """Minimal view of scheduler.BaseSchedulerNode used by producer fusion.

    ir.py cannot import scheduler (circular), so this documents the single
    method consumed by has_aliasing_or_mutation_for_producer_fusion instead
    of typing the argument as Any.
    """

    def has_aliasing_or_mutation(self) -> bool: ...


class TemplateBuffer(OperationBuffer):
    """
    Base class for template operators that support epilogue and prologue fusion.
    Subclasses: TritonTemplateBuffer (built-in Triton templates),
    HelionTemplateBuffer (Helion kernels), etc.
    """

    def __init__(
        self,
        layout: OutputSpec,
        inputs: Sequence[IRNode],
        make_kernel_render: Callable[..., Any] | None,
        mutated_inputs: Iterable[IRNode] | None = None,
        load_input_fusion_allowed_inputs: OrderedSet[str] | None = None,
        store_output_fusion_allowed_inputs: OrderedSet[str] | None = None,
        named_inputs: dict[str, IRNode] | None = None,
    ) -> None:
        super().__init__(name=None, layout=layout)
        self.inputs = InputsKernel.unwrap_storage(inputs)
        self.make_kernel_render = make_kernel_render
        self.name = V.graph.register_buffer(self)
        V.graph.register_operation(self)
        # Annotations dict for storing metadata (e.g., KernelTemplateChoice)
        self.annotations: dict[str, object] = {}

        # Output buffer names eligible for epilogue fusion.
        # Maps buffer name → kernel parameter name (e.g. "buf3" → "result").
        self.epilogue_fusable_outputs: dict[str, str] = {}
        # For multi-output kernels: maps child buffer name → MultiOutput
        # node.  Used by call_kernel to emit tuple-unpacking lines.
        self._multi_output_children: dict[str, MultiOutput] = {}
        # Maps kernel parameter name → IRNode for each tensor input.
        # Used by ExternalTritonTemplateKernel to set up prologue fusion and
        # by HelionTemplateBuffer to resolve call arguments.
        self._named_inputs: dict[str, IRNode] = (
            dict(named_inputs) if named_inputs else {}
        )

        # Inputs that the kernel mutates in-place
        self.mutated_inputs = mutated_inputs
        self.mutation_outputs: list[MutationOutput] = []
        if mutated_inputs is not None:
            first_input = self.inputs[0]
            if not isinstance(first_input, IRNode):
                raise AssertionError(type(first_input))
            device = first_input.get_device()
            self.mutation_outputs = [
                MutationOutput(NoneLayout(device=device), buf, self)
                for buf in mutated_inputs
            ]
        # Input buffer names eligible for producer fusion, separated by where
        # the producer code is emitted inside the template.
        self.load_input_fusion_allowed_inputs: OrderedSet[str] = (
            load_input_fusion_allowed_inputs or OrderedSet()
        )
        self.store_output_fusion_allowed_inputs: OrderedSet[str] = (
            store_output_fusion_allowed_inputs or OrderedSet()
        )
        # Per-template overrides; None falls back to the corresponding global flag.
        # Prologue controls load-input producer fusion. Epilogue controls both
        # downstream consumer fusion and store-output producer fusion.
        self.allow_epilogue_fusion: bool | None = None
        self.allow_prologue_fusion: bool | None = None

    @property
    def dtype(self) -> torch.dtype:
        if isinstance(self.layout, MultiOutputLayout):
            raise NotImplementedError(
                "Multi-output templates do not have a single dtype"
            )
        return self.get_layout().dtype

    def get_read_writes(self) -> dependencies.ReadWrites:
        return self.extract_read_writes(normalize=True)

    def _read_deps_from_inputs(self, normalize: bool) -> OrderedSet[dependencies.Dep]:
        """Build read dependencies from all inputs."""
        reads: OrderedSet[dependencies.Dep] = OrderedSet()
        for inp_raw in self.inputs:
            if not isinstance(inp_raw, (ReinterpretView, Buffer)):
                raise AssertionError(type(inp_raw))
            inp: ReinterpretView | Buffer = inp_raw
            if not isinstance(inp.layout, Layout):
                raise AssertionError(type(inp.layout))
            inp_indexer = inp.layout.make_indexer()

            def dummy(index: Sequence[Any], rindex: Sequence[Any]) -> Any:
                if len(rindex) != 0:
                    raise AssertionError("Expected len(rindex) == 0")
                return ops.load(inp.get_name(), inp_indexer(index))

            reads |= dependencies.extract_read_writes(
                dummy, inp.get_size(), (), normalize=normalize
            ).reads
        return reads

    def extract_read_writes(self, normalize: bool = False) -> dependencies.ReadWrites:
        """Extract read/write dependencies for this TemplateBuffer.

        When the layout is MultiOutputLayout (multi-output templates), the
        buffer itself has no data layout, so we cannot build an indexer.
        Instead, synthesize a trivial write dep and derive read deps from
        the named tensor inputs (``_named_inputs``).  For single-output
        templates with a concrete layout, fall through to the standard path.
        """
        if isinstance(self.layout, MultiOutputLayout):
            writes: OrderedSet[dependencies.Dep] = OrderedSet(
                [
                    dependencies.MemoryDep(
                        self.get_name(), sympy.Integer(0), var_names=(), size=()
                    ),
                ]
            )
            return dependencies.ReadWrites(
                reads=self._read_deps_from_inputs(normalize),
                writes=writes,
                index_exprs=OrderedSet(),
                range_vars=None,
                var_ranges=None,
            )

        name = self.get_name()
        indexer = self.get_layout().make_indexer()

        def dummy(index: Sequence[Any], rindex: Sequence[Any]) -> Any:
            if len(rindex) != 0:
                raise AssertionError("Expected len(rindex) == 0")
            return ops.store(name, indexer(index), "fake")

        deps = dependencies.extract_read_writes(
            dummy, self.get_size(), (), normalize=normalize
        )
        deps.reads |= self._read_deps_from_inputs(normalize)
        return deps

    def get_reduction_size(self) -> Sequence[Expr]:
        return sympy.S.One

    def get_reduction_type(self) -> str | None:
        return None

    def should_allocate(self) -> bool:
        return True

    def simplify_and_reorder(
        self,
        extra_indexing_constraints: ExtraIndexingConstraints | None = None,
        recompute_sizes_body_func: Callable[..., Any] | None = None,
    ) -> tuple[tuple[Sequence[Expr], list[Expr]], LoopBody | None]:
        return (
            (
                self.get_size(),
                [],
            ),
            None,
        )

    def is_multi_outputs_template(self) -> bool:
        """Whether this template produces multiple outputs via MultiOutputLayout."""
        return isinstance(self.layout, MultiOutputLayout)

    def has_aliasing_or_mutation_for_producer_fusion(
        self, scheduler_node: _HasAliasingOrMutation
    ) -> bool:
        """Return whether this template's aliasing/mutation blocks producer fusion.

        The default preserves the scheduler's conservative behavior. External
        template subclasses may override this when they can prove a producer only
        feeds independent, non-mutated template inputs.
        """
        return scheduler_node.has_aliasing_or_mutation()

    def _finalize_codegen(
        self, hook_outputs: dict[str, str]
    ) -> FinalizeCodegenResult | None:
        """Called after epilogue/prologue subgraph codegen with rendered hook outputs.

        ``hook_outputs`` maps placeholder keys (e.g. ``<STORE_OUTPUT_0>``,
        ``<LOAD_INPUT_x>``) to the Triton code generated by Inductor for
        each fused subgraph.

        Return a ``FinalizeCodegenResult`` to provide custom source code and
        call metadata, or ``None`` to use the default codegen path.
        """
        return None

    @classmethod
    def realize_template_input(cls, tb: TensorBox) -> IRNode:
        """Realize a TensorBox, preserving MultiOutput layout (unlike ExternKernel.realize_input)."""
        if isinstance(tb, TensorBox) and isinstance(tb.data, MultiOutput):
            return tb.data
        result = ExternKernel.realize_input(tb)
        if isinstance(result, StorageBox):
            result = result.data
        if isinstance(result.layout, FlexibleLayout):  # type: ignore[union-attr]
            result.freeze_layout()
        return result

    @classmethod
    def build_multi_outputs(
        cls,
        template_buf: TemplateBuffer,
        structured: object,
        *,
        direct_alias_at_leaf: dict[int, IRNode] | None = None,
        on_tensor_leaf: Callable[[str, MultiOutput, list[tuple[type, int]], int], None]
        | None = None,
        on_non_tensor_leaf: Callable[[int], None] | None = None,
    ) -> tuple[TensorBox, ...]:
        """Walk a structured output tree, creating MultiOutput nodes for tensor leaves."""
        seen_outputs: dict[int, TensorBox] = {}
        leaf_counter = itertools.count()

        def walk(output: object, indices: list[tuple[type, int]]) -> list[TensorBox]:
            if isinstance(output, (list, tuple)):
                results: list[TensorBox] = []
                for i, item in enumerate(output):
                    results.extend(walk(item, [*indices, (type(output), i)]))
                return results
            leaf_idx = next(leaf_counter)
            if isinstance(output, torch.Tensor):
                if direct_alias_at_leaf and leaf_idx in direct_alias_at_leaf:
                    return [TensorBox.create(direct_alias_at_leaf[leaf_idx])]
                tid = id(output)
                if tid in seen_outputs:
                    return [seen_outputs[tid]]
                mo = MultiOutput(
                    FallbackKernel.tensor_to_layout(output), template_buf, indices
                )
                template_buf._multi_output_children[mo.get_name()] = mo
                if on_tensor_leaf is not None:
                    on_tensor_leaf(mo.get_name(), mo, indices, leaf_idx)
                # Boxed as every other lowering's result is, so that a graph
                # output or an extern kernel input sees a realized buffer.
                tb = TensorBox.create(mo)
                seen_outputs[tid] = tb
                return [tb]
            # Non-tensor leaf (int, SymInt, None, etc.)
            if on_non_tensor_leaf is not None:
                on_non_tensor_leaf(leaf_idx)
            return []

        return tuple(walk(structured, []))


class TritonTemplateBuffer(TemplateBuffer):
    def __init__(
        self,
        layout: Layout,
        inputs: Sequence[IRNode],
        make_kernel_render: Callable[_P, _T] | None,
        mutated_inputs: Iterable[IRNode] | None = None,
        load_input_fusion_allowed_inputs: OrderedSet[str] | None = None,
        store_output_fusion_allowed_inputs: OrderedSet[str] | None = None,
        output_tile: tuple[int, int, int] | None = None,
    ) -> None:
        """
        NOTE:[TritonTemplates with multiple outputs]
        We want the ability for TritonTemplates to output multiple tensors. Triton
        kernels have no notion of outputs and this is done by creating tensors that
        are then mutated by the kernel. Currently our STORE_OUTPUT codegen doesn't
        support creating multinode outputs for triton templates.
        We work around this by creating an extra input buffer during the lowering
        and we mark them as mutated inputs.
        """
        super().__init__(
            layout,
            inputs,
            make_kernel_render,
            mutated_inputs=mutated_inputs,
            load_input_fusion_allowed_inputs=load_input_fusion_allowed_inputs,
            store_output_fusion_allowed_inputs=store_output_fusion_allowed_inputs,
        )
        if self.name is None:
            raise AssertionError("Expected self.name is not None")
        self.epilogue_fusable_outputs = {self.name: self.name}
        self._output_tile = output_tile

        self.subgraph_inps: list[IRNode | Expr | None] | None = None
        self.subgraph_outs: list[IRNode | None] | None = None

    @cache_on_self_and_args("TritonTemplateBuffer")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        res = super().get_free_symbol_uses(unbacked_only)
        subgraph_outs = self.subgraph_outs if self.subgraph_outs else []
        subgraph_inps = self.subgraph_inps if self.subgraph_inps else []

        for inp in subgraph_inps:
            if isinstance(inp, Expr):
                res.update(get_free_symbols(inp, unbacked_only))
            elif isinstance(inp, IRNode):
                res.update(inp.get_free_symbol_uses(unbacked_only))
            else:
                if inp is not None:
                    raise AssertionError("Expected inp is None")

        for out in subgraph_outs:
            if isinstance(out, IRNode):
                res.update(out.get_free_symbol_uses(unbacked_only))
            else:
                if out is not None:
                    raise AssertionError("Expected out is None")

        return res

    @property
    def output_tile(self) -> tuple[int, int, int] | None:
        """See TritonTemplateCallerBase.output_tile."""
        return self._output_tile

    def get_outputs(self) -> list[Buffer]:
        return [self, *self.mutation_outputs]

    def __str__(self) -> str:
        out = f"TritonTemplateBuffer(layout={self.layout})"
        return out


PrimitiveInfoType = int | float | bool | str | list[int | str | float | bool]


class ReductionEpilogue:
    """The epilogue, with reductions, that the template in node1 or node2 would
    host if they fused. ChoiceCaller.supports_reduction_epilogue judges each
    choice by its own backend's rules. The analysis each backend needs is cached
    here, so it runs once per fusion candidate, not once per choice."""

    def __init__(self, node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> None:
        from .scheduler import BaseSchedulerNode

        self.node1 = node1
        self.node2 = node2
        _, template_node, self.nodes = BaseSchedulerNode.get_prologue_template_epilogue(
            [*node1.get_nodes(), *node2.get_nodes()]
        )
        template = template_node.get_template_node()
        if template is None:
            raise AssertionError("expected a template node")
        self.template: TemplateBuffer = template
        self._triton_tile_fits: dict[tuple[int, int, int] | None, bool] = {}

    @functools.cached_property
    def triton_supported(self) -> bool:
        """Whether a Triton template can host the epilogue, given an output tile
        that fits it (see triton_tile_fits)."""
        from .codegen.triton import template_reduction_epilogue_supported

        return template_reduction_epilogue_supported(self.template, self.nodes)

    def triton_tile_fits(self, tile: tuple[int, int, int] | None) -> bool:
        if tile not in self._triton_tile_fits:
            from .codegen.simd import tile_fits_reduction_epilogue

            self._triton_tile_fits[tile] = tile_fits_reduction_epilogue(
                tile, self.template, self.nodes
            )
        return self._triton_tile_fits[tile]

    @functools.cached_property
    def nvgemm_min_tile_shape(self) -> tuple[int, int] | None:
        """The tile an NVGEMM choice needs to host the epilogue, or None if
        NVGEMM can't fuse it."""
        from .codegen.nv_universal_gemm.nv_universal_gemm_scheduling import (
            NVUniversalGemmScheduling,
        )

        return NVUniversalGemmScheduling.reduction_epilogue_min_tile_shape(self)


class ChoiceCaller:
    """
    Represents a possible choice used in autotune_process.py.
    During autotuning, self.benchmark() is first called to get benchmark result,
    and if this choice is selected, self.output_node() is called to get the output_node.

    Children classes: TritonTemplateCaller, CUTLASSTemplateCaller.
    """

    def __init__(
        self,
        name: str,
        input_nodes: list[Buffer],
        layout: Layout,
        description: str,
    ) -> None:
        super().__init__()
        self.name = name
        self.layout = layout
        self.input_nodes = input_nodes
        # An additional description used to describe the choice (useful for
        # knowing what autotuning is choosing)
        self.description = description
        self.failed: bool = False
        # When True, benchmark using CUDA graph capture/replay
        self._benchmark_with_cudagraphs: bool = False
        # A place to store annotations that can be read post benchmarking
        # Use this to shuttle information between ChoieCaller generation
        # and the end of benchmarking
        self.annotations: dict[str, object] = {}
        # Subclass-overridden attributes for subgraph-based choices
        self.gm: torch.fx.GraphModule | None = None
        self.decomposition: Callable[..., Any] | None = None
        self.decomposition_kwargs: dict[str, object] = {}
        self.config_patches: dict[str, Any] = {}

    def benchmark(self, *args: Any, out: torch.Tensor) -> float:
        algo = self.to_callable()
        if self._benchmark_with_cudagraphs:
            return benchmarker.benchmark_gpu_with_cuda_graph(lambda: algo(*args))
        if config.profile_bandwidth_with_do_bench_using_profiling:
            return do_bench_using_profiling(lambda: algo(*args))  # type: ignore[arg-type]
        return benchmarker.benchmark(algo, args, {"out": out}, device=None)

    def call_name(self) -> str:
        raise NotImplementedError

    def to_callable(self) -> Callable[..., Any]:
        raise NotImplementedError

    def kernel_hash_key(self) -> str:
        """
        Hash key for the underlying kernel. By default, we assume there are no
        runtime params, so kernel hash key defaults to choice caller's hash key.
        """
        return self.hash_key()

    def hash_key(self) -> str:
        raise NotImplementedError

    def output_node(self) -> TensorBox:
        raise NotImplementedError

    def info_dict(self) -> dict[str, PrimitiveInfoType | list[PrimitiveInfoType]]:
        """Information returned here is logged to the autotune log file when that is enabled."""
        return {}

    def autoheuristic_id(self) -> str:
        return "unsupported_choice"

    def mark_failed(self) -> None:
        """
        Mark the choice as failed so that it can be
        removed later. Useful for when we decouple
        compilation and tuning.
        """
        self.failed = True

    def supports_reduction_epilogue(self, epilogue: ReductionEpilogue) -> bool:
        """Whether this choice's kernel can be generated with epilogue fused."""
        return False


class TritonTemplateCallerBase(ChoiceCaller):
    # (rows, cols, subtiles) of the output tile each store_output call writes,
    # when the template stores through scalar tile offsets. A tile spans
    # cols * subtiles columns, split into subtiles stored by an unrolled loop.
    output_tile: tuple[int, int, int] | None = None

    def get_make_kernel_render(self) -> Any:
        raise NotImplementedError

    def supports_reduction_epilogue(self, epilogue: ReductionEpilogue) -> bool:
        return epilogue.triton_supported and epilogue.triton_tile_fits(self.output_tile)


_NVUniversalGemmCallerClass: type | None = None


def _is_output_plannable_nvgemm_choice(choice: ChoiceCaller) -> bool:
    global _NVUniversalGemmCallerClass
    if _NVUniversalGemmCallerClass is None:
        try:
            from torch._inductor.codegen.nv_universal_gemm import NVUniversalGemmCaller

            _NVUniversalGemmCallerClass = NVUniversalGemmCaller
        except ImportError:
            return False
    return isinstance(choice, _NVUniversalGemmCallerClass)


class MultiTemplateBuffer(TritonTemplateBuffer):
    """
    Represents a Buffer with multiple backing implementation choices.

    Choices can be TritonTemplates or ExternKernels. During scheduling if there is a potential
    epilogue we will benchmark each of the choices with the epilogue to determine an implementation.
    Otherwise, the fastest base choice will be chosen.
    """

    def __init__(
        self,
        layout: Layout,
        inputs: Sequence[IRNode],
        choice_timings_fn: Callable[[int | None], dict[ChoiceCaller, float]],
        unfiltered_choices: list[ChoiceCaller],
        load_input_fusion_allowed_inputs: OrderedSet[str],
        store_output_fusion_allowed_inputs: OrderedSet[str],
    ) -> None:
        super().__init__(
            layout=layout,
            inputs=inputs,
            make_kernel_render=None,
            load_input_fusion_allowed_inputs=load_input_fusion_allowed_inputs,
            store_output_fusion_allowed_inputs=store_output_fusion_allowed_inputs,
        )
        self._choice_timings_fn = choice_timings_fn
        self._choice_timings: dict[int | None, dict[ChoiceCaller, float]] = {}
        self._choices: list[ChoiceCaller] = unfiltered_choices
        self.original_inputs = inputs
        self._output_plannable = all(
            isinstance(choice, TritonTemplateCallerBase)
            or _is_output_plannable_nvgemm_choice(choice)
            or (
                isinstance(choice, torch._inductor.select_algorithm.ExternKernelCaller)
                and choice.has_out_variant
            )
            for choice in unfiltered_choices
        )
        self._make_kernel_renders: dict[int | None, Any] = {}
        self._render_kind: str | None = None
        # Tracks the bound caller so the fusion-benchmark loop's per-iteration
        # swap is not silently overridden by re-selection from choice_timings().
        self._render_caller: ChoiceCaller | None = None

    @property
    def output_plannable(self) -> bool:
        """True when all choices are TritonTemplates, NVUniversalGemmCallers, or Extern Kernels with out variants."""
        return self._output_plannable

    @property
    def choices(self) -> list[ChoiceCaller]:
        return self._choices

    @property
    def output_tile(self) -> tuple[int, int, int] | None:
        caller = self._render_caller
        if isinstance(caller, TritonTemplateCallerBase):
            return caller.output_tile
        return None

    def choice_timings(
        self, hint_override: int | None = None
    ) -> dict[ChoiceCaller, float]:
        if hint_override not in self._choice_timings:
            self._choice_timings[hint_override] = self._choice_timings_fn(hint_override)
        return self._choice_timings[hint_override]

    @contextlib.contextmanager
    def swap_as_triton_caller(self, caller: TritonTemplateCallerBase) -> Iterator[None]:
        if not isinstance(
            caller, torch._inductor.select_algorithm.TritonTemplateCaller
        ):
            raise AssertionError(type(caller))
        if self.layout != caller.layout:
            raise AssertionError("Expected self.layout == caller.layout")

        render = self.make_kernel_render
        prev_kind = self._render_kind
        prev_caller = self._render_caller
        self.make_kernel_render = caller.get_make_kernel_render()
        self._render_kind = "triton"
        self._render_caller = caller
        try:
            yield
        finally:
            self.make_kernel_render = render
            self._render_kind = prev_kind
            self._render_caller = prev_caller

    def finalize_as_triton_caller(self, caller: TritonTemplateCallerBase) -> None:
        if not isinstance(
            caller, torch._inductor.select_algorithm.TritonTemplateCaller
        ):
            raise AssertionError(type(caller))
        if self.get_size() != caller.layout.size:
            raise AssertionError("Expected self.get_size() == caller.layout.size")
        if self.get_stride() != caller.layout.stride:
            raise AssertionError("Expected self.get_stride() == caller.layout.stride")
        self.make_kernel_render = caller.get_make_kernel_render()
        self._render_kind = "triton"
        self._render_caller = caller

    @contextlib.contextmanager
    def swap_as_nvgemm_caller(self, caller: ChoiceCaller) -> Iterator[None]:
        from torch._inductor.codegen.nv_universal_gemm import NVUniversalGemmCaller

        if not isinstance(caller, NVUniversalGemmCaller):
            raise AssertionError(f"expected NVUniversalGemmCaller, got {type(caller)}")
        if self.layout != caller.layout:
            raise AssertionError("Expected self.layout == caller.layout")

        render = self.make_kernel_render
        prev_kind = self._render_kind
        prev_caller = self._render_caller
        self.make_kernel_render = caller.get_make_kernel_render()
        self._render_kind = "nvgemm"
        self._render_caller = caller
        try:
            yield
        finally:
            self.make_kernel_render = render
            self._render_kind = prev_kind
            self._render_caller = prev_caller

    def finalize_as_nvgemm_caller(self, caller: ChoiceCaller) -> None:
        from torch._inductor.codegen.nv_universal_gemm import NVUniversalGemmCaller

        if not isinstance(caller, NVUniversalGemmCaller):
            raise AssertionError(f"expected NVUniversalGemmCaller, got {type(caller)}")
        if self.get_size() != caller.layout.size:
            raise AssertionError("Expected self.get_size() == caller.layout.size")
        if self.get_stride() != caller.layout.stride:
            raise AssertionError("Expected self.get_stride() == caller.layout.stride")
        self.make_kernel_render = caller.get_make_kernel_render()
        self._render_kind = "nvgemm"
        self._render_caller = caller

    def get_min_choice(
        self, hint_override: int | None = None
    ) -> tuple[ChoiceCaller, float]:
        """The fastest choice, or the fastest extern choice when it is within
        ``max_autotune_extern_gemm_preference`` of it, with its raw timing."""
        timings = self.choice_timings(hint_override=hint_override)
        min_choice = min(timings, key=timings.get)  # type: ignore[arg-type]
        min_choice = torch._inductor.select_algorithm.prefer_extern_choice(
            min_choice, timings
        )
        return (min_choice, timings[min_choice])

    def finalize_as_triton_callers(
        self, callers: dict[int | None, TritonTemplateCallerBase]
    ) -> None:
        """Finalize with multiple callers for different hint overrides"""
        for hint_override, caller in callers.items():
            self._make_kernel_renders[hint_override] = caller.get_make_kernel_render()

        # Set the default to be the one without hint override
        self.make_kernel_render = self._make_kernel_renders[None]
        self._render_kind = "triton"
        self._render_caller = callers[None]


class CUTLASSTemplateBuffer(TemplateBuffer):
    def __init__(
        self,
        layout: Layout,
        inputs: Sequence[IRNode],
        make_kernel_render: Callable[_P, _T],
        workspace_size: int,
        template: CUTLASSTemplate,
        supports_epilogue_fusion: bool,
    ) -> None:
        super().__init__(layout, inputs, make_kernel_render)
        # Global memory (in bytes) needed for this template.
        self.workspace_size = workspace_size
        self.template = template
        self.supports_epilogue_fusion = supports_epilogue_fusion

    def get_workspace_size(self) -> int:
        return self.workspace_size if self.workspace_size is not None else 0

    def emulate_store_fn(self) -> None:
        for output in self.get_outputs():
            ops.store(output.get_name(), None, None)


class CppTemplateBuffer(TemplateBuffer):
    def __init__(
        self,
        layout: Layout,
        inputs: Sequence[IRNode],
        make_kernel_render: Callable[_P, _T],
        template: CppTemplate,
        choice: Any,
    ) -> None:
        super().__init__(layout, inputs, make_kernel_render)
        self.template = template
        self.choice = choice
        self.outputs: list[Buffer] | None = None
        if not template.supports_epilogue_fusion:
            self.allow_epilogue_fusion = False

    def get_layout(self) -> Layout:
        if isinstance(self.layout, MultiOutputLayout):
            if not isinstance(self.outputs, Iterable):
                raise AssertionError(type(self.outputs))

            first_output = self.outputs[0]
            if not isinstance(first_output, Buffer):
                raise AssertionError(type(first_output))
            layout = first_output.layout
            if not isinstance(layout, Layout):
                raise AssertionError(type(layout))
            return layout
        else:
            return super().get_layout()


class CuteDSLTemplateBuffer(TemplateBuffer):
    """
    Buffer for CuteDSL (CUTLASS Python DSL) template kernels.
    Similar to other template buffers but specialized for CuteDSL operations.
    """

    def __init__(
        self,
        layout: Layout,
        inputs: Sequence[IRNode],
        make_kernel_render: Callable[_P, _T],
        template: Any,
        mutated_inputs: Iterable[IRNode] | None = None,
    ) -> None:
        super().__init__(layout, inputs, make_kernel_render)
        self.template = template
        self.mutated_inputs = mutated_inputs
        self.outputs: list[Buffer] = [self]

        if mutated_inputs is not None:
            if not isinstance(self.inputs[0], IRNode):
                raise AssertionError(type(self.inputs[0]))
            device = self.inputs[0].get_device()
            self.outputs += [
                MutationOutput(NoneLayout(device=device), buf, self)
                for buf in mutated_inputs
            ]

    def get_outputs(self) -> list[Buffer]:
        return self.outputs


# TODO: Factor out a common DSL template buffer base shared with
# CuteDSLTemplateBuffer.
class FlyDSLTemplateBuffer(TemplateBuffer):
    """
    Buffer for FlyDSL template kernels.
    Similar to CuteDSLTemplateBuffer but routed through FlyDSL scheduling.
    """

    def __init__(
        self,
        layout: Layout,
        inputs: Sequence[IRNode],
        make_kernel_render: Callable[_P, _T],
        template: Any,
        mutated_inputs: Iterable[IRNode] | None = None,
    ) -> None:
        super().__init__(layout, inputs, make_kernel_render)
        self.template = template
        self.mutated_inputs = mutated_inputs
        self.outputs: list[Buffer] = [self]

        if mutated_inputs is not None:
            if not isinstance(self.inputs[0], IRNode):
                raise AssertionError(type(self.inputs[0]))
            device = self.inputs[0].get_device()
            self.outputs += [
                MutationOutput(NoneLayout(device=device), buf, self)
                for buf in mutated_inputs
            ]

    def get_outputs(self) -> list[Buffer]:
        return self.outputs


class NVUniversalGemmBuffer(TemplateBuffer):
    """
    Buffer for NVIDIA Universal GEMM kernels.

    Unlike CuteDSL templates which use Jinja templates, this generates
    simpler Python code that directly calls the cutlass.operators library.
    """

    def __init__(
        self,
        layout: Layout,
        inputs: Sequence[IRNode],
        kernel: Any,
        accumulator_type: Any,
        variant: Any,  # GemmVariant, use Any to avoid circular import
        workspace_size: int = 0,
        scale_type_a: Any | None = None,
        scale_type_b: Any | None = None,
        swizzle_type_a: Any | None = None,
        swizzle_type_b: Any | None = None,
        supports_epilogue_fusion: bool = False,
        swap_ab: bool = False,
        bias_node: Buffer | None = None,
        output_scale_node: Buffer | None = None,
    ) -> None:
        # We pass None initially, then override with our method below
        super().__init__(layout, inputs, make_kernel_render=None)
        self.kernel = kernel
        self.accumulator_type = accumulator_type
        self.outputs: list[Buffer] = [self]
        self.workspace_size = workspace_size
        self.variant = variant
        self.scale_type_a = scale_type_a
        self.scale_type_b = scale_type_b
        self.swizzle_type_a = swizzle_type_a
        self.swizzle_type_b = swizzle_type_b
        self.supports_epilogue_fusion = supports_epilogue_fusion
        self.swap_ab = swap_ab
        # When set, the last entry of `inputs` is an addmm bias consumed as a
        # fixed bias-add epilogue; the GEMM operands are the remaining inputs.
        self.bias_node = bias_node
        # Native scaled-GEMM alpha is kept as a TemplateBuffer input so the
        # scheduler tracks the dependency, then separated from GEMM operands
        # when rendering the runtime call.
        self.output_scale_node = output_scale_node
        # Store kernel metadata for code generation since kernels aren't serializeable yet
        kernel_impl = getattr(kernel, "impl", None)
        self.kernel_metadata = {
            "kernel_name": kernel.metadata.operator_name,
            "min_cc": kernel.designed_for_min_cc,
            "supports_output_scale": getattr(kernel, "supports_output_scale", False),
            "use_prefetch": getattr(
                kernel_impl,
                "use_prefetch",
                getattr(kernel.metadata.design, "use_prefetch", False),
            ),
            "use_pdl": getattr(
                kernel_impl,
                "use_pdl",
                getattr(kernel.metadata.design, "use_pdl", False),
            ),
            "output_dtype": layout.dtype,
        }
        # Override the instance attribute set by parent with our method
        # This is necessary because TemplateBuffer stores make_kernel_render as instance attr
        self.make_kernel_render = self._make_kernel_render

    def get_workspace_size(self) -> int:
        """Return the workspace size in bytes."""
        return self.workspace_size

    def get_outputs(self) -> list[Buffer]:
        return self.outputs

    def _make_kernel_render(
        self,
        out_node: Any,
        hint_override: int | None = None,
        epilogue: GemmEpiloguePlan | None = None,
        local_reduce: GemmReductionPlan | None = None,
    ) -> tuple[Any, Any]:
        """
        Create a kernel renderer for code generation.

        Returns (kernel, render) tuple where:
        - kernel: NVUniversalGemmKernel object with call_kernel() method
        - render: function that returns source code string
        """
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_kernel import (
            NVUniversalGemmKernel,
        )
        from torch._inductor.utils import Placeholder

        input_nodes: list[Any] = []
        for inp in self.inputs:
            if isinstance(inp, TensorBox):
                inp = inp.data
            if isinstance(inp, StorageBox):
                inp = inp.data
            input_nodes.append(inp)

        output_scale_node = None
        if self.output_scale_node is not None:
            output_scale_node = input_nodes[-1]
            input_nodes = input_nodes[:-1]

        # For a baked addmm bias, the bias is the last input and is consumed by
        # the epilogue, not as a GEMM operand.
        bias_node = None
        if self.bias_node is not None:
            bias_node = input_nodes[-1]
            input_nodes = input_nodes[:-1]

        kernel_name = str(Placeholder.KERNEL_NAME)

        render_kernel = NVUniversalGemmKernel(
            kernel_name=kernel_name,
            input_nodes=input_nodes,
            output_node=out_node,
            kernel_metadata=self.kernel_metadata,
            accumulator_type=self.accumulator_type,
            workspace_size=self.workspace_size,
            variant=self.variant,
            scale_type_a=self.scale_type_a,
            scale_type_b=self.scale_type_b,
            swizzle_type_a=self.swizzle_type_a,
            swizzle_type_b=self.swizzle_type_b,
            epilogue=epilogue,
            local_reduce=local_reduce,
            swap_ab=self.swap_ab,
            bias_node=bias_node,
            output_scale_node=output_scale_node,
        )

        def render():
            return render_kernel.render()

        return render_kernel, render

    def gemm_inputs(self) -> Sequence[IRNode]:
        inputs = cast(Sequence[IRNode], self.inputs)
        num_auxiliary_inputs = int(self.bias_node is not None) + int(
            self.output_scale_node is not None
        )
        if num_auxiliary_inputs:
            return inputs[:-num_auxiliary_inputs]
        return inputs


def is_node_sequence(
    nodes: Sequence[IRNode | Sequence[IRNode]],
) -> TypeIs[Sequence[IRNode]]:
    return all(isinstance(n, IRNode) for n in nodes)


@ir_dataclass(frozen=False)
class InputsKernel(OperationBuffer):
    inputs: Sequence[IRNode | Sequence[IRNode]]

    def input_name(self, i: int) -> str:
        input = self.inputs[i]
        if not isinstance(input, IRNode):
            raise AssertionError("Expected isinstance(input, IRNode)")
        return input.get_name()

    def get_read_writes(self) -> dependencies.ReadWrites:
        reads = OrderedSet[dependencies.Dep]()
        StarDep = dependencies.StarDep
        for input in self.inputs:
            if isinstance(input, Sequence):
                reads.update(StarDep(x.get_name()) for x in input)
            elif isinstance(input, ShapeAsConstantBuffer):
                # Skip creating dependency for symbolics as they're visible globally
                continue
            else:
                reads.add(StarDep(input.get_name()))

        writes = OrderedSet[dependencies.Dep](
            StarDep(buf.get_name()) for buf in self.get_outputs()
        )

        return dependencies.ReadWrites(
            reads=reads,
            writes=writes,
            index_exprs=OrderedSet(),
        )

    def get_reads(self) -> OrderedSet[Dep]:
        return self.get_read_writes().reads

    @classmethod
    def unwrap_storage_for_input(cls, x: IRNode) -> IRNode:
        if isinstance(x, TensorBox):
            x = x.data
        if isinstance(x, StorageBox):
            x = x.data
        if isinstance(x, BaseView) and not isinstance(x, ReinterpretView):
            x = ExternKernel.realize_input(x)
        if isinstance(x, TensorBox):
            # when converting to ReinterpretView fails in the
            # realize_input call above, the result will be wrapped
            # into TensorBox / StorageBox pair as a result of the
            # cls.copy_input call; so we should unwrap recursively
            return cls.unwrap_storage_for_input(x)
        if isinstance(x, TorchBindObject):
            return x
        if not isinstance(x, (Buffer, ReinterpretView)):
            raise AssertionError(type(x))
        return x

    @staticmethod
    def unwrap_storage(
        inputs: Sequence[IRNode | Sequence[IRNode]],
    ) -> list[IRNode | Sequence[IRNode]]:
        inputs_new: list[IRNode | Sequence[IRNode]] = []
        for x in inputs:
            if isinstance(x, Sequence):
                x = [InputsKernel.unwrap_storage_for_input(i) for i in x]
            else:
                x = InputsKernel.unwrap_storage_for_input(x)
            inputs_new.append(x)
        return inputs_new

    def is_extern(self) -> bool:
        return True

    def num_reads(self) -> int:
        return 1

    @cache_on_self_and_args("InputsKernel")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        r = OrderedSet[sympy.Symbol]()
        for inp in self.inputs:
            if isinstance(inp, IRNode):
                r |= inp.get_free_symbol_uses(unbacked_only)
            else:
                for inner_inp in inp:
                    r |= inner_inp.get_free_symbol_uses(unbacked_only)
        return r


class NopKernel(InputsKernel):
    def is_no_op(self) -> bool:
        return True

    def get_reads(self) -> OrderedSet[Dep]:
        return OrderedSet()


class ConcatKernel(NopKernel):
    """
    There isn't actually a real kernel for concat, we just change the
    storage for the upstream data.
    """

    @classmethod
    def create(cls, inputs: Sequence[IRNode], dim: int) -> StorageBox:
        """
        Create the concat kernel from inputs
        """
        device = inputs[0].get_device()
        dtype = inputs[0].get_dtype()
        new_size = list(inputs[0].get_size())
        offsets_start = [0]
        offsets_end = [new_size[dim]]
        if not (0 <= dim < len(new_size)):
            raise AssertionError("Expected 0 <= dim < len(new_size)")
        for i in range(1, len(inputs)):
            input_size = inputs[i].get_size()
            offsets_start.append(new_size[dim])
            if len(input_size) != len(new_size):
                raise AssertionError("Expected len(input_size) == len(new_size)")
            if inputs[i].get_dtype() != dtype:
                raise AssertionError("Expected inputs[i].get_dtype() == dtype")
            if inputs[i].get_device() != device:
                raise AssertionError("Expected inputs[i].get_device() == device")
            for j in range(len(new_size)):
                if j == dim:
                    new_size[j] = new_size[j] + input_size[j]
                else:
                    new_size[j] = V.graph.sizevars.check_equals_and_simplify(
                        new_size[j], input_size[j]
                    )
            offsets_end.append(new_size[dim])

        output_stride: Sequence[int] = FlexibleLayout.contiguous_strides(new_size)
        if config.comprehensive_padding:
            # Ensure the output stride matches the alignment requirements
            output_stride = Layout._pad_strides(
                output_stride, new_size, inputs[0].dtype
            )

        # If any of the inputs is in CL format, use CL format for the output
        for i in range(len(inputs)):
            x = inputs[i]
            if is_storage_and_layout(x):
                layout = x.get_layout()
                if isinstance(
                    layout, FixedLayout
                ) and Layout.is_channels_last_contiguous(layout.size, layout.stride):
                    # use CL stride for the output
                    output_stride = make_channels_last_strides_for(new_size)
                    break
        any_input_is_storage_and_layout = any(is_storage_and_layout(x) for x in inputs)
        fx_node_args = V.graph.current_node.args[0]
        # If any of the inputs has meta tensor and the meta tensor is in CL format, use CL format for the output
        # Skip this check when fx_node_args is not a list (e.g., called from _pad_as_cat).
        if (
            any_input_is_storage_and_layout is False
            and isinstance(fx_node_args, list)
            and any(
                # pyrefly: ignore [missing-attribute]
                "val" in arg.meta
                and (
                    is_contiguous_for_memory_format_or_false(
                        # pyrefly: ignore [missing-attribute]
                        arg.meta["val"],
                        memory_format=torch.channels_last,
                    )
                    or is_contiguous_for_memory_format_or_false(
                        # pyrefly: ignore [missing-attribute]
                        arg.meta["val"],
                        memory_format=torch.channels_last_3d,
                    )
                )
                for arg in fx_node_args
            )
        ):
            output_stride = make_channels_last_strides_for(new_size)

        is_pinned = all(
            is_storage_and_layout(x) and x.get_layout().is_pinned for x in inputs
        )

        if device is None:
            raise AssertionError("Expected device is not None")
        concat_kernel = ConcatKernel(
            name=None,
            layout=FixedLayout(
                device=device,
                dtype=dtype,
                size=new_size,
                stride=output_stride,
                is_pinned=is_pinned,
            ),
            inputs=[],
        )
        kernel = StorageBox(concat_kernel)
        # An input computed straight into the concat storage would leak any
        # in-place mutation of that input into the concat result. Conservative
        # on purpose: these are the inputs of the node being lowered (for
        # aten.cat, the cat's own), and a mutation anywhere in the graph, even
        # before the cat, turns the aliasing off for all of them.
        nodes = V.graph.current_node.all_input_nodes
        mutated = V.graph.mutated_storages
        allow_alias = not any(get_node_storage(n) in mutated for n in nodes)
        op_names = []
        for i, inp in enumerate(inputs):
            if not isinstance(inp, (BaseView, MutableBox)):
                raise AssertionError(type(inp))
            input_buffer = cls.realize_into(
                inp,
                SliceView.create(
                    kernel, dim, offsets_start[i], offsets_end[i], clamp=False
                ),
                allow_alias=allow_alias,
            )
            if not isinstance(input_buffer, Buffer):
                raise AssertionError(type(input_buffer))
            if not isinstance(concat_kernel.inputs, list):
                raise AssertionError(type(concat_kernel.inputs))
            concat_kernel.inputs.append(input_buffer)

            if isinstance(inp.data, BaseView):
                input_unwrapped = inp.data.unwrap_view()
            else:
                input_unwrapped = inp.data
            if (
                isinstance(input_unwrapped, StorageBox)
                and input_unwrapped.is_input_buffer()
                and (dev := inp.get_device()) is not None
                and is_gpu(dev.type)
                and (
                    not is_dynamic(input_buffer)
                    or (
                        dev.type != "mtia"
                        and config.combo_kernel_foreach_dynamic_shapes
                    )
                )
            ):
                op_names.append(input_buffer.get_operation_name())

        if len(op_names) > 1 and V.graph.has_feature(device, BackendFeature.FOREACH):
            V.graph.register_operation_list(op_names)

        concat_kernel.name = V.graph.register_buffer(concat_kernel)
        concat_kernel.inputs = cls.unwrap_storage(concat_kernel.inputs)
        V.graph.register_operation(concat_kernel)

        return kernel

    @classmethod
    def can_realize_into_without_copy(
        cls, src: IRNode, dst: IRNode | None = None
    ) -> bool:
        if isinstance(src, TensorBox):
            # unwrap a TensorBox
            return cls.can_realize_into_without_copy(src.data, dst)

        if not isinstance(src, (BaseView, StorageBox)):
            raise AssertionError(type(src))
        if isinstance(src.data, MultiTemplateBuffer):
            if (
                not isinstance(src.data.layout, FixedLayout)
                or not src.data.output_plannable
            ):
                return False

            # we call can_realize_into_without_copy in cat lowering before we've decided
            # on output format, optimistically assume layout matches
            if dst is None:
                return True

            # otherwise, check equality of layouts
            if len(src.get_stride()) != len(dst.get_stride()):
                return False

            return all(
                V.graph.sizevars.statically_known_equals(s1, s2)
                for s1, s2 in zip(src.get_stride(), dst.get_stride())
            )

        return (
            hasattr(src.data, "layout")
            and isinstance(src.data.layout, FlexibleLayout)
            and not isinstance(src.data, ExternKernelAlloc)
        )

    @cache_on_self_and_args("ConcatKernel")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        return NopKernel.get_free_symbol_uses(self, unbacked_only)

    @classmethod
    def realize_into(cls, src: IRNode, dst: IRNode, allow_alias: bool = True) -> IRNode:
        # Attempt to turn this into a ReinterpretView rather than assert.
        # This has concessions around layout, as as_storage_and_layout
        # can cause us to go from flexible to fixed layout.
        if not isinstance(dst, ReinterpretView):
            if is_storage_and_layout(dst):
                storage, layout = as_storage_and_layout(dst)
                dst = ReinterpretView(data=storage, layout=layout)
        if not isinstance(dst, ReinterpretView):
            raise AssertionError(type(dst))
        if isinstance(src, TensorBox):
            # unwrap a TensorBox
            return cls.realize_into(src.data, dst, allow_alias)

        if isinstance(src, StorageBox) and allow_alias:
            src.realize()
            # ExternKernelAlloc has specific requirements for output layout, should create a copy
            if not hasattr(src.data, "layout"):
                raise AssertionError('Expected hasattr(src.data, "layout")')
            if cls.can_realize_into_without_copy(src, dst):
                # pyrefly: ignore [missing-attribute]
                src.data.layout = NonOwningLayout(dst)
                return src.data
        # introduce a copy
        pw = Pointwise.create(
            device=src.get_device(),
            dtype=src.get_dtype(),
            inner_fn=src.make_loader(),
            ranges=[
                V.graph.sizevars.check_equals_and_simplify(a, b)
                for a, b in zip(src.get_size(), dst.get_size())
            ],
        )
        return cls.realize_into(pw, dst)

    def should_allocate(self) -> bool:
        return True


@contextlib.contextmanager
def _track_fresh_unbacked_symbols(shape_env: ShapeEnv) -> Iterator[None]:
    prev = shape_env._ignore_fresh_unbacked_symbols_set(False)
    try:
        yield
    finally:
        shape_env._ignore_fresh_unbacked_symbols_set(prev)


def _fallback_kernel_symbol_tracking_context(
    shape_env: ShapeEnv | None,
) -> AbstractContextManager[None]:
    if shape_env is not None and shape_env._ignore_fresh_unbacked_symbols_tls():
        return _track_fresh_unbacked_symbols(shape_env)
    return nullcontext()


@dataclasses.dataclass(frozen=True)
class ProcessKernelResult:
    """Structured result of ExternKernel.process_kernel.

    Replaces the positional 5-tuple that was unpacked at every call site.
    unflatten_args(new_tensor_args, new_non_tensor_args) reconstructs the
    original (args, kwargs) tree from replacement lists.
    """

    example_output: Any
    tensor_args: list[IRNode]
    non_tensor_args: list[object]
    unflatten_args: Callable[[Any, Any], Any]
    unbacked_bindings: dict[sympy.Symbol, pytree.KeyPath] | None


@ir_dataclass(frozen=False)
class ExternKernel(InputsKernel):
    """
    A class that represents Kernels which are not directly lowered to Inductor
    Loop Level IR, such as custom operators, or aten operators which we fallback to.
    """

    constant_args: Sequence[Any] = ()
    kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)
    output_view: ReinterpretView | None = None
    python_kernel_name: str | None = None
    cpp_kernel_name: str | None = None
    # FIXME: in some cases we sill need to explicitly pass in ordered_kwargs_for_cpp_kernel
    # We shouldn't need to do this since the information can be retrieved from op_overload._schema.
    ordered_kwargs_for_cpp_kernel: Iterable[str] = dataclasses.field(
        default_factory=list
    )
    op_overload: _OpOverloads | None = None
    arg_properties: list[ArgProperty] | None = None
    allarg_properties: dict[str, ArgProperty] = dataclasses.field(default_factory=dict)
    kwarg_properties: dict[str, ArgProperty] | None = None
    unbacked_bindings: dict[sympy.Symbol, pytree.KeyPath] = dataclasses.field(
        default_factory=dict
    )
    mutation_outputs: list[MutationOutput] = dataclasses.field(default_factory=list)
    tunable_dyn_dims_mask: tuple[bool, bool, bool, bool] | None = None

    def __init__(
        self,
        name: str | None,
        layout: OutputSpec,
        inputs: Sequence[IRNode | Sequence[IRNode]],
        constant_args: Sequence[Any] = (),
        kwargs: dict[str, Any] | None = None,
        output_view: ReinterpretView | None = None,
        python_kernel_name: str | None = None,
        cpp_kernel_name: str | None = None,
        ordered_kwargs_for_cpp_kernel: Iterable[str] = (),
        op_overload: _OpOverloads | None = None,
    ) -> None:
        super().__init__(
            name=name,
            layout=layout,
            inputs=inputs,
        )
        self.constant_args = constant_args
        self.kwargs = kwargs if kwargs else {}
        self.output_view = output_view
        self.op_overload = op_overload
        self.set_cpp_kernel_name(cpp_kernel_name)
        self.set_python_kernel_name(python_kernel_name)
        self.ordered_kwargs_for_cpp_kernel = ordered_kwargs_for_cpp_kernel
        self.collect_arg_kwarg_properties()
        self.unbacked_bindings = {}
        self.mutation_outputs = []
        self.tunable_dyn_dims_mask = None
        self.fx_node = V.graph.current_node
        # Annotations dict for storing metadata (e.g., KernelTemplateChoice)
        self.annotations: dict[str, object] = {}

    def get_outputs(self) -> list[Buffer]:
        return [self, *self.mutation_outputs]

    def get_unbacked_symbol_defs(self) -> OrderedSet[sympy.Symbol]:
        return OrderedSet()

    def get_read_writes(self) -> dependencies.ReadWrites:
        read_writes = super().get_read_writes()

        def add_ir_read(value: object) -> None:
            if isinstance(value, IRNode):
                name = value.maybe_get_name()
                if name is not None:
                    read_writes.reads.add(dependencies.StarDep(name))

        pytree.tree_map_(
            add_ir_read,
            (self.constant_args, self.kwargs),
            is_leaf=lambda value: isinstance(value, IRNode),
        )
        return read_writes

    def collect_arg_kwarg_properties(self) -> None:
        # if self.op_overload is torch._ops.OpOverload, we can use its schema to collect additional
        # information for args and kwargs, e.g. type and default value, to help with the cpp wrapper codegen
        self.arg_properties = (
            [
                {
                    "name": x.name,
                    "type": x.real_type,
                    "default_value": x.default_value,
                }
                for x in self.op_overload._schema.arguments
                if not x.kwarg_only
            ]
            if isinstance(self.op_overload, torch._ops.OpOverload)
            else [{} for i in range(len(self.inputs))]
        )
        self.allarg_properties = (
            {
                x.name: {"type": x.real_type, "default_value": x.default_value}
                for x in self.op_overload._schema.arguments
            }
            if isinstance(self.op_overload, torch._ops.OpOverload)
            else {}
        )
        # FIXME: self.kwargs does not always match kwargs defined in schema, so sometimes
        # ordered_kwargs_for_cpp_kernel is explicitly passed in.
        if isinstance(self.op_overload, torch._ops.OpOverload):
            if not self.ordered_kwargs_for_cpp_kernel:
                self.ordered_kwargs_for_cpp_kernel = [
                    x.name for x in self.op_overload._schema.arguments if x.kwarg_only
                ]
            self.schema_kwargs = [
                x for x in self.op_overload._schema.arguments if x.kwarg_only
            ]
        else:
            self.schema_kwargs = []

    def decide_layout(self) -> None:
        if isinstance(self.layout, FlexibleLayout):
            self.apply_constraint()
            self.freeze_layout()

    def codegen_comment(
        self, wrapper: PythonWrapperCodegen, kernel_name: str | None = None
    ) -> None:
        origin_str, _detailed_origin_str = get_kernel_metadata(self, wrapper)
        if origin_str:
            wrapper.make_comment(origin_str)

        if not kernel_name:
            kernel_name = self.try_get_kernel_name()
        if kernel_name:
            from .debug import set_kernel_post_grad_provenance_tracing

            debug_handle = set_kernel_post_grad_provenance_tracing(
                self, kernel_name, is_extern=True
            )
            wrapper.write_provenance_debug_handle(kernel_name, debug_handle)

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        raise NotImplementedError

    def set_cpp_kernel_name(self, cpp_kernel_name: str | None = None) -> None:
        self.cpp_kernel_name = cpp_kernel_name
        if not V.graph.cpp_wrapper or not isinstance(
            self.op_overload, torch._ops.OpOverload
        ):
            return

        kernel = self.op_overload
        if self.cpp_kernel_name is None:
            # Try to construct cpp_kernel_name from op_overload
            if kernel.namespace == "aten":
                # Calling with the default kernel name can lead to ambiguous behavior like the following example.
                # repeat_interleave(const at::Tensor & repeats, std::optional<int64_t> output_size=std::nullopt)
                # repeat_interleave(const at::Tensor & self, int64_t repeats,
                #       std::optional<int64_t> dim=std::nullopt, std::optional<int64_t> output_size=std::nullopt)
                opname = (
                    kernel.__name__.split(".")[0]
                    if kernel._overloadname == "default"
                    else kernel.__name__.replace(".", "_")
                )
                # If the op has a versioned c_shim entry, call the latest _v{N}
                # variant so new AOTI artifacts match the current op schema. The
                # unversioned shim is retained solely for BC with existing
                # already-compiled artifacts.
                version_info = get_aten_c_shim_ops(self.get_device()).get(
                    f"aten.{kernel.__name__}", {}
                )
                latest_version = max(
                    (int(v[1:]) for v in version_info if v.startswith("v")),
                    default=1,
                )
                if latest_version > 1:
                    opname = f"{opname}_v{latest_version}"
                self.cpp_kernel_name = f"at::_ops::{opname}::call"
            else:
                self.cpp_kernel_name = kernel._schema.name

    def set_python_kernel_name(self, python_kernel_name: str | None) -> None:
        self.python_kernel_name = python_kernel_name
        if python_kernel_name is not None:
            return

        kernel = self.op_overload
        if kernel is None:
            pass
        elif isinstance(kernel, torch._ops.HigherOrderOperator):
            self.python_kernel_name = f"torch.ops.higher_order.{kernel.__name__}"
        else:
            self.python_kernel_name = (
                f"{kernel.__module__.replace('._ops.', '.ops.')}.{kernel.__name__}"
            )

    def try_get_kernel_name(self) -> str | None:
        from .codegen.cpp_wrapper_cpu import CppWrapperCpu

        device = d.type if (d := self.get_device()) else V.graph.device_type
        if V.graph.fx_wrapper:
            return self.python_kernel_name
        elif V.graph.cpp_wrapper:
            if not isinstance(V.graph.wrapper_code, CppWrapperCpu):
                raise AssertionError(type(V.graph.wrapper_code))
            if self.cpp_kernel_name is None:
                return None
            return V.graph.wrapper_code.get_c_shim_func_name(
                self.cpp_kernel_name, device
            )
        else:
            return self.python_kernel_name

    def get_kernel_name(self) -> str:
        name = self.try_get_kernel_name()
        if name is None:
            raise AssertionError("Expected name is not None")
        return name

    @staticmethod
    def copy_input(x: IRNode) -> TensorBox:
        pw = Pointwise.create(
            device=x.get_device(),
            dtype=x.get_dtype(),
            inner_fn=x.make_loader(),
            ranges=x.get_size(),
            origin_node=x.get_origin_node(),
            traceback=x.get_traceback(),
        )
        pw.realize()
        return pw

    @classmethod
    def process_kernel(
        cls, kernel: _OpOverloads, *args: Any, **kwargs: Any
    ) -> ProcessKernelResult:
        """Partition kernel args into tensor and non-tensor, realize tensor inputs,
        re-run fake tensor propagation with the realized strides, and return a
        ProcessKernelResult (see that class for field semantics).
        """
        binded_args = {"args": args, "kwargs": kwargs}

        args_flat, args_spec = pytree.tree_flatten(binded_args)

        args_flat_is_tensor: list[bool] = []
        # tensor_args can be either tensor or torchbind objects
        tensor_args: list[IRNode] = []
        non_tensor_args: list[object] = []
        real_non_tensor_args: list[
            FakeScriptObject
            | torch._C.Generator
            | torch._C.ScriptObject
            | torch.Tensor
            | IntLikeType
        ] = []
        for arg in args_flat:
            match arg:
                case Expr():
                    node = V.graph.sizevars.shape_env.create_symintnode(arg, hint=None)
                    args_flat_is_tensor.append(False)
                    non_tensor_args.append(node)
                    real_non_tensor_args.append(node)

                case GeneratorState():
                    args_flat_is_tensor.append(False)
                    non_tensor_args.append(arg)
                    device_index = arg.device.index
                    if not (
                        arg.device.type in ["cuda", "xpu"] and device_index is not None
                    ):
                        raise AssertionError(
                            'Expected arg.device.type in ["cuda", "xpu"] and device_index is not None'
                        )
                    real_non_tensor_args.append(
                        torch._C._accelerator_getDefaultGenerator(
                            device_index
                        ).clone_state()
                    )

                case OpaqueObjectState():
                    args_flat_is_tensor.append(False)
                    non_tensor_args.append(arg)
                    real_non_tensor_args.append(arg.value)

                case IRNode():
                    args_flat_is_tensor.append(True)
                    tensor_args.append(arg)

                case _:
                    args_flat_is_tensor.append(False)
                    non_tensor_args.append(arg)
                    real_non_tensor_args.append(arg)

        def unflatten_args(
            new_tensor_args: Sequence[_T], new_non_tensor_args: Sequence[_T]
        ) -> tuple[list[_T], dict[str, _T]]:
            result = []
            it_tensors = iter(new_tensor_args)
            it_non_tensors = iter(new_non_tensor_args)
            for is_tensor in args_flat_is_tensor:
                if is_tensor:
                    result.append(next(it_tensors))
                else:
                    result.append(next(it_non_tensors))
            r = pytree.tree_unflatten(result, args_spec)
            return r.get("args", []), r.get("kwargs", {})

        tensor_args = [cls.realize_input(x) for x in tensor_args]

        # freeze layout otherwise our output stride calculation might
        # become incorrect
        for x in tensor_args:
            if is_storage_and_layout(x):
                as_storage_and_layout(x, freeze=True)

        # Rerun fake tensor propagation, because Inductor may have changed the
        # strides of inputs and we need to determine accurately what the
        # output stride will be.
        example_args: list[
            torch.Tensor | torch._C.ScriptObject | FakeScriptObject | torch.Generator
        ] = []

        # We need to retain the constant values of fake tensors that we originally
        # propagated the graph with, because for some operators running without a
        # constant would trigger an error / DataDependentException
        # TorchBind fake objects are mutable and may have been advanced by AOT
        # tracing. Replay effectful ops on a fresh per-graph copy of the guarded
        # object state instead of the already-mutated lowering value.
        replay_torchbind = (
            isinstance(kernel, torch._higher_order_ops.torchbind.CallTorchBind)
            or V.current_node.target is torch._higher_order_ops.effects.with_effects
        )
        for x in tensor_args:
            # if x is a view of a constant, we need to realize the view
            # (we can't pass the constant into the kernel directly)
            if not isinstance(x, BaseView) and x.get_name() in V.graph.constants:
                example_args.append(V.graph.constants[x.get_name()])
            elif (
                not isinstance(x, BaseView)
                and x.get_name() in V.graph.torchbind_constants
            ):
                example_args.append(V.graph.torchbind_constants[x.get_name()])
            elif isinstance(x, TorchBindObject):
                if replay_torchbind:
                    replay_objects = V.graph.torchbind_replay_objects
                    if x.get_name() not in replay_objects:
                        replay_objects[x.get_name()] = maybe_to_fake_obj(
                            V.fake_mode, x.get_real_obj()
                        )
                    example_args.append(replay_objects[x.get_name()])
                else:
                    example_args.append(x.get_value())
            elif isinstance(x, OpaqueMultiOutput):
                example_args.append(x.opaque_example_value)
            elif isinstance(x, torch._inductor.ir.GeneratorState):
                device_index = x.device.index
                if not (x.device.type in ["cuda", "xpu"] and device_index is not None):
                    raise AssertionError(
                        'Expected x.device.type in ["cuda", "xpu"] and device_index is not None'
                    )
                example_args.append(
                    torch._C._accelerator_getDefaultGenerator(
                        device_index
                    ).clone_state()
                )
            else:
                example_args.append(ir_node_to_tensor(x))

        new_args, new_kwargs = unflatten_args(example_args, real_non_tensor_args)
        shape_env = V.fake_mode.shape_env
        with (
            enable_python_dispatcher(),
            _fallback_kernel_symbol_tracking_context(shape_env),
        ):
            example_output = kernel(*new_args, **new_kwargs)

        unbacked_bindings: dict[sympy.Symbol, pytree.KeyPath] | None = None
        if shape_env:
            node_meta_val = V.current_node.meta.get("val")
            ctx: AbstractContextManager[None] = nullcontext()
            if V.current_node.target is torch._higher_order_ops.effects.with_effects:
                # remove the first effect token in meta["val"] and meta["unbacked_bindings"]
                # pyrefly: ignore[unsupported-operation]
                node_meta_val = node_meta_val[1]
                ctx = _remove_effect_token_unbacked_bindings(V.current_node)

            with ctx:
                rebind_unbacked(shape_env, V.current_node, example_output)
            unbacked_bindings = compute_unbacked_bindings(
                shape_env, example_output, node_meta_val
            )

        example_out_li = (
            [example_output]
            if not isinstance(example_output, (list, tuple))
            else example_output
        )
        # Skip when partitioning splits off cudagraph-unsafe ops: it handles sparse outputs
        for t in example_out_li:
            if (
                isinstance(t, torch.Tensor)
                and t.is_sparse
                and not V.graph.partition_plan.cudagraphs_per_partition
            ):
                msg = "sparsity not handled. Please file issue for sparse inference weights."
                if stack_trace := V.graph.current_node.meta.get("stack_trace", None):
                    msg = f"{msg} Found from : \n {stack_trace}"
                V.graph.disable_cudagraphs_reason = msg

        return ProcessKernelResult(
            example_output=example_output,
            tensor_args=tensor_args,
            non_tensor_args=non_tensor_args,
            unflatten_args=unflatten_args,
            unbacked_bindings=unbacked_bindings,
        )

    @classmethod
    def convert_to_reinterpret_view(cls, x: IRNode) -> ReinterpretView:
        """
        In order to pass this to an extern kernel we need a
        ReinterpretView not a View.  This allows us to avoid some
        unneeded copies.
        """
        if not isinstance(x, BaseView):
            raise AssertionError(type(x))
        if isinstance(x, ReinterpretView):
            return x

        # NOTE: Don't use extract_read_writes here as it fails when
        # make_loader() inlines the computation
        x_unwrap_view = x.unwrap_view()
        buf = V.graph.get_buffer(x_unwrap_view.get_name())
        if buf is None:
            raise AssertionError("Expected buf is not None")
        x_unwrap_view_fx_node = buf.get_origin_node()
        # Prefer channels last format according to how the format is set from eager.
        if (
            x_unwrap_view_fx_node is not None
            and "val" in x_unwrap_view_fx_node.meta
            and isinstance(x_unwrap_view, (ReinterpretView, Buffer, MutableBox))
            and isinstance(x_unwrap_view.layout, FlexibleLayout)
            and (
                is_contiguous_for_memory_format_or_false(
                    x_unwrap_view_fx_node.meta["val"],
                    memory_format=torch.channels_last,
                )
                or is_contiguous_for_memory_format_or_false(
                    x_unwrap_view_fx_node.meta["val"],
                    memory_format=torch.channels_last_3d,
                )
            )
        ):
            x_unwrap_view.freeze_layout_with_same_order(
                make_channels_last_strides_for(x_unwrap_view.get_size())
            )
        else:
            x_unwrap_view.freeze_layout()

        index_args, var_ranges = dependencies.index_vars_squeeze(
            x.get_size(), prefix="r"
        )
        range_vars = index_args[0]
        index = x.make_indexer()(range_vars)

        index = V.graph.sizevars.simplify_with_ranges(index, var_ranges)
        strides = V.graph.sizevars.stride_vars(index, range_vars)
        offset = V.graph.sizevars.offset_var(index, range_vars)
        expected = sympy_dot(range_vars, strides) + offset

        if index != expected:
            log.debug(
                "convert_to_reinterpret_view failed: stride=%s offset=%s index=%s",
                strides,
                offset,
                index,
            )
            raise NotImplementedError

        return ReinterpretView(
            data=x.data,
            layout=FixedLayout(
                device=x.get_device_or_error(),
                dtype=x.get_dtype(),
                size=x.get_size(),
                stride=strides,
                offset=offset,
                is_pinned=False,
            ),
        )

    @classmethod
    def realize_input(cls, x: IRNode) -> IRNode:
        if x is None:
            return NoneAsConstantBuffer()
        if isinstance(x, (Expr, sympy.logic.boolalg.Boolean, int)):
            return ShapeAsConstantBuffer(expr=x)
        if isinstance(x, Constant):
            # We need to unset fake mode, or else the torch.tensor() call will
            # turn into a FakeTensor
            with _disable_current_modes():
                return V.graph.add_tensor_constant(
                    torch.tensor(x.value, dtype=x.get_dtype(), device=x.get_device())
                )
        if isinstance(x, ConstantBuffer):
            return x
        if isinstance(x, TensorBox):
            return cls.realize_input(x.data)
        if isinstance(x, ReinterpretView):
            return ReinterpretView(
                data=cls.realize_input(x.data), layout=x.get_layout()
            )
        if isinstance(x, BaseView):
            x.realize()
            if is_storage_and_layout(x.unwrap_view()):
                try:
                    return cls.convert_to_reinterpret_view(x)
                except NotImplementedError:
                    pass
        if isinstance(x, StorageBox):
            # TODO(jansel): impose layout preference on realized buffer
            x.realize()
            return x
        if isinstance(x, (NonTensorObj, ShapeAsConstantBuffer, OpaqueMultiOutput)):
            return x
        return cls.copy_input(x)

    @classmethod
    def require_stride1(cls, x: IRNode) -> IRNode:
        if is_storage_and_layout(x):
            # hint is safe: every freeze keeps some stride equal to 1
            if len(x.get_stride_hint()) == 0:
                return x
            for stride in x.get_stride_hint():
                if stride == 1:
                    return x
        return cls.copy_input(x)

    @classmethod
    def require_strides(
        cls,
        x: IRNode,
        order: Sequence[int] | None = None,
        exact_strides: Sequence[_IntLike] | None = None,
        allow_padding: bool = False,
    ) -> IRNode:
        """Ensure x has the requested stride order or exact strides, inserting a copy if needed."""
        if not (order is not None or exact_strides is not None):
            raise AssertionError(
                "Expected order is not None or exact_strides is not None"
            )
        # Layout generally doesn't matter, but some consuming external ops might have requirements
        if x.get_numel() in (0, 1) and not exact_strides:
            return x

        # require x to have the layout
        if is_storage_and_layout(x):
            if isinstance(x.get_layout(), FlexibleLayout):
                if order:
                    # If the FlexibleLayout already has the size and stride in the required order,
                    # freeze it to a FixedLayout by using its current size and stride.
                    # The behavior of using its current size and stride or the given order can be different
                    # if the size and stride has ambiguilty, for example for a 4D input where the iC = 1:
                    # size=[s0, 1, 28, 28], stride=[784, 784, 28, 1]. If the required order is [3, 0, 2, 1] (channels last),
                    # the current size and stride already satisfies this order.
                    # However by freezing it to the required order, the layout will be changed to:
                    # size=[s0, 1, 28, 28], stride=[784, 1, 28, 1]), which is not actually necessary.
                    use_current_stride_order = is_stride_order_storage_and_layout(
                        x, order
                    )
                    if use_current_stride_order:
                        x.freeze_layout()
                    else:
                        # fix flexiblelayout to be FixedLayout with stride_order
                        as_storage_and_layout(
                            x,
                            freeze=True,
                            want_contiguous=False,
                            stride_order=order,
                            allow_padding=allow_padding,
                        )
                    return x
                else:
                    # If the exact_strides is given, freeze the FlexibleLayout to a FixedLayout with the exact_strides.
                    as_storage_and_layout(
                        x,
                        freeze=True,
                        want_contiguous=False,
                        stride_order=None,
                        allow_padding=allow_padding,
                        exact_strides=exact_strides,
                    )
                    return x

            # When padding is allowed, check if the buffer's existing strides
            # match padded versions of the requested strides (e.g. concat graph
            # outputs that were already padded by ConcatKernel).
            padded_exact_strides = None
            if allow_padding and exact_strides:
                padded_exact_strides = list(
                    Layout._pad_strides(exact_strides, x.get_size(), x.get_dtype())
                )

            if isinstance(x.get_layout(), (FixedLayout, NonOwningLayout)) and (
                (order and x.get_layout().is_stride_ordered(order))
                or (
                    exact_strides
                    and significant_strides_equal(
                        exact_strides, x.get_layout().stride, x.get_size()
                    )
                )
            ):
                return (
                    try_match_insignificant_strides(x, exact_strides)
                    if exact_strides is not None
                    else x
                )
            # Accept already-padded buffers when padding is allowed
            elif (
                padded_exact_strides is not None
                and isinstance(x.get_layout(), (FixedLayout, NonOwningLayout))
                and significant_strides_equal(
                    padded_exact_strides, x.get_layout().stride, x.get_size()
                )
            ):
                return try_match_insignificant_strides(x, padded_exact_strides)
            elif isinstance(
                (mutation_layout := x.get_layout()), MutationLayoutSHOULDREMOVE
            ):
                if isinstance(
                    (real_layout := mutation_layout.real_layout()), FlexibleLayout
                ):
                    raise AssertionError(
                        "the MutationLayoutSHOULDREMOVE's real layout shouldn't be FlexibleLayout"
                    )
                elif isinstance(real_layout, FixedLayout) and (
                    (order and real_layout.is_stride_ordered(order))
                    or (
                        exact_strides
                        and significant_strides_equal(
                            exact_strides, real_layout.stride, x.get_size()
                        )
                    )
                ):
                    return x

        # TODO - Storage to InputBuffer
        if isinstance(x, InputBuffer) and (
            (order and x.get_layout().is_stride_ordered(order))
            or (
                exact_strides
                and significant_strides_equal(
                    exact_strides, x.get_layout().stride, x.get_size()
                )
            )
        ):
            return x
        if (
            isinstance(x, TensorBox)
            and isinstance(x.data, BaseView)
            and not isinstance(x.data, ReinterpretView)
            and is_storage_and_layout(unwrap_view := x.unwrap_view())
            and hasattr(unwrap_view, "data")
            and not isinstance(unwrap_view.data, ExternKernelAlloc)
        ):
            try:
                x.data = cls.convert_to_reinterpret_view(x.data)
                if order:
                    return cls.require_stride_order(
                        x, order, allow_padding=allow_padding
                    )
                elif exact_strides:
                    return cls.require_exact_strides(
                        x, exact_strides, allow_padding=allow_padding
                    )
            except NotImplementedError:
                pass

        # Preserve ExpandView representation that would be lost during copy_input
        # Without representation of the expand in inductor IR, in codegen we end up
        # launching a grid for the full size tensor and doing redundant computation
        # across expanded dims.
        # TODO: could also be good to have a codegen fix to recognize overlapping elements

        expanded_dims: list[int] | None = None
        orig_size = x.get_size()
        if exact_strides is not None:
            sizevars = V.graph.sizevars
            expanded_dims = [
                i
                for i in range(len(x.get_size()))
                if sizevars.statically_known_equals(exact_strides[i], 0)
                and sizevars.statically_known_geq(x.get_size()[i], 2)
            ]

            for dim in expanded_dims:
                x = torch._inductor.lowering.slice_(x, dim, 0, 1)

        if x.get_dtype().is_complex:
            # Triton signature codegen has no complex pointer dtype, so avoid
            # materializing complex layout constraints through a pointwise copy.
            if exact_strides is not None:
                layout = FlexibleLayout(
                    x.get_device_or_error(), x.get_dtype(), x.get_size()
                ).as_exact_strides(exact_strides, allow_padding=allow_padding)
            else:
                if order is None:
                    raise AssertionError(
                        "Expected order is not None when exact_strides is None"
                    )
                layout = FlexibleLayout(
                    x.get_device_or_error(), x.get_dtype(), x.get_size()
                ).as_stride_order(order, allow_padding=allow_padding)

            src = x
            x = torch._inductor.lowering.empty_strided(
                x.get_size(),
                layout.stride,
                dtype=x.get_dtype(),
                device=x.get_device_or_error(),
            )
            InplaceCopyFallback.create(x, src)
        else:
            # Although this is a clone, inductor is good about fusing clones into previous
            # operations if they weren't realized and their layouts were flexible.
            x = cls.copy_input(x)

            as_storage_and_layout(
                x,
                freeze=True,
                want_contiguous=False,
                stride_order=order,
                allow_padding=allow_padding,
                exact_strides=exact_strides,
            )
        if (
            order
            and not free_unbacked_symbols(x.get_size())
            and not free_unbacked_symbols(x.get_stride())
        ):
            if not is_stride_order_storage_and_layout(x, order):
                raise AssertionError(
                    "Expected is_stride_order_storage_and_layout(x, order)"
                )
        elif expanded_dims:
            if not (orig_size is not None and exact_strides is not None):
                raise AssertionError(
                    "Expected orig_size is not None and exact_strides is not None"
                )
            x = torch._inductor.lowering.expand(x, orig_size)
            # the expand will sometimes may change insignificant strides, so match them back
            return try_match_insignificant_strides(x, exact_strides)

        return x

    @classmethod
    def require_exact_strides(
        cls, x: IRNode, exact_strides: Sequence[_IntLike], allow_padding: bool = False
    ) -> IRNode:
        return cls.require_strides(
            x,
            exact_strides=[
                s.node.expr if isinstance(s, torch.SymInt) else s for s in exact_strides
            ],
            allow_padding=allow_padding,
        )

    @classmethod
    def require_stride_order(
        cls, x: IRNode, order: Sequence[int], allow_padding: bool = False
    ) -> IRNode:
        return cls.require_strides(x, order=order, allow_padding=allow_padding)

    @classmethod
    def require_channels_last(cls, x: IRNode) -> IRNode:
        return cls.require_stride_order(x, NHWC_STRIDE_ORDER)

    @classmethod
    def require_channels_last_3d(cls, x: IRNode) -> IRNode:
        return cls.require_stride_order(x, NHWDC_STRIDE_ORDER)

    @classmethod
    def require_contiguous(cls, x: IRNode) -> IRNode:
        def is_mkldnn_tensor(x: IRNode) -> bool:
            try:
                name = x.get_name()
            except (AttributeError, NotImplementedError):
                return False

            return name in V.graph.constants and V.graph.constants[name].is_mkldnn

        # TODO move this to the more proper places
        if is_mkldnn_tensor(x):
            return x
        else:
            return cls.require_exact_strides(
                x, FlexibleLayout.contiguous_strides(x.get_size())
            )

    @classmethod
    def require_contiguous_strides(cls, x: IRNode) -> IRNode:
        # TODO: combine this with require_contiguous after
        # https://github.com/pytorch/pytorch/pull/148235 lands.
        return cls.require_exact_strides(
            x, FlexibleLayout.contiguous_strides(x.get_size())
        )

    def apply_constraint(self) -> None:
        pass

    def fill_non_provided_args(
        self, args: Sequence[Any], kwargs: dict[str, Any]
    ) -> Sequence[Any]:
        # Previously, we want to maintain forward-compatibility by skipping
        # default args in the serialized artifacts in fbcode. However,
        # some of our shim interfaces require default values being OrderedSet.
        # Discussed with Sherlock offline and we decided to allow serializing
        # default args into the C++ wrapper code for now. We will refine this
        # part if we see real FC requirement. More details related to FC
        # can be found at:
        # https://docs.google.com/document/d/1FzWm-sHYwmRi3x_g036kOxd99KaYquUsA-L5JwOn8ys/edit?usp=sharing
        if not isinstance(args, Sequence):
            raise AssertionError(type(args))
        if not isinstance(args, list):
            args = list(args)
        if not self.arg_properties:
            raise AssertionError("ExternKernel.arg_properties should not be empty")

        n_args = len(args)
        n_pos_args = len(self.arg_properties)
        # For cpp wrapper, if some positional args are not provided, we need to check
        # if they're in the kwargs or use their default value. This is schema-based and
        # only applies to OpOverloads: for HigherOrderOperators (and other non-OpOverload
        # kernels) collect_arg_kwarg_properties fills arg_properties with empty placeholder
        # dicts (one per flattened input, not the positional-arg count), so they have no
        # "name"/"default_value" to fill from and the args/kwargs from unflatten_args are
        # already complete. e.g. triton_kernel_wrapper_functional passes all its tensors via
        # kwargs (n_args == 0), which would otherwise index empty dicts here -> KeyError.
        if n_args < n_pos_args and isinstance(self.op_overload, torch._ops.OpOverload):
            log.debug(
                "%s has %d unprovided positional arguments. "
                "Will check if they are in the keyword arguments or will use default values.",
                self.op_overload,
                n_pos_args - n_args,
            )
            for i in range(n_args, n_pos_args):
                arg_name = self.arg_properties[i]["name"]
                args.append(
                    kwargs[arg_name]
                    if arg_name in kwargs
                    else self.arg_properties[i]["default_value"]
                )
        return args

    def codegen_const_args(self, names: list[str] | None = None) -> list[str]:
        if V.graph.cpp_wrapper:
            result = []
            # Aten ops follow the convention that tensor args are before non-tensor args,
            # in which case the following 'len(self.inputs) + i' logic works. But this
            # may not be true for other ops, and if that is the case, caller needs to
            # pass in a list of const arg names for arg_properties lookup.
            name_to_arg_properties: dict[str, ArgProperty] | None = None
            if names and self.arg_properties:
                if len(self.constant_args) != len(names):
                    raise AssertionError(
                        "names passed to codegen_const_args does not match self.constant_args"
                    )
                name_to_arg_properties = {
                    name: arg
                    for arg in self.arg_properties
                    if (name := arg.get("name")) is not None
                }

            for i, x in enumerate(self.constant_args):
                if name_to_arg_properties is not None:
                    if names is None:
                        raise AssertionError("Expected names is not None")
                    prop = name_to_arg_properties.get(names[i])
                    type_ = prop.get("type") if prop else None
                else:
                    idx = len(self.inputs) + i
                    type_ = (
                        self.arg_properties[idx].get("type")
                        if self.arg_properties and idx < len(self.arg_properties)
                        else None
                    )
                result.append(V.graph.wrapper_code.val_to_arg_str(x, type_))
            return result
        else:
            return [V.graph.wrapper_code.val_to_arg_str(a) for a in self.constant_args]

    def codegen_args(self) -> list[str]:
        if V.graph.cpp_wrapper and self.op_overload is not None:
            # cpp wrapper needs special logic to fill in missing args with default values
            inputs = self.fill_non_provided_args(
                [*self.inputs, *self.constant_args], self.kwargs
            )
            # fill_non_provided_args has handled constant args, so no need to codegen for that later
            need_codegen_constant_args = False
        else:
            inputs = self.inputs
            need_codegen_constant_args = True

        args = []
        for i, x in enumerate(inputs):
            if V.graph.cpp_wrapper:
                if not (self.arg_properties and i < len(self.arg_properties)):
                    raise AssertionError(
                        "Invalid access to ExternKernel.arg_properties"
                    )
                type_ = self.arg_properties[i].get("type")
                args.append(V.graph.wrapper_code.val_to_arg_str(x, type_))
            else:
                args.append(V.graph.wrapper_code.val_to_arg_str(x))
        if need_codegen_constant_args:
            args.extend(self.codegen_const_args())
        return args

    def get_kwargs_value(self, arg_name: str, **kwargs: Any) -> Any:
        """Given an argument name, queries for values in (in order):
        1. any provided kwargs for this function.
        2. the class self.kwargs member.
        3. any available default arguments in self.allarg_properties."""
        if arg_name in kwargs:
            return kwargs.get(arg_name)
        if arg_name in self.kwargs:
            return self.kwargs.get(arg_name)
        if (arg := self.allarg_properties.get(arg_name)) is not None:
            return arg.get("default_value")
        raise AssertionError(f"{arg_name} not in self.allarg_properties")

    def codegen_kwargs(self, skip_out: bool = False) -> list[str]:
        if V.graph.cpp_wrapper:
            if self.op_overload is not None and len(self.schema_kwargs) == 0:
                # All the args should have been generated by fill_non_provided_args in codegen_args
                return []

            kwargs = []
            for arg_name in self.ordered_kwargs_for_cpp_kernel:
                if skip_out and arg_name == "out":
                    # ExternKernelOut has its own logic for inserting the out parameter
                    continue

                v = self.get_kwargs_value(arg_name)
                if isinstance(v, Expr):
                    kwargs.append(v)
                else:
                    if self.allarg_properties is None:
                        raise AssertionError(
                            "Expected self.allarg_properties is not None"
                        )
                    type_ = self.allarg_properties.get(arg_name, {}).get("type")
                    kwargs.append(V.graph.wrapper_code.val_to_arg_str(v, type_))
        else:
            kwargs = [
                f"{k}={V.graph.wrapper_code.val_to_arg_str(v)}"
                for k, v in self.kwargs.items()
            ]
        return kwargs

    def get_op_name(self) -> str:
        if self.fx_node is not None:
            target = self.fx_node.target
            op_namespace = getattr(target, "__module__", "unknown_namespace")
            op_namespace = op_namespace.replace("._ops.", ".ops.")
            op_namespace = op_namespace.rsplit(".", 1)[0]
            op_name = f"{op_namespace}.{target}"
        else:
            op_name = "unknown_op"
        return op_name

    def is_inplace_view(self) -> bool:
        return (
            isinstance(self.op_overload, torch._ops.OpOverload)
            and torch.Tag.inplace_view in self.op_overload.tags
        )

    def should_assert_dtype(self, op_name: str) -> bool:
        # FakeTensor does not support quantized meta tensors today, so
        # quantize_per_tensor's fake dtype intentionally remains non-quantized.
        return (
            not self.is_inplace_view()
            and not op_name.startswith("torch.ops.aten.quantize_per_tensor.")
            and (
                self.op_overload
                not in (
                    torch.ops.aten.quantize_per_tensor.default,
                    torch.ops.aten.quantize_per_tensor.tensor_qparams,
                )
            )
        )

    def get_assert_name(self) -> str:
        name = self.get_name()
        if V.graph.cpp_wrapper and self.is_inplace_view():
            # inplace_view ops (e.g. set_.source_Tensor) don't declare an
            # output variable; assert on the mutated input instead.
            if not isinstance(self.inputs[0], IRNode):
                raise AssertionError("Expected isinstance(self.inputs[0], IRNode)")
            name = self.inputs[0].get_name()
        return name

    def codegen_size_asserts(self, wrapper: PythonWrapperCodegen) -> None:
        if not config.size_asserts:
            return
        if self.is_inplace_view() and not V.graph.cpp_wrapper:
            return
        op_name = self.get_op_name()
        name = self.get_assert_name()
        dtype = self.get_dtype() if self.should_assert_dtype(op_name) else None
        wrapper.write_assert_size_stride(
            name, self.get_size(), self.get_stride(), op_name, dtype
        )

    def codegen_alignment_asserts(self, wrapper: PythonWrapperCodegen) -> None:
        # Preserve the existing Python-wrapper behavior for inplace-view
        # results. Only cpp_wrapper needs get_assert_name() to spell the check
        # with the mutated input handle because its shim declares no output.
        if config.alignment_asserts:
            name = self.get_assert_name()
            # For cpp_wrapper inplace-view ops, `name` is the mutated input
            # variable used to spell the runtime check, while self.get_name()
            # describes the post-mutation result whose layout was classified.
            # Keep the alignment decision tied to that result layout.
            aligned = self.get_name() not in V.graph.unaligned_buffers
            op_name = self.get_op_name()
            if aligned:
                wrapper.write_assert_alignment(name, GPU_ALIGN_BYTES, op_name)
            else:
                wrapper.make_comment(
                    f"{wrapper.comment} buffer {name} (op: {op_name}) "
                    "is assumed to be not aligned"
                )

    def codegen_memory_tracking(self, wrapper: PythonWrapperCodegen) -> None:
        """
        Track outputs of fallback operators if config.test_configs.track_memory_lifecycle
        """
        if not config.test_configs.track_memory_lifecycle or V.graph.cpp_wrapper:
            return

        wrapper.write_memory_track_allocation_once()
        name = self.get_name()
        wrapper.writeline(f"track_tensor({name}, '{name}')")

    def get_group_stride(self) -> tuple[list[Sequence[Expr]], list[Expr]]:
        """
        get output sizes and strides, for template_codegen
        """
        _size = self.get_size()
        _stride = self.get_stride()
        # iter_ranges = _size of output tensor, reduce_range = [] because no reduction
        return [_size, []], _stride

    def canonicalize(self) -> tuple[Expr, Sequence[Expr]]:
        """
        Manually get canonicalization of the output index
        """
        # manually generate index formula for conv
        sizevars = V.graph.sizevars
        sizes = self.get_size()
        strides = self.get_stride()
        # Stride hints are only used as sort keys to determine dimension
        # ordering for canonicalization, not for correctness.
        strides = [sizevars.optimization_hint(x) for x in strides]
        # TODO: I can't tell if the symbols here are temporary
        index_vars = [sympy_index_symbol(f"d{i}") for i in range(len(sizes))]
        # reorder index vars according to stride
        index_order = sorted(range(len(strides)), key=strides.__getitem__, reverse=True)
        lookup = {pos: idx for idx, pos in enumerate(index_order)}
        order = [lookup[i] for i in range(len(lookup))]
        index_vars = [index_vars[i] for i in order]
        indexer = self.make_indexer()
        index = indexer(index_vars)

        new_sizes, reindex, _prune = V.graph.sizevars._simplify_loops(
            index_vars, sizes, [index]
        )

        # assign new variables each dimension to deal with numbering mismatches
        # d0, d1, d2 could become d0, d2 -- which won't match d0, d1
        _, add_var = var_builder("c")
        replacement = dict(zip(index_vars, reindex([add_var(x) for x in new_sizes])))

        index = sympy_subs(sympy.expand(index), replacement)
        return index, tuple(new_sizes)

    @cache_on_self_and_args("ExternKernel")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        # NB: It's not necessary to check regular inputs as we automatically
        # have dependencies on them
        maybe_get_symbols = (
            maybe_free_unbacked_symbols if unbacked_only else maybe_free_symbols
        )
        r = InputsKernel.get_free_symbol_uses(self, unbacked_only)
        for arg in self.constant_args:
            r |= maybe_get_symbols(arg)
        for arg in self.kwargs.values():
            r |= maybe_get_symbols(arg)
        return r

    def __str__(self) -> str:
        kernel_name = getattr(self, "python_kernel_name", None)
        lines = [
            f"python_kernel_name={kernel_name!r}",
        ]
        lines += [
            f"{field.name}={getattr(self, field.name)}"
            for field in dataclasses.fields(self)
        ]
        lines.append(f"origin_node={self.origin_node!r}")
        return self.str_helper(lines)

    __repr__ = __str__


@ir_dataclass(frozen=False)
class ExternKernelOut(ExternKernel):
    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        wrapper.generate_extern_kernel_out(self)

    def __init__(
        self,
        layout: Layout,
        inputs: Sequence[IRNode],
        constant_args: Sequence[Any] = (),
        kwargs: dict[str, Any] | None = None,
        output_view: ReinterpretView | None = None,
        python_kernel_name: str | None = None,
        cpp_kernel_name: str | None = None,
        ordered_kwargs_for_cpp_kernel: Sequence[Any] = (),
        op_overload: _OpOverloads | None = None,
    ) -> None:
        unwrapped_inputs = self.unwrap_storage(inputs)
        if not isinstance(unwrapped_inputs, Sequence):
            raise AssertionError(type(unwrapped_inputs))
        super().__init__(
            None,
            layout,
            unwrapped_inputs,
            constant_args,
            kwargs or {},
            None,
            python_kernel_name,
            cpp_kernel_name,
            ordered_kwargs_for_cpp_kernel,
            op_overload,
        )
        self.name = V.graph.register_buffer(self)
        V.graph.register_operation(self)

    def should_allocate(self) -> bool:
        return True


class RandomSeeds(ExternKernelOut):
    def __init__(self, count: int, device: torch.device) -> None:
        limits = torch.iinfo(torch.int64)
        super().__init__(
            layout=FixedLayout(
                device=device,
                dtype=torch.int64,
                size=[count],
            ),
            inputs=[],
            constant_args=[limits.min, limits.max, [count]],
            python_kernel_name="aten.randint.low_out",
            # FIXME: Ideally we should only use at::_ops::randint_low_out::call here,
            # but the signature is different from is at::randint_out. Again,
            # we can simplify the code when only keeping an ABI-compatible version.
            cpp_kernel_name="at::_ops::randint_low_out::call",
            op_overload=aten.randint.low_out,
        )


class ExternKernelAlloc(ExternKernel):
    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        wrapper.generate_extern_kernel_alloc(self)

    def __init__(
        self,
        layout: OutputSpec,
        inputs: Sequence[IRNode],
        constant_args: Sequence[Any] = (),
        kwargs: dict[str, Any] | None = None,
        python_kernel_name: str | None = None,
        cpp_kernel_name: str | None = None,
        ordered_kwargs_for_cpp_kernel: Sequence[Any] = (),
        op_overload: _OpOverloads | None = None,
    ) -> None:
        unwrapped_inputs = self.unwrap_storage(inputs)
        if not all(isinstance(i, IRNode) for i in unwrapped_inputs):
            raise AssertionError(
                "Expected all(isinstance(i, IRNode) for i in unwrapped_inputs)"
            )
        super().__init__(
            None,
            layout,
            cast(Sequence[IRNode], unwrapped_inputs),
            constant_args,
            kwargs or {},
            None,
            python_kernel_name,
            cpp_kernel_name,
            ordered_kwargs_for_cpp_kernel,
            op_overload,
        )
        # We need output buffers for generating kernel arguments in the
        # abi-compatible mode, where we retrieve outputs by pass each individual
        # output through the abi-compatible interface.
        self.outputs: Sequence[Any] = []
        self.name = V.graph.register_buffer(self)
        V.graph.register_operation(self)

    def should_allocate(self) -> bool:
        return False

    def apply_constraint(self) -> None:
        raise NotImplementedError


class MutationOutput(Buffer):
    """
    An output buffer that represents the mutation of a pre-existing buffer
    """

    def __init__(
        self, layout: OutputSpec, mutated_node: IRNode, mutating_node: Operation
    ) -> None:
        super().__init__(name=None, layout=layout)
        mutated_node_name = mutated_node.get_name()
        V.graph.mark_buffer_mutated(mutated_node_name)
        self.mutation_names = [mutated_node_name]
        self.mutating_node: Operation = mutating_node
        self.name = V.graph.register_buffer(self)

    def get_defining_op(self) -> Operation:
        return self.mutating_node

    def get_mutation_names(self) -> Sequence[str]:
        return self.mutation_names

    def should_allocate(self) -> bool:
        return False

    def get_mutation_buffers(self) -> Sequence[IRNode]:
        mutation_names = self.get_mutation_names()
        return [
            buf
            for buf in (V.graph.try_get_buffer(name) for name in mutation_names)
            if buf is not None
        ]


class OrderingBarrier(NopKernel):
    """A no-op that creates a rename chain for scheduling order.

    Takes a source buffer and produces a new buffer name. The scheduler
    sees this as a node with a rename (source -> self), so future readers
    of the source are redirected through this barrier.

    Uses WeakDep(is_fake=True) instead of StarDep via the ``ordering_only``
    flag, avoiding lifetime extension and mark_buffer_mutated side effects.
    No kernel is generated and no allocation occurs.
    """

    ordering_only = True

    def __init__(self, source_node: IRNode) -> None:
        source_node.realize()
        super().__init__(
            name=None,
            layout=NoneLayout(device=source_node.get_device()),
            inputs=[source_node],
        )
        self.mutation_names = [source_node.get_name()]
        self.name = V.graph.register_buffer(self)
        V.graph.register_operation(self)

    def get_mutation_names(self) -> Sequence[str]:
        return self.mutation_names

    def should_allocate(self) -> bool:
        return False


class TMADescriptor(ExternKernel):
    """
    An IR node representing a generic host-side TMA descriptor in the Triton API
    Mostly useful for user-defined Triton kernels relying on host-side TMA;
    but can, in principle, be used for Inductor's Triton templates, too.

    See TMADescriptorExperimental and TMADescriptorStable for the two implementations
    (the old API and the new API)
    """

    # as TMA descriptors are immutable,
    # we can dedup them by the input args
    _CACHE: dict[Any, TMADescriptor] = {}

    @classmethod
    def _create_impl(
        cls, tensor: IRNode, tma_meta: tuple[str, tuple[Any, ...]]
    ) -> TMADescriptor:
        if len(tma_meta) != 2:
            raise AssertionError("Expected len(tma_meta) == 2")
        if tma_meta[0] == "experimental":
            return TMADescriptorExperimental(tensor, *tma_meta[1])
        else:
            if tma_meta[0] != "stable":
                raise AssertionError('Expected tma_meta[0] == "stable"')
            return TMADescriptorStable(tensor, *tma_meta[1])

    @classmethod
    def create(
        cls, tensor: IRNode, tma_meta: tuple[str, tuple[Any, ...]]
    ) -> TMADescriptor:
        key = (id(tensor), tma_meta)
        if key not in cls._CACHE:
            cls._CACHE[key] = cls._create_impl(tensor, tma_meta)
        return cls._CACHE[key]

    def __init__(
        self, tensor: IRNode, inputs: Sequence[Any], constant_args: Sequence[Any]
    ) -> None:
        super().__init__(
            None,
            # link back to the underlying tensor in terms of ownership
            # to avoid getting the underlying tensor deleted *before*
            # the TMADescriptor node can be deleted.
            NonOwningLayout(
                ReinterpretView(
                    data=tensor,
                    layout=tensor.get_layout(),
                )
            ),
            cast(Sequence[Buffer], inputs),
            tuple(constant_args),
            None,
        )

        self.tensor = tensor
        self.name = V.graph.register_buffer(self)
        V.graph.register_operation(self)

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        wrapper.generate_tma_descriptor(self)

    def get_tensor(self) -> IRNode:
        return self.tensor


class TMADescriptorExperimental(TMADescriptor):
    """
    the new host-side TMA Descriptor API:
    (the ones obtained via create_{1d,2d}_tma_descriptor calls).

    See also TMADescriptorStable for the new API.
    """

    def __init__(
        self,
        tensor: IRNode,
        dims: list[int | torch.SymInt],
        block_dims: list[int | torch.SymInt],
        element_size: int | None = None,
    ) -> None:
        if len(dims) not in (1, 2):
            raise AssertionError("Expected len(dims) in (1, 2)")
        if len(dims) != len(block_dims):
            raise AssertionError("Expected len(dims) == len(block_dims)")

        if element_size is None:
            element_size = tensor.get_dtype().itemsize

        self.dims = dims
        self.block_dims = block_dims
        self.element_size = element_size
        self.rank = len(self.dims)

        inputs = [tensor]
        constant_args = [
            *self.dims,
            *self.block_dims,
            self.element_size,
        ]

        super().__init__(
            tensor=tensor,
            inputs=inputs,
            constant_args=constant_args,
        )


class TMADescriptorStable(TMADescriptor):
    """
    the new host-side TMA descriptor API
    (the ones obtained via TensorDescriptor.from_tensor).

    See also TMADescriptorExperimental for the old API.
    """

    def __init__(
        self,
        tensor: IRNode,
        block_shape: list[int | torch.SymInt],
        descriptor_module: str,
        descriptor_class: str,
    ):
        self.block_shape = block_shape
        self.descriptor_module = descriptor_module
        self.descriptor_class = descriptor_class

        super().__init__(
            tensor=tensor,
            inputs=[tensor],
            constant_args=block_shape,
        )


class SubgraphBuffer(ExternKernel):
    def __init__(
        self,
        layout: Layout,
        input_nodes: list[Buffer],
        gm: torch.fx.GraphModule,
        example_inputs: list[Any],
        subgraph_name: str,
        config_patches: dict[str, Any] | None = None,
    ):
        super().__init__(None, layout, input_nodes)
        self.gm = gm
        self.example_inputs = example_inputs
        self.name = V.graph.register_buffer(self)
        V.graph.register_operation(self)

        self.subgraph = V.graph.make_subgraph(self.gm, example_inputs, subgraph_name)

        if not is_node_sequence(self.inputs):
            raise AssertionError("Expected is_node_sequence(self.inputs)")
        sym_inputs = get_symbolic_inputs(self.inputs)

        for sym_inp in sym_inputs:
            self.subgraph.graph_inputs[sym_inp.name] = sym_inp
            self.subgraph.graph_input_names.append(sym_inp.name)

        self.sym_inputs = [sym_var.name for sym_var in sym_inputs]

        import torch._inductor.config as inductor_config

        with V.set_graph_handler(self.subgraph):
            # Base config: don't autotune Triton, but allow other optimizations
            base_patches = {
                "max_autotune": False,
                "max_autotune_gemm": False,
                "max_autotune_gemm_backends": "ATEN",
            }
            # Merge with user config_patches (e.g., coordinate_descent_tuning)
            merged_patches: dict[str, Any] = {**base_patches, **(config_patches or {})}
            with inductor_config.patch(merged_patches):
                self.subgraph.run(*self.example_inputs)

            # Tag all operations in subgraph with config_patches
            # These will be applied during kernel codegen via SIMD scheduling
            if config_patches:
                for op in self.subgraph.operations:
                    op.set_config_patches(config_patches.copy())

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        class CodegenGraph:
            def __init__(self, graph: GraphLowering):
                self.graph = graph
                self.name = graph.name

        if not is_node_sequence(self.inputs):
            raise AssertionError("Expected is_node_sequence(self.inputs)")
        outer_inputs = [t.codegen_reference() for t in self.inputs]

        wrapper.codegen_subgraph_with_flattened_outputs(
            CodegenGraph(self.subgraph),
            [*self.sym_inputs, *outer_inputs],
            [self.name],
        )


class UserDefinedTritonKernel(ExternKernel):
    """
    A user-defined triton kernel (e.g. via @triton.jit).
    """

    def get_kernel_and_metadata(self) -> tuple[Kernel, Any, list[str], list[str]]:
        from triton.runtime.autotuner import Autotuner

        from torch._higher_order_ops.triton_kernel_wrap import (
            get_reset_to_zero_args,
            get_restore_value_args,
            kernel_side_table,
        )

        kernel = kernel_side_table.get_kernel(self.kernel_idx)
        configs = []
        restore_value_args: list[str] = []
        reset_to_zero_args: list[str] = []
        if isinstance(kernel, Autotuner):
            restore_value_args = get_restore_value_args(kernel)
            reset_to_zero_args = get_reset_to_zero_args(kernel)
            configs = kernel.configs
            kernel = kernel.fn

        return kernel, configs, restore_value_args, reset_to_zero_args

    def can_fuse_epilogue(self) -> bool:
        """
        For kernels like

        @triton.jit
        def add_kernel(in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(in_ptr0 + offs, mask=mask)
            y = tl.load(in_ptr1 + offs, mask=mask)
            tl.store(out_ptr + offs, x + y, mask=mask)

        @torch.compile
        def fn(a, b):
            out = torch.empty_like(a)
            grid = (triton.cdiv(a.numel(), 1024),)
            add_kernel[grid](a, b, out, a.numel(), BLOCK_SIZE=1024)
            return out.relu()

        We can potentially fuse the relu epilogue into the add_kernel.
        We do this by pruning the `out` tensor allocation and directly writing the relu-output.
        """

        if not config.epilogue_fusion_user_defined_triton_kernel:
            return False

        if not self.arg_accesses.can_fuse_epilogue:
            return False

        # We achieve fusion by parsing the original src into a python AST,
        # then identify the expr containing the original value written via tl.store().
        # We generate an expr for the value after the epilogue and replace that into the tl.store.
        # So far we only support the simple case where there is a single tl.store in the kernel.
        if len(self.kernel_stores.stores) != 1:
            return False

        # Only fuse if the mutated arg is originally an "empty" tensor.
        # This is because we don't know exactly which element of that tensor is being written to.
        # If the kernel only writes to a subset of the tensor, then we only apply the epilogue to that subset.
        # In these edge cases, our fusion is only correct if the original tensor is empty,
        # where the semantics is that content values are UB, and we can rely on the fact that `epilogue(UB) == UB`.
        if len(self.mutable_args) != 1:
            raise AssertionError("Expected len(self.mutable_args) == 1")
        if not isinstance(self.mutable_args[0], TensorBox):
            return False
        if not isinstance(self.mutable_args[0].data, StorageBox):
            return False
        if not isinstance(self.mutable_args[0].data.data, ComputedBuffer):
            return False
        if not isinstance(self.mutable_args[0].data.data.data, Pointwise):
            return False
        if not all(r == 0 for r in self.mutable_args[0].data.data.data.ranges):
            return False

        return True

    @override
    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        return self._codegen(wrapper, epilogue_fusion=None)

    def codegen_with_epilogue_fusion(
        self, wrapper: PythonWrapperCodegen, epilogue_fusion: tuple[ComputedBuffer, str]
    ) -> None:
        """
        epilogue_fusion: (fused epilogue node, modified kerel src code)
        """
        return self._codegen(wrapper, epilogue_fusion)

    def _codegen(
        self,
        wrapper: PythonWrapperCodegen,
        epilogue_fusion: tuple[ComputedBuffer, str] | None,
    ) -> None:
        """Overrides the parent member.
        See https://github.com/pytorch/pytorch/issues/151692"""

        from torch._inductor.utils import triton_version_uses_attrs_dict

        (
            kernel,
            configs,
            restore_value_args,
            reset_to_zero_args,
        ) = self.get_kernel_and_metadata()

        # For an epilogue containing a cast, the output arg in kwargs must point to the
        # epilogue's output so that the compiled signature uses the correct dtype.
        kernel_kwargs = self.kwargs
        epilogue_out_override: dict[str, Any] = {}
        if epilogue_fusion:
            if len(self.arg_accesses.read_writes.writes) != 1:
                raise AssertionError(
                    f"expected one write, got {len(self.arg_accesses.read_writes.writes)}"
                )
            mutable_arg_name = next(iter(self.arg_accesses.read_writes.writes)).name
            epilogue_computed_buffer, _ = epilogue_fusion
            kernel_kwargs = {**self.kwargs, mutable_arg_name: epilogue_computed_buffer}
            epilogue_out_override = {mutable_arg_name: epilogue_computed_buffer}

        (
            new_name,
            triton_meta,
            inductor_meta,
            extra_launch_args,
        ) = wrapper.define_user_defined_triton_kernel(
            kernel,
            configs,
            kernel_kwargs,
            restore_value_args,
            reset_to_zero_args,
            self.grid,
            epilogue_fusion,
            self.launch_kwargs,
        )
        named_args = {
            k: self.get_kwargs_value(k) for k in self.ordered_kwargs_for_cpp_kernel
        }
        named_args.update(epilogue_out_override)

        arg_names = [p.name for p in kernel.params]  # type: ignore[attr-defined]
        constexprs = [p.num for p in kernel.params if p.is_constexpr]  # type: ignore[attr-defined]
        constexpr_names = OrderedSet(arg_names[i] for i in constexprs)

        args: list[Any] = []
        arg_types: list[Any] = []
        raw_keys_filtered: list[Any] = []
        raw_args_filtered: list[Any] = []
        for name, arg in itertools.chain(
            named_args.items(), zip(itertools.repeat(""), extra_launch_args)
        ):
            if name in constexpr_names and triton_version_uses_attrs_dict():
                # see #160000 - we don't pass in constexpr args to speed up runtime.
                continue
            raw_keys_filtered.append(name)
            raw_args_filtered.append(arg)
            if isinstance(arg, IRNode):
                args.append(arg.codegen_reference())
                arg_types.append(arg.get_dtype())
            elif isinstance(arg, (int, float, bool, Expr)):
                args.append(arg)
                arg_types.append(type(arg))
            elif name in constexpr_names:
                # insert a dummy value for constexpr args of unsupported type
                # constexprs will end up getting baked into the kernel at compile time
                args.append(-1)
                arg_types.append(int)
            elif arg is None:
                """
                Filter out None args.

                see https://github.com/pytorch/pytorch/issues/115344

                Two cases for a None arg:
                1. The arg is already tl.constexpr, so leave it in
                2. The arg is not tl.constexpr so we have to remove it
                """
                if triton_version_uses_attrs_dict():
                    args.append(-1)
                    arg_types.append(int)
                else:
                    raw_keys_filtered.pop()
                    raw_args_filtered.pop()
            else:
                raise NotImplementedError(f"Unsupported arg type: {type(arg)}: {arg}")

        self.codegen_comment(wrapper, new_name)
        wrapper.generate_kernel_call(
            new_name,
            args,
            arg_types=arg_types,
            raw_args=raw_args_filtered,
            raw_keys=raw_keys_filtered,
            triton_meta=triton_meta,
            inductor_meta=inductor_meta,
            triton=True,
            device=self.get_device(),
            original_fxnode_name=self.fx_node.name,
        )

    @cache_on_self_and_args("UserDefinedTritonKernel")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        # add unbacked symbols used in the grid to the ones used
        # in the kwargs (the latter is generated by ExternKernel)
        return super().get_free_symbol_uses(unbacked_only) | get_free_symbols(
            self.grid, unbacked_only
        )

    def get_unbacked_symbol_defs(self) -> OrderedSet[sympy.Symbol]:
        return OrderedSet()

    def __init__(
        self,
        *,
        kernel_idx: int,
        grid: Any,
        tma_descriptor_metadata: dict[str, Any],
        kernel_args: dict[str, Any],
        launch_kwargs: tuple[str, ...],
    ) -> None:
        inputs: list[IRNode] = []
        kwargs: dict[str, IRNode] = {}
        constant_args: list[IRNode] = []

        for k, v in kernel_args.items():
            if isinstance(v, TensorBox):
                t = InputsKernel.unwrap_storage_for_input(self.realize_input(v))
                if k in tma_descriptor_metadata:
                    t = TMADescriptor.create(t, tma_descriptor_metadata[k])
                inputs.append(t)
                kwargs[k] = t
            else:
                constant_args.append(v)
                kwargs[k] = v

        if len(inputs) == 0:
            raise AssertionError("Expected len(inputs) != 0")
        self.device = inputs[0].get_device()

        if not isinstance(inputs, Sequence):
            raise AssertionError(type(inputs))
        super().__init__(
            None,
            NoneLayout(device=self.device),
            inputs,
            tuple(constant_args),
            kwargs,
        )
        self.kernel_idx = kernel_idx
        self.grid = grid
        self.launch_kwargs = launch_kwargs

        kernel, configs, _, _ = self.get_kernel_and_metadata()

        # If we are autotuning, not all arguments will be passed
        if not hasattr(kernel, "arg_names"):
            raise AssertionError('Expected hasattr(kernel, "arg_names")')
        self.ordered_kwargs_for_cpp_kernel = [
            arg for arg in kernel.arg_names if arg in kernel_args
        ]

        from torch._higher_order_ops.triton_kernel_wrap import (
            identify_accessed_tensors,
            identify_triton_stores,
        )

        autotuned_kwargs = configs[0].kwargs if len(configs) > 0 else {}

        import ast

        # pyrefly: ignore [missing-attribute]
        self.kernel_src = kernel.src
        self.kernel_ast = ast.parse(self.kernel_src)
        self.kernel_stores = identify_triton_stores(self.kernel_src)
        self.kernel_args = kernel_args
        # names in `arg_accesses.read_writes` are names of formal arguments in the kernel's prototype
        self.arg_accesses = identify_accessed_tensors(
            kernel,
            {**kernel_args, **autotuned_kwargs},
            tma_descriptor_metadata,
        )

        # Filter to only tensor args: with Triton 3.7+, ordered_arg_names
        # includes scalars, so writes may reference non-tensor args like SymInts.
        self.mutable_args = [
            kernel_args[key.name]
            for key in self.arg_accesses.read_writes.writes
            if isinstance(kernel_args.get(key.name), TensorBox)
        ]

        self.mutation_outputs = [
            MutationOutput(NoneLayout(device=self.device), buf, self)
            for buf in self.mutable_args
        ]
        V.graph.register_operation(self)

    def get_outputs(self) -> list[Buffer]:
        return list(self.mutation_outputs)

    def get_device(self) -> torch.device | None:
        return self.device


class InplaceBernoulliFallback(ExternKernel):
    """
    This needs to be a custom class to handle mutation properly
    """

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        if not all(isinstance(t, IRNode) for t in self.inputs):
            raise AssertionError(
                "Expected all(isinstance(t, IRNode) for t in self.inputs)"
            )
        (x,) = (cast(IRNode, t).codegen_reference() for t in self.inputs)

        if V.graph.cpp_wrapper:
            # Inductor doesn't really support aten Generator, so the Generator kwarg is always NULL here,
            # which needs to be explicitly generated for cpp wrapper
            wrapper.writeline(
                f"{self.get_kernel_name()}({x}, {', '.join(map(repr, self.constant_args))}, NULL){wrapper.ending}"
            )
        else:
            wrapper.writeline(
                f"{self.get_kernel_name()}({x}, {', '.join(map(repr, self.constant_args))}){wrapper.ending}"
            )

    def should_allocate(self) -> bool:
        return False

    def get_mutation_names(self) -> Sequence[str]:
        return [self.input_name(0)]

    def get_unbacked_symbol_defs(self) -> OrderedSet[sympy.Symbol]:
        return OrderedSet()

    def __init__(
        self, op_overload: _OpOverloads, x: IRNode, *constant_args: Any
    ) -> None:
        super().__init__(
            None,
            NoneLayout(device=x.get_device()),
            self.unwrap_storage([x]),
            constant_args,
            op_overload=op_overload,
        )
        V.graph.mark_buffer_mutated(x.get_name())
        self.name = V.graph.register_buffer(self)
        V.graph.register_operation(self)


# Used to deal with torch.complex types
class InplaceCopyFallback(ExternKernel):
    """
    This needs to be a custom class to handle mutation properly
    """

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        (dst, src, non_blocking) = self.codegen_args()
        with wrapper.profiled_kernel_scope("aoti_torch_copy_", self):
            wrapper.codegen_device_copy(src, dst, non_blocking)

    def should_allocate(self) -> bool:
        return False

    def get_mutation_names(self) -> Sequence[str]:
        return [self.input_name(0)]

    def get_unbacked_symbol_defs(self) -> OrderedSet[sympy.Symbol]:
        return OrderedSet()

    def __init__(
        self,
        layout: OutputSpec,
        inputs: Sequence[IRNode],
        constant_args: Sequence[Any],
    ) -> None:
        super().__init__(
            None,
            layout,
            inputs,
            constant_args,
            python_kernel_name="aten.copy_",
            cpp_kernel_name="aoti_torch_copy_",
        )
        V.graph.mark_buffer_mutated(inputs[0].get_name())
        self.name = V.graph.register_buffer(self)
        V.graph.register_operation(self)

    @classmethod
    def create(
        cls, dst: IRNode, src: IRNode, non_blocking: bool = False
    ) -> InplaceCopyFallback:
        inputs = [cls.realize_input(t) for t in [dst, src]]
        constant_args = (non_blocking,)
        result = InplaceCopyFallback(
            NoneLayout(device=dst.get_device()),
            inputs,
            constant_args,
        )
        return result


class MutatingFirstArgExternKernel(ExternKernel):
    """
    This needs to be a custom class to handle mutation properly
    """

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        if not is_node_sequence(self.inputs):
            raise AssertionError("Expected is_node_sequence(self.inputs)")
        argrefs = [
            *(t.codegen_reference() for t in self.inputs),
            *map(repr, self.constant_args),
        ]
        wrapper.writeline(
            f"{self.get_kernel_name()}({', '.join(argrefs)}){wrapper.ending}"
        )

    def should_allocate(self) -> bool:
        return False

    def get_mutation_names(self) -> Sequence[str]:
        return [self.input_name(0)]

    def get_unbacked_symbol_defs(self) -> OrderedSet[sympy.Symbol]:
        return OrderedSet()

    def has_side_effects(self) -> bool:
        return True


class ResizeStorageBytes(MutatingFirstArgExternKernel):
    def __init__(self, variable: IRNode, new_size: int) -> None:
        if not isinstance(new_size, int):
            raise AssertionError("TODO: dynamic shapes")
        super().__init__(
            None,
            NoneLayout(device=variable.get_device()),
            self.unwrap_storage([variable]),
            constant_args=(new_size,),
        )
        V.graph.mark_buffer_mutated(variable.get_name())
        self.name = V.graph.register_buffer(self)
        V.graph.register_operation(self)
        self.python_kernel_name = "inductor_ops.resize_storage_bytes_"
        self.cpp_kernel_name = "torch::inductor::resize_storage_bytes_"
        if not isinstance(variable, (BaseView, StorageBox, TensorBox)):
            raise AssertionError(type(variable))
        V.graph.never_reuse_buffers.add(variable.data.get_name())


class SetSourceTensorKernel(ExternKernelAlloc):
    def __init__(self, self_tensor: IRNode, storage_tensor: IRNode) -> None:
        storage_tensor = self.realize_input(storage_tensor)
        storage_tensor.freeze_layout()
        super().__init__(
            storage_tensor.get_layout(),
            [self_tensor, storage_tensor],
            python_kernel_name="torch.ops.aten.set_.source_Tensor",
            op_overload=torch.ops.aten.set_.source_Tensor,
        )
        if not isinstance(self_tensor, (BaseView, StorageBox, TensorBox)):
            raise AssertionError(type(self_tensor))
        V.graph.never_reuse_buffers.add(self_tensor.data.get_name())
        V.graph.never_reuse_buffers.add(storage_tensor.get_name())
        V.graph.never_reuse_buffers.add(self.get_name())
        device = storage_tensor.get_device()
        self.mutation_outputs = [
            MutationOutput(NoneLayout(device=device), self_tensor, self),
            MutationOutput(NoneLayout(device=device), storage_tensor, self),
        ]

    def get_inputs_that_alias_output(self) -> Sequence[str]:
        return [self.input_name(0), self.input_name(1)]


class ShallowCopyDataKernel(ExternKernelAlloc):
    def __init__(self, self_tensor: IRNode, storage_tensor: IRNode) -> None:
        storage_tensor = self.realize_input(storage_tensor)
        storage_tensor.freeze_layout()
        super().__init__(
            storage_tensor.get_layout(),
            [self_tensor, storage_tensor],
            python_kernel_name="torch.ops.aten.shallow_copy_data_",
            op_overload=torch.ops.aten.set_.source_Tensor,
        )
        if not isinstance(self_tensor, (BaseView, StorageBox, TensorBox)):
            raise AssertionError(type(self_tensor))
        V.graph.never_reuse_buffers.add(self_tensor.data.get_name())
        V.graph.never_reuse_buffers.add(storage_tensor.get_name())
        V.graph.never_reuse_buffers.add(self.get_name())
        device = storage_tensor.get_device()
        self.mutation_outputs = [
            MutationOutput(NoneLayout(device=device), self_tensor, self),
            MutationOutput(NoneLayout(device=device), storage_tensor, self),
        ]

    def get_inputs_that_alias_output(self) -> Sequence[str]:
        return [self.input_name(0), self.input_name(1)]


class ScatterFallback(ExternKernel):
    """
    This needs to be a custom class to handle mutation properly.
    This class handles both aten.scatter_ and aten.scatter_reduce_.
    It also handle the case `src` being a scalar properly.
    """

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        wrapper.generate_scatter_fallback(self)

    def should_allocate(self) -> bool:
        return False

    def get_mutation_names(self) -> list[str]:
        inp = self.inputs[0]
        if not isinstance(inp, IRNode):
            raise AssertionError("Expected isinstance(inp, IRNode)")
        return [inp.get_name()]

    def get_unbacked_symbol_defs(self) -> OrderedSet[sympy.Symbol]:
        return OrderedSet()

    def __init__(
        self,
        op_overload: _OpOverloads,
        x: IRNode,
        dim: int,
        index: IRNode,
        src: IRNode,
        *,
        reduce: str | None = None,
        include_self: bool = True,
    ) -> None:
        self.src_is_tensor = isinstance(src, TensorBox)

        constant_args: tuple[Any, ...]
        if self.src_is_tensor:
            tensors = [self.realize_input(t) for t in [x, index, src]]
            constant_args = (dim,)
        else:
            tensors = [self.realize_input(t) for t in [x, index]]
            constant_args = (dim, src)

        super().__init__(
            None,
            NoneLayout(device=x.get_device()),
            self.unwrap_storage(tensors),
            constant_args,
            {"reduce": reduce, "include_self": include_self},
            python_kernel_name=str(op_overload),
            ordered_kwargs_for_cpp_kernel=["reduce", "include_self"],
            op_overload=op_overload,
        )
        V.graph.mark_buffer_mutated(x.get_name())
        self.name = V.graph.register_buffer(self)
        V.graph.register_operation(self)


class IndexPutFallback(ExternKernel):
    """
    This needs to be a custom class to handle mutation and indices properly
    """

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        wrapper.generate_index_put_fallback(self)

    def should_allocate(self) -> bool:
        return False

    def get_mutation_names(self) -> Sequence[str]:
        return [self.input_name(0)]

    def get_unbacked_symbol_defs(self) -> OrderedSet[sympy.Symbol]:
        return OrderedSet()

    def __init__(
        self,
        op_overload: torch._ops.OpOverload,
        x: IRNode,
        indices: list[Any],
        values: Sequence[Any],
        accumulate: Any,
    ) -> None:
        self.indices = indices
        valid_indices = [i for i in indices if i is not None]
        # pyrefly: ignore [bad-argument-type]
        tensors = [self.realize_input(x) for x in [x, values, *valid_indices]]
        cpp_kernel_name = "aoti_torch_index_put_out"
        super().__init__(
            None,
            NoneLayout(device=x.get_device()),
            self.unwrap_storage(tensors),
            (accumulate,),
            python_kernel_name="aten.index_put_",
            cpp_kernel_name=cpp_kernel_name,
            op_overload=op_overload,
        )
        V.graph.mark_buffer_mutated(self.input_name(0))
        self.name = V.graph.register_buffer(self)
        V.graph.register_operation(self)


class DeviceCopy(ExternKernelOut):
    @classmethod
    def create(cls, x: IRNode, device: torch.device, non_blocking: bool) -> IRNode:
        x_device = x.get_device()
        if x_device is None:
            raise AssertionError("Expected x_device is not None")
        if (
            not x.is_extern()
            # Can not apply this optimization if x has been mutated
            and try_get_name(x) not in V.graph.mutated_buffers
            and all(r in V.graph.constants for r in x.get_read_names())
            and not config.aot_inductor.use_runtime_constant_folding
        ):
            if V.graph.cpp_wrapper:
                # Even if x is promoted to be a device constant, we still need to
                # register device info to construct the correct CppWrapper class later.
                # Nothing runs on x_device, so cudagraph checks ignore it.
                V.graph.add_device_info(device)
                V.graph.add_device_info(x_device, runs_work=False)
            return x.constant_to_device(device)

        V.graph.add_device_info(device)
        V.graph.add_device_info(x_device)
        developer_warning("DeviceCopy in input program")
        constant_args = (non_blocking,)
        # Device Copy should keep the same layout as input
        x = ExternKernel.require_contiguous(x)
        stride = None
        if x.get_size():
            # x.get_stride() may be unimplemented if x's size is empty
            stride = x.get_stride()
        is_destination_pinned = (
            is_gpu(x_device.type) and device.type == "cpu" and non_blocking
        )
        is_source_pinned = (
            x_device.type == "cpu" and is_gpu(device.type) and non_blocking
        )
        if is_source_pinned and is_storage_and_layout(x):
            x.get_layout().is_pinned = True
        return DeviceCopy(
            FixedLayout(
                device,
                x.get_dtype(),
                x.get_size(),
                stride,
                is_pinned=is_destination_pinned,
            ),
            [cls.realize_input(x)],
            constant_args,
        )

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        args = self.codegen_args()
        if len(args) != 2:
            raise AssertionError("Expected len(args) == 2")
        # copy_(Tensor(a!) self, Tensor src, bool non_blocking): the
        # destination is this node's own output, not one of its inputs, so
        # deriving the metadata from inputs would record src in self's place
        # and drop the destination entirely.
        destination = self.output_view or self
        profiling_args = wrapper.make_profiling_args(
            [destination, self.inputs[0], None]
        )
        with wrapper.profiled_kernel_scope("aoti_torch_copy_", self, profiling_args):
            if self.output_view:
                wrapper.codegen_device_copy(
                    args[0], self.output_view.codegen_reference(), args[1]
                )
            else:
                wrapper.codegen_device_copy(args[0], self.codegen_reference(), args[1])
        if isinstance(self.layout, Layout) and self.layout.is_pinned:
            wrapper.sync_d2h_copy(self.get_name())


class DynamicSelectStorageOffset(ExternKernel):
    """
    The result of computing a dynamic selection index is determined as follows: when the index in the
    select operation is unbacked, the actual index calculation is ambiguous for negative indices
    (index + size) versus non-negative indices (just index). To resolve this, we allocate an unbacked
    SymInt to represent the storage offset and decompose the select operation into a call to as_strided,
    computing the storage offset at runtime with this node.
    """

    def get_reads(self) -> OrderedSet[Dep]:
        return OrderedSet()

    def should_allocate(self) -> bool:
        return False

    def __init__(
        self,
        unbacked_offset_symbol: sympy.Symbol,
        index: sympy.Symbol,
        base_offset: sympy.Symbol | int,
        base_dim_stride: sympy.Symbol | int,
        size: sympy.Symbol | int,
        clamp: bool,
    ) -> None:
        super().__init__(None, NoneLayout(device=torch.device("cpu")), [])
        # This node codegen the following:
        # unbacked_offset_symbol = base_offset + base_dim_stride * (index if index >=0 else index + size)
        self.unbacked_offset_symbol = unbacked_offset_symbol
        self.index = index
        self.base_offset = base_offset
        self.base_dim_stride = base_dim_stride
        self.size = size
        self.clamp = clamp

    def get_unbacked_symbol_defs(self) -> OrderedSet[sympy.Symbol]:
        return OrderedSet([self.unbacked_offset_symbol])

    @cache_on_self_and_args("DynamicSelectStorageOffset")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        return (
            get_free_symbols(self.index, unbacked_only)
            .union(get_free_symbols(self.size, unbacked_only))
            .union(get_free_symbols(self.base_offset, unbacked_only))
            .union(get_free_symbols(self.base_dim_stride, unbacked_only))
        )

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        wrapper.codegen_dynamic_select_index(self, clamp=self.clamp)


class DynamicSliceSize(ExternKernel):
    """
    Computes the output size of a slice call, handling the correct semantics in codegen.
    We do this for flexible handling for unbacked indices (to not data-dependent error).

    Slicing has 4 semantics for indices, i.e. x[start:] could be:
    1) start < -x.size(0)            -> x[0:]                    # negative out-of-bounds
    2) start in [-x.size(0), 0)      -> x[x.size(0) + start:]    # negative slicing
    3) start in [0, x.size(0))       -> x[start:]                # standard slicing
    4) start >= x.size(0)            -> empty slice              # positive out-of-bounds

    If the appropriate semantics are known beforehand, the output size is computed based on
    the start & end indices. If not (with unbacked indices), a new unbacked symbol is created
    to represent the output size, and codegen handles computing the correct case.
    """

    def get_reads(self) -> OrderedSet[Dep]:
        return OrderedSet()

    def should_allocate(self) -> bool:
        return False

    def __init__(
        self,
        unbacked_size_symbol: sympy.Symbol,
        start: sympy.Symbol | int,
        end: sympy.Symbol | int,
        step: sympy.Symbol | int,
        size: sympy.Symbol | int,
    ):
        super().__init__(None, NoneLayout(device=torch.device("cpu")), [])
        # This node codegen
        self.unbacked_size_symbol = unbacked_size_symbol
        self.start = start
        self.end = end
        self.step = step
        self.size = size

    def get_unbacked_symbol_defs(self) -> OrderedSet[sympy.Symbol]:
        return OrderedSet([self.unbacked_size_symbol])

    @cache_on_self_and_args("DynamicSliceSize")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        return (
            get_free_symbols(self.start, unbacked_only)
            .union(get_free_symbols(self.end, unbacked_only))
            .union(get_free_symbols(self.size, unbacked_only))
            .union(get_free_symbols(self.step, unbacked_only))
        )

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        wrapper.codegen_dynamic_slice_size(self)


class DynamicScalar(ExternKernel):
    """
    The result of a call to aten._local_scalar_dense.
    """

    def get_reads(self) -> OrderedSet[Dep]:
        return OrderedSet()

    def should_allocate(self) -> bool:
        return False

    def __init__(
        self, sym: sympy.Symbol, keypath: pytree.KeyPath, data: IRNode
    ) -> None:
        data.realize()
        super().__init__(
            None, NoneLayout(device=torch.device("cpu")), self.unwrap_storage([data])
        )
        self.sym = sym
        self.keypath = keypath

    def get_unbacked_symbol_defs(self) -> OrderedSet[sympy.Symbol]:
        return OrderedSet([self.sym])

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        wrapper.codegen_dynamic_scalar(self)


class AssertScalar(ExternKernel):
    """
    The result of a call to aten._assert_scalar
    """

    def get_reads(self) -> OrderedSet[Dep]:
        return OrderedSet()

    def should_allocate(self) -> bool:
        return False

    def __init__(self, scalar: SympyBoolean, msg: str) -> None:
        super().__init__(
            # Buffer(name, layotu)
            None,
            NoneLayout(device=torch.device("cpu")),
            # InputsKernel(inputs)
            [],
        )
        self.scalar = scalar
        self.msg = msg

    def has_side_effects(self) -> bool:
        return True

    @cache_on_self_and_args("AssertScalar")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        return get_free_symbols(self.scalar, unbacked_only)

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        if not config.scalar_asserts:
            return
        if config.unsafe_skip_scalar_range_asserts and is_range_bound(self.scalar):
            return
        # NB: It is EXTREMELY important not to simplify the scalar under assertion here,
        # because simplify is done with respect to runtime asserts.  So if you have
        # "u0 == 0" in the runtime asserts, if you subsequently try to
        # simplify(u0 == 0), you will get True (because we've already runtime assert'ed
        # that it's true).  But we're code generating the actual runtime assert here!!
        symbol = next(iter(self.get_free_symbol_uses(unbacked_only=False)), None)
        wrapper.codegen_scalar_assert(self.scalar, self.msg, self.get_name(), symbol)


@ir_dataclass(frozen=False)
class ExternKernelNode:
    name: str
    node: export_schema.Node


# The _quantized ops with a hand-written C shim (see shim.h). Other _quantized
# ops, e.g. wrapped_quantized_linear left undecomposed in lite mode, use the
# proxy executor.
_QUANTIZED_OPS_WITH_C_SHIM = OrderedSet(
    [
        "_quantized._wrapped_linear_prepack.default",
        "_quantized._wrapped_quantized_linear_prepacked.default",
        "_quantized.wrapped_fbgemm_linear_fp16_weight.default",
        "_quantized.wrapped_fbgemm_pack_gemm_matrix_fp16.default",
    ]
)


class FallbackKernel(ExternKernelAlloc):
    """
    A class that represents a fallback kernel for handling operators that are not
    directly support by inductor. It currently supports functional ops, view ops,
    inplace aten ops, and mutating ops that are auto-functionalizable.
    """

    def __init__(
        self,
        layout: OutputSpec,
        kernel: _OpOverloads,
        tensor_args: Sequence[IRNode],
        nontensor_args: Sequence[Any],
        unflatten_args: Callable[..., Any],
        kwargs: dict[str, Any] | None = None,
        *,
        unbacked_bindings: dict[sympy.Symbol, pytree.KeyPath] | None = None,
    ) -> None:
        super().__init__(
            layout,
            tuple(tensor_args),
            tuple(nontensor_args),
            op_overload=kernel,
        )

        self.use_runtime_dispatch = False
        self.unbacked_bindings = unbacked_bindings or {}

        if not isinstance(
            kernel, (torch._ops.OpOverload, torch._ops.HigherOrderOperator)
        ):
            raise AssertionError(
                f"Fails to create FallbackKernel for {kernel}: {type(kernel)} not supported"
            )
        self.op_overload = kernel
        self.unflatten_args = unflatten_args
        self.kwargs = {} if kwargs is None else kwargs
        if self.python_kernel_name is None:
            raise AssertionError("Expected self.python_kernel_name is not None")
        V.graph.warn_fallback(self.python_kernel_name)

        # args that are aliased
        self.alias_names: list[str] = []

        if isinstance(self.op_overload, torch._ops.HigherOrderOperator):
            # We assume here that HOPs with FallbackKernel are functional.
            # This may not always be true! HOPs must individually opt-in to
            # FallbackKernel, so please check this if you opt-in.
            return

        if "_c10d_functional" in self.op_overload.name():
            # _c10d_functional kernels are lowered into _CollectiveKernel which
            # derives from FallbackKernel for the cpp codegen. The kernels
            # don't pass the can_auto_functionalize check, but their mutation
            # is handled properly by _CollectiveKernel.
            return

        schema = self.op_overload._schema

        # NOTE: [FallbackKernel supported operators]
        # We only support three types of operators:
        # - functional ops
        # - view ops
        # - inplace aten ops
        # - mutating ops that are auto-functionalizable. That is,
        # the operator may mutate any number of inputs, but its outputs
        # may not alias any of the inputs.
        #
        # The unsupported cases usually do not show up here (because
        # AOTAutograd functionalized them away); the only way for an in-place
        # op to show up here is if a lowering or pass introduced it.
        if torch._library.utils.mutates_and_returns_first_arg(self.op_overload):
            # The returned tensor aliases arg0; it is not a rename of it.
            # Track the write separately via a MutationOutput.
            arg = tensor_args[0]
            mutation_output = MutationOutput(
                NoneLayout(device=arg.get_device()), arg, self
            )
            self.mutation_outputs.append(mutation_output)
            # Include the sibling mutation version so compute_dependencies merges
            # its reader list with those of arg0 and the returned alias.
            self.alias_names.extend((arg.get_name(), mutation_output.get_name()))
            return

        def has_functionalize_impl(op: torch._ops.OpOverload) -> bool:
            return torch._C._dispatch_has_kernel_for_dispatch_key(
                op.name(), torch._C.DispatchKey.Functionalize
            ) or (
                hasattr(op, "py_kernels")
                and torch._C.DispatchKey.Functionalize in op.py_kernels
            )

        if (
            schema.is_mutable
            and not can_auto_functionalize(self.op_overload)
            and not has_functionalize_impl(self.op_overload)
        ):
            raise NotImplementedError(
                f"NYI: Can't generate FallbackKernel for {self.op_overload}"
            )

        args, kwargs = self.unflatten_args(self.inputs, self.constant_args)

        def handle_aliasing_and_mutation(info: torch._C.Argument, arg: Any) -> None:
            # Assertions to make sure we didn't mismatch args
            if isinstance(info.type, torch.ListType):
                if not isinstance(arg, (list, tuple)):
                    raise AssertionError(type(arg))
            if library_utils.is_tensor_like_type(info.type):
                # PyTorch also accepts None and scalar types for args marked as "Tensor".
                # We're not going to check all of them here.
                if isinstance(arg, (tuple, list)):
                    raise AssertionError("Expected not isinstance(arg, (tuple, list))")

            if arg is None:
                return
            if info.alias_info is None:
                return

            def add_alias(t: IRNode) -> None:
                self.alias_names.append(t.get_name())
                if info.alias_info is None:
                    raise AssertionError("Expected info.alias_info is not None")
                if info.alias_info.is_write:
                    self.mutation_outputs.append(
                        MutationOutput(NoneLayout(device=t.get_device()), t, self)
                    )

            def add_alias_if_graph_buffer(t: Any) -> None:
                if t is None:
                    return
                if isinstance(t, (Number, Expr, *SymTypes)):
                    # The dispatcher accepts Python scalars for some Tensor
                    # schema arguments by boxing them into temporary scalar tensors.
                    # Those temporaries cannot alias or mutate graph buffers.
                    return
                if not isinstance(t, IRNode):
                    raise AssertionError(type(t))
                add_alias(t)

            if library_utils.is_tensorlist_like_type(info.type):
                if arg is not None:
                    for optional_tensor_arg in arg:
                        add_alias_if_graph_buffer(optional_tensor_arg)
            else:
                if not library_utils.is_tensor_like_type(info.type):
                    raise AssertionError(
                        "Expected library_utils.is_tensor_like_type(info.type)"
                    )

                add_alias_if_graph_buffer(arg)

        for info, arg in torch._library.utils.zip_schema(schema, args, kwargs):
            handle_aliasing_and_mutation(info, arg)

    def get_read_writes(self) -> dependencies.ReadWrites:
        read_writes = super().get_read_writes()

        if self.op_overload is torch._prims.rng_prims.graphsafe_run_with_rng_state:
            for arg in self.constant_args:
                if isinstance(arg, GeneratorState):
                    read_writes = read_writes.with_read(
                        dependencies.StarDep(arg.get_name())
                    )

        return read_writes

    def codegen_unbacked_symbol_defs(self, wrapper: PythonWrapperCodegen) -> None:
        return wrapper.codegen_unbacked_symbol_defs_for_outputs(
            self.get_name(),
            self.codegen_outputs(),
            getattr(self, "unbacked_bindings", None),
        )

    def codegen_outputs(self) -> Sequence[Any]:
        if self.outputs or isinstance(self.layout, MultiOutputLayout):
            return self.outputs
        if isinstance(self.layout, Layout):
            return [self]
        return self.mutation_outputs

    def get_unbacked_symbol_defs(self) -> OrderedSet[sympy.Symbol]:
        if unbacked_bindings := getattr(self, "unbacked_bindings", None):
            resolved = resolve_unbacked_bindings(
                V.graph.sizevars.shape_env, unbacked_bindings
            )
            if resolved is None:
                raise AssertionError("Expected resolved is not None")
            return OrderedSet(resolved.keys())
        else:
            return OrderedSet()

    def codegen_args(self) -> list[str]:
        @dataclasses.dataclass
        class Shim:
            ref: Any

            def __repr__(self) -> str:
                return self.ref

        if not is_node_sequence(self.inputs):
            raise AssertionError("Expected is_node_sequence(self.inputs)")
        tensor_args = [Shim(x.codegen_reference()) for x in self.inputs]
        args, kwargs = self.unflatten_args(tensor_args, self.constant_args)
        if V.graph.cpp_wrapper and isinstance(self.op_overload, torch._ops.OpOverload):
            args = self.fill_non_provided_args(args, kwargs)
            args = [
                V.graph.wrapper_code.val_to_arg_str(x, param.real_type)
                for param, x in zip(self.op_overload._schema.arguments, args)
            ]
        else:
            args = [V.graph.wrapper_code.val_to_arg_str(x) for x in args]

        # let self.codegen_kwargs handle kwargs
        self.kwargs.update(kwargs)
        return args

    @staticmethod
    def find_device(
        tensor_args: Sequence[IRNode] | None, example_output: Sequence[Any]
    ) -> Any:
        non_torch_bind_tensor_args = (
            [t for t in tensor_args if not isinstance(t, TorchBindObject)]
            if tensor_args
            else None
        )
        if non_torch_bind_tensor_args:
            if not tensor_args:
                raise AssertionError("Expected tensor_args")
            devices = [arg.get_device() for arg in tensor_args if arg.get_device()]
            return devices[0]
        if isinstance(example_output, torch.Tensor):
            return example_output.device
        if isinstance(
            example_output, (torch._C.ScriptObject, FakeScriptObject)
        ) or is_custom_class_obj(example_output):
            return torch.device("cpu")
        if isinstance(example_output, dict):
            # generate_output builds a MultiOutput per value, so the values carry
            # the devices; the keys never do.
            example_output = list(example_output.values())
        if isinstance(example_output, (list, tuple)):
            device_set = OrderedSet(
                # pyrefly: ignore [bad-argument-type]
                FallbackKernel.find_device(None, x)
                for x in example_output
            )
            # Remove None
            devices = [device for device in device_set if device]
            if len(devices) == 1:
                return devices[0]
            if not devices:
                return None
            for device in devices:
                if not isinstance(device, torch.device):
                    raise AssertionError("Expected isinstance(device, torch.device)")
                if is_gpu(device.type):
                    return device
            return devices[0]
        return None

    def has_side_effects(self) -> bool:
        from torch._library.utils import is_impure

        # An empty copy_ drops its source, but cross-device fill still checks overflow.
        if self.op_overload is aten.fill.Tensor and self.is_zero_elements():
            return True

        # Note: We don't pass args/kwargs here because they're IRNodes, not actual values
        # The check is done on the op_overload itself
        return is_impure(self.op_overload)  # pyrefly: ignore[bad-argument-type]

    def get_inputs_that_alias_output(self) -> Sequence[str]:
        if not isinstance(
            self.op_overload, (torch._ops.OpOverload, torch._ops.HigherOrderOperator)
        ):
            raise AssertionError(
                f"Fails to create FallbackKernel for {self.op_overload}: "
                f"{type(self.op_overload)} not supported"
            )

        # See [Note: FallbackKernel supported operators]: for a mutating
        # op that is auto-functionalizable, its outputs does NOT
        # alias any of the inputs.
        if (
            not isinstance(self.op_overload, torch._ops.HigherOrderOperator)
            and "_c10d_functional" not in self.op_overload.name()
            and self.op_overload._schema.is_mutable
            and can_auto_functionalize(self.op_overload)
        ):
            return []
        else:
            return self.alias_names

    def export_extern_kernel_node(self):  # type: ignore[no-untyped-def]
        """
        ProxyExecutor Design Note
        We export the ExternFallbackNodes (for custom ops) into a serialized file
        and run it with a host side proxy executor to address the ABI problem
        This is currently only implemented for fbcode. Eventually, we will also make this work for OSS.
        Detailed design doc can be found at
        https://docs.google.com/document/d/1wC4DOZFaYym2t1Esz0X5yxlLI3RDnSiyRbUus3bkJ64/edit?usp=sharing
        """
        log.debug(
            "Extern kernel node added for node %s with target %s.",
            self.get_name(),
            self.op_overload,
        )

        if not isinstance(self, FallbackKernel):
            raise AssertionError(type(self))
        args, kwargs = self.unflatten_args(self.inputs, self.constant_args)
        args = self.fill_non_provided_args(args, kwargs)
        ordered_kwargs = [
            self.get_kwargs_value(key, **kwargs)
            for key in self.ordered_kwargs_for_cpp_kernel
        ]
        target = self.op_overload

        if not V.graph.aot_mode:
            # No need to serialize in the cpp wrapper JIT mode
            return [*args, *ordered_kwargs]

        serializer = GraphModuleSerializer(None, [])  # type: ignore[arg-type]
        named_arguments = serializer.serialize_inputs(target, args, kwargs)

        # serialize_outputs
        def handle_single_output(
            return_type: torch.TensorType | torch.ListType | torch.JitType,
            output: IRNode | Sequence[IRNode],
        ) -> export_schema.Argument:
            if isinstance(return_type, (torch.TensorType, torch.NoneType)):
                # For single Tensor or None
                out = output
                if isinstance(output, (list, tuple)):
                    if len(output) != 1:
                        raise AssertionError("Expected len(output) == 1")
                    out = output[0]
                if isinstance(return_type, torch.TensorType):
                    if not isinstance(out, IRNode):
                        raise AssertionError("Expected isinstance(out, IRNode)")
                    return export_schema.Argument.create(
                        as_tensor=export_schema.TensorArgument(name=out.get_name())
                    )
                else:  # NoneType
                    if out is not None:
                        raise AssertionError("Expected out is None")
                    return export_schema.Argument.create(as_none=True)
            elif isinstance(return_type, torch.ListType) and isinstance(
                return_type.getElementType(), torch.TensorType
            ):
                if not isinstance(output, Sequence):
                    raise AssertionError(type(output))
                # For single TensorList
                return export_schema.Argument.create(
                    as_tensors=[
                        export_schema.TensorArgument(name=out.get_name())
                        for out in output
                    ]
                )
            elif isinstance(return_type, torch.OptionalType) and isinstance(
                return_type.getElementType(), torch.TensorType
            ):
                # For OptionalTensor
                if output is None:
                    return export_schema.Argument.create(
                        as_optional_tensor=export_schema.OptionalTensorArgument.create(
                            as_none=True
                        )
                    )
                else:
                    if not isinstance(output, IRNode):
                        raise AssertionError("Expected isinstance(output, IRNode)")
                    return export_schema.Argument.create(
                        as_optional_tensor=export_schema.OptionalTensorArgument.create(
                            as_tensor=export_schema.TensorArgument(
                                name=output.get_name()
                            )
                        )
                    )
            elif isinstance(return_type, torch.IntType):
                return export_schema.Argument.create(as_int=output)
            else:
                # Name the op: the bare message gives no way to tell which
                # extern kernel has the unsupported return. `target` is the op
                # whose schema produced `return_type`.
                raise RuntimeError(
                    f"Unsupported return type {type(return_type)} for "
                    f"target={target} schema={getattr(target, '_schema', None)}"
                )

        if isinstance(target, torch._higher_order_ops.torchbind.CallTorchBind):
            returns = target.schema(args[0], args[1]).returns
        else:
            returns = target._schema.returns  # type: ignore[union-attr]
        if len(returns) == 1:
            # NOTE: [special handling of all_reduce_coalesced_'s return value]
            # all_reduce_coalesced_ return a list of tensors via self.mutation_outputs
            outputs = self.codegen_outputs()
            return_type = returns[0].real_type
            output_arguments = [handle_single_output(return_type, outputs)]
        else:
            # For tuple returns, e.g "-> (Tensor, Tensor)" or "-> (Tensor, Tensor[])"
            # Not generating output args for self.mutation_outputs
            output_arguments = [
                handle_single_output(
                    return_schema.real_type,  # type: ignore[attr-defined]
                    output,
                )
                for return_schema, output in zip(returns, self.outputs)
            ]

        if self.op_overload is None:
            raise AssertionError("Expected self.op_overload is not None")
        metadata = {}
        if (
            isinstance(self.op_overload, torch._ops.OpOverload)
            and custom_ops._maybe_get_opdef(self.op_overload) is not None
        ):
            metadata["torch_library_custom_op"] = "1"

        node = ExternKernelNode(
            name=self.get_name(),
            node=export_schema.Node(
                target=self.op_overload.name(),
                inputs=named_arguments,
                outputs=output_arguments,
                metadata=metadata,
            ),
        )

        V.extern_kernel_nodes.append(node)

        return [*args, *ordered_kwargs]

    @override
    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        """Overrides the parent member.
        See https://github.com/pytorch/pytorch/issues/151692"""
        kernel = self.op_overload
        if kernel is None:
            raise AssertionError("Expected kernel is not None")
        if kernel.namespace in ("aten", "_quantized"):
            if not isinstance(kernel, torch._ops.OpOverload):
                raise AssertionError(type(kernel))
        if V.graph.cpp_wrapper:
            device = self.get_device()
            self.use_runtime_dispatch = self._uses_aot_proxy_executor(kernel, device)
            if self.use_runtime_dispatch and kernel.namespace == "aten":
                from torchgen.aoti.fallback_ops import inductor_fallback_ops

                if get_aten_c_shim_ops(device) is inductor_fallback_ops:
                    # C shim v2 is torchgen-ed, which should cover all aten ops.
                    # If you do hit a missed op, please update fallback_ops.py.
                    log.warning(
                        "%s is missing a c-shim implementation, using proxy executor as fallback",
                        kernel,
                    )

        # Scalars the C-shim's double ABI cannot represent must use the proxy executor
        # instead; see _cshim_scalar_abi_forces_proxy.
        if (
            V.graph.cpp_wrapper
            and isinstance(kernel, torch._ops.OpOverload)
            and not self.use_runtime_dispatch
        ):
            # Using unflatten_args is a bit of a hack, but all the scalar arguments we
            # care about are in self.constant_args, and calling unflatten_args puts them
            # in the correct order without triggering codegen.
            args, kwargs = self.unflatten_args(self.inputs, self.constant_args)
            self.use_runtime_dispatch = self._cshim_scalar_abi_forces_proxy(
                kernel, args, kwargs
            )

        self.codegen_comment(wrapper)
        if self.use_runtime_dispatch:
            exported_args = self.export_extern_kernel_node()
            if self.python_kernel_name is None:
                raise AssertionError("Expected self.python_kernel_name is not None")
            if self.op_overload is None:
                raise AssertionError("Expected self.op_overload is not None")

            wrapper.generate_fallback_kernel_with_runtime_lookup(
                self.get_name(),
                self.python_kernel_name,
                lambda: [*self.codegen_args(), *self.codegen_kwargs()],
                self.op_overload,
                exported_args,
                # NOTE: [special handling of all_reduce_coalesced_'s return value]
                self.codegen_outputs(),
            )
        else:
            wrapper.generate_fallback_kernel(self)

        self.codegen_unbacked_symbol_defs(wrapper)
        # After the unbacked symbol defs, which may read an unused output's size.
        wrapper.codegen_free_unused_outputs(self)
        if isinstance(self.layout, Layout):
            self.codegen_size_asserts(wrapper)
            self.codegen_alignment_asserts(wrapper)
            self.codegen_memory_tracking(wrapper)

    @staticmethod
    def tensor_to_layout(output: torch.Tensor) -> FixedLayout:
        is_pinned = False
        try:
            is_pinned = output.is_pinned()
        except RuntimeError:
            # dispatch not implemented
            pass
        return FixedLayout(
            output.device,
            output.dtype,
            convert_shape_to_inductor(output.size()),
            convert_shape_to_inductor(output.stride()),
            is_pinned=is_pinned,
        )

    @classmethod
    def _maybe_realize_symm_mem_args(
        cls, kernel: torch._ops.OpOverload, *args: Any, **kwargs: Any
    ) -> None:
        """Realize symm_mem args as comm buffers based on registry metadata."""
        # See Note [Custom op registrations in cache keys]
        from torch._library.simple_registry import singleton

        qualname = kernel.__qualname__
        entry = singleton.get(qualname)
        if entry is None or not entry.symm_mem_args.is_registered():
            return

        from .comm_lowering import can_realize_as_comm_buffer, realize_as_comm_buffer

        symm_mem_args = entry.symm_mem_args.get()
        if symm_mem_args is None:
            return

        from torch.fx.operator_schemas import normalize_function

        normalized = normalize_function(
            kernel, args, kwargs, normalize_to_only_use_kwargs=True
        )
        if normalized is None:
            log.warning(
                "Failed to normalize arguments for symm_mem realization: %s",
                qualname,
            )
            return

        _, all_args = normalized

        group_name = all_args.get("group_name")
        if group_name is None:
            return

        for arg_name in symm_mem_args:
            arg_value = all_args.get(arg_name)
            tensors, _ = pytree.tree_flatten(arg_value)
            for t in tensors:
                if not isinstance(t, TensorBox):
                    continue
                if can_realize_as_comm_buffer(t, CommBufferType.SYMM_MEM):
                    realize_as_comm_buffer(t, CommBufferType.SYMM_MEM, group_name)
                else:
                    log.warning(
                        "Failed to realize %s as a symmetric memory buffer for %s",
                        arg_name,
                        qualname,
                    )

    @staticmethod
    def _uses_aot_proxy_executor(
        kernel: _OpOverloads, device: torch.device | None
    ) -> bool:
        # Decide whether cpp_wrapper dispatches `kernel` through the AOT
        # ProxyExecutor (True) or emits a direct C-shim call (False). Ops in
        # custom_ops_to_c_shims, shimmed aten ops, and _QUANTIZED_OPS_WITH_C_SHIM
        # get direct calls; everything else uses the proxy executor.
        #
        # Also queried by _materialize_scalar_tensor_args: the proxy executor
        # only passes int64[] and AtenTensorHandle[] at runtime, so Python
        # scalars bound to Tensor-typed schema args must be materialized there
        # (C-shim ops handle them via codegen_scalar_to_tensor).
        if not V.graph.cpp_wrapper:
            return False
        if kernel.namespace == "aten":
            return str(kernel) not in get_aten_c_shim_ops(device)
        if kernel.namespace == "_quantized":
            return (
                str(kernel) not in _QUANTIZED_OPS_WITH_C_SHIM
                and kernel not in config.aot_inductor.custom_ops_to_c_shims
            )
        return kernel not in config.aot_inductor.custom_ops_to_c_shims

    @staticmethod
    def _cshim_scalar_abi_forces_proxy(
        kernel: _OpOverloads, args: Any, kwargs: Any
    ) -> bool:
        # Whether a Scalar arg cannot survive the C-shim's `double` Scalar ABI. Complex
        # does not fit a double at all; bool and int lose their type, which ATen rejects
        # (`alpha=1` -> `1.0`) or silently mis-promotes. Such ops go to the proxy executor,
        # which serializes each scalar with its real type. Used by both codegen() and
        # _materialize_scalar_tensor_args.
        if not V.graph.cpp_wrapper or not isinstance(kernel, torch._ops.OpOverload):
            return False

        def is_number(t: torch.JitType) -> bool:
            if isinstance(t, torch.OptionalType):
                return is_number(t.getElementType())
            return isinstance(t, torch.NumberType)

        def is_integral_tensor(v: Any) -> bool:
            if not isinstance(v, IRNode):
                return False
            try:
                dtype = v.get_dtype()
            except (AttributeError, NotImplementedError):
                return False
            return (
                dtype is not None
                and not dtype.is_floating_point
                and not dtype.is_complex
            )

        has_integral_tensor = any(
            is_integral_tensor(v) for v in itertools.chain(args, kwargs.values())
        )

        for i, arg_info in enumerate(kernel._schema.arguments):
            if arg_info.name in kwargs:
                value = kwargs[arg_info.name]
            elif not arg_info.kwarg_only and i < len(args):
                value = args[i]
            else:
                value = arg_info.default_value
            if not is_number(arg_info.real_type):
                continue
            if isinstance(value, complex):
                return True
            # A bool Scalar is its own c10::Scalar kind; the double ABI turns True into
            # 1.0, which is neither boolean nor integral. Ungated by has_integral_tensor
            # because it also changes dtype inference on ops with no tensor arg at all
            # (full(size, True) is bool, full(size, 1.0) is float).
            if type(value) is bool:
                return True
            # `type(...) is int`, not isinstance: bool subclasses int, handled above.
            if type(value) is int and has_integral_tensor:
                return True
        return False

    @classmethod
    def _materialize_scalar_tensor_args(
        cls, kernel: _OpOverloads, args: Any, kwargs: Any
    ) -> tuple[Any, Any, bool]:
        # A scalar bound to a Tensor-typed schema arg ("scalar in place of a tensor", a
        # wrapped number) cannot be serialized by the AOT ProxyExecutor fill_args path.
        # Materialize it into a real constant tensor buffer up front so it flows through
        # the tensor path uniformly (arg classification, serialization, and the host proxy
        # executor all agree that it is a TensorArgument). The constant dtype follows
        # eager's weak-scalar promotion (torch.result_type) so numerics match normal
        # lowering, which inlines the scalar via promote_constants.
        #
        # Returns the rewritten (args, kwargs) plus whether anything was materialized;
        # the caller needs to know because process_kernel feeds graph constants back in
        # as *real* tensors (see the V.graph.constants branch there).
        if not V.graph.cpp_wrapper or not isinstance(kernel, torch._ops.OpOverload):
            return args, kwargs, False

        tensor_dtypes: list[torch.dtype] = []
        device: torch.device | None = None
        for v in itertools.chain(args, kwargs.values()):
            if not isinstance(v, IRNode):
                continue
            # Not every IRNode exposes a dtype/device (e.g. non-tensor outputs); skip
            # those for scalar-promotion inference rather than failing the compile.
            try:
                dt = v.get_dtype()
            except (AttributeError, NotImplementedError):
                dt = None
            if dt is not None:
                tensor_dtypes.append(dt)
            if device is None:
                try:
                    device = v.get_device()
                except (AttributeError, NotImplementedError):
                    device = None
        if device is None:
            device = torch.device("cpu")

        if not (
            cls._uses_aot_proxy_executor(kernel, device)
            or cls._cshim_scalar_abi_forces_proxy(kernel, args, kwargs)
        ):
            return args, kwargs, False

        def scalar_dtype(value: int | float | complex) -> torch.dtype:
            if tensor_dtypes:
                acc = tensor_dtypes[0]
                for dt in tensor_dtypes[1:]:
                    acc = torch.promote_types(acc, dt)
                ref = torch.empty((), dtype=acc, device="cpu")
                promoted = torch.result_type(ref, value)
                # Keep the promotion CATEGORY but not a sub-single-precision width:
                # eager keeps a wrapped float scalar at double precision and casts it
                # inside the kernel, so storing e.g. an fp16 epsilon in an fp16 tensor
                # would flush it to zero. A 0-d tensor only contributes its category to
                # type promotion, so widening here leaves the op's output dtype alone.
                if promoted.is_floating_point and promoted.itemsize < 4:
                    return torch.float32
                return promoted
            if isinstance(value, bool):
                return torch.bool
            if isinstance(value, int):
                return torch.int64
            if isinstance(value, complex):
                return torch.complex64
            return torch.get_default_dtype()

        def is_tensor_slot(arg_info: torch._C.Argument) -> bool:
            t = arg_info.real_type
            if isinstance(t, torch.OptionalType):
                t = t.getElementType()
            return isinstance(t, torch.TensorType)

        def maybe_wrap(value: Any, arg_info: torch._C.Argument) -> Any:
            # bool is a subclass of int; SymInt/SymFloat/SymBool are not int/float/complex.
            if not isinstance(value, (int, float, complex, sympy.Expr)):
                return value
            if not is_tensor_slot(arg_info):
                return value
            alias = arg_info.alias_info
            if alias is not None and alias.is_write:
                return value
            if isinstance(value, sympy.Expr):
                # A symbolic scalar is only known at runtime, so build the 0-d tensor
                # at runtime; the proxy executor passes a SymInt in a Scalar slot.
                dtype = scalar_dtype(0 if value.is_integer else 0.0)
                return pytree.tree_map(
                    lambda x: x.wrap_for_lowering() if isinstance(x, IRNode) else x,
                    cls.create(
                        aten.scalar_tensor.default, value, dtype=dtype, device=device
                    ),
                )
            with torch.utils._python_dispatch._disable_current_modes():
                const = torch.tensor(value, dtype=scalar_dtype(value), device=device)
            materialized.append(True)
            return V.graph.add_tensor_constant(const)

        materialized: list[bool] = []
        new_args = list(args)
        new_kwargs = dict(kwargs)
        for i, arg_info in enumerate(kernel._schema.arguments):
            if arg_info.name in new_kwargs:
                new_kwargs[arg_info.name] = maybe_wrap(
                    new_kwargs[arg_info.name], arg_info
                )
            elif not arg_info.kwarg_only and i < len(new_args):
                new_args[i] = maybe_wrap(new_args[i], arg_info)
        return tuple(new_args), new_kwargs, bool(materialized)

    @staticmethod
    @contextlib.contextmanager
    def _allow_non_fake_constant_args(enabled: bool) -> Iterator[None]:
        # process_kernel deliberately re-runs fake propagation with the *real* tensor
        # for anything registered in V.graph.constants, so that ops which inspect their
        # operand values do not hit a DataDependentError. A constant we just created in
        # _materialize_scalar_tensor_args therefore reaches the op as a real tensor
        # alongside fake ones, which FakeTensorMode rejects with "Please convert all
        # Tensors to FakeTensors first". Let the mode absorb it for this one
        # propagation; it is a compile-time constant we synthesised ourselves, and the
        # scope is a single kernel. Mirrors force_allow_non_fake_inputs in
        # compile_fx.fake_tensor_prop.
        fake_mode = V.graph.fake_mode
        if not enabled or fake_mode is None:
            yield
            return
        prev = fake_mode.allow_non_fake_inputs
        fake_mode.allow_non_fake_inputs = True
        try:
            yield
        finally:
            fake_mode.allow_non_fake_inputs = prev

    @classmethod
    def create(cls, kernel: _OpOverloads, *args: Any, **kwargs: Any) -> FallbackKernel:
        """Create an instance of FallbackKernel from an _OpOverloads"""
        args, kwargs, materialized = cls._materialize_scalar_tensor_args(
            kernel, args, kwargs
        )
        fake_incorrect_kernels = (aten._fused_moving_avg_obs_fq_helper_functional,)
        if kernel not in fake_incorrect_kernels:
            context = cast(AbstractContextManager[None], V.graph.fake_mode)
        else:
            context = nullcontext()

        with context, cls._allow_non_fake_constant_args(materialized):
            result = cls.process_kernel(kernel, *args, **kwargs)
        example_output = result.example_output
        tensor_args = result.tensor_args
        non_tensor_args = result.non_tensor_args
        unflatten_args = result.unflatten_args
        unbacked_bindings = result.unbacked_bindings

        # For ops with registered symm_mem args, realize those args as
        # symmetric memory buffers before creating the FallbackKernel.
        if isinstance(kernel, torch._ops.OpOverload):
            cls._maybe_realize_symm_mem_args(kernel, *args, **kwargs)

        # Try to lower single output functional custom ops to their out-variant.
        if (
            isinstance(kernel, torch._ops.OpOverload)
            and not torch._library.utils.is_builtin(kernel)
            and isinstance(example_output, torch.Tensor)
        ):
            from torch._library._out_variant import (
                get_out_arg_names,
                resolve_out_variant,
            )

            # See Note [Custom op registrations in cache keys]
            out_op = resolve_out_variant(kernel)

            if out_op is not None and len(get_out_arg_names(out_op)) == 1:
                layout = cls.tensor_to_layout(example_output)
                return ExternKernelOut(  # type: ignore[return-value]
                    layout=layout,
                    inputs=list(tensor_args),
                    constant_args=list(non_tensor_args),
                    kwargs=kwargs,
                    python_kernel_name=_make_out_variant_kernel_name(out_op),
                    op_overload=out_op,
                )

        # We need this extra check for input alignment since the example
        # inputs we created are always aligned.
        has_unaligned_input = any(is_unaligned(arg) for arg in tensor_args)

        device = cls.find_device(tensor_args, example_output)

        # Default to CPU for torchbind methods or HOPs that don't produce tensors
        if not device and (
            isinstance(kernel, torch._higher_order_ops.torchbind.CallTorchBind)
            or kernel is torch.ops.higher_order.print
        ):
            device = torch.device("cpu")

        def create_direct_output(output: torch.Tensor) -> FallbackKernel:
            packed = cls(
                cls.tensor_to_layout(output),
                kernel,
                tensor_args,
                non_tensor_args,
                unflatten_args,
                kwargs=kwargs,
                unbacked_bindings=unbacked_bindings,
            )
            if (
                config.assume_unaligned_fallback_output
                or has_unaligned_input
                or not tensor_is_aligned(output)
            ):
                V.graph.unaligned_buffers.add(packed.get_name())
            return packed

        # Try multi-output .out() lowering for custom ops with the out tag.
        if (
            isinstance(kernel, torch._ops.OpOverload)
            and not torch._library.utils.is_builtin(kernel)
            and not V.graph.cpp_wrapper
            and device
        ):
            out_result = ExternKernelMultiOut.try_create(
                kernel,
                example_output,
                device,
                tensor_args,
                non_tensor_args,
                unflatten_args,
                kwargs,
                unbacked_bindings=unbacked_bindings,
                has_unaligned_input=has_unaligned_input,
            )
            if out_result is not None:
                return out_result  # type: ignore[return-value]

        if example_output is None:
            packed = cls(
                NoneLayout(device=device),
                kernel,
                tensor_args,
                non_tensor_args,
                unflatten_args,
                kwargs=kwargs,
                unbacked_bindings=unbacked_bindings,
            )

        elif isinstance(example_output, torch.Tensor):
            return create_direct_output(example_output)

        else:
            # No tensor in or out, so there is no device to inherit and nothing to
            # run on but the host. An op that produces no output keeps None above --
            # its placement is decided by the scheduler, and forcing a device there
            # moves stream and event HOPs out of the stream block they belong to.
            if not device:
                device = torch.device("cpu")
            packed = cls(
                MultiOutputLayout(device=device),
                kernel,
                tensor_args,
                non_tensor_args,
                unflatten_args,
                kwargs=kwargs,
                unbacked_bindings=unbacked_bindings,
            )

        def generate_output(output: Any, indices: list[tuple[Any, int]]) -> Any:
            if isinstance(output, (list, tuple)):
                return type(output)(
                    generate_output(output[i], indices + [(type(output), i)])
                    for i in range(len(output))
                )
            elif isinstance(output, dict):
                return {
                    key: generate_output(val, indices + [(type(output), key)])
                    for key, val in output.items()
                }
            elif isinstance(output, torch.Tensor):
                buf = MultiOutput(
                    cls.tensor_to_layout(output),
                    packed,
                    indices,
                )
                if (
                    config.assume_unaligned_fallback_output
                    or has_unaligned_input
                    or not tensor_is_aligned(output)
                ):
                    V.graph.unaligned_buffers.add(buf.name)  # type: ignore[arg-type]
                return buf
            elif isinstance(output, int):
                return output
            elif isinstance(output, torch.SymInt):
                return output.node.expr
            elif isinstance(
                output, (torch._C.ScriptObject, FakeScriptObject)
            ) or is_custom_class_obj(output):
                return OpaqueMultiOutput(
                    NoneLayout(device=device),
                    packed,
                    indices,
                    output,
                )
            else:
                if output is not None:
                    raise AssertionError(
                        f"FallbackKernel output type {type(output)} is not supported"
                    )
                return None

        outputs = generate_output(example_output, [])
        if isinstance(outputs, (list, tuple)):
            packed.outputs = outputs
        elif isinstance(outputs, dict):
            packed.outputs = tuple(outputs.values())
        else:
            packed.outputs = [outputs]

        return outputs


@ir_dataclass(frozen=False)
class ComplexView(FallbackKernel):
    """View a complex number as two dtyped numbers or vice versa"""

    def should_allocate(self) -> bool:
        return False

    def get_inputs_that_alias_output(self) -> Sequence[str]:
        # Signal to codegen that our output buffer isn't safe to reuse
        return [self.input_name(0)]

    def __init__(
        self,
        layout: OutputSpec,
        kernel: _OpOverloads,
        tensor_args: Sequence[IRNode],
        nontensor_args: Sequence[Any],
        unflatten_args: Callable[..., Any],
        *,
        kwargs: dict[str, Any] | None = None,
        unbacked_bindings: dict[sympy.Symbol, pytree.KeyPath] | None = None,
    ) -> None:
        super().__init__(
            layout,
            kernel,
            tensor_args,
            nontensor_args,
            unflatten_args,
            kwargs=kwargs,
            unbacked_bindings=unbacked_bindings,
        )


class MemoryCheckKernel(FallbackKernel):
    """
    Custom kernel for memory checking that generates direct function calls

    TODO - the custom op was erroring with str inputs. should be able to custom op directly.
    """

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        """Override codegen to write direct function call"""
        # Extract our arguments from nontensor_args
        wrapper.write_memory_track_allocation_once()
        alive_list, dead_list, is_final_step = self.constant_args

        alive_repr = repr(alive_list)
        dead_repr = repr(dead_list)
        if is_final_step:
            wrapper.writeline(
                "# note: don't currently distinguish between buffers returned and dealloc'd in last step"
            )
            call = f"check_memory_step(allocated={alive_repr}, freed={dead_repr}, is_final_step={is_final_step})"
        else:
            call = f"check_memory_step(allocated={alive_repr}, freed={dead_repr})"
        wrapper.writeline(call)


@ir_dataclass
class MultiOutputLayout(OutputSpec):
    device: torch.device

    def get_device(self) -> torch.device | None:
        return self.device


class MultiOutput(ExternKernel):
    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        wrapper.codegen_multi_output(self)
        if not self.skip_size_stride_alignment_checks:
            self.codegen_size_asserts(wrapper)
            self.codegen_alignment_asserts(wrapper)

    def __init__(
        self,
        layout: OutputSpec,
        input: IRNode,
        indices: list[tuple[Any, ...]],
        skip_size_stride_alignment_checks: bool = False,
    ) -> None:
        super().__init__(None, layout, [input], ())
        self.name = V.graph.register_buffer(self)
        V.graph.register_operation(self)
        self.indices = indices
        self.skip_size_stride_alignment_checks = skip_size_stride_alignment_checks

    @cache_on_self_and_args("MultiOutput")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        input_node = self.inputs[0]
        if not isinstance(input_node, IRNode):
            raise AssertionError(input_node)
        return input_node.get_free_symbol_uses(unbacked_only)

    def should_allocate(self) -> bool:
        return len(self.inputs) == 1 and (
            isinstance(self.inputs[0], CppTemplateBuffer)  # Grouped GEMM
        )

    def get_inputs_that_alias_output(self) -> Sequence[str]:
        return [
            inp.get_name()
            for inp in self.inputs
            if isinstance(inp, FallbackKernel)
            and len(inp.get_inputs_that_alias_output()) > 0
        ]

    def get_read_writes(self) -> dependencies.ReadWrites:
        # Reads: StarDep on parent (we don't know which elements of the
        # packed output we index into — conservative is correct).
        reads: OrderedSet[dependencies.Dep] = OrderedSet()
        for inp in self.inputs:
            if isinstance(inp, IRNode):
                reads.add(dependencies.StarDep(inp.get_name()))

        # Writes: build proper MemoryDep from our FixedLayout so the
        # scheduler can match our write with downstream epilogue reads.
        # Normalize using the same policy as SchedulerNode so that the
        # index expressions are directly comparable during fusion checks.
        name = self.get_name()
        indexer = self.get_layout().make_indexer()

        def dummy(index: Sequence[Any], rindex: Sequence[Any]) -> Any:
            if len(rindex) != 0:
                raise AssertionError("Expected len(rindex) == 0")
            return ops.store(name, indexer(index), "fake")

        device = self.get_device()
        should_normalize = (
            not config.loop_ordering_after_fusion
            or device is None
            or not is_gpu(device.type)
        )
        write_rw = dependencies.extract_read_writes(
            dummy, self.get_size(), (), normalize=should_normalize
        )
        return dependencies.ReadWrites(
            reads=reads,
            writes=write_rw.writes,
            index_exprs=OrderedSet(),
        )


class OpaqueMultiOutput(MultiOutput):
    """MultiOutput for opaque objects."""

    def __init__(
        self,
        layout: OutputSpec,
        input: IRNode,
        indices: list[tuple[Any, ...]],
        opaque_value: Any,
    ) -> None:
        super().__init__(layout, input, indices, skip_size_stride_alignment_checks=True)
        self.opaque_example_value = opaque_value

    @property  # type: ignore[override]
    def dtype(self) -> Never:
        raise AttributeError("OpaqueMultiOutput has no dtype")

    def wrap_for_lowering(self) -> OpaqueMultiOutput:
        return self

    def get_read_writes(self) -> dependencies.ReadWrites:
        reads: OrderedSet[dependencies.Dep] = OrderedSet()
        for inp in self.inputs:
            if isinstance(inp, IRNode):
                reads.add(dependencies.StarDep(inp.get_name()))
        writes: OrderedSet[dependencies.Dep] = OrderedSet(
            [dependencies.StarDep(self.get_name())]
        )
        return dependencies.ReadWrites(
            reads=reads,
            writes=writes,
            index_exprs=OrderedSet(),
        )


class AllocatingMultiOutput(MultiOutput):
    """MultiOutput with Inductor-controlled allocation for .out() variant ops.

    Overrides should_allocate()=True so Inductor allocates the output buffer,
    and skips tuple-indexing codegen since .out() writes directly into these buffers.
    """

    def should_allocate(self) -> bool:
        return True

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        if not self.skip_size_stride_alignment_checks:
            self.codegen_size_asserts(wrapper)
            self.codegen_alignment_asserts(wrapper)


def _make_out_variant_kernel_name(out_op: torch._ops.OpOverload) -> str:
    """Build fully-qualified kernel name for an out-variant op."""
    ns = out_op.namespace
    op_name = out_op._schema.name.split("::")[1]
    overload = out_op._overloadname
    return f"torch.ops.{ns}.{op_name}.{overload}"


class ExternKernelMultiOut(FallbackKernel):
    """Multi-output .out() variant lowering.

    Subclass of FallbackKernel that emits .out() calls with pre-allocated
    output buffers. Uses AllocatingMultiOutput child nodes for each output.
    """

    out_arg_names: list[str]
    out_variant_output_nodes: list[AllocatingMultiOutput]

    def __init__(
        self,
        *args: Any,
        out_op: torch._ops.OpOverload,
        out_arg_names: list[str],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.out_arg_names = out_arg_names
        self.out_variant_output_nodes = []
        self.python_kernel_name = _make_out_variant_kernel_name(out_op)
        self.op_overload = out_op

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        self.codegen_comment(wrapper)
        wrapper.generate_extern_kernel_multi_out(self)

    @classmethod
    def try_create(
        cls,
        kernel: torch._ops.OpOverload,
        example_output: Any,
        device: torch.device,
        tensor_args: Sequence[IRNode],
        non_tensor_args: Sequence[Any],
        unflatten_args: Callable[..., Any],
        kwargs: dict[str, Any] | None,
        *,
        unbacked_bindings: dict[sympy.Symbol, pytree.KeyPath] | None = None,
        has_unaligned_input: bool = False,
    ) -> Sequence[AllocatingMultiOutput] | None:
        """Create an ExternKernelMultiOut if the op has a matching .out() variant."""
        from torch._library._out_variant import (
            _is_functional,
            get_out_arg_names,
            to_out_variant,
        )

        if not _is_functional(kernel._schema):
            return None

        if not isinstance(example_output, (tuple, list)):
            return None

        out_op = to_out_variant(kernel)
        if out_op is None:
            return None

        out_arg_names = get_out_arg_names(out_op)
        if not all(isinstance(t, torch.Tensor) for t in example_output):
            return None
        if len(example_output) != len(out_arg_names):
            return None

        packed = cls(
            MultiOutputLayout(device=device),
            kernel,
            tensor_args,
            non_tensor_args,
            unflatten_args,
            kwargs=kwargs,
            unbacked_bindings=unbacked_bindings,
            out_op=out_op,
            out_arg_names=out_arg_names,
        )

        outputs: list[AllocatingMultiOutput] = []
        for i, tensor_out in enumerate(example_output):
            layout = FixedLayout(
                device=tensor_out.device,
                dtype=tensor_out.dtype,
                size=[*tensor_out.shape],
                stride=[*tensor_out.stride()],
            )
            multi_out = AllocatingMultiOutput(
                layout=layout,
                input=packed,
                indices=[(type(example_output), i)],
            )
            if (
                config.assume_unaligned_fallback_output
                or has_unaligned_input
                or not tensor_is_aligned(tensor_out)
            ):
                V.graph.unaligned_buffers.add(multi_out.name)  # type: ignore[arg-type]
            outputs.append(multi_out)

        packed.out_variant_output_nodes = outputs
        packed.outputs = outputs

        if isinstance(example_output, tuple):
            return tuple(outputs)  # type: ignore[return-value]
        return list(outputs)


# We just use a normal dataclass for MutableBox/TensorBox/StorageBox since
# they're mainly lowering-time constructs that we expect to mutate and such.
@dataclasses.dataclass
class MutableBox(IRNode):
    """
    TensorBox / StorageBox allow in-place mutation of Tensors
    """

    data: IRNode

    def has_exceeded_max_reads(self) -> bool:
        return self.data.has_exceeded_max_reads()

    def get_device(self) -> torch.device | None:
        return self.data.get_device()

    def make_loader(self) -> Callable[[Sequence[Expr]], OpsValue]:
        return self.data.make_loader()

    def make_indexer(self) -> Callable[[Sequence[Expr]], Expr]:
        return self.data.make_indexer()

    def get_stride(self) -> Sequence[_IntLike]:
        return self.data.get_stride()

    def get_stride_hint(self) -> Sequence[_IntLike]:
        return self.data.get_stride_hint()

    def get_name(self) -> str:
        return self.data.get_name()

    def has_large_inner_fn(self, threshold: int | None = None) -> bool:
        return self.data.has_large_inner_fn(threshold)

    def mark_reuse(self, users: int, *, graph_reuse: bool = True) -> None:
        return self.data.mark_reuse(users, graph_reuse=graph_reuse)

    def realize_hint(self) -> None:
        return self.data.realize_hint()

    def unwrap_view(self) -> IRNode:
        return self.data.unwrap_view()

    def is_input_buffer(self) -> bool:
        return self.data.is_input_buffer()

    def freeze_layout(self) -> None:
        return self.data.freeze_layout()

    def freeze_layout_with_stride_order(
        self, order: Sequence[int], allow_padding: bool = False
    ) -> None:
        return self.data.freeze_layout_with_stride_order(order, allow_padding)

    def freeze_layout_with_fill_order(self, order: Sequence[int]) -> None:
        return self.data.freeze_layout_with_fill_order(order)

    def freeze_layout_with_same_order(self, stride: Sequence[_IntLike]) -> None:
        return self.data.freeze_layout_with_same_order(stride)

    def freeze_layout_with_exact_strides(
        self, exact_strides: Sequence[_IntLike], allow_padding: bool = False
    ) -> None:
        return self.data.freeze_layout_with_exact_strides(exact_strides, allow_padding)

    def get_read_writes(self) -> dependencies.ReadWrites:
        return self.data.get_read_writes()

    def get_reads(self) -> OrderedSet[Dep]:
        return self.data.get_reads()

    def num_reads(self) -> int:
        return self.data.num_reads()

    def get_storage_numel(self) -> _IntLike:
        return self.data.get_storage_numel()

    def get_reduction_type(self) -> str | None:
        return self.data.get_reduction_type()

    def get_reduction_size(self) -> Sequence[Expr]:
        return self.data.get_reduction_size()

    def is_extern(self) -> bool:
        return self.data.is_extern()

    def is_no_op(self) -> bool:
        return self.data.is_no_op()

    def constant_to_device(self, device: torch.device) -> IRNode:
        return self.data.constant_to_device(device)

    def get_mutation_names(self) -> Sequence[str]:
        return self.data.get_mutation_names()

    def get_operation_name(self) -> str:
        return self.data.get_operation_name()

    def get_inputs_that_alias_output(self) -> Sequence[str]:
        return self.data.get_inputs_that_alias_output()

    def realize(self) -> str | None:
        return self.data.realize()

    @cache_on_self_and_args("MutableBox")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        return self.data.get_free_symbol_uses(unbacked_only)

    def get_read_names(self) -> OrderedSet[str]:
        return self.data.get_read_names()

    def get_defining_op(self) -> Operation | None:
        return self.data.get_defining_op()

    def codegen_reference(self, writer: IndentedBuffer | None = None) -> str:
        return self.data.codegen_reference(writer)

    @property
    def layout(self) -> OutputSpec:
        # we intentionally call get_output_spec (rather than get_layout) since Buffer.layout is an OutputSpec
        return self.data.get_output_spec()

    def get_layout(self) -> Layout:
        return self.data.get_layout()

    def get_output_spec(self) -> OutputSpec:
        return self.data.get_output_spec()

    def get_size(self) -> Sequence[Expr]:
        return self.data.get_size()

    @property
    def dtype(self) -> torch.dtype:
        return self.data.dtype

    def __str__(self) -> str:
        if isinstance(self.data, MutableBox):
            line0 = f"{type(self).__name__}({type(self.data).__name__}("
            endl = "))"
            inner = self.data.data
        else:
            line0 = f"{type(self).__name__}("
            inner = self.data
            endl = ")"

        lines = [
            line0,
            indent(str(inner)),
            endl,
        ]
        return "\n".join(lines)

    __repr__ = __str__


class TensorBox(MutableBox):
    @overload
    @staticmethod
    def create(data: ShapeAsConstantBuffer) -> ShapeAsConstantBuffer: ...
    @overload
    @staticmethod
    def create(data: IRNode) -> TensorBox: ...

    @staticmethod
    def create(data: IRNode):
        if isinstance(data, ShapeAsConstantBuffer):
            return data
        return TensorBox(StorageBox(data))


class StorageBox(MutableBox):
    """
    StorageBox allow in-place mutation of Tensors
    """

    def is_input_buffer(self) -> bool:
        if isinstance(self.data, (InputBuffer, ReinterpretView)):
            return self.data.get_name() in V.graph.graph_inputs
        return False

    def is_module_buffer(self) -> bool:
        return (
            isinstance(self.data, (ConstantBuffer))
            and self.data.get_name() in V.graph.constants
        )

    def realize(self) -> str | None:
        if IRNode.is_realized_node(self.data):
            return self.data.get_name()

        if not isinstance(self.data, (Pointwise, Reduction, Scan, Sort)):
            raise AssertionError(type(self.data))
        origin_node = self.data.get_origin_node()
        traceback = self.data.get_traceback()
        device = self.data.get_device()
        if device is None:
            raise AssertionError("Expected device is not None")

        self.data = ComputedBuffer(
            name=None,
            layout=FlexibleLayout(
                device=device,
                dtype=self.data.get_dtype(),
                size=self.data.get_size(),
                is_pinned=False,
            ),
            data=self.data,
        )
        self.data.name = V.graph.register_buffer(self.data)
        V.graph.register_operation(self.data)
        self.data.origins = self.origins
        self.data.origin_node = origin_node
        self.data.traceback = traceback
        self.data.stream_idx = self.data.data.stream_idx
        self.data.mempool = self.data.data.mempool
        return self.data.name

    def realize_hint(self) -> None:
        """
        Called on buffers we expect to be forced to realize later.
        """
        if (
            isinstance(self.data, (Pointwise, Reduction))
            and self.data.inner_fn_opcount().nontrivial_read_count > 1
        ):
            self.realize()

    def has_accumulated_enough_reads_by_size(self, threshold: int) -> bool:
        from torch._inductor.utils import is_nonfreeable_buffers

        size_of_reads = [
            V.graph.get_dep_size_hint(dep)
            for dep in self.get_reads()
            if not is_nonfreeable_buffers(dep)
        ]
        if not size_of_reads:
            return False
        total_size = sum(size_of_reads)
        max_size = max(size_of_reads)
        min_size = min(size_of_reads)
        return (
            total_size >= threshold
            and total_size / max_size >= 2
            and max_size == min_size
        )

    def has_exceeded_max_reads(self) -> bool:
        realize_acc_reads_threshold = config.realize_acc_reads_threshold
        if realize_acc_reads_threshold is None:
            if is_cpu(self.data):
                realize_acc_reads_threshold = config.realize_cpu_acc_reads_threshold
            else:
                realize_acc_reads_threshold = (
                    config._realize_acc_reads_threshold_default
                )
        else:
            if not isinstance(realize_acc_reads_threshold, int):
                raise AssertionError(
                    f"expected int realize_acc_reads_threshold, got {type(realize_acc_reads_threshold)}"
                )
        return isinstance(self.data, Pointwise) and (
            self.num_reads() > realize_acc_reads_threshold
            or self.has_large_inner_fn()
            or (
                config.realize_acc_reads_size_threshold is not None
                and self.has_accumulated_enough_reads_by_size(
                    config.realize_acc_reads_size_threshold
                )
            )
        )

    def should_realize_on_reuse(self, users: int, *, graph_reuse: bool = True) -> bool:
        """
        A heuristic to decide if we should realize a tensor
        that is used multiple times.
        """
        if users > 1 and isinstance(self.data, (Pointwise, Reduction)):
            opcount = self.data.inner_fn_opcount()
            if "inline_asm_elementwise" in opcount.used_ops:
                return True
            if is_cpu(self.data):
                # Heuristic for realizing reused result of heavy ops on cpu
                heavy_ops = [
                    "exp",
                    "log",
                    "log10",
                    "log1p",
                    "log2",
                    "sigmoid",
                    "tanh",
                ]
                if any(x in opcount.used_ops for x in heavy_ops):
                    return True
                realize_threshold = self.data.get_realize_opcount_threshold()
                if (
                    isinstance(self.data, Pointwise)
                    and graph_reuse
                    and users > config.realize_opusers_threshold
                    and opcount.num_ops > max(0, realize_threshold - 2)
                ):
                    return True
            if self.has_large_inner_fn():
                return True
            broadcast_reuse = users >= config.realize_broadcast_reuse_threshold
            return (graph_reuse or broadcast_reuse) and (
                self.num_reads() > config.realize_reads_threshold
            )
        return False

    def mark_reuse(self, users: int, *, graph_reuse: bool = True) -> None:
        if self.should_realize_on_reuse(users, graph_reuse=graph_reuse):
            self.realize()

    def num_reads(self) -> int:
        return self.data.num_reads()


@ir_dataclass(frozen=False)
class Subgraph(IRNode):
    name: str
    graph_module: torch.fx.GraphModule
    inductor_config_patches: dict[str, Any] | None = None
    graph: GraphLowering | None = None


def _has_aliased_buffers(buffers: Sequence[IRNode]) -> bool:
    buffers = [
        buffer.unwrap_view() if isinstance(buffer, ReinterpretView) else buffer
        for buffer in buffers
    ]
    # assuming the same buffer is represented by the same IRNode object
    return len(OrderedSet(id(buffer) for buffer in buffers)) < len(buffers)


@ir_dataclass(frozen=False)
class InvokeSubgraph(ExternKernel):
    """
    Ir node for the invoke_subgraph HOP.
    """

    subgraph: Subgraph | None = None
    operands: Sequence[IRNode] | None = None
    outputs: Sequence[IRNode] | None = None

    def __init__(
        self, subgraph: Subgraph, operands: Sequence[IRNode], layout: MultiOutputLayout
    ) -> None:
        super().__init__(
            name=None,
            layout=layout,
            inputs=operands,
        )
        self.subgraph = subgraph
        self.name = V.graph.register_buffer(self)
        V.graph.register_operation(self)

    def get_subgraphs(self) -> list[Subgraph]:
        return [self.subgraph] if self.subgraph else []

    @classmethod
    def create(
        cls, subgraph: Subgraph, *operands: IRNode
    ) -> list[ShapeAsConstantBuffer | NoneAsConstantBuffer | MultiOutput]:
        """For each operand, get a realized input, force it to have the same
        strides as the subgraph inputs, then use an InvokeSubgraph"""
        from .lowering import constrain_to_fake_tensor

        # TODO(anijain2305) - Support sym expr as operands in future.
        current_node = V.graph.current_node

        fake_operands = None
        if eager_input_vals := current_node.meta.get("eager_input_vals"):
            # eager_input_vals is (args_values, kwargs_values). We need args for invoke_subgraph
            offset = 2
            if current_node.target is torch.ops.higher_order.with_effects:
                # Aruguments eagerly are (token, subgraph, identifier, *operands)
                if current_node.args[1] is not torch.ops.higher_order.invoke_subgraph:
                    raise AssertionError(
                        "Expected current_node.args[1] is torch.ops.higher_order.invoke_subgraph"
                    )
                offset = 3
            fake_operands = eager_input_vals[0][offset:]
        else:
            offset = 2
            if current_node.target is torch.ops.higher_order.with_effects:
                # with_effects args: (token, invoke_subgraph, subgraph, identifier, *operands)
                if current_node.args[1] is not torch.ops.higher_order.invoke_subgraph:
                    raise AssertionError(
                        "Expected current_node.args[1] is torch.ops.higher_order.invoke_subgraph"
                    )
                offset = 4

            # For the partitioned backward graph, we do not have
            # eager_input_vals. Here, we rely on the recorded example values.
            fx_operands = current_node.args[offset:]
            fake_operands = [x.meta["val"] for x in fx_operands]  # type: ignore[union-attr]

        # Realize the inputs. Also intermediates can have different strides than
        # the inputs of the subgraph. So, force the intermediates to have same
        # strides as that of subgraph inputs.
        # pyrefly: ignore [annotation-mismatch, redefinition]
        operands: list[IRNode] = [cls.realize_input(x) for x in operands]
        new_operands: list[IRNode] = []

        for idx, operand in enumerate(operands):
            if isinstance(
                operand, (ShapeAsConstantBuffer, GeneratorState, OpaqueObjectState)
            ):
                new_operands.append(operand)
            else:
                new_operands.append(
                    constrain_to_fake_tensor(operand, fake_operands[idx])
                )

        # pyrefly: ignore [bad-assignment]
        operands = new_operands

        if subgraph.inductor_config_patches is None:
            nested_config = current_node.meta.get("custom", {}).get(
                "nested_region_config"
            )
            subgraph.inductor_config_patches = getattr(
                nested_config, "inductor_config_patches", None
            )

        if subgraph.graph is None:
            # create and lower subgraphs
            ctx = (
                config.patch(subgraph.inductor_config_patches)
                if subgraph.inductor_config_patches
                else nullcontext()
            )
            with ctx:
                subgraph.graph = V.graph.make_subgraph(
                    gm=subgraph.graph_module,
                    example_inputs=fake_operands,
                    subgraph_name=subgraph.name,
                )
                with V.set_graph_handler(subgraph.graph):
                    subgraph.graph.run(*fake_operands)

        outputs = subgraph.graph.graph_outputs

        # Find the device - operands could be integers from shapes, so we can't
        # use operands[0]
        device = None
        for operand in operands:
            if not isinstance(operand, ShapeAsConstantBuffer):
                device = operand.get_device()
                break
        if device is None:
            # A subgraph that reads no tensors (e.g. one that only builds an
            # arange) has no operands to take the device from, but its outputs
            # carry it.
            device = next(filter(None, (out.get_device() for out in outputs)), None)
        if device is None:
            raise AssertionError("Expected device is not None")
        invoke_subgraph = InvokeSubgraph(
            subgraph=subgraph,
            operands=operands,
            layout=MultiOutputLayout(device=device),
        )

        def create_output(
            output: IRNode, ind: int
        ) -> ShapeAsConstantBuffer | NoneAsConstantBuffer | MultiOutput:
            if isinstance(output, (ShapeAsConstantBuffer, NoneAsConstantBuffer)):
                return output
            else:
                device = output.get_device()
                if device is None:
                    raise AssertionError("Expected device is not None")

                return MultiOutput(
                    FixedLayout(
                        device=device,
                        dtype=output.get_dtype(),
                        size=output.get_size(),
                        stride=output.get_stride(),
                        offset=output.get_layout().offset,
                        is_pinned=output.get_layout().is_pinned,
                    ),
                    invoke_subgraph,  # type: ignore[has-type]
                    [(list, ind)],
                    skip_size_stride_alignment_checks=True,
                )

        outs = [create_output(output, i) for i, output in enumerate(outputs)]
        invoke_subgraph.outputs = outs  # type: ignore[assignment]
        return outs

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        wrapper.codegen_invoke_subgraph(self)


def _maybe_expr(s: int | torch.SymInt) -> int | Expr:
    """Convert an int or SymInt to a plain int or sympy Expr for use in IR layouts."""
    if isinstance(s, int):
        return s
    return s.node.expr


@ir_dataclass(frozen=False)
class Switch(ExternKernel):
    """
    IR node representing torch.cond and torch.switch.

    For torch.cond: ``selector`` is a boolean scalar tensor, branches contains exactly
    two subgraphs (true branch, false branch), and is_cond=True.
    For torch.switch: ``selector`` is an integer scalar tensor, branches contains one
    subgraph per case, and is_cond=False.

    Attributes:
        selector: A scalar tensor selecting which branch to execute.
        branches: Non-empty sequence of subgraphs representing the individual branches.
        operands: Input tensors passed to the individual subgraphs.
        is_cond: True when this node represents a torch.cond (boolean 2-branch select).
        outputs: MultiOutput nodes representing the node's outputs.
    """

    selector: IRNode | None = None
    branches: Sequence[Subgraph] | None = None
    operands: Sequence[IRNode] | None = None
    is_cond: bool = False
    outputs: Sequence[MultiOutput] | None = None

    def __init__(
        self,
        selector: IRNode,
        branches: Sequence[Subgraph],
        operands: Sequence[IRNode],
        layout: MultiOutputLayout,
        unbacked_bindings: dict[sympy.Symbol, pytree.KeyPath] | None,
        is_cond: bool = False,
    ) -> None:
        self.selector = selector
        self.branches = branches
        self.operands = operands
        self.is_cond = is_cond

        sym_args, tensor_args = _split_by_sym_type([selector, *operands])

        super().__init__(
            name=None,
            layout=layout,
            inputs=tensor_args,
            constant_args=sym_args,
        )
        if unbacked_bindings is not None:
            self.unbacked_bindings = unbacked_bindings

        self.name = V.graph.register_buffer(self)
        V.graph.register_operation(self)

    def get_subgraphs(self) -> list[Subgraph]:
        return list(self.branches) if self.branches is not None else []

    @classmethod
    def create(
        cls,
        selector: TensorBox,
        branches: list[Subgraph],
        operands: list[TensorBox],
        is_cond: bool = False,
    ) -> list[MultiOutput]:
        """Create a sequence of IRNodes from a switch/cond statement."""
        # pyrefly: ignore [bad-assignment]
        selector = cls.realize_input(selector)
        # pyrefly: ignore [bad-assignment]
        operands = [cls.realize_input(x) for x in operands]
        fx_operands: Argument = V.graph.current_node.args[-1]

        if not isinstance(fx_operands, Sequence):
            raise AssertionError(type(fx_operands))
        # Build fake_operands from FX nodes' metadata
        # For FX Nodes, get the fake tensor from meta["val"]
        # For non-Nodes (e.g., symbolic integers from sym_size lowering), pass directly
        fake_operands: list[Any] = []
        for fx_op in fx_operands:
            if isinstance(fx_op, Node):
                fake_operands.append(fx_op.meta["val"])
            else:
                # Symbolic integer or constant - pass directly
                fake_operands.append(fx_op)
        fake_outputs = V.graph.current_node.meta["val"]

        def _require_exact_strides(
            graph_outputs: Sequence[IRNode],
            fake_tensors: Sequence[torch.Tensor],
            branch_fakes: Sequence[torch.Tensor | int | None],
        ) -> list[IRNode]:
            ret = []
            for output, fake, branch_fake in zip(
                graph_outputs, fake_tensors, branch_fakes
            ):
                if isinstance(output, ShapeAsConstantBuffer):
                    ret.append(output)
                else:
                    strides = fake.stride()
                    # merged strides can contain unbacked symbols (from mismatched
                    # branch output shapes) undefined inside the subgraph
                    if has_free_unbacked_symbols(strides):
                        # pyrefly: ignore [missing-attribute]
                        strides = branch_fake.stride()
                    ret.append(
                        # pyrefly: ignore [bad-argument-type]
                        ExternKernel.require_exact_strides(
                            TensorBox(output), strides, allow_padding=False
                        )
                    )
            # pyrefly: ignore [bad-return]
            return ret

        for subgraph in branches:
            if subgraph.graph is None:
                # create and lower subgraphs
                subgraph.graph = V.graph.make_subgraph(
                    gm=subgraph.graph_module,
                    example_inputs=fake_operands,
                    subgraph_name=subgraph.name,
                )
                branch_out_args = subgraph.graph_module.graph.output_node().args[0]
                if not isinstance(branch_out_args, Sequence):
                    raise AssertionError(type(branch_out_args))
                branch_fakes: list[Any] = [
                    a.meta["val"] if isinstance(a, Node) else a for a in branch_out_args
                ]
                with V.set_graph_handler(subgraph.graph):
                    subgraph.graph.run(*fake_operands)
                    # Force subgraph outputs to the expected strides from
                    # FakeTensor metadata. Branches share the merged strides
                    # unless those carry an unbacked symbol (mismatched inner
                    # dims), in which case each branch keeps its own strides.
                    subgraph.graph.graph_outputs = _require_exact_strides(
                        subgraph.graph.graph_outputs, fake_outputs, branch_fakes
                    )

        if any(branch.graph is None for branch in branches):
            raise AssertionError("Expected all branch.graph to be not None")

        branch_outputs = [branch.graph.graph_outputs for branch in branches]  # type: ignore[union-attr]

        op_name = "torch.cond" if is_cond else "torch.switch"
        for branch, b_outputs in zip(branches, branch_outputs):
            if _has_aliased_buffers(b_outputs):
                raise AssertionError(
                    f"Output aliasing is currently not supported in compiled {op_name}. "
                    f"The outputs of the {branch.name} subgraph of {op_name} are aliased: {b_outputs}"
                )

        # All branches must produce structurally equivalent outputs (same count,
        # device, dtype, and layout offset).
        ref_outputs = branch_outputs[0]
        for b_outputs in branch_outputs[1:]:
            if len(ref_outputs) != len(b_outputs):
                raise AssertionError((ref_outputs, b_outputs))
            for i, (r_o, b_o) in enumerate(zip(ref_outputs, b_outputs)):
                if r_o.get_device() != b_o.get_device():
                    raise AssertionError((i, r_o, b_o))
                if r_o.get_dtype() != b_o.get_dtype():
                    raise AssertionError((i, r_o, b_o))
                if r_o.get_layout().offset != b_o.get_layout().offset:
                    raise AssertionError((i, r_o, b_o))

        # Determine device from operands and predicate
        # The predicate can be on a different device (e.g., CPU for control flow)
        # while the data operands and outputs should be on the compute device, so
        # using predicate device as a fallback.
        device = next(
            o.get_device()
            for o in operands + [selector]
            if not isinstance(o, ShapeAsConstantBuffer)
        )
        unbacked_bindings = resolve_unbacked_bindings(
            V.graph.sizevars.shape_env,
            V.graph.current_node.meta.get("unbacked_bindings", None),
        )
        if device is None:
            raise AssertionError("cannot determine device")
        switch = Switch(
            selector=selector,
            branches=branches,
            operands=operands,
            layout=MultiOutputLayout(device=device),
            unbacked_bindings=unbacked_bindings,
            is_cond=is_cond,
        )

        outputs = [
            MultiOutput(
                FixedLayout(
                    # pyrefly: ignore [bad-argument-type]
                    device=output.get_device()
                    if output.get_device() is not None
                    else device,  # type: ignore[arg-type]
                    dtype=output.get_dtype(),
                    size=[_maybe_expr(sz) for sz in merged_output.size()],
                    stride=[_maybe_expr(sz) for sz in merged_output.stride()],
                    offset=output.get_layout().offset,
                    is_pinned=output.get_layout().is_pinned,
                ),
                switch,
                [(list, i)],
            )
            # as the true and false outputs are equivalent,
            # we can use either of them here as a "template"
            for i, (output, merged_output) in enumerate(
                zip(ref_outputs, V.graph.current_node.meta["val"])
            )
        ]

        switch.outputs = outputs  # type: ignore[assignment]

        from torch._higher_order_ops.utils import (
            check_input_alias_and_mutation_return_outputs,
        )

        mutated_operand_indices: OrderedSet[int] = OrderedSet()
        for branch in branches:
            (_, _, _, branch_mutated, _) = (
                check_input_alias_and_mutation_return_outputs(branch.graph_module)
            )
            mutated_operand_indices |= OrderedSet(branch_mutated)

        # Create MutationOutput for each mutated operand (for scheduler dependencies)
        switch.mutation_outputs = [
            MutationOutput(operands[idx].layout, operands[idx], switch)  # type: ignore[union-attr]
            for idx in sorted(mutated_operand_indices)
        ]

        return outputs

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        wrapper.codegen_switch(self)
        wrapper.codegen_unbacked_symbol_defs_for_outputs(
            self.get_name(), self.outputs, getattr(self, "unbacked_bindings", {})
        )

    def get_unbacked_symbol_defs(self) -> OrderedSet[sympy.Symbol]:
        if unbacked_bindings := getattr(self, "unbacked_bindings", None):
            resolved = resolve_unbacked_bindings(
                V.graph.sizevars.shape_env, unbacked_bindings
            )
            if resolved is None:
                raise AssertionError("Expected resolved is not None")
            return OrderedSet(resolved.keys())
        else:
            return OrderedSet()


def _split_by_sym_type(
    args: list[Any],
) -> tuple[list[ShapeAsConstantBuffer], list[Any]]:
    non_sym_args = []
    sym_args = []
    for arg in args:
        if isinstance(arg, ShapeAsConstantBuffer):
            sym_args.append(arg.expr)
        else:
            non_sym_args.append(arg)

    return sym_args, non_sym_args


@ir_dataclass(frozen=False)
class WhileLoop(ExternKernel):
    """The IR node for while_loop and while_loop_stack_output. It supports input mutation."""

    carried_inputs: Sequence[IRNode] | None = None
    additional_inputs: Sequence[IRNode] | None = None
    cond_subgraph: Subgraph | None = None
    body_subgraph: Subgraph | None = None
    outputs: Sequence[MultiOutput] | None = None

    def __init__(
        self,
        carried_inputs: Sequence[IRNode],
        additional_inputs: Sequence[IRNode],
        cond_subgraph: Subgraph,
        body_subgraph: Subgraph,
        layout: MultiOutputLayout,
        unbacked_bindings: dict[sympy.Symbol, pytree.KeyPath] | None,
        stack_output: bool,
    ) -> None:
        self.carried_inputs = carried_inputs
        self.additional_inputs = additional_inputs
        self.cond_subgraph = cond_subgraph
        self.body_subgraph = body_subgraph

        sym_args, tensor_args = _split_by_sym_type(
            [*carried_inputs, *additional_inputs]
        )
        super().__init__(
            name=None,
            layout=layout,
            inputs=tensor_args,
            constant_args=sym_args,
        )
        if unbacked_bindings is not None:
            self.unbacked_bindings = unbacked_bindings
        self.stack_output = stack_output

        self.name = V.graph.register_buffer(self)
        V.graph.register_operation(self)

    def get_subgraphs(self) -> list[Subgraph]:
        subgraphs = []
        if self.cond_subgraph:
            subgraphs.append(self.cond_subgraph)
        if self.body_subgraph:
            subgraphs.append(self.body_subgraph)
        return subgraphs

    # Accidental aliasing can be created due to cse, where the empty buffers we
    # allocated for backward to use gets csed into the same buffer in function fx_graph_cse.
    # See test_scan_multiple_layers_gradient for a concrete example.
    @staticmethod
    def _clone_aliased_inputs(carried_inputs: Sequence[IRNode]) -> Sequence[IRNode]:
        if not _has_aliased_buffers(carried_inputs):
            return carried_inputs

        # Import clone from lowering module

        # Unwrap views to get the underlying buffers for comparison
        unwrapped_buffers = [
            buffer.unwrap_view() if isinstance(buffer, ReinterpretView) else buffer
            for buffer in carried_inputs
        ]

        # Track which buffers we've seen and their indices
        seen_buffers: OrderedSet[int] = OrderedSet()
        result: list[IRNode | TensorBox] = []

        for original_input, unwrapped_buffer in zip(carried_inputs, unwrapped_buffers):
            if id(unwrapped_buffer) in seen_buffers:
                result.append(ExternKernel.copy_input(original_input))
            else:
                seen_buffers.add(id(unwrapped_buffer))
                result.append(original_input)

        return result

    @staticmethod
    def _maybe_wrap_as_tensor_box(out: IRNode) -> IRNode:
        if isinstance(out, TensorBox):
            return out
        elif isinstance(out, (StorageBox, ReinterpretView)):
            return TensorBox(out)
        elif isinstance(out, MultiOutput):
            return TensorBox.create(out)
        else:
            raise RuntimeError(f"NYI unsupported output type: {type(out)}")

    @classmethod
    def create(
        cls,
        cond_fn: Subgraph,
        body_fn: Subgraph,
        carried_inputs: Sequence[IRNode],
        additional_inputs: Sequence[IRNode],
        stack_output: bool,
    ) -> IRNode | Sequence[IRNode]:
        """create the while_loop IR node. stack_output controls whether it stack
        each iterations' output, which is necessary for training.
        """
        from torch._higher_order_ops.utils import check_input_alias_and_mutation

        def _require_exact_strides(
            tensor_boxes: Sequence[IRNode],
            fake_tensors: list[int | torch.SymInt | torch.Tensor],
        ) -> list[IRNode]:
            if len(tensor_boxes) != len(fake_tensors):
                raise AssertionError("Expected len(tensor_boxes) == len(fake_tensors)")
            ret = []
            for tb, fk in zip(tensor_boxes, fake_tensors):
                if isinstance(fk, torch.Tensor):
                    # Subgraph lowering always return StorageBox as graph_outputs because
                    # it realizes the outputs.
                    #
                    # However, require_exact_strides is expecting TensorBox
                    # e.g. in require_exact_strides when an expand happens,
                    # the fake tensor's stride is (0, 0, 0) but the storage
                    # box might have a different stride so lowering.slice_
                    # is used to make the stride consistent and it expects input to
                    # be TensorBox.
                    #
                    # So we wrap the inputs as tensor boxes if they're not yet.
                    new_tb = WhileLoop._maybe_wrap_as_tensor_box(tb)
                    ret.append(
                        ExternKernel.require_exact_strides(
                            new_tb, fk.stride(), allow_padding=False
                        )
                    )
                else:
                    ret.append(tb)
            return ret

        fx_carried_inputs = V.graph.current_node.args[-2]
        fx_additional_inputs = V.graph.current_node.args[-1]
        fx_all_inputs = fx_carried_inputs + fx_additional_inputs  # type: ignore[operator]
        fake_all_inputs = [x.meta["val"] for x in fx_all_inputs]  # type: ignore[union-attr]
        fake_carried_inputs = [x.meta["val"] for x in fx_carried_inputs]  # type: ignore[union-attr]
        fake_additional_inputs = [x.meta["val"] for x in fx_additional_inputs]  # type: ignore[union-attr]

        carried_inputs_ = [cls.realize_input(x) for x in carried_inputs]
        carried_inputs_ = WhileLoop._clone_aliased_inputs(carried_inputs_)
        carried_inputs_ = _require_exact_strides(carried_inputs_, fake_carried_inputs)
        additional_inputs_ = [cls.realize_input(x) for x in additional_inputs]
        additional_inputs_ = _require_exact_strides(
            additional_inputs_, fake_additional_inputs
        )
        all_inputs = carried_inputs_ + additional_inputs_

        for subgraph in (cond_fn, body_fn):
            if subgraph.graph is None:
                # create and lower subgraphs
                if not isinstance(fx_all_inputs, Sequence):
                    raise AssertionError(type(fx_all_inputs))
                subgraph.graph = V.graph.make_subgraph(
                    gm=subgraph.graph_module,
                    example_inputs=fx_all_inputs,  # type: ignore[arg-type]
                    subgraph_name=subgraph.name,
                )
                with V.set_graph_handler(subgraph.graph):
                    subgraph.graph.run(*fake_all_inputs)
                    # For body_fn, we require its output to have the exact same stride
                    # as inputs because the previous output is the input of next iteration.
                    #
                    # This cannot be automatically done in graph lowering because body_fn's graph outputs
                    # are not user-facing so the special handling for strides of user-facing output in graph
                    # lowering is not applicable.
                    if subgraph is body_fn:
                        if len(subgraph.graph.graph_outputs) != len(
                            fake_carried_inputs
                        ):
                            raise AssertionError(
                                "Expected len(subgraph.graph.graph_outputs) == len( fake_carried_inputs )"
                            )
                        subgraph.graph.graph_outputs = _require_exact_strides(  # type: ignore[assignment]
                            subgraph.graph.graph_outputs,
                            fake_carried_inputs,
                        )

        if not (cond_fn.graph and body_fn.graph):
            raise AssertionError("Expected cond_fn.graph and body_fn.graph")
        cond_outputs = cond_fn.graph.graph_outputs
        body_outputs = body_fn.graph.graph_outputs

        if _has_aliased_buffers(body_outputs):
            raise AssertionError(
                "Output aliasing is currently not supported in compiled torch.while_loop. "
                f"The outputs of the body_fn subgraph of torch.while_loop are aliased: {body_outputs}"
            )

        # make sure cond_fn returns a boolean scalar Tensor
        if len(cond_outputs) != 1:
            raise AssertionError(cond_outputs)
        p = cond_outputs[0]
        if not isinstance(p, ShapeAsConstantBuffer):
            if p.get_dtype() != torch.bool:
                raise AssertionError(p)
            if len(p.get_size()) != 0:
                raise AssertionError(p)

        if len(all_inputs) <= 0:
            raise AssertionError(
                "torch.while_loop is assumed to have at least one operand."
            )

        device = all_inputs[0].get_device()

        if device is None:  # to make linter happy
            raise AssertionError("Expected device is not None")
        # make sure carried_inputs_ and body outputs are structurally equivalent
        if len(carried_inputs_) != len(body_outputs):
            raise AssertionError(
                (
                    carried_inputs_,
                    body_outputs,
                )
            )
        for i, (op, bo) in enumerate(zip(carried_inputs_, body_outputs)):

            def _guard_list_equals(
                lhs_exprs: Sequence[int | Expr],
                rhs_exprs: Sequence[int | Expr],
            ) -> None:
                if len(lhs_exprs) != len(rhs_exprs):
                    raise AssertionError("Expected len(lhs_exprs) == len(rhs_exprs)")
                for lhs, rhs in zip(lhs_exprs, rhs_exprs):
                    V.graph.sizevars.check_equals(lhs, rhs)

            _guard_list_equals(op.get_size(), bo.get_size())
            _guard_list_equals(op.get_stride(), bo.get_stride())
            # assume all carried_inputs_ and outputs are on the same device
            # as the MultiOutputLayout below requires single device
            if op.get_device() != bo.get_device():
                raise AssertionError((i, op, bo, device))
            if op.get_dtype() != bo.get_dtype():
                raise AssertionError((i, op, bo))

        if device is None:
            raise AssertionError("Expected device is not None")

        unbacked_bindings = resolve_unbacked_bindings(
            V.graph.sizevars.shape_env,
            V.graph.current_node.meta.get("unbacked_bindings", None),
        )

        while_loop = WhileLoop(
            carried_inputs=carried_inputs_,
            additional_inputs=additional_inputs_,
            cond_subgraph=cond_fn,
            body_subgraph=body_fn,
            # asserted above that there is at least one operand
            layout=MultiOutputLayout(device=device),
            unbacked_bindings=unbacked_bindings,
            stack_output=stack_output,
        )

        # Handling input mutations. Inputs can be mutated by cond_fn,
        # body_fn or both (e.g. a captured tensor mutated only in cond_fn).
        subgraph_mutated_idxs: list[OrderedSet[int]] = []
        for subgraph in (cond_fn, body_fn):
            if subgraph.graph is None or not isinstance(
                subgraph.graph.module, torch.fx.GraphModule
            ):
                raise AssertionError(
                    "Expected lowered subgraph with a GraphModule, got "
                    f"{subgraph.graph and subgraph.graph.module}"
                )
            mutated_idxs = check_input_alias_and_mutation(
                subgraph.graph.module, fake_all_inputs
            )[3]
            subgraph_mutated_idxs.append(OrderedSet(mutated_idxs))
        cond_mutated_idxs, body_mutated_idxs = subgraph_mutated_idxs
        mutated_idx_set = cond_mutated_idxs | body_mutated_idxs

        # Create all outputs first
        all_outputs: list[IRNode] = []
        while_loop.outputs = []
        while_loop.mutation_outputs = []
        if stack_output:
            if len(mutated_idx_set) != 0:
                raise AssertionError("NYI: while_loop_stack_output input mutations.")
            for idx, output in enumerate(V.graph.current_node.meta["val"]):
                # Create MultiOutput for regular outputs
                multi_out = MultiOutput(
                    FixedLayout(
                        device=output.device,  # type: ignore[arg-type]
                        dtype=output.dtype,
                        size=[_maybe_expr(sz) for sz in output.size()],
                        stride=[_maybe_expr(st) for st in output.stride()],
                    ),
                    while_loop,
                    [(list, idx)],
                )
                while_loop.outputs.append(multi_out)
                all_outputs.append(multi_out)
        else:
            for idx, output in enumerate(body_outputs):
                if idx in body_mutated_idxs:
                    # Carries mutated in place by body_fn: the input buffer
                    # itself is the output. cond_fn mutations must not take
                    # this branch: the loop state is rebound to body_fn's
                    # outputs each iteration, so the carry's final value
                    # still lives in body_outputs[idx].
                    all_outputs.append(all_inputs[idx])
                else:
                    multi_out = MultiOutput(
                        FixedLayout(
                            device=output.get_device(),  # type: ignore[arg-type]
                            dtype=output.get_dtype(),
                            size=output.get_size(),
                            stride=output.get_stride(),
                            offset=output.get_layout().offset,
                        ),
                        while_loop,
                        [(list, idx)],
                    )
                    while_loop.outputs.append(multi_out)
                    all_outputs.append(multi_out)

            # Register a MutationOutput for every input mutated by either
            # subgraph (carried or additional, e.g. captured tensors) so
            # reads of these buffers in the outer graph are ordered after
            # the loop.
            for idx in sorted(mutated_idx_set):
                mutated_input = all_inputs[idx]
                while_loop.mutation_outputs.append(
                    MutationOutput(mutated_input.layout, mutated_input, while_loop)  # type: ignore[attr-defined, union-attr]
                )

        for inp, out in zip(carried_inputs, all_outputs):
            if inp.get_name() in V.graph.graph_inputs:
                # if a carried input of the while_loop is a graph input,
                # it can be returned as is when the number of iterations
                # is zero. due to this, we can't (generally) reuse the
                # output buffers corresponding to the graph inputs, as
                # the inputs may end up being mutated.
                V.graph.never_reuse_buffers.add(out.get_name())
        return all_outputs

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        wrapper.codegen_while_loop(self, self.stack_output)
        wrapper.codegen_unbacked_symbol_defs_for_outputs(
            self.get_name(), self.outputs, getattr(self, "unbacked_bindings", {})
        )

    def get_unbacked_symbol_defs(self) -> OrderedSet[sympy.Symbol]:
        if unbacked_bindings := getattr(self, "unbacked_bindings", None):
            resolved = resolve_unbacked_bindings(
                V.graph.sizevars.shape_env, unbacked_bindings
            )
            if resolved is None:
                raise AssertionError("Expected resolved is not None")
            return OrderedSet(resolved.keys())
        else:
            return OrderedSet()


class EffectfulKernel(FallbackKernel):
    def __init__(
        self,
        layout: OutputSpec,
        kernel: _OpOverloads,
        tensor_args: Sequence[IRNode],
        nontensor_args: Sequence[Any],
        unflatten_args: Callable[..., Any],
        kwargs: dict[str, Any] | None = None,
        *,
        unbacked_bindings: dict[sympy.Symbol, pytree.KeyPath] | None = None,
    ) -> None:
        super().__init__(
            layout,
            kernel,
            tensor_args,
            nontensor_args,
            unflatten_args,
            kwargs=None,
            unbacked_bindings=unbacked_bindings,
        )

        from torch._higher_order_ops.effects import _get_effect

        # See Note [Custom op registrations in cache keys]
        effect_type = _get_effect(kernel)
        if effect_type is None:
            raise AssertionError("Expected effect_type is not None")
        self.effect_type = effect_type
        self.prev_effect_buffer = V.graph.effectful_ops.get(effect_type, None)
        V.graph.effectful_ops[effect_type] = self

    def get_read_writes(self) -> dependencies.ReadWrites:
        read_writes = super().get_read_writes()

        if self.prev_effect_buffer is not None:
            read_writes.reads.add(
                dependencies.StarDep(self.prev_effect_buffer.get_name())
            )

        return read_writes

    def has_side_effects(self) -> bool:
        return True


class NonTensorObj(IRNode):
    @cache_on_self_and_args("NonTensorObj")
    def get_free_symbol_uses(
        self, unbacked_only: bool = False
    ) -> OrderedSet[sympy.Symbol]:
        return OrderedSet()

    def realize(self) -> str | None:
        return None


@ir_dataclass
class TorchBindObject(NonTensorObj):
    name: str
    value: FakeScriptObject | torch.ScriptObject

    def get_name(self) -> str:
        return self.name

    def codegen_reference(self, writer: IndentedBuffer | None = None) -> str:
        return self.name

    def get_value(self) -> FakeScriptObject | torch.ScriptObject:
        return self.value

    def get_real_obj(self) -> torch.ScriptObject:
        if isinstance(self.value, torch.ScriptObject):
            return self.value
        else:
            return self.value.real_obj

    def get_buf_bytes(self) -> int:
        # Returns the sum of all tensors in the flattened object
        real_script_obj = self.get_real_obj()

        if is_custom_class_obj(real_script_obj):
            return 0

        if not hasattr(real_script_obj, "__obj_flatten__"):
            raise AssertionError('Expected hasattr(real_script_obj, "__obj_flatten__")')
        flat_dict = dict(real_script_obj.__obj_flatten__())
        flat_elems = pytree.tree_flatten(flat_dict)[0]
        flat_sizes = [
            x.element_size() * x.numel()
            for x in flat_elems
            if isinstance(x, torch.Tensor)
        ]
        return functools.reduce(operator.add, flat_sizes, 0)


@ir_dataclass
class OpaqueValueTypeConstant(NonTensorObj):
    """IR node for opaque value type constants that appear directly in graph outputs.

    Unlike TorchBindObject (which references named constants loaded at runtime),
    this inlines the value's repr into the generated code since value types are
    reconstructed from their repr.
    """

    value: Any

    def get_name(self) -> str:
        return repr(self.value)

    def codegen_reference(self, writer: IndentedBuffer | None = None) -> str:
        obj_repr, opaque_types = get_opaque_obj_repr(self.value)
        for n, t in opaque_types.items():
            V.graph.opaque_value_type_classes[n] = t
        return obj_repr


@ir_dataclass
class GeneratorState(NonTensorObj):
    name: str
    device: torch.device

    def get_name(self) -> str:
        return self.name

    def codegen_reference(self, writer: IndentedBuffer | None = None) -> str:
        return self.name


@ir_dataclass
class OpaqueObjectState(NonTensorObj):
    """
    Represents an opaque object (e.g., ProcessGroup) that is passed through
    as a graph input. Similar to GeneratorState, this wraps the object with
    its placeholder name so codegen can reference it properly.
    """

    name: str
    value: Any  # The actual opaque object (for reference, not used in codegen)

    def get_name(self) -> str:
        return self.name

    def codegen_reference(self, writer: IndentedBuffer | None = None) -> str:
        return self.name


class _CollectiveKernel(FallbackKernel):
    def should_allocate(self) -> bool:
        return False

    def has_side_effects(self) -> bool:
        return True

    def codegen_outputs(self) -> Sequence[Any]:
        # See NOTE: [special handling of all_reduce_coalesced_'s return value]
        # Collective lowerings such as batch_p2p_ops carry list returns as
        # mutation outputs, so empty `outputs` does not mean an empty return.
        if not self.outputs and isinstance(self.layout, MultiOutputLayout):
            return self.mutation_outputs
        return super().codegen_outputs()

    # This is identical to FallbackKernel.set_cpp_kernel(), minus the
    # part that checks against input aliasing and mutation.
    def set_cpp_kernel_name(self, cpp_kernel_name: str | None = None) -> None:
        if type(self.op_overload) is not torch._ops.OpOverload:
            raise AssertionError("Setting cpp kernel needs a valid op_overload")
        kernel = self.op_overload
        if cpp_kernel_name is not None:
            self.cpp_kernel_name = cpp_kernel_name
        else:
            self.cpp_kernel_name = kernel._schema.name

        self.ordered_kwargs_for_cpp_kernel = [
            x.name for x in kernel._schema.arguments if x.kwarg_only
        ]

    # NOTE: [In-Place Collective Safety]
    # Between the initiation and completion of an in-place collective, the
    # input buffers are subject to both volatile reads and volatile writes.
    # They must not be read, written to or reused by another kernel. To ensure
    # the constraints, we model collective -> wait_tensor as a two-step
    # mutation of the input buffers.
    @classmethod
    def create_inplace(
        cls,
        kernel: _OpOverloads,
        inputs: IRNode | list[IRNode],
        *args: Any,
        **kwargs: Any,
    ) -> None:
        with V.graph.fake_mode:
            result = cls.process_kernel(kernel, inputs, *args, **kwargs)
        tensor_args = result.tensor_args
        non_tensor_args = result.non_tensor_args
        unflatten_args = result.unflatten_args
        if result.unbacked_bindings:
            raise AssertionError(f"{kernel} {result.unbacked_bindings}")
        device = None
        for tensor_arg in tensor_args:
            if isinstance(tensor_arg, NonTensorObj):
                continue
            tensor_arg.realize()
            V.graph.mark_buffer_mutated(tensor_arg.get_name())
            if device is None:
                device = tensor_arg.get_device()
        if device is None:
            raise AssertionError(
                f"In-place collective {kernel} requires at least one tensor "
                f"argument; got only non-tensor IR nodes."
            )
        packed = cls(
            NoneLayout(device=device),
            kernel,
            tensor_args,
            non_tensor_args,
            unflatten_args,
        )

        inps = pytree.tree_leaves(inputs)
        packed.mutation_outputs.extend(
            [MutationOutput(NoneLayout(device=device), buf, packed) for buf in inps]
        )

        # For inplace collective ops, the input is guaranteed to be alias of the returned value of op.
        packed.alias_names.extend([inp.get_name() for inp in inps])
        if "out" in kwargs:
            packed.mutation_outputs.append(
                MutationOutput(NoneLayout(device=device), kwargs["out"], packed)
            )
            # For out-variant collective ops, the `out=` arg is guaranteed to be alias of the returned value of op.
            packed.alias_names.append(kwargs["out"].get_name())

    # NOTE: [Out-of-Place Collective Safety]
    # Between the initiation and completion of an out-of-place collective:
    #
    # Input buffers:
    # - Are subject to volatile reads
    # - Can be read by another kernel
    # - Must not be written to or reused by another kernel
    #
    # Output buffers:
    # - Are subject to volatile writes
    # - Must not be read, written to or reused by another kernel
    #
    # To ensure the safety of input buffers without sacrificing read
    # availability, we add input buffers as read deps of wait_tensor kernels.
    #
    # To ensure the safety of output buffers, we model wait_tensor as a
    # mutation to the output buffer. Note we also assumes the user program being
    # correct and the output buffer is not consumed by kernels other than
    # wait_tensor.
    #
    # TODO(yifu): add a pre-grad pass to validate the correctness of collective
    # usage in the user program.
    @classmethod
    def create_out_of_place(
        cls,
        kernel: _OpOverloads,
        inputs: TensorBox | list[TensorBox],
        *args: Any,
        **kwargs: Any,
    ) -> list[MultiOutput] | _CollectiveKernel:
        with V.graph.fake_mode:
            result = cls.process_kernel(kernel, inputs, *args, **kwargs)
        example_output = result.example_output
        tensor_args = result.tensor_args
        non_tensor_args = result.non_tensor_args
        unflatten_args = result.unflatten_args
        if result.unbacked_bindings:
            raise AssertionError(f"{kernel}, {result.unbacked_bindings}")
        for tensor_arg in tensor_args:
            if not isinstance(tensor_arg, TorchBindObject):
                tensor_arg.realize()

        if isinstance(example_output, list):
            device = cls.find_device(tensor_args, example_output)
            if device is None:
                raise AssertionError("Expected device is not None")
            packed = cls(
                MultiOutputLayout(device=device),
                kernel,
                tensor_args,
                non_tensor_args,
                unflatten_args,
            )
            packed.outputs = [
                MultiOutput(
                    cls.tensor_to_layout(tensor),
                    packed,
                    [(list, i)],
                )
                for i, tensor in enumerate(example_output)
            ]
            for buf, tensor in zip(packed.outputs, example_output):
                if config.assume_unaligned_fallback_output or not tensor_is_aligned(
                    tensor
                ):
                    V.graph.unaligned_buffers.add(buf.name)  # type: ignore[arg-type]
            return packed.outputs
        else:
            packed = cls(
                cls.tensor_to_layout(example_output),
                kernel,
                tensor_args,
                non_tensor_args,
                unflatten_args,
            )
            if config.assume_unaligned_fallback_output or not tensor_is_aligned(
                example_output
            ):
                V.graph.unaligned_buffers.add(packed.name)  # type: ignore[arg-type]
            packed.outputs = [packed]
            return packed


def _drop_shim_config(args: Sequence[Any]) -> Sequence[Any]:
    # The all_reduce C shims predate the optional config argument.
    if not V.graph.cpp_wrapper:
        return args
    *args, config = args
    if config is not None:
        raise NotImplementedError("cpp_wrapper does not support collective configs")
    return args


class _AllReduce_Kernel(_CollectiveKernel):
    def __init__(
        self,
        layout: OutputSpec,
        kernel: _OpOverloads,
        tensor_args: Sequence[IRNode],
        nontensor_args: Sequence[Any],
        unflatten_args: Callable[..., Any],
        kwargs: dict[str, Any] | None = None,
        *,
        unbacked_bindings: dict[sympy.Symbol, pytree.KeyPath] | None = None,
    ) -> None:
        super().__init__(
            layout,
            kernel,
            tensor_args,
            nontensor_args,
            unflatten_args,
            kwargs=None,
            unbacked_bindings=unbacked_bindings,
        )
        self.set_cpp_kernel_name("aoti_torch_cpu__c10d_functional_all_reduce_")

    def fill_non_provided_args(
        self, args: Sequence[Any], kwargs: dict[str, Any]
    ) -> Sequence[Any]:
        return _drop_shim_config(super().fill_non_provided_args(args, kwargs))

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        wrapper.include_extra_header("torch/csrc/inductor/aoti_torch/c/shim_cpu.h")
        wrapper.generate_extern_kernel_alloc(self)

        if isinstance(self.layout, Layout):
            self.codegen_size_asserts(wrapper)


class _AllReduceKernel(_CollectiveKernel):
    def __init__(
        self,
        layout: OutputSpec,
        kernel: _OpOverloads,
        tensor_args: Sequence[IRNode],
        nontensor_args: Sequence[Any],
        unflatten_args: Callable[..., Any],
        kwargs: dict[str, Any] | None = None,
        *,
        unbacked_bindings: dict[sympy.Symbol, pytree.KeyPath] | None = None,
    ) -> None:
        super().__init__(
            layout,
            kernel,
            tensor_args,
            nontensor_args,
            unflatten_args,
            kwargs=None,
            unbacked_bindings=unbacked_bindings,
        )
        self.set_cpp_kernel_name("aoti_torch_cpu__c10d_functional_all_reduce")

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        wrapper.include_extra_header("torch/csrc/inductor/aoti_torch/c/shim_cpu.h")
        wrapper.generate_extern_kernel_alloc(self)

        if isinstance(self.layout, Layout):
            self.codegen_size_asserts(wrapper)


class _WaitKernel(_CollectiveKernel):
    def __init__(
        self,
        layout: OutputSpec,
        kernel: _OpOverloads,
        tensor_args: Sequence[IRNode],
        nontensor_args: Sequence[Any],
        unflatten_args: Callable[..., Any],
        kwargs: dict[str, Any] | None = None,
        *,
        unbacked_bindings: dict[sympy.Symbol, pytree.KeyPath] | None = None,
    ) -> None:
        super().__init__(
            layout,
            kernel,
            tensor_args,
            nontensor_args,
            unflatten_args,
            kwargs=None,
            unbacked_bindings=unbacked_bindings,
        )
        self.set_cpp_kernel_name("aoti_torch_cpu__c10d_functional_wait_tensor")

    def codegen(self, wrapper: PythonWrapperCodegen) -> None:
        if (
            self.op_overload is torch.ops._c10d_functional.wait_tensors.default
            and V.graph.cpp_wrapper
        ):
            from .exc import CppWrapperCodegenError

            raise CppWrapperCodegenError(
                "_c10d_functional.wait_tensors is not supported with "
                "C++ wrapper/AOTInductor"
            )
        wrapper.include_extra_header("torch/csrc/inductor/aoti_torch/c/shim_cpu.h")
        wrapper.generate_extern_kernel_alloc(self)

        if isinstance(self.layout, Layout):
            self.codegen_size_asserts(wrapper)

    def get_volatile_reads(self) -> Sequence[IRNode]:
        volatile_reads: list[IRNode] = []
        for inp in pytree.tree_leaves(self.inputs):
            if not isinstance(inp, IRNode):
                raise AssertionError("Expected isinstance(inp, IRNode)")
            volatile_reads.extend(self._get_volatile_reads(inp))
        return volatile_reads

    @staticmethod
    def _get_volatile_reads(inp: IRNode) -> Sequence[IRNode]:
        if not isinstance(inp, IRNode):
            raise AssertionError("Expected isinstance(inp, IRNode)")
        if isinstance(inp, _CollectiveKernel):
            # Out-of-place single-output
            i = inp.inputs[0]
            if not isinstance(i, IRNode):
                raise AssertionError(type(i))
            return [i]
        elif isinstance(inp, MultiOutput):
            # This can be two things:
            # 1. Out-of-place multi-output coll
            # 2. In-place coll with inputs coming from another MultiOutput
            coll = inp.inputs[0]
            # Case 1
            if isinstance(coll, _CollectiveKernel):
                _, idx = inp.indices[0]

                return [coll.inputs[idx]]
            # Case 2
            return []
        else:
            # In-place requires no additional deps handling for volatile
            # reads since the inputs are mutated.
            return []

    @classmethod
    def create_wait(
        cls, kernel: _OpOverloads, inp: TensorBox | list[TensorBox]
    ) -> None:
        with V.graph.fake_mode:
            result = cls.process_kernel(kernel, inp)
        if result.unbacked_bindings:
            raise AssertionError(f"{kernel} {result.unbacked_bindings}")
        inps = pytree.tree_leaves(inp)
        if not inps:
            raise AssertionError(f"{kernel} requires at least one tensor")
        device = inps[0].get_device()
        packed = cls(
            NoneLayout(device=device),
            kernel,
            result.tensor_args,
            result.non_tensor_args,
            result.unflatten_args,
        )
        packed.mutation_outputs.extend(
            MutationOutput(NoneLayout(device=device), tensor, packed) for tensor in inps
        )

    def get_read_writes(self) -> dependencies.ReadWrites:
        read_writes = super().get_read_writes()
        # See [Out-of-Place Collective Safety].
        volatile_reads = self.get_volatile_reads()
        for vr in volatile_reads:
            read_writes.reads.add(dependencies.StarDep(vr.get_name()))
        return read_writes


# NB: relationals reach constant_args via ShapeAsConstantBuffer and need symbol
# scanning even though codegen_switch, rather than val_to_arg_str, emits them.
def maybe_free_unbacked_symbols(s: object) -> OrderedSet[Symbol]:
    if isinstance(s, (SymTypes, sympy.Basic)):
        # This branch should be impossible in return position
        return free_unbacked_symbols(s)
    elif isinstance(s, (tuple, list)):
        r = OrderedSet[sympy.Symbol]()
        for t in s:
            r |= maybe_free_unbacked_symbols(t)
        return r
    elif isinstance(s, torch.Tensor):
        # This branch is impossible in constant-args position
        return free_unbacked_symbols(s)
    else:
        return OrderedSet()


def maybe_free_symbols(s: object) -> OrderedSet[Symbol]:
    if isinstance(s, (SymTypes, sympy.Basic)):
        # This branch should be impossible in return position
        return free_symbols(s)
    elif isinstance(s, (tuple, list)):
        r = OrderedSet[sympy.Symbol]()
        for t in s:
            r |= maybe_free_symbols(t)
        return r
    elif isinstance(s, torch.Tensor):
        # This branch is impossible in constant-args position
        return free_symbols(s)
    else:
        return OrderedSet()


def assign_origin_node(result: Any, n: torch.fx.Node) -> None:
    # This is not complete, but it doesn't have to be: origin_node
    # tracking is best effort.  The logic here critically relies on direct
    # TensorBox -> StorageBox denoting a non-view; we don't bother trying
    # to get views to work.  Feel free to add any extra cases as needed.
    #
    # Note: we can't YOLO tree_map over this result, because if there are
    # buffers or a view involved, we might not be able to validly assign
    # the origin_node here.
    if isinstance(result, TensorBox) and isinstance(result.data, StorageBox):
        if isinstance(result.data.data, Loops):
            result.data.data._post_init_setattr("origin_node", n)
        elif isinstance(result.data.data, Buffer):
            result.data.data._post_init_setattr("origin_node", n)
            if isinstance(result.data.data, ComputedBuffer) and isinstance(
                result.data.data.data, Loops
            ):
                result.data.data.data._post_init_setattr("origin_node", n)
            # Not really multi-output, can straightforwardly recurse in
            elif (
                isinstance(result.data.data, MultiOutput)
                and not result.data.data.indices
            ):
                if isinstance(result.data.data.inputs[0], Buffer):
                    result.data.data.inputs[0]._post_init_setattr("origin_node", n)
