# mypy: allow-untyped-defs
from __future__ import annotations

import ast
import collections
import contextlib
import copy
import dataclasses
import functools
import itertools
import logging
import math
import operator
import os
import textwrap
from abc import abstractmethod
from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache
from typing import Any, cast, TYPE_CHECKING, TypeVar
from typing_extensions import override

import sympy
from sympy.printing.precedence import PRECEDENCE

import torch
import torch._logging
import torch.utils._pytree as pytree
from torch._dynamo.device_interface import get_interface_for_device
from torch._dynamo.utils import identity, preserve_rng_state
from torch._prims_common import is_integer_dtype, type_to_dtype
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import (
    CeilDiv,
    FloorDiv,
    Max,
    Min,
    Mod,
    ModularIndexing,
    TruncToFloat,
    TruncToInt,
)
from torch.utils._triton import (
    get_triton_version,
    has_triton_cpu_backend,
    has_triton_package,
    has_triton_stable_tma_api,
)

from ...utils._sympy.symbol import (
    free_symbol_is_type,
    symbol_is_type,
    SymT,
    symt_to_block_prefix,
)
from ...utils._sympy.value_ranges import bound_sympy, ValueRanges
from .. import config, dependencies, ir, metrics, utils
from ..async_compile import AsyncCompile
from ..codecache import code_hash, get_path, PyCodeCache, write_atomic
from ..debug import set_kernel_post_grad_provenance_tracing
from ..kernel_configs import (
    KERNEL_CONFIG_API_VERSION,
    KernelDescriptor,
    KernelKind,
    version_mismatch,
)
from ..ops_handler import DefaultHandler
from ..runtime import triton_heuristics
from ..runtime.benchmarking import benchmarker
from ..runtime.hints import (
    AutotuneHint,
    DeviceProperties,
    get_warp_size,
    native_matmul_persistent_rblock,
    ReductionHint,
    TileHint,
    TRITON_MAX_BLOCK,
    TRITON_MAX_MIX_ORDER_XBLOCK,
    TRITON_MAX_RSPLIT,
    TritonMeta,
)
from ..runtime.runtime_utils import get_max_y_grid, next_power_of_2
from ..runtime.tiling import (
    block_to_prefix,
    get_axis_prefix,
    get_max_block,
    get_pointwise_prefixes,
    get_z_prefixes,
    is_reduction_prefix,
    is_z_prefix,
)
from ..scheduler import (
    BaseSchedulerNode,
    FusedExternTritonKernelSchedulerNode,
    FusedSchedulerNode,
    Scheduler,
    SchedulerNode,
)
from ..shape_propagation import get_broadcasted_shape
from ..stream_utils import (
    coor_benchmark_device_idx,
    coor_device_str,
    get_raw_stream_name,
)
from ..utils import (
    _descriptor_shape_fits_in_int32,
    _TDM_SUPPORTED_DTYPES,
    _TMA_SUPPORTED_DTYPES,
    cache_on_self,
    DelayReplaceLine,
    device_supports_fp64,
    get_bounds_index_expr,
    get_fused_kernel_name,
    get_kernel_metadata,
    is_welford_reduction,
    Placeholder,
    prefix_is_pointwise,
    prefix_is_reduction,
    sympy_dot,
    sympy_index_symbol,
    sympy_product,
    sympy_subs,
    TMA_ALIGNMENT,
    TRITON_FLOAT8_DTYPES,
    triton_type,
    triton_version_uses_attrs_dict,
    upcast_compute_type,
    use_gfx1250_descriptor_codegen,
)
from ..virtualized import _ops as ops, ReductionType, StoreMode, V
from ..wrapper_benchmark import get_kernel_category_by_source_code
from .block_analysis import BlockPatternMatcher
from .common import (
    ArgName,
    BackendFeature,
    ConstexprArg,
    CSE,
    CSEVariable,
    DeferredLine,
    IndentedBuffer,
    InplacedBuffer,
    is_buffer_removed,
    OpOverrides,
    PythonPrinter,
    RemovedArg,
    SizeArg,
    TensorArg,
    WorkspaceArg,
    WorkspaceZeroMode,
)
from .simd import (
    apply_grid_split_kernel_kwargs,
    constant_repr,
    DerivedIterationRangesRoot,
    IterationRanges,
    IterationRangesEntry,
    IterationRangesRoot,
    PartialAccumulate,
    SIMDKernel,
    SIMDScheduling,
)
from .simd_kernel_features import tiling_scores_suggest_inner_reduction
from .triton_utils import (
    config_of,
    equal_1_arg_indices,
    is_unaligned_buffer_name,
    select_tile_hint,
    should_unwrap_unspec_arg,
    signature_to_meta,
    triton_meta_device_props,
    use_block_ptr_enabled,
    use_uint8_triton_storage_for_cuda_float8_e4m3fn,
)
from .wrapper import SymbolicCallArg


if TYPE_CHECKING:
    from types import ModuleType

    from torch._inductor.dtype_propagation import DtypePropagationOpsHandler
    from torch.fx.experimental.symbolic_shapes import ShapeEnv, SympyBoolean

    from ..ir import IRNode
    from ..utils import VarRanges
    from .common import BlockShapeType
    from .simd_kernel_features import SIMDKernelFeatures

    _T = TypeVar("_T")

log = logging.getLogger(__name__)
perf_hint_log = torch._logging.getArtifactLogger(__name__, "perf_hints")
schedule_log = torch._logging.getArtifactLogger(__name__, "schedule")
fusion_log = torch._logging.getArtifactLogger(__name__, "fusion")
async_compile = AsyncCompile()

TRITON_MAX_TENSOR_DESCRIPTOR_DIMS = 5


def get_triton_reduction_function(reduction_type):
    use_helper = reduction_type in ("any", "max", "min", "prod", "fmax")
    module = "triton_helpers" if use_helper else "tl"
    if reduction_type in ("max", "min", "fmax"):
        strict = (
            "_strict"
            if config.strict_signed_zero and reduction_type in ("max", "min")
            else ""
        )
        return f"{module}.{reduction_type}2{strict}"
    else:
        return f"{module}.{reduction_type}"


def is_sympy_integer_like(expr: object):
    """
    Is this expression a Sympy Integer or is it an integer sympy Expr
    containing no free symbols. The latter case can happen with Identity expr.
    """
    if not isinstance(expr, sympy.Expr):
        return False
    return isinstance(expr, sympy.Integer) or (
        expr.is_integer and len(expr.free_symbols) == 0
    )


_MASK_RELATIONS: dict[str, Callable[..., SympyBoolean]] = {
    "lt": sympy.Lt,
    "le": sympy.Le,
    "gt": sympy.Gt,
    "ge": sympy.Ge,
}


def _mask_index_expr(arg: Any) -> sympy.Expr | None:
    if isinstance(arg, TritonCSEVariable):
        if arg.dtype not in (torch.int32, torch.int64):
            return None
        return arg.index_expr
    if isinstance(arg, bool):
        return None
    if isinstance(arg, int | sympy.Integer):
        return sympy.Integer(arg)
    if isinstance(arg, sympy.Expr) and arg.is_integer is True:
        return arg
    return None


def _index_expr_fits_in_int32(expr: sympy.Expr) -> bool:
    sizevars = V.graph.sizevars
    expr = sympy.expand(sizevars.remove_precomputed_replacements(expr), identity=True)
    shape_ranges = sizevars.shape_env.var_to_range
    var_ranges = dict(shape_ranges)
    try:
        for var, size in V.kernel.var_ranges().items():
            upper = bound_sympy(Max(size - 1, 0), shape_ranges).upper
            var_ranges[var] = ValueRanges(0, upper)
        bounds = bound_sympy(expr, var_ranges)
    except (NotImplementedError, TypeError, ValueError):
        return False
    int32 = torch.iinfo(torch.int32)
    return (
        sympy.Ge(bounds.lower, int32.min) is sympy.true
        and sympy.Le(bounds.upper, int32.max) is sympy.true
    )


def _simplify_index_with_mask_axioms(
    index: sympy.Expr,
    var_ranges: VarRanges,
    mask_axioms: tuple[SympyBoolean, ...],
) -> sympy.Expr:
    if not mask_axioms or sympy.false in mask_axioms:
        return index
    simplified_index = V.graph.sizevars.simplify_with_ranges(
        index, var_ranges, mask_axioms
    )
    # A mask may prove that an address is constant only on active lanes.
    # Retain the masked address instead of selecting the unmasked constant-load path.
    if is_sympy_integer_like(simplified_index):
        return index
    return simplified_index


def _materialize_trunc_to_float_expr(
    expr: sympy.Expr, dtype: torch.dtype
) -> sympy.Expr:
    if not dtype.is_floating_point or not expr.has(TruncToInt):
        return expr

    # Preserve float truncation semantics when materializing symbolic scalars
    # into floating tensors. Casting to the kernel index dtype first can
    # overflow before the requested floating-point conversion happens. Only
    # rewrite truncations that are already participating in floating-point
    # computation; integer subexpressions and predicates must keep exact
    # integer semantics until the final materialization cast.
    if expr.func is TruncToInt:
        return TruncToFloat(*expr.args)

    def is_predicate_expr(node: sympy.Basic) -> bool:
        return bool(
            getattr(node, "is_Boolean", False) or getattr(node, "is_Relational", False)
        )

    def rewrite_float_subexpr(node: sympy.Expr) -> sympy.Expr:
        if not node.has(TruncToInt):
            return node
        if node.func is TruncToInt:
            return TruncToFloat(*node.args)
        if is_predicate_expr(node) or node.is_integer:
            return node

        new_args = tuple(
            rewrite_float_subexpr(arg)
            if isinstance(arg, sympy.Expr) and not is_predicate_expr(arg)
            else arg
            for arg in node.args
        )
        if new_args == node.args:
            return node
        return node.func(*new_args)

    return rewrite_float_subexpr(expr)


class OpDtypeSupport:
    """
    Some Triton ops such as libdevice and tl.math only support float32 and float64.
    This class records which dtypes are supported by specific IR ops.
    """

    supported_dtypes: dict[str, OrderedSet[torch.dtype]] = {}
    convert_outputs: dict[str, bool] = {}

    @classmethod
    def register_upcast(cls, func: Callable[..., str], convert_output: bool) -> None:
        op_name = func.__name__
        cls.supported_dtypes[op_name] = OrderedSet([torch.float32, torch.float64])
        cls.convert_outputs[op_name] = convert_output


@lru_cache(None)
def gen_attr_descriptor_import() -> str:
    """
    import AttrsDescriptor if the triton version is new enough to have this
    class defined.
    """
    if not has_triton_package():
        return ""

    import triton.compiler.compiler

    # Note: this works because triton.compiler.compiler imports AttrsDescriptor from triton.backends.compiler
    # When support for the legacy AttrsDescriptor is removed then this import path should be changed.
    if hasattr(triton.compiler.compiler, "AttrsDescriptor"):
        return "from triton.compiler.compiler import AttrsDescriptor"
    else:
        return ""


class TritonSymbols:
    """
    Stores sympy.Symbol instances and constants associated with triton codegen.
    """

    reduction_types = OrderedSet([SymT.R0_INDEX, SymT.R1_INDEX, SymT.R2_INDEX])
    block_types = OrderedSet(
        [SymT.XBLOCK, SymT.YBLOCK, SymT.Z0_BLOCK, *reduction_types]
    )

    block_sizes = {
        symt: sympy.Symbol(
            f"{symt_to_block_prefix(symt)}BLOCK", integer=True, positive=True
        )
        for symt in block_types
    }

    @classmethod
    def get_block_shape(cls, expr: sympy.Expr) -> Sequence[int | str]:
        # return block shape of sympy Expression
        # e.g.,
        # tmp13 = y1
        # tmp14 = x0 - tmp13
        #
        # get_block_shape(y1) = (YBLOCK,1,1)
        # get_block_shape(x0-tmp13) = (YBLOCK,XBLOCK,1)

        expr_shape: BlockShapeType = ()
        expr_vars = expr.free_symbols
        for var in expr_vars:
            if symbol_is_type(var, SymT.TMP):
                cse_var = V.kernel.cse.varname_map[var.name]
                var_shape = tuple(cse_var.shape)
            elif symbol_is_type(
                var,
                (
                    SymT.UNBACKED_INT,
                    SymT.SIZE,
                    SymT.PRECOMPUTED_SIZE,
                    SymT.INDEX,
                    SymT.FLOAT,
                    SymT.UNBACKED_FLOAT,
                ),
            ):
                var_shape = ()
            else:
                node = V.kernel.range_tree_nodes.get(var)
                if node is None:
                    raise AssertionError(f"Unregistered range symbol: {var.name}")
                tree = node.root
                ndim = V.kernel.triton_tensor_ndim()
                shape = ["1"] * ndim
                if tree.tensor_dim is None:
                    # tree has no tensor dimension (e.g. no_x_dim mode),
                    # treat as scalar
                    var_shape = ()
                else:
                    shape[tree.tensor_dim] = str(cls.get_block_size(tree))
                    var_shape = tuple(shape)

            # Union current variable shape
            expr_shape = get_broadcasted_shape(expr_shape, var_shape)

        if expr_shape is None:
            raise AssertionError("expr_shape must not be None")

        return expr_shape

    @classmethod
    def get_block_size(cls, tree: IterationRanges) -> sympy.Expr:
        return tree.root.block_size()

    @classmethod
    def get_block_offset(cls, tree: IterationRanges) -> sympy.Expr:
        return tree.root.block_offset()

    @staticmethod
    def get_block_size_symbol(tree: IterationRanges) -> sympy.Expr:
        """Return the configuration symbol, without derived lane geometry."""
        return IterationRangesRoot.block_size(tree.root)

    @staticmethod
    def get_block_offset_symbol(tree: IterationRanges) -> sympy.Expr:
        """Return the loop offset symbol, before derived divisions are applied."""
        return IterationRangesRoot.block_offset(tree.root)

    @classmethod
    def mask_name_for_symbol(
        cls, kernel: TritonKernel, symbol: sympy.Symbol
    ) -> str | None:
        # Prefer the owning range-tree entry when one exists instead of
        # reconstructing xmask/rmask from the symbol prefix.
        if (node := kernel.range_tree_nodes.get(symbol)) is not None:
            return node.root.mask_name()
        prefix = get_axis_prefix(symbol.name)
        return f"{prefix}mask" if prefix is not None else None

    @classmethod
    def is_reduction_index_symbol(
        cls, kernel: TritonKernel, symbol: sympy.Symbol
    ) -> bool:
        if (node := kernel.range_tree_nodes.get(symbol)) is not None:
            return node.root.is_reduction
        return is_reduction_prefix(get_axis_prefix(symbol.name) or "")

    @classmethod
    def has_reduction_index_symbol(cls, kernel: TritonKernel, expr: sympy.Expr) -> bool:
        """Return whether any symbol in a composite block shape is reduction-owned."""
        return any(
            cls.is_reduction_index_symbol(kernel, symbol)
            for symbol in expr.free_symbols
        )


def _reduction_start_offset() -> sympy.Expr:
    if V.kernel.split_as_grid_reduction is not None:
        return sympy.Symbol("rsplit_start", integer=True, nonnegative=True)
    return sympy.Integer(0)


# Note [Reduction run loads]
# In a persistent mix-order kernel, a load like scale[x, r0 // 128] has the same
# address for each run of 128 reduction elements. Instead of the full-width load
# (the gather), we load one value per run at the run index tl.arange(0, runs) and
# expand it to the gather's shape, so consumers are unchanged. Masks and
# dependencies come from the original IndexingOptions. Loads that indexing()
# already broadcast keep the gather.
#
# Triton does not narrow these loads itself: it loads every lane and stages the
# tile through shared memory. The closed triton-lang/triton#11530 proposed
# narrowing loads that are invariant along a whole dimension, which excludes runs.
#
# A100 (SM80) is the oldest GPU measured. The limits below were tuned on B200.
_RUN_LOAD_MIN_CC = 80
# Rows wider than this caused register spills and slowdowns.
_RUN_LOAD_MAX_WIDTH = 8192
# The minimum run length is 2 for 32-bit or wider types, 8 for BF16/FP16 upcast to
# FP32, and 16 for other narrower types, which are expanded in their own type.
_RUN_LOAD_MIN_RUN = 2
_RUN_LOAD_MIN_RUN_16BIT_FLOAT = 8
_RUN_LOAD_MIN_RUN_NARROW = 16


def _run_load_min_run(dtype: torch.dtype) -> int:
    upcast = config.triton.codegen_upcast_to_fp32
    if upcast and dtype in (torch.bfloat16, torch.float16):
        return _RUN_LOAD_MIN_RUN_16BIT_FLOAT
    if dtype.itemsize < 4:
        return _RUN_LOAD_MIN_RUN_NARROW
    return _RUN_LOAD_MIN_RUN


@dataclasses.dataclass(frozen=True)
class ReductionRunLoad:
    """A run load reads one value per run at index_str into a load_shape block.
    expand() repeats values run_length times to rebuild shape, the gather's shape."""

    index_str: str
    load_shape: Sequence[int | str]
    run_length: int
    shape: Sequence[int | str]

    def expand(self, value: str) -> str:
        """Repeat each loaded value run_length times along the last dimension."""
        runs_shape = ", ".join(map(str, [*self.load_shape, self.run_length]))
        new_axis = ", ".join([":"] * len(self.load_shape) + ["None"])
        return (
            f"tl.reshape(tl.broadcast_to({value}[{new_axis}], [{runs_shape}]), "
            f"[{', '.join(map(str, self.shape))}])"
        )


@dataclasses.dataclass
class IndexingOptions:
    index_str: str
    mask_vars: OrderedSet[str]
    expand_str: str | None
    _has_rindex: bool
    index: sympy.Expr
    expand_shape: Sequence[int | str] | None
    reduction_axes_omitted: bool = False

    def has_mask(self) -> bool:
        return bool(self.mask_vars)

    def has_indirect(self) -> bool:
        return free_symbol_is_type(self.index, SymT.TMP)

    def has_rindex(self) -> bool:
        return self._has_rindex

    def has_tmpmask(self) -> bool:
        return any(str(mask).startswith("tmp") for mask in self.mask_vars)

    def load_block_shape(self) -> Sequence[int | str]:
        """Return the block shape of tl.load(ptr + index_str)."""
        # Use expand_shape when indexing() set it. Otherwise infer the shape from
        # the index's variables, since a constant mask can hide it.
        return self.expand_shape or TritonSymbols.get_block_shape(self.index)

    def has_rmask(self) -> bool:
        # Outside the reduction loop we ignore reduction-tree masks, matching
        # the set of axes that indexing generation treats as active.
        return any(
            isinstance(mask, str) and tree.is_reduction and tree.owns_mask(mask)
            for tree in V.kernel.active_range_trees()
            for mask in self.mask_vars
        )

    @property
    def mask_str(self) -> str:
        # The sorted call is added to make sure the order is still
        # deterministic if self.mask_vars contains mix of string
        # and TritonCSEVariable
        return (
            " & ".join(sorted(map(str, self.mask_vars))) if self.mask_vars else "None"
        )


@dataclasses.dataclass
class BlockDescriptorOptions:
    """
    This is a base class that describes a block descriptor used in Triton kernels.
    It can be used to create either a tensor descriptor (with TensorDescriptorOptions)
    or a block pointer (with BlockPtrOptions).
    """

    params: BlockParameters
    constant_offset: sympy.Expr
    order: list[int]
    mask_vars: OrderedSet[str]
    broadcast_shape: Sequence[sympy.Expr]
    broadcasting_dims: list[bool]
    final_shape: Sequence[sympy.Expr]
    # If the BlockParameters have been sorted using a particular stride order
    # transpose load / store blocks at runtime using the information in
    # stride_sorter.
    stride_sorter: BlockParameters.StrideSorter
    _boundary_check: list[int] | None = None
    # Can we safely lift the constructor
    # to the top of the kernel?
    can_lift: bool = False

    @property
    def shape(self) -> list[sympy.Expr]:
        return self.params.shape

    @property
    def block_shape(self) -> list[sympy.Expr]:
        return self.params.block_shape

    @property
    def strides(self) -> list[sympy.Expr]:
        return self.params.strides

    @property
    def offsets(self) -> list[sympy.Expr]:
        return self.params.offsets

    @classmethod
    def create(
        cls,
        *,
        params: BlockParameters,
        constant_offset: sympy.Expr,
        range_trees: list[IterationRangesRoot],
        mask_vars: OrderedSet[str],
        max_block_fn: Callable[[str], int],
        stride_sorter_cls: type[BlockParameters.StrideSorter],
        can_lift: bool = False,
    ) -> BlockDescriptorOptions:
        """Helper to create a BlockDescriptorOptions instance"""

        sizevars = V.graph.sizevars

        def lookup_size(exprs: Iterable[sympy.Expr]) -> list[sympy.Expr]:
            return [sizevars.lookup_precomputed_size(expr) for expr in exprs]

        # Look up precomputed sizes
        params.shape = lookup_size(params.shape)
        params.strides = lookup_size(params.strides)

        # Strip out dimensions of size 1.
        # Size 1 dimensions are redundant since the triton kernel shape
        # will be e.g. [YBLOCK, XBLOCK], so tl.reshape would just remove these
        # dimensions anyway
        singleton_dims = [
            sizevars.statically_known_equals(dim, 1) for dim in params.block_shape
        ]
        if all(singleton_dims):
            # Handle a pure singletons, e.g. [1, 1]
            singleton_dims[-1] = False

        # Drop singleton dimensions from the block descriptor.
        params = params.remove_dims(singleton_dims)

        # Compute the final shape, adjusting for special kernel types.
        final_shape = [TritonSymbols.get_block_size(tree) for tree in range_trees]
        if V.kernel.no_x_dim:
            # x carries no tensor dim. It is not necessarily first: a split-as-grid
            # kernel keeps y/z tensor dims for the dims it did not reduce.
            x_positions = [
                idx for idx, tree in enumerate(range_trees) if tree.prefix == "x"
            ]
            if len(x_positions) != 1:
                raise AssertionError(
                    f"expected exactly one 'x' range tree, got "
                    f"{[tree.prefix for tree in range_trees]}"
                )
            final_shape.pop(x_positions[0])

        # Check to see which of the final shape dimensions are included in this parameter
        # e.g. if block shape is [XBLOCK // 2, XBLOCK % 2], but the kernel shape
        # is [XBLOCK, R0_BLOCK], we need to expand the final shape to add reduction dims.
        # We do this before broadcasting dimensions are removed so that the check
        # below that compares the number of included dimensions to the kernel numels
        # is correct
        included_final_shape_dims = OrderedSet()
        for expr in params.block_shape:
            if isinstance(expr, sympy.Expr):
                for sym in expr.free_symbols:
                    sym_str = str(sym).lower()
                    if prefix_is_reduction(sym_str) or prefix_is_pointwise(sym_str):
                        included_final_shape_dims.add(sym)

        reduction_ndim = V.kernel.num_reduction_dims
        if (
            not V.kernel.inside_reduction
            and len(included_final_shape_dims) == len(V.kernel.numels) - reduction_ndim
            and V.kernel.features.is_reduction()
        ):
            # Need to expand rank to match the rank used inside the reduction loop
            final_shape += [sympy.S.One] * reduction_ndim

        # Maybe reorder dimensions based on strides
        # with tl.trans applied at load / store time
        params, stride_sorter = params.maybe_sort_with_stride_order(
            stride_sorter_cls=stride_sorter_cls, shape_env=V.graph._shape_env
        )

        # Strip out dimensions of stride 0.
        # These will be restored with tl.broadcast_to.
        broadcasting_dims = [
            sizevars.statically_known_equals(stride, 0) for stride in params.strides
        ]

        # Record the post-broadcast shape before broadcasting dims are removed.
        # The pre-broadcast shape is identical to this, except broadcasting dims are
        # replaced with 1.
        broadcast_shape = params.block_shape

        # Drop broadcasting dims from the block descriptor.
        params = params.remove_dims(broadcasting_dims)

        try:
            # Get permutation to sort strides in ascending order.
            # This is used as the order argument for the block descriptor.
            order = utils.argsort_sym(V.graph._shape_env, params.strides)
        except AssertionError:
            # Symbolic shapes, failed to evaluate comparison expression
            order = list(reversed(range(len(params.strides))))

        result = cls(
            params=params,
            constant_offset=V.graph.sizevars.lookup_precomputed_size(constant_offset),
            order=order,
            mask_vars=mask_vars,
            final_shape=final_shape,
            broadcast_shape=broadcast_shape,
            broadcasting_dims=broadcasting_dims,
            stride_sorter=stride_sorter,
            can_lift=can_lift,
        )
        result.compute_boundary_check(max_block_fn, range_trees)
        return result

    def remove_roffsets(self, expr: sympy.Expr) -> sympy.Expr:
        replacement = _reduction_start_offset()
        return sympy_subs(
            expr,
            {
                TritonSymbols.get_block_offset_symbol(tree): replacement
                for tree in V.kernel.range_trees
                if tree.is_reduction
            },
        )

    def compute_boundary_check(
        self,
        max_block_fn: Callable[[str], int],
        range_trees: list[IterationRangesRoot],
    ) -> None:
        """List of indices to pass to tl.load(boundary_check=...)"""
        sizevars = V.graph.sizevars

        # Substitute maximum block sizes in shape expressions.
        # This works in multiple_of checks because block sizes are powers of 2.
        block_to_max: dict[sympy.Expr, Any] = {
            TritonSymbols.get_block_size_symbol(t): max_block_fn(t.prefix)
            for t in range_trees
        }

        # Also see Note: Constant mask optimisation
        # if ynumel / YBLOCK > max_ygrid, then the z dimension is used to handle
        # the remaining programs that cannot fit into the y dimension. This means
        # it's possible that more than the required number of programs are launched,
        # possibly leading to out-of-bounds accesses. So even if ynumel divides YBLOCK,
        # boundary checking is required in the dimensions that are based on YBLOCK
        # e.g. for [YBLOCK // 16, YBLOCK, XBLOCK] dimensions 0 and 1 need boundary
        # checks when max_ygrid is exceeded.
        needs_overflow_grid = any(map(V.kernel.needs_yz_grid_overflow, range_trees))
        self._boundary_check = [
            idx
            for idx in range(len(self.shape))
            if (
                not sizevars.statically_known_equals(self.strides[idx], sympy.S.Zero)
                and (
                    (
                        needs_overflow_grid
                        and TritonSymbols.block_sizes[SymT.YBLOCK]
                        in self.block_shape[idx].free_symbols
                    )
                    or (
                        not sizevars.statically_known_multiple_of(
                            self.shape[idx], self.block_shape[idx]
                        )
                        and not sizevars.statically_known_multiple_of(
                            self.shape[idx],
                            sympy_subs(self.block_shape[idx], block_to_max),
                        )
                    )
                )
                and not (
                    V.kernel.no_x_dim
                    and self.block_shape[idx] == TritonSymbols.block_sizes[SymT.XBLOCK]
                )
            )
        ]

    def boundary_check(self) -> list[int]:
        if self._boundary_check is None:
            raise AssertionError("_boundary_check must be set")
        return self._boundary_check

    def has_indirect(self) -> bool:
        return False  # block_ptr can't do indirect indexing

    def has_rindex(self) -> bool:
        return any(
            TritonSymbols.has_reduction_index_symbol(
                cast("TritonKernel", V.kernel), expr
            )
            for expr in self.block_shape
        )

    def has_rmask(self) -> bool:
        return self.has_rindex()

    def has_tmpmask(self) -> bool:
        return False  # block_ptr can't do indirect indexing

    def has_mask(self) -> bool:
        return bool(self.boundary_check())

    def codegen_broadcast_and_reshape(
        self,
        value: str,
        initial_shape: Sequence[sympy.Expr],
        final_shape: Sequence[sympy.Expr],
        allow_implicit: bool,
        for_store: bool,
    ) -> tuple[str, Sequence[sympy.Expr | int | str]]:
        """
        Generate a broadcast and a reshape for the block descriptor.
        This restores stride-0 dimensions which were removed from the block descriptor.

        Transposes are also applied to the input using self.stride_sorter:
        if for_store is True:
            - First Broadcast the value. Since self.broadcast_shape is stored in
            descending stride order, it must be reverted to the original order
            since the input value does not have dims with descending strides
            - After, transpose the broadcasted value so that dimensions are in
            descending stride order
            - Finally reshape to the block shape
        else (for load):
            - First broadcast the value to self.broadcast_shape (strides are descending)
            - Then transpose the value so that dimensions no longer have descending strides
            - Finally reshape the block to the final kernel tile shape
        """
        current_shape: Sequence[sympy.Expr | int | str] = initial_shape

        def apply_reshape(
            value: str,
            old_shape: Sequence[sympy.Expr | int | str],
            new_shape: Sequence[sympy.Expr | int | str],
        ) -> str:
            nonlocal current_shape
            result = triton_reshape(value, old_shape, new_shape)
            if triton_shape_dims(old_shape) != triton_shape_dims(new_shape):
                current_shape = new_shape
            return result

        broadcast_shape = self.broadcast_shape
        broadcasting_dims = self.broadcasting_dims

        # If the block parameters have been sorted by descending strides,
        # permute the broadcasting parameters so that they are compatible
        # with the value being stored. This is because the dimensions
        # of the value being stored are not sorted in descending stride order,
        # but the broadcasting parameters are based on the dims in sorted order
        if for_store:
            broadcast_shape = self.stride_sorter.revert(self.broadcast_shape)
            broadcasting_dims = self.stride_sorter.revert(self.broadcasting_dims)

        # Reshape to add singletons.
        z0_block_sym = TritonSymbols.block_sizes[SymT.Z0_BLOCK]
        has_sliced_z0 = (
            isinstance(self, TensorDescriptorOptions)
            and self.sliced_base_offset is not None
        )
        pre_broadcast_shape = [
            sympy.S.One
            if is_broadcasting
            or (has_sliced_z0 and not for_store and dim == z0_block_sym)
            else dim
            for dim, is_broadcasting in zip(broadcast_shape, broadcasting_dims)
        ]
        value = apply_reshape(value, initial_shape, pre_broadcast_shape)

        implicit_broadcast_shape = pre_broadcast_shape
        if (
            not self.stride_sorter.is_identity
            and not for_store
            and len(pre_broadcast_shape) == len(final_shape)
        ):
            # If all we need to do is transpose to match the final shape
            # with implicit broadcasting then we don't need an explicit broadcast
            # unless the caller requests it. So just test implicit broadcast support
            # with the transposed pre broadcast shape
            implicit_broadcast_shape = self.stride_sorter.revert(pre_broadcast_shape)

        # Broadcast singletons.
        # For loads, we can often implicitly broadcast singleton dimensions.
        # We need an explicit broadcast for stores, or if the final reshape does more
        # than add singletons.
        sizevars = V.graph.sizevars
        supports_implicit_broadcast = allow_implicit and (
            len(implicit_broadcast_shape) == len(final_shape)
            and all(
                sizevars.statically_known_equals(pre_dim, 1)
                or sizevars.statically_known_equals(pre_dim, post_dim)
                for pre_dim, post_dim in zip(implicit_broadcast_shape, final_shape)
            )
        )

        if any(self.broadcasting_dims) and not supports_implicit_broadcast:
            value = (
                f"tl.broadcast_to({value}, {V.kernel.index_to_str(broadcast_shape)})"
            )
            current_shape = broadcast_shape

        old_shape = self.broadcast_shape
        if not self.stride_sorter.is_identity:
            # if for_store the transform is
            #   (non-descending strides) broadcasted kernel tile shape
            #       -> (descending strides) block descriptor shape
            # o/w if loading the transform is
            #   (descending strides) ((maybe implicitly) broadcasted block shape
            #       -> (non-descending) (maybe implicitly) broadcasted kernel tile shape
            permute_dims = (
                self.stride_sorter.sort_idx
                if for_store
                else self.stride_sorter.revert_sort_idx
            )
            # On XPU native_matmul, if the permutation only reorders unit-size
            # dimensions, the underlying element order is unchanged: reshape
            # directly instead of emitting a tl.trans (which blocks XPU 2D
            # block-IO lowering).
            permuted_shape = [current_shape[i] for i in permute_dims]
            skip_unit_trans = False
            if (
                V.kernel.is_native_matmul
                and V.graph.get_current_device_or_throw().type == "xpu"
            ):

                def _is_unit_dim(d: sympy.Expr | int | str) -> bool:
                    return sizevars.statically_known_equals(d, 1) or (
                        has_sliced_z0 and d == z0_block_sym
                    )

                non_unit_before = [
                    i for i, d in enumerate(current_shape) if not _is_unit_dim(d)
                ]
                non_unit_after = [
                    i for i in permute_dims if not _is_unit_dim(current_shape[i])
                ]
                skip_unit_trans = non_unit_before == non_unit_after
            if skip_unit_trans:
                value = apply_reshape(value, current_shape, permuted_shape)
            else:
                value = f"tl.trans({value}, {permute_dims})"
                current_shape = permuted_shape
            old_shape = (
                self.broadcast_shape
                if for_store
                else self.stride_sorter.revert(self.broadcast_shape)
            )

        # Reshape to the final shape.
        value = apply_reshape(value, old_shape, final_shape)
        return value, current_shape


@dataclasses.dataclass
class TensorDescriptorOptions(BlockDescriptorOptions):
    # Optional (offset_expr, stride_expr) folded into the descriptor base pointer
    # when a rank-3 XPU native_matmul descriptor slices out its unit Z0_BLOCK dim
    # to emit a native rank-2 descriptor (Xe2 2D block IO only lowers [1, H, W],
    # not middle-unit [H, 1, W]).
    sliced_base_offset: tuple[sympy.Expr, sympy.Expr] | None = None

    def slice_xpu_unit_batch_dim(
        self,
        range_trees: list[IterationRangesRoot],
        max_block_fn: Callable[[str], int],
    ) -> bool:
        """Fold a unit Z0_BLOCK outer dim of a rank-3 descriptor into the base
        pointer so Triton XPU always receives a native rank-2 descriptor."""
        if self.can_lift or len(self.shape) != 3:
            return False
        fixed = V.kernel.fixed_config
        if fixed is not None and "Z0_BLOCK" in fixed and fixed["Z0_BLOCK"] != 1:
            return False
        z0_tree = next((t for t in range_trees if t.prefix == "z0_"), None)
        if z0_tree is None or V.kernel.needs_yz_grid_overflow(z0_tree):
            return False

        z0_block = TritonSymbols.get_block_size(z0_tree)
        z0_offset = TritonSymbols.get_block_offset(z0_tree)
        sizevars = V.graph.sizevars

        z_dim = None
        for idx in (0, 1):
            if (
                self.block_shape[idx] == z0_block
                and self.offsets[idx] == z0_offset
                and sizevars.statically_known_equals(self.shape[idx], z0_tree.numel)
            ):
                z_dim = idx
                break
        if z_dim is None:
            return False

        self.sliced_base_offset = (z0_offset, self.strides[z_dim])
        self.params = self.params.remove_dims([i == z_dim for i in range(3)])
        try:
            self.order = utils.argsort_sym(V.graph._shape_env, self.params.strides)
        except AssertionError:
            self.order = list(reversed(range(len(self.params.strides))))
        self.compute_boundary_check(max_block_fn, range_trees)
        return True

    def format_offsets(self) -> str:
        offsets = [V.kernel.index_to_str(offset) for offset in self.offsets]
        if V.kernel.index_dtype != "tl.int32":
            offsets = [f"({offset}).to(tl.int32)" for offset in offsets]
        return f"[{', '.join(offsets)}]"

    def format(self, name: str, roffset=True) -> str:
        """
        Codegen a call to tl.make_tensor_descriptor()

        Args:
            name: variable name for pointer
            roffset: unused, but kept for compatibility with BlockPtrOptions.format()

        Returns:
            "tl.make_tensor_descriptor(...)"
        """

        f = V.kernel.index_to_str
        base = (
            f"{name} + ({f(self.constant_offset)})"
            if self.constant_offset != 0
            else name
        )
        if self.sliced_base_offset is not None:
            z_off, z_stride = self.sliced_base_offset
            batch_term = f"({f(z_off)}).to(tl.int64) * ({f(z_stride)})"
            base = f"{base} + {batch_term}"
        args = [
            base,
            f"shape={f(self.shape)}",
            f"strides={f(self.strides)}",
            f"block_shape={f(self.block_shape)}",
        ]

        return f"tl.make_tensor_descriptor({', '.join(args)})"


@dataclasses.dataclass
class BlockPtrOptions(BlockDescriptorOptions):
    def format(self, name: str, roffset=True) -> str:
        """
        Codegen a call to tl.make_block_ptr()

        Args:
            name: variable name for pointer
            roffset: should rn_offset be included in offsets=..., for use with tl.advance()

        Returns:
            "tl.make_block_ptr(...)"
        """
        f = V.kernel.index_to_str
        offsets = [*self.offsets]
        if not roffset:
            offsets = [self.remove_roffsets(offset) for offset in offsets]
        args = [
            (
                f"{name} + ({f(self.constant_offset)})"
                if self.constant_offset != 0
                else name
            ),
            f"shape={f(self.shape)}",
            f"strides={f(self.strides)}",
            f"block_shape={f(self.block_shape)}",
            f"order={f(self.order)}",
            f"offsets={f(offsets)}",
        ]
        return f"tl.make_block_ptr({', '.join(args)})"

    def advance_roffset(self, tree: IterationRangesRoot) -> list[sympy.Expr]:
        """
        Codegen string to pass to tl.advance(name, ...).

        Advance is the difference between offsets in each loop iteration.
        To compute it, we replace rN_offset with multiples of RN_BLOCK.
        Since we expect rN_offset to vary in range(0, rN_numel, RN_BLOCK), the first
        iteration has rN_offset=0, while the second has rN_offset=RN_BLOCK.
        """
        rblock = TritonSymbols.get_block_size_symbol(tree)
        roffset = TritonSymbols.get_block_offset_symbol(tree)
        return [
            sympy_subs(offset, {roffset: rblock})
            - sympy_subs(offset, {roffset: sympy.S.Zero})
            for offset in self.offsets
        ]


def triton_shape_dims(shape: Sequence[sympy.Expr | int | str]) -> list[str]:
    """Format mixed symbolic and pre-rendered Triton shape dimensions.

    Nested-reduction codegen builds reshape/broadcast shapes from both sympy
    expressions and already-rendered block-size strings.
    """
    return [
        dim if isinstance(dim, str) else V.kernel.index_to_str(dim) for dim in shape
    ]


def triton_shape_str(shape: Sequence[sympy.Expr | int | str]) -> str:
    return f"[{', '.join(triton_shape_dims(shape))}]"


def triton_reshape(
    value: str,
    old_shape: Sequence[sympy.Expr | int | str],
    new_shape: Sequence[sympy.Expr | int | str],
) -> str:
    """Workaround https://github.com/triton-lang/triton/issues/2836"""
    if not (isinstance(old_shape, list) and isinstance(new_shape, list)):
        raise AssertionError("old_shape and new_shape must both be lists")

    old_shape_str = triton_shape_dims(old_shape)
    new_shape_str = triton_shape_dims(new_shape)

    if old_shape_str == new_shape_str:
        return value
    if [s for s in new_shape_str if s != "1"] != old_shape_str:
        return f"tl.reshape({value}, [{', '.join(new_shape_str)}])"
    # rewrite to [:, None] syntax, which is less buggy
    idx = 0
    expand = []
    for size in new_shape_str:
        if idx < len(old_shape_str) and size == old_shape_str[idx]:
            expand.append(":")
            idx += 1
        else:
            if size != "1":
                raise AssertionError(f"expected size '1', got {size!r}")
            expand.append("None")
    if idx != len(old_shape_str):
        raise AssertionError(
            f"expected idx == len(old_shape_str), got {idx} != {len(old_shape_str)}"
        )
    return f"{value}[{', '.join(expand)}]"


# NB: Inheriting from PythonPrinter is somewhat dangerous, because there are a
# number of operators which Triton "implements", but in a way that is
# inconsistent with Python semantics (and consistent with C semantics).  We
# must override all of these, or it is potential silent correctness problem
class TritonPrinter(PythonPrinter):  # noqa: docstring_linter
    def _print_rounding_to_int(self, expr: sympy.Expr, rounding: str) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        # pyrefly: ignore [missing-attribute]
        value = self._print(expr.args[0])
        return f"triton_helpers.rounding_to_int({value}, {V.kernel.index_dtype}, '{rounding}')"

    def _print_TruncToInt(self, expr: sympy.Expr) -> str:
        return self._print_rounding_to_int(expr, "trunc")

    def _print_TruncToFloat(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        # pyrefly: ignore [missing-attribute]
        value = self._print(expr.args[0])
        return (
            f"triton_helpers.trunc_to_float({value}, {self._get_scalar_float_type()})"
        )

    @staticmethod
    def _get_scalar_float_type() -> str:
        """Return the Triton float type for scalar shape math.

        Uses tl.float64 by default but falls back to tl.float32 on devices
        that lack fp64 support (e.g. Intel Arc consumer GPUs).
        """
        if not device_supports_fp64(V.graph.current_device):
            return "tl.float32"
        return "tl.float64"

    def _print_Float(self, expr: sympy.Expr) -> str:
        if expr.is_integer:
            # sympy considers 0.0 to be integer, but triton doesn't.
            # this workaround prints the float as an integer
            # xref: https://github.com/sympy/sympy/issues/26620
            ret = str(int(expr))
        else:
            # Use base class method to handle double precision floats
            # in order to avoid literal truncation
            float_literal = super()._print_Float(expr)
            if config.is_fbcode() and torch.version.hip:
                ret = f"{float_literal}"
            else:
                float_type = self._get_scalar_float_type()
                ret = f"tl.full([], {float_literal}, {float_type})"
        return ret

    def _print_ToFloat(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        # pyrefly: ignore [bad-argument-type]
        s = self.parenthesize(expr.args[0], PRECEDENCE["Atom"] - 0.5)
        float_type = self._get_scalar_float_type()
        return f"{s}.to({float_type})"

    def _print_PythonMod(self, expr: sympy.Expr) -> str:
        quot, div = expr.args
        if quot.is_nonnegative and div.is_nonnegative:
            return self.stringify(expr.args, " % ", PRECEDENCE["Atom"] - 0.5)
        # pyrefly: ignore [missing-attribute]
        quot_s = self._print(quot)
        # pyrefly: ignore [missing-attribute]
        div_s = self._print(div)
        return f"triton_helpers.remainder_integer({quot_s}, {div_s})"

    def _print_FloorDiv(self, expr: sympy.Expr) -> str:
        if not expr.is_integer:
            raise AssertionError("expr must be integer")
        quot, div = expr.args
        if quot.is_nonnegative and div.is_nonnegative:
            return self.stringify(expr.args, " // ", PRECEDENCE["Atom"] - 0.5)
        # pyrefly: ignore [missing-attribute]
        quot_s = self._print(quot)
        # pyrefly: ignore [missing-attribute]
        div_s = self._print(div)
        return f"triton_helpers.div_floor_integer({quot_s},  {div_s})"

    # TODO: This is wrong, when lhs, rhs > 2**53, Python does a higher
    # precision algorithm, which we would need to replicate here
    def _print_IntTrueDiv(self, expr: sympy.Expr) -> str:
        return self.stringify(expr.args, " / ", PRECEDENCE["Atom"] - 0.5)

    # NB: sympy.floor/ceiling produce integers, so we have to do the
    # conversion to index dtype
    def _print_floor(self, expr: sympy.Expr) -> str:
        return self._print_rounding_to_int(expr, "floor")

    def _print_FloorToInt(self, expr: sympy.Expr) -> str:
        return self._print_rounding_to_int(expr, "floor")

    def _print_ceiling(self, expr: sympy.Expr) -> str:
        return self._print_rounding_to_int(expr, "ceil")

    def _print_CeilToInt(self, expr: sympy.Expr) -> str:
        return self._print_rounding_to_int(expr, "ceil")

    def _helper_sqrt(self, expr: sympy.Expr) -> str:
        # pyrefly: ignore [missing-attribute]
        return f"tl.sqrt_rn(({self._print(expr)}).to(tl.float32))"

    def _print_FloatPow(self, expr: sympy.Expr) -> str:
        # pyrefly: ignore [missing-attribute]
        base = self._print(expr.args[0])
        # pyrefly: ignore [missing-attribute]
        exp = self._print(expr.args[1])
        # libdevice.pow requires both arguments to have the same type.
        # Cast to float64 for precision. Falls back to float32 on devices
        # without fp64 support. This is scalar shape math, not tensor ops.
        float_type = self._get_scalar_float_type()
        return f"libdevice.pow(({base}).to({float_type}), ({exp}).to({float_type}))"

    def _print_PowByNatural(self, expr: sympy.Expr) -> str:
        float_type = self._get_scalar_float_type()
        if expr.args[0].is_Integer:
            base = f"tl.full([], {float(expr.args[0])}, {float_type})"
        else:
            # pyrefly: ignore [missing-attribute]
            base = f"({self._print(expr.args[0])}).to({float_type})"
        exp_val = expr.args[1]
        if exp_val.is_Integer:
            exp = f"tl.full([], {float(exp_val)}, {float_type})"
        else:
            # pyrefly: ignore [missing-attribute]
            exp = f"({self._print(exp_val)}).to({float_type})"
        # libdevice.pow requires both arguments to have the same type.
        # Cast to float64 for precision. Falls back to float32 on devices
        # without fp64 support. This is scalar shape math, not tensor ops.
        return f"libdevice.pow({base}, {exp})"

    def _print_Where(self, expr: sympy.Expr) -> str:
        c = self.doprint(expr.args[0])
        p = self.doprint(expr.args[1])
        q = self.doprint(expr.args[2])
        return f"tl.where({c}, {p}, {q})"

    def _print_min_max_helper(self, expr: sympy.Expr, cmp: str) -> str:
        """
        Helper for max/min code generation.
        cmp: > or <
        """
        if len(expr.args) == 1:
            # pyrefly: ignore [missing-attribute]
            return self._print(expr.args[0])

        mid = len(expr.args) // 2
        cls = type(expr)
        # pyrefly: ignore [missing-attribute]
        a = self._print(cls(*expr.args[:mid]))
        # pyrefly: ignore [missing-attribute]
        b = self._print(cls(*expr.args[mid:]))

        # Use a macro so we can propagate constexprs.
        # https://github.com/triton-lang/triton/issues/3815
        a, b = tuple(f"({x})" for x in (a, b))
        if cmp not in (">", "<"):
            raise AssertionError(f"Unexpected comparator: '{cmp}'")
        return f"({a} * ({a} {cmp}= {b}) + {b} * ({b} {cmp} {a}))"

    def _print_Min(self, expr: sympy.Expr) -> str:
        return self._print_min_max_helper(expr, "<")

    def _print_Max(self, expr: sympy.Expr) -> str:
        return self._print_min_max_helper(expr, ">")

    def _print_Abs(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        # pyrefly: ignore [missing-attribute]
        return f"tl_math.abs({self._print(expr.args[0])})"

    def _print_OpaqueUnaryFn_cos(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        # pyrefly: ignore [missing-attribute]
        return f"libdevice.cos(({self._print(expr.args[0])}).to(tl.float32))"

    def _print_OpaqueUnaryFn_cosh(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        # pyrefly: ignore [missing-attribute]
        return f"libdevice.cosh(({self._print(expr.args[0])}).to(tl.float32))"

    def _print_OpaqueUnaryFn_acos(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        # pyrefly: ignore [missing-attribute]
        return f"libdevice.acos(({self._print(expr.args[0])}).to(tl.float32))"

    def _print_OpaqueUnaryFn_sin(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        # pyrefly: ignore [missing-attribute]
        return f"libdevice.sin(({self._print(expr.args[0])}).to(tl.float32))"

    def _print_OpaqueUnaryFn_sinh(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        # pyrefly: ignore [missing-attribute]
        return f"libdevice.sinh(({self._print(expr.args[0])}).to(tl.float32))"

    def _print_OpaqueUnaryFn_asin(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        # pyrefly: ignore [missing-attribute]
        return f"libdevice.asin(({self._print(expr.args[0])}).to(tl.float32))"

    def _print_OpaqueUnaryFn_tan(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        # pyrefly: ignore [missing-attribute]
        return f"libdevice.tan(({self._print(expr.args[0])}).to(tl.float32))"

    def _print_OpaqueUnaryFn_tanh(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        # pyrefly: ignore [missing-attribute]
        return f"libdevice.tanh(({self._print(expr.args[0])}).to(tl.float32))"

    def _print_OpaqueUnaryFn_atan(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        # pyrefly: ignore [missing-attribute]
        return f"libdevice.atan(({self._print(expr.args[0])}).to(tl.float32))"

    def _print_OpaqueUnaryFn_log2(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        # pyrefly: ignore [missing-attribute]
        return f"libdevice.log2(({self._print(expr.args[0])}).to(tl.float32))"

    def _print_RoundToInt(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        return (
            # pyrefly: ignore [missing-attribute]
            f"libdevice.llrint({self._print(expr.args[0])}).to({V.kernel.index_dtype})"
        )

    def _print_RoundDecimal(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 2:
            raise AssertionError(f"expected 2 args, got {len(expr.args)}")
        number, ndigits = expr.args
        if number.is_integer:
            # ndigits < 0 should have been filtered by the sympy function
            if ndigits >= 0:
                raise AssertionError(f"expected ndigits < 0, got {ndigits}")
            raise ValueError(
                f"For integer inputs, only non-negative ndigits are currently supported, but got {ndigits}."
            )

        number_str = self.parenthesize(number, PRECEDENCE["Mul"])
        return f"libdevice.nearbyint(1e{ndigits} * {number_str}) * 1e{-ndigits}"


texpr = TritonPrinter().doprint


def triton_compute_type(dtype: torch.dtype) -> str:
    """Convert torch.dtype to triton type and upcast [b]float16 to float32"""
    return triton_type(upcast_compute_type(dtype))


def triton_store_type(dtype: torch.dtype) -> str:
    """Convert torch.dtype to triton type, with fix for storing tl.bool"""
    if dtype == torch.bool:
        dtype = torch.int8
    return triton_type(dtype)


def upcast_acc_dtype(dtype: torch.dtype) -> torch.dtype:
    """Implicit upcasts used for Triton reduction types"""
    if is_integer_dtype(dtype) and dtype.is_signed and dtype.itemsize <= 4:
        return torch.int32
    return upcast_compute_type(dtype)


def triton_acc_type(dtype: torch.dtype) -> str:
    """Convert torch.dtype to triton type, with reduction upcasts"""
    return triton_compute_type(upcast_acc_dtype(dtype))


def low_precision_fp(dtype: torch.dtype) -> bool:
    return dtype.itemsize <= 2 and dtype.is_floating_point


def low_precision_fp_var(var: CSEVariable | Any) -> bool:
    if not isinstance(var, CSEVariable):
        return False

    dtype = var.dtype
    return low_precision_fp(dtype) if isinstance(dtype, torch.dtype) else False


def triton_arg_dtype(arg: Any) -> torch.dtype | None:
    if isinstance(arg, CSEVariable):
        return arg.dtype
    if isinstance(arg, torch._prims_common.Number):
        return type_to_dtype(type(arg))
    return None


def needs_upcast_to_float32(arg: Any) -> bool:
    return (
        not config.triton.codegen_upcast_to_fp32
        and isinstance(arg, CSEVariable)
        and arg.dtype in (torch.float16, torch.bfloat16)
    )


class TritonCSEVariable(CSEVariable):
    def __init__(
        self,
        name: str,
        bounds: ValueRanges[Any],
        dtype: torch.dtype,
        shape: BlockShapeType = None,
    ) -> None:
        super().__init__(name, bounds, dtype, shape=shape)
        # We'll use this to track which masks the variable needs when used for indirect indexing
        self.mask_vars: OrderedSet[str] = OrderedSet()
        # Symbolic index represented by this value, when casts preserve it.
        self.index_expr: sympy.Expr | None = None
        # Conjunction of facts that holds on every lane where this mask is true.
        self.mask_axioms: tuple[SympyBoolean, ...] = ()
        # Whether this value is zero when the compile-time autotune block runs the
        # kernel (see TritonKernel.load).
        self.zero_in_autotune_block = False
        if dtype is None:
            raise AssertionError("TritonCSEVariable must have dtype")
        if shape is None:
            raise AssertionError("TritonCSEVariable must have shape")

    def update_on_args(self, name, args, kwargs):
        if name == "indirect_indexing":
            # Wrapping a negative index leaves a zero index as it is.
            self.zero_in_autotune_block = args[0].zero_in_autotune_block
        elif name == "to_dtype" and isinstance(args[0], TritonCSEVariable):
            # A cast leaves zero as it is.
            self.zero_in_autotune_block = args[0].zero_in_autotune_block
        for arg in args:
            if isinstance(arg, TritonCSEVariable):
                self.mask_vars.update(arg.mask_vars)
            elif isinstance(arg, sympy.Symbol):
                # most of the time index vars don't need masks associated with them
                # however, when index vars are used to compute indices for indirect reads
                # those reads should subsequently be masked,
                if (
                    mask_name := TritonSymbols.mask_name_for_symbol(
                        cast("TritonKernel", V.kernel), arg
                    )
                ) is not None:
                    self.mask_vars.add(mask_name)

        if not config.triton.mask_aware_index_simplification:
            return

        if name in ("and_", "logical_and"):
            self.mask_axioms = tuple(
                axiom
                for arg in args
                if isinstance(arg, TritonCSEVariable)
                for axiom in arg.mask_axioms
            )
            return

        relation = _MASK_RELATIONS.get(name)
        if relation is None or len(args) != 2:
            return

        lhs = _mask_index_expr(args[0])
        rhs = _mask_index_expr(args[1])
        if lhs is not None and rhs is not None:
            axiom = relation(lhs, rhs)
            if axiom is not sympy.true:
                self.mask_axioms = (axiom,)


@dataclasses.dataclass(frozen=True)
class TritonOpTraceEntry:
    name: str
    args: tuple[Any, ...]
    kwargs: tuple[tuple[str, Any], ...]
    result: Any


def get_dtype_handler() -> DtypePropagationOpsHandler:
    from torch._inductor.dtype_propagation import DtypePropagationOpsHandler

    return DtypePropagationOpsHandler()


def maybe_upcast_float32(convert_output: bool = True) -> Callable[[_T], _T]:
    """
    Codegen helper to upcast arguments to float32, depending on the config and dtype.
    This decorates tl.math/libdevice codegen functions.
    """

    def maybe_upcast_arg(var) -> str:
        upcast_string = ".to(tl.float32)" if needs_upcast_to_float32(var) else ""
        return f"{var}{upcast_string}"

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        # Record that this function only supports float32 and float64.
        OpDtypeSupport.register_upcast(func, convert_output)

        def wrapped(*args, **kwargs) -> str:
            # Optionally upcast args to float32.
            upcast_args = [maybe_upcast_arg(arg) for arg in args]
            upcast_kwargs = {key: maybe_upcast_arg(val) for key, val in kwargs.items()}

            # Call the decorated function, optionally downcasting the result.
            result = func(*upcast_args, **upcast_kwargs)
            any_needs_upcast = convert_output and any(
                needs_upcast_to_float32(var)
                for var in itertools.chain(args, kwargs.values())
            )
            result_dtype = (
                None
                if not any_needs_upcast
                else getattr(get_dtype_handler(), func.__name__)(*args, **kwargs)
            )
            needs_downcast = result_dtype not in (torch.float32, None)
            downcast_string = (
                f".to({triton_type(result_dtype)})"
                if needs_downcast and result_dtype is not None
                else ""
            )
            return f"{result}{downcast_string}"

        return wrapped

    return decorator  # type: ignore[return-value]


class TritonOverrides(OpOverrides):
    """Map element-wise ops to Triton e.g., ops.to_dtype(x,...) -> x.to(...)"""

    _LOG_2_E = math.log2(math.e)

    @staticmethod
    def _strict_cuda_pointwise() -> bool:
        return (
            config.strict_pointwise
            and torch.version.hip is None
            and V.graph.get_current_device_or_throw().type == "cuda"
        )

    @staticmethod
    @override
    def to_dtype(
        x,
        dtype: torch.dtype,
        src_dtype: torch.dtype | None = None,
        use_compute_types=True,
    ):
        fp8_dtypes = (
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        )

        def _get_min_elements_per_thread(
            src_dtype: torch.dtype, dst_dtype: torch.dtype
        ) -> int:
            if src_dtype == dst_dtype:
                # No data type conversion is needed. No requirements on min_elem_per_thread.
                return 0

            # fp8 data type conversions has min_elem_per_thread requirements.
            # Refer to Triton implementations here:
            # https://github.com/triton-lang/triton/blob/10f59d8ce04052521c1bc0cb3a3f8b98918fc7e3/lib/Conversion/TritonGPUToLLVM/ElementwiseOpToLLVM.cpp#L10.
            # Triton doesn't support type conversions between fp8_e4m3 and fp8_e5m2.
            if (
                src_dtype in fp8_dtypes
                and dst_dtype in fp8_dtypes
                and src_dtype != dst_dtype
            ):
                raise AssertionError(
                    "Conversions between float8_e5m2 and float8_e4m3fn is not supported!"
                )
            if src_dtype == torch.float8_e5m2 or dst_dtype == torch.float8_e5m2:
                return 4
            if src_dtype == torch.float8_e4m3fn or dst_dtype == torch.float8_e4m3fn:
                return 2
            # No requirements on min_elem_per_thread.
            return 0

        if src_dtype is not None:
            # Both dtype and src_dtype are set. This is used by torch to(dtype=dtype).
            # It takes the maximum min_elem_per_thread if there are multiple fp8 conversions
            # in the same kernel.
            V.kernel.min_elem_per_thread = max(
                _get_min_elements_per_thread(src_dtype, dtype),
                V.kernel.min_elem_per_thread,
            )

        if src_dtype is not None and use_uint8_triton_storage_for_cuda_float8_e4m3fn(
            src_dtype
        ):
            x = f"triton_helpers.fp8e4m3fn_to_float32({x})"
            src_dtype = torch.float32

        if (
            dtype in (torch.uint8, torch.int8, torch.int16)
            and (src_dtype is None or src_dtype.is_floating_point)
            and TritonOverrides._strict_cuda_pointwise()
        ):
            # CUDA narrows through int32; c10 routes uint8 through int64 instead.
            intermediate = "tl.int64" if dtype == torch.uint8 else "tl.int32"
            return f"{x}.to({intermediate}).to({triton_type(dtype)})"

        if dtype == torch.bool:
            return f"({x} != 0)"
        elif dtype == torch.uint8 and (
            src_dtype is not None and src_dtype.is_floating_point or src_dtype is None
        ):
            # to work around llvm uint conversion semantics that produces 0's for negative
            # values when converting from floating types.
            # optimization - if source type is known and it's not a floating type, then
            # do not apply conversion to the intermediate type.
            return f"{x}.to(tl.int16).to(tl.uint8)"

        if use_compute_types:
            out_dtype = triton_compute_type(dtype)
        else:
            out_dtype = triton_store_type(dtype)
            # In native_matmul, direct bf16/fp16 loads are upcast to fp32 by
            # codegen_upcast_to_fp32 and immediately downcast back to bf16/fp16
            # for tl.dot. Fold the roundtrip back to the original load CSE var
            # so descriptor loads flow directly into tl.dot with 2D block IO.
            if (
                V.kernel.is_native_matmul
                and isinstance(x, CSEVariable)
                and (raw := V.kernel._native_matmul_upcast_source.get(x)) is not None
                and raw.dtype == dtype
            ):
                return raw

        # Triton cannot cast integers to any fp8 type directly, so go through float32.
        if (
            src_dtype is not None
            and dtype in TRITON_FLOAT8_DTYPES
            and (src_dtype == torch.bool or is_integer_dtype(src_dtype))
        ):
            return f"{x}.to(tl.float32).to({out_dtype})"

        return f"{x}.to({out_dtype})"

    @staticmethod
    def to_dtype_bitcast(x, dtype: torch.dtype, src_dtype: torch.dtype):
        if src_dtype.itemsize != dtype.itemsize:
            raise AssertionError(
                f"itemsize mismatch: {src_dtype.itemsize} != {dtype.itemsize}"
            )
        # We may promote float16 or bfloat16 to float32 and cause the
        # bitwidth of dtype to be different from the input tensor (i.e. float32).
        # In such as case, we will have to convert the input tensor to
        # its src_type, perform bitcast, and then convert the bit-casted
        # tensor back to float to ensure we use values with the right precision.
        if x.dtype != src_dtype:
            x = f"{x}.to({triton_type(src_dtype)})"

        out = f"{x}.to({triton_type(dtype)}, bitcast=True)"
        if upcast_compute_type(dtype) != dtype:
            out = f"{out}.to({triton_type(upcast_compute_type(dtype))})"

        return out

    @staticmethod
    def _shaped_constant(value, dtype, shape):
        type_ = torch._prims_common.dtype_to_type(dtype)
        triton_val = constant_repr(type_(value))
        triton_type = triton_compute_type(dtype)

        # Triton's scalar_constant() treats -0.0 as 0 (since -0.0 == 0 in Python),
        # Work around by encoding -0.0 as its IEEE 754 hex in uint and bitcasting.
        if value == 0 and math.copysign(1.0, value) < 0:
            if triton_type == "tl.float32":
                return f"tl.full({shape}, 0x80000000, tl.uint32).to({triton_type}, bitcast=True)"
            elif triton_type == "tl.float64":
                return f"tl.full({shape}, 0x8000000000000000, tl.uint64).to({triton_type}, bitcast=True)"

        # NOTE: We use tl.full here to get the expected type.
        # Otherwise, subnormal float32 values are treated as fp64
        # causing fp32 * fp64 promotion and different numerical results.
        if value < 0 and not dtype.is_signed:
            triton_signed_type = f"tl.{triton_type[4:]}"
            return f"tl.full({shape}, {triton_val}, {triton_signed_type}).to({triton_type})"
        else:
            return f"tl.full({shape}, {triton_val}, {triton_type})"

    @classmethod
    def constant(cls, value, dtype):
        return cls._shaped_constant(value, dtype, shape=[])

    @staticmethod
    def sub(x, y):
        if (
            isinstance(x, CSEVariable)
            and x == y
            and x.dtype is not None
            and x.dtype.is_floating_point
        ):
            # Avoid giving LLVM a tmp - tmp pattern that it can reassociate
            # through tmp's producer. A plain 0.0 is only valid for finite
            # inputs; nan/inf inputs should still produce nan like x - x.
            non_finite = f"({TritonOverrides.isnan(x)} | {TritonOverrides.isinf(x)})"
            return f"tl.where({non_finite}, {x} * 0.0, 0.0)"
        return f"{x} - {y}"

    @classmethod
    def _cast_libdevice_arg(cls, arg, dtype: torch.dtype) -> str:
        if isinstance(arg, torch._prims_common.Number):
            return cls.constant(arg, dtype)
        if triton_arg_dtype(arg) == dtype:
            return f"{arg}"
        return f"({arg}).to({triton_type(dtype)})"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def abs(x):
        return f"tl_math.abs({x})"

    # TODO - register these ops as having divergent dtype
    # output if doing graph pass to remove consecutive casts

    @staticmethod
    def truediv(x, y):
        x_dtype = getattr(x, "dtype", None)
        y_dtype = getattr(y, "dtype", None)

        if (
            x_dtype == torch.float32
            and y_dtype == torch.float32
            and config.eager_numerics.division_rounding
        ):
            # x / y in Triton is lowered to div.full which is approx
            # we want div_rn to adhere with eager
            out = f"triton.language.div_rn({x}, {y})"
        else:
            out = f"({x} / {y})"

        if low_precision_fp_var(x) or low_precision_fp_var(y):
            out_dtype = get_dtype_handler().truediv(x, y)
            if out_dtype in (torch.float16, torch.float32):
                out = f"{out}.to({triton_type(out_dtype)})"

        return out

    @staticmethod
    def div_rn(x, y):
        """
        Division with round-to-nearest rounding mode.
        Always uses triton.language.div_rn for float32 inputs to match eager CUDA behavior.
        """
        x_dtype = getattr(x, "dtype", None)
        y_dtype = getattr(y, "dtype", None)

        if x_dtype == torch.float32 and y_dtype == torch.float32:
            out = f"triton.language.div_rn({x}, {y})"
        else:
            # Fall back to regular division for non-float32 types
            out = f"({x} / {y})"

        if low_precision_fp_var(x) or low_precision_fp_var(y):
            out_dtype = get_dtype_handler().truediv(x, y)
            if out_dtype in (torch.float16, torch.float32):
                out = f"{out}.to({triton_type(out_dtype)})"

        return out

    @staticmethod
    def mod(x, y):
        out = f"({x} % {y})"
        if low_precision_fp_var(x) or low_precision_fp_var(y):
            out_dtype = get_dtype_handler().mod(x, y)
            if out_dtype in (torch.float16, torch.float32):
                out = f"{out}.to({triton_type(out_dtype)})"
        return out

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def exp(x):
        """
        When use_fast_math, use the ftz (flushing to zero) variant
        of exponent computation.

        Check https://github.com/triton-lang/triton/issues/5735 for
        more details.
        """
        if config.use_fast_math:
            return f"tl_math.exp({x})"
        else:
            return f"libdevice.exp({x})"

    @staticmethod
    @maybe_upcast_float32()
    def exp2(x):
        return f"libdevice.exp2({x})"

    @staticmethod
    @maybe_upcast_float32()
    def expm1(x):
        return f"libdevice.expm1({x})"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def sqrt(x):
        return f"tl.sqrt_rn({x})"

    @staticmethod
    def relu(x):
        bug = config.triton.inject_relu_bug_TESTING_ONLY
        if bug == "compile_error":
            return "compile error!"
        elif bug == "runtime_error":
            # NB: this only triggers runtime error as long as input
            # is not all zero
            return f'triton_helpers.device_assert_then({x} == 0, "injected assert fail", {x})'
        elif bug == "accuracy":
            return f"{x} + 1"
        elif bug is None:
            if TritonOverrides._strict_cuda_pointwise():
                # Eager preserves the input's negative zero and NaN payload.
                zero = ops.constant(0, torch.int32)
                return ops.where(ops.lt(x, zero), zero, x)
            return ops.maximum(ops.constant(0, torch.int32), x)
        else:
            raise AssertionError(
                f"unrecognized config triton.inject_relu_bug_TESTING_ONLY = {bug!r}"
            )

    @staticmethod
    # pyrefly: ignore [bad-override]
    def minimum(a, b):
        return f"tl.minimum({a}, {b}, tl.PropagateNan.ALL)"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def maximum(a, b):
        return f"tl.maximum({a}, {b}, tl.PropagateNan.ALL)"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def fmaximum(a, b):
        return f"tl.maximum({a}, {b})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def where(a, b, c):
        return f"tl.where({a}, {b}, {c})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def dot(a, b):
        """
        Triton code generation for lowering ops.dot to tl.dot.

        The logic is as follows:

        1. Downcasting for performance
           If the data was previously upcasted to fp32, we downcast back to the
           original dtype (e.g., fp16 or bf16) for better performance. While
           surrounding operations may run in fp32, matmul itself is executed at the
           original precision to optimize throughput.

        2. Handling non-constant reduction masks
           If the reduction mask is not constant and there was any operation between
           tl.load and tl.dot, we zero out regions outside the mask using
           tl.where(r0_mask, val, 0).
           This ensures that values outside the mask do not contribute to the dot
           product, preventing incorrect results.

        3. Shape alignment for tl.dot
           We massage shapes to match the tl.dot requirement of (Y, R) x (R, X).
           Current codegen eagerly broadcasts tl.arange to create unique axes. We
           reshape, transpose, or broadcast to align with the (Y, R) x (R, X) shape.
           We avoid using 3D dot ((Z, Y, R) x (Z, R, X)) because 3D tl.dot has
           poor performance. During batched matmul (bmm), we keep Z0_BLOCK=1 and call
           the 2D dot kernel instead.
        """
        if not V.kernel.is_native_matmul:
            raise AssertionError("expected native matmul kernel")
        orig_a, orig_b = a, b

        def is_where_needed(var):
            # Skip if the variable doesn't have a reduction mask
            if not any(map(prefix_is_reduction, var.mask_vars)):
                return False

            reduction_range = V.kernel.range_trees[-1]
            if not reduction_range.is_reduction:
                raise AssertionError("reduction_range must be a reduction")

            # Skip if reduction mask was already constant
            if V.kernel._has_constant_mask(reduction_range):
                return False

            # Skip if the variable is already zeroed outside the mask
            # (e.g., from tl.load(..., other=0.0) or tensor descriptor loads,
            # which hardware zero-pad out of bounds).
            if var in V.kernel._native_matmul_zero_padded_loads:
                return False
            # TODO : track the value of outside of mask region with cse
            for k, v in V.kernel.cse._cache.items():
                if v == var and "tl.load" in k and "other=0.0" in k:
                    return False

            return True

        def where_cond(var):
            default = ir.Reduction.default_value("dot", var.dtype)
            reduction_mask = [
                tree.mask_name() for tree in V.kernel.range_trees if tree.is_reduction
            ]

            if len(reduction_mask) != 1:
                raise AssertionError("don't tile reduction when native matmul")

            where_var = TritonKernelOverrides.where(reduction_mask[0], var, default)
            return V.kernel.cse.generate(
                V.kernel.compute, where_var, dtype=var.dtype, shape=var.shape
            )

        # When computing expressions like ((A+1) @ (B+2)),
        # native codegen will do
        #
        # a = tl.load(..., r0_mask, other=0.0)
        # b = tl.load(..., r0_mask, other=0.0)
        # tmp0 = a+1
        # tmp1 = b+2
        # tmp2 = tl.dot(tmp0, tmp1)
        #
        # This produces incorrect results because outside of r0_mask is not zero.
        # So before calling tl.dot, apply tl.where to zero out values properly.
        # TODO: Optimize - We don't need both operands to be zeroed except NaN * 0
        if is_where_needed(orig_a):
            a = where_cond(a)
        if is_where_needed(orig_b):
            b = where_cond(b)

        def reshape_transpose_broadcast_for_dot(
            value,
            initial_shape: Sequence[sympy.Expr],
            final_shape: Sequence[sympy.Expr],
        ) -> str:
            """
            Generate a reshape, transpose, and broadcast for the tl.dot.
            tl.dot requires specific shape requirement : (Y,R) x (R,X)
            but the current triton codegen eagerly broadcast the tl.arange so
            it needs to be reshaped to meet the requirement.

            This is done by three steps.
            1. remove the empty dimension (dim with size 1) and make it 2d with tl.reshape
            2. permute the dimension if needed (e.g., (X,R) -> (R,X)) with tl.trans
            3. broadcast if needed with broadcast_to.
                - This shows up when matmul operand is broadcasted with torch.expand/repeat.
                - e.g., torch.rand((16,)).expand(16,16) @ B

            e.g., (Y,1,R), (Y,R) -> tl.reshape(var, (Y,R))
            e.g., (1,X,R), (R,X) -> tl.trans(tl.reshape(var, (X,R)))
            e.g., (1,X,1), (R,X) -> tl.broadcast_to(tl.trans(tl.reshape(var, (X,1))), (R,X))

            TODO : eventually we want to remove this function when lazy broadcasting arrives
            """

            # Normalize sympy symbols (e.g. from TensorDescriptorOptions) to strings.
            initial_shape = triton_shape_dims(initial_shape)

            # Fast path for direct tensor-descriptor loads: use the raw loaded
            # tile directly (or with a single reshape/transpose) instead of
            # routing through a 3D/4D transposed intermediate, which breaks XPU
            # 2D block-IO lowering.
            if (
                isinstance(value, CSEVariable)
                and (raw := V.kernel._native_matmul_desc_raw.get(value)) is not None
                and raw.shape is not None
            ):
                raw_shape = triton_shape_dims(raw.shape)
                if raw_shape == final_shape:
                    return str(raw)
                if raw_shape in (["1", *final_shape], [Z0_BLOCK, *final_shape]):
                    return f"tl.reshape({raw}, ({final_shape[0]}, {final_shape[1]}))"
                if raw_shape == [final_shape[1], final_shape[0]]:
                    return f"tl.trans({raw})"
                if raw_shape in (
                    ["1", final_shape[1], final_shape[0]],
                    [Z0_BLOCK, final_shape[1], final_shape[0]],
                ):
                    return f"tl.trans(tl.reshape({raw}, ({final_shape[1]}, {final_shape[0]})))"

            # Triton 3d dot is slower than 2d dot, so we want to keep block shape in 2d
            # by fixing Z0_BLOCK=1 in the autotune config
            if Z0_BLOCK in initial_shape:
                initial_shape = [
                    "1" if dim == Z0_BLOCK else dim for dim in initial_shape
                ]

            if final_shape == [YBLOCK, RBLOCK]:
                if XBLOCK in initial_shape:
                    raise AssertionError("left tl.dot operand cannot depend on x")

                shape_2d = ["1", "1"]
                if YBLOCK in initial_shape:
                    shape_2d[0] = YBLOCK
                if RBLOCK in initial_shape:
                    shape_2d[1] = RBLOCK

                # reshape it into 2d
                value = triton_reshape(value, initial_shape, shape_2d)

                # broadcast if needed
                broadcast_needed = shape_2d != [YBLOCK, RBLOCK]
                if broadcast_needed:
                    value = f"tl.broadcast_to({value}, ({YBLOCK}, {RBLOCK}))"

            elif final_shape == [RBLOCK, XBLOCK]:
                if YBLOCK in initial_shape:
                    raise AssertionError("right tl.dot operand cannot depend on y")

                shape_2d = ["1", "1"]
                if XBLOCK in initial_shape:
                    shape_2d[0] = XBLOCK
                if RBLOCK in initial_shape:
                    shape_2d[1] = RBLOCK

                # reshape it into 2d (X,R)
                value = triton_reshape(value, initial_shape, shape_2d)

                # transpose to (R,X)
                value = f"tl.trans({value})"

                # broadcast if needed
                broadcast_needed = shape_2d != [XBLOCK, RBLOCK]
                if broadcast_needed:
                    value = f"tl.broadcast_to({value}, ({RBLOCK}, {XBLOCK}))"
            else:
                raise NotImplementedError

            return value

        if len(V.kernel.dense_size_list()) < 3:
            raise AssertionError("tl.dot can only do mm and bmm")

        XBLOCK = str(TritonSymbols.block_sizes[SymT.XBLOCK])
        YBLOCK = str(TritonSymbols.block_sizes[SymT.YBLOCK])
        Z0_BLOCK = str(TritonSymbols.block_sizes[SymT.Z0_BLOCK])
        RBLOCK = str(TritonSymbols.block_sizes[SymT.R0_INDEX])

        a = V.kernel.cse.generate(
            V.kernel.compute,
            reshape_transpose_broadcast_for_dot(a, list(a.shape), [YBLOCK, RBLOCK]),
            dtype=a.dtype,
            shape=(YBLOCK, RBLOCK),
        )

        b = V.kernel.cse.generate(
            V.kernel.compute,
            reshape_transpose_broadcast_for_dot(b, list(b.shape), [RBLOCK, XBLOCK]),
            dtype=b.dtype,
            shape=(RBLOCK, XBLOCK),
        )

        precision = torch.backends.cuda.matmul.fp32_precision
        if precision == "bfx9" and orig_a.dtype == torch.float32:
            # See Note [BF16x9 precision] in torch/_inductor/utils.py.
            torch._logging.warning_once(
                log,
                "Triton does not support bfx9 precision; using IEEE precision instead.",
            )
            precision = "ieee"
        input_precision = "tf32" if precision == "tf32" else "ieee"

        return f'tl.dot({a}, {b}, input_precision="{input_precision}")'

    @staticmethod
    def inline_asm_elementwise(
        *inputs,
        asm,
        constraints=None,
        dtype=torch.float32,
        is_pure=True,
        pack=1,
        input_dtypes=None,
        output_dtypes=None,
        output_index=0,
    ):
        """Emit inline asm and share multiple outputs through kernel CSE."""
        # Use the actual dtype, not the compute type — the asm operates on
        # specific register types and Triton needs to know the real output type.
        all_output_dtypes = output_dtypes or (dtype,)
        asm_triton_type = (
            f"({', '.join(triton_type(dt) for dt in all_output_dtypes)})"
            if output_dtypes is not None
            else triton_type(dtype)
        )
        if constraints is None:
            constraints = ", ".join(
                ["=r" for _ in all_output_dtypes] + ["r" for _ in inputs]
            )

        # Inductor computes bf16/fp16 in fp32. For "h" (16-bit register)
        # constraints, cast back to the original dtype so the asm sees the
        # right register type.
        constraint_parts = [p.strip() for p in constraints.split(",")]
        input_constraints = [p for p in constraint_parts if not p.startswith("=")]
        cast_inputs = []
        for i, (inp, c) in enumerate(zip(inputs, input_constraints[: len(inputs)])):
            if (
                c == "h"
                and input_dtypes is not None
                and isinstance(inp, CSEVariable)
                and inp.dtype != input_dtypes[i]
            ):
                cast_inputs.append(f"{inp}.to({triton_type(input_dtypes[i])})")
            else:
                cast_inputs.append(str(inp))

        # Asm strings may contain real newlines (AMDGCN instructions are
        # newline-separated; multi-line PTX blocks with .reg declarations
        # too).  The generated code is nested inside two Python string layers:
        #   Layer 1 : the cached wrapper .py file
        #   Layer 2 : the Triton kernel source (a triple-quoted string
        #             inside that wrapper, exec'd / JIT-compiled)
        # repr() escapes \n -> \\n, then we double the backslashes so
        # they survive both layers: \\\\n -> (L1 parse) \\n -> (L2 parse) \n.
        asm_literal = repr(asm).replace("\\", "\\\\")
        constraints_literal = repr(constraints).replace("\\", "\\\\")

        def asm_call(args):
            return (
                f"tl.inline_asm_elementwise({asm_literal}, {constraints_literal}, "
                f"[{args}], dtype={asm_triton_type}, is_pure={is_pure}, pack={pack})"
            )

        args = ", ".join(cast_inputs)
        if pack <= 1 and output_dtypes is None:
            return asm_call(args)

        first_input = inputs[0]
        compute = V.kernel.compute
        cse = V.kernel.cse
        if pack > 1:
            args = ", ".join(
                f"triton_helpers.inline_asm_pack({inp}, {pack})" for inp in cast_inputs
            )
        call = asm_call(args)
        cache_key = f"inline_asm_elementwise({call})"
        output_key = f"{cache_key}[{output_index}]"
        if result := cse.try_get(output_key):
            return result

        result = tuple(
            cse.newvar(dtype=dt, shape=first_input.shape) for dt in all_output_dtypes
        )
        compute.writeline(f"{', '.join(map(str, result))} = {call}")
        if pack > 1:
            unpacked = tuple(
                cse.newvar(dtype=dt, shape=first_input.shape)
                for dt in all_output_dtypes
            )
            for out, packed in zip(unpacked, result):
                compute.writeline(
                    f"{out} = triton_helpers.inline_asm_unpack({packed}, {first_input}, {pack})"
                )
            result = unpacked
        for index, output in enumerate(result):
            cse.put(f"{cache_key}[{index}]", output)
        return result[output_index]

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def cos(x):
        return f"tl_math.cos({x})"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def sin(x):
        return f"tl_math.sin({x})"

    @classmethod
    def index_expr(cls, expr, dtype):
        raise NotImplementedError("ops.index_expr not implemented outside a kernel")

    @classmethod
    def value_expr(cls, expr, dtype):
        raise NotImplementedError("ops.value_expr not implemented outside a kernel")

    @staticmethod
    def masked(mask, body, other):
        raise NotImplementedError("ops.masked not implemented outside a kernel")

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def lgamma(x):
        return f"libdevice.lgamma({x})"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def erf(x):
        return f"libdevice.erf({x})"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def cosh(x):
        return f"libdevice.cosh({x})"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def sinh(x):
        return f"libdevice.sinh({x})"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def acos(x):
        return f"libdevice.acos({x})"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def acosh(x):
        return f"libdevice.acosh({x})"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def asin(x):
        return f"libdevice.asin({x})"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def asinh(x):
        return f"libdevice.asinh({x})"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def atan2(x, y):
        return f"libdevice.atan2({x}, {y})"

    @staticmethod
    def _f32_const_from_bits(bits: int) -> str:
        return f"tl.full([], 0x{bits:08X}, tl.uint32).to(tl.float32, bitcast=True)"

    @staticmethod
    def _inline_asm_f32(asm: str, args: Sequence[Any], shape: BlockShapeType) -> Any:
        constraints = ", ".join(["=f"] + ["f"] * len(args))
        args_str = ", ".join(map(str, args))
        return V.kernel.cse.generate(
            V.kernel.compute,
            f"tl.inline_asm_elementwise('{asm}', '{constraints}', "
            f"[{args_str}], dtype=tl.float32, is_pure=True, pack=1)",
            dtype=torch.float32,
            shape=shape,
        )

    @staticmethod
    def _cuda_atanf(x: CSEVariable) -> CSEVariable:
        # Match CUDA's device atanf implementation.  This sequence mirrors
        # nvcc-generated PTX for `atan(float)`: abs/reciprocal range reduction,
        # a Horner polynomial in exact f32 hex constants using fma.rn, pi/2
        # reconstruction for |x| > 1, sign-bit restoration, and NaN handling.
        # Triton's bundled libdevice uses a different approximation, and a
        # 1 ULP atan difference can be amplified by steep consumers such as
        # digamma near zero.
        shape = x.shape

        def gen(expr: str, dtype: torch.dtype = torch.float32) -> TritonCSEVariable:
            return V.kernel.cse.generate(
                V.kernel.compute, expr, dtype=dtype, shape=shape
            )

        def fma(a: Any, b: Any, c: Any) -> Any:
            return TritonOverrides._inline_asm_f32(
                "fma.rn.f32 $0, $1, $2, $3;", [a, b, c], shape
            )

        c = TritonOverrides._f32_const_from_bits
        one = c(0x3F800000)
        inf = c(0x7F800000)

        abs_x = gen(f"tl_math.abs({x})")
        large = gen(f"{abs_x} > {one}", torch.bool)
        rcp = TritonOverrides._inline_asm_f32(
            "rcp.approx.ftz.f32 $0, $1;", [abs_x], shape
        )
        z = gen(f"tl.where({large}, {rcp}, {abs_x})")
        z2 = gen(f"{z} * {z}")

        poly = fma(c(0x3B2090AA), z2, c(0xBC6BE14F))
        poly = fma(poly, z2, c(0x3D23397E))
        poly = fma(poly, z2, c(0xBD948A7A))
        poly = fma(poly, z2, c(0x3DD76B21))
        poly = fma(poly, z2, c(0xBE111E88))
        poly = fma(poly, z2, c(0x3E4CAF60))
        poly = fma(poly, z2, c(0xBEAAAA27))

        correction = gen(f"{z2} * {poly}")
        result = fma(correction, z, z)
        neg_result = gen(f"-{result}")
        pi_over_two_minus_result = fma(c(0x3F6EE581), c(0x3FD774EB), neg_result)
        result = gen(f"tl.where({large}, {pi_over_two_minus_result}, {result})")

        sign_mask = "tl.full([], 0x80000000, tl.uint32)"
        sign = gen(f"{x}.to(tl.uint32, bitcast=True) & {sign_mask}", torch.uint32)
        result_bits = gen(f"{result}.to(tl.uint32, bitcast=True)", torch.uint32)
        signed_bits = gen(f"{sign} | {result_bits}", torch.uint32)
        signed_result = gen(f"{signed_bits}.to(tl.float32, bitcast=True)")
        not_nan = gen(f"{abs_x} <= {inf}", torch.bool)
        return gen(f"tl.where({not_nan}, {signed_result}, {result})")

    @staticmethod
    # pyrefly: ignore [bad-override]
    def atan(x):
        dtype = triton_arg_dtype(x)
        needs_upcast = needs_upcast_to_float32(x)
        if (
            not torch.version.hip
            and V.graph.get_current_device_or_throw().type == "cuda"
            and isinstance(x, CSEVariable)
            and (dtype == torch.float32 or needs_upcast)
        ):
            result_dtype = None
            if needs_upcast:
                result_dtype = dtype
                x = V.kernel.cse.generate(
                    V.kernel.compute,
                    f"{x}.to(tl.float32)",
                    dtype=torch.float32,
                    shape=x.shape,
                )
            result = TritonOverrides._cuda_atanf(x)
            if result_dtype is not None and result_dtype != torch.float32:
                return f"{result}.to({triton_type(result_dtype)})"
            return result

        upcast = ".to(tl.float32)" if needs_upcast else ""
        result = f"libdevice.atan({x}{upcast})"
        if needs_upcast and dtype is not None and dtype != torch.float32:
            return f"{result}.to({triton_type(dtype)})"
        return result

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def atanh(x):
        return f"libdevice.atanh({x})"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def copysign(x, y):
        return f"libdevice.copysign({x}, {y})"

    @staticmethod
    @maybe_upcast_float32()
    def erfc(x):
        return f"libdevice.erfc({x})"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def erfinv(x):
        return f"libdevice.erfinv({x})"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def hypot(x, y):
        return f"libdevice.hypot({x}, {y})"

    @staticmethod
    @maybe_upcast_float32()
    def log10(x):
        return f"libdevice.log10({x})"

    @staticmethod
    @maybe_upcast_float32()
    def log2(x):
        return f"libdevice.log2({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def ldexp(x, n):
        return f"libdevice.ldexp({x}, {n}.to(tl.int32))"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def nextafter(x, y):
        return f"triton_helpers.nextafter({x}, {y})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def logical_and(a, b):
        return f"{a} & {b}"

    @staticmethod
    def logical_not(a):
        return f"{a} == 0"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def logical_or(a, b):
        return f"{a} | {b}"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def logical_xor(a, b):
        return f"({a} ^ {b})"

    @staticmethod
    def bitwise_and(a, b):
        return f"{a} & {b}"

    @staticmethod
    def bitwise_not(a):
        return f"~{a}"

    @staticmethod
    def bitwise_or(a, b):
        return f"{a} | {b}"

    @staticmethod
    def bitwise_xor(a, b):
        return f"{a} ^ {b}"

    @staticmethod
    def bitwise_left_shift(a, b):
        return f"{a} << {b}"

    @staticmethod
    def bitwise_right_shift(a, b):
        return f"{a} >> {b}"

    @staticmethod
    def rand(seed, offset):
        offset = f"({offset}).to(tl.uint32)"
        if TritonOverrides._can_use_4x_random():
            (block,) = V.kernel.dense_size_list()
            return f"triton_helpers.rand4x({seed}, {offset}, {block})"
        return f"tl.rand({seed}, {offset})"

    @staticmethod
    def _can_use_4x_random():
        return (
            isinstance(V.kernel, TritonKernel)
            and not isinstance(
                V.kernel, torch._inductor.select_algorithm.TritonTemplateKernel
            )
            and V.graph.get_current_device_or_throw().type == "cuda"
            and config.use_rand4x
            and V.kernel.triton_tensor_ndim() == 1
            and not config.align_random_eager
        )

    @staticmethod
    def rand_eager(seed, base_offset, threads_per_round, tid, vec):
        # vec: 4 for fp32, 8 for fp16/bf16
        tid_u32 = f"({tid}).to(tl.uint32)"
        denom = f"(({vec})*({threads_per_round}))"
        r = f"(({tid_u32})//({denom})*({vec}//4))"
        tid_trunc = f"(({tid_u32})%({denom}))"

        return f"triton_helpers.rand_eager_kernel({seed}, {base_offset}+{r}, {tid_trunc}, VEC={vec})"

    @staticmethod
    def randn(seed, offset):
        offset = f"({offset}).to(tl.uint32)"
        if TritonOverrides._can_use_4x_random():
            (block,) = V.kernel.dense_size_list()
            return f"triton_helpers.randn4x({seed}, {offset}, {block})"
        return f"tl.randn({seed}, {offset})"

    @staticmethod
    def randint64(seed, offset, low, high):
        offset = f"({offset}).to(tl.uint32)"
        return f"triton_helpers.randint64({seed}, {offset}, {low}, {high})"

    @staticmethod
    def load_seed(name, offset):
        raise NotImplementedError("ops.load_seed not implemented outside a kernel")

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def rsqrt(x):
        if torch.version.hip:
            return f"tl.rsqrt({x})"
        else:
            return f"libdevice.rsqrt({x})"

    @staticmethod
    @maybe_upcast_float32()
    def log1p(x):
        return f"libdevice.log1p({x})"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def tan(x):
        return f"libdevice.tan({x})"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def tanh(x):
        cse_var = V.kernel.cse.varname_map.get(x)
        if cse_var and hasattr(cse_var, "dtype"):
            dtype = cse_var.dtype
        else:
            dtype = None
        if (
            config.use_fast_math
            and torch.version.hip
            and get_triton_version() > (3, 5)
            and dtype != torch.float64
            and dtype is not None
        ):
            # Requires upstream Triton 3.6+ for latest fast_tanhf support
            # https://github.com/triton-lang/triton/pull/8551
            return f"libdevice.fast_tanhf({x})"
        else:
            return f"libdevice.tanh({x})"

    @staticmethod
    @maybe_upcast_float32()
    def sigmoid(x):
        if TritonOverrides._strict_cuda_pointwise():
            # CUDA eager uses exp and correctly rounded division at opmath precision.
            return f"libdevice.rcp_rn(1.0 + libdevice.exp(-({x})))"
        return f"tl.sigmoid({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def signbit(x):
        # x < 0 is wrong for -0.0 in floating point, so use libdevice for supported floating
        # dtypes on CUDA. On XPU, libdevice.signbit has a wrong float64 signature
        # (https://github.com/intel/intel-xpu-backend-for-triton/issues/7345); use a bitcast-based
        # sign-bit extraction as a workaround until the triton updates.
        if V.graph.get_current_device_or_throw().type == "xpu":
            return (
                f"({x}).to(tl.int64, bitcast=True) < 0 "
                f"if ({x}).dtype is tl.float64 "
                f"else (libdevice.signbit({x}) != 0) "
                f"if ({x}).dtype is tl.float32 "
                f"else {x} < 0"
            )
        return (
            f"(libdevice.signbit({x}) != 0) "
            f"if ({x}).dtype is tl.float32 or ({x}).dtype is tl.float64 "
            f"else {x} < 0"
        )

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def fmod(a, b):
        return f"libdevice.fmod({a}, {b})"

    @classmethod
    def pow(cls, a, b):
        result_dtype = get_dtype_handler().pow(a, b)
        if result_dtype is not None and is_integer_dtype(result_dtype):
            base = cls._cast_libdevice_arg(a, result_dtype)
            exponent = (
                cls.constant(b, torch.int64)
                if isinstance(b, torch._prims_common.Number)
                else f"{b}"
            )
            return f"triton_helpers.pow_integer({base}, {exponent})"

        any_needs_upcast = needs_upcast_to_float32(a) or needs_upcast_to_float32(b)
        pow_dtype = result_dtype
        if pow_dtype not in (torch.float32, torch.float64):
            # libdevice.pow only accepts fp32/fp64. Keep low-precision floating
            # cases on the existing fp32 path, and otherwise fall back to fp64
            # for symbolic integer scalar pow expressions like 2 ** ks0.
            pow_dtype = (
                torch.float32
                if low_precision_fp(result_dtype) or any_needs_upcast
                else torch.float64
            )
        if pow_dtype == torch.float64 and not device_supports_fp64(
            V.graph.current_device
        ):
            pow_dtype = torch.float32
            if result_dtype == torch.float64:
                result_dtype = torch.float32

        cast_a = cls._cast_libdevice_arg(a, pow_dtype)
        cast_b = cls._cast_libdevice_arg(b, pow_dtype)
        result = f"libdevice.pow({cast_a}, {cast_b})"
        if result_dtype is not None and result_dtype != pow_dtype:
            if low_precision_fp(result_dtype):
                if any_needs_upcast:
                    result = f"{result}.to({triton_type(result_dtype)})"
            else:
                result = f"{result}.to({triton_type(result_dtype)})"
        return result

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def log(x):
        if config.eager_numerics.use_pytorch_libdevice:
            # Strict numerics should use the backend math library entry point.
            # On ROCm this maps to OCML and avoids Triton's generic log lowering.
            return f"libdevice.log({x})"
        return f"tl_math.log({x})"

    @staticmethod
    @maybe_upcast_float32(convert_output=False)
    # pyrefly: ignore [bad-override]
    def isinf(x):
        return f"libdevice.isinf({x}).to(tl.int1)"

    @staticmethod
    @maybe_upcast_float32(convert_output=False)
    # pyrefly: ignore [bad-override]
    def isnan(x):
        return f"libdevice.isnan({x}).to(tl.int1)"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def round(x):
        return f"libdevice.nearbyint({x})"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def floor(x):
        return f"libdevice.floor({x})"

    @staticmethod
    def floordiv(a, b):
        # See the comment in lowering.div_mode. a and b are integer type.
        # Notice that // in triton behaves as truncdiv instead of floordiv.
        #
        # We avoid feeding negative values into Triton's // operator because
        # Triton's AxisInfo analysis incorrectly deduplicates signed division
        # results for contiguous inputs (triton-lang/triton#XXXX). Instead we
        # use bitwise complement (~) to make the dividend non-negative:
        #   floor_div(a, b) = ~(~a // b) when a < 0, a // b when a >= 0
        # For negative b we negate both operands first.
        zero = ops.constant(0, torch.int32)
        one = ops.constant(1, torch.int32)
        # Guard against integer division by zero before the division to
        # avoid undefined behavior (LLVM may optimize away a post-division
        # check assuming UB doesn't happen). Replace b with 1 when b is 0
        # so the division is safe, then select 0 as the final result.
        b_zero = ops.eq(b, zero)
        b = ops.where(b_zero, one, b)
        b_neg = ops.lt(b, zero)
        # 0 - a overflows when a is the minimum value. When both are negative,
        # divide a - b instead, which can't overflow, and add 1:
        # floor(a / b) == floor((a - b) / b) + 1.
        shift = ops.logical_and(b_neg, ops.lt(a, zero))
        a = ops.where(shift, ops.sub(a, b), a)
        a = ops.where(b_neg, ops.sub(zero, a), a)
        b = ops.where(b_neg, ops.sub(zero, b), b)
        a_neg = ops.lt(a, zero)
        a = ops.where(a_neg, ops.bitwise_not(a), a)
        quot = ops.truncdiv(a, b)
        quot = ops.where(a_neg, ops.bitwise_not(quot), quot)
        quot = ops.where(shift, ops.add(quot, one), quot)
        return ops.where(b_zero, zero, quot)

    @staticmethod
    # pyrefly: ignore [bad-override]
    def sign(x):
        z = ops.constant(0, torch.int32)
        left = ops.to_dtype((ops.lt(z, x)), torch.int8)
        right = ops.to_dtype((ops.lt(x, z)), torch.int8)
        sub = ops.sub(left, right)
        return f"{sub}.to({x}.dtype)"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def trunc(x):
        return f"libdevice.trunc({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def truncdiv(a, b):
        # See the comment in lowering.div_mode. a and b are integer type.
        # Notice that // in triton behaves as truncdiv instead of floordiv
        return f"{a} // {b}"

    @staticmethod
    @maybe_upcast_float32()
    # pyrefly: ignore [bad-override]
    def ceil(x):
        return f"libdevice.ceil({x})"


# Register the custom pow override after class creation so type checkers see
# a plain callable instead of the class-body staticmethod descriptor.
OpDtypeSupport.register_upcast(TritonOverrides.atan, True)
OpDtypeSupport.register_upcast(TritonOverrides.pow, True)
TritonOverrides._initialize_pointwise_overrides("triton")


class TritonKernelOverrides(TritonOverrides):
    """Map element-wise ops to Triton within a TritonKernel

    Unlike TritonOverrides, these assume the code is going to be inserted into
    the body of the main triton kernel and so it may use indexing and mask
    variables which are assumed to already be defined in the current scope.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # happens in __init__ unlike _initialize_pointwise_overrides
        # because the libdevice registrations are populated during lowerings
        self._setup_libdevice_routing()

    @classmethod
    @functools.cache
    def _setup_libdevice_routing(cls):
        """Set up routing to libdevice implementations for fp64 inputs."""

        from torch._inductor.codegen.common import OpDecompositions

        for fn_name in torch._inductor.utils.op_requires_libdevice_fp64:
            if not hasattr(cls, fn_name):
                raise AssertionError(f"missing method {fn_name} on {cls}")
            original_impl = getattr(cls, fn_name)

            def decomposition_router(x, _original_impl, _fn_name):
                if x.dtype != torch.float64:
                    return _original_impl(x)
                else:
                    return getattr(OpDecompositions, _fn_name)(x).value

            if fn_name == "sigmoid":
                if not hasattr(OpDecompositions, "sigmoid"):
                    raise AssertionError("OpDecompositions must define sigmoid")
                fn = functools.partial(
                    decomposition_router, _original_impl=original_impl, _fn_name=fn_name
                )
                fn.__name__ = fn_name  # type: ignore[attr-defined]
                setattr(cls, fn_name, staticmethod(fn))
                continue

            def dtype_router(x, _original_impl, _fn_name):
                if x.dtype == torch.float64:
                    return f"libdevice.{_fn_name}({x})"
                else:
                    return _original_impl(x)

            fn = functools.partial(
                dtype_router, _original_impl=original_impl, _fn_name=fn_name
            )
            fn.__name__ = fn_name  # type: ignore[attr-defined]
            setattr(cls, fn_name, staticmethod(fn))

    @classmethod
    def constant(cls, value, dtype):
        # NOTE: Cannot use shape=[] as it's not supported by triton-rocm
        # We could use shape=[1] instead but starting with the correct
        # ndim avoids extra `tt.expand_dim` ops appearing in the triton IR.
        ndim = (
            2
            if V.kernel._use_xpu_native_matmul_2d_epilogue()
            else V.kernel.triton_tensor_ndim()
        )
        shape = [1] * ndim
        return cls._shaped_constant(value, dtype, shape=shape)

    @classmethod
    def index_expr(cls, expr, dtype):
        expr = _materialize_trunc_to_float_expr(expr, dtype)
        indexing = V.kernel.indexing(
            expr, block_ptr=False, tma_compatibility_checker=None
        )
        if not isinstance(indexing, IndexingOptions):
            raise AssertionError(f"expected IndexingOptions, got {type(indexing)}")

        shape: BlockShapeType
        if indexing.expand_shape:
            shape = indexing.expand_shape
        else:
            shape = TritonSymbols.get_block_shape(indexing.index)

        # Our sympy expr printing casts to the current kernel index dtype.
        # We only respect non-int32/int64 dtypes and otherwise use the current
        # kernel indexing dtype. Value-producing uses that need to preserve an
        # explicit int dtype are rewritten to value_expr.
        index_dtype = V.kernel.get_index_dtype_as_torch_dtype()
        if dtype in (torch.int32, torch.int64):
            cast_dtype = index_dtype
        else:
            cast_dtype = dtype
        # to_dtype(..., use_compute_types=True) emits the Triton compute type
        # for cast_dtype, so the CSE metadata must be derived from that same
        # dtype.  For example, float16 requests emit tl.float32 when compute
        # upcasting is enabled, and should be recorded as torch.float32.
        output_dtype = upcast_compute_type(cast_dtype)
        var = V.kernel.cse.generate(
            V.kernel.compute,
            cls.to_dtype(f"({indexing.index_str})", cast_dtype),
            dtype=output_dtype,
            bounds=get_bounds_index_expr(expr),
            shape=shape,
        )

        var.mask_vars = indexing.mask_vars
        if config.triton.mask_aware_index_simplification:
            # Loads simplify indices before precomputed sizes are substituted.
            var.index_expr = V.graph.sizevars.remove_precomputed_replacements(
                indexing.index
            )
        if (
            V.kernel._use_xpu_native_matmul_2d_epilogue()
            and var.shape is not None
            and len(var.shape) == 3
            and str(var.shape[2]) == "1"
        ):
            shape_2d = tuple(var.shape[:2])
            reshaped_expr = triton_reshape(str(var), list(var.shape), list(shape_2d))
            var_2d = V.kernel.cse.generate(
                V.kernel.compute,
                reshaped_expr,
                dtype=var.dtype,
                bounds=var.bounds,
                shape=shape_2d,
            )
            var_2d.mask_vars = var.mask_vars
            var_2d.index_expr = var.index_expr
            return var_2d
        return var

    @classmethod
    def indirect_indexing(cls, var, size, check=True, wrap_neg=True):
        if (
            V.kernel._use_xpu_native_matmul_2d_epilogue()
            and isinstance(var, TritonCSEVariable)
            and var.shape is not None
            and len(var.shape) == 2
        ):
            var_3d = V.kernel.cse.generate(
                V.kernel.compute,
                f"{var}[:, :, None]",
                dtype=var.dtype,
                bounds=var.bounds,
                shape=(*var.shape, 1),
            )
            var_3d.mask_vars = var.mask_vars
            var_3d.zero_in_autotune_block = var.zero_in_autotune_block
            var = var_3d
        return sympy_index_symbol(str(var))

    @classmethod
    def value_expr(cls, expr, dtype):
        """
        Like :meth:`index_expr`, but honors ``dtype`` by setting the kernel
        index dtype before emitting, with floating-point compute promotion.
        """
        dtype = upcast_compute_type(dtype)
        real_index_dtype = V.kernel._index_dtype
        V.kernel._index_dtype = (
            dtype if dtype in (torch.int32, torch.int64) else torch.int64
        )
        try:
            var = cls.index_expr(expr, dtype)
        finally:
            V.kernel._index_dtype = real_index_dtype
        source_dtype = var.dtype
        if real_index_dtype != dtype or var.dtype != dtype:
            converted = V.kernel.cse.generate(
                V.kernel.compute,
                f"({var}).to({triton_type(dtype)})",
                dtype=dtype,
                shape=var.shape,
            )
            # the cast is only valid where the index expression is, and a later
            # indirect_indexing bounds assert needs that mask
            converted.mask_vars = var.mask_vars
            if config.triton.mask_aware_index_simplification:
                converted.index_expr = var.index_expr
            var = converted
        if (
            config.triton.mask_aware_index_simplification
            and dtype == torch.int32
            and (real_index_dtype == torch.int64 or source_dtype == torch.int64)
            and not _index_expr_fits_in_int32(expr)
        ):
            # Preserve a symbolic index through int64-to-int32 narrowing only
            # when the cast is statically lossless.
            var.index_expr = None
        return var

    @staticmethod
    def masked(mask, body, other):
        """Evaluate ``body`` under ``mask``, filling masked-out lanes with ``other``."""
        if mask is not None and torch.version.hip is not None:
            original_mask = mask
            mask = V.kernel.cse.generate(
                V.kernel.compute,
                f"{mask}.to(tl.int1)",
                dtype=torch.bool,
                shape=mask.shape,
            )
            if config.triton.mask_aware_index_simplification and isinstance(
                original_mask, TritonCSEVariable
            ):
                mask.mask_axioms = original_mask.mask_axioms

        nodes = body.graph.find_nodes(op="output")
        if not nodes:
            raise AssertionError("graph for body does not contain an output")

        need_where = False
        # If we have a tl.load with a masking operator and no other value
        # we can add the mask here and the other value to the tl.load
        # operator to save the branching cost.
        for node in nodes:
            for arg in node.args:
                if (
                    arg.target != "load"
                    or should_unwrap_unspec_arg(arg.args[1])
                    # A load whose producer is fused into this kernel is
                    # served from the CSE store cache and emits no tl.load,
                    # so the masked-load `other` would be silently dropped;
                    # fall back to an explicit tl.where.
                    or arg.args[1] in V.kernel.cse.store_cache
                ):
                    need_where = True
                    break

        value = None if need_where else other

        load_mask = mask
        if (
            V.kernel._use_xpu_native_matmul_2d_epilogue()
            and isinstance(mask, TritonCSEVariable)
            and mask.shape is not None
            and len(mask.shape) == 2
        ):
            load_mask = V.kernel.cse.generate(
                V.kernel.compute,
                f"{mask}[:, :, None]",
                dtype=mask.dtype,
                bounds=mask.bounds,
                shape=(*mask.shape, 1),
            )
            load_mask.mask_vars = mask.mask_vars

        with V.kernel.mask_loads(load_mask, value=value) as new_mask:
            result = body()

        if need_where:
            # Remove once CSEVariables track the dtype
            if result.bounds.is_bool:
                other = bool(other)
            # Take dtype from result to prevent accidental promotion
            other = V.kernel.cse.generate(
                V.kernel.compute,
                f"tl.full({result}.shape, {constant_repr(other)}, {result}.dtype)",
                bounds=ValueRanges.wrap(other),
                dtype=result.dtype,
                shape=result.shape,
            )
            where_mask = new_mask
            if (
                isinstance(new_mask, TritonCSEVariable)
                and new_mask.shape is not None
                and len(new_mask.shape) == 3
                and str(new_mask.shape[2]) == "1"
                and result.shape is not None
                and len(result.shape) == 2
            ):
                shape_2d = tuple(new_mask.shape[:2])
                where_mask = V.kernel.cse.generate(
                    V.kernel.compute,
                    triton_reshape(str(new_mask), list(new_mask.shape), list(shape_2d)),
                    dtype=new_mask.dtype,
                    bounds=new_mask.bounds,
                    shape=shape_2d,
                )
                where_mask.mask_vars = new_mask.mask_vars
            ret = ops.where(where_mask, result, other)
        else:
            ret = result

        ret.mask_vars.discard(new_mask)
        return ret

    @staticmethod
    def load_seed(name, offset):
        var = V.kernel.args.input(name)
        return (
            f"tl.load({var} + {V.kernel.args.seed_offset('load_seed_offset', offset)})"
        )

    @staticmethod
    # pyrefly: ignore [bad-override]
    def frexp(x):
        cache_key = f"frexp({x})"
        if cse_val := V.kernel.cse.try_get(cache_key):
            return cse_val

        mantissa = V.kernel.cse.newvar(dtype=x.dtype, shape=x.shape)
        exponent = V.kernel.cse.newvar(dtype=torch.int32, shape=x.shape)
        V.kernel.compute.writeline(
            f"{mantissa}, {exponent} = triton_helpers.frexp({x})"
        )
        V.kernel.cse.put(cache_key, (mantissa, exponent))
        return (mantissa, exponent)

    @staticmethod
    # pyrefly: ignore [bad-override]
    def partial_accumulate(
        name: str,
        reduction_type: str,
        value: CSEVariable,
        extra_meta: dict[str, Any],
    ) -> None:
        raise NotImplementedError


class HelperFunctions:
    """An ordered set of helper functions."""

    _templates_seen: dict[str, str]  # Template code to function name
    finalized_helpers: list[str]

    def __init__(self) -> None:
        self._templates_seen = {}
        self.finalized_helpers = []

    def add(self, template_code: str, *, base_name="_triton_helper_fn") -> str:
        """This accepts a function definition with the function name
        left as a format specifier e.g.

            @triton.jit
            def {name}(arg0, arg1):
                return arg0 + arg1

        We add the templated code to the function set and return the name
        assigned to that function.

        """
        existing_name = self._templates_seen.get(template_code)
        if existing_name is not None:
            # Don't duplicate existing helpers
            return existing_name

        name = f"{base_name}{len(self.finalized_helpers)}"
        self._templates_seen[template_code] = name
        self.finalized_helpers.append(template_code.format(name=name))
        return name

    def __iter__(self):
        return iter(self.finalized_helpers)

    def __getitem__(self, idx):
        return self.finalized_helpers[idx]


@dataclasses.dataclass
class BlockParameters:
    """
    Class representing ND block dimensions, for block pointer analysis.
    """

    shape: list[sympy.Expr] = dataclasses.field(default_factory=list)
    block_shape: list[sympy.Expr] = dataclasses.field(default_factory=list)
    strides: list[sympy.Expr] = dataclasses.field(default_factory=list)
    offsets: list[sympy.Expr] = dataclasses.field(default_factory=list)
    base_offset: sympy.Expr = sympy.S.Zero

    @dataclasses.dataclass
    class StrideSorter:
        original_strides: list[int]
        sort_idx: list[int]
        revert_sort_idx: list[int] = dataclasses.field(init=False)

        def __post_init__(self):
            if len(self.original_strides) <= 0:
                raise AssertionError("original_strides must be non-empty")
            if len(self.sort_idx) != len(self.original_strides):
                raise AssertionError(
                    f"expected len(sort_idx) == len(original_strides), got {len(self.sort_idx)} != {len(self.original_strides)}"
                )

            identity_sort_idx = list(range(len(self.original_strides)))
            self._is_identity = self.sort_idx == identity_sort_idx

            # Set revert_sort_idx
            sorted_dims_by_strides_map = {k: i for i, k in enumerate(self.sort_idx)}
            self.revert_sort_idx = [
                sorted_dims_by_strides_map[i]
                for i in range(len(sorted_dims_by_strides_map))
            ]

        @property
        def is_identity(self):
            return self._is_identity

        @classmethod
        @abstractmethod
        def create(
            cls, original_strides: list[int | sympy.Expr], shape_env: ShapeEnv
        ) -> BlockParameters.StrideSorter:
            """Create a `StrideSorter` that can be used to sort block parameters."""

        def sort(self, attr):
            if not self.is_identity:
                return [attr[i] for i in self.sort_idx]
            return attr

        def revert(self, attr):
            if not self.is_identity:
                return [attr[i] for i in self.revert_sort_idx]
            return attr

    @dataclasses.dataclass
    class IdentityStrideSorter(StrideSorter):
        def __post_init__(self):
            super().__post_init__()

        @classmethod
        def create(
            cls, original_strides: list[int | sympy.Expr], shape_env: ShapeEnv
        ) -> BlockParameters.StrideSorter:
            return cls(
                original_strides=original_strides,
                sort_idx=list(range(len(original_strides))),
            )

    @dataclasses.dataclass
    class TensorDecriptorStrideSorter(StrideSorter):
        """
        Sorts BlockParameters dimensions with strides in descending order.
        """

        def __post_init__(self):
            super().__post_init__()

        @classmethod
        def create(
            cls, original_strides: list[int | sympy.Expr], shape_env: ShapeEnv
        ) -> BlockParameters.StrideSorter:
            """
            If the strides are not all known constants or if the strides are already
            sorted in descending order, return identity sort.

            For example if block_shape @ strides is [Z0_BLOCK, XBLOCK, YBLOCK] @ [8, 1, 16]
            The indices to sort the strides in descending order will be [2, 0, 1].
            The indices to revert back to the original order will be [1, 2, 0].
            """
            identity_sort = list(range(len(original_strides)))
            try:
                # TODO: even if the strides are not in descending order the strides
                # may be tensor descriptor compliant
                # i.e. innermost stride == 1 and outer strides 16 byte aligned
                # We should benchmark the effect of applying a transpose to these
                # cases vs leaving them unsorted.
                sort_idx = utils.argsort_sym(shape_env, original_strides, reverse=True)
            except AssertionError:
                # Symbolic shapes, failed to evaluate comparison expression
                sort_idx = identity_sort

            return cls(
                original_strides=original_strides,
                sort_idx=sort_idx,
            )

    def __add__(self, other: BlockParameters) -> BlockParameters:
        """
        Concatenates dimension parameters and adds base offsets.
        """
        cls = type(self)
        a, b = tuple(dataclasses.asdict(x) for x in (self, other))
        return cls(**{key: a[key] + b[key] for key in a})

    def maybe_sort_with_stride_order(
        self, stride_sorter_cls: type[StrideSorter], shape_env: ShapeEnv
    ) -> tuple[BlockParameters, BlockParameters.StrideSorter]:
        """
        Sort `BlockParameter` with stride_sorter_cls. Returns block parameters
        as well as a `StrideSorter` which contains information on how the sort
        can be reverted.
        """
        stride_sorter = stride_sorter_cls.create(self.strides, shape_env=shape_env)
        params = dataclasses.replace(
            self,
            shape=stride_sorter.sort(self.shape),
            block_shape=stride_sorter.sort(self.block_shape),
            strides=stride_sorter.sort(self.strides),
            offsets=stride_sorter.sort(self.offsets),
        )
        return params, stride_sorter

    def remove_dims(self, removable_dims: list[bool]) -> BlockParameters:
        """
        Remove dimensions where removable_dims is True.
        """

        def filter_dims(it):
            return [
                item
                for item, is_removable in zip(it, removable_dims)
                if not is_removable
            ]

        return dataclasses.replace(
            self,
            shape=filter_dims(self.shape),
            block_shape=filter_dims(self.block_shape),
            strides=filter_dims(self.strides),
            offsets=filter_dims(self.offsets),
        )


class CooperativeReductionWorkspaceCache:
    """
    The scratch space used for cooperative reductions can be reused
    after two reduction loops.  This keeps track of what can be reused.
    """

    def __init__(self, args):
        self.args = args
        self.current_loop = []
        self.prior_loop = []
        self.ready_for_reuse = collections.defaultdict(collections.deque)
        self.loop_count = 0
        self.store_count = 0

    def allocate(self, nbytes: sympy.Expr):
        cached = self.ready_for_reuse.get(nbytes)
        if cached:
            return cached.popleft()
        ws_name, _, ws_offset = self.args.workspace(nbytes, False)
        self.current_loop.append((nbytes, ws_name, ws_offset))
        return (ws_name, ws_offset)

    def on_loop_end(self):
        # Buffers can be reused after 2 loop ends
        for nbytes, ws_name, ws_offset in self.prior_loop:
            self.ready_for_reuse[nbytes].append((ws_name, ws_offset))
        self.prior_loop = self.current_loop
        self.current_loop = []
        self.loop_count += 1

    def increment_store_count(self):
        prior = self.store_count
        self.store_count += 1
        return prior


@dataclasses.dataclass
class FixedTritonConfig:
    config: dict[str, int]

    def __getitem__(self, item):
        return self.config[item]

    def __contains__(self, item):
        return item in self.config


TritonCSEKey = str | tuple[str, str]
LoadIndexBasis = tuple[IterationRangesEntry, ...]
LoadIndexBases = tuple[LoadIndexBasis | None, ...]


@dataclasses.dataclass(frozen=True)
class _UnresolvedLoadIndexState:
    """First live load, recorded without performing range analysis."""

    index: sympy.Expr
    result: sympy.Expr


@dataclasses.dataclass(frozen=True)
class _ResolvedLoadIndexState:
    """Last load result plus split bases resolved from an earlier live load."""

    index: sympy.Expr
    result: sympy.Expr
    bases: LoadIndexBases


LoadIndexState = _UnresolvedLoadIndexState | _ResolvedLoadIndexState


class TritonCSE(CSE[TritonCSEVariable, TritonCSEKey]):
    """
    Subclasses CSE to apply the current load mask to the cache key to avoid CSEing
    variables across separate masked blocks.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._load_index_states: dict[TritonCSEKey, LoadIndexState] = {}

    def invalidate(self, keep_vars: OrderedSet[CSEVariable]) -> None:
        super().invalidate(keep_vars)
        self._load_index_states.clear()

    def augment_key(self, cache_key: str) -> TritonCSEKey:
        if mask := V.kernel._load_mask:
            return (cache_key, mask.name)
        else:
            return cache_key


@dataclasses.dataclass
class TMACompatibilityChecker:
    """
    Checks if the TMA API can be used for load / store triton operations.
    """

    kernel: TritonKernel
    dtype: torch.dtype
    for_store: bool
    force: bool
    # Inductor buffer name being loaded from / stored to.
    buffer_name: str | None = None
    # Triton argument name used to track whether host-side TMA is materializable.
    arg_name: str | None = None
    # Compilation- and device-scoped; see _gfx1250_capable.
    _gfx1250_cache: tuple[torch.device, bool] | None = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self):
        self.failed_debug_prefix = "Cannot use TMA descriptor for load / store since: "

    def _gfx1250_capable(self, device: torch.device) -> bool:
        """Cache the gfx1250 descriptor probe for this checker only.

        ``_gfx1250_device_prereqs`` is deliberately not memoized process-wide, so
        a transient device-property failure cannot disable TDM everywhere.
        Re-probes on a device change rather than assuming one checker cannot
        span devices.
        """
        cached = self._gfx1250_cache
        if cached is not None and cached[0] == device:
            return cached[1]
        capable = self.kernel.tensor_descriptor_enabled and (
            use_gfx1250_descriptor_codegen(device)
        )
        self._gfx1250_cache = (device, capable)
        return capable

    def _is_xpu_native_matmul_descriptor_eligible(self, device: torch.device) -> bool:
        """Whether this access qualifies for XPU Xe2+ tensor descriptors in
        native_matmul kernels without requiring the global use_tensor_descriptor
        flag (which also affects pointwise/reduction kernels)."""
        if (
            device.type != "xpu"
            or not self.kernel.is_native_matmul
            or self.kernel.override_tensor_descriptor is False
            or self.dtype not in (torch.bfloat16, torch.float16)
            or not has_triton_stable_tma_api()
        ):
            return False
        from torch.xpu._utils import get_xpu_arch, XPUArch

        return get_xpu_arch(device) >= XPUArch.Xe2

    # Also see Note: TMA API Restrictions for the below
    def can_use_tma(
        self,
    ) -> bool:
        """Return whether this load or store can use Triton tensor descriptors."""
        if self.force:
            return True

        device = V.graph.get_current_device_or_throw()
        device_type = device.type
        if device_type == "cpu":
            if not (
                self.kernel.tensor_descriptor_enabled
                and has_triton_cpu_backend()
                and has_triton_stable_tma_api()
            ):
                log.debug(
                    "%s Requires Triton CPU backend and `use_tensor_descriptor` option enabled",
                    self.failed_debug_prefix,
                )
                return False
            # CPU tensor descriptors are lowered by the CPU backend instead of
            # CUDA TMA hardware, so the CUDA dtype map and 16-byte store
            # constraints below do not apply.
            return True

        # Probe gfx1250 first: ROCm devices also have device_type == "cuda".
        # The cached result avoids an uncached CUDA capability query below.
        # Capability skips the conjunct below, including use_tensor_descriptor
        # and has_triton_stable_tma_api(). That is safe because
        # use_gfx1250_descriptor_codegen establishes the same ground itself, not
        # because those checks would have failed: it requires
        # use_tensor_descriptor and assume_aligned_inputs, and its device probe
        # requires ROCm >= 7.14, gfx1250, and has_triton_amd_tdm_device, which
        # imports the same triton.language.make_tensor_descriptor.
        gfx1250_capable = self._gfx1250_capable(device)
        xpu_native_mm = self._is_xpu_native_matmul_descriptor_eligible(device)
        if (
            not gfx1250_capable
            and not xpu_native_mm
            and not (
                (
                    (
                        device_type == "cuda"
                        and torch.cuda.get_device_capability()[0] >= 9
                        and config.assume_aligned_inputs
                    )
                    or device_type == "xpu"
                )
                and self.kernel.tensor_descriptor_enabled
                and has_triton_stable_tma_api()
            )
        ):
            log.debug(
                "%s Requires use_tensor_descriptor=True and a supported backend: "
                "CUDA cc>=9.0 with the stable descriptor API (upstream triton>=3.4.0) "
                "and assume_aligned_inputs=True; XPU with the stable descriptor API; "
                "or TDM-capable gfx1250 with ROCm>=7.14 and assume_aligned_inputs=True",
                self.failed_debug_prefix,
            )
            return False

        # These all settle on XBLOCK=1, so the store cannot reach TMA's 16-byte
        # minimum and must fall back off the tensor descriptor.
        if self.for_store and (
            self.kernel.no_x_dim or self.kernel.features.has_strict_multirow_reduction()
        ):
            log.debug(
                "%s stores with XBLOCK=1 cannot transfer 16 bytes.",
                self.failed_debug_prefix,
            )
            return False

        supported_dtypes = (
            _TDM_SUPPORTED_DTYPES if gfx1250_capable else _TMA_SUPPORTED_DTYPES
        )
        if self.dtype not in supported_dtypes:
            log.debug(
                "%s dtype %s is not in %s.",
                self.failed_debug_prefix,
                self.dtype,
                supported_dtypes,
            )
            return False

        return True

    def is_compatible_with_fixed_mix_order(
        self, indexing: TensorDescriptorOptions
    ) -> bool:
        if not (
            self.kernel.mix_order_reduction
            and self.kernel.fixed_config
            and self.kernel.fixed_config["NUM_STAGES"] != 1
        ):
            return True
        if self.arg_name is not None and self.kernel._can_materialize_host_tma(
            self.arg_name, indexing, self.dtype
        ):
            return True
        log.debug(
            "%s fixed multi-stage mix-order kernels cannot use device-side TMA",
            self.failed_debug_prefix,
        )
        return False

    def can_use_32bit_indexing(self) -> bool:
        """Whether this access can use int32 tensor-descriptor coordinates.

        Triton tensor-descriptor offsets are int32 even when another access in
        the same kernel requires int64 pointer arithmetic.  A freshly allocated
        small output can therefore still use a TMA store in such a kernel.  Be
        conservative for loads: a small view can alias a much larger allocation,
        and proving its descriptor-local coordinate range needs more information
        than the buffer layout currently exposes here.
        """
        if self.kernel.index_dtype == "tl.int32":
            return True
        # Forced template TMA accesses index per dim, bounded by the template's
        # sizes, which use_triton_tma_template already range-checks.
        if self.force:
            return True
        device = V.graph.get_current_device_or_throw()
        xpu_native_mm = self._is_xpu_native_matmul_descriptor_eligible(device)
        if self.buffer_name is None or (
            not xpu_native_mm and (not self.for_store or device.type != "cuda")
        ):
            return False

        buffer = V.graph.try_get_buffer(self.buffer_name)
        output_node = getattr(self.kernel, "output_node", None)
        if (
            buffer is None
            and output_node is not None
            and output_node.get_name() == self.buffer_name
        ):
            buffer = output_node
        while isinstance(buffer, ir.MutableBox):
            buffer = buffer.data
        if not isinstance(buffer, ir.Buffer) or not buffer.has_tensor_output():
            return False

        sizevars = V.graph.sizevars
        layout = buffer.get_layout()
        storage_size = V.graph.get_allocation_storage_size(buffer)
        return (
            sizevars.statically_known_geq(layout.offset, 0)
            and all(
                sizevars.statically_known_geq(stride, 0) for stride in layout.stride
            )
            and _descriptor_shape_fits_in_int32(V.graph.get_allocation_size(buffer))
            and sizevars.statically_known_leq(
                storage_size, torch.iinfo(torch.int32).max
            )
        )

    def are_block_parameters_compatible(
        self,
        block_params: BlockParameters,
        constant_offset: sympy.Expr | int = 0,
    ) -> bool:
        """
        Check if the block parameters are valid for TMA.
        If force, the check is decided from size hints, and the alignment it
        relied on is then guarded, as can_use_tma does for Triton templates.
        """
        if not self._are_block_parameters_compatible(block_params, constant_offset):
            return False
        return not self.force or self._guard_forced_alignment(
            block_params, constant_offset
        )

    def _guard_forced_alignment(
        self,
        block_params: BlockParameters,
        constant_offset: sympy.Expr | int,
    ) -> bool:
        """
        A forced access can have a dynamic dim the template's can_use_tma never
        checked, e.g. an epilogue input's outer dim, so the alignment that held
        on the hints is guarded here. Under AOTI, which does not check guards,
        it must be statically provable instead.
        """
        sizevars = V.graph.sizevars
        # Expand precomputed sizes (ps0 for e.g. 2*s0), which have no ShapeEnv
        # range to guard on.
        strides = [
            sizevars.remove_precomputed_replacements(sympy.sympify(st))
            for st in block_params.strides
        ]
        offset = sizevars.remove_precomputed_replacements(
            sympy.sympify(constant_offset)
        )
        # Constant requirements were already decided by the hint check. Mod
        # requires a non-negative dividend, so the offset's alignment is checked
        # on its magnitude; strides are required to be non-negative.
        requirements = [sympy.Eq(strides[-1], 1)]
        requirements += [sympy.Ge(st, 0) for st in strides[:-1] if st.free_symbols]
        if V.graph.get_current_device_or_throw().type != "cpu":
            element_size = self.dtype.itemsize
            requirements += [
                sympy.Eq(Mod(expr * element_size, 16), 0)
                for expr in (*strides[:-1], sympy.Abs(offset))
                if expr.free_symbols
            ]
        requirements = [r for r in requirements if r.free_symbols]
        if V.graph.aot_mode:
            return all(sizevars.statically_known_true(r) for r in requirements)
        return all(sizevars.guard_or_false(r) for r in requirements)

    def _are_block_parameters_compatible(
        self,
        block_params: BlockParameters,
        constant_offset: sympy.Expr | int = 0,
    ) -> bool:
        device = V.graph.get_current_device_or_throw()
        device_type = device.type
        if self.force:
            strides = [
                V.graph.sizevars.replace_backed_symbols_with_hints(st)
                for st in block_params.strides
            ]
            constant_offset_expr = V.graph.sizevars.replace_backed_symbols_with_hints(
                sympy.sympify(constant_offset)
            )
        else:
            strides = block_params.strides
            constant_offset_expr = sympy.sympify(constant_offset)

        # Scope these shared descriptor constraints to the new gfx1250 path
        # to preserve CUDA/XPU eligibility. Rank 1-5 is a Triton descriptor
        # API limit, also enforced by the dense path's _is_tma_compatible.
        # Without force, symbolic int32 bounds must already be provable; an
        # in-range hint alone is not enough.
        if self._gfx1250_capable(device):
            # Resolve backed shape hints only where the TDM range check uses them.
            # Without force, still expand precomputed sizes: BlockDescriptorOptions
            # .create rewrites a composite extent such as s0*s1 into an opaque ps0
            # that has no ShapeEnv range, so the bound below would fail to prove
            # even when both factors are bounded. The force path already expands
            # these inside replace_backed_symbols_with_hints.
            shape = (
                [
                    V.graph.sizevars.replace_backed_symbols_with_hints(sz)
                    for sz in block_params.shape
                ]
                if self.force
                else [
                    (
                        V.graph.sizevars.remove_precomputed_replacements(sz)
                        if isinstance(sz, sympy.Expr)
                        else sz
                    )
                    for sz in block_params.shape
                ]
            )
            if not 1 <= len(shape) <= 5:
                log.debug(
                    "%s TDM descriptors require rank between 1 and 5. Shape is: %s",
                    self.failed_debug_prefix,
                    shape,
                )
                return False
            if not _descriptor_shape_fits_in_int32(shape):
                log.debug(
                    "%s TDM descriptor dimensions must fit in int32. Shape is: %s",
                    self.failed_debug_prefix,
                    shape,
                )
                return False

        if self._is_xpu_native_matmul_descriptor_eligible(device):
            # Xe2 2D/3D block descriptors require rank 2-3, int32 dims,
            # non-negative strides, and a 4-byte aligned logical inner extent
            # (rejects sliced odd-K/inner bf16/fp16 tensors).
            shape = [
                (
                    V.graph.sizevars.remove_precomputed_replacements(sz)
                    if isinstance(sz, sympy.Expr)
                    else sz
                )
                for sz in block_params.shape
            ]
            if not 2 <= len(shape) <= 3:
                return False
            if not _descriptor_shape_fits_in_int32(shape):
                return False
            if not all(
                V.graph.sizevars.statically_known_geq(st, 0) for st in strides[:-1]
            ):
                return False
            # Xe2 2D block loads require >= 64-byte surface pitch on outer
            # strides (pitch < 64B, e.g. fp16 N=16 -> 32B, misreads rows) and
            # a 4-byte aligned logical inner extent.
            if not all(
                V.graph.sizevars.statically_known_geq(
                    st * self.dtype.itemsize, sympy.Integer(64)
                )
                for st in strides[:-1]
            ):
                log.debug(
                    "%s XPU 2D block descriptors require >= 64-byte outer stride pitch. Strides: %s",
                    self.failed_debug_prefix,
                    strides,
                )
                return False
            if not V.graph.sizevars.statically_known_equals(
                ModularIndexing(shape[-1] * self.dtype.itemsize, 1, sympy.Integer(4)),
                sympy.Integer(0),
            ):
                log.debug(
                    "%s XPU 2D block descriptors require 4-byte aligned inner dim width. Shape: %s",
                    self.failed_debug_prefix,
                    shape,
                )
                return False

        # The TMA API requires that the innermost stride is 1
        # and that the outer strides are 16 byte aligned
        if not V.graph.sizevars.statically_known_equals(strides[-1], sympy.Integer(1)):
            log.debug(
                "%s tensor descriptors require innermost stride to be 1. Strides are: %s",
                self.failed_debug_prefix,
                strides,
            )
            return False

        # Tensor descriptor strides are unsigned. A flipped view has a negative
        # stride, which a precomputed size can hide from the checks below.
        if self.force and not all(
            V.graph.sizevars.statically_known_geq(stride, 0) for stride in strides[:-1]
        ):
            log.debug(
                "%s tensor descriptors require non-negative strides. Strides are: %s",
                self.failed_debug_prefix,
                strides,
            )
            return False

        # Early return for Triton CPU
        if device_type == "cpu":
            return True

        element_size = self.dtype.itemsize
        for stride in strides[:-1]:
            if not V.graph.sizevars.statically_known_equals(
                ModularIndexing(stride * element_size, 1, sympy.Integer(16)),
                sympy.Integer(0),
            ):
                log.debug(
                    "%s TMA API requires outer strides to be 16 byte aligned. Dtype bytes: %d, strides: %s",
                    self.failed_debug_prefix,
                    element_size,
                    strides,
                )
                return False

        # Ensure the TMA descriptor base pointer maintains 16-byte alignment.
        # The actual kernel-side base pointer is computed as `in_ptr + constant_offset`.
        # While `in_ptr` is handled to be 16-byte aligned (see assume_aligned_inputs and copy_if_misaligned),
        # adding a constant element offset may break that alignment requirement.
        # We must verify that the resulting address remains 16-byte aligned after applying constant_offset.
        if not V.graph.sizevars.statically_known_equals(
            ModularIndexing(constant_offset_expr * element_size, 1, sympy.Integer(16)),
            sympy.Integer(0),
        ):
            log.debug(
                "%s TMA descriptor base must be 16 byte aligned but constant_offset=%s "
                "with %d-byte dtype yields a non-16-byte aligned base.",
                self.failed_debug_prefix,
                constant_offset_expr,
                element_size,
            )
            return False

        # When operations like slicing, as_strided, or view(dtype=...) are folded into
        # the kernel argument (for example, via reinterpret_tensor with a non-aligned
        # storage_offset), the resulting buffer's data_ptr may not be 16-byte aligned.
        if self.buffer_name is not None and is_unaligned_buffer_name(self.buffer_name):
            log.debug(
                "%s TMA descriptor base must be 16 byte aligned but buffer %s "
                "is recorded as unaligned (e.g. produced by a sub-pointer "
                "view / reinterpret_tensor).",
                self.failed_debug_prefix,
                self.buffer_name,
            )
            return False

        # Now compute the minimum value of the block type that is used
        # in the innermost block size that can guarantee that 16 bytes of data
        # can be loaded / stored.
        # Start with finding the innermost block type
        innermost_block_shape = block_params.block_shape[-1]

        # Pure singleton case
        if V.graph.sizevars.statically_known_equals(
            innermost_block_shape, sympy.Integer(1)
        ):
            log.debug(
                "%s innermost block shape cannot load 16 bytes. Block shape: %s",
                self.failed_debug_prefix,
                block_params.block_shape,
            )
            return False

        innermost_block_type = next(
            (
                symbol
                for symbol in sorted(innermost_block_shape.free_symbols, key=str)
                if (prefix := get_axis_prefix(symbol.name)) is not None
                and symbol.name == f"{prefix.upper()}BLOCK"
            ),
            None,
        )
        if innermost_block_type is None:
            log.debug(
                "%s innermost block shape has no configuration block symbol: %s",
                self.failed_debug_prefix,
                innermost_block_shape,
            )
            return False
        innermost_prefix = block_to_prefix(innermost_block_type.name)
        innermost_is_reduction = is_reduction_prefix(innermost_prefix)

        if (
            self.kernel.features.strict_reduction_rblock() == 1
            and innermost_is_reduction
        ):
            log.debug(
                "%s strict reduction linear accumulation requires a reduction block size of 1",
                self.failed_debug_prefix,
            )
            return False

        # For persistent reductions, the reduction block sizes are fixed at compile time.
        # Only apply this logic when the innermost block is a reduction block;
        # persistent reductions can still have pointwise-style loads where the innermost block is X/Y/Z,
        # and in that case we should fall back to the generic analysis below.
        if self.kernel.persistent_reduction and innermost_is_reduction:
            # For a discontiguous tensor, a 1D block will be split across several
            # dimensions, e.g. R0_BLOCK:
            # block_shape=[XBLOCK, ((R0_BLOCK + 31)//32), Min(1, ((R0_BLOCK + 31)//32)), Min(32, R0_BLOCK)]
            # The persistent R0_BLOCK will be a power of 2 that is at least r0_numel So it
            # should be guaranteed that Min(32, R0_BLOCK) * element_size >= 16
            persistent_rblock = self.kernel._get_persistent_reduction_block(
                self.kernel.numels[innermost_prefix]
            )
            innermost_block_bytes = (
                innermost_block_shape.subs({innermost_block_type: persistent_rblock})
                * element_size
            )
            if not V.graph.sizevars.statically_known_geq(
                innermost_block_bytes, sympy.Integer(16)
            ):
                log.debug(
                    "%s persistent reduction innermost block shape cannot transfer 16 bytes. Block shape: %s, persistent RBLOCK: %d",
                    self.failed_debug_prefix,
                    block_params.block_shape,
                    persistent_rblock,
                )
                return False

        else:
            # E.g. if the innermost block shape is Min(2, XBLOCK)
            # then the TMA API can only be used if the dtype has an 8 byte element
            # size so that 16 bytes of data can be loaded in the innermost dimension
            try:

                def indexing_div_rep(
                    x: sympy.Expr,
                    y: sympy.Expr,
                    z: sympy.Expr | None = None,
                ) -> sympy.Expr:
                    div = x / y
                    if z:
                        div = div % z
                    return div

                solve_expr = innermost_block_shape * element_size - 16
                # Sympy cannot handle FloorDiv and ModularIndexing well, so simplify
                solve_expr_simplified = solve_expr.replace(
                    FloorDiv, indexing_div_rep
                ).replace(ModularIndexing, indexing_div_rep)
                min_block_size = next_power_of_2(
                    int(
                        sympy.nsolve(
                            solve_expr_simplified,
                            innermost_block_type,
                            1,
                        )
                    )
                )

                if (
                    self.kernel.mix_order_reduction is True
                    and innermost_prefix == "x"
                    and (
                        self.kernel.rsplit_size % min_block_size != 0
                        or (
                            not self.kernel.fixed_config
                            and min_block_size > TRITON_MAX_MIX_ORDER_XBLOCK
                        )
                    )
                ):
                    log.debug(
                        "%s mix-order RSPLIT_SIZE=%d has no supported XBLOCK satisfying the minimum block size %d",
                        self.failed_debug_prefix,
                        self.kernel.rsplit_size,
                        min_block_size,
                    )
                    return False

                # TODO: min block size may be too large / introduce redundancy
                if min_block_size > self.kernel.max_block(innermost_prefix):
                    log.debug(
                        "%s the minimum block size to satisfy expression %s is too large: %d",
                        self.failed_debug_prefix,
                        solve_expr_simplified,
                        min_block_size,
                    )
                    return False

                # When no_x_dim is True, XBLOCK is fixed at 1. TMA cannot
                # be used if the innermost block is XBLOCK and the minimum
                # required size exceeds 1.
                if (
                    self.kernel.no_x_dim
                    and innermost_prefix == "x"
                    and min_block_size > 1
                ):
                    log.debug(
                        "%s no_x_dim kernel has XBLOCK fixed at 1 but TMA requires min block size %d",
                        self.failed_debug_prefix,
                        min_block_size,
                    )
                    return False

                # In combo kernels without per-subkernel blocks, XBLOCK is
                # shared and may be forced to 1 by a sibling sub-kernel.
                # Reject TMA when the innermost block is XBLOCK since we
                # cannot guarantee it will meet the 16-byte minimum.
                if (
                    self.kernel.is_combo_kernel
                    and not self.kernel.per_subkernel_blocks
                    and innermost_prefix == "x"
                    and min_block_size > 1
                ):
                    log.debug(
                        "%s combo kernel with shared XBLOCK cannot guarantee TMA min block size %d",
                        self.failed_debug_prefix,
                        min_block_size,
                    )
                    return False

                block_type_str = self.kernel.index_to_str(innermost_block_type)
                # Check block sizes if the user has provided a fixed triton config
                if self.kernel.fixed_config:
                    if min_block_size > self.kernel.fixed_config[block_type_str]:
                        log.debug(
                            "%s For block %s, fixed config block size %d is smaller "
                            "than the minimum required: %d",
                            self.failed_debug_prefix,
                            block_type_str,
                            self.kernel.fixed_config[block_type_str],
                            min_block_size,
                        )
                        return False
                else:
                    self.kernel._record_tma_min_block_size(
                        self.buffer_name,
                        block_type_str,
                        min_block_size,
                    )

            except ValueError:
                log.debug(
                    "%s innermost block shape cannot load 16 bytes. Block params: %s",
                    self.failed_debug_prefix,
                    block_params.block_shape,
                )
                return False

        return True

    def can_lift(self) -> bool:
        """
        Can you lift the make_tensor_descriptor
        call to the top of the kernel? This requires
        being certain that all of the shape, stride,
        and block_shape information is handled in arguments
        or top level definitions.

        Right now we assume this is always possible if you force TMA.
        """
        return self.force


# Reductions that may share a scalar kernel with an online softmax. Alone they
# keep the vector path until their shapes are swept like softmax was.
ARG_REDUCTION_TYPES = (
    "argmax",
    "argmin",
    "argmax_value",
    "argmin_value",
    "argmax_with_value",
    "argmin_with_value",
)
PLAIN_REDUCTION_TYPES = ("sum", "prod", "max", "min", "xor_sum")


def _max_autotune_reduction() -> bool:
    if config.max_autotune_reduction is not None:
        return config.max_autotune_reduction
    return config.max_autotune_pointwise


class TritonKernel(SIMDKernel[TritonCSEVariable]):
    """A class to represent a triton kernel and helpers to generate
    triton kernel programmatically
    """

    overrides = TritonKernelOverrides  # type: ignore[assignment]
    helper_functions: HelperFunctions
    kexpr: Callable[[sympy.Expr], str] = texpr
    allow_block_ptr = True
    tma_compatibility_checker_cls = TMACompatibilityChecker
    block_ptr_options_cls: type[BlockPtrOptions] = BlockPtrOptions
    tensor_descriptor_options_cls: type[TensorDescriptorOptions] = (
        TensorDescriptorOptions
    )
    transpose_discontiguous_tensor_descriptors_override: bool | None = None

    def __init__(
        self,
        tiling: dict[str, sympy.Expr],
        min_elem_per_thread=0,
        optimize_mask=True,
        fixed_config: FixedTritonConfig | None = None,
        hint_override: int | None = None,
        is_combo_kernel: bool = False,
        per_subkernel_blocks: bool = False,
        override_tensor_descriptor: bool | None = None,
        override_host_side_tma: bool | None = None,
        **kwargs,
    ) -> None:
        self.optimize_mask: bool = optimize_mask
        self.fixed_config = fixed_config
        self.is_combo_kernel: bool = is_combo_kernel
        self._from_combo_codegen = False
        self._is_first_combo_launch = False
        self._in_multi_kernel = False
        self._nvgemm_pdl_enabled = False
        self.per_subkernel_blocks: bool = per_subkernel_blocks
        self.override_tensor_descriptor = override_tensor_descriptor
        self.override_host_side_tma = override_host_side_tma
        super().__init__(tiling, **kwargs)
        self.cse = TritonCSE(self.newvar_prefix, self.suffix)
        # Cache of values that can be reused for the prologue.
        self.prologue_cache: dict[str, str] = {}
        self.prologue: IndentedBuffer = IndentedBuffer()
        self.post_loop_combine: IndentedBuffer = IndentedBuffer()
        self.post_loop_store: IndentedBuffer = IndentedBuffer()
        # Derived families share constants emitted in the function prologue.
        self._named_constants: dict[str, str] = {}
        self._named_constant_defs: IndentedBuffer = IndentedBuffer()
        self.outside_loop_vars = OrderedSet[Any]()
        self.min_elem_per_thread = min_elem_per_thread
        self.block_ptr_id = itertools.count()
        self.block_ptr_to_buffer = dict[str, str]()
        self.helper_functions = HelperFunctions()
        self.pointer_advancements: dict[str, dict[str, list[sympy.Expr]]] = {}
        self._tma_min_block_sizes_by_buffer: dict[str | None, dict[str, int]] = {}
        # TensorDescriptorOptions for pointwise/reduction kernels; template
        # kernels set a resolved {block_shape, shape, strides} dict directly
        # (see TritonTemplateKernel.tma_descriptor).
        self.host_tma_descriptor_args: dict[
            str, TensorDescriptorOptions | dict[str, Any]
        ] = {}
        self._host_tma_non_materializable: OrderedSet[str] = OrderedSet()
        self._host_tma_non_materializable_buffers: OrderedSet[str] | None = None
        self._host_tma_descriptor_buffers: dict[str, OrderedSet[str]] = {}
        self._device_tma_buffers: OrderedSet[str] = OrderedSet()
        # Native-matmul tracking: fold redundant bf16/fp16 -> fp32 -> bf16/fp16
        # casts, preserve direct descriptor tiles for tl.dot, and skip redundant
        # tl.where zeroing on hardware-zero-padded descriptor loads.
        self._native_matmul_upcast_source: dict[CSEVariable, CSEVariable] = {}
        self._native_matmul_desc_raw: dict[CSEVariable, CSEVariable] = {}
        self._native_matmul_zero_padded_loads: OrderedSet[CSEVariable] = OrderedSet()
        self._native_matmul_dot_acc: dict[CSEVariable, CSEVariable] = {}
        self._has_xpu_native_matmul_2d_dot = False
        self._disable_xpu_native_matmul_2d_dot = False
        self._emitted_xpu_mm_swizzle = False
        self.hint_override = hint_override
        # Set on mix-order split-size candidates: the benchmark module then also
        # times the wrapper's finish of the partials (see
        # codegen_benchmark_post_call). Maps split-reduction intermediates to
        # the final outputs.
        self.mix_order_benchmark_rename: dict[str, str] | None = None
        self._load_counts: collections.Counter[str] = collections.Counter()
        self._pdl_load_index = 0
        self._pdl_has_wait = False
        self.op_trace: list[TritonOpTraceEntry] = []
        self.op_trace_buffer_arg_names: list[str] = []
        self._op_trace_buffer_names: dict[str, str] = {}
        self._op_trace_cse_names: dict[str, str] = {}
        self._op_trace_symbol_names: dict[sympy.Symbol, sympy.Symbol] = {}
        self._op_trace_symbol_counts: collections.Counter[str] = collections.Counter()

        # A set of autotuning hints to pass as part of triton_meta
        self.autotune_hints = OrderedSet[AutotuneHint]()
        # Whether a device assert can fail on the generated inputs of the
        # compile-time autotune block, so that the block must not launch it.
        self.asserts_need_real_inputs = False
        self.triton_meta: TritonMeta | None = None

        if self.inside_reduction:
            self.codegen_reduction_numels(self.body)

        if self.cooperative_reduction:
            self.init_cooperative_reduction()

        self.init_split_as_grid_reduction()

        self.codegen_range_tree()

        if self.cooperative_reduction:
            self.init_cooperative_reduction_mask()

        self.has_load_with_contiguous_rdim = False
        # We track the store name since a store can be canceled later
        self.stores_with_contiguous_rdim: list[str] = []
        # Set on HIP when this kernel may access a graph input that as_strided
        # rebased to a negative offset below its data pointer, which AMD buffer
        # ops cannot address.
        self.negative_offset_found = False

    @property
    def uses_tma(self) -> bool:
        return bool(self._active_host_tma_descriptor_args() or self.uses_device_tma)

    @property
    def uses_device_tma(self) -> bool:
        return any(
            not self._is_tma_buffer_removed(name) for name in self._device_tma_buffers
        )

    @property
    def tensor_descriptor_enabled(self) -> bool:
        if self.override_tensor_descriptor is not None:
            return self.override_tensor_descriptor
        return config.triton.use_tensor_descriptor

    @property
    def host_side_tma_enabled(self) -> bool:
        if self.override_host_side_tma is not None:
            return self.override_host_side_tma
        return config.triton.enable_host_side_tma

    def _is_tma_buffer_removed(self, name: str) -> bool:
        return any(
            name in removed
            for removed in (
                V.graph.removed_buffers,
                self.removed_buffers,
                V.graph.inplaced_to_remove,
                self.inplaced_to_remove,
            )
        )

    def _active_host_tma_descriptor_args(
        self,
    ) -> dict[str, TensorDescriptorOptions | dict[str, Any]]:
        return {
            var: options
            for var, options in self.host_tma_descriptor_args.items()
            if not (buffer_names := self._host_tma_descriptor_buffers.get(var))
            or any(not self._is_tma_buffer_removed(name) for name in buffer_names)
        }

    def _active_tma_buffer_names(self) -> OrderedSet[str]:
        names = OrderedSet(
            name
            for name in self._device_tma_buffers
            if not self._is_tma_buffer_removed(name)
        )
        for var in self._active_host_tma_descriptor_args():
            names.update(
                name
                for name in self._host_tma_descriptor_buffers.get(var, ())
                if not self._is_tma_buffer_removed(name)
            )
        return names

    @property
    def tma_min_block_sizes(self) -> dict[str, int]:
        result: dict[str, int] = {}
        active_buffers = self._active_tma_buffer_names()
        for buffer_name, requirements in self._tma_min_block_sizes_by_buffer.items():
            if buffer_name is not None and buffer_name not in active_buffers:
                continue
            for block_type, min_block_size in requirements.items():
                result[block_type] = max(min_block_size, result.get(block_type, 1))
        return result

    def _record_tma_min_block_size(
        self, buffer_name: str | None, block_type: str, min_block_size: int
    ) -> None:
        requirements = self._tma_min_block_sizes_by_buffer.setdefault(buffer_name, {})
        requirements[block_type] = max(min_block_size, requirements.get(block_type, 1))

    def _discard_host_tma_descriptor(self, var: str) -> None:
        self.host_tma_descriptor_args.pop(var, None)
        self._host_tma_descriptor_buffers.pop(var, None)

    def triton_tensor_ndim(self) -> int:
        return sum(int(tree.tensor_dim is not None) for tree in self.range_trees)

    def _has_indirect_indexing_nodes(self) -> bool:
        for item in self.features.node_schedule:
            if isinstance(item, SchedulerNode):
                if getattr(item._body, "indirect_vars", None):
                    return True
                for dep in item.read_writes.reads_and_writes():
                    dep_index = getattr(dep, "index", None)
                    if dep_index is not None and any(
                        symbol_is_type(s, (SymT.TMP, SymT.INDIRECT))
                        for s in dep_index.free_symbols
                    ):
                        return True
        return False

    def _use_xpu_native_matmul_2d_epilogue(self) -> bool:
        """Keep 2D XPU native_matmul post-dot epilogues in rank-2 [YBLOCK, XBLOCK].

        Promoting the 2D dot accumulator to rank-3 [YBLOCK, XBLOCK, 1] and later
        reshaping back to [YBLOCK, XBLOCK] for a 2D tensor-descriptor store forces
        Triton-XPU onto 64-128 KB SLM staging. Keeping post-dot epilogue ops in
        rank-2 avoids that reshape and keeps SLM usage at 0.
        """
        return (
            self.is_native_matmul
            and not self.inside_reduction
            and self._has_xpu_native_matmul_2d_dot
            and V.graph.get_current_device_or_throw().type == "xpu"
            and len(self.dense_size_list()) == 3
        )

    def indexing_size_str(self, i: int) -> str:
        sizes = ["None"] * self.triton_tensor_ndim()
        sizes[i] = ":"
        return f"[{', '.join(sizes)}]"

    def dense_size_list(self) -> list[str]:
        sizes = ["1"] * self.triton_tensor_ndim()
        for tree in self.active_range_trees():
            if tree.tensor_dim is not None:
                sizes[tree.tensor_dim] = tree.block_size_str()
        return sizes

    def dense_size_str(self) -> str:
        return f"[{', '.join(self.dense_size_list())}]"

    def create_constant_mask(self, entry: IterationRangesRoot) -> str:
        if entry.tensor_dim is None:
            return (
                f"{entry.mask_name()} = tl.full({self.dense_size_str()}, True, tl.int1)"
            )
        sizes = ["None"] * self.triton_tensor_ndim()
        sizes[entry.tensor_dim] = ":"
        suffix = ", ".join(sizes)
        return (
            f"{entry.mask_name()} = "
            f"tl.full([{entry.block_size_str()}], True, tl.int1)[{suffix}]"
        )

    def _trace_kernel_arg(self, name: str, *, store: bool) -> str:
        if name in V.graph.removed_buffers:
            return name
        if store:
            return self.args.output(name)
        return self.args.input(name)

    def _trace_buffer(self, name: str, *, store: bool) -> str:
        if name not in self._op_trace_buffer_names:
            self._op_trace_buffer_names[name] = (
                f"buffer{len(self._op_trace_buffer_names)}"
            )
            self.op_trace_buffer_arg_names.append(
                self._trace_kernel_arg(name, store=store)
            )
        return self._op_trace_buffer_names[name]

    def _trace_cse_var(self, var: CSEVariable) -> tuple[str, str, str, Any]:
        if var.name not in self._op_trace_cse_names:
            self._op_trace_cse_names[var.name] = f"tmp{len(self._op_trace_cse_names)}"
        return (
            "cse",
            self._op_trace_cse_names[var.name],
            str(var.dtype),
            self._normalize_trace_value(var.shape),
        )

    @staticmethod
    def _trace_symbol_prefix(symbol: sympy.Symbol) -> str | None:
        return get_axis_prefix(symbol.name)

    def _trace_symbol(self, symbol: sympy.Symbol) -> sympy.Symbol:
        if symbol in self._op_trace_symbol_names:
            return self._op_trace_symbol_names[symbol]

        if symbol_is_type(symbol, SymT.TMP):
            name = self._op_trace_cse_names.get(symbol.name)
            if name is not None:
                normalized = sympy.Symbol(name)
                self._op_trace_symbol_names[symbol] = normalized
                return normalized

        prefix = self._trace_symbol_prefix(symbol)
        if prefix is None:
            return symbol

        count = self._op_trace_symbol_counts[prefix]
        self._op_trace_symbol_counts[prefix] += 1
        normalized = sympy.Symbol(f"{prefix}{count}", **symbol.assumptions0)
        self._op_trace_symbol_names[symbol] = normalized
        return normalized

    def _normalize_trace_expr(self, expr: sympy.Expr) -> str:
        replacements = {
            symbol: self._trace_symbol(symbol)
            for symbol in sorted(expr.free_symbols, key=operator.attrgetter("name"))
        }
        if replacements:
            expr = sympy_subs(expr, replacements)
        return texpr(expr)

    def _normalize_trace_value(self, value: Any) -> Any:
        if isinstance(value, CSEVariable):
            return self._trace_cse_var(value)
        if isinstance(value, sympy.Expr):
            return ("sympy", self._normalize_trace_expr(value))
        if isinstance(value, torch.dtype):
            return ("dtype", str(value))
        if isinstance(value, (list, tuple)):
            return tuple(self._normalize_trace_value(x) for x in value)
        if isinstance(value, dict):
            return tuple(
                (key, self._normalize_trace_value(val))
                for key, val in sorted(value.items())
            )
        return value

    def record_op_trace(
        self,
        name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        result: Any = None,
    ) -> None:
        if not self.is_combo_kernel:
            return

        if name == "load":
            buffer_name, index = args
            normalized_args = (
                self._trace_buffer(buffer_name, store=False),
                self._normalize_trace_value(index),
            )
        elif name == "store":
            buffer_name, index, value, mode = args
            normalized_args = (
                self._trace_buffer(buffer_name, store=True),
                self._normalize_trace_value(index),
                self._normalize_trace_value(value),
                self._normalize_trace_value(mode),
            )
        else:
            normalized_args = tuple(self._normalize_trace_value(arg) for arg in args)

        self.op_trace.append(
            TritonOpTraceEntry(
                name=name,
                args=normalized_args,
                kwargs=tuple(
                    (key, self._normalize_trace_value(value))
                    for key, value in sorted(kwargs.items())
                ),
                result=self._normalize_trace_value(result),
            )
        )

    def _has_stride1_on_rdim(self, index) -> bool:
        # These analysis is only needed in deterministic mode so far
        # to filter triton configs. Return false immediately to avoid
        # increasing compilation time when the mode is off.
        if not (
            config.deterministic_mode_enabled()
            or config.test_configs.force_filter_reduction_configs
        ):
            return False
        support_vars = index.free_symbols
        reduce_vars = [
            var
            for var in support_vars
            if TritonSymbols.is_reduction_index_symbol(self, var)
        ]

        if len(reduce_vars) == 0:
            return False

        # for expression "x0 + 150528*((x1//(s27*s38))) + 3*(ModularIndexing(x1, 1, s38)) + 672*(ModularIndexing(x1, s38, s27))"
        # stride_vars will results in DivisionByZero error
        try:
            stride_vars = V.graph.sizevars.stride_vars(index, reduce_vars, support_vars)
        except ZeroDivisionError:
            return False

        return any(stride == 1 for stride in stride_vars)

    def _reject_if_template_host_tma(self, var: str) -> None:
        """Bail out if `var` can no longer be host-side TMA but the template
        already committed to a host descriptor for it.

        A buffer used as both a template operand and an epilogue operand is one
        kernel arg, and the two uses need different descriptors. The template has
        already emitted its descriptor access, so the kernel cannot compile; raise
        so this choice is dropped and a non-host-side one is used instead.
        """
        # Template registrations are plain dicts; epilogue ones are
        # TensorDescriptorOptions and are free to fall back.
        if isinstance(self.host_tma_descriptor_args.get(var), dict):
            log.warning(
                "host-side TMA disabled for this kernel: %s is both a template "
                "operand and an epilogue operand, which need different descriptors",
                var,
            )
            raise NotImplementedError(
                f"host-side TMA cannot share arg {var} between a template operand "
                "and an epilogue operand"
            )

    @staticmethod
    def _is_host_tma_materializable(
        indexing: TensorDescriptorOptions,
        dtype: torch.dtype | None = None,
    ) -> bool:
        """Whether the host launcher can build a TensorDescriptor for this
        access (not a TMA eligibility check -- that's TMACompatibilityChecker).
        """
        if dtype is not None and dtype == torch.bool:
            return False
        for dim in indexing.block_shape:
            if isinstance(dim, (int, sympy.Integer)):
                continue
            if isinstance(dim, sympy.Symbol):
                continue
            return False
        # The launcher builds one descriptor per launch, so shape and strides may
        # only depend on launch-time sizes, never on a range or loaded value.
        size_symts = (SymT.SIZE, SymT.PRECOMPUTED_SIZE, SymT.UNBACKED_INT)
        return all(
            symbol_is_type(sym, size_symts)
            for dim in (*indexing.shape, *indexing.strides)
            for sym in sympy.sympify(dim).free_symbols
        )

    def _can_materialize_host_tma(
        self,
        var: str,
        indexing: TensorDescriptorOptions,
        dtype: torch.dtype,
    ) -> bool:
        # Template epilogue accesses sit inside the persistent tile loop. With a
        # zero constant offset the base is the bare kernel arg, indexing() has
        # already rejected indirect indices, and _is_host_tma_materializable keeps
        # shape/strides launch-invariant, so only the per-tile load/store offsets
        # vary and one host-built descriptor is valid for every tile. The forced
        # device path already relies on this when it lifts the same descriptor
        # into the kernel prologue.
        # Launch-time sizes are only wired up for template operands (see
        # tma_descriptor's launch_args), so a template epilogue access with a
        # dynamic dim keeps its in-kernel descriptor.
        static_dims = all(
            sympy.sympify(dim).is_number for dim in (*indexing.shape, *indexing.strides)
        )
        return (
            has_triton_stable_tma_api()
            and self.host_side_tma_enabled
            and indexing.constant_offset == 0
            and indexing.sliced_base_offset is None
            and (static_dims or not indexing.can_lift)
            and var not in self._host_tma_non_materializable
            and self._is_host_tma_materializable(indexing, dtype)
        )

    def _prescan_host_tma_materializability(self) -> None:
        """Populate _host_tma_non_materializable_buffers with buffers that
        can't be expressed as a single host-side TMA descriptor."""
        if not self.tensor_descriptor_enabled:
            # Host TMA is off; mark as scanned (no bad buffers, won't change).
            self._host_tma_non_materializable_buffers = OrderedSet()
            return
        self._host_tma_non_materializable_buffers = OrderedSet()

        from .simd_kernel_features import NodeScheduleMarker

        range_tree_symbols = OrderedSet(tree.symbol() for tree in self.range_trees)
        if not range_tree_symbols:
            return

        from torch.utils._sympy.functions import FloorDiv, ModularIndexing

        buffer_read_indices: dict[
            str, list[tuple[sympy.Expr, tuple[sympy.Symbol, ...]]]
        ] = collections.defaultdict(list)
        for node in NodeScheduleMarker.only_nodes(self.features.indexing_node_schedule):
            for dep in node.read_writes.reads:
                if not hasattr(dep, "var_names"):
                    if hasattr(dep, "name"):
                        self._host_tma_non_materializable_buffers.add(dep.name)
                    continue
                buffer_read_indices[dep.name].append((dep.index, dep.var_names))

        for buf_name, reads in buffer_read_indices.items():
            if buf_name in self._host_tma_non_materializable_buffers:
                continue

            for index, var_names in reads:
                dep_vars = OrderedSet(var_names)

                if any(symbol_is_type(s, SymT.TMP) for s in index.free_symbols):
                    self._host_tma_non_materializable_buffers.add(buf_name)
                    break

                for expr_node in sympy.preorder_traversal(index):
                    if isinstance(expr_node, (FloorDiv, ModularIndexing)):
                        if expr_node.free_symbols & dep_vars:
                            self._host_tma_non_materializable_buffers.add(buf_name)
                            break
                else:
                    continue
                break

            if buf_name in self._host_tma_non_materializable_buffers:
                continue

            if len(reads) > 1:
                self._host_tma_non_materializable_buffers.add(buf_name)

    def _check_buffer_alignment(self, name: str, var: str, dtype: torch.dtype) -> bool:
        """Whether a buffer's layout offset can't be proven TMA-aligned, so
        host-side TMA must be skipped. The CUtensorMap alignment requirement is
        CUDA-specific, so this only applies on CUDA; an offset that is not
        statically known to be a multiple of TMA_ALIGNMENT is treated as
        misaligned (conservative).
        """
        if not self.tensor_descriptor_enabled:
            return False
        if V.graph.get_current_device_or_throw().type != "cuda":
            return False
        buf = V.graph.try_get_buffer(name)
        if buf is None and hasattr(V.graph, "scheduler") and V.graph.scheduler:
            real_name = V.graph.scheduler.mutation_real_name.get(name, name)
            if real_name != name:
                buf = V.graph.try_get_buffer(real_name)
        if buf is None:
            return False
        layout_offset = getattr(buf.get_layout(), "offset", 0)
        if layout_offset == 0:
            return False
        offset_bytes = layout_offset * dtype.itemsize
        if V.graph.sizevars.statically_known_multiple_of(offset_bytes, TMA_ALIGNMENT):
            return False
        self._host_tma_non_materializable.add(var)
        self._discard_host_tma_descriptor(var)
        return True

    @property
    def has_store_with_contiguous_rdim(self) -> bool:
        return not all(
            is_buffer_removed(name) for name in self.stores_with_contiguous_rdim
        )

    def dtype_to_str(self, dtype: torch.dtype) -> str:
        return triton_type(dtype)

    def should_use_cooperative_reduction(self) -> bool:
        if self._strict_reduction_rblock() is not None:
            return False
        return self.inside_reduction and V.choices.should_use_cooperative_reduction(
            V.graph.get_current_device_or_throw(),
            self.features.numel,
            self.features.reduction_numel,
        )

    def init_cooperative_reduction(self):
        """One time setup code for cooperative reductions."""
        if not self.cooperative_reduction:
            raise AssertionError("expected cooperative_reduction")

        # shift all the grids over since tl.program_id(0) is for rsplit
        for tree in self.range_trees:
            if tree.grid_dim is not None:
                tree.grid_dim += 1

        sem_count = self.numels["x"]
        if self.fixed_config:
            sem_count = CeilDiv(sem_count, self.fixed_config["XBLOCK"])
        self.semaphores_name = self.args.semaphores(sem_count)
        self.cooperative_reduction_workspace_cache = CooperativeReductionWorkspaceCache(
            self.args
        )
        self.body.splice(
            """\
            RSPLIT_NEXT_POWER_OF_2: tl.constexpr = triton_helpers.constexpr_next_power_of_2(RSPLIT)
            RSPLIT_IS_POWER_OF_2: tl.constexpr = RSPLIT == RSPLIT_NEXT_POWER_OF_2
            HAS_RSPLIT: tl.constexpr = RSPLIT > 1
            rsplit_id = tl.program_id(0)
            num_rblocks = (rnumel + RBLOCK - 1) // RBLOCK
            rsplit_chunk = (num_rblocks + RSPLIT - 1) // RSPLIT * RBLOCK
            rsplit_start = rsplit_chunk * rsplit_id
            rsplit_end = rsplit_chunk * (rsplit_id + 1)
            """,
        )
        if any(
            not self._has_constant_mask(tree)
            for tree in self.range_trees
            if tree.is_reduction
        ):
            self.body.writeline(
                "rsplit_end = tl.where(rsplit_end < rnumel, rsplit_end, rnumel)"
            )

    def init_split_as_grid_reduction(self):
        """Emit per-program bounds for a split-as-grid reduction."""
        split = self.split_as_grid_reduction
        if split is None:
            return
        if not V.graph.sizevars.statically_known_equals(split, self.numels["x"]):
            raise AssertionError("grid split factor must match the x dimension")
        reduction_trees = [t for t in self.range_trees if t.is_reduction]
        if len(reduction_trees) != 1:
            raise AssertionError(
                "split_as_grid_reduction requires exactly one reduction dimension, "
                f"got {len(reduction_trees)}"
            )
        if not V.graph.sizevars.statically_known_equals(
            reduction_trees[0].numel, self.features.reduction_numel
        ):
            raise AssertionError("grid split extent must match the reduction tree")
        (x_tree,) = [t for t in self.range_trees if t.prefix == "x"]
        self.body.splice(
            f"""\
            rsplit_id = {self.iteration_ranges_get_pid(x_tree)}
            rsplit_chunk = (rnumel - 1) // {split} + 1
            rsplit_start = rsplit_chunk * rsplit_id // RBLOCK * RBLOCK
            rsplit_end = rsplit_chunk * (rsplit_id + 1)
            rsplit_end = tl.where(rsplit_end < rnumel, rsplit_end, rnumel)
            """,
        )

    def init_cooperative_reduction_mask(self):
        rsplit_arange = "tl.arange(0, RSPLIT_NEXT_POWER_OF_2)"
        if not self.no_x_dim:
            rsplit_arange = f"{rsplit_arange}[None, :]"
        self.body.writeline(f"rsplit_arange = {rsplit_arange}")

        if self._has_constant_xmask():
            self.body.splice(
                """\
                if RSPLIT_IS_POWER_OF_2:
                    rsplit_mask: tl.constexpr = None
                else:
                    rsplit_mask = rsplit_arange < RSPLIT
                """
            )
        else:
            if self.no_x_dim:
                raise AssertionError("expected no_x_dim to be False")
            self.body.writeline(
                "rsplit_mask = xmask if RSPLIT_IS_POWER_OF_2 else ((rsplit_arange < RSPLIT) & xmask)"
            )

    def codegen_range_tree(self):
        for tree in self.range_trees:
            # reduction indexing goes inside a loop
            if not tree.is_loop:
                self.iteration_ranges_codegen_header(tree, self.body)
            elif self.inside_reduction:
                # workaround for this issue:
                # https://gist.github.com/jansel/6527126f781559095c5531f98a4235a7
                self.body.writeline(
                    f"{tree.prefix}base = {self.iteration_ranges_ranges_code(tree)}"
                )

        if self.inside_reduction:
            if any(tree.is_loop for tree in self.range_trees):
                # If the kernel contains loops, compute rbase.
                rn_bases = self._get_reduction_symbols(
                    "base", integer=True, nonnegative=True
                )
                rbase = self._flatten_reduction_indices(rn_bases)
                self.body.splice(f"rbase = {self.index_to_str(rbase)}")
            else:
                # For looped reductions, indexing is deferred to the innermost loop.
                self.codegen_reduction_indices(self.body)

    def need_numel_args(self):
        """
        Indicate whether we need provide numel as arguments for the generated
        kernel calls in the benchmark.

        Should be true for pointwise/reduction kernels but false for triton
        matmul kernels.
        """
        return True

    def should_use_persistent_reduction(self) -> bool:
        if not self.inside_reduction:
            return False
        # ops.sort requires persistent reduction (TritonKernel.sort asserts it), so the
        # heuristic must never say otherwise. Enforcing it here covers every construction
        # path, including ones that don't apply apply_feature_required_overrides.
        if self.features.contains_op("sort") and self.has_persistent_RBLOCK(
            self.features.reduction_numel
        ):
            return True
        features = self.features.with_tiling_scores(self.tiling_scores)
        return V.choices.should_use_persistent_reduction(
            features, self.cooperative_reduction
        )

    @cache_on_self
    def _strict_reduction_rblock(self) -> int | None:
        if self.num_reduction_dims != 1:
            return None
        return self.features.strict_reduction_rblock()

    def want_no_x_dim(self):
        return (
            self.persistent_reduction
            and len(self.numels) == self.num_reduction_dims + 1
            and self.fixed_config
            and self.fixed_config["XBLOCK"] == 1
            and not self.mix_order_reduction
        )

    @property
    def assert_function(self) -> str:
        return "tl.device_assert"

    def indexing(
        self,
        index: sympy.Expr,
        *,
        copy_shape: str | tuple[str] | None = None,
        dense_indexing=False,
        override_mask=None,
        block_ptr=False,
        tma_compatibility_checker: TMACompatibilityChecker | None = None,
        mask_constant_index=False,
        allow_reduction_invariant_indexing=False,
    ):
        """
        Compute the index and mask to pass to tl.load() or tl.store().

        ``allow_reduction_invariant_indexing`` lets a caller request narrower
        indexing when it can consume a shape with omitted reduction axes. The
        returned ``IndexingOptions.reduction_axes_omitted`` records whether the
        narrowing was actually applied.
        """
        index = self.prepare_indexing(index)
        index_vars = index.free_symbols
        has_rindex = False

        mask_vars: OrderedSet[str] = OrderedSet()
        for var in sorted(index_vars, key=operator.attrgetter("name")):
            if not isinstance(var, sympy.Symbol):
                raise AssertionError(f"expected sympy.Symbol, got {type(var)}")
            has_rindex = has_rindex or TritonSymbols.is_reduction_index_symbol(
                self, var
            )
            if override_mask:
                pass
            elif symbol_is_type(var, SymT.TMP):
                # indirect indexing
                cse_var = self.cse.varname_map[var.name]
                mask_vars.update(cse_var.mask_vars)
            elif symbol_is_type(
                var,
                (
                    SymT.UNBACKED_INT,
                    SymT.SIZE,
                    SymT.PRECOMPUTED_SIZE,
                    SymT.INDEX,
                    SymT.FLOAT,
                    SymT.UNBACKED_FLOAT,
                ),
            ):
                pass
            else:
                if (
                    mask_name := TritonSymbols.mask_name_for_symbol(self, var)
                ) is not None:
                    mask_vars.add(mask_name)

        need_dense = (
            config.triton.dense_indexing
            or dense_indexing
            or self._load_mask is not None
        ) and index != 0

        have_dense = True
        have_loop_vars = False
        dense_mask_vars: OrderedSet[str] = OrderedSet()

        for tree in self.active_range_trees():
            if index_vars.intersection(tree.var_list):
                have_loop_vars = True
            else:
                have_dense = False
            dense_mask_vars.add(tree.mask_name())

        # Rows of a mix-order row group are G apart, so they do not form blocks.
        contiguous_x = self.mix_order_row_groups == 1
        can_use_block_ptr = (
            block_ptr
            and contiguous_x
            and self.allow_block_ptr
            and use_block_ptr_enabled()
            # workaround https://github.com/triton-lang/triton/issues/2821
            and self.index_dtype == "tl.int32"
        )
        can_use_tma = (
            contiguous_x
            and tma_compatibility_checker is not None
            and tma_compatibility_checker.can_use_tma()
            and tma_compatibility_checker.can_use_32bit_indexing()
        )
        if (
            (can_use_block_ptr or can_use_tma)
            and not override_mask
            and not self._load_mask
            and len(mask_vars - dense_mask_vars) == 0
            and not self.is_indirect_indexing(index)
            and have_loop_vars
        ):

            def match_affine_block(
                index: sympy.Expr, range_tree: IterationRangesRoot
            ) -> BlockParameters | None:
                """
                Matches expressions of the form:
                    idx = s * xindex

                This implies stride (s,), and shape (XBLOCK,).
                """
                stride = BlockPatternMatcher.match_affine_block_expr(
                    index, range_tree.symbol()
                )
                if stride is None:
                    return None

                return BlockParameters(
                    shape=[range_tree.numel],
                    block_shape=[TritonSymbols.get_block_size(range_tree)],
                    strides=[stride],
                    offsets=[TritonSymbols.get_block_offset(range_tree)],
                )

            def match_mod_div_block(
                index: sympy.Expr, range_tree: IterationRangesRoot
            ) -> BlockParameters | None:
                """
                Matches higher-dimensional blocks coming from FloorDiv and ModularIndexing.

                Example expression to match:
                   sN * ((rindex//(d1 * ... * d(N-1))))
                       + s1 * ModularIndexing(rindex, 1, d1)
                       + ...
                       + s(N-1) * ModularIndexing(rindex, d1 * ... * d(N-2), d(N-1))

                This iterates over a block of shape (dN, ..., d1) and stride
                (sN, ..., s1). (d1,...,d(N-1)) and (s1,...,sN) are
                wildcards that we match.

                Note that dN does not appear in the expression, but we solve for it
                using range tree numels and the other dims.
                """
                index_var = range_tree.symbol()

                # Bound the possible number of dims. We use the following heuristics:
                # - At least one dim for each range tree node.
                # - At least one dim for every FloorDiv or ModularIndexing op.
                # - At least 2 dims to pattern match.
                denom, modulo = sympy.symbols(
                    "denom modulo",
                    cls=functools.partial(sympy.Wild, exclude=[index_var]),
                )

                num_dims = max(
                    2,
                    # range_tree.nodes only includes the entries for the range tree
                    # len(range_tree.nodes) <= self.range_tree_nodes
                    len(range_tree.nodes),
                    (
                        index.count(FloorDiv(index_var, denom))
                        + index.count(ModularIndexing(index_var, denom, modulo))
                    ),
                )

                # [Note: Precomputed replacements with BlockPatternMatch]
                # If there are precomputed replacements in an expression e.g.
                # ModularIndexing(d0 * d1, d0, d1), replaced with
                # ModularIndexing(p0, d0, d1), it is not possible to match p0
                # with d0 * d1 since sympy is unaware of this fact. Precomputed
                # replacements are therefore removed prior to matching a
                # BlockPattern, and are reintroduced after any analysis that
                # works best on an expression with precomputed replacements removed
                sizevars = V.graph.sizevars
                index = sizevars.remove_precomputed_replacements(index)
                numel = sizevars.remove_precomputed_replacements(range_tree.numel)

                match_result = BlockPatternMatcher.match_mod_div_block_expr(
                    index, {index_var: numel}
                )
                if match_result is None:
                    return None
                base_offset = match_result.offset

                # Check if the remainder is a constant term. Otherwise the index
                # expression is non-affine.
                if (
                    base_offset.is_integer is not True
                    or index_var in base_offset.free_symbols
                ):
                    return None

                dims = match_result.dims[index_var]
                strides = match_result.strides[index_var]
                if len(dims) > num_dims:
                    return None
                padding = num_dims - len(dims)
                dims = dims + [sympy.S.One] * padding
                strides = strides + [sympy.S.Zero] * padding
                slice_numels = BlockPatternMatcher.get_slice_numels(dims)
                block_index_exprs = [FloorDiv(index_var, slice_numels[0])] + [
                    ModularIndexing(index_var, divisor, dim)
                    for divisor, dim in zip(slice_numels[1:], dims[1:])
                ]

                # Check for applicable iteration range sizes.
                # When mapping a 1D block into an ND one, we need to know that
                # the number of elements is not changed. This means the slice numels of
                # the ND iteration range must evenly divide the length of the 1D block.
                # There are two cases where we can guarantee this:
                #  1. Numels are powers of 2. If numel == 2 ** n, and we know XBLOCK == 2 ** m,
                #     with n and m integers, then either numel is a multiple of XBLOCK, or numel
                #     is less than XBLOCK. (If numel is less than XBLOCK, we round up to 1 below.)
                #  2. Numels are multiples of the maximum possible block size.
                sizevars = V.graph.sizevars
                max_block = self.max_block(range_tree.prefix)
                if any(
                    not sizevars.statically_known_multiple_of(numel, max_block)
                    and not sizevars.statically_known_power_of_2(numel)
                    for numel in slice_numels
                ):
                    return None

                # Compute the ND block shape from the linear block size.
                # Use CielDiv to round leading dimensions up to 1.
                # Non-leading dimensions are clamped to the size of the iteration range,
                # while the leading dimension can exceed this to accommodate a larger
                # block size.
                # See [Note: Precomputed replacements with BlockPatternMatch] for
                # the call to lookup_precomputed_size
                linear_block_size = TritonSymbols.get_block_size(range_tree)
                block_shape: list[sympy.Expr] = [
                    CeilDiv(
                        linear_block_size,
                        sizevars.lookup_precomputed_size(slice_numels[0]),
                    )
                ] + [
                    Min(
                        CeilDiv(
                            linear_block_size, sizevars.lookup_precomputed_size(numel)
                        ),
                        sizevars.lookup_precomputed_size(dim),
                    )
                    for numel, dim in zip(slice_numels[1:], dims[1:])
                ]

                # Compute block offsets from {xyzr}offset and the matched expressions.
                block_offsets: list[sympy.Expr] = [
                    sympy_subs(
                        expr, {index_var: TritonSymbols.get_block_offset(range_tree)}
                    )
                    for expr in block_index_exprs
                ]

                return BlockParameters(
                    shape=[sizevars.lookup_precomputed_size(d) for d in dims],
                    block_shape=block_shape,
                    strides=strides,
                    offsets=block_offsets,
                    base_offset=base_offset,
                )

            def match_block_subexpr(
                expr: sympy.Expr,
                range_tree: IterationRangesRoot,
            ) -> BlockParameters | None:
                """
                Match a block indexing subexpression involving a single range tree.
                """
                for match_func in (
                    match_affine_block,
                    match_mod_div_block,
                ):
                    factored_index_expr = BlockPatternMatcher.factor_index_expr(
                        expr, range_tree.symbol()
                    )
                    match = match_func(factored_index_expr, range_tree)
                    if match is not None:
                        return match

                return None

            def match_block_expr() -> BlockDescriptorOptions | None:
                index_relative_to_xyr_index = sympy_subs(
                    index, {v: t.expr for v, t in self.range_tree_nodes.items()}
                )
                range_trees = self.active_range_trees()

                # Partition the index into subexpressions pertaining to each range tree.
                # For example xindex * 5 + r0_index * 3 is partitioned to
                # (xindex * 5, r0_index * 3).
                index_subexprs = [
                    BlockPatternMatcher.get_subexpr_involving_symbol(
                        index_relative_to_xyr_index, tree.symbol()
                    )
                    for tree in range_trees
                ]

                # Match each range tree's subexpression separately.
                range_symbols = OrderedSet(tree.symbol() for tree in range_trees)
                block_params = BlockParameters()
                for tree, subexpr in zip(range_trees, index_subexprs):
                    # Reject mixed terms, e.g. xindex * r0_index.
                    # NB: the zero expression is allowed, for broadcasting.
                    if len(range_symbols.intersection(subexpr.free_symbols)) > 1:
                        return None

                    # Match the subexpression for this range tree.
                    params = match_block_subexpr(subexpr, tree)
                    if params is None:
                        return None
                    block_params += params

                base_offset = (
                    index_relative_to_xyr_index
                    - sum(index_subexprs)
                    + block_params.base_offset
                )
                block_params.base_offset = sympy.S.Zero

                # Form the block pointer or TMA descriptor.
                self.filter_masks(mask_vars)

                options_class = (
                    self.block_ptr_options_cls
                    if use_block_ptr_enabled()
                    else self.tensor_descriptor_options_cls
                )
                nonlocal tma_compatibility_checker
                stride_sorter_cls: type[BlockParameters.StrideSorter]
                if use_block_ptr_enabled():
                    can_lift = False
                    stride_sorter_cls = BlockParameters.IdentityStrideSorter
                else:
                    tma_compatibility_checker = cast(
                        TMACompatibilityChecker, tma_compatibility_checker
                    )
                    can_lift = tma_compatibility_checker.can_lift()

                    if (
                        self.transpose_discontiguous_tensor_descriptors_override
                        is not None
                    ):
                        transpose_contiguous = (
                            self.transpose_discontiguous_tensor_descriptors_override
                        )
                    else:
                        transpose_contiguous = (
                            config.triton.transpose_discontiguous_tensor_descriptor
                        )

                    # For templates:
                    # Only try transpose if we know the output shape
                    # in case we need to transpose the data.
                    if hasattr(self, "template_out_shape"):
                        transpose_contiguous &= copy_shape is not None

                    stride_sorter_cls = (
                        BlockParameters.TensorDecriptorStrideSorter
                        if transpose_contiguous
                        else BlockParameters.IdentityStrideSorter
                    )

                options = options_class.create(
                    params=block_params,
                    constant_offset=base_offset,
                    range_trees=range_trees,
                    mask_vars=mask_vars,
                    max_block_fn=self.max_block,
                    can_lift=can_lift,
                    stride_sorter_cls=stride_sorter_cls,
                )
                if isinstance(options, TensorDescriptorOptions):
                    if (
                        len(options.params.block_shape)
                        > TRITON_MAX_TENSOR_DESCRIPTOR_DIMS
                    ):
                        return None
                    tma_compatibility_checker = cast(
                        TMACompatibilityChecker, tma_compatibility_checker
                    )
                    if not tma_compatibility_checker.are_block_parameters_compatible(
                        options.params,
                        constant_offset=options.constant_offset,
                    ):
                        return None
                    if not tma_compatibility_checker.is_compatible_with_fixed_mix_order(
                        options
                    ):
                        return None
                    # In native_matmul, a descriptor whose matched dims outnumber
                    # the kernel's range trees (e.g. match_mod_div_block splitting
                    # a transposed reduction axis) cannot use implicit broadcast
                    # and would materialize the orthogonal X/Y block dim into a
                    # tl.dot operand.
                    if (
                        self.is_native_matmul
                        and any(options.broadcasting_dims)
                        and len(options.broadcast_shape) != len(options.final_shape)
                    ):
                        return None
                    if tma_compatibility_checker._is_xpu_native_matmul_descriptor_eligible(
                        V.graph.get_current_device_or_throw()
                    ):
                        options.slice_xpu_unit_batch_dim(range_trees, self.max_block)

                return options

            # Return a block pointer, if indexing matches the pattern.
            options = match_block_expr()
            if options is not None:
                return options
        expand_str = None
        expand_shape: BlockShapeType = None
        index_str = self.index_to_str(index)

        def _get_expand_str():
            if copy_shape:
                if isinstance(copy_shape, str):
                    return f"{copy_shape}.shape", None
                else:
                    return "[" + ", ".join(str(c) for c in copy_shape) + "]", copy_shape
            else:
                return self.dense_size_str(), tuple(self.dense_size_list())

        if is_sympy_integer_like(index):
            # Integer indexing produces a size-1 scalar tensor with the same shape
            # as the dense dimension. E.g, if dense_size = [YBLOCK, XBLOCK, R0_BLOCK],
            # then we create tl.full([1, 1, 1], int).
            #
            # Exceptions:
            # 1. If copy_shape is explicitly provided, use copy_shape expansion instead.
            # 2. If the dense tensor has only one dimension (e.g., [XBLOCK]),
            #    broadcasting does not apply. For example:
            #        tl.arange(0, XBLOCK) + tl.full([1], int)  # -> broadcasting error
            #    In this case, we fall back to dense indexing:
            #        tl.full([XBLOCK], int)
            if copy_shape or len(self.dense_size_list()) == 1:
                expand_str, expand_shape = _get_expand_str()
            else:
                expand_str = str([1] * len(self.dense_size_list()))
                expand_shape = tuple([1] * len(self.dense_size_list()))

            index_str = f"tl.full({expand_str}, {index_str}, tl.int32)"
            if self.fixed_config or self.is_combo_kernel or mask_constant_index:
                mask_vars = OrderedSet(
                    tree.mask_name()
                    for tree in self.range_trees
                    if not tree.is_reduction and not self._has_constant_mask(tree)
                )
            else:
                mask_vars = OrderedSet()
            if self._load_mask:
                mask_vars.add(self._load_mask)
            return IndexingOptions(
                index_str,
                mask_vars,
                expand_str,
                has_rindex,
                index,
                expand_shape=expand_shape,
            )

        reduction_axes_omitted = False
        if need_dense and not have_dense:
            if self.inside_reduction and self.is_native_matmul:
                # This avoids full broadcasting (need_dense) when performing native matmul.
                # For example, self._load_mask previously required tl.broadcast_to() in index_str.
                # Due to the restrictions of tl.dot semantics, we only want to expand the block
                # shape for the necessary axes.
                #
                # Previously:
                #   tmp1 = tl.load(ptr + tl.broadcast_to(r0, [YBLOCK, XBLOCK, R0_BLOCK]),
                #                  r0_mask & tmp0 & xmask)
                #
                # Now:
                #   tmp1 = tl.load(ptr + tl.broadcast_to(r0, [1, 1, R0_BLOCK]),
                #                  r0_mask & tmp0 & xmask)
                #
                # We achieve this by determining the required block shape through mask inspection.
                # When a temporary variable appears in the mask (e.g., self._load_mask), we retrieve
                # its true shape by inspecting tmp.mask_vars tracked by TritonCSEVariable.
                #
                # Caution: it may miss the correct block shape if the specific mask was constant
                # and thus not tracked in TritonCSEVariable.mask_vars.
                #
                # TODO: Once the shape propagation PR lands, reimplement this logic:
                #       https://github.com/pytorch/pytorch/pull/152198
                mask_shape = mask_vars.copy()
                if self._load_mask:
                    mask_shape.add(self._load_mask)

                axis_masks = OrderedSet(
                    tree.mask_name() for tree in self.active_range_trees()
                )
                while not mask_shape.issubset(axis_masks):
                    tmp_masks = mask_shape.difference(axis_masks)
                    tmp = tmp_masks.pop()
                    if not isinstance(tmp, TritonCSEVariable):
                        raise AssertionError(
                            f"expected TritonCSEVariable, got {type(tmp)}"
                        )
                    mask_shape.discard(tmp)
                    mask_shape.update(tmp.mask_vars)

                # e.g., expand_list becomes ['Z0_BLOCK', 1, 1, 'R0_BLOCK']
                expand_list = ["1"] * len(self.dense_size_list())
                for mask in mask_shape:
                    if not isinstance(mask, str):
                        raise AssertionError(f"expected str mask, got {type(mask)}")
                    for tree in self.active_range_trees():
                        if tree.owns_mask(mask):
                            dim = tree.tensor_dim
                            if not isinstance(dim, int):
                                raise AssertionError(
                                    f"expected int dim, got {type(dim)}"
                                )
                            expand_list[dim] = self.dense_size_list()[dim]

                expand_str = "[" + ",".join(map(str, expand_list)) + "]"
                expand_shape = tuple(expand_list)
                index_str = f"tl.broadcast_to({index_str}, {expand_str})"
            elif (
                allow_reduction_invariant_indexing
                and copy_shape is None
                and override_mask is None
                and not config.triton.dense_indexing
                and not dense_indexing
                and (
                    minimal_shape := self._reduction_invariant_indexing_shape(
                        index,
                        mask_vars,
                    )
                )
                is not None
            ):
                expand_str = "[" + ", ".join(map(str, minimal_shape)) + "]"
                expand_shape = minimal_shape
                index_str = f"tl.broadcast_to({index_str}, {expand_str})"
                reduction_axes_omitted = True
            else:
                expand_str, expand_shape = _get_expand_str()
                index_str = f"tl.broadcast_to({index_str}, {expand_str})"
                mask_vars = dense_mask_vars
        elif not have_loop_vars and copy_shape:
            expand_shape_str, expand_shape = _get_expand_str()
            index_str = f"tl.broadcast_to({index_str}, {expand_shape_str})"
            mask_vars = dense_mask_vars

        if expand_shape is None:
            if need_dense or have_dense:
                _, expand_shape = _get_expand_str()
            else:
                expand_shape = ()

        if override_mask:
            mask_vars = OrderedSet([override_mask])

        if self._load_mask:
            mask_vars.add(self._load_mask)

        self.filter_masks(mask_vars)

        return IndexingOptions(
            index_str,
            mask_vars,
            expand_str,
            has_rindex,
            index,
            expand_shape=expand_shape,
            reduction_axes_omitted=reduction_axes_omitted,
        )

    def codegen_block_ptr(
        self,
        name: str,
        var: str,
        indexing: BlockPtrOptions | TensorDescriptorOptions,
        other="",
    ) -> tuple[str, str]:
        """Generate a block pointer or tensor descriptor for Triton kernel operations.

        This method creates either a block pointer (for regular Triton operations) or
        a tensor descriptor (for TMA operations) based on the indexing type. It handles
        caching and reuse of descriptors for performance optimization.

        Args:
            name: The name of the buffer/tensor being accessed
            var: The variable name for the pointer
            indexing: Block pointer options or tensor descriptor options containing
                     indexing information and boundary check settings
            other: Additional parameters string (e.g., padding options)

        Returns:
            A tuple containing:
            - block_descriptor: The generated block pointer or tensor descriptor variable name
            - other: Modified additional parameters string with boundary check options
        """
        check = indexing.boundary_check()
        if isinstance(indexing, TensorDescriptorOptions):
            if check and other:
                # The TMA API currently does not support padding values
                # but the default is zero
                if other != ", other=0.0":
                    raise AssertionError(f"expected ', other=0.0', got {other!r}")
                other = ""

            # Host-side TMA: an aligned, zero-offset, materializable buffer whose
            # descriptor can be built on the host. Register it and return early --
            # no in-kernel tl.make_tensor_descriptor is emitted for it.
            if self._can_materialize_host_tma(var, indexing, V.graph.get_dtype(name)):
                if var in self.host_tma_descriptor_args:
                    # A second consumer of an arg the template already described
                    # would silently reuse the template's block shape.
                    self._reject_if_template_host_tma(var)
                else:
                    self.host_tma_descriptor_args[var] = indexing
                self._host_tma_descriptor_buffers.setdefault(var, OrderedSet()).add(
                    name
                )
                return var, other
            # A non-zero constant offset can't be host-TMA'd: mark it
            # non-materializable and fall through to device-side TMA below.
            elif (
                has_triton_stable_tma_api()
                and self.host_side_tma_enabled
                and indexing.constant_offset != 0
            ):
                # Reject before discarding: discarding first would drop a template
                # operand's descriptor and leave its in-kernel uses uncompilable.
                self._reject_if_template_host_tma(var)
                self._host_tma_non_materializable.add(var)
                self._discard_host_tma_descriptor(var)

            # Device-side TMA: reached for every case except the host-TMA branch
            # above (which returned) -- emit an in-kernel tl.make_tensor_descriptor.
            self._reject_if_template_host_tma(var)
            self._device_tma_buffers.add(name)

        else:
            if not check:
                # workaround https://github.com/triton-lang/triton/issues/2813
                other = ""
            elif other:
                if other != ", other=0.0":
                    raise AssertionError(f"expected ', other=0.0', got {other!r}")
                other = f", boundary_check={check!r}, padding_option='zero'"
            else:
                other = f", boundary_check={check!r}"

        if (
            self.inside_reduction
            and self.range_trees[-1].is_loop
            and indexing.has_rindex()
        ) or indexing.can_lift:
            if indexing.can_lift and var in self.prologue_cache:
                # Check for epilogue subtiling to reuse the same
                # tensor descriptor.
                block_descriptor = self.prologue_cache[var]
            else:
                block_ptr_line = indexing.format(var, roffset=False)
                # Key by `name` too: the definition below is deferred on it, and
                # in-place aliases share `var`.
                cache_key = f"{name}:{block_ptr_line}"
                block_var = self.cse.try_get(cache_key)

                # Early return if block descriptor already exists
                if block_var:
                    return str(block_var), other

                block_descriptor_id = next(self.block_ptr_id)
                if isinstance(indexing, BlockPtrOptions):
                    block_descriptor = f"block_ptr{block_descriptor_id}"
                else:
                    block_descriptor = f"tma_descriptor{block_descriptor_id}"
                named_var = self.cse.namedvar(
                    block_descriptor, dtype=torch.uint64, shape=[]
                )
                self.cse.put(cache_key, named_var)

                line_body = DeferredLine(name, f"{block_descriptor} = {block_ptr_line}")
                if indexing.can_lift:
                    self.prologue.writeline(line_body)
                    # Cache the descriptor for epilogue subtiling
                    self.prologue_cache[var] = block_descriptor
                else:
                    self.body.writeline(line_body)

                if isinstance(indexing, BlockPtrOptions):
                    # Store for later use. If the buffer is removed the below advancements
                    # are no longer necessary
                    self.block_ptr_to_buffer[block_descriptor] = name

                    # Generate block pointer advancements, for later use.
                    # We record the entry for every level, even when the
                    # per-level offset is zero. The outer-loop suffix computes
                    # a rewind as `outer_step - inner_step * inner_num_iter`;
                    # if a pointer's outer entry is absent, no rewind is
                    # emitted and its SSA value (in scf.for-based backends
                    # such as Triton-MTIA) retains the accumulated inner
                    # advances across outer iterations, silently loading
                    # out-of-bounds. The emit site below drops pure no-op
                    # advances so this does not add codegen noise for
                    # pointers that are truly constant across all levels.
                    for tree in self.range_trees:
                        if not tree.is_reduction:
                            continue
                        advance_offsets = indexing.advance_roffset(tree)

                        advancements = self.pointer_advancements.setdefault(
                            tree.prefix, {}
                        )
                        if block_descriptor in advancements:
                            raise AssertionError(
                                f"duplicate advancement for pointer '{block_descriptor}' at prefix '{tree.prefix}'"
                            )
                        advancements[block_descriptor] = advance_offsets
        else:
            block_descriptor = indexing.format(var)
        return block_descriptor, other

    def codegen_block_ptr_store_line(self, name, indexing, block_ptr, value, other=""):
        """Generate a Triton block-pointer or tensor-descriptor store line."""
        # workaround https://github.com/triton-lang/triton/issues/2814
        # For inplace-mutated buffers, the block pointer element type comes from
        # the actual tensor (input buffer), which may differ from the graph dtype
        # (e.g., _to_copy produces fp32 values stored into a bf16 gradient buffer).
        store_dtype = V.graph.get_dtype(name)
        if name in self.args.inplace_buffers:
            buf = self.args.inplace_buffers[name]
            if not isinstance(buf, RemovedArg):
                store_dtype = V.graph.get_dtype(buf.other_names[0])

        # On XPU, casting the fp32 accumulator to bf16/fp16 *before* reshaping
        # into a rank-2/3 descriptor tile unlocks 2D block stores instead of
        # falling back to SLM staging + scatter stores.
        pre_cast_xpu_desc = (
            self.is_native_matmul
            and isinstance(indexing, TensorDescriptorOptions)
            and V.graph.get_current_device_or_throw().type == "xpu"
        )
        direct_xpu_store = False
        if (
            pre_cast_xpu_desc
            and isinstance(value, CSEVariable)
            and value.shape is not None
        ):
            val_dims = triton_shape_dims(value.shape)
            if indexing.stride_sorter.is_identity:
                direct_xpu_store = val_dims == triton_shape_dims(
                    indexing.block_shape
                ) or (
                    len(val_dims) == len(indexing.final_shape)
                    and all(
                        v_dim == f_dim or (v_dim == "1" and f_dim == "Z0_BLOCK")
                        for v_dim, f_dim in zip(
                            val_dims, triton_shape_dims(indexing.final_shape)
                        )
                    )
                )
            elif indexing.sliced_base_offset is not None:
                direct_xpu_store = [
                    d for d in val_dims if d not in ("1", "Z0_BLOCK")
                ] == triton_shape_dims(indexing.block_shape)
        if direct_xpu_store:
            # Cast the 2D accumulator directly before any rank promotion/reshape
            # and without tl.broadcast_to (which blocks XPU 2D block stores).
            acc_val = self._native_matmul_dot_acc.get(value, value)
            casted = f"{acc_val}.to({triton_store_type(store_dtype)})"
            src_shape = (
                acc_val.shape if acc_val.shape is not None else indexing.final_shape
            )
            reshaped = triton_reshape(
                casted, list(src_shape), list(indexing.block_shape)
            )
            return self.codegen_descriptor_store_line(block_ptr, indexing, reshaped)
        if (
            isinstance(value, CSEVariable)
            and value.shape is not None
            and len(value.shape) == 2
            and len(indexing.final_shape) == 3
        ):
            value = f"{value}[:, :, None]"
        if pre_cast_xpu_desc:
            value = f"{value}.to({triton_store_type(store_dtype)})"

        # Stores require an explicit broadcast. We do this in two phases:
        #  1. Broadcast the operand to the final shape of the range trees, e.g. [Z0_BLOCK,
        #     YBLOCK, XBLOCK]. This protects against implicit broadcasting from loads.
        #  2. In case the block pointer / tma descriptor has different dimensionality, broadcast/reshape the
        #     result to the shape of the pointer.
        value = f"tl.broadcast_to({value}, {indexing.final_shape})"

        # If the strides have a non-trivial sort, then the broadcasting dims
        # need to be reverted for the store
        # Also see indexing.codegen_broadcast_and_reshape
        broadcast_shape = indexing.broadcast_shape
        broadcasting_dims = indexing.broadcasting_dims
        if not indexing.stride_sorter.is_identity:
            broadcast_shape = indexing.stride_sorter.revert(broadcast_shape)
            broadcasting_dims = indexing.stride_sorter.revert(broadcasting_dims)

        # These dims no longer need broadcasting.
        for idx, (dim, broadcast_dim) in enumerate(
            zip(indexing.final_shape, broadcast_shape)
        ):
            if V.graph.sizevars.statically_known_equals(dim, broadcast_dim):
                broadcasting_dims[idx] = False

        if not indexing.stride_sorter.is_identity:
            indexing.broadcasting_dims = indexing.stride_sorter.sort(broadcasting_dims)
        else:
            indexing.broadcasting_dims = broadcasting_dims

        value, _ = indexing.codegen_broadcast_and_reshape(
            value,
            indexing.final_shape,
            indexing.block_shape,
            allow_implicit=False,
            for_store=True,
        )

        if not pre_cast_xpu_desc:
            value = f"{value}.to({triton_store_type(store_dtype)})"
        if isinstance(indexing, BlockPtrOptions):
            return f"tl.store({block_ptr}, {value}{other})"
        return self.codegen_descriptor_store_line(block_ptr, indexing, value)

    def codegen_descriptor_load_line(self, block_descriptor, indexing):
        """Generate the descriptor load line. Override for backend customization."""
        return f"{block_descriptor}.load({indexing.format_offsets()})"

    def codegen_descriptor_store_line(self, block_ptr, indexing, value):
        """Generate the descriptor store line. Override for backend customization."""
        return f"{block_ptr}.store({indexing.format_offsets()}, {value})"

    def check_bounds(
        self,
        expr: sympy.Expr,
        size: sympy.Expr,
        lower: bool,
        upper: bool,
    ):
        if not (lower or upper):
            return

        if not isinstance(expr, sympy.Expr):
            raise AssertionError(f"expected sympy.Expr, got {type(expr)}")
        # A check on an index that is zero in the autotune block passes there,
        # unless the size can be zero. Any other index can be out of range there,
        # and is then read out of bounds even if the assert is compiled out.
        index_var = self.cse.varname_map.get(str(expr))
        if not (
            index_var is not None
            and index_var.zero_in_autotune_block
            and V.graph.sizevars.statically_known_gt(size, 0)
        ):
            self.asserts_need_real_inputs = True
        indexing = self.indexing(expr, block_ptr=False, tma_compatibility_checker=None)
        if not isinstance(indexing, IndexingOptions):
            raise AssertionError(f"expected IndexingOptions, got {type(indexing)}")

        index_str = indexing.index_str
        mask_str = indexing.mask_str if indexing.has_mask() else None
        size_str = texpr(self.rename_indexing(size)) if upper else None

        # expr is already wrapped
        line = self.indirect_assert(
            index_str, "0" if lower else None, size_str, mask_str
        )

        buffer = self.get_load_buffer(indexing)
        self.cse.generate(buffer, line, assignment=False, dtype=torch.int32)

    def get_load_buffer(self, indexing):
        if indexing.has_indirect() or indexing.has_tmpmask():
            # Masked loads must come after the mask is computed
            return self.compute
        elif (
            self.inside_reduction
            and self.range_trees[-1].is_loop
            and not indexing.has_rindex()
            and not indexing.has_rmask()
        ):
            # Lift loads whose address and mask are available outside the loop.
            return self.body
        else:
            return self.loads

    def _range_tree_mask_shape(self, mask: str) -> BlockShapeType:
        for tree in self.active_range_trees():
            if tree.owns_mask(mask):
                return tree.mask_shape(self.triton_tensor_ndim())
        return None

    def _mask_shape(self, mask: str | TritonCSEVariable) -> BlockShapeType:
        if isinstance(mask, TritonCSEVariable):
            return mask.shape
        return self._range_tree_mask_shape(mask)

    def _broadcast_shape_with_masks(
        self,
        shape: BlockShapeType,
        mask_vars: OrderedSet[str | TritonCSEVariable],
    ) -> BlockShapeType:
        if shape is None:
            return None

        result_shape = tuple(shape)
        for mask in mask_vars:
            mask_shape = self._mask_shape(mask)
            if mask_shape is None:
                return None
            result_shape = get_broadcasted_shape(result_shape, tuple(mask_shape))

        return result_shape

    def _reduction_invariant_indexing_shape(
        self,
        index: sympy.Expr,
        mask_vars: Iterable[str | TritonCSEVariable],
    ) -> BlockShapeType:
        """Return a minimal shape for reduction-invariant masked indexing.

        For a row index used by a rowwise reduction, dense indexing emits an
        address such as ``tl.broadcast_to(x, [XBLOCK, R0_BLOCK])`` and loads the
        same ``index[x]`` value in every reduction lane. If the address and all
        non-range predicates are independent of the reduction coordinate, this
        returns ``[XBLOCK, 1]`` instead. The reduction consumer broadcasts that
        one loaded value across its reduction lanes.

        An axis remains singleton only when both the address and every non-range
        predicate are broadcast on it. Omitting a fixed-tile reduction axis also
        requires a positive logical extent, which permits removing its synthetic
        range mask. Looped reductions need no extent proof because an empty range
        executes no loop body. Temporary values participate through their
        propagated block shapes, so this also covers provably invariant indirect
        addresses.
        """
        load_mask = self._load_mask
        if not self.inside_reduction or load_mask is None:
            return None

        # Lane-shape changes are currently qualified only on CUDA and ROCm.
        # Other Triton backends retain dense indexing until they are covered.
        device = V.graph.current_device
        if device is None or device.type != "cuda":
            return None

        # These schedules introduce coordinate scopes outside the block shape
        # tracked by this proof.
        if self.cooperative_reduction or self.mix_order_reduction:
            return None

        active_range_trees = self.active_range_trees()
        load_masks = OrderedSet[str | TritonCSEVariable](mask_vars)
        load_masks.add(load_mask)
        shape = self._broadcast_shape_with_masks(
            TritonSymbols.get_block_shape(index), load_masks
        )
        if shape is None:
            return None
        if not shape:
            shape = ("1",) * self.triton_tensor_ndim()

        dense_shape = tuple(self.dense_size_list())
        if len(shape) != len(dense_shape):
            return None
        omitted_reduction = False
        for tree in active_range_trees:
            dim = tree.tensor_dim
            if dim is None or str(shape[dim]) == str(dense_shape[dim]):
                continue
            if not tree.is_reduction:
                if str(shape[dim]) != "1":
                    return None
                continue
            if (
                str(shape[dim]) != "1"
                # Fixed-tile reductions execute even at zero logical extent, while
                # looped reductions execute no body and therefore no narrowed load.
                or (
                    not tree.is_loop
                    and not V.graph.sizevars.statically_known_gt(
                        tree.numel, sympy.S.Zero
                    )
                )
            ):
                return None
            omitted_reduction = True

        if not omitted_reduction:
            return None

        return tuple(shape)

    def _run_loads_enabled(self) -> bool:
        if (
            not config.triton.mix_order_reduction_run_loads
            or not self.mix_order_reduction
            or not self.persistent_reduction
            or self.cooperative_reduction
            or config.triton.dense_indexing
        ):
            return False
        # Run loads need NVIDIA SM80 or newer. XPU and ROCm are not measured yet.
        device = V.graph.current_device
        return (
            device is not None
            and device.type == "cuda"
            and torch.version.hip is None
            and DeviceProperties.create(device).cc >= _RUN_LOAD_MIN_CC
        )

    def _reduction_run_load(
        self, indexing: IndexingOptions, *, dtype: torch.dtype
    ) -> ReductionRunLoad | None:
        """Return a ReductionRunLoad for this load, or None if it keeps the gather.
        Only a run load emits a run index into self.body."""
        index = indexing.index
        if (
            not self._run_loads_enabled()
            or not self.inside_reduction
            or self._load_mask is not None
            or not indexing.has_rindex()
            or indexing.expand_str is not None
            or indexing.has_indirect()
        ):
            return None
        # Expanding a 16-bit load whose address ignores the row slowed some kernels.
        is_16bit_float = dtype in (torch.bfloat16, torch.float16)
        if is_16bit_float and not index.free_symbols.intersection(
            self.range_trees[0].var_list
        ):
            return None
        tree = self.range_trees[-1]
        numel = tree.numel
        # The run index assumes r0_index is exactly tl.arange(0, numel).
        if (
            not isinstance(numel, sympy.Integer)
            or tree.has_custom_codegen_header()
            or tree.mask_name() in indexing.mask_vars
            or self._get_persistent_reduction_block(numel) != numel
        ):
            return None
        width = int(numel)
        if width > _RUN_LOAD_MAX_WIDTH:
            return None
        r_index = tree.index_sym()
        index = sympy_subs(
            index,
            {sym: e.expr for sym, e in self.range_tree_nodes.items() if e.root is tree},
        )
        divs = [
            e
            for e in index.atoms(FloorDiv, ModularIndexing)
            if e.args[0] == r_index
            and isinstance(e.args[1], sympy.Integer)
            and e.args[1] > 0
        ]
        if not divs:
            return None
        # Runs tile the row, so the run length divides the width and every divisor.
        run = math.gcd(width, *(int(e.args[1]) for e in divs))
        if run < _run_load_min_run(dtype):
            return None
        runs = width // run
        # If d is a positive multiple of run, (run*i + lane) // d == i // (d//run)
        # for every lane of run i. The same holds inside ModularIndexing.
        run_id = sympy.Dummy("run_id", integer=True, nonnegative=True)
        index = index.xreplace(
            {e: e.func(run_id, e.args[1] // run, *e.args[2:]) for e in divs}
        )
        if free_symbol_is_type(index, TritonSymbols.reduction_types):
            return None
        # expand() splits only the last (reduction) dimension, so the other
        # dimensions must match the gather's shape.
        ndim = self.triton_tensor_ndim()
        row_index = sympy.Add(*(s for s in index.free_symbols if s != run_id))
        lead_shape = [str(d) for d in TritonSymbols.get_block_shape(row_index)[:-1]]
        lead_shape = lead_shape or ["1"] * (ndim - 1)
        shape = indexing.load_block_shape()
        if lead_shape != [str(d) for d in shape[:-1]]:
            return None
        load_shape = (*lead_shape, str(runs))
        # Like the reduction range entries, the run index goes in self.body,
        # which mix-order kernels emit before their row loop.
        run_index = self.cse.generate(
            self.body,
            f"tl.arange(0, {runs}){self.indexing_size_str(ndim - 1)}"
            f"{self.index_dtype_suffix()}",
            dtype=self.get_index_dtype_as_torch_dtype(),
            shape=("1",) * (ndim - 1) + (str(runs),),
        )
        index = index.xreplace({run_id: sympy_index_symbol(str(run_index))})
        return ReductionRunLoad(self.index_to_str(index), load_shape, run, shape)

    GDC_WAIT = "tl.extra.cuda.gdc_wait()"
    GDC_LAUNCH = "tl.extra.cuda.gdc_launch_dependents()"

    @staticmethod
    def _has_pdl_dependency(
        previous_node: BaseSchedulerNode, current_node: BaseSchedulerNode
    ) -> bool:
        mutation_renames = getattr(current_node, "mutation_renames", {})
        previous_writes = OrderedSet(
            mutation_renames.get(dep.name, dep.name)
            for dep in previous_node.read_writes.writes
            if not isinstance(dep, dependencies.WeakDep)
        )
        return any(
            not isinstance(dep, dependencies.WeakDep) and dep.name in previous_writes
            for dep in current_node.read_writes.reads
        )

    @staticmethod
    def _enable_pdl_codegen():
        enable_pdl = torch._inductor.config.triton.enable_pdl
        selective_pdl = not enable_pdl and torch._inductor.config.nvgemm_pdl != "0"
        if selective_pdl:
            kernel = V.kernel
            if not isinstance(kernel, TritonKernel):
                return False
            enable_pdl = kernel._nvgemm_pdl_enabled
            current_node = getattr(kernel, "current_node", None)
            is_single_launch_kernel = (
                kernel.__class__ is TritonKernel
                and not getattr(kernel, "is_combo_kernel", False)
                and (not kernel._from_combo_codegen or kernel._is_first_combo_launch)
                and not getattr(kernel, "_in_multi_kernel", False)
                and not getattr(kernel, "cooperative_reduction", False)
                and not getattr(kernel, "mix_order_reduction", False)
            )
            if current_node is not None and is_single_launch_kernel:
                scheduler = V.graph.scheduler
                previous_node = (
                    scheduler.previous_nodes[-1]
                    if scheduler is not None and scheduler.previous_nodes is not None
                    else None
                )
                if previous_node is not None:
                    from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_scheduling import (
                        NVUniversalGemmScheduling,
                    )

                    current_node_enables_pdl = (
                        NVUniversalGemmScheduling.is_pdl_enabled_template(previous_node)
                        and TritonKernel._has_pdl_dependency(
                            previous_node, current_node
                        )
                    )
                    enable_pdl = enable_pdl or current_node_enables_pdl
                    kernel._nvgemm_pdl_enabled = enable_pdl
            kernel_args = getattr(kernel, "args", None)
            if getattr(kernel_args, "workspace_args", ()):
                return False
        if not enable_pdl:
            return False
        if isinstance(V.kernel, torch._inductor.select_algorithm.TritonTemplateKernel):
            return False
        # PDL uses CUDA-specific intrinsics (gdc_wait/gdc_launch), not available on ROCm
        if torch.version.hip:
            return False
        if os.environ.get("TRITON_INTERPRET", "0") == "1":
            return False
        return (
            V.graph.get_current_device_or_throw().type == "cuda"
            and torch.cuda.get_device_capability()[0] >= 9
        )

    def _handle_pdl_before_access(
        self, wait_buffer, *dependencies, consider_reads=False
    ):
        if not self._enable_pdl_codegen():
            return
        prev_nodes = (
            V.graph.scheduler.previous_nodes if V.graph.scheduler is not None else None
        )

        def matching_dep(dep):
            if prev_nodes is None:
                raise AssertionError("prev_nodes must not be None")
            prev_deps = [w for n in prev_nodes for w in n.read_writes.writes]
            if consider_reads:
                prev_deps += [r for n in prev_nodes for r in n.read_writes.reads]
            real = V.graph.scheduler.mutation_real_name
            return any(
                real.get(dep, dep) == real.get(w.name, w.name) for w in prev_deps
            )

        if not dependencies:
            raise AssertionError("dependencies must not be empty")
        need_wait = prev_nodes is None or any(matching_dep(d) for d in dependencies)
        if not need_wait:
            return
        # hoist before the loop
        if self.inside_reduction and self.range_trees[-1].is_loop:
            wait_buffer = self.body

        wait_buffer.writeline(self.GDC_WAIT)

    def _handle_pdl_after_load(self, launch_buffer, result_var):
        if not self._enable_pdl_codegen():
            return
        if result_var.use_count > 1:  # we already went through this
            return
        # hoist after the loop
        if self.inside_reduction and self.range_trees[-1].is_loop:
            launch_buffer = self.post_loop_combine

        # the issue is that we need to (a) make sure this happens
        # but (b) do not know if this is last yet
        # so we need to remember this (has_wait), which tells use
        # whether we would have needed it, and check if we are last
        launch_buffer.writeline(self.GDC_WAIT)
        launch_buffer.writeline(self.GDC_LAUNCH)

    def _filter_pdl(self, code: IndentedBuffer):
        new_lines = []
        has_wait = False
        previous_launch = None
        for l in code._lines:
            if type(l) is str and self.GDC_WAIT in l:
                if has_wait:
                    continue
                else:
                    has_wait = True
            if type(l) is str and self.GDC_LAUNCH in l:
                if previous_launch is not None:
                    new_lines.pop(previous_launch)
                previous_launch = len(new_lines)
            new_lines.append(l)
        code._lines = new_lines
        self._pdl_has_wait = has_wait

    def _load_index_split_basis(
        self, index: sympy.Expr, tree: IterationRangesRoot
    ) -> LoadIndexBasis | None:
        """Find split digits that reconstruct a range tree's flat index.

        Each entry is one digit in a mixed-radix index. A complete basis has at
        least two non-unit digits, starts at divisor 1, and forms a contiguous
        divisor chain whose total extent equals the root's numel.

        Symbolic lengths are supported when size analysis can prove those
        identities without guards; otherwise this conservatively returns None.
        """
        sizevars = V.graph.sizevars
        remaining: list[IterationRangesEntry] = []
        for symbol in index.free_symbols:
            entry = self.range_tree_nodes.get(symbol)
            if (
                entry is not None
                and entry.root is tree
                and not sizevars.statically_known_equals(entry.length, sympy.S.One)
            ):
                remaining.append(entry)
        if len(remaining) <= 1:
            return None

        basis: list[IterationRangesEntry] = []
        divisor = sympy.S.One
        # Divisors may be symbolic, so follow the mixed-radix chain with
        # guarded equality instead of sorting them.
        while remaining:
            for i, entry in enumerate(remaining):
                if sizevars.statically_known_equals(entry.divisor, divisor):
                    basis.append(entry)
                    divisor *= entry.length
                    remaining.pop(i)
                    break
            else:
                return None
        if not sizevars.statically_known_equals(divisor, tree.numel):
            return None
        return tuple(basis)

    def _supports_load_index_basis_reuse(self) -> bool:
        """Whether this kernel uses a supported shared coordinate scope."""
        return (
            self.__class__ is TritonKernel
            and self.features.is_reduction()
            and not self.cooperative_reduction
            and not any(
                isinstance(tree, DerivedIterationRangesRoot)
                for tree in self.range_trees
            )
        )

    def _resolve_load_index_bases(self, state: LoadIndexState) -> LoadIndexBases:
        """Return cached bases or derive them from the prior live load."""
        if isinstance(state, _ResolvedLoadIndexState):
            return state.bases
        # A distinct prior load is still in the CSE scope. Discover which
        # range trees it addressed with complete split coordinates.
        return tuple(
            self._load_index_split_basis(state.index, tree) for tree in self.range_trees
        )

    def _rewrite_full_range_with_basis(
        self,
        index: sympy.Expr,
        tree: IterationRangesRoot,
        basis: LoadIndexBasis,
    ) -> sympy.Expr:
        """Replace a tree's flat symbol with its exact split-coordinate sum."""
        split_index = sum(
            (entry.symbol() * entry.divisor for entry in basis), sympy.S.Zero
        )
        basis_symbols = OrderedSet([entry.symbol() for entry in basis])
        replacements: dict[sympy.Symbol, sympy.Expr] = {}
        sizevars = V.graph.sizevars
        for symbol in index.free_symbols - basis_symbols:
            entry = self.range_tree_nodes.get(symbol)
            # Leave alternate splits alone; only the unsplit full range has
            # the direct coordinate identity represented by split_index.
            if entry is None or entry.root is not tree:
                continue
            is_full_range = sizevars.statically_known_equals(
                entry.divisor, sympy.S.One
            ) and sizevars.statically_known_equals(entry.length, tree.numel)
            if is_full_range:
                replacements[symbol] = split_index
        return sympy_subs(index, replacements) if replacements else index

    def _reuse_load_index_basis(self, name: str, index: sympy.Expr) -> sympy.Expr:
        """Rewrite a full-range load coordinate to an observed split basis.

        Reduction bodies can use split coordinates while later pointwise work
        uses one flattened coordinate for the same range root. Looped reductions
        may reuse a basis within their body; closing the loop invalidates CSE and
        clears the basis before codegen enters a different scope.

        TritonKernel subclasses and derived iteration families may use separate
        codegen scopes. Cooperative reductions also use an untested partitioned
        execution model. Only the base, non-cooperative kernel with base range
        trees is accepted here.
        """
        if not self._supports_load_index_basis_reuse():
            return index

        cse = cast(TritonCSE, self.cse)
        # Use the exact buffer/mask scope already defined by TritonCSE.
        cache_key = cse.augment_key(name)
        state = cse._load_index_states.get(cache_key)
        if state is None:
            # Defer range-tree analysis until another live load from this CSE
            # scope uses the same buffer with a different index.
            cse._load_index_states[cache_key] = _UnresolvedLoadIndexState(index, index)
            return index
        if state.index == index:
            return state.result

        bases = self._resolve_load_index_bases(state)
        result = index
        for tree, basis in zip(self.range_trees, bases, strict=True):
            if basis is not None:
                result = self._rewrite_full_range_with_basis(result, tree, basis)
        if result != index:
            result = V.graph.sizevars.simplify_with_ranges(result, self.var_ranges())
        cse._load_index_states[cache_key] = _ResolvedLoadIndexState(
            index, result, bases
        )
        return result

    def partial_accumulate(
        self, name: str, reduction_type, val, extra_meta: dict[str, Any]
    ):
        self.saved_partial_accumulate.append(
            PartialAccumulate(name, reduction_type, val)
        )

    def _record_negative_offset(self, name: str, index: sympy.Expr | None) -> None:
        """Set ``negative_offset_found`` if this access may go below ``name``'s pointer.

        Only graph inputs that as_strided rebased to a negative offset on HIP are
        checked; ``name`` may also be a mutation buffer of such an input. ``index``
        is the offset from the data pointer, or ``None`` when it is only known at
        runtime. A ``None`` index, or one whose lower bound cannot be determined,
        counts as negative. The flag is never cleared.
        """
        if torch.version.hip is None or self.negative_offset_found:
            return
        # A store into a mutated input names the mutation buffer, not the input.
        if V.graph.scheduler:
            name = V.graph.scheduler.mutation_real_name.get(name, name)
        if name not in V.graph.inputs_with_negative_as_strided_offset:
            return
        if index is None:
            self.negative_offset_found = True
            return

        index = sympy.expand(
            V.graph.sizevars.remove_precomputed_replacements(index), identity=True
        )
        if not index.free_symbols:
            self.negative_offset_found = bool(index < 0)
            return

        if not any(
            term.could_extract_minus_sign() for term in sympy.Add.make_args(index)
        ):
            return

        shape_ranges = V.graph.sizevars.shape_env.var_to_range
        var_ranges = dict(shape_ranges)
        try:
            for var, size in self.var_ranges().items():
                size_upper = bound_sympy(Max(size - 1, 0), shape_ranges).upper
                var_ranges[var] = ValueRanges(0, size_upper)
            self.negative_offset_found = bool(bound_sympy(index, var_ranges).lower < 0)
        except Exception:
            # A negative term with unknown bounds cannot safely use unsigned offsets.
            self.negative_offset_found = True

    def load(self, name: str, index: sympy.Expr):
        """
        Load from the memory location 'name', offset by some indexing expression 'index'.
        """
        var = self.args.input(name)
        load_counts = self._load_counts
        load_counts[name] += 1
        make_line: Callable[[str], str | DelayReplaceLine] = identity
        if (
            config.triton.mask_aware_index_simplification
            and isinstance(self._load_mask, TritonCSEVariable)
            and self._load_mask.mask_axioms
        ):
            index = _simplify_index_with_mask_axioms(
                index, self.var_ranges(), self._load_mask.mask_axioms
            )

        # Align a flat epilogue load with split coordinates already used in the body.
        index = self._reuse_load_index_basis(name, index)
        indirect_indexing = self.is_indirect_indexing(index)
        original_index = index
        dtype = V.graph.get_dtype(name)
        uses_uint8_storage = use_uint8_triton_storage_for_cuda_float8_e4m3fn(dtype, var)

        if self.host_side_tma_enabled:
            if self._host_tma_non_materializable_buffers is None:
                self._prescan_host_tma_materializability()
            if name in (self._host_tma_non_materializable_buffers or ()):
                self._host_tma_non_materializable.add(var)

        skip_tma = self.host_side_tma_enabled and self._check_buffer_alignment(
            name, var, dtype
        )
        tma_checker = (
            None
            if skip_tma
            else self.tma_compatibility_checker_cls(
                self,
                dtype,
                for_store=False,
                force=getattr(self, "tma_load_for_template_epilogue", False),
                buffer_name=name,
                arg_name=var,
            )
        )
        indexing = self.indexing(
            index,
            block_ptr=True,
            tma_compatibility_checker=tma_checker,
            allow_reduction_invariant_indexing=True,
        )

        run_load = None
        if isinstance(indexing, IndexingOptions):
            # See Note [Reduction run loads]
            run_load = self._reduction_run_load(indexing, dtype=dtype)
            self._record_negative_offset(name, indexing.index)
            if self._has_stride1_on_rdim(indexing.index):
                self.has_load_with_contiguous_rdim = True

        has_rindex = indexing.has_rindex()
        has_tmpmask = indexing.has_tmpmask()

        # Keep the variable in cache if were going to reuse it. Equiv., if any of the following hold
        #  1) We are doing broadcasting
        #  2) It is a non-coalesced load. The intuition is that if it's
        #  non-coalesced, we will likely load each element multiple times in
        #  practice.
        #  3) The buffer will be loaded later and it won't be CSE'd. Equiv.,
        #  if all the following hold
        #   3.1) We are in a looped or persistent reduction
        #   3.2) Its not its last load
        #   3.3) This load will not be lifted to the body
        #
        is_coalesced = any(
            i == 1 for i in self.get_strides_of_load(original_index).values()
        )
        if self.is_broadcasted(original_index):
            ep = ", eviction_policy='evict_last'"
        elif not is_coalesced:
            ep = ", eviction_policy='evict_last'"
        elif self.inside_reduction and (
            self.persistent_reduction or self.range_trees[-1].is_loop
        ):

            def decide_later():
                if load_counts[name] > expected_count and (
                    has_rindex or indirect_indexing
                ):
                    return "evict_last"
                return "evict_first"

            expected_count = load_counts[name]
            ep = ", eviction_policy='<EP>'"
            make_line = functools.partial(DelayReplaceLine, "<EP>", decide_later)
        else:
            ep = ""

        if (
            has_tmpmask or has_rindex or self._load_other is not None
        ) and indexing.has_mask():
            if self._load_other:
                other = f", other={constant_repr(self._load_other)}"
            elif uses_uint8_storage:
                other = ", other=0"
            else:
                other = ", other=0.0"
        else:
            other = ""

        """Check if the buffer we're about to load, has
        more than one read dependency
        NOTE: enabled with env variable TORCHINDUCTOR_SKIP_L1
        """
        has_read_deps = True
        if config.triton.skip_l1_cache:
            buffer_read_counts = self.features.buffer_read_counts()
            # Graph inputs, primals_*, arg*_* would not be tracked by `buffer_read_counts`
            # and it'd be fair to expect them to be reused.
            if name in buffer_read_counts:
                has_read_deps = buffer_read_counts[name] > 1
        """Skip L1 cache if we're (pretty?) sure the data is used only once
        """
        skip_l1_cache = (
            not self.is_broadcasted(original_index)
            and not self.inside_reduction
            and not has_read_deps
            and is_coalesced  # for indirect loads is_coalesced is False?
        )
        cachemod = ""
        if skip_l1_cache:
            cachemod = ", cache_modifier='.cg'"

        append_broadcast = None
        shape: BlockShapeType = None
        native_mm_desc_info: tuple[str, torch.dtype] | None = None

        if should_unwrap_unspec_arg(name):
            line = var
            # unwrapped bf16/fp16 0d tensors are passed in as float32 scalars
            # see triton_utils.py:signature_of
            if dtype in (torch.float16, torch.bfloat16):
                if config.triton.codegen_upcast_to_fp32:
                    dtype = torch.float32
                else:
                    line += f".to({triton_type(dtype)})"
            shape = ()

        else:
            if isinstance(indexing, (BlockPtrOptions, TensorDescriptorOptions)):
                block_descriptor, other = self.codegen_block_ptr(
                    name, var, indexing, other
                )
                if isinstance(indexing, BlockPtrOptions):
                    line = f"tl.load({block_descriptor}{other}{ep}{cachemod})"
                    line, shape = indexing.codegen_broadcast_and_reshape(
                        line,
                        indexing.block_shape,
                        indexing.final_shape,
                        allow_implicit=True,
                        for_store=False,
                    )
                elif (
                    self.is_native_matmul
                    and dtype in (torch.float16, torch.bfloat16)
                    and V.graph.get_current_device_or_throw().type == "xpu"
                ):
                    # Defer reshape/transpose and fp32 upcast to separate CSE
                    # vars so direct tl.dot consumers can use the raw descriptor
                    # tile directly without breaking XPU 2D block-IO lowering.
                    desc_load_expr = self.codegen_descriptor_load_line(
                        block_descriptor, indexing
                    )
                    native_mm_desc_info = (desc_load_expr, dtype)
                    line = desc_load_expr
                else:
                    line = self.codegen_descriptor_load_line(block_descriptor, indexing)
                    desc_target_shape = (
                        indexing.final_shape[:-1]
                        if (
                            self._use_xpu_native_matmul_2d_epilogue()
                            and len(indexing.final_shape) == 3
                            and str(indexing.final_shape[2]) == "1"
                        )
                        else indexing.final_shape
                    )
                    line, shape = indexing.codegen_broadcast_and_reshape(
                        line,
                        indexing.block_shape,
                        desc_target_shape,
                        allow_implicit=True,
                        for_store=False,
                    )
            elif is_sympy_integer_like(original_index):
                self._reject_if_template_host_tma(var)
                self._host_tma_non_materializable.add(var)
                self._discard_host_tma_descriptor(var)
                line = f"tl.load({var} + ({original_index}))"
                append_broadcast = indexing.expand_str
                shape = ()
            else:
                self._reject_if_template_host_tma(var)
                self._host_tma_non_materializable.add(var)
                self._discard_host_tma_descriptor(var)
                if run_load is not None:
                    index_str, shape = run_load.index_str, run_load.load_shape
                else:
                    index_str, shape = indexing.index_str, indexing.load_block_shape()
                line = f"tl.load({var} + ({index_str}), {indexing.mask_str}{ep}{other}{cachemod})"

            if native_mm_desc_info is None:
                if (
                    dtype in (torch.float16, torch.bfloat16)
                    and config.triton.codegen_upcast_to_fp32
                ):
                    line += ".to(tl.float32)"
                    dtype = torch.float32
                if dtype == torch.bool and torch.version.hip is None:
                    # Workaround for https://github.com/triton-lang/triton/issues/2151
                    # tl.load returns int8 when loading from pointer to int1
                    # NOTE: Currently causes hangs on bool UTs for ROCm
                    line += ".to(tl.int1)"
                    dtype = torch.bool

        load_buffer = self.get_load_buffer(indexing)
        # Read-after-write companion to the #1615 guard in store(). If we read
        # back a buffer we stored in a reduction loop, coalescing can put the
        # store and load on different warps, so a warp may read before another
        # warp's write is visible. Barrier first to make the writes visible.
        if (
            name in self.cse.invalidated_stores
            and V.graph.get_current_device_or_throw().type != "cpu"
        ):
            load_buffer.writeline(DeferredLine(name, "tl.debug_barrier()"))
        self._handle_pdl_before_access(load_buffer, name)
        if native_mm_desc_info is not None:
            if not isinstance(indexing, TensorDescriptorOptions):
                raise AssertionError("expected TensorDescriptorOptions")
            desc_load_expr, orig_dtype = native_mm_desc_info
            raw_desc_var = self.cse.generate(
                load_buffer,
                desc_load_expr,
                dtype=orig_dtype,
                shape=tuple(indexing.block_shape),
            )
            if not isinstance(raw_desc_var, TritonCSEVariable):
                raise AssertionError(
                    f"expected TritonCSEVariable, got {type(raw_desc_var)}"
                )
            raw_desc_var.mask_vars = indexing.mask_vars  # type: ignore[assignment]
            desc_target_shape = (
                indexing.final_shape[:-1]
                if (
                    self._use_xpu_native_matmul_2d_epilogue()
                    and len(indexing.final_shape) == 3
                    and str(indexing.final_shape[2]) == "1"
                )
                else indexing.final_shape
            )
            shaped_line, shape = indexing.codegen_broadcast_and_reshape(
                str(raw_desc_var),
                indexing.block_shape,
                desc_target_shape,
                allow_implicit=True,
                for_store=False,
            )
            if shaped_line == str(raw_desc_var):
                shaped_var = raw_desc_var
            else:
                shaped_var = self.cse.generate(
                    load_buffer, shaped_line, dtype=orig_dtype, shape=shape
                )
                if not isinstance(shaped_var, TritonCSEVariable):
                    raise AssertionError(
                        f"expected TritonCSEVariable, got {type(shaped_var)}"
                    )
                shaped_var.mask_vars = indexing.mask_vars  # type: ignore[assignment]
            self._native_matmul_desc_raw[shaped_var] = raw_desc_var
            self._native_matmul_zero_padded_loads.add(raw_desc_var)
            self._native_matmul_zero_padded_loads.add(shaped_var)
            if config.triton.codegen_upcast_to_fp32:
                result_var = self.cse.generate(
                    load_buffer,
                    f"{shaped_var}.to(tl.float32)",
                    dtype=torch.float32,
                    shape=shape,
                )
                dtype = torch.float32
                self._native_matmul_upcast_source[result_var] = shaped_var
            else:
                result_var = shaped_var
            if not self.inside_reduction or load_buffer is self.body:
                self.outside_loop_vars.add(raw_desc_var)
                self.outside_loop_vars.add(shaped_var)
        else:
            result_var = self.cse.generate(
                load_buffer, make_line(line), dtype=dtype, shape=shape
            )
        self._handle_pdl_after_load(load_buffer, result_var)
        if result_var.use_count > 1:
            load_counts[name] -= 1  # don't double count cache hit
        if not isinstance(result_var, TritonCSEVariable):
            raise AssertionError(f"expected TritonCSEVariable, got {type(result_var)}")
        result_var.mask_vars = indexing.mask_vars  # type: ignore[assignment]

        if run_load is not None:
            result_var = self.cse.generate(
                load_buffer,
                run_load.expand(str(result_var)),
                dtype=dtype,
                shape=run_load.shape,
            )
            result_var.mask_vars = indexing.mask_vars  # type: ignore[assignment]

        if append_broadcast:
            bcast_operand = result_var
            if dtype == torch.bool and str(result_var) in ("True", "False"):
                bcast_operand = (
                    f"tl.full([1], {1 if str(result_var) == 'True' else 0}, tl.int1)"
                )
            line = f"tl.broadcast_to({bcast_operand}, {append_broadcast})"
            result_var = self.cse.generate(
                load_buffer, line, dtype=dtype, shape=indexing.expand_shape
            )
            if indexing.mask_vars:
                if dtype.is_floating_point:
                    zero = "0.0"
                elif dtype == torch.bool:
                    zero = "True"
                else:
                    zero = "0"
                other_val = (
                    constant_repr(self._load_other) if self._load_other else zero
                )
                line = f"tl.where({indexing.mask_str}, {result_var}, {other_val})"
                result_var = self.cse.generate(
                    load_buffer,
                    line,
                    dtype=dtype,
                    shape=self._broadcast_shape_with_masks(
                        result_var.shape, indexing.mask_vars
                    ),
                )

        if (
            self._use_xpu_native_matmul_2d_epilogue()
            and result_var.shape is not None
            and len(result_var.shape) == 3
            and str(result_var.shape[2]) == "1"
        ):
            shape_2d = tuple(result_var.shape[:2])
            reshaped_expr = triton_reshape(
                str(result_var), list(result_var.shape), list(shape_2d)
            )
            orig_masks = result_var.mask_vars
            result_var = self.cse.generate(
                load_buffer, reshaped_expr, dtype=result_var.dtype, shape=shape_2d
            )
            if not isinstance(result_var, TritonCSEVariable):
                raise AssertionError(
                    f"expected TritonCSEVariable, got {type(result_var)}"
                )
            result_var.mask_vars = orig_masks

        # Only CSE values emitted outside the loop remain valid after it closes.
        if not self.inside_reduction or load_buffer is self.body:
            self.outside_loop_vars.add(result_var)

        # An indirect load can read past the end of a buffer when its index is
        # not checked, so only a direct load is known to read the zeros.
        if (
            not self._load_other
            and not indirect_indexing
            and self._is_zero_in_autotune_block(name)
        ):
            result_var.zero_in_autotune_block = True
        return result_var

    @staticmethod
    def _is_zero_in_autotune_block(name: str) -> bool:
        """Whether buffer `name` holds zeros whenever the compile-time autotune
        block launches a kernel that reads it: the block fills each non-float
        graph input and constant with zeros (rand_strided), and only a mutation
        writes to one.
        """
        graph = V.graph
        return (
            (name in graph.graph_inputs or name in graph.constants)
            and name not in graph.mutated_buffers
            and not graph.get_dtype(name).is_floating_point
        )

    def store(
        self, name: str, index: sympy.Expr, value: CSEVariable, mode: StoreMode = None
    ) -> None:
        """
        store the 'value' to the memory location 'name', offset by some indexing expression 'index'.
        """

        var = self.args.output(name)
        original_index = index
        dtype = V.graph.get_dtype(name)

        buffer_misaligned = self._check_buffer_alignment(name, var, dtype)

        tma_compatibility_checker = None
        if not buffer_misaligned and (mode is None or mode == "tma"):
            force = mode == "tma" or getattr(self, "tma_store", False)
            tma_compatibility_checker = self.tma_compatibility_checker_cls(
                self,
                dtype,
                for_store=True,
                force=force,
                buffer_name=name,
                arg_name=var,
            )
        indexing = self.indexing(
            index,
            dense_indexing=True,
            block_ptr=mode is None,
            tma_compatibility_checker=tma_compatibility_checker,
            mask_constant_index=mode == "atomic_add",
        )

        if isinstance(indexing, IndexingOptions):
            self._record_negative_offset(name, indexing.index)
            if self._has_stride1_on_rdim(indexing.index):
                self.stores_with_contiguous_rdim.append(name)

        # Guard against write-after-read corruption in triton.
        # See # https://github.com/triton-lang/triton/issues/1615
        # This triton bug means that a load which is broadcasted over multiple
        # warps may see the result of a store that happens later in the triton
        # program. The workaround is to add a barrier before storing, which
        # enforces that all warps have already read the data.
        is_inplace = name in self.args.inplace_buffers
        is_broadcasted = self.is_broadcasted(original_index)
        if is_inplace and is_broadcasted:
            self.stores.writeline(DeferredLine(name, "tl.debug_barrier()"))

        if isinstance(indexing, (BlockPtrOptions, TensorDescriptorOptions)):
            block_descriptor, other = self.codegen_block_ptr(name, var, indexing)
            # block_ptr / tma descriptor stores don't do implicit casting
            line = self.codegen_block_ptr_store_line(
                name, indexing, block_descriptor, value, other
            )
        elif mode is None:
            # If indexing is an integer and value has block shape larger than one,
            # broadcasting fails. So, we manually broadcast indexing to the value shape.
            # Without broadcast :
            # tl.store(out_ptr0 + (tl.full([1, 1], 0, tl.int32)), tmp4, xmask) # Fail
            #
            # With broadcast:
            # tl.store(out_ptr0 + (tl.full([1, 1], 0, tl.int32).broadcast_to((XBLOCK,1)), tmp4, xmask)
            store_value: str | CSEVariable = value
            if (
                isinstance(value, CSEVariable)
                and value.shape is not None
                and len(value.shape) == 2
                and self.triton_tensor_ndim() == 3
            ):
                store_value = f"{value}[:, :, None]"
            indexing_str = indexing.index_str
            if is_sympy_integer_like(index):
                if self.is_combo_kernel:
                    # In combo kernels, broadcast pointer to match mask shape
                    indexing_str += f".broadcast_to({self.dense_size_str()})"
                elif value.shape is not None and not all(
                    str(x) == "1" for x in value.shape
                ):
                    bcast_dims = (
                        (*value.shape, 1)
                        if len(value.shape) == 2 and self.triton_tensor_ndim() == 3
                        else value.shape
                    )
                    value_shape = ", ".join(map(str, bcast_dims))
                    indexing_str += f".broadcast_to({value_shape})"
            self._reject_if_template_host_tma(var)
            self._host_tma_non_materializable.add(var)
            self._discard_host_tma_descriptor(var)
            line = f"tl.store({var} + ({indexing_str}), {store_value}, {indexing.mask_str})"
        elif mode == "atomic_add":
            self.atomic_add_found = True
            store_value = value
            if (
                isinstance(value, CSEVariable)
                and value.shape is not None
                and len(value.shape) == 2
                and self.triton_tensor_ndim() == 3
            ):
                store_value = f"{value}[:, :, None]"
            indexing_str = indexing.index_str
            if (
                is_sympy_integer_like(index)
                and value.shape is not None
                and not all(str(x) == "1" for x in value.shape)
            ):
                bcast_dims = (
                    (*value.shape, 1)
                    if len(value.shape) == 2 and self.triton_tensor_ndim() == 3
                    else value.shape
                )
                value_shape = ", ".join(map(str, bcast_dims))
                indexing_str += f".broadcast_to({value_shape})"
            # PyTorch bool accumulation has OR semantics.
            atomic_op = "atomic_or" if dtype == torch.bool else "atomic_add"
            line = f"tl.{atomic_op}({var} + ({indexing_str}), {store_value}, {indexing.mask_str}, sem='relaxed')"
        else:
            raise NotImplementedError(f"store mode={mode}")

        exit_stack = contextlib.ExitStack()
        if not self.inside_reduction and self.cooperative_reduction:
            exit_stack.enter_context(self.guard_cooperative_store(name, self.stores))

        self._handle_pdl_before_access(self.stores, name, consider_reads=True)
        self.stores.writeline(DeferredLine(name, line))

        if not self.inside_reduction:
            self.outside_loop_vars.add(value)

        exit_stack.close()

    def device_assert_async(self, cond, msg) -> None:
        # Without Triton debug asserts, the assert is compiled out and cannot fail.
        if triton_heuristics._should_enable_triton_debug_asserts(
            self.inductor_meta_common()
        ):
            self.asserts_need_real_inputs = True
        self.compute.writeline(f"tl.device_assert({cond}, {repr(msg)})")

    def guard_cooperative_store(self, name, buffer):
        """
        For cooperative reductions only one thread block should write out the result.
        We rotate which thread block does each write for better parallelism
        """
        idx = self.cooperative_reduction_workspace_cache.increment_store_count()
        buffer.writeline(DeferredLine(name, f"if rsplit_id == ({idx} % RSPLIT):"))
        return buffer.indent()

    def _combine_masks(self, *variables: CSEVariable | None):
        masks = None
        for elem in variables:
            if elem is None:
                continue
            if hasattr(elem, "mask_vars"):
                if masks is None:
                    masks = elem.mask_vars
                else:
                    masks = masks | elem.mask_vars
        return masks

    def bucketize(
        self,
        values: CSEVariable,
        boundaries: tuple[str, sympy.Expr, sympy.Expr, sympy.Expr],
        boundary_indices: CSEVariable,
        indexing_dtype: torch.dtype,
        right: bool,
        sorter: tuple[str, sympy.Expr] | None = None,
        sorter_indices: CSEVariable | None = None,
    ) -> CSEVariable:
        """
        See [Note: Inductor bucketize op]
        """

        # Triton performance for bucketize_binary_search is much better when the number
        # of threads equals the number of elements.
        # If we're trying to use a bucketize kernel, we should make sure that an
        # autotuning config with num_elements_per_warp=(warp_size) exists.
        self.autotune_hints.add(AutotuneHint.ONE_ELEMENT_PER_THREAD)

        # The search reads both lookup tensors at offsets known only at runtime.
        self._record_negative_offset(boundaries[0], None)
        if sorter:
            self._record_negative_offset(sorter[0], None)

        boundaries_ptr = self.args.input(boundaries[0])
        boundary_size = self.index_to_str(boundaries[1])
        boundaries_underlying_numel = self.index_to_str(boundaries[2])
        boundary_stride = self.index_to_str(boundaries[3])
        sorter_ptr = self.args.input(sorter[0]) if sorter else "None"
        sorter_stride = self.index_to_str(sorter[1]) if sorter else "None"

        if indexing_dtype == torch.int32:
            triton_dtype = "tl.int32"
        elif indexing_dtype == torch.int64:
            triton_dtype = "tl.int64"
        else:
            raise NotImplementedError(
                "Bucketize only supports indexing with int32 and int64"
            )

        self._handle_pdl_before_access(
            self.compute, boundaries[0], *([sorter[0]] if sorter else [])
        )
        result = self.cse.generate(
            self.compute,
            f"triton_helpers.bucketize_binary_search({values}, "
            f"{boundaries_ptr}, {boundary_size}, {boundaries_underlying_numel}, {boundary_stride}, "
            f"{boundary_indices}, "
            f"{triton_dtype}, "
            f"{right}, "
            f"{sorter_ptr}, {sorter_stride}, "
            f"{sorter_indices}, "
            ")",
            dtype=indexing_dtype,  # type: ignore[attr-defined]
            shape=values.shape,
        )
        self._handle_pdl_after_load(self.compute, result)

        masks = self._combine_masks(values, boundary_indices, sorter_indices)
        result.mask_vars = masks  # type: ignore[attr-defined]

        return result

    def reduction_resize(self, value) -> str:
        ndims = self.triton_tensor_ndim()
        if ndims == 1:
            return f"triton_helpers.promote_to_tensor({value})"

        nreduce = self.num_reduction_dims
        sizes = [":"] * (ndims - nreduce) + ["None"] * nreduce
        return f"{value}[{', '.join(sizes)}]"

    def reduction_resize_and_shape(self, value, shape) -> tuple[str, BlockShapeType]:
        ndims = self.triton_tensor_ndim()
        if ndims == 1:
            return f"triton_helpers.promote_to_tensor({value})", shape

        nreduce = self.num_reduction_dims
        sizes = [":"] * (ndims - nreduce) + ["None"] * nreduce
        new_shape = (
            (*shape[: (ndims - nreduce)], *[1] * nreduce) if shape is not None else None
        )
        return f"{value}[{', '.join(sizes)}]", new_shape

    def reduction_collapse_dims(
        self, buffer, value: CSEVariable, dtype: torch.dtype
    ) -> CSEVariable:
        """
        Reshape to RBLOCK, collapsing all reduction dims.
        """
        # This is not needed for 1D reductions.
        if self.num_reduction_dims == 1:
            return value

        target_ndim = self.triton_tensor_ndim() - self.num_reduction_dims
        initial_shape = self.dense_size_list()
        target_shape = initial_shape[:target_ndim] + ["RBLOCK"]
        return self.cse.generate(
            buffer,
            triton_reshape(str(value), initial_shape, target_shape),
            dtype=dtype,
            shape=tuple(target_shape),
        )

    @functools.cached_property
    def use_scalar_accumulators(self) -> bool:
        """
        Per-row accumulators for every reduction of a large inner reduction
        loop: each block is reduced along the reduction dim before it is folded
        into the running state, so only the per-row state stays live. The path
        is taken around an online softmax, whose shapes were swept; the arg and
        plain reductions fused with it (Domino cross entropy) are scalarized
        alongside. The size, load and full-size output limits come from that
        sweep.
        """
        features = self.features
        if (
            not config.triton.scalar_accumulators
            # Which signed zero wins a strict max depends on the reduction
            # block, so strict mode keeps the single-config vector path.
            or config.strict_signed_zero
            or self.is_combo_kernel
            or self.cooperative_reduction
            # Nested and sub-parent reductions emit extra nodes into the grid.
            or features.indexing_node_schedule is not features.node_schedule
            or self.num_reduction_dims != 1
            or torch.version.hip is not None
            or V.graph.get_current_device_or_throw().type != "cuda"
            or V.graph.sizevars.optimization_hint(features.reduction_numel) <= 4096
            or features.get_reduction_hint(self.tiling_scores) != ReductionHint.INNER
        ):
            return False
        online_softmax_nodes = 0
        for node in features.reduction_nodes():
            buf = node.node
            # tl.reduce cannot take int1; bool-typed reductions keep the vector
            # path, which casts after the loop.
            if not isinstance(buf, ir.ComputedBuffer) or buf.get_dtype() == torch.bool:
                return False
            reduction_type = buf.get_reduction_type()
            if reduction_type == "online_softmax_reduce":
                online_softmax_nodes += 1
            elif reduction_type not in ARG_REDUCTION_TYPES + PLAIN_REDUCTION_TYPES:
                return False
        # The sweep covered kernels with one or two online softmaxes.
        if online_softmax_nodes not in (1, 2):
            return False
        nodes = OrderedSet(features.scheduler_nodes())
        produced = OrderedSet(
            buf.get_name() for node in nodes for buf in node.get_outputs()
        )
        loads = OrderedSet(
            dep
            for node in nodes
            for dep in node.read_writes.reads
            if isinstance(dep, dependencies.MemoryDep) and dep.name not in produced
        )
        if len(loads) > 3:
            return False
        sizevars = V.graph.sizevars
        full_numel = sizevars.optimization_hint(
            features.numel * features.reduction_numel
        )
        full_size_outputs = sum(
            any(user.node not in nodes for user in buf.users)
            and sizevars.optimization_hint(buf.node.get_numel()) >= full_numel
            for node in nodes
            for buf in node.get_outputs()
        )
        return full_size_outputs <= 1

    def use_scalar_online_softmax(
        self, value: CSEVariable | tuple[CSEVariable, ...]
    ) -> bool:
        # Split-reduction combines pass partial (max, sum) tuples. Checked out
        # of line so the type checker does not narrow `value` to a tuple in
        # the reduction() branches that follow.
        return not isinstance(value, tuple) and self.use_scalar_accumulators

    def reduction(
        self,
        dtype: torch.dtype,
        src_dtype: torch.dtype,
        reduction_type: ReductionType,
        value: CSEVariable | tuple[CSEVariable, ...],
    ) -> CSEVariable | tuple[CSEVariable, ...]:
        """
        codegen reduction of value to Triton according the reduction_type
        """

        def maybe_upcast(value: CSEVariable) -> CSEVariable:
            # Math reductions in small floats are less accurate because the Triton
            # compiler does not automatically promote to FP32 for accumulation.
            # Additionally, max/min reductions do not support FP16/BF16.  Manually
            # promote to FP32 here.
            return (
                ops.to_dtype(value, torch.float32)
                if low_precision_fp_var(value)
                else value
            )

        # The value's tracked dtype can differ from src_dtype (e.g. it is already
        # fp32 under codegen_upcast_to_fp32), so promote on src_dtype as well to
        # keep the accumulator and the final cast consistent with the source.
        do_upcast = low_precision_fp(src_dtype) or pytree.tree_any(
            low_precision_fp_var, value
        )
        original_dtype = dtype
        original_src_dtype = src_dtype
        if do_upcast:
            # Only promote FB16/BF16; do not promote other integer/boolean dtypes
            value = pytree.tree_map(maybe_upcast, value)
            src_dtype = torch.float32 if low_precision_fp(src_dtype) else src_dtype
            dtype = torch.float32 if low_precision_fp(dtype) else dtype

        if not self.inside_reduction:
            raise AssertionError("expected inside_reduction")
        masks = OrderedSet(tree.mask_name() for tree in self.range_trees)
        self.filter_masks(masks)
        masks = sorted(masks)
        if self._load_mask:
            masks.append(self._load_mask)
        reduction_range_prefix = self.range_trees[-1].prefix[0]

        # Eager tree-reduces each tile before accumulating tiles linearly.
        strict_reduction = (
            self._strict_reduction_rblock() is not None
            and reduction_type in ("sum", "prod")
        )
        strict_reduction_loop = strict_reduction and not self.persistent_reduction
        # Combiner for the persistent strict path: "+" for sum, "*" for prod
        # (identity 0.0 / 1.0 comes from `default`); the loop uses combine_fn.
        strict_op = "*" if reduction_type == "prod" else "+"

        # When we do native matmtul codegen,
        # we don't want to keep reduction blocks in the accumulator.
        # so instead of naively calling dense_size_str(), we filter out
        # reduction block from accumulator and only keep (Y,X).
        # In bmm (Z,Y,R)x(Z,R,X) case, we also remove z dimension from accumulator
        # because 3d (Z,Y,X) tl.dot is somehow slower than 2d tl.dot.
        # Instead, we force Z0_BLOCK to be always 1 during autotune.
        dot_raw_value = (
            value
            if reduction_type == "dot" and isinstance(value, CSEVariable)
            else None
        )
        dense_size_str: str
        if self.is_native_matmul:
            dense_sizes = self.dense_size_list()
            if len(dense_sizes) < 3:
                raise AssertionError(
                    f"expected at least 3 dense sizes, got {len(dense_sizes)}"
                )
            xy_sizes_only = [size for size in dense_sizes if "X" in size or "Y" in size]
            dense_size_str = f"[{', '.join(xy_sizes_only)}]"
            value_shape = tuple(xy_sizes_only)
        else:
            dense_size_str = self.dense_size_str()
            value_shape = tuple(self.dense_size_list())

        # Say we have
        #     tmp0 = ops.constant(1, torch.int64)
        #     tmp1 = ops.reduction(torch.int64, torch.int64, "sum", tmp0)
        # tmp0 in the triton code is either a scalar, or single-element tensor
        # so if we emit tl.sum directly, it will only give 1 instead of RBLOCK * 1
        # To avoid this, we broadcast to the expected shape first.
        def broadcast_value(v: CSEVariable) -> CSEVariable:
            if v.shape is not None and tuple(str(s) for s in v.shape) == value_shape:
                return v
            return self.cse.generate(
                self.compute,
                f"tl.broadcast_to({v}, {dense_size_str})",
                dtype=v.dtype,
                shape=value_shape,
            )

        value = self._map_tuple_or_scalar(broadcast_value, value)

        arg_index_reduction_types = ("argmax", "argmin")
        arg_value_reduction_types = ("argmax_value", "argmin_value")
        arg_with_value_reduction_types = ("argmax_with_value", "argmin_with_value")
        arg_reduction_types = ARG_REDUCTION_TYPES
        arg_root_ops = {
            "argmax": "max",
            "argmin": "min",
            "argmax_value": "max",
            "argmin_value": "min",
            "argmax_with_value": "max",
            "argmin_with_value": "min",
        }

        logical_index = None
        if reduction_type in arg_reduction_types:
            if isinstance(value, tuple):
                value, logical_index = value

        dim = self.triton_tensor_ndim() - self.num_reduction_dims
        root_op: str

        def final_reduction(
            buffer,
            value: CSEVariable,
            result_type: torch.dtype | None,
        ) -> tuple[str, torch.dtype | None, BlockShapeType]:
            """
            Helper to generate a reduction call, e.g. tl.sum.
            """
            triton_reduction_fn = get_triton_reduction_function(reduction_type)
            if strict_reduction and reduction_type == "prod":
                # Strict prod carries reduction_ordering via a dedicated helper;
                # the default triton_helpers.prod stays portable on Triton builds
                # that lack the keyword.
                triton_reduction_fn = "triton_helpers.prod_inner_tree"

            value = self.reduction_collapse_dims(buffer, value, dtype)
            if reduction_type == "dot":
                # Native matmul is a special case because accumulator shape is fixed to (Y,X)
                is_bmm = len(self.dense_size_list()) == 4
                if value.shape is None:
                    raise AssertionError("value.shape must not be None")
                if is_bmm:
                    result = f"{value}[None,:,:,None]"  # (Y,X) to (Z=1,Y,X,R=1)
                    shape = [1, *value.shape, 1]
                elif (
                    self.is_native_matmul
                    and not self._disable_xpu_native_matmul_2d_dot
                    and V.graph.get_current_device_or_throw().type == "xpu"
                    and len(self.dense_size_list()) == 3
                    and not self.cooperative_reduction
                    and not self._has_indirect_indexing_nodes()
                ):
                    # Keep 2D [YBLOCK, XBLOCK] on XPU so post-dot epilogues
                    # avoid 3D -> tl.reshape -> 2D SLM staging in descriptor stores.
                    self._has_xpu_native_matmul_2d_dot = True
                    result = str(value)
                    shape = list(value.shape)
                else:
                    result = f"{value}[:,:,None]"  # (Y,X) to (Y,X,R=1)
                    shape = [*value.shape, 1]
            else:
                reduction_ordering = (
                    ", reduction_ordering=tl.constexpr(tl.ReductionOrdering.INNER_TREE)"
                    if strict_reduction
                    else ""
                )
                result, shape = self.reduction_resize_and_shape(  # type: ignore[assignment]
                    f"{triton_reduction_fn}({value}, {dim}{reduction_ordering})",
                    value.shape,
                )

            if result_type is not None:
                result = f"{result}.to({self.dtype_to_str(result_type)})"
            else:
                result_type = value.dtype

            return result, result_type, shape

        def final_reduction_define(
            buffer,
            result_var: CSEVariable,
            value: CSEVariable,
            result_type: torch.dtype | None,
        ) -> None:
            """
            Generate a reduction and assign it to an existing variable.
            """
            if reduction_type == "dot" and result_type is None:
                self._native_matmul_dot_acc[result_var] = value
            # pyrefly: ignore [bad-assignment]
            value, _, shape = final_reduction(buffer, value, result_type)
            if reduction_type == "dot" and shape is not None:
                result_var.shape = tuple(shape)
            buffer.splice(f"{result_var} = {value}")

        def final_argreduce(
            buffer, result_var, value, index, result_kind="index", whole_tile=False
        ):
            helper = argreduce_helper(whole_tile)
            value = self.reduction_collapse_dims(buffer, value, value.dtype)
            index = self.reduction_collapse_dims(
                buffer,
                index,
                cast(torch.dtype, index.dtype)
                if isinstance(index, CSEVariable)
                else V.kernel.get_index_dtype_as_torch_dtype(),
            )
            if result_kind == "value_and_index":
                result_value, result_index = result_var
                buffer.splice(
                    f"""\
                    {result_value}, {result_index} = triton_helpers.{helper}({value}, {index}, {dim})
                    {result_value} = {self.reduction_resize(f"{result_value}")}
                    {result_index} = {self.reduction_resize(f"{result_index}")}
                    """
                )
            elif result_kind == "value":
                buffer.splice(
                    f"""\
                    {result_var}_val, {result_var}_idx = triton_helpers.{helper}({value}, {index}, {dim})
                    {result_var} = {self.reduction_resize(f"{result_var}_val")}
                    """
                )
            else:
                buffer.splice(
                    f"""\
                    {result_var}_val, {result_var}_idx = triton_helpers.{helper}({value}, {index}, {dim})
                    {result_var} = {self.reduction_resize(f"{result_var}_idx")}
                    """
                )

        def argreduce_result_kind():
            if reduction_type in arg_with_value_reduction_types:
                return "value_and_index"
            if reduction_type in arg_value_reduction_types:
                return "value"
            return "index"

        def argreduce_helper(whole_tile: bool) -> str:
            # The two-pass helper pays off over a whole row tile, not on the
            # tail of a loop, and only where the index alone is consumed. It is
            # CUDA-only and behind the scalar flag: the Triton CPU backend
            # returns a different index from it (test_2d_reductions_mixed_indexing).
            two_pass = (
                whole_tile
                and argreduce_result_kind() == "index"
                and config.triton.scalar_accumulators
                and torch.version.hip is None
                and V.graph.get_current_device_or_throw().type == "cuda"
            )
            suffix = "_with_first_index" if two_pass else "_with_index"
            return f"{root_op}{suffix}"

        cache_key = (
            src_dtype,
            reduction_type,
            value if logical_index is None else (value, logical_index),
        )
        if cache_key in self.cse.reduction_cache:
            return self.cse.reduction_cache[cache_key]

        acc_type = triton_acc_type(src_dtype)
        torch_acc_type = upcast_acc_dtype(src_dtype)
        index_dtype = (
            self.get_index_dtype_as_torch_dtype()
            if reduction_type in arg_reduction_types
            else None
        )
        result_shape = list(self.dense_size_list())
        for i in range(dim, dim + self.num_reduction_dims):
            result_shape[i] = "1"
        reduction_masks = OrderedSet(
            [tree.mask_name() for tree in self.range_trees if tree.is_reduction]
        )
        result_mask_vars = OrderedSet(
            var for var in masks if var not in reduction_masks
        )
        result_var: Any
        if reduction_type in arg_with_value_reduction_types:
            if index_dtype is None:
                raise AssertionError("index_dtype must be set for arg reductions")
            result_var = (
                self.cse.newvar(dtype=torch_acc_type, shape=tuple(result_shape)),
                self.cse.newvar(dtype=index_dtype, shape=tuple(result_shape)),
            )
            for var in result_var:
                var.mask_vars = result_mask_vars
        elif reduction_type in arg_index_reduction_types:
            if index_dtype is None:
                raise AssertionError("index_dtype must be set for arg reductions")
            result_var = self.cse.newvar(dtype=index_dtype, shape=tuple(result_shape))
            result_var.mask_vars = result_mask_vars
        else:
            result_var = self.cse.newvar(
                dtype=torch_acc_type, shape=tuple(result_shape)
            )
            result_var.mask_vars = result_mask_vars
        cond = " & ".join(masks)

        def where_cond(tval, fval):
            if not cond:
                return tval
            return TritonKernelOverrides.where(cond, tval, fval)

        if self.persistent_reduction:
            default = ir.Reduction.default_value(reduction_type, src_dtype)

            def update_constant_dtype(constant, src_dtype, dst_dtype):
                "update reduction constant mask value to match dst_dtype"

                # int is the only mask which may not fit within lower bitwidth,
                # because float uses inf/-inf
                if src_dtype.is_floating_point or src_dtype == torch.bool:
                    return constant

                if src_dtype == dst_dtype or constant == 0:
                    return constant

                if constant == torch.iinfo(src_dtype).max:
                    return torch.iinfo(dst_dtype).max
                elif constant == torch.iinfo(src_dtype).min:
                    return torch.iinfo(dst_dtype).min
                else:
                    return constant

            def _mask_value(value, default) -> CSEVariable:
                default = update_constant_dtype(default, src_dtype, value.dtype)
                default_str = self._map_tuple_or_scalar(constant_repr, default)

                return self.cse.generate(
                    self.compute,
                    where_cond(value, default_str),
                    dtype=value.dtype,
                    shape=value.shape,
                )

            masked_value: CSEVariable | Sequence[CSEVariable] | None
            if reduction_type == "online_softmax_reduce" and not isinstance(
                value, tuple
            ):
                # Don't generate mask value for online_softmax since we
                # will fallback below
                masked_value = None
            elif isinstance(value, tuple):
                masked_value = [_mask_value(v, d) for v, d in zip(value, default)]  # type: ignore[arg-type]
            elif reduction_type == "dot":
                # Here, we don't perform the masking.
                # Masking w/ where condition in native matmul is handled in ops.dot codegen.
                # Since tl.dot performs reduction within the triton block,
                # masking should happen before the tl.dot is called.
                masked_value = self.cse.generate(self.compute, value, dtype=value.dtype)
            else:
                masked_value = _mask_value(value, default)

            if reduction_type in arg_reduction_types:
                if not isinstance(masked_value, CSEVariable):
                    raise AssertionError(
                        f"expected CSEVariable, got {type(masked_value)}"
                    )
                if index_dtype is None:
                    raise AssertionError("expected index_dtype to be set")
                if logical_index:
                    accumulator_index = (
                        f"({str(logical_index)}).to({self.dtype_to_str(index_dtype)})"
                    )
                else:
                    accumulator_index = str(
                        self.cse.generate(
                            self.compute,
                            f"tl.broadcast_to({reduction_range_prefix}index, {masked_value}.shape)",
                            dtype=index_dtype,
                            shape=masked_value.shape,
                        )
                    )
                root_op = arg_root_ops[reduction_type]
                final_argreduce(
                    self.compute,
                    result_var,
                    masked_value,
                    accumulator_index,
                    argreduce_result_kind(),
                    whole_tile=True,
                )
            elif reduction_type == "welford_reduce":
                if self.cooperative_reduction:
                    # cooperative reductions require full welford for correctness
                    result_var = self.welford_reduce(
                        result_var, reduction_type, value, where_cond, acc_type, dtype
                    )
                else:
                    # For persistent reductions, don't bother with
                    # welford's algorithm since it uses more registers, and
                    # taking two reductions doesn't increase memory usage.
                    result_var = self.welford_reduce_fallback(dtype, value)
            elif reduction_type == "welford_combine":
                if not isinstance(masked_value, Sequence):
                    raise AssertionError(f"expected Sequence, got {type(masked_value)}")
                (mean, m2, weight) = masked_value
                result_var = tuple(
                    self.cse.generate(self.compute, value, dtype=dtype, shape=shape)
                    for value, shape in self._welford(
                        self.compute, mean, m2, weight, dim, dtype
                    )
                )
            elif reduction_type == "online_softmax_reduce":
                if isinstance(value, tuple):
                    if not isinstance(masked_value, Sequence):
                        raise AssertionError(
                            f"expected masked_value to be a Sequence, got "
                            f"{type(masked_value)}"
                        )
                    result_sum = self.cse.newvar(
                        dtype=dtype, shape=cast(CSEVariable, result_var).shape
                    )
                    result_var = self.online_softmax_reduce_final_reduction(
                        self.compute,
                        result_var,
                        result_sum,
                        masked_value[0],
                        masked_value[1],
                        dim,
                        dtype,
                    )
                elif self.cooperative_reduction:
                    saved_cse = self.cse
                    self.cse = self.cse.scoped_copy()
                    try:
                        result_var = self.prepare_softmax_twopass_fallback(dtype, value)
                    finally:
                        self.cse = saved_cse
                else:
                    # All data is loaded to register anyway, no need to do
                    # online softmax
                    result_var = self.prepare_softmax_twopass_fallback(dtype, value)
            else:
                if not isinstance(masked_value, CSEVariable):
                    raise AssertionError(
                        f"expected CSEVariable, got {type(masked_value)}"
                    )
                _result, _dtype, _shape = final_reduction(
                    self.compute, masked_value, masked_value.dtype
                )
                if (
                    strict_reduction
                    and not self.features.has_strict_multirow_reduction()
                ):
                    zero = constant_repr(cast(Any, default))
                    _result = f"{zero} {strict_op} ({_result})"
                result_var = self.cse.generate(
                    self.compute, _result, dtype=_dtype, shape=_shape
                )
                if reduction_type == "dot" and dot_raw_value is not None:
                    self._native_matmul_dot_acc[result_var] = dot_raw_value
        else:
            result_prefix = (
                cast(Any, result_var)[0]
                if reduction_type in arg_with_value_reduction_types
                else result_var
            )
            accumulator = self.cse.namedvar(
                f"_{result_prefix}",
                dtype=torch_acc_type,
                shape=tuple(self.dense_size_list()),
            )
            default = ir.Reduction.default_accumulator(reduction_type, src_dtype)
            default = self._map_tuple_or_scalar(constant_repr, default)
            scalar_loop = (
                reduction_type in PLAIN_REDUCTION_TYPES and self.use_scalar_accumulators
            )
            scalar_argreduce = (
                reduction_type in arg_reduction_types and self.use_scalar_accumulators
            )
            scalar_online_softmax = (
                reduction_type == "online_softmax_reduce"
                and self.use_scalar_online_softmax(value)
            )
            if scalar_loop or scalar_argreduce or scalar_online_softmax:
                self.autotune_hints.add(AutotuneHint.SCALAR_ACCUMULATORS)
            scalar_size_str = f"[{', '.join(self.dense_size_list()[:dim])}]"
            if not isinstance(default, tuple):
                if reduction_type == "dot":
                    dense_sizes = self.dense_size_list()
                    if len(dense_sizes) < 3:
                        raise AssertionError(
                            f"expected at least 3 dense sizes, got {len(dense_sizes)}"
                        )
                    xy_sizes_only = [
                        size for size in dense_sizes if "X" in size or "Y" in size
                    ]
                    accumulator.shape = tuple(xy_sizes_only)
                    dense_size_str = f"[{', '.join(xy_sizes_only)}]"
                    self.body.writeline(
                        f"{accumulator} = tl.full({dense_size_str}, {default}, {acc_type})"
                    )
                elif strict_reduction_loop or scalar_loop:
                    accumulator.shape = tuple(result_shape)
                    result_size_str = f"[{', '.join(result_shape)}]"
                    self.body.writeline(
                        f"{accumulator} = tl.full({result_size_str}, {default}, {acc_type})"
                    )
                elif scalar_argreduce:
                    accumulator.shape = tuple(self.dense_size_list()[:dim])
                    self.body.writeline(
                        f"{accumulator} = tl.full({scalar_size_str}, {default}, {acc_type})"
                    )
                else:
                    self.body.writeline(
                        f"{accumulator} = tl.full({self.dense_size_str()}, {default}, {acc_type})"
                    )

            if reduction_type in arg_reduction_types:
                accumulator_index = f"_{result_prefix}_index"
                if index_dtype is None:
                    raise AssertionError("index_dtype must be set for arg reductions")
                index_max = torch.iinfo(index_dtype).max
                index_type = self.dtype_to_str(index_dtype)
                acc_size_str = (
                    scalar_size_str if scalar_argreduce else self.dense_size_str()
                )
                self.body.writeline(
                    f"{accumulator_index} = tl.full({acc_size_str}, {index_max}, {index_type})"
                )
                root_op = arg_root_ops[reduction_type]
                # Use logical_index if it was unpacked, otherwise fall back to physical index
                index_var = (
                    f"({str(logical_index)}).to({index_type})"
                    if logical_index is not None
                    else f"{reduction_range_prefix}index"
                )
                if scalar_argreduce:
                    helper = argreduce_helper(True)
                    block_index = f"tl.broadcast_to({where_cond(index_var, index_max)}, {self.dense_size_str()})"
                    self.compute.splice(
                        f"""\
                    {accumulator}_block, {accumulator_index}_block = triton_helpers.{helper}(
                        {where_cond(value, default)}, {block_index}, {dim}
                    )
                    {accumulator}, {accumulator_index} = triton_helpers.{root_op}imum_with_index(
                        {accumulator}, {accumulator_index}, {accumulator}_block, {accumulator_index}_block
                    )
                    """
                    )
                    result_kind = argreduce_result_kind()
                    if result_kind == "value_and_index":
                        result_value, result_index = cast(tuple[Any, Any], result_var)
                        self.post_loop_combine.writeline(
                            f"{result_value} = {self.reduction_resize(accumulator)}"
                        )
                        self.post_loop_combine.writeline(
                            f"{result_index} = {self.reduction_resize(accumulator_index)}"
                        )
                    else:
                        source = (
                            accumulator if result_kind == "value" else accumulator_index
                        )
                        self.post_loop_combine.writeline(
                            f"{result_var} = {self.reduction_resize(source)}"
                        )
                else:
                    self.compute.splice(
                        f"""\
                    {accumulator}_next, {accumulator_index}_next = triton_helpers.{root_op}imum_with_index(
                        {accumulator}, {accumulator_index}, {value}, {index_var}
                    )
                    {accumulator} = {where_cond(f"{accumulator}_next", accumulator)}
                    {accumulator_index} = {where_cond(f"{accumulator_index}_next", accumulator_index)}
                    """
                    )
                    final_argreduce(
                        self.post_loop_combine,
                        result_var,
                        accumulator,
                        accumulator_index,
                        argreduce_result_kind(),
                    )
            elif is_welford_reduction(reduction_type):
                result_var = self.welford_reduce(
                    result_var, reduction_type, value, where_cond, acc_type, dtype
                )
            elif scalar_online_softmax:
                # Per-row accumulators: each block is reduced along the
                # reduction dim before it is folded into the running state.
                accumulator_max = f"_{result_var}_max"
                accumulator_sum = f"_{result_var}_sum"
                self.body.writeline(
                    f"{accumulator_max} = tl.full({scalar_size_str}, float('-inf'), {acc_type})"
                )
                self.body.writeline(
                    f"{accumulator_sum} = tl.full({scalar_size_str}, 0.0, {acc_type})"
                )
                self.compute.splice(
                    f"""
                    {accumulator_max}, {accumulator_sum} = triton_helpers.online_softmax_reduce_scalar_combine(
                        {accumulator_max}, {accumulator_sum}, {value}, {cond or True}, {dim},
                        {config.use_fast_math}, {config.strict_signed_zero}
                    )
                    """
                )
                result_max = cast(CSEVariable, result_var)
                result_sum = self.cse.newvar(dtype=dtype, shape=result_max.shape)
                self.post_loop_combine.splice(
                    f"""
                    {result_max} = {self.reduction_resize(accumulator_max)}
                    {result_sum} = {self.reduction_resize(accumulator_sum)}
                    """
                )
                result_var = result_max, result_sum
            elif reduction_type == "online_softmax_reduce":
                accumulator_max = f"_{result_var}_max"
                accumulator_sum = f"_{result_var}_sum"

                # setup accumulator
                self.body.writeline(
                    f"{accumulator_max} = tl.full({self.dense_size_str()}, float('-inf'), {acc_type})"
                )
                self.body.writeline(
                    f"{accumulator_sum} = tl.zeros({self.dense_size_str()}, {acc_type})"
                )

                # combine
                # Note, we pass config.use_fast_math to the JITFunction
                # since a triton kernel can not access a config.
                if isinstance(value, tuple):
                    value_max, value_sum = value
                    self.compute.splice(
                        f"""
                        {accumulator_max}_next, {accumulator_sum}_next = triton_helpers.online_softmax_combine_with_sum(
                            {accumulator_max}, {accumulator_sum}, {value_max}, {value_sum},
                            {config.use_fast_math}, {config.strict_signed_zero}
                        )
                        """
                    )
                else:
                    self.compute.splice(
                        f"""
                        {accumulator_max}_next, {accumulator_sum}_next = triton_helpers.online_softmax_combine(
                            {accumulator_max}, {accumulator_sum}, {value},
                            {config.use_fast_math}, {config.strict_signed_zero}
                        )
                        """
                    )

                # mask
                self.compute.splice(
                    f"""
                    {accumulator_max} = {where_cond(f"{accumulator_max}_next", accumulator_max)}
                    {accumulator_sum} = {where_cond(f"{accumulator_sum}_next", accumulator_sum)}
                    """
                )

                # reduce. Similar to the final reduction for coopereative
                # reduction
                result_max = result_var
                result_sum = self.cse.newvar(
                    dtype=dtype, shape=cast(Any, result_max).shape
                )

                result_var = self.online_softmax_reduce_final_reduction(
                    self.post_loop_combine,
                    result_max,
                    result_sum,
                    accumulator_max,
                    accumulator_sum,
                    dim,
                    dtype,
                )
            elif strict_reduction_loop or scalar_loop:
                combine_fn = ir.get_reduction_combine_fn(reduction_type, src_dtype)
                masked = self.cse.generate(
                    self.compute,
                    where_cond(value, cast(str, default)),
                    dtype=value.dtype,
                    shape=value.shape,
                )
                chunk_expr, chunk_dtype, chunk_shape = final_reduction(
                    self.compute, masked, None
                )
                # tl.sum widens sub-32-bit ints; keep the loop-carried type.
                chunk = self.cse.generate(
                    self.compute,
                    f"({chunk_expr}).to({acc_type})",
                    dtype=chunk_dtype,
                    shape=chunk_shape,
                )
                self.compute.writeline(
                    f"{accumulator} = {combine_fn(accumulator, chunk)}"
                )
                self.post_loop_combine.writeline(f"{result_var} = {accumulator}")
            else:
                combine_fn = ir.get_reduction_combine_fn(reduction_type, src_dtype)
                updated = combine_fn(accumulator, value)
                if reduction_type == "dot":
                    self.compute.writeline(f"{accumulator} = {updated}")
                else:
                    self.compute.writeline(
                        f"{accumulator} = {where_cond(updated, accumulator)}"
                    )

                if src_dtype == torch.bool:
                    # This is only really used for aten.any. It changes the
                    # final reduction of a non-persistent reduction from
                    #     tmp5 = triton_helpers.max(_tmp5, 1)[:, None]
                    # to
                    #     tmp5 = triton_helpers.max(_tmp5.to(tl.int8), 1)[:, None].to(tl.int1)
                    # which is needed because tl.reduce doesn't support tl.int1
                    accumulator = self.cse.generate(
                        self.post_loop_combine,
                        f"{accumulator}.to(tl.int8)",
                        dtype=torch.int8,
                        shape=accumulator.shape,
                    )

                # Cast the int8 result back to tl.int1, otherwise result_var is
                # tracked as torch.bool but holds int8 (e.g. `~` yields -2, not 0)
                final_reduction_define(
                    self.post_loop_combine,
                    cast(CSEVariable, result_var),
                    accumulator,
                    torch.bool if src_dtype == torch.bool else None,
                )

        if self.cooperative_reduction:
            default = ir.Reduction.default_accumulator(reduction_type, src_dtype)
            exit_stack = contextlib.ExitStack()
            for buf in (self.post_loop_combine, self.post_loop_store):
                # only do cooperative reduction combines if we have more than one thread block
                buf.writeline("if HAS_RSPLIT:")
                exit_stack.enter_context(buf.indent())

            if reduction_type in arg_reduction_types:
                if reduction_type in arg_with_value_reduction_types:
                    result_value, result_index = cast(
                        tuple[CSEVariable, CSEVariable], result_var
                    )
                    result_prefix = result_value
                    block_value = str(result_value)
                    block_index = str(result_index)
                elif reduction_type in arg_value_reduction_types:
                    result_prefix = cast(CSEVariable, result_var)
                    block_value = str(result_var)
                    block_index = self.reduction_resize(f"{result_var}_idx")
                else:
                    result_prefix = cast(CSEVariable, result_var)
                    block_value = self.reduction_resize(f"{result_var}_val")
                    block_index = self.reduction_resize(f"{result_var}_idx")
                block_value_name = f"{result_prefix}_bval"
                self.post_loop_combine.writeline(f"{block_value_name} = {block_value}")
                peer_val = self.codegen_cooperative_reduction_peer_combine(
                    block_value_name, src_dtype, default
                )
                index_dtype = self.get_index_dtype_as_torch_dtype()
                peer_idx_input = f"{result_prefix}_bidx"
                self.post_loop_combine.writeline(f"{peer_idx_input} = {block_index}")
                peer_idx = self.codegen_cooperative_reduction_peer_combine(
                    peer_idx_input, index_dtype, torch.iinfo(index_dtype).max
                )
                final_argreduce(
                    self.post_loop_store,
                    result_var,
                    peer_val,
                    peer_idx,
                    argreduce_result_kind(),
                )
            elif is_welford_reduction(reduction_type):
                if reduction_type != "welford_reduce":
                    raise AssertionError(
                        f"expected reduction_type 'welford_reduce', got {reduction_type!r}"
                    )
                result_mean, result_m2, result_weight = cast(
                    tuple[CSEVariable, CSEVariable, CSEVariable], result_var
                )
                peer_mean = self.codegen_cooperative_reduction_peer_combine(
                    result_mean,
                    upcast_acc_dtype(src_dtype),
                    default[0],  # type: ignore[index]
                )
                peer_m2 = self.codegen_cooperative_reduction_peer_combine(
                    result_m2,
                    upcast_acc_dtype(src_dtype),
                    default[1],  # type: ignore[index]
                )
                peer_weight = self.codegen_cooperative_reduction_peer_combine(
                    result_weight,
                    upcast_acc_dtype(src_dtype),
                    default[2],  # type: ignore[index]
                )
                self.welford_reduce_final_reduction(
                    self.post_loop_store,
                    result_mean,
                    result_m2,
                    result_weight,
                    peer_mean,
                    peer_m2,
                    peer_weight,
                    dim,
                    dtype,
                )
            elif reduction_type == "online_softmax_reduce":
                result_max, result_sum = cast(
                    tuple[CSEVariable, CSEVariable], result_var
                )
                if not isinstance(default, Sequence):
                    raise AssertionError(
                        f"expected Sequence default, got {type(default)}"
                    )
                peer_max = self.codegen_cooperative_reduction_peer_combine(
                    result_max, upcast_acc_dtype(src_dtype), default[0]
                )
                peer_sum = self.codegen_cooperative_reduction_peer_combine(
                    result_sum, upcast_acc_dtype(src_dtype), default[1]
                )
                self.online_softmax_reduce_final_reduction(
                    self.post_loop_store,
                    result_max,
                    result_sum,
                    peer_max,
                    peer_sum,
                    dim,
                    dtype,
                )
            else:
                peers = self.codegen_cooperative_reduction_peer_combine(
                    cast(CSEVariable, result_var), upcast_acc_dtype(src_dtype), default
                )
                final_reduction_define(
                    self.post_loop_store, cast(CSEVariable, result_var), peers, None
                )
            exit_stack.close()

        self.cse.reduction_cache[cache_key] = cast(Any, result_var)

        result_tuple = result_var if isinstance(result_var, tuple) else (result_var,)
        self.outside_loop_vars.update(result_tuple)
        if not all(isinstance(x, TritonCSEVariable) for x in result_tuple):
            raise AssertionError("all result_tuple entries must be TritonCSEVariable")

        # If BF16/F16 upcasting was done, ensure value outputs are downcast to
        # the expected dtype. Index-only arg reductions must remain integers.
        if do_upcast:
            for i, result in enumerate(result_tuple):
                if reduction_type in arg_index_reduction_types or (
                    reduction_type in arg_with_value_reduction_types and i > 0
                ):
                    continue
                target_dtype = (
                    original_src_dtype
                    if reduction_type
                    in (arg_value_reduction_types + arg_with_value_reduction_types)
                    else original_dtype
                )
                compute_dtype = upcast_compute_type(target_dtype)
                if result.dtype != compute_dtype:
                    self.post_loop_combine.writeline(
                        f"{result} = {result}.to({triton_type(compute_dtype)})"
                    )
                    result.dtype = compute_dtype

        return result_var

    def _online_softmax_reduce(
        self, buffer, accumulator_max, accumulator_sum, dim, dtype: torch.dtype
    ):
        accumulator_max = self.reduction_collapse_dims(buffer, accumulator_max, dtype)
        accumulator_sum = self.reduction_collapse_dims(buffer, accumulator_sum, dtype)
        result_max, result_sum = [str(self.cse.newvar(dtype=dtype)) for _ in range(2)]
        buffer.splice(
            f"""
            {result_max}, {result_sum} = triton_helpers.online_softmax_reduce(
                {accumulator_max}, {accumulator_sum}, {dim},
                {config.use_fast_math}, {config.strict_signed_zero})
            {result_max} = {self.reduction_resize(f"{result_max}")}
            {result_sum} = {self.reduction_resize(f"{result_sum}")}
            """
        )

        return result_max, result_sum

    def _welford(self, buffer, mean, m2, weight, dim, dtype: torch.dtype):
        """
        Helper to codegen triton_helpers.welford.
        """
        mean, m2, weight = (
            self.reduction_collapse_dims(buffer, value, dtype)
            for value in (mean, m2, weight)
        )
        welford = f"triton_helpers.welford({mean}, {m2}, {weight}, {dim})"

        def reduced_shape(shape):
            return tuple(shape[0:dim] + shape[dim + 1 :])

        welford_results = [
            self.cse.newvar(dtype=dtype, shape=reduced_shape(value.shape))
            for value in (mean, m2, weight)
        ]
        buffer.writeline(f"{', '.join([str(r) for r in welford_results])} = {welford}")

        return tuple(
            self.reduction_resize_and_shape(value, value.shape)
            for value in welford_results
        )

    def welford_reduce(
        self, result_var, reduction_type, value, where_cond, acc_type, dtype
    ):
        """Helper to codegen a welford reduction"""
        dim = self.triton_tensor_ndim() - self.num_reduction_dims

        accumulator = TritonCSEVariable(
            f"{result_var}_mean",
            shape=tuple(self.dense_size_list()),
            dtype=acc_type,
            bounds=ValueRanges.unknown(),
        )
        accumulator_m2 = TritonCSEVariable(
            f"{result_var}_m2",
            shape=tuple(self.dense_size_list()),
            dtype=acc_type,
            bounds=ValueRanges.unknown(),
        )
        accumulator_weight = TritonCSEVariable(
            f"{result_var}_weight",
            shape=tuple(self.dense_size_list()),
            dtype=acc_type,
            bounds=ValueRanges.unknown(),
        )
        self.body.writeline(
            f"{accumulator} = tl.zeros({self.dense_size_str()}, {acc_type})"
        )
        self.body.writeline(
            f"{accumulator_m2} = tl.zeros({self.dense_size_str()}, {acc_type})"
        )
        self.body.writeline(
            f"{accumulator_weight} = tl.zeros({self.dense_size_str()}, {acc_type})"
        )
        if reduction_type == "welford_combine":
            mean, m2, weight = value
            self.compute.splice(
                f"""\
                {accumulator}_next, {accumulator_m2}_next, {accumulator_weight}_next = triton_helpers.welford_combine(
                    {accumulator}, {accumulator_m2}, {accumulator_weight},
                    {mean}, {m2}, {weight}
                )
                """
            )
        else:
            if reduction_type != "welford_reduce":
                raise AssertionError(
                    f"expected reduction_type 'welford_reduce', got {reduction_type!r}"
                )
            self.compute.splice(
                f"""\
                {accumulator}_next, {accumulator_m2}_next, {accumulator_weight}_next = triton_helpers.welford_reduce(
                    {value}, {accumulator}, {accumulator_m2}, {accumulator_weight}, roffset == 0
                )
                """
            )
        self.compute.splice(
            f"""\
            {accumulator} = {where_cond(f"{accumulator}_next", accumulator)}
            {accumulator_m2} = {where_cond(f"{accumulator_m2}_next", accumulator_m2)}
            {accumulator_weight} = {where_cond(f"{accumulator_weight}_next", accumulator_weight)}
            """
        )
        result_mean = result_var
        return self.welford_reduce_final_reduction(
            self.post_loop_combine,
            result_mean,
            None,
            None,
            accumulator,
            accumulator_m2,
            accumulator_weight,
            dim,
            dtype,
        )

    def welford_reduce_final_reduction(
        self,
        buffer,
        result_mean,
        result_m2,
        result_weight,
        mean,
        m2,
        weight,
        dim,
        dtype,
    ):
        """Helper to codegen call to triton_helpers.welford"""
        values = list(self._welford(buffer, mean, m2, weight, dim, dtype))

        result_exprs = [result_mean, result_m2, result_weight]
        for i, (result_expr, (value, shape)) in enumerate(zip(result_exprs, values)):
            if result_expr is None:
                result_expr = self.cse.newvar(dtype=dtype, shape=shape)
                result_exprs[i] = result_expr
            buffer.splice(f"{result_expr} = {value}")

        return tuple(result_exprs)

    def online_softmax_reduce_final_reduction(
        self, buffer, result_max, result_sum, peer_max, peer_sum, dim, dtype
    ):
        accumulator_max = self.reduction_collapse_dims(buffer, peer_max, dtype)
        accumulator_sum = self.reduction_collapse_dims(buffer, peer_sum, dtype)
        buffer.splice(
            f"""
            {result_max}, {result_sum} = triton_helpers.online_softmax_reduce(
                {accumulator_max}, {accumulator_sum}, {dim},
                {config.use_fast_math}, {config.strict_signed_zero})
            {result_max} = {self.reduction_resize(f"{result_max}")}
            {result_sum} = {self.reduction_resize(f"{result_sum}")}
            """
        )
        return result_max, result_sum

    def max_rsplit(self):
        if self.fixed_config:
            return self.fixed_config["RSPLIT"]
        return TRITON_MAX_RSPLIT

    def codegen_cooperative_reduction_peer_combine(
        self, result_var, dtype, default_val
    ) -> CSEVariable:
        """
        Generate code to save a [XBLOCK, RSPLIT] temporary workspace, where each thread block writes a different
        column.  After the barrier, every thread block loads the completed value so that it can compute the final
        value independently.
        """
        xnumel = self.numels["x"]
        mask = "xindex < xnumel" if not self._has_constant_xmask() else None

        nbytes = xnumel * dtype.itemsize * self.max_rsplit()
        ws_name, ws_offset = self.cooperative_reduction_workspace_cache.allocate(nbytes)

        self.post_loop_combine.splice(
            f"""
                {result_var}_ws = ({ws_name} + {self.index_to_str(ws_offset)}).to(tl.pointer_type({triton_type(dtype)}))
                tl.store({result_var}_ws + (xindex * RSPLIT + rsplit_id), {result_var}, {mask})
            """,
            strip=True,
        )
        peers = self.create_cse_var(
            f"{result_var}_peers",
            shape=["XBLOCK", "RSPLIT"],
            dtype=dtype,
            bounds=ValueRanges.unknown(),
        )
        self.post_loop_store.writeline(
            f"{peers} = tl.load({result_var}_ws + (xindex * RSPLIT + rsplit_arange), "
            f"rsplit_mask, eviction_policy='evict_first', other=triton_helpers.if_mask(rsplit_mask, {constant_repr(default_val)}))"
        )
        return peers

    def store_reduction(
        self,
        name: str,
        index: sympy.Expr,
        value: CSEVariable,
    ):
        """Store a reduction result to buffer ``name`` at ``index``."""
        if not self.inside_reduction:
            raise AssertionError("expected inside_reduction")
        self.inside_reduction = False
        dtype = V.graph.get_dtype(name)
        var = self.args.output(name)
        indexing = self.indexing(
            index,
            block_ptr=True,
            tma_compatibility_checker=self.tma_compatibility_checker_cls(
                kernel=self,
                dtype=dtype,
                for_store=True,
                force=False,
                buffer_name=name,
                arg_name=var,
            ),
        )
        self.inside_reduction = True

        exit_stack = contextlib.ExitStack()
        if self.cooperative_reduction:
            exit_stack.enter_context(
                self.guard_cooperative_store(name, self.post_loop_store)
            )

        self._handle_pdl_before_access(self.post_loop_store, name)

        if isinstance(indexing, (BlockPtrOptions, TensorDescriptorOptions)):
            block_descriptor, other = self.codegen_block_ptr(name, var, indexing)
            self.post_loop_store.writeline(
                DeferredLine(
                    name,
                    self.codegen_block_ptr_store_line(
                        name,
                        indexing,
                        block_descriptor,
                        value,
                        other,
                    ),
                )
            )
        else:
            if not isinstance(indexing, IndexingOptions):
                raise AssertionError(f"expected IndexingOptions, got {type(indexing)}")

            store_value: str | CSEVariable = value
            if (
                isinstance(value, CSEVariable)
                and value.shape is not None
                and len(value.shape) == 2
                and self.triton_tensor_ndim() == 3
            ):
                store_value = f"{value}[:, :, None]"
            indexing_str = indexing.index_str
            if (
                is_sympy_integer_like(index)
                and value.shape is not None
                and not all(str(x) == "1" for x in value.shape)
            ):
                bcast_dims = (
                    (*value.shape, 1)
                    if len(value.shape) == 2 and self.triton_tensor_ndim() == 3
                    else value.shape
                )
                value_shape = ", ".join(map(str, bcast_dims))
                indexing_str += f".broadcast_to({value_shape})"

            self.post_loop_store.writeline(
                DeferredLine(
                    name,
                    f"tl.store({var} + ({indexing_str}), {store_value}, {indexing.mask_str})",
                )
            )

        exit_stack.close()

    def emit_reshape(
        self,
        value: CSEVariable,
        shape: Sequence[sympy.Expr | int | str],
        dtype: torch.dtype,
    ) -> CSEVariable:
        """Emit a tl.reshape into a new tile shape, returning a CSE var."""
        return self.cse.generate(
            self.compute,
            self._reshape_expr(value, shape),
            dtype=dtype,
            shape=shape,
        )

    def emit_reduce(
        self,
        value: CSEVariable,
        reduction_type: str,
        axis: int,
        dtype: torch.dtype,
        shape: Sequence[Any],
    ) -> CSEVariable:
        """Emit a Triton reduction primitive along `axis`, returning a CSE var."""
        reduce_fn = get_triton_reduction_function(reduction_type)
        return self.cse.generate(
            self.compute,
            f"{reduce_fn}({value}, {axis})",
            dtype=dtype,
            shape=shape,
        )

    def _bitcast_reshape_expr(
        self,
        value: CSEVariable,
        shape: Sequence[sympy.Expr | int | str],
        dtype: torch.dtype,
    ) -> str:
        value_expr = str(value)
        if dtype in TRITON_FLOAT8_DTYPES:
            value_expr = f"{value_expr}.to(tl.uint8, bitcast=True)"
        return self._reshape_expr(value, shape, value_expr=value_expr)

    def _emit_recursive_split(
        self,
        expr: str,
        names: Sequence[str],
        shape: Sequence[sympy.Expr | int | str],
        dtype: torch.dtype,
    ) -> None:
        """Split a trailing axis into a power-of-two number of lanes."""
        factor = len(names)
        if factor <= 1 or factor & (factor - 1) != 0:
            raise AssertionError(f"split factor must be a power of two: {factor}")
        is_float8 = dtype in TRITON_FLOAT8_DTYPES
        if factor == 2:
            if not is_float8:
                self.compute.writeline(f"{', '.join(names)} = tl.split({expr})")
                return
            raw_parts = tuple(
                self.cse.newvar(dtype=torch.uint8, shape=shape[:-1]) for _ in names
            )
            self.compute.writeline(
                f"{', '.join(map(str, raw_parts))} = tl.split({expr})"
            )
            for raw_part, name in zip(raw_parts, names):
                self.compute.writeline(
                    f"{name} = {raw_part}.to({triton_type(dtype)}, bitcast=True)"
                )
            return
        half = factor // 2
        # Contiguous halves help looped kernels but regress persistent kernels.
        contiguous = not self.persistent_reduction
        split_axes = (2, half) if contiguous else (half, 2)
        expr = f"tl.reshape({expr}, {triton_shape_str((*shape[:-1], *split_axes))})"
        if contiguous:
            perm = (*range(len(shape) - 1), len(shape), len(shape) - 1)
            expr = f"tl.permute({expr}, {perm})"
        part_shape = (*shape[:-1], half)
        split_dtype = torch.uint8 if is_float8 else dtype
        left = self.cse.newvar(dtype=split_dtype, shape=part_shape)
        right = self.cse.newvar(dtype=split_dtype, shape=part_shape)
        self.compute.writeline(f"{left}, {right} = tl.split({expr})")
        left_names = names[:half] if contiguous else names[0::2]
        right_names = names[half:] if contiguous else names[1::2]
        self._emit_recursive_split(str(left), left_names, part_shape, dtype)
        self._emit_recursive_split(str(right), right_names, part_shape, dtype)

    def emit_split_via_reshape(
        self,
        value: CSEVariable,
        reshape_shape: Sequence[sympy.Expr | int | str],
        part_names: Sequence[str],
    ) -> None:
        """Reshape ``value`` to expose the trailing lane axis, then split it."""
        dtype = value.dtype
        if dtype is None:
            raise AssertionError("split value must have a known dtype")
        expr = self._bitcast_reshape_expr(value, reshape_shape, dtype)
        factor = len(part_names)
        if (
            factor > 2
            and factor & (factor - 1) == 0
            and dtype in (torch.int16, torch.uint16, torch.float16, torch.bfloat16)
        ):
            # Move pairs in 32-bit words to avoid repeated 16-bit layout conversions.
            half = factor // 2
            pair_shape = (*reshape_shape[:-1], half)
            low, high = (
                self.cse.newvar(dtype=torch.uint16, shape=pair_shape) for _ in range(2)
            )
            shape = triton_shape_str((*pair_shape, 2))
            self.compute.writeline(
                f"{low}, {high} = tl.split(tl.reshape({expr}.to(tl.uint16, bitcast=True), {shape}))"
            )
            packed = self.cse.newvar(dtype=torch.uint32, shape=pair_shape)
            self.compute.writeline(
                f"{packed} = {low}.to(tl.uint32) | ({high}.to(tl.uint32) << 16)"
            )
            parts = tuple(
                self.cse.newvar(dtype=torch.uint32, shape=reshape_shape[:-1])
                for _ in range(half)
            )
            self._emit_recursive_split(
                str(packed), tuple(map(str, parts)), pair_shape, torch.uint32
            )
            for part, low_name, high_name in zip(
                parts, part_names[::2], part_names[1::2]
            ):
                self.compute.writeline(
                    f"{low_name} = {part}.to(tl.uint16).to({triton_type(dtype)}, bitcast=True)"
                )
                self.compute.writeline(
                    f"{high_name} = ({part} >> 16).to(tl.uint16).to({triton_type(dtype)}, bitcast=True)"
                )
            return
        self._emit_recursive_split(expr, part_names, reshape_shape, dtype)

    def emit_broadcast_via_reshape(
        self,
        value: CSEVariable,
        pre_broadcast_shape: Sequence[sympy.Expr | int | str],
        broadcast_shape: Sequence[sympy.Expr | int | str],
        final_shape: Sequence[sympy.Expr | int | str],
        dtype: torch.dtype,
        out_shape: Sequence[Any],
    ) -> CSEVariable:
        """reshape(broadcast_to(reshape(value, pre_broadcast), broadcast), final).

        Used for nested-reduction broadcasts that lift a reduced-resolution
        value (one element per group) to full or half resolution.
        """
        reshaped = self._bitcast_reshape_expr(value, pre_broadcast_shape, dtype)
        broadcasted = (
            f"tl.broadcast_to({reshaped}, {triton_shape_str(broadcast_shape)})"
        )
        line = triton_reshape(broadcasted, list(broadcast_shape), list(final_shape))
        if dtype in TRITON_FLOAT8_DTYPES:
            line = f"{line}.to({triton_type(dtype)}, bitcast=True)"
        return self.cse.generate(
            self.compute,
            line,
            dtype=dtype,
            shape=out_shape,
        )

    @staticmethod
    def _reshape_expr(
        value: CSEVariable,
        shape: Sequence[sympy.Expr | int | str],
        *,
        value_expr: str | None = None,
    ) -> str:
        if value_expr is None:
            value_expr = str(value)
        old_shape = getattr(value, "shape", None)
        if old_shape is None:
            return f"tl.reshape({value_expr}, {triton_shape_str(shape)})"
        return triton_reshape(value_expr, list(old_shape), list(shape))

    def _lift_helper(
        self, fn, values: tuple[CSEVariable, ...], dtypes: tuple[torch.dtype, ...]
    ) -> str:
        # Lift IR function for scan operations into a triton function
        # in the global namespace
        helper = IndentedBuffer()
        helper.writeline("@triton.jit")
        cse = CSE()

        args = [
            tuple(
                cse.namedvar(f"arg{i}_{n}", dtype=dtype, shape=value.shape)
                for n, (value, dtype) in enumerate(zip(values, dtypes))
            )
            for i in range(2)
        ]
        signature = ", ".join(str(x) for x in itertools.chain.from_iterable(args))
        helper.writeline(f"def {{name}}({signature}):")

        overrides = TritonOverrides()

        # Build a name that changes depending on fn to workaround a triton bug
        # where the combine_fn to reduce and scan is not hashed, and so different
        # scan ops may collide in the triton cache.
        # This is fixed with the latest triton pin, but not the triton-rocm pin.
        helper_name = "_triton_helper_fn"

        from torch._inductor.dtype_propagation import DtypePropagationOpsHandler
        from torch._inductor.shape_propagation import ShapePropagationOpsHandler

        shape_handler = ShapePropagationOpsHandler()
        dtype_handler = DtypePropagationOpsHandler()

        class CSEProxy(DefaultHandler):
            def _default(
                self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]
            ) -> Any:
                nonlocal helper_name
                helper_name += f"_{name}"

                output_dtype = getattr(
                    dtype_handler,
                    name,
                )(*args, **kwargs)

                output_shape = getattr(
                    shape_handler,
                    name,
                )(*args, **kwargs)

                return cse.generate(
                    helper,
                    getattr(overrides, name)(*args, **kwargs),
                    dtype=output_dtype,
                    shape=output_shape,
                )

        with helper.indent(), V.set_ops_handler(CSEProxy()):
            outputs = fn(*args)
            outputs = ", ".join(str(output) for output in outputs)
            helper.writeline(f"return {outputs}")

        return self.helper_functions.add(helper.getvalue(), base_name=helper_name)

    def scan(
        self,
        dtypes: tuple[torch.dtype, ...],
        combine_fn: Callable[
            [tuple[CSEVariable, ...], tuple[CSEVariable, ...]], tuple[CSEVariable, ...]
        ],
        values: tuple[CSEVariable, ...],
    ) -> tuple[CSEVariable, ...]:
        """
        Perform an associative scan on 'values'.
        """
        if not self.inside_reduction:
            raise AssertionError("expected inside_reduction")
        if self.cooperative_reduction:
            raise AssertionError("TODO")
        masks = OrderedSet(tree.mask_name() for tree in self.range_trees)
        self.filter_masks(masks)
        masks = sorted(masks)
        if self._load_mask:
            raise AssertionError("ops.scan not supported inside ops.masked")

        broadcasted_values = []
        accumulators = []

        # Mirrors the promotion in `reduction()`. A scan accumulates across the
        # whole scanned axis, so a narrow float rounds at every partial result,
        # exactly the error `reduction()` avoids by widening. Unlike that one,
        # `upcast_compute_type` is gated on `codegen_upcast_to_fp32`, so on a
        # backend that turns the flag off the combine stays at the input width.
        do_upcast = any(low_precision_fp(dtype) for dtype in dtypes)
        original_dtypes = dtypes
        dtypes = tuple(
            torch.float32 if low_precision_fp(dtype) else upcast_compute_type(dtype)
            for dtype in dtypes
        )
        cse_compute = functools.partial(self.cse.generate, self.compute)
        combine_helper_fn = self._lift_helper(combine_fn, values, dtypes)
        dim = self.triton_tensor_ndim() - self.num_reduction_dims

        for value, dtype in zip(values, dtypes):
            value_dtype = self.cse.generate(
                self.compute,
                f"{value}.to({triton_compute_type(dtype)})",
                dtype=dtype,
                shape=value.shape,
            )
            value = self.cse.generate(
                self.compute,
                f"tl.broadcast_to({value_dtype}, {self.dense_size_str()})",
                dtype=dtype,
                shape=tuple(self.dense_size_list()),
            )
            broadcasted_values.append(value)

            acc_type = triton_acc_type(dtype)

            if not self.persistent_reduction:
                reduced_size = self.dense_size_list()
                reduced_size[-1] = "1"
                accumulator = self.cse.newvar(dtype=dtype, shape=reduced_size)
                reduced_size_str = f"[{', '.join(reduced_size)}]"

                default = "float('nan')" if dtype.is_floating_point else "0"
                self.body.writeline(
                    f"{accumulator} = tl.full({reduced_size_str}, {default}, {acc_type})"
                )

                accumulators.append(accumulator)

        def csv(values):
            return " ".join(f"{value}," for value in values)

        def cse_multiple(line, values, masks, dtypes):
            n = len(values)
            cache_keys = [f"{line}, {i}, {masks}" for i in range(n)]
            if all(self.cse.contains(cache_key) for cache_key in cache_keys):
                return [self.cse.get(cache_key) for cache_key in cache_keys]
            result_vars = [
                self.cse.newvar(dtype=dtype, shape=value.shape)
                for (dtype, value) in zip(dtypes, values)
            ]
            self.compute.writeline(
                f"{csv(result_vars)} = {line}",
            )
            for result_var, cache_key in zip(result_vars, cache_keys):
                if masks:
                    result_var.mask_vars = masks  # type: ignore[attr-defined]
                self.cse.put(cache_key, result_var)
            return tuple(result_vars)

        partial_scan_vars = cse_multiple(
            f"tl.associative_scan(({csv(broadcasted_values)}), {dim}, {combine_helper_fn})",
            broadcasted_values,
            masks,
            dtypes,
        )

        if not self.persistent_reduction:
            # tl.reduce doesn't work for non-commutative operators, so instead
            # of repeating the scan op as a reduction, we use sum to select the
            # last scan value
            def _partial_scan_shape(var):
                if var.shape is None:
                    return None
                else:
                    shape = list(var.shape)
                    shape[-1] = "1"
                    return shape

            partial_reduce_vars = [
                cse_compute(
                    f"triton_helpers.select_one(({partial_scan_var}), rbase == (RBLOCK - 1), dim=-1, keep_dims=True)",
                    dtype=upcast_compute_type(partial_scan_var.dtype),
                    shape=_partial_scan_shape(partial_scan_var),
                )
                for partial_scan_var in partial_scan_vars
            ]
            accs_next = combine_fn(tuple(accumulators), tuple(partial_reduce_vars))
            full_scan_vars = combine_fn(tuple(accumulators), partial_scan_vars)
            result_vars = [
                cse_compute(
                    f"tl.where(roffset > 0, {full_scan}, {partial_scan})",
                    dtype=partial_scan.dtype,
                    shape=partial_scan.shape,
                )
                for full_scan, partial_scan in zip(full_scan_vars, partial_scan_vars)
            ]
            for acc_next, accumulator, partial_reduce in zip(
                accs_next, accumulators, partial_reduce_vars
            ):
                self.compute.writeline(
                    f"{accumulator} = tl.where(roffset > 0, {acc_next}, {partial_reduce})"
                )
        else:
            result_vars = partial_scan_vars

        # If the combine was promoted, narrow each result once now that the
        # scan is complete, as `reduction()` does for its own results.
        if do_upcast:
            for result_var, target_dtype in zip(result_vars, original_dtypes):
                if result_var.dtype != target_dtype:
                    self.compute.writeline(
                        f"{result_var} = {result_var}.to("
                        f"{triton_compute_type(target_dtype)})"
                    )

        for result_var in result_vars:
            if not isinstance(result_var, TritonCSEVariable):
                raise AssertionError(
                    f"expected TritonCSEVariable, got {type(result_var)}"
                )
            result_var.mask_vars = OrderedSet(masks)

        return tuple(result_vars)

    def sort(
        self,
        dtypes: tuple[torch.dtype, ...],
        values: tuple[CSEVariable, ...],
        stable: bool,
        descending: bool,
    ) -> tuple[CSEVariable, ...]:
        if not self.inside_reduction:
            raise AssertionError("expected inside_reduction")
        if self.cooperative_reduction:
            raise AssertionError("TODO")
        masks = OrderedSet(tree.mask_name() for tree in self.range_trees)
        self.filter_masks(masks)
        masks = sorted(masks)
        if self._load_mask:
            raise AssertionError("ops.sort not supported inside ops.masked")
        if not self.persistent_reduction:
            raise AssertionError("ops.sort is only supported in persistent reductions")

        cse_compute = functools.partial(self.cse.generate, self.compute)
        dim = self.triton_tensor_ndim() - self.num_reduction_dims

        dtypes = tuple(upcast_compute_type(dtype) for dtype in dtypes)
        if len(dtypes) != len(values):
            raise AssertionError(
                f"expected len(dtypes) == len(values), got {len(dtypes)} != {len(values)}"
            )
        broadcasted_values = [
            cse_compute(
                f"tl.broadcast_to({value}, {self.dense_size_str()})",
                dtype=dtypes[i],
                shape=tuple(self.dense_size_list()),
            )
            for i, value in enumerate(values)
        ]

        def csv(values):
            return " ".join(f"{value}," for value in values)

        def cse_multiple(line, broadcasted_values, masks, dtypes):
            n = len(broadcasted_values)
            cache_keys = [f"{line}, {i}, {masks}" for i in range(n)]
            if all(self.cse.contains(cache_key) for cache_key in cache_keys):
                return [self.cse.get(cache_key) for cache_key in cache_keys]
            result_vars = [
                self.cse.newvar(dtype=dtype, shape=value.shape)
                for dtype, value in zip(dtypes, broadcasted_values)
            ]  # type: ignore[attr-defined]
            self.compute.writeline(
                f"{csv(result_vars)} = {line}",
            )
            for result_var, cache_key in zip(result_vars, cache_keys):
                if masks:
                    result_var.mask_vars = masks  # type: ignore[attr-defined]
                self.cse.put(cache_key, result_var)
            return tuple(result_vars)

        if not self.range_trees[-1].is_reduction:
            raise AssertionError("last range tree must be a reduction")
        rnumel = "None" if self._has_constant_mask(self.range_trees[-1]) else "rnumel"

        if len(values) == 2:
            line = (
                f"triton_helpers.sort_with_index({broadcasted_values[0]}, {broadcasted_values[1]},"
                f" {rnumel}, {dim}, stable={stable}, descending={descending})"
            )
            result_vars = cse_multiple(line, broadcasted_values, masks, dtypes)
        else:
            raise AssertionError("Unhandled sort")

        for result_var, input_var in zip(result_vars, values):
            result_var.mask_vars = masks  # type: ignore[attr-defined]
            result_var.bounds = input_var.bounds

        return tuple(result_vars)

    def codegen_prologue(self, code: IndentedBuffer):
        """
        Generate the output from prologue. This should be
        extracted from the subgraph, which is why this is
        partitioned from codegen_body.
        """
        if not self.prologue:
            return

        code.splice(self.prologue)
        self.prologue.clear()
        self.prologue_cache.clear()

    def codegen_body(self):
        """
        Concat output code from index_code, loads, compute, stores,
        suffix into self.body.

        For pointwise kernels, this is called just once at the end.

        For reduction kernels, this generates a loop over the reduction
        axis.
        """
        if not (
            self.indexing_code
            or self.loads
            or self.stores
            or self.compute
            or self.post_loop_combine
            or self.post_loop_store
        ):
            return

        loop_trees = [tree for tree in self.range_trees if tree.is_loop]
        if self.mix_order_reduction:
            if not self.persistent_reduction:
                raise AssertionError(
                    "Mix order reduction requires persistent reduction"
                )
            # Each program visits the rows of one row group, which are G apart.
            row_groups = self.mix_order_row_groups
            step, split_rows = "XBLOCK", "RSPLIT_SIZE"
            if row_groups > 1:
                step += f" * {row_groups}"
                split_rows += f" * {row_groups}"
            accumulators = []
            for idx, partial_accum in enumerate(self.saved_partial_accumulate):
                reduction_type = partial_accum.reduction_type
                if reduction_type not in ("sum", "prod"):
                    raise AssertionError(
                        f"unsupported mix-order reduction type: {reduction_type}"
                    )
                default = ir.Reduction.default_accumulator(reduction_type, torch.float)
                default = self._map_tuple_or_scalar(constant_repr, default)
                name = f"accum{idx}"
                self.body.writeline(
                    f"{name} = tl.full([R0_BLOCK], {default}, tl.float32)[None, :]"
                )
                accumulators.append(
                    (
                        self.cse.namedvar(
                            name, dtype=torch.float, shape=("1", "R0_BLOCK")
                        ),
                        default,
                    )
                )
            has_constant_xmask = self._has_constant_xmask()
            self.body.writeline(f"split_size = min({split_rows}, xnumel - xoffset)")
            self.body.writeline(
                f"for _ in tl.range(0, split_size, {step}, num_stages=NUM_STAGES):"
            )
            with self.body.indent(offset=1):
                # generate xmask if it's not constant
                if not has_constant_xmask:
                    entry = self.range_trees[0]
                    self.body.writeline(f"xmask = {entry.name} < xnumel")
                self.body.splice(self.indexing_code)
                self.body.writeline(f"xindex += {step}")
                self.body.splice(self.loads)
                self.body.splice(self.compute)
                self.body.splice(self.stores)
                self.body.splice(self.post_loop_store)

                if self.uses_tma:
                    self.body.writeline("xoffset += XBLOCK")

                # no need to sum if XBLOCK == 1, or does that matter?
                for idx, partial_accum in enumerate(self.saved_partial_accumulate):
                    var = partial_accum.value
                    name = f"accum{idx}"
                    accumulator, default = accumulators[idx]
                    if not has_constant_xmask:
                        # TODO: Peel the final partial tile so full tiles skip this mask.
                        # Pointwise compute can transform masked load values.
                        var = self.cse.generate(
                            self.body,
                            TritonKernelOverrides.where("xmask", var, default),
                            dtype=var.dtype,
                            shape=var.shape,
                        )
                    combine_fn = ir.get_reduction_combine_fn(
                        partial_accum.reduction_type, torch.float
                    )
                    triton_reduction_function = get_triton_reduction_function(
                        partial_accum.reduction_type,
                    )
                    newval = self.cse.generate(
                        self.body,
                        f"{triton_reduction_function}({var}, 0)",
                        dtype=var.dtype,
                        shape=("R0_BLOCK",),
                    )
                    import unittest

                    with unittest.mock.patch.object(self, "compute", self.body):
                        updated = combine_fn(
                            accumulator,
                            newval,
                        )
                    self.body.writeline(f"{name} = {updated}")

            for idx in range(len(self.saved_partial_accumulate)):
                self.body.writeline(
                    f"tl.store(ws_ptr + (tl.program_id(0) + {idx} * tl.num_programs(0)) * r0_numel + r0_index, accum{idx}, r0_mask)"
                )

        elif self.inside_reduction and len(loop_trees) > 0:
            # Write the loop headers.
            for level, tree in enumerate(loop_trees):
                with self.body.indent(offset=level):
                    prefix = tree.prefix
                    partitioned = (
                        self.cooperative_reduction or self.split_as_grid_reduction
                    )
                    loop_start = "rsplit_start" if partitioned else "0"
                    loop_end = "rsplit_end" if partitioned else f"{prefix}numel"
                    # Conditionalize pipelining on HIP for Triton due to
                    # reports of numerical inaccuracies on older Triton
                    if torch.version.hip and get_triton_version() > (3, 2):
                        num_stages = ", num_stages = 2"
                    else:
                        num_stages = ""
                    # On XPU, Triton's 2D block-IO alignment analysis rejects a
                    # step-BK loop induction variable directly as A's K offset
                    # (causing SLM staging). Compute offset as (iter * BLOCK)
                    # instead when the kernel uses device tensor descriptors.
                    use_xpu_desc_k_loop = (
                        self.is_native_matmul
                        and not partitioned
                        and bool(self._device_tma_buffers)
                        and V.graph.get_current_device_or_throw().type == "xpu"
                    )
                    if use_xpu_desc_k_loop:
                        self.body.writeline(
                            f"for {prefix}iter in tl.range(0, tl.cdiv({loop_end}, {prefix.upper()}BLOCK){num_stages}):"
                        )
                    else:
                        self.body.writeline(
                            f"for {prefix}offset in tl.range({loop_start}, {loop_end}, {prefix.upper()}BLOCK{num_stages}):"
                        )
                with self.body.indent(offset=level + 1):
                    if use_xpu_desc_k_loop:
                        self.body.writeline(
                            f"{prefix}offset = ({prefix}iter * {prefix.upper()}BLOCK).to({self.index_dtype})"
                        )
                    self.iteration_ranges_codegen_header(tree, self.body)

            # The innermost loop performs the reduction.
            with self.body.indent(offset=len(loop_trees)):
                self.codegen_reduction_indices(self.body)
                self.body.splice(self.indexing_code)
                self.body.splice(self.loads)
                self.body.splice(self.compute)
                self.body.splice(self.stores)

            # Write loop suffixes.
            for level, tree in reversed([*enumerate(loop_trees)]):
                with self.body.indent(offset=level + 1):
                    # Advance pointers at the end of each loop.
                    for block_ptr, advancement in self.pointer_advancements.get(
                        tree.prefix, {}
                    ).items():
                        # Subtract any advancements made in the previous loop level.
                        if level < len(loop_trees) - 1:
                            prev_tree = loop_trees[level + 1]
                            prev_advancements = self.pointer_advancements.get(
                                prev_tree.prefix, {}
                            )
                            if block_ptr in prev_advancements:
                                prev_advancement = prev_advancements[block_ptr]
                                prev_block = TritonSymbols.get_block_size(prev_tree)
                                prev_num_iter = CeilDiv(prev_tree.numel, prev_block)
                                advancement = [
                                    cur - prev * prev_num_iter
                                    for cur, prev in zip(advancement, prev_advancement)
                                ]

                        # Drop pure no-op advances to avoid emitting
                        # `tl.advance(ptr, [0, 0, ...])` for pointers that
                        # are constant across every level.
                        if all(
                            V.graph.sizevars.statically_known_equals(
                                offset, sympy.Integer(0)
                            )
                            for offset in advancement
                        ):
                            continue

                        self.body.writeline(
                            DeferredLine(
                                self.block_ptr_to_buffer[block_ptr],
                                f"{block_ptr} = tl.advance({block_ptr}, {V.kernel.index_to_str(advancement)})",
                            )
                        )

                # Invalidate any cache entries that came from inside the loop.
                self.cse.invalidate(self.outside_loop_vars)
                tree.cache_clear()
        else:
            self.body.splice(self.indexing_code)
            self.body.splice(self.loads)
            self.body.splice(self.compute)
            self.body.splice(self.stores)
        self.body.splice(self.post_loop_combine)
        if self.cooperative_reduction and (
            self.post_loop_combine or self.post_loop_store
        ):
            sem_ptr = f"{self.semaphores_name} + tl.program_id(1)"
            self.body.splice(
                f"""
                if HAS_RSPLIT:
                    triton_helpers.x_grid_barrier({sem_ptr})
                """,
                strip=True,
            )
            self.cooperative_reduction_workspace_cache.on_loop_end()
        if not self.mix_order_reduction:
            self.body.splice(self.post_loop_store)
        self.indexing_code.clear()
        self.loads.clear()
        self.compute.clear()
        self.stores.clear()
        self.post_loop_combine.clear()
        self.post_loop_store.clear()

    def kernel_benchmark_extra_args(self) -> list[str]:
        args = []
        if self.need_numel_args():
            numel_args: list[sympy.Expr] = []
            self.add_numel_to_call_args("", numel_args, [])
            for arg in numel_args:
                if isinstance(arg, int):
                    args.append(str(arg))
                elif isinstance(arg, SymbolicCallArg):
                    hint = V.graph.sizevars.optimization_hint_with_override(
                        arg.inner_expr,
                        hint_override=self.hint_override,
                    )
                    args.append(str(hint))
                elif isinstance(arg, sympy.Expr):
                    hint = V.graph.sizevars.optimization_hint_with_override(
                        arg,
                        hint_override=self.hint_override,
                    )
                    args.append(str(hint))
                else:
                    raise ValueError(f"Unsupported numel argument type: {type(arg)}")
        return args

    def codegen_kernel_benchmark(self, num_gb: float | None) -> IndentedBuffer:
        """
        Generates Python code for benchmarking this Triton kernel.
        - Creates example inputs (random tensors, constants, sizes).
        - Runs the kernel on the current GPU/stream.
        - Prints runtime (ms) and throughput (GB/s) using `num_gb`.
        Args:
            num_gb (float): The number of gigabytes to use for throughput calculation.
        Returns:
            IndentedBuffer: A buffer containing the generated Python benchmark code.
        """
        result = IndentedBuffer()
        _argdefs, call_args, signature, _ = self.args.python_argdefs()

        result.writelines(["", "", "def get_args():"])
        with result.indent():
            name_cnt = itertools.count()
            var_names = []
            for arg_name, arg_sig in zip(call_args, signature):
                var_name = f"arg_{next(name_cnt)}"
                buf = V.graph.try_get_buffer(arg_name)
                if buf:
                    size = V.graph.sizevars.optimization_hints_with_override(
                        buf.get_size(),
                        hint_override=self.hint_override,
                    )
                    stride = V.graph.sizevars.optimization_hints_with_override(
                        buf.get_stride(),
                        hint_override=self.hint_override,
                    )
                    result.writeline(
                        f"{var_name} = rand_strided({size}, {stride}, device='{coor_device_str(buf.get_device())}', dtype={buf.get_dtype()})"
                    )
                elif arg_name in V.graph.constants:
                    # note that random seed is put in V.graph.constants
                    const_tensor = V.graph.constants[arg_name]
                    size = V.graph.sizevars.optimization_hints_with_override(
                        const_tensor.size(),
                        hint_override=self.hint_override,
                    )
                    stride = V.graph.sizevars.optimization_hints_with_override(
                        const_tensor.stride(),
                        hint_override=self.hint_override,
                    )
                    result.writeline(
                        f"{var_name} = rand_strided({size}, {stride}, device='{coor_device_str(const_tensor.device)}', dtype={const_tensor.dtype})"  # type: ignore[arg-type]
                    )
                elif isinstance(arg_sig, SizeArg):
                    symval_hint = V.graph.sizevars.optimization_hint_with_override(
                        arg_sig.expr,
                        hint_override=self.hint_override,
                    )

                    # Force the seed_offset to be 0 so calls to the same kernel
                    # using different seed offset will have the same benchmark harness.
                    # We can dedup kernel definitions in this case.
                    if "seed_offset" in arg_sig.name:
                        symval_hint = 0
                    result.writeline(f"{var_name} = {symval_hint}")
                elif isinstance(arg_sig, WorkspaceArg):
                    device = V.graph.get_current_device_or_throw()
                    count = V.graph.sizevars.optimization_hint_with_override(
                        arg_sig.count, hint_override=self.hint_override
                    )
                    result.writeline(
                        f"{var_name} = torch.zeros({count}, device='{coor_device_str(device)}', dtype={arg_sig.dtype})"
                    )
                else:
                    raise KeyError(
                        f"Don't find the buffer or const tensor for {arg_name}"
                    )
                var_names.append(var_name)
            var_names.extend(self.kernel_benchmark_extra_args())
            result.writeline(f"return {', '.join(var_names)},")

        result.writelines(["\n", "\n", "def call(args):"])
        current_device = V.graph.get_current_device_or_throw()
        coor_preamble, index = coor_benchmark_device_idx(current_device.index)
        with result.indent():
            if coor_preamble:
                result.writeline(coor_preamble)
            result.writeline(f"with {V.graph.device_ops.device_guard(index)}:")
            with result.indent():
                result.writeline(
                    V.graph.device_ops.set_device(index)
                )  # no-op to ensure context
                stream_name = get_raw_stream_name(current_device.index)
                result.writeline(f"{stream_name} = get_raw_stream({index})")
                result.writeline(
                    f"{str(Placeholder.KERNEL_NAME)}.run(*args, stream={stream_name})"
                )
                self.codegen_benchmark_post_call(result, call_args, signature)

        # benchmark all configs
        result.writelines(["\n", "\n", "def benchmark_all_configs(args):"])
        with result.indent():
            if coor_preamble:
                result.writeline(coor_preamble)
            result.writeline(f"with {V.graph.device_ops.device_guard(index)}:")
            with result.indent():
                result.writeline(
                    V.graph.device_ops.set_device(index)
                )  # no-op to ensure context
                result.writeline(
                    f"return {str(Placeholder.KERNEL_NAME)}.benchmark_all_configs(*args)"
                )

        result.writelines(["\n", "\n", "if __name__ == '__main__':"])
        with result.indent():
            result.writeline(
                "from torch._inductor.runtime.benchmarking import benchmarker"
            )
            result.writeline("")

            result.writeline("args = get_args()")
            result.writeline(
                f"ms = benchmarker.benchmark(lambda: call(args), device='{V.graph.get_current_device_or_throw().type}', rep=40)"
            )
            result.writeline(f"num_gb = {num_gb}")
            result.writeline("gb_per_s = num_gb / (ms / 1e3)")
            result.writeline(
                'print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")'
            )

        return result

    def codegen_benchmark_post_call(
        self, result: IndentedBuffer, call_args: list[str], signature: list[Any]
    ) -> None:
        """Hook to emit code the benchmark times along with the kernel launch."""
        if self.mix_order_benchmark_rename is None:
            return
        # Also time the wrapper's finish of the mix-order partials.
        idx = next(
            i for i, sig in enumerate(signature) if isinstance(sig, WorkspaceArg)
        )

        def hint(expr: sympy.Expr) -> str:
            # Same hints as get_args, so the slices match the workspace.
            return str(
                V.graph.sizevars.optimization_hint_with_override(
                    expr, hint_override=self.hint_override
                )
            )

        nsplit = hint(self.mix_order_splits())
        for buffer_name, reduced in self.mix_order_partial_finishes(
            f"args[{idx}]",
            nsplit,
            hint(self.mix_order_row_groups * self.numels["r0_"]),
            self.mix_order_benchmark_rename,
        ):
            # Time the dtype cast. Layout handling is independent of split size.
            if (dtype := V.graph.get_dtype(buffer_name)) != torch.float:
                reduced += f".to({dtype})"
            result.writeline(reduced)

    def imports_for_benchmark_kernel(self):
        # Dedent BEFORE substituting get_raw_stream: a multi-line override would
        # otherwise collapse dedent's common prefix and misindent the imports.
        return textwrap.dedent(
            """
            from torch._dynamo.testing import rand_strided
            {}
            import torch
            """
        ).format(V.graph.device_ops.import_get_raw_stream_as("get_raw_stream"))

    def _get_heuristic(self):
        if self.fixed_config:
            return "fixed_config"
        elif self.cooperative_reduction:
            return "cooperative_reduction"
        elif self.persistent_reduction:
            if not self.inside_reduction:
                raise AssertionError("expected inside_reduction")
            return "persistent_reduction"
        elif self.inside_reduction:
            return "reduction"
        return "pointwise"

    def _add_extra_kernel_configs(
        self,
        size_hints: dict[str, int],
        hint: ReductionHint | TileHint | None,
        triton_meta: TritonMeta,
        kernel_meta: dict[str, Any],
    ) -> None:
        """Ask V.choices for extra configs and pass them to the runtime heuristic
        as plain Triton kwargs in inductor_meta["extra_autotune_configs"]."""
        kind = {
            "pointwise": KernelKind.POINTWISE,
            "reduction": KernelKind.REDUCTION,
            "persistent_reduction": KernelKind.PERSISTENT_REDUCTION,
        }.get(self._get_heuristic())
        # Native matmul kernels need XBLOCK >= min_xblock, which extras don't know.
        if kind is None or self.is_native_matmul:
            return
        from ..choices import InductorChoices

        hook = V.choices.extra_kernel_configs
        owner = getattr(hook, "__self__", V.choices)
        overridden = getattr(type(owner), "extra_kernel_configs", None) is not (
            InductorChoices.extra_kernel_configs
        )
        version = owner.kernel_config_api_version
        if overridden and version != KERNEL_CONFIG_API_VERSION:
            version_mismatch(f"{type(owner).__name__} targets version {version}")
            return
        kernel = KernelDescriptor(
            kind=kind,
            hint=hint,
            size_hints=dict(size_hints),
            device=triton_meta["device"],
            num_loads=kernel_meta["num_load"],
            num_stores=kernel_meta["num_store"],
            num_reductions=kernel_meta["num_reduction"],
        )
        configs = []
        for c in hook(kernel):
            if frozenset(c.block) != kernel.block_prefixes:
                raise ValueError(
                    f"extra kernel config {c} must set block sizes for exactly "
                    f"{sorted(kernel.block_prefixes)}"
                )
            blocks = {
                f"{prefix.upper()}BLOCK": size for prefix, size in c.block.items()
            }
            configs.append(
                {**blocks, "num_warps": c.num_warps, "num_stages": c.num_stages}
            )
        if configs:
            self.inductor_meta["extra_autotune_configs"] = configs

    @classmethod
    def gen_driver_setup(cls, device_type: str) -> str:
        """
        Code that selects the Triton driver when the kernel module is imported, or ""
        to leave the active driver alone. Backends that trace on one device but run
        kernels on another override this.
        """
        if device_type == "cpu":
            return "triton_helpers.set_driver_to_cpu()"
        return "triton_helpers.set_driver_to_gpu()"

    @classmethod
    @lru_cache(None)
    def gen_common_triton_imports(cls) -> str:
        imports = IndentedBuffer()
        imports.splice(
            """
            import triton
            import triton.language as tl
            """
        )
        try:
            import triton.language.extra.tlx  # noqa: F401

            imports.splice(
                """
               import triton.language.extra.tlx as tlx  # noqa: F401
               """
            )
        except ImportError:
            pass
        if attr_desc := gen_attr_descriptor_import():
            imports.writeline(attr_desc)

        imports.splice(
            """
            from torch._inductor.runtime import triton_helpers, triton_heuristics
            from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
            from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
            """
        )
        if config.triton.proton_profiling:
            imports.splice(
                """
                import triton.profiler as proton
                import triton.profiler.language as pl
                pl.enable_semantic('triton')
                """
            )

        return imports.getvalue()

    @classmethod
    def triton_meta_common(cls) -> TritonMeta:
        return {
            "enable_fp_fusion": (
                config.triton.enable_fp_fusion and not config.emulate_precision_casts
            ),
            "launch_pdl": cls._enable_pdl_codegen(),
            "disable_ftz": config.eager_numerics.disable_ftz,
        }

    @classmethod
    def inductor_meta_common(cls):
        inductor_meta = {
            "backend_hash": torch.utils._triton.triton_hash_with_backend(),
            "assert_indirect_indexing": config.assert_indirect_indexing,
            "autotune_local_cache": config.autotune_local_cache,
            "autotune_pointwise": config.triton.autotune_pointwise,
            "autotune_remote_cache": config.autotune_remote_cache,
            "force_disable_caches": config.force_disable_caches,
            "dynamic_scale_rblock": config.dynamic_scale_rblock,
            "incremental_autotune": config.incremental_autotune,
            "max_autotune": config.max_autotune,
            "max_autotune_pointwise": config.max_autotune_pointwise,
            "max_autotune_reduction": _max_autotune_reduction(),
            "min_split_scan_rblock": config.triton.min_split_scan_rblock,
            "spill_threshold": config.triton.spill_threshold,
            "store_cubin": config.triton.store_cubin,
            "deterministic": config.deterministic_mode_enabled()
            or config.batch_invariant,
            "batch_invariant": config.batch_invariant,
            "force_filter_reduction_configs": config.test_configs.force_filter_reduction_configs,
            "mix_order_reduction_allow_multi_stages": config.triton.mix_order_reduction_allow_multi_stages,
            "dynamic_disable_pipelining": config.triton.dynamic_disable_pipelining,
        }

        if config.incremental_autotune:
            if config.incremental_autotune_reduction:
                inductor_meta["incremental_autotune_reduction"] = True
            inductor_meta["incremental_autotune_max_dispatches"] = (
                config.incremental_autotune_max_dispatches
            )

        if config.write_are_deterministic_algorithms_enabled:
            inductor_meta["are_deterministic_algorithms_enabled"] = (
                torch.are_deterministic_algorithms_enabled()
            )

        if torch.version.hip is not None:
            inductor_meta["is_hip"] = True
        if config.is_fbcode():
            inductor_meta["is_fbcode"] = True
        if config.profile_bandwidth:
            inductor_meta["profile_bandwidth"] = config.profile_bandwidth
            inductor_meta["profile_bandwidth_regex"] = config.profile_bandwidth_regex
            inductor_meta["profile_bandwidth_output"] = config.profile_bandwidth_output
            inductor_meta["profile_bandwidth_with_do_bench_using_profiling"] = (
                config.profile_bandwidth_with_do_bench_using_profiling
            )
        if config.coordinate_descent_tuning:
            inductor_meta["coordinate_descent_tuning"] = (
                config.coordinate_descent_tuning
            )
            inductor_meta["coordinate_descent_search_radius"] = (
                config.coordinate_descent_search_radius
            )
            inductor_meta["coordinate_descent_check_all_directions"] = (
                config.coordinate_descent_check_all_directions
            )
        return inductor_meta

    def inductor_meta_per_kernel(self) -> dict[str, Any]:
        """
        Used by both standalone codegen_kernel() and ComboKernel.combo_grid_meta()
        (which calls this on each sub_kernel).
        """
        out: dict[str, Any] = {
            "no_x_dim": self.no_x_dim,
            "atomic_add_found": self.atomic_add_found,
            "num_load": self.num_load,
            "num_store": self.num_store,
            "num_reduction": self.num_reduction,
            # Sorted so the generated source does not depend on set ordering.
            "autotune_hints": tuple(
                sorted(self.autotune_hints, key=lambda hint: hint.value)
            ),
        }
        if self.mix_order_reduction:
            out["RSPLIT_SIZE"] = self.rsplit_size
            if self.mix_order_row_groups > 1:
                out["mix_order_row_groups"] = self.mix_order_row_groups
        if (
            config.triton.sm100_outer_reduction_r0_block_8
            and self._get_heuristic() == "reduction"
        ):
            device = V.graph.get_current_device_or_throw()
            if triton_meta_device_props(device).cc == 100:
                out["sm100_outer_reduction_r0_block_8"] = True
        if (
            config.deterministic_mode_enabled()
            or config.test_configs.force_filter_reduction_configs
        ):
            out["has_loadstore_with_contiguous_rdim"] = (
                self.has_load_with_contiguous_rdim
                or self.has_store_with_contiguous_rdim
            )
        if self.tma_min_block_sizes:
            out["tma_min_block_sizes"] = self.tma_min_block_sizes
        if self.uses_tma:
            out["uses_tma"] = True
        if self.uses_device_tma:
            out["uses_device_tma"] = True
        if self.asserts_need_real_inputs:
            out["asserts_need_real_inputs"] = True
        if self.tiling_scores:
            out["tiling_scores"] = self.tiling_scores
        if self.min_xblock is not None:
            out["min_xblock"] = self.min_xblock
        if self.min_rblock is not None:
            out["min_rblock"] = self.min_rblock
        if self.cooperative_reduction:
            out["persistent_reduction"] = self.persistent_reduction
        if (rblock := self._get_native_matmul_persistent_rblock()) is not None:
            out["native_matmul_persistent_rblock"] = rblock
        if self.add_persistent_rblock:
            out["add_persistent_rblock"] = True
        if (rblock := self._strict_reduction_rblock()) is not None:
            out["strict_reduction_rblock"] = rblock
        if (
            config.benchmark_kernel
            or config.profile_bandwidth
            or config.benchmark_combo_kernel
        ):
            num_gb = self.estimate_kernel_num_bytes() / 1e9
            if num_gb is not None:
                out["kernel_num_gb"] = num_gb
        if config.benchmark_kernel or config.benchmark_combo_kernel:
            flops = self.estimate_flops()
            if flops is not None:
                out["kernel_flop"] = flops
        host_tma_descriptor_args = self._active_host_tma_descriptor_args()
        if host_tma_descriptor_args:
            out["host_tma_descriptor_args"] = self.resolved_host_tma_descriptor_args(
                host_tma_descriptor_args
            )
        return out

    def body_fixed_blocks(self, sig_arg_names: OrderedSet[str]) -> dict[str, int]:
        """Blocks defined in the kernel body rather than passed as a kernel arg."""
        fixed_blocks: dict[str, int] = {}
        if self.persistent_reduction:
            for rt in self.range_trees:
                if rt.is_reduction:
                    block_name = f"{rt.prefix.upper()}BLOCK"
                    if block_name not in sig_arg_names:
                        try:
                            val = self._get_persistent_reduction_block(rt.numel)
                            if self.is_native_matmul:
                                val = max(val, 16)
                            fixed_blocks[block_name] = val
                        except (TypeError, ValueError):
                            pass
        return fixed_blocks

    def resolved_host_tma_descriptor_args(
        self,
        descriptor_args: dict[str, TensorDescriptorOptions | dict[str, Any]]
        | None = None,
    ) -> dict[str, Any]:
        """Resolve host_tma_descriptor_args into the launcher's dim format.

        Block shapes may name an autotuned kernel arg (XBLOCK) or a block fixed
        in the kernel body, so they resolve differently from tensor dims. Shared
        with TritonTemplateKernel, which builds its own inductor_meta.
        """
        _, _, signature, _ = self.args.python_argdefs()
        sig_arg_names = OrderedSet(
            arg.name for arg in signature if hasattr(arg, "name")
        )
        fixed_blocks = self.body_fixed_blocks(sig_arg_names)

        def _resolve_block_dim(s):
            s_str = str(s)
            if s_str in sig_arg_names:
                return s_str
            if s_str in fixed_blocks:
                return fixed_blocks[s_str]
            try:
                return int(s)
            except (TypeError, ValueError):
                return s_str

        def _resolve_tensor_dim(s):
            try:
                return int(s)
            except (TypeError, ValueError):
                return str(s)

        output_args = OrderedSet(
            v for v in self.args.output_buffers.values() if isinstance(v, str)
        ) | OrderedSet(
            b.inner_name
            for b in self.args.inplace_buffers.values()
            if isinstance(b, InplacedBuffer)
        )
        resolved = {}
        for inner, opts in (
            self.host_tma_descriptor_args
            if descriptor_args is None
            else descriptor_args
        ).items():
            if isinstance(opts, dict):
                resolved[inner] = opts
                continue
            resolved[inner] = {
                "block_shape": [_resolve_block_dim(s) for s in opts.block_shape],
                "shape": [_resolve_tensor_dim(s) for s in opts.shape],
                "strides": [_resolve_tensor_dim(s) for s in opts.strides],
            }
            if inner in output_args:
                resolved[inner]["is_output"] = True
        return resolved

    @functools.cached_property
    def add_persistent_rblock(self) -> bool:
        # Bail on 3d tiling, which has more complicated coalesce patterns
        looped_red = self.features.is_reduction() and not self.persistent_reduction
        tiling_scores = self.tiling_scores
        two_d_red = len(self.tiling) == 2
        if looped_red and two_d_red:
            memory_stats = self.features.memory_stats(self.tiling)
            dim_stats = memory_stats.persistent.memory.dim[0]
            mem_ops_per_thread = dim_stats.count_per_thread

            if (
                tiling_scores is not None
                and "x" in tiling_scores
                and "r0_" in tiling_scores
            ):
                contiguous_red = tiling_scores_suggest_inner_reduction(
                    tiling_scores, self.features.reduction_numel
                )
            else:
                contiguous_red = (
                    self.features.get_reduction_hint(tiling_scores)
                    == ReductionHint.INNER
                )

            looped_mem = memory_stats.looped.memory.bytes
            persistent_mem = memory_stats.persistent.memory.bytes
            # check that we save significant memory by doing persistent
            saved_bytes_ratio = V.graph.sizevars.optimization_hint(looped_mem) / max(
                V.graph.sizevars.optimization_hint(persistent_mem),
                1,
            )

            # TODO - rnumel should be reasonably close to power of 2
            if (
                # significant memory bandwidth savings
                saved_bytes_ratio >= 1.3
                and contiguous_red
                # TODO - need more detailed register analysis
                and V.graph.sizevars.statically_known_leq(
                    self.features.reduction_numel, 32768
                )
                # We will already generate a persistent config in this case
                and V.graph.sizevars.statically_known_gt(
                    self.features.reduction_numel, 2048
                )
                and mem_ops_per_thread <= 10
            ):
                return True
        return False

    def pointer_range_override(self) -> tuple[int, ...] | None:
        """Suppress ``tt.pointer_range=32`` for incompatible HIP accesses.

        On HIP the annotation lets the backend use buffer ops. Buffer atomics are far
        slower than global ones under contention, and buffer ops cannot address memory
        below the kernel pointer, which a negative as_strided rebase can require.
        ``()`` suppresses; ``None`` lets ``config_of`` decide, which is also where the
        config flag is applied. Only valid once the kernel body exists.
        """
        if torch.version.hip is not None and (
            self.atomic_add_found or self.negative_offset_found
        ):
            return ()
        return None

    def codegen_kernel(self, name=None) -> str:
        """
        Convert the TritonKernel from Inductor SIMD IR to triton code, including inductor triton heuristics, imports,
        metadata, and benchmarking infra.
        """

        code = IndentedBuffer()

        size_hints = {}
        for prefix, numel in self.numels.items():
            if prefix_is_reduction(prefix) and not self.inside_reduction:
                continue

            numel_hint = V.graph.sizevars.optimization_hint(numel)
            size_hint = next_power_of_2(int(numel_hint))
            size_hints[prefix] = size_hint

        if name is None:
            code.splice(self.gen_common_triton_imports())
            device_type = V.graph.get_current_device_or_throw().type
            if driver_setup := self.gen_driver_setup(device_type):
                code.splice(driver_setup)

            if config.benchmark_kernel:
                code.splice(self.imports_for_benchmark_kernel())

        argdefs, _, signature, _ = self.args.python_argdefs()
        # maps actual expression to SizeArg if it is in sizevars replacements
        for i, arg in enumerate(signature):
            if isinstance(arg, SizeArg):
                # mypy is unhappy about the sympy.Expr
                # type for the key of the dict below
                symbol = cast(sympy.Symbol, arg.expr)
                if symbol in V.graph.sizevars.inv_precomputed_replacements:
                    signature[i] = SizeArg(
                        arg.name, V.graph.sizevars.inv_precomputed_replacements[symbol]
                    )

        mutated_args: OrderedSet[str] = OrderedSet()
        for mutation in self.mutations:
            if mutation in self.args.input_buffers:
                mutated_args.add(self.args.input_buffers[mutation])
            if (
                mutation in self.args.inplace_buffers
                and mutation not in V.graph.removed_buffers
                and mutation not in self.removed_buffers
            ):
                mutated_args.add(
                    cast(InplacedBuffer, self.args.inplace_buffers[mutation]).inner_name
                )
            if mutation in self.args.output_buffers:
                mutation_arg = self.args.output_buffers[mutation]
                if isinstance(mutation_arg, RemovedArg):
                    raise AssertionError("mutation_arg must not be a RemovedArg")
                mutated_args.add(mutation_arg)

        # Note: [Workspace Mutation]
        # workspace arguments are mutated, but are not marked as mutations in self.mutations
        # because their buffers are added during codegen, and aren't tracked during
        # lowering/scheduling. So we add them as mutated_args explicitly below.
        #
        # In the logic below, we only mark the workspaces a mutated if they are marked with
        # zero_fill: that's because, if we don't expect the buffer to be pre-filled with
        # zeros, then, although we still mutate the data, we don't care about those
        # mutations because we don't make any assumptions about the contents of the
        # workspace buffer.  Similarly, ZERO_PER_GRAPH requires the kernel to return
        # the buffer back to its original state.
        for argname, arg in zip(argdefs, signature):
            if (
                isinstance(arg, WorkspaceArg)
                and arg.zero_mode == WorkspaceZeroMode.ZERO_ON_CALL
            ):
                mutated_args.add(argname.name)

        # pyrefly: ignore [bad-assignment]
        mutated_args = sorted(mutated_args)

        for tree in self.active_range_trees():
            sizearg = SizeArg(f"{tree.prefix}numel", tree.numel)
            signature.append(sizearg)
            argdefs.append(ArgName(sizearg.name))
            # constexpr version causes issues, see
            # https://github.com/pytorch/torchdynamo/pull/1362
            # triton_meta["constants"][len(argdefs)] = V.graph.sizevars.size_hint(
            #     tree.numel
            # )
            # argdefs.append(f"{tree.prefix}numel: tl.constexpr")

        def add_constexpr_arg(arg_name):
            # new versions (but not old versions) of Triton need constexprs included in the signature
            if triton_version_uses_attrs_dict():
                signature.append(ConstexprArg(arg_name))
            argdefs.append(ArgName(arg_name, is_constexpr=True))

        for tree in self.range_trees:
            if tree.is_reduction and self.persistent_reduction:
                # Rn_BLOCK for persistent_reduction is defined in codegen_static_numels
                continue
            if tree.tensor_dim is None:
                continue

            add_constexpr_arg(f"{tree.prefix.upper()}BLOCK")

        if self.cooperative_reduction:
            add_constexpr_arg("RSPLIT")

        if self.mix_order_reduction:
            add_constexpr_arg("RSPLIT_SIZE")
            add_constexpr_arg("NUM_STAGES")

        triton_meta_signature = signature_to_meta(
            signature, size_dtype=self.index_dtype, argdefs=argdefs
        )
        triton_meta: TritonMeta = cast(
            TritonMeta,
            {
                "signature": triton_meta_signature,
                "device": triton_meta_device_props(
                    V.graph.get_current_device_or_throw()
                ),
                "constants": {},
                "native_matmul": self.is_native_matmul,
                **self.triton_meta_common(),
            },
        )

        if self.cooperative_reduction:
            # Cooperative reductions rely on multi-block synchronization that
            # requires cooperative-grid launches to avoid hanging.
            triton_meta["launch_cooperative_grid"] = True

        # Skip memory optimization for forward of the training loop where we expect
        # every new node will increase the peak memory and our greedy approach would
        # introduce a lot of unnecessary cpu copies.
        optimize_mem = V.graph.is_inference or V.graph.is_backward

        inductor_meta = {
            "grid_type": self._get_grid_type().__name__,
            "rank": len(get_pointwise_prefixes(self.numels)),
            "kernel_name": str(Placeholder.DESCRIPTIVE_NAME),
            "mutated_arg_names": mutated_args,
            "optimize_mem": optimize_mem,
            **self.inductor_meta_per_kernel(),
            **self.inductor_meta_common(),
        }

        # Triton compiler includes equal_to_1 args into constants even
        # when they are not constexpr. otherwise there may be a segfault
        # during launching the Inductor-compiled Triton kernel.
        # https://github.com/pytorch/pytorch/issues/120478#issuecomment-1962822307
        # https://github.com/triton-lang/triton/blob/231efe9ed2d200be0f69a07c298e4342b08efe3d/python/triton/runtime/jit.py#L384
        for arg_num in equal_1_arg_indices(signature):  # type: ignore[index]
            triton_meta["constants"][signature[arg_num].name] = 1  # type: ignore[index,union-attr]

        self.triton_meta = triton_meta
        self.inductor_meta = inductor_meta

        self.codegen_prologue(self.body)
        self._prescan_host_tma_materializability()
        self.codegen_body()

        tma_fields = (
            "tma_min_block_sizes",
            "uses_tma",
            "uses_device_tma",
            "host_tma_descriptor_args",
        )
        final_kernel_meta = self.inductor_meta_per_kernel()
        for field in tma_fields:
            self.inductor_meta.pop(field, None)
            if field in final_kernel_meta:
                self.inductor_meta[field] = final_kernel_meta[field]

        if not self.uses_tma:
            # TMA probing sets tma_min_block_sizes even when the access falls
            # back to tl.load; a stale constraint regresses non-TMA kernels.
            self.inductor_meta.pop("tma_min_block_sizes", None)
        elif self.override_tensor_descriptor:
            # Only the baseline gets max-autotune's search and coordinate descent; a pooled TMA variant is not tuned.
            self.inductor_meta.update(
                max_autotune=False,
                max_autotune_pointwise=False,
                max_autotune_reduction=False,
                coordinate_descent_tuning=False,
                tma_variant=True,
            )

        self._filter_pdl(self.body)

        # Computed after codegen_body() so atomic_add_found and negative_offset_found
        # are accurate.
        triton_meta["configs"] = [
            config_of(
                signature,
                skip_cpp_wrapper_input_tensor_alignment=True,
                pointer_range_override=self.pointer_range_override(),
            )
        ]

        for helper in self.helper_functions:
            code.writeline("")
            code.splice(helper)

        if self.fixed_config:
            heuristics_line = f"""
                @triton_heuristics.{self._get_heuristic()}(
                    config={self.fixed_config.config!r},
                    filename=__file__,
                    triton_meta={triton_meta!r},
                    inductor_meta={inductor_meta!r}
                )
                @triton.jit
            """
        elif self.inside_reduction:
            reduction_hint = self.features.get_reduction_hint(self.tiling_scores)
            self._add_extra_kernel_configs(
                size_hints, reduction_hint, triton_meta, final_kernel_meta
            )
            heuristics_line = f"""
                @triton_heuristics.{self._get_heuristic()}(
                    size_hints={size_hints!r},
                    reduction_hint={reduction_hint},
                    filename=__file__,
                    triton_meta={triton_meta!r},
                    inductor_meta={inductor_meta!r}
                )
                @triton.jit
            """
        else:
            hint = select_tile_hint(size_hints, signature)
            self._add_extra_kernel_configs(
                size_hints, hint, triton_meta, final_kernel_meta
            )
            tile_hint = f"tile_hint=TileHint.{hint.name}," if hint is not None else ""
            heuristics_line = f"""
                @triton_heuristics.{self._get_heuristic()}(
                    size_hints={size_hints!r}, {tile_hint}
                    filename=__file__,
                    triton_meta={triton_meta!r},
                    inductor_meta={inductor_meta!r},
                    min_elem_per_thread={self.min_elem_per_thread}
                )
                @triton.jit
            """
        code.splice(heuristics_line)
        kernel_name = name or str(Placeholder.KERNEL_NAME)
        code.writeline(
            f"def {kernel_name}({', '.join(x.full_name() for x in argdefs)}):"
        )
        with code.indent():
            if config.triton.proton_profiling:
                code.writeline(f'pl.enter_scope("{kernel_name}")')
            self.codegen_static_numels(code)
            for old, new in self.args.aliases():
                code.writeline(f"{old} = {new}")
            code.splice(self._named_constant_defs)
            code.splice(self.body)
            if config.triton.proton_profiling:
                code.writeline(f'pl.exit_scope("{kernel_name}")')

        if config.benchmark_kernel:
            code.splice(
                self.codegen_kernel_benchmark(
                    inductor_meta.get("kernel_num_gb")  # type: ignore[arg-type]
                )
            )

        return code.getvalue()

    @staticmethod
    def _get_persistent_RBLOCK(rnumel):
        rnumel = V.graph.sizevars.simplify(rnumel)
        if isinstance(rnumel, (sympy.Integer, int)):
            val = int(rnumel)
            val = next_power_of_2(val)
        else:
            val = 1
            while not V.graph.sizevars.statically_known_leq(rnumel, val):
                if val > 16 * 1024:
                    raise ValueError(f"Failed to find static RBLOCK for {rnumel}")
                val *= 2

            return val

        return val

    def _get_native_matmul_persistent_rblock(self) -> int | None:
        if (
            not self.is_native_matmul
            or not self.persistent_reduction
            or self.cooperative_reduction
        ):
            return None

        rblocks = [
            native_matmul_persistent_rblock(self._get_persistent_RBLOCK(tree.numel))
            for tree in self.range_trees
            if tree.is_reduction
        ]
        return math.prod(rblocks) if rblocks else None

    def _get_persistent_reduction_block(self, rnumel) -> int:
        if (rblock := self._strict_reduction_rblock()) is not None:
            if V.graph.sizevars.statically_known_geq(rblock, rnumel):
                return rblock
            raise AssertionError(
                "persistent strict reduction requires its planned reduction block "
                "to cover the reduction"
            )
        return self._get_persistent_RBLOCK(rnumel)

    @staticmethod
    def has_persistent_RBLOCK(rnumel):
        try:
            TritonKernel._get_persistent_RBLOCK(rnumel)
            return True
        except ValueError:
            return False

    @staticmethod
    def apply_feature_required_overrides(
        kernel_features: SIMDKernelFeatures, kernel_kwargs: dict[str, Any]
    ) -> None:
        # ops.sort only works with persistent reduction, and is not bandwidth
        # bound anyway so taking the hit of non-coalesced loads is okay.
        if (
            kernel_features.contains_op("sort")
            or kernel_features.has_strict_multirow_reduction()
        ):
            kernel_kwargs["override_persistent_reduction"] = True
            kernel_kwargs["override_cooperative_reduction"] = False
        # Cannot use persistent reduction with unknown dynamic rnumel.
        if not TritonKernel.has_persistent_RBLOCK(kernel_features.reduction_numel):
            if kernel_kwargs.get("override_persistent_reduction"):
                raise AssertionError(
                    "cannot override persistent reduction with unknown dynamic rnumel"
                )
            kernel_kwargs["override_persistent_reduction"] = False

    def codegen_static_numels(self, code):
        """
        We get a small speedup from hard coding numels if they are static.

        This code stomps on the passed-in values by writing an constant to the top of the kernel.

        In a kernel like:
        def KERNEL_NAME(in_ptr0, in_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):

        We would add
        xnumel = 4096
        r0_numel = 768

        After the signature, before the kernel code, if we decided to make these static. As its hardcoded, it becomes
        a better signal to triton on how to unroll and do some static indexing. So, it's not so much that downstream
        knows that its a static numel, as that you just plop a constant into the kernel.
        """

        def is_static_integer(expr: sympy.Expr) -> bool:
            return isinstance(expr, (sympy.Integer, int))

        for tree in self.range_trees:
            if not tree.is_reduction or self.inside_reduction:
                simplified_tree_numel = V.graph.sizevars.simplify(tree.numel)
                if is_static_integer(simplified_tree_numel):
                    code.writeline(f"{tree.prefix}numel = {int(simplified_tree_numel)}")

            if tree.is_reduction and self.persistent_reduction:
                if self.cooperative_reduction:
                    numel = self.kexpr(self.rename_indexing(tree.numel))
                    val = f"triton_helpers.constexpr_next_power_of_2(({numel} + RSPLIT - 1) // RSPLIT)"
                else:
                    val = self._get_persistent_reduction_block(tree.numel)
                    if self.is_native_matmul:
                        # tl.dot only supports shapes >= 16
                        val = max(val, 16)

                code.writeline(f"{tree.prefix.upper()}BLOCK: tl.constexpr = {val}")

            if tree.prefix == "x" and self.no_x_dim:
                code.writeline("XBLOCK: tl.constexpr = 1")

    def _use_reversed_bmm_grid(self) -> bool:
        """Whether 3D native_matmul BMM should put batch (z0_) on program_id(0).

        CUDA reverses the grid so large batch counts don't overflow gridDim.z
        (65535). On XPU, program_id(0) is the fastest-varying launch axis, so
        putting batch on program_id(0) thrashes L2 across different batches;
        keep normal Grid3D unless batch may exceed 65535.
        """
        if not (self.is_native_matmul and self.triton_tensor_ndim() == 4):
            return False
        if V.graph.get_current_device_or_throw().type != "xpu":
            return True
        return not V.graph.sizevars.statically_known_leq(self.numels["z0_"], 65535)

    def _use_xpu_native_matmul_l2_swizzle(self) -> bool:
        """Whether to apply in-kernel GROUP_M=8 L2 tile swizzling on XPU 2D
        native_matmul kernels (preserves Grid2D launch geometry)."""
        return (
            self.is_native_matmul
            and self.triton_tensor_ndim() == 3
            and V.graph.get_current_device_or_throw().type == "xpu"
            and not self.cooperative_reduction
            and not self.mix_order_reduction
            and not self.is_combo_kernel
            and not any(self.needs_yz_grid_overflow(t) for t in self.range_trees)
        )

    def _maybe_emit_xpu_mm_swizzle(self, code: IndentedBuffer) -> None:
        """Emit GROUP_M=8 L2 tile swizzle bindings once per XPU 2D native_matmul kernel."""
        if (
            self._use_xpu_native_matmul_l2_swizzle()
            and not self._emitted_xpu_mm_swizzle
        ):
            self._emitted_xpu_mm_swizzle = True
            code.writelines(
                [
                    "_nm_num_pid_n = tl.num_programs(0)",
                    "_nm_num_pid_m = tl.num_programs(1)",
                    "_nm_pid = tl.program_id(1) * _nm_num_pid_n + tl.program_id(0)",
                    "_nm_group_size = 8 * _nm_num_pid_n",
                    "_nm_group_id = _nm_pid // _nm_group_size",
                    "_nm_first_pid_m = _nm_group_id * 8",
                    "_nm_group_m = tl.minimum(_nm_num_pid_m - _nm_first_pid_m, 8)",
                    "_nm_pid_m = _nm_first_pid_m + (_nm_pid % _nm_group_m)",
                    "_nm_pid_n = (_nm_pid % _nm_group_size) // _nm_group_m",
                ]
            )

    def _get_grid_type(self) -> type[triton_heuristics.GridExpr]:
        n = sum([int(not tree.is_reduction) for tree in self.range_trees])
        if self.mix_order_reduction:
            if n != 1:
                raise AssertionError(f"expected n == 1, got {n}")
            return triton_heuristics.MixOrderReductionGrid
        elif self.cooperative_reduction:
            if n != 1:
                raise AssertionError(f"expected n == 1, got {n}")
            return triton_heuristics.CooperativeReductionGrid
        elif n == 1:
            return triton_heuristics.Grid1D
        elif n == 2:
            if any(map(self.needs_yz_grid_overflow, self.range_trees)):
                return triton_heuristics.Grid2DWithYZOverflow
            return triton_heuristics.Grid2D
        elif n == 3:
            if self._use_reversed_bmm_grid():
                return triton_heuristics.BatchMatmulGrid3D
            return triton_heuristics.Grid3D
        elif n > 3:
            return triton_heuristics.GridND
        raise ValueError(f"Unsupported number of dimensions: {n}")

    def add_numel_to_call_args(self, name, call_args, arg_types):
        # TODO(jansel): if there are constants, we shouldn't bother passing them as args
        for tree in self.range_trees:
            if isinstance(tree.numel, (sympy.Integer, sympy.Symbol)):
                expr = tree.numel
            else:
                expr = V.graph.wrapper_code.generate_numel_expr(name, tree)

            if not tree.is_reduction or self.inside_reduction:
                call_args.append(expr)
                arg_types.append(type(expr))

    def call_kernel(
        self, name: str, node: IRNode | None = None, deallocate_ws: bool = True
    ):
        wrapper = V.graph.wrapper_code
        wrapper.write_triton_header_once()
        _, call_args, _, arg_types = self.args.python_argdefs()
        self.add_numel_to_call_args(name, call_args, arg_types)

        for ws in self.args.workspace_args:
            wrapper.generate_workspace_allocation(ws)

        wrapper.generate_kernel_call(
            name,
            call_args,
            triton=True,
            arg_types=arg_types,
            triton_meta=self.triton_meta,
            inductor_meta=self.inductor_meta,
        )

        if deallocate_ws:
            self.deallocate_workspaces()

    def codegen_nan_check(self) -> None:
        wrapper = V.graph.wrapper_code
        _, call_args, arg_signatures, _ = self.args.python_argdefs()
        for arg, arg_signature in zip(call_args, arg_signatures):
            if isinstance(arg_signature, TensorArg):
                tensor_name = f"{self.kernel_name}: {arg}"
                wrapper.codegen_nan_assert(arg, tensor_name)

    def create_cse_var(self, *args, **kwargs) -> TritonCSEVariable:
        return TritonCSEVariable(*args, **kwargs)

    def codegen_iteration_ranges_entry(self, entry: IterationRangesEntry):
        line = f"{entry.name} = {self.kexpr(self.rename_indexing(entry.expr))}"

        # mix order reduction introduces an extra loop across the x
        # dimension
        if entry.root.is_loop or (self.mix_order_reduction and entry.prefix == "x"):
            self.indexing_code.writeline(line)
        else:
            # lift non-reduction stores outside loop
            self.body.writeline(line)

    def index_dtype_suffix(self) -> str:
        """Return the suffix that casts an int32 tl.arange to the index dtype."""
        return f".to({self.index_dtype})" if self.index_dtype != "tl.int32" else ""

    def iteration_ranges_ranges_code(self, entry: IterationRangesRoot) -> str:
        if entry.tensor_dim is None:
            raise AssertionError("entry.tensor_dim must not be None")
        size = self.indexing_size_str(entry.tensor_dim)
        # For batch matmul, we always set the Z0_BLOCK=1.
        # In this case, we found not broadcasting tl.arange(0, Z0_BLOCK) is faster.
        if (
            self.is_native_matmul
            and entry.tensor_dim == 0
            and self.triton_tensor_ndim() == 4
        ):
            size = ""
        suffix = self.index_dtype_suffix()
        if (
            self.cooperative_reduction
            and self.persistent_reduction
            and entry.is_reduction
        ):
            suffix = f"{suffix} + rsplit_start"
        return f"tl.arange(0, {self.kexpr(entry.block_size())}){size}{suffix}"

    def iteration_ranges_scalar_code(
        self, entry: IterationRangesRoot, value: str
    ) -> str:
        index_dtype = self.index_dtype
        ndim = self.triton_tensor_ndim()
        size = [1] * ndim
        return f"tl.full({size}, {value}, {index_dtype})"

    def iteration_ranges_get_pid(self, entry: IterationRangesRoot) -> str:
        z_prefixes = get_z_prefixes(self.numels)
        if len(z_prefixes) > 1 and is_z_prefix(entry.prefix):
            pid = "tl.program_id(2)"
            for prefix in z_prefixes[:-1]:
                blocks = f"tl.cdiv({prefix}numel, {prefix.upper()}BLOCK)"
                if prefix == entry.prefix:
                    return f"({pid} % {blocks}).to({self.index_dtype})"
                pid = f"({pid} // {blocks})"
            return f"{pid}.to({self.index_dtype})"
        if entry.grid_dim is None:
            raise AssertionError("entry.grid_dim must not be None")
        key = f"tl.program_id({entry.grid_dim})"
        # y_grid has a limit, so express it in terms of y and z in case of overflow.
        # Overflow can use the Z launch axis only when no logical Z tile uses it.
        if self.needs_yz_grid_overflow(entry):
            # For ynumel larger than max_ygrid, we need to use zdim.
            # For each z dimension, there are tl.num_programs(1) yblocks which is passed by grad(x,y,z).
            # So, we need to add tl.program_id(z) * tl.num_programs(y) *YBLOCK to get the correct yoffset.
            key = f"({key} + tl.program_id({entry.grid_dim + 1}) * tl.num_programs({entry.grid_dim}))"

        # For batched matmul, we intentionally remap program_id axes so that the
        # batch dimension is placed on CUDA gridDim.x (the fastest-varying launch axis).
        # - gridDim.x scales to much larger sizes than gridDim.z (limited to 65536 in CUDA)
        if self._use_reversed_bmm_grid():
            reversed_pid_map = {0: 2, 1: 1, 2: 0}
            key = f"tl.program_id({reversed_pid_map[entry.grid_dim]})"
        elif self._use_xpu_native_matmul_l2_swizzle() and entry.grid_dim in (0, 1):
            key = "_nm_pid_n" if entry.grid_dim == 0 else "_nm_pid_m"

        pid = entry.pid_cache.get(key, key)
        if self.index_dtype != "tl.int32":
            return f"{pid}.to({self.index_dtype})"
        return pid

    def needs_yz_grid_overflow(self, entry: IterationRangesRoot) -> bool:
        # Combo kernels use flattened dispatch where y_pid_offset is computed
        # from the flattened pid, so YZ overflow is not needed
        if self.is_combo_kernel and self.per_subkernel_blocks:
            return False
        return (
            entry.grid_dim == 1
            and not entry.has_zdim
            and not self.cooperative_reduction
            and not V.graph.sizevars.statically_known_leq(entry.numel, get_max_y_grid())
        )

    def max_block(self, prefix: str) -> int:
        block = f"{prefix.upper()}BLOCK"
        if self.fixed_config and block in self.fixed_config:
            return self.fixed_config[block]
        return get_max_block(prefix, TRITON_MAX_BLOCK)

    def _has_constant_mask(self, tree: IterationRangesRoot) -> bool:
        if not tree.supports_constant_mask():
            return False

        if self.is_native_matmul:
            # tl.dot requires the shape to be >= 16,
            # so when matmul shape is smaller than 16, we always keep the mask.
            if V.graph.sizevars.statically_known_lt(tree.numel, 16):
                return False

        if not self.optimize_mask:
            return False

        if self.fixed_config and f"{tree.prefix.upper()}BLOCK" in self.fixed_config:
            if self.fixed_config[f"{tree.prefix.upper()}BLOCK"] == 1:
                return True
        elif not self.is_combo_kernel:
            if (
                V.graph.sizevars.statically_known_equals(tree.numel, 1)
                and not (tree.is_reduction and self.persistent_reduction)
                and not (self.mix_order_reduction and tree.prefix == "x")
            ):
                return True

        # Masks are superfluous if numel is a multiple of BLOCK
        # (We use the fact that BLOCK is required by triton to be a power of 2)
        if tree.is_reduction and self.persistent_reduction:
            max_block = self._get_persistent_reduction_block(tree.numel)
            # Triton's auto-tuner can map a full hardware warp along the
            # reduction axis.  When RBLOCK < warp_size the excess lanes
            # would execute out-of-bounds global loads.  This results in
            # faults on AMD hardware.  Keep the dynamic mask so that all
            # hardware stays correct.
            device = V.graph.get_current_device_or_throw()
            warp_size = get_warp_size(device)
            if isinstance(max_block, int) and max_block < warp_size:
                return False
        elif tree.prefix == "x" and self.no_x_dim:
            max_block = 1
        else:
            max_block = self.max_block(tree.prefix)

        if tree.is_reduction and self.cooperative_reduction:
            max_block = max_block * self.max_rsplit()
        if tree.prefix == "x" and self.mix_order_row_groups > 1:
            # A step of XBLOCK rows, G apart, stays in bounds only if XBLOCK divides B.
            # Unless fixed, XBLOCK is a power of 2 at most TRITON_MAX_MIX_ORDER_XBLOCK.
            xblock = max_block if self.fixed_config else TRITON_MAX_MIX_ORDER_XBLOCK
            max_block = xblock * self.mix_order_row_groups

        # [Note: Constant mask optimisation]
        # Optional optimization: if block divides numel exactly, we will
        # never need to do a masked load to handle stragglers at the end.
        # If this tree is for the y dimension, we should only use a constant
        # mask if it can be guaranteed that:
        # 1. (ynumel / YBLOCK) < max_ygrid or
        # 2. (ynumel / YBLOCK) % max_ygrid == 0
        # Because YBLOCK is not constant, use a conservative heuristic:
        # only use a constant mask if ynumel < max_ygrid.
        # It's faster to avoid masking at all.  But it is sound to always
        # mask.
        if V.graph.sizevars.statically_known_multiple_of(tree.numel, max_block):
            return (
                tree.grid_dim != 1
                or tree.has_zdim
                or V.graph.sizevars.statically_known_leq(tree.numel, get_max_y_grid())
            )

        return False

    def _has_constant_xmask(self) -> bool:
        xtree = self.range_trees[0]
        if xtree.prefix != "x":
            raise AssertionError(f"expected xtree prefix 'x', got {xtree.prefix!r}")
        return self._has_constant_mask(xtree)

    def filter_masks(self, mask_vars: OrderedSet[str]) -> None:
        for tree in self.range_trees:
            if self._has_constant_mask(tree):
                mask_vars.discard(tree.mask_name())

        mask_vars.discard("None")

    @cache_on_self
    def get_reduction_prefixes(self) -> list[str]:
        return [tree.prefix for tree in self.range_trees if tree.is_reduction]

    def codegen_reduction_numels(self, buffer: IndentedBuffer) -> None:
        """
        Generates code that flattens ND reduction numels, block sizes, etc. into 1D.
        """
        # rnumel = r0_numel * ... * r(n-1)_numel
        reduction_trees = [tree for tree in self.range_trees if tree.is_reduction]
        rnumel = " * ".join(sorted(f"{tree.prefix}numel" for tree in reduction_trees))
        buffer.splice(f"rnumel = {self.kexpr(rnumel)}")

        # RBLOCK = R0_BLOCK * ... * R(N-1)_BLOCK
        rn_blocks = [
            TritonSymbols.get_block_size(tree)
            for tree in self.range_trees
            if tree.is_reduction
        ]
        rblock = sympy_product(rn_blocks)
        buffer.splice(f"RBLOCK: tl.constexpr = {self.kexpr(rblock)}")

    def _get_reduction_symbols(self, suffix: str, **kwargs) -> list[sympy.Symbol]:
        """
        Helper to initialize symbols like rn_numel, rn_base, etc.
        """
        rn_prefixes = self.get_reduction_prefixes()
        return [sympy.Symbol(f"{prefix}{suffix}", **kwargs) for prefix in rn_prefixes]

    @cache_on_self
    def _get_reduction_index_coeffs(self) -> list[sympy.Expr]:
        """
        Compute coefficients to convert ND reduction indices to linear indices.
        For example:
          rindex = r0_index * r1_numel * ... * rn_numel + ... + rn_index.
        """
        rn_prefixes = self.get_reduction_prefixes()
        rn_numels = self._get_reduction_symbols("numel", integer=True, positive=True)
        return [
            sympy_product(rn_numels[idx + 1 :]) for idx in range(len(rn_prefixes) - 1)
        ] + [sympy.Integer(1)]

    def _flatten_reduction_indices(self, multi_inds: list[sympy.Expr]) -> sympy.Expr:
        """
        Compute linear reduction indices from N dimensional ones.
        """
        coeffs = self._get_reduction_index_coeffs()
        return sympy_dot(coeffs, multi_inds)

    def codegen_reduction_indices(self, buffer: IndentedBuffer) -> None:
        """
        Generates code that converts ND reduction indices into linear indices.
        """
        # Gather relevant numels, indices, etc.
        rn_offsets = self._get_reduction_symbols(
            "offset", integer=True, nonnegative=True
        )
        rn_inds = self._get_reduction_symbols("index", integer=True, nonnegative=True)

        # Compute roffset and rindex.
        roffset = self._flatten_reduction_indices(rn_offsets)
        buffer.splice(f"roffset = {self.index_to_str(roffset)}")
        rindex = self._flatten_reduction_indices(rn_inds)
        buffer.splice(f"rindex = {self.index_to_str(rindex)}")

    def _codegen_named_constant(
        self, sym: sympy.Symbol, expr: sympy.Expr, constexpr: bool
    ) -> None:
        """Emit a loop-invariant named constant at kernel-function scope."""
        name = str(sym)
        annotation = ": tl.constexpr" if constexpr else ""
        line = f"{name}{annotation} = {self.index_to_str(expr)}"
        existing = self._named_constants.get(name)
        if existing is not None:
            if existing != line:
                raise AssertionError(
                    f"conflicting definitions for named constant {sym}"
                )
            return
        self._named_constants[name] = line
        self._named_constant_defs.writeline(line)

    def iteration_ranges_codegen_header(
        self,
        entry: IterationRangesRoot,
        code: IndentedBuffer,
    ) -> None:
        if entry.has_custom_codegen_header():
            if (
                self.cooperative_reduction
                and self.persistent_reduction
                and entry.is_reduction
            ):
                raise AssertionError(
                    "derived reduction roots do not support cooperative reductions"
                )
            # Derived indices may be loop-local, but their shape constants are not.
            for sym, expr, constexpr in entry.named_constants():
                self._codegen_named_constant(sym, expr, constexpr)
            code.writeline(
                f"{entry.name} = {self.index_to_str(entry.block_offset())} + "
                f"{self.iteration_ranges_ranges_code(entry)}"
            )
            code.writeline(
                f"{entry.mask_name()} = {entry.name} < {self.index_to_str(entry.numel)}"
            )
            return

        x = entry.prefix
        if entry.is_loop:
            code.writeline(f"{entry.name} = {x}offset + {x}base")
        elif entry.grid_dim is None:
            # no need to "{x}offset = "
            code.writeline(f"{entry.name} = {self.iteration_ranges_ranges_code(entry)}")
            code.writeline(f"{x}offset = 0")
        else:
            row_groups = self.mix_order_row_groups if x == "x" else 1
            if entry.tensor_dim is not None:
                # The rows of a mix-order row group are G apart.
                row_stride = f"{row_groups} * " if row_groups > 1 else ""
                ranges = self.iteration_ranges_ranges_code(entry)
                line = f"{x}offset + {row_stride}{ranges}"
            else:
                line = self.iteration_ranges_scalar_code(entry, f"{x}offset")

            pid = self.iteration_ranges_get_pid(entry)
            block_size = (
                f"{x.upper()}BLOCK" if not self.mix_order_reduction else "RSPLIT_SIZE"
            )
            offset = f"{pid} * {block_size}"
            if row_groups > 1:
                # Program pid visits row group pid % G in split pid // G.
                offset = (
                    f"(({pid}) // {row_groups}) * RSPLIT_SIZE * {row_groups}"
                    f" + ({pid}) % {row_groups}"
                )
            self._maybe_emit_xpu_mm_swizzle(code)
            code.writelines(
                [
                    f"{x}offset = {offset}",
                    f"{entry.name} = {line}",
                ]
            )
        if self._has_constant_mask(entry):
            code.writeline(self.create_constant_mask(entry))
        elif not (x == "x" and self.mix_order_reduction):
            # mix order reduction should generate xmask inside the loop
            code.writeline(f"{entry.mask_name()} = {entry.name} < {x}numel")


class FusedUserDefinedTritonKernel(TritonKernel):
    """
    When fusing a user-defined triton kernel with epilogues, we use this class to generate the modified triton kernel source
    """

    def __init__(
        self,
        tiling: dict[str, sympy.Expr],
        features: SIMDKernelFeatures,
        scheduler_node: FusedExternTritonKernelSchedulerNode,
    ) -> None:
        super().__init__(
            tiling,
            features=features,
            min_elem_per_thread=0,
            optimize_mask=True,
            fixed_config=None,
            hint_override=None,
            is_combo_kernel=False,
        )
        self.scheduler_node = scheduler_node
        if not isinstance(
            self.scheduler_node.kernel_node.node, ir.UserDefinedTritonKernel
        ):
            raise AssertionError(
                f"expected UserDefinedTritonKernel, got {type(self.scheduler_node.kernel_node.node)}"
            )
        self.ir_node: ir.UserDefinedTritonKernel = self.scheduler_node.kernel_node.node
        if not self.ir_node.can_fuse_epilogue():
            raise AssertionError("ir_node epilogue must be fusable")

        # must be true because `self.ir_node.can_fuse_epilogue()`
        if len(self.ir_node.kernel_stores.stores) != 1:
            raise AssertionError(
                f"expected 1 store, got {len(self.ir_node.kernel_stores.stores)}"
            )
        self.original_stored_expr = ast.unparse(
            self.ir_node.kernel_stores.stores[0].store_value_node
        )
        self.original_stored_expr = self.original_stored_expr.replace("\n", "")

    def load(self, name: str, index: sympy.Expr) -> TritonCSEVariable:
        # must be true because `self.ir_node.can_fuse_epilogue()`
        if len(self.ir_node.mutable_args) != 1:
            raise AssertionError(
                f"expected 1 mutable arg, got {len(self.ir_node.mutable_args)}"
            )
        if name == self.ir_node.mutable_args[0].get_name():
            # when the fused epilogue nodes tries to load the mutated buffer
            # we replace the load with the expression stored by the user kernel
            loaded_expr = self.original_stored_expr
            indexing = self.indexing(index)
            dtype = V.graph.get_dtype(name)
            if indexing.expand_shape:
                shape = indexing.expand_shape
            else:
                shape = TritonSymbols.get_block_shape(indexing.index)
            result_var = self.cse.generate(
                self.loads, loaded_expr, dtype=dtype, shape=shape
            )
            return result_var
        else:
            # The scheduler should prevent this.
            raise AssertionError(
                f"Epilogue attempted to load from '{name}'. "
                "Inductor indexing variables are not defined in user kernel scope. "
            )

    def store(
        self, name: str, index: sympy.Expr, value: CSEVariable, mode: StoreMode = None
    ) -> None:
        if not isinstance(self.scheduler_node.fused_epilogue.node, ir.ComputedBuffer):
            raise AssertionError(
                f"expected ComputedBuffer, got {type(self.scheduler_node.fused_epilogue.node)}"
            )
        if name == self.scheduler_node.fused_epilogue.node.get_name():
            # when the fused epilogue nodes tries to store to its destination buffer
            # we remember this expr and then later replace it into the `tl.store` call of the original kernel
            layout = self.scheduler_node.fused_epilogue.node.layout
            if not isinstance(layout, ir.Layout):
                raise AssertionError(f"expected ir.Layout, got {type(layout)}")
            store_dtype = layout.dtype
            self.new_store_cse_var = self.cse.generate(
                self.compute,
                f"{value}.to({triton_store_type(store_dtype)})",
                dtype=store_dtype,
                shape=value.shape,
            )
        else:
            raise AssertionError(
                f"Epilogue attempted to store to '{name}'. "
                "Inductor indexing variables are not defined in user kernel scope. "
            )

    # returns a str which is the src code of a modified version of the user kernel that includes the epilogues
    def codegen(self) -> str:
        with self:
            index_vars = self.split_and_set_ranges(
                self.scheduler_node.fused_epilogue.get_ranges()
            )
            self.scheduler_node.fused_epilogue.codegen(index_vars)

        # Generate a new AST where the store value expr is replaced with the new value
        new_ast = copy.deepcopy(self.ir_node.kernel_ast)
        from torch._higher_order_ops.triton_kernel_wrap import (
            identify_triton_stores,
            identify_triton_stores_from_ast,
        )

        # avoid redundant cache entry of new_ast
        kernel_stores = identify_triton_stores_from_ast(new_ast)
        if len(kernel_stores.stores) != 1:
            raise AssertionError(f"expected 1 store, got {len(kernel_stores.stores)}")

        new_store_value_node = ast.Name(self.new_store_cse_var.name)

        def _replace_arg(
            call_node: ast.Call,
            arg_name: str,
            positional_index: int,
            new_arg,
        ):
            if len(call_node.args) > positional_index:
                call_node.args[positional_index] = new_arg

            # Check keyword args
            for keyword in call_node.keywords:
                if keyword.arg == arg_name:
                    keyword.value = new_arg

        _replace_arg(
            kernel_stores.stores[0].store_node, "value", 1, new_store_value_node
        )

        src_with_store_replaced = ast.unparse(new_ast)

        # then, we need to inject the additional `load` and `compute` lines generated when we `codegen` the epilogue nodes

        src_lines = src_with_store_replaced.splitlines()

        # identify the store again, because the previous parse-modify-unparse could've change its location
        kernel_stores = identify_triton_stores(src_with_store_replaced)
        # python ast lineno is 1-indexed
        store_line_index = kernel_stores.stores[0].store_node.lineno - 1

        indentations = " " * kernel_stores.stores[0].store_node.col_offset

        load_lines = [indentations + l for l in self.loads.get_lines_ref()]
        compute_lines = [indentations + l for l in self.compute.get_lines_ref()]

        new_src_lines = (
            src_lines[:store_line_index]
            + load_lines
            + compute_lines
            + src_lines[store_line_index:]
        )
        return "\n".join(new_src_lines)


def template_reduction_epilogue_supported(
    template: ir.TemplateBuffer,
    epilogue_nodes: Sequence[BaseSchedulerNode],
) -> bool:
    """Whether a Triton template can host epilogue_nodes, including reductions,
    given an output tile that fits them (see tile_fits_reduction_epilogue)."""
    if not (
        config.triton.template_reduction_epilogue
        and isinstance(template, ir.TritonTemplateBuffer)
        and len(template.get_size()) == 2
        # Only bf16 and fp16 outputs are tested.
        and template.get_dtype() in (torch.bfloat16, torch.float16)
        # The JIT cpp wrapper can't import the Blackwell template's source
        # (its docstring ends the wrapper's string literal).
        and not V.graph.cpp_wrapper
    ):
        return False
    m, n = template.get_size()
    # Dynamic sizes are untested: the Blackwell template specializes them.
    if not (isinstance(m, sympy.Integer) and isinstance(n, sympy.Integer)):
        return False
    if template.get_stride() != [n, 1]:
        return False
    # Arg reductions can lower to a multi-result tl.reduce, which
    # automatic warp specialization rejects.
    return not any(
        isinstance(node.node, ir.ComputedBuffer)
        and node.node.get_reduction_type() in ARG_REDUCTION_TYPES
        for node in epilogue_nodes
        if node.is_reduction()
    )


class TritonScheduling(SIMDScheduling):
    """Scheduling backend for Triton kernel code generation."""

    supports_sub_parent_epilogue = True
    kernel_type: type[Any] = TritonKernel
    backend_features = OrderedSet(
        [
            BackendFeature.FOREACH,
            BackendFeature.BUCKETIZE,
            BackendFeature.INDIRECT_INDEXING,
            BackendFeature.INPLACE_BUFFERS,
            BackendFeature.MASKED_SCATTER_WITH_INDEX,
            BackendFeature.MIX_ORDER_REDUCTION,
            BackendFeature.ONLINE_SOFTMAX,
            BackendFeature.SCAN,
            BackendFeature.SORT,
            BackendFeature.TRITON_TEMPLATES,
            BackendFeature.TUPLE_REDUCTION,
        ]
    )

    def __init__(self, scheduler: Scheduler | None) -> None:
        super().__init__(scheduler)
        if scheduler is None or not hasattr(scheduler, "nodes"):
            return
        for node in scheduler.nodes:
            if isinstance(node, (SchedulerNode, FusedSchedulerNode)):
                node.debug_device_str = debug_triton_code

    @classmethod
    def get_backend_features(cls, device: torch.device):
        if (
            config.triton.cooperative_reductions
            or config.triton.force_cooperative_reductions
        ):
            return OrderedSet(
                [*cls.backend_features, BackendFeature.REDUCE_TO_SINGLE_ELEMENT]
            )
        return cls.backend_features

    def can_fuse_template_reduction_epilogue(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """Row reductions over a row-major template output, when some template
        choice stores output tiles they fit. See
        TritonTemplateKernel.codegen_tile_reduction_epilogue."""
        template = node1.get_template_node()
        if not isinstance(template, ir.TritonTemplateBuffer):
            return False
        epilogue = ir.ReductionEpilogue(node1, node2)
        if (
            isinstance(template, ir.MultiTemplateBuffer)
            and template.make_kernel_render is None
        ):
            return any(
                c.supports_reduction_epilogue(epilogue)
                for c in template.choices
                if isinstance(c, ir.TritonTemplateCallerBase)
            )
        return epilogue.triton_supported and epilogue.triton_tile_fits(
            template.output_tile
        )

    def codegen_comment(self, node_schedule, kernel_name=None):
        wrapper = V.graph.wrapper_code
        origins, _detailed_origins = get_kernel_metadata(node_schedule, wrapper)
        if origins:
            wrapper.make_comment(origins)

        if config.debug_fusion:
            from torch._inductor.scheduler import (
                BaseSchedulerNode,
                ForeachKernelSchedulerNode,
            )

            if not any(
                isinstance(n, ForeachKernelSchedulerNode) for n in node_schedule
            ):
                # We probably should look what are the nodes inside a foreach
                # schedule node
                node_names = [
                    n.get_name()
                    for n in node_schedule
                    if isinstance(n, BaseSchedulerNode)
                ]
                wrapper.make_comment(
                    f"{wrapper.comment} Fused node name list: {', '.join(node_names)}"
                )

        if kernel_name:
            debug_handle = set_kernel_post_grad_provenance_tracing(
                node_schedule,  # type: ignore[arg-type]
                kernel_name,
            )
            wrapper.write_provenance_debug_handle(kernel_name, debug_handle)

    def _emit_kernel_to_wrapper(
        self,
        wrapper,
        kernel,
        src_code,
        kernel_name,
        subs_name,
        node_schedule,
        kernel_path,
        get_kernel_metadata,
    ):
        """Emit kernel to wrapper, with support for external template handlers."""
        # External template handlers (e.g. Helion) can override kernel emission
        if kernel.emit_kernel_override(
            wrapper,
            src_code,
            kernel_name,
            node_schedule,
            kernel_path,
            get_kernel_metadata,
        ):
            return  # External handler handled it

        current_device = V.graph.get_current_device_or_throw()

        # A string-form wrapper's (C++, FX) async_compile.triton literal is this dedented,
        # stripped source; the eager submission must be the same bytes so CompiledTritonKernels
        # (keyed on the exact string) hits at wrapper time instead of compiling the
        # kernel twice and overwriting the same cache file.
        src_code = "\n" + textwrap.dedent(src_code).strip() + "\n"
        optional = (
            config.triton.autotune_tensor_descriptor != "off"
            and isinstance(kernel, SIMDKernel)
            and kernel.optional
        )
        if (
            optional or not wrapper.defines_triton_kernels_as_code()
        ) and async_compile.use_process_pool():
            # The process pool is warm, we can shell out to workers right away. This
            # allows us to save the result in async_compile.CompiledTritonKernels,
            # so that the second time we call async_compile.triton, we do no work.
            if optional:
                async_compile.triton(subs_name, src_code, optional=True)
            else:
                async_compile.triton(subs_name, src_code)

        # compile-on-one-rank: the artifact may be built on one machine and run on
        # another, so the wrapper must not embed an absolute cache path (it carries the
        # building user's name). Relative to the cache root it still locates the file.
        from torch.fx.experimental.proxy_tensor import _coor_enabled

        if _coor_enabled() and kernel_path:
            from torch._inductor.runtime.cache_dir_utils import cache_dir

            kernel_path = os.path.relpath(kernel_path, cache_dir())
        metadata_comment = f"# kernel path: {kernel_path}"
        origins, detailed_origins = get_kernel_metadata(node_schedule, wrapper)
        metadata_comment += "\n" + origins + "\n" + detailed_origins
        emit_kwargs: dict[str, Any] = {"optional": True} if optional else {}
        wrapper.emit_triton_kernel_definition(
            kernel_name,
            subs_name,
            src_code,
            current_device.type,
            metadata=metadata_comment,
            # A template is built with its one config already.
            pin_config=not isinstance(
                kernel, torch._inductor.select_algorithm.TritonTemplateKernel
            ),
            **emit_kwargs,
        )

    def define_kernel(self, src_code, node_schedule, kernel):
        wrapper = V.graph.wrapper_code
        if src_code in wrapper.src_to_kernel:
            kernel_name = wrapper.src_to_kernel[src_code]
        else:
            fused_name = (
                get_fused_kernel_name(node_schedule, config.triton.descriptive_names)
                if config.triton.descriptive_names
                else ""
            )
            if fused_name:
                fused_name = V.choices.customize_fused_kernel_name(fused_name, src_code)
            kernel_category = get_kernel_category_by_source_code(src_code)[:3]
            version = kernel.dual_index_dtype_version
            kernel_name = "_".join(
                ["triton", kernel_category, fused_name]
                + ([version] if version else [])
                + [wrapper.next_kernel_suffix()]
            )
            if config.aot_inductor.model_name_for_generated_files:
                # When AOTI compiles multiple submodules, we need to use the model name to
                # distinguish kernel related symbols.
                kernel_name = f"{config.aot_inductor.model_name_for_generated_files}_{kernel_name}"

            # use the original src_code as the key
            wrapper.src_to_kernel[src_code] = kernel_name
            subs_name = kernel_name if config.triton.unique_kernel_names else "triton_"

            # DESCRIPTIVE_NAME is used for profiling purposes; it shows the full kernel name
            # even when unique_kernel_names is turned off. Meanwhile, KERNEL_NAME is sometimes set
            # to "triton_" to maximize caching opportunities (when unique_kernel_names = False).
            src_code = src_code.replace(str(Placeholder.DESCRIPTIVE_NAME), kernel_name)
            src_code = src_code.replace(str(Placeholder.KERNEL_NAME), subs_name)

            # TODO(voz): Ostensibly, we should not need this. But there are cases where C++ codegen does
            # not use BracesBuffer, so we have no good indicator of a C++ buffer atm.
            src_code = src_code.replace("#pragma CMT", "#")

            _basename, _, kernel_path = get_path(code_hash(src_code.strip()), "py")

            self._emit_kernel_to_wrapper(
                wrapper,
                kernel,
                src_code,
                kernel_name,
                subs_name,
                node_schedule,
                kernel_path,
                get_kernel_metadata,
            )

            # log kernel metadata for offline analysis.
            # E.g. one can find all unaligned inner reduction and check if
            # padding helps with the perf kernel by kernel.
            if metrics.is_metric_table_enabled("kernel_metadata"):
                metrics.log_kernel_metadata(kernel_name, kernel_path, src_code)

        return kernel_name

    def benchmark_fused_nodes(self, nodes, n_spills_threshold=8) -> tuple[float, str]:
        """
        Benchmark fused list of nodes and return the execution time
        in milliseconds on randomly generated inputs.
        """
        src_code = self.generate_kernel_code_from_nodes(nodes, benchmark_kernel=True)
        mod = PyCodeCache.load(src_code)
        return self.benchmark_codegened_module(
            mod, n_spills_threshold, node_names=OrderedSet(n.get_name() for n in nodes)
        )

    def benchmark_codegened_module(
        self,
        mod,
        n_spills_threshold=8,
        node_names: OrderedSet[str] | None = None,
        skip_perf_cache: bool = False,
    ) -> tuple[float, str]:
        """Benchmark an already compiled module.

        skip_perf_cache: don't serve the result from the .kernel_perf memo. Callers that
        need the autotuned winner in mod.triton_.launchers (not just the timing) must set
        this, since a perf-cache hit returns before the autotuner ever runs.
        """
        device_interface = get_interface_for_device(V.graph.device_type)
        with (
            preserve_rng_state(),
            device_interface.device(V.graph.get_current_device_or_throw()),  # type: ignore[attr-defined]
            triton_heuristics.disable_caching_autotuner_plugins(),
        ):
            ms = None

            def cache_file_path():
                if mod.__file__ is None:
                    raise AssertionError("mod.__file__ must not be None")
                return os.path.splitext(mod.__file__)[0] + ".kernel_perf"

            def store_cache():
                path = cache_file_path()
                write_atomic(path, str(ms))

            def load_cache():
                path = cache_file_path()
                if os.path.exists(path):
                    with open(path) as fd:
                        return float(fd.read())
                return None

            node_names = (
                node_names if node_names is not None else OrderedSet(["unknown"])
            )
            log.debug(
                "kernel src code for %s written to: %s",
                node_names,
                mod.__file__,
            )
            if not skip_perf_cache:
                ms = load_cache()
                if ms is not None:
                    return ms, mod.__file__

            args = mod.get_args()
            call = mod.call
            wrapped_jit_function = mod.triton_
            # call once to trigger the compilation
            try:
                call(wrapped_jit_function.clone_args(*args)[0])
            except Exception as e:
                if config.triton.disallow_failing_autotune_kernels_TESTING_ONLY:
                    raise
                log.debug(
                    "Exception (%s) in compiling fused nodes %s",
                    e,
                    node_names,
                )
                ms = float("inf")
                store_cache()
                return ms, mod.__file__

            launchers = wrapped_jit_function.launchers
            if len(launchers) != 1:
                raise AssertionError(f"expected 1 launcher, got {len(launchers)}")
            # n_spills does not necessarily mean it's not profitable to fuse,
            # and sometimes it can be inaccurate
            if launchers[0].n_spills > n_spills_threshold:
                # skip benchmarking the kernel if there are register spills
                ms = float("inf")
            else:
                device = V.graph.get_current_device_or_throw()
                # We have to clone the inplace updated arguments to avoid earlier calls
                # generating out of range indices for later calls.
                ms = benchmarker.benchmark(
                    lambda: call(wrapped_jit_function.clone_args(*args)[0]),
                    device=device,
                )
                # overhead of cloning args gives bias for fusing the kernel
                # in the case of mutating/in-placeable second fusion
                # TODO - would be better as a hook in triton do_bench that reset
                # the input values between benchmarking
                if len(wrapped_jit_function.mutated_arg_names) > 0:
                    ms = ms - benchmarker.benchmark(
                        lambda: wrapped_jit_function.clone_args(*args),
                        device=str(device),
                    )

            log.debug(
                "The fused kernel for %s took %.3f ms to run",
                node_names,
                ms,
            )
            store_cache()
            return ms, mod.__file__

    def create_kernel_choices(  # type: ignore[override]
        self,
        kernel_features: SIMDKernelFeatures,
        kernel_args: list[Any],
        kernel_kwargs: dict[str, Any],
        *,
        allow_tma_variants: bool = False,
    ) -> list[TritonKernel]:
        is_scan = kernel_features.contains_op("scan")
        is_split_scan = is_scan and any(
            node.is_split_scan() for node in kernel_features.scheduler_nodes()
        )
        kernel_type: type[TritonKernel] = self.kernel_type
        if is_split_scan:
            from .triton_split_scan import TritonSplitScanKernel

            kernel_type = TritonSplitScanKernel

        if is_scan:
            # TODO(jansel): scan does not yet work with cooperative reductions
            kernel_kwargs["override_cooperative_reduction"] = False

        kernel_type.apply_feature_required_overrides(kernel_features, kernel_kwargs)

        kernel_kwargs = V.choices.triton_kernel_kwargs(
            kernel_type, kernel_features, kernel_args, kernel_kwargs
        )
        apply_grid_split_kernel_kwargs(kernel_features, kernel_kwargs)
        pins: list[dict[str, bool]] = []
        if config.triton.autotune_tensor_descriptor != "off":
            device = V.graph.get_current_device_or_throw()
            if device.type == "cuda":
                pins = self.tensor_descriptor_variant_pins(
                    DeviceProperties.create(device)
                )
        if pins:
            from .nv_universal_gemm.nv_universal_gemm_scheduling import (
                NVUniversalGemmScheduling,
            )

            # Every unmeasured kernel keeps pointer loads, including a multi_kernel pool built below.
            kernel_kwargs = {**kernel_kwargs, **pins[0]}
            previous_nodes = V.graph.scheduler.previous_nodes
            # Dynamic shapes cannot materialize host descriptors; PDL consumers need a single launch.
            if (
                not allow_tma_variants
                or is_scan
                or kernel_features.numel.free_symbols
                or kernel_features.reduction_numel.free_symbols
                # Small kernels see timing-noise picks without TMA gains.
                or V.graph.sizevars.statically_known_leq(
                    kernel_features.numel * kernel_features.reduction_numel, 2**23
                )
                or (
                    previous_nodes is not None
                    and NVUniversalGemmScheduling.is_pdl_enabled_template(
                        previous_nodes[-1]
                    )
                )
            ):
                pins = []
        kernel = kernel_type(*kernel_args, **kernel_kwargs)
        choices = self.add_multi_kernel_choices(kernel, kernel_args, kernel_kwargs)
        if len(choices) > 1 or not pins:
            return choices
        kernel._in_multi_kernel = True
        for pin in pins[1:]:
            variant = kernel_type(*kernel_args, **{**kernel_kwargs, **pin})
            variant._in_multi_kernel = True
            variant.optional = True
            # Shared, not copied: it fills during codegen, and MultiKernel needs identical call args.
            variant.must_keep_buffers = kernel.must_keep_buffers
            choices.append(variant)
        return choices

    @staticmethod
    def tensor_descriptor_variant_pins(
        device_props: DeviceProperties,
    ) -> list[dict[str, bool]]:
        pool = config.triton.autotune_tensor_descriptor
        if (
            pool not in ("auto", "all")
            or not config.triton.use_tensor_descriptor
            or not (config.max_autotune or config.max_autotune_pointwise)
            or not has_triton_stable_tma_api()
            or device_props.type != "cuda"
            or (
                device_props.major is None
                or device_props.major < 9
                or not config.assume_aligned_inputs
            )
            or config.deterministic_mode_enabled()
            or config.batch_invariant
            or config.triton.multi_kernel > 1
            or config.cpp_wrapper
            or config.fx_wrapper
        ):
            return []
        # Device-side TMA is opt-in under "all" (#187175, #188823).
        pins = [
            {"override_tensor_descriptor": False},
            {"override_tensor_descriptor": True, "override_host_side_tma": True},
        ]
        if pool == "all":
            pins.append(
                {"override_tensor_descriptor": True, "override_host_side_tma": False}
            )
        return pins

    def add_multi_kernel_choices(
        self,
        kernel: TritonKernel,
        kernel_args: list[Any],
        kernel_kwargs: dict[str, Any],
    ) -> list[TritonKernel]:
        kernels: list[TritonKernel] = [kernel]
        if not config.triton.multi_kernel:
            return kernels

        optional_persistent = kernel.persistent_reduction and not kernel_kwargs.get(
            "override_persistent_reduction"
        )
        optional_cooperative = kernel.cooperative_reduction and not kernel_kwargs.get(
            "override_cooperative_reduction"
        )
        if optional_persistent:
            kernels.append(
                self.kernel_type(
                    *kernel_args,
                    **kernel_kwargs,
                    override_persistent_reduction=False,
                )
            )
        if optional_cooperative:
            rnumel = kernel.features.reduction_numel
            # for larger sizes non-cooperative gets very slow
            if V.graph.sizevars.statically_known_leq(rnumel, 65536):
                kernels.append(
                    other := self.kernel_type(
                        *kernel_args,
                        **kernel_kwargs,
                        override_cooperative_reduction=False,
                    )
                )
                if optional_persistent and other.persistent_reduction:
                    kernels.append(
                        self.kernel_type(
                            *kernel_args,
                            **kernel_kwargs,
                            override_cooperative_reduction=False,
                            override_persistent_reduction=False,
                        )
                    )

        if len(kernels) > 1:
            for kernel2 in kernels:
                kernel2._in_multi_kernel = True
            for kernel2 in kernels[1:]:
                # Keep buffers needed by the non-persistent reduction so both kernels have the same arguments
                kernel2.must_keep_buffers = kernel.must_keep_buffers
            # persistent kernels must be generated last so must_keep_buffers works right
            kernels.sort(key=lambda k: k.persistent_reduction)
        return kernels

    @triton_heuristics.disable_caching_autotuner_plugins()
    def benchmark_combo_kernel(self, node_list, node_benchmark_results):
        """
        Benchmark combo kernel partitions and return total execution time.

        Generates kernel code for each partition and benchmarks them.
        Single-node partitions use benchmark_fused_nodes(), while multi-node
        partitions use the combo kernel benchmarking path.

        Returns (total_ms, total_clone_ms, file_list).
        """
        mod: ModuleType
        ms: float
        ms_clone: float

        def cache_file_path():
            if mod.__file__ is None:
                raise AssertionError("mod.__file__ must not be None")
            return os.path.splitext(mod.__file__)[0] + ".kernel_perf"

        def load_cache():
            path = cache_file_path()
            if os.path.exists(path):
                with open(path) as fd:
                    return tuple(float(e) for e in fd.read().split())
            return (None, None)

        def store_cache():
            path = cache_file_path()
            write_atomic(path, str(ms) + " " + str(ms_clone))

        total_ms, file_list = 0, []
        total_clone_ms: float = 0.0
        # Throwaway codegen below mutates these sets; swap in copies and restore
        # in the finally: speedup_by_combo_kernel swallows some benchmark
        # exceptions (Loop-carried-variable CompilationError) and continues
        # compiling with V.graph, so a plain restore-on-return leaks the copies.
        removed_buffers_orig = V.graph.removed_buffers
        inplaced_to_remove_orig = V.graph.inplaced_to_remove
        V.graph.removed_buffers = OrderedSet(removed_buffers_orig)
        V.graph.inplaced_to_remove = OrderedSet(inplaced_to_remove_orig)
        enable_autotune = config.combo_kernels_autotune > 0
        mixed_sizes = config.combo_kernel_allow_mixed_sizes > 0
        per_subkernel_blocks = config.combo_kernel_per_subkernel_blocks
        try:
            kernel_code_list = self.generate_combo_kernel_code(
                subkernel_nodes=node_list,
                custom_part_algorithm=True,
                enable_autotune=enable_autotune,
                mixed_sizes=mixed_sizes,
                only_gen_src_code=True,
                per_subkernel_blocks=per_subkernel_blocks,
            )

            # pyrefly: ignore [bad-assignment]
            for src_code, kernel, node_group in kernel_code_list:
                fused_node_lists = [node.get_nodes() for node in node_group]
                names = [n.get_name() for nodes in fused_node_lists for n in nodes]

                if len(node_group) == 1:
                    # Single-node partition: use cached benchmark results from speedup_by_combo_kernel
                    node_ms, path = node_benchmark_results[node_group[0]]
                    # Regular kernels have negligible clone overhead
                    total_ms += node_ms
                    total_clone_ms += 0
                    file_list.append(path)
                    continue

                if src_code is None:
                    raise AssertionError("src_code must not be None")
                src_code = src_code.replace(str(Placeholder.KERNEL_NAME), "triton_")
                mod = PyCodeCache.load(src_code)

                log.debug(
                    "kernel src code for %s written to: %s",
                    names,
                    mod.__file__,
                )
                ms, ms_clone = load_cache()
                if ms is not None:
                    total_ms += ms  # type: ignore[assignment]
                    total_clone_ms += ms_clone
                    file_list.append(mod.__file__)
                    continue

                args = mod.get_args()
                call = mod.call
                wrapped_jit_function = mod.triton_

                # call once to trigger the compilation
                call(wrapped_jit_function.clone_args(*args)[0])

                launchers = wrapped_jit_function.launchers
                if len(launchers) != 1:
                    raise AssertionError(f"expected 1 launcher, got {len(launchers)}")
                if launchers[0].n_spills > 0:
                    # skip benchmarking the kernel if there are register spills
                    ms = ms_clone = float("inf")
                else:
                    device = V.graph.get_current_device_or_throw()
                    # We have to clone the inplace updated arguments to avoid earlier calls
                    # generating out of range indices for later calls.
                    ms = benchmarker.benchmark(
                        lambda: call(wrapped_jit_function.clone_args(*args)[0]),
                        device=device,
                    )
                    ms_clone = benchmarker.benchmark(
                        lambda: wrapped_jit_function.clone_args(*args)[0],
                        device=device,
                    )

                log.debug(
                    "The fused kernel for %s took %.3f ms to run, %.3f ms to clone inputs",
                    OrderedSet(n.get_name() for n in node_group),
                    ms,
                    ms_clone,
                )
                store_cache()
                total_ms += ms
                total_clone_ms += ms_clone
                file_list.append(mod.__file__)
                args = call = wrapped_jit_function = None
                torch.accelerator.empty_cache()
        finally:
            V.graph.removed_buffers = removed_buffers_orig
            V.graph.inplaced_to_remove = inplaced_to_remove_orig
        return total_ms, total_clone_ms, file_list


class MTIATritonScheduling(TritonScheduling):
    """Triton scheduling for MTIA, whose memory addressing wants load/store
    indices affine in the loop variables."""

    backend_features = OrderedSet(
        [*TritonScheduling.backend_features, BackendFeature.PREFER_AFFINE_INDEXING]
    )


def debug_triton_code(node: BaseSchedulerNode) -> list[str]:
    lines = []
    multi_template = node.get_template_node()
    if not (
        multi_template is None or isinstance(multi_template, ir.MultiTemplateBuffer)
    ):
        raise AssertionError("multi_template must be None or a MultiTemplateBuffer")
    if multi_template and multi_template.make_kernel_render is None:
        lines.append(f"{node.get_name()} Unfinalized multi template buffer")
    else:
        from torch._inductor.codegen.cuda_combined_scheduling import (
            CUDACombinedScheduling,
        )
        from torch._inductor.codegen.xpu.xpu_combined_scheduling import (
            XPUCombinedScheduling,
        )

        device = node.get_device()
        if device is None:
            raise AssertionError("device must not be None")
        backend = node.scheduler.get_backend(device)
        if not isinstance(
            backend, (SIMDScheduling, CUDACombinedScheduling, XPUCombinedScheduling)
        ):
            raise AssertionError(
                f"Scheduling backend should be SIMD or CUDACombined when generating debug Triton strings, got: {type(backend)}"
            )

        with V.graph.set_current_device(device):
            # Don't increment kernel count when generating debug string.
            # This will confuse some unit tests that check the number of
            # generated kernels.
            old_generated_kernel_count = metrics.generated_kernel_count
            triton_code = backend.generate_kernel_code_from_nodes(
                node.get_nodes()
            ).strip()
            metrics.generated_kernel_count = old_generated_kernel_count

        lines.append(f"{node.get_name()} Triton code:")
        lines.append(textwrap.indent(triton_code, "    "))
    return lines
