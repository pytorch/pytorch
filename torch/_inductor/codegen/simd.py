# mypy: allow-untyped-defs
from __future__ import annotations

import collections
import contextlib
import copy
import dataclasses
import enum
import functools
import itertools
import logging
import math
import operator
import textwrap
from collections import Counter
from typing import Any, cast, Generic, NamedTuple, Self, TYPE_CHECKING
from typing_extensions import TypeVar
from unittest.mock import patch

import sympy

import torch
import torch._logging
import torch.utils._pytree as pytree
from torch._inductor import metrics
from torch._inductor.ir import MultiTemplateBuffer
from torch.fx.immutable_collections import immutable_dict
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, Identity, ModularIndexing
from torch.utils._sympy.numbers import is_infinite
from torch.utils._sympy.symbol import free_symbol_is_type, symbol_is_type, SymT

from ..._dynamo.utils import counters
from .. import config, ir, scheduler
from ..analyze_preserves_zero_mask import prologue_preserves_zero_mask
from ..codecache import code_hash, PyCodeCache
from ..dependencies import MemoryDep, StarDep, WeakDep


if TYPE_CHECKING:
    from collections.abc import Callable

    from ..ir import IRNode

from ..ops_handler import registered_pointwise_ops, WrapperHandler
from ..optimize_indexing import (
    convert_index_expr_to_value_expr,
    indexing_dtype_strength_reduction,
)
from ..runtime.coordinate_descent_tuner import CoordescTuner
from ..runtime.hints import DeviceProperties, InductorMeta
from ..runtime.runtime_utils import (
    ceildiv,
    green_text,
    last_power_of_2,
    next_power_of_2,
    yellow_text,
)
from ..runtime.tiling import (
    get_pointwise_prefixes,
    get_reduction_prefixes,
    get_z_prefixes,
    pointwise_prefixes,
    reduction_prefixes,
)
from ..scheduler import BaseSchedulerNode, BaseScheduling, WhyNoFuse
from ..shape_propagation import ShapePropagationOpsHandler
from ..utils import (
    _IntLike,
    cache_property_on_self,
    decompose_index,
    expr_fits_within_32bit,
    get_dtype_size,
    IndentedBuffer,
    is_affine_indexing,
    Placeholder,
    prefix_is_reduction,
    sympy_index_symbol,
    sympy_product,
    sympy_subs,
    unique,
)
from ..virtualized import ops, OpsWrapper, V
from .block_analysis import BlockPatternMatcher
from .common import (
    CSEVariable,
    index_prevent_reordering,
    InplacedBuffer,
    Kernel,
    PythonPrinter,
)
from .multi_kernel import (
    BenchmarkedMultiKernel,
    ConditionalMultiKernel,
    leaf_kernels,
    merge_launch_workspaces,
    MultiKernelBase,
    SizeHintMultiKernel,
)
from .simd_kernel_features import (
    DisableReduction,
    EnableReduction,
    NodeScheduleEntry,
    NodeScheduleMarker,
    SIMDKernelFeatures,
)


_MAX_INLINE_PRECOMPUTABLE_SIZE_EXPR_OPS = 64

# Stand-ins for the index dtype in a body generated once for both versions of a dual
# kernel (SIMDKernel.write_index_dtype_as_placeholder). Each version's source replaces
# them with its own index dtype (SIMDKernel.render_index_dtype):
# _INDEX_DTYPE with tl.int32 or tl.int64, and _INDEX_DTYPE_CAST with nothing or
# .to(tl.int64), the cast an int32 kernel leaves out.
_INDEX_DTYPE = "INDUCTOR_INDEX_DTYPE_NAME"
_INDEX_DTYPE_CAST = "INDUCTOR_INDEX_DTYPE_CAST"

# Note [Shared body for the int32 and int64 versions]
# With config.dual_index_dtype_shared_body, a dual kernel's body is generated once, and
# its int32 and int64 versions are both copies of that kernel
# (SIMDKernel.make_version_from_shared_body). The body writes placeholders where it
# needs the index dtype, and each version fills them in (SIMDKernel.render_index_dtype):
#     shared: tmp0 = (x1).to(INDUCTOR_INDEX_DTYPE_NAME)
#     int32:  tmp0 = (x1).to(tl.int32)
#     int64:  tmp0 = (x1).to(tl.int64)
#
# Values computed from the index, such as tmp0, are flagged
# (CSEVariable.index_dtype_derived), and the flag is propagated through
# _INDEX_DTYPE_AGNOSTIC_OPS, which cover the common index arithmetic. If a flagged value
# reaches any other op, or the body depends on the index dtype in another way, the
# int64 version is generated from the nodes instead, and the int32 version uses this
# body as it is; SIMDKernel.is_generated_body_reusable logs why.


if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from torch._inductor.codegen.triton import TritonCSEVariable, TritonKernel
    from torch._inductor.tiling_utils import CoalesceVarAnalysis


log = logging.getLogger(__name__)
perf_hint_log = torch._logging.getArtifactLogger(__name__, "perf_hints")

schedule_log = torch._logging.getArtifactLogger(__name__, "schedule")
fusion_log = torch._logging.getArtifactLogger(__name__, "fusion")


pexpr = PythonPrinter().doprint


def _is_prefix_size_symbol(symbol: sympy.Symbol) -> bool:
    if symbol_is_type(symbol, SymT.SIZE):
        return True
    if not symbol_is_type(symbol, SymT.UNBACKED_INT):
        return False
    return symbol in V.graph.input_symbols


def get_max_tiles(default: int = 2) -> int:
    max_tiles = torch._inductor.config.triton.max_tiles
    return max_tiles if max_tiles is not None else default


def _log_body_not_reusable(reason: str) -> None:
    """Log why the int64 version of a dual kernel does not reuse the body generated for
    its int32 version, and count it in
    counters["inductor"]["dual_index_dtype_separate_body"]."""
    counters["inductor"]["dual_index_dtype_separate_body"] += 1
    log.debug("dual_index_dtype_kernels: body not reused: %s", reason)


def apply_grid_split_kernel_kwargs(
    features: SIMDKernelFeatures, kernel_kwargs: dict[str, Any]
) -> None:
    """Make a split-as-grid kernel looped and non-cooperative, as SIMDKernel
    requires. Must run after any choices override of the kernel kwargs."""
    if (grid_split := features.get_grid_split()) is not None:
        kernel_kwargs["split_as_grid_reduction"] = grid_split
        kernel_kwargs["override_cooperative_reduction"] = False
        kernel_kwargs["override_persistent_reduction"] = False


@dataclasses.dataclass
class IterationRanges:
    """
    Each range tree represents multiple sets of iteration indexing
    in a single tiled dimension in the output kernel.

    If you have two loops ranges one (4, 3, 2) and another (4, 6),
    then the range tree will be:
            4 (i0)
        3 (i1)  6 (i3)
        2 (i2)
    Where i0 is shared between both loops, but then the split into
    different indexing vars.  All loop ranges must iterate over
    the same number of elements.
    """

    def __init__(
        self,
        name: str,
        var_list: list[sympy.Symbol],
        var_ranges: dict[sympy.Symbol, sympy.Expr],
        numel: sympy.Expr,
        prefix: str,
        *,
        kernel: SIMDKernel,
        divisor=sympy.S.One,
        length=sympy.S.One,
        root: IterationRangesRoot,
    ) -> None:
        super().__init__()
        self.name = name
        self.var_list = var_list
        self.var_ranges = var_ranges
        self.numel = numel
        self.prefix = prefix
        self.divisor = divisor
        self.length = length
        self.kernel = kernel
        self.root = root

    @property
    @cache_property_on_self
    def is_reduction(self) -> bool:
        return prefix_is_reduction(self.prefix)

    def symbol(self) -> sympy.Symbol:
        return sympy_index_symbol(self.name)


class IterationRangesRoot(IterationRanges):
    """
    Root of a iteration range tree that represents a single
    tiled dimension in the output kernel. It contains multiple
    sets of iteration represented with IterationRangesEntry.
    """

    def __init__(
        self,
        name: str,
        numel: sympy.Expr,
        prefix: str,
        index: int,
        kernel: SIMDKernel,
        pid_cache: dict[str, str] | None = None,
        *,
        is_loop: bool,
        tensor_dim: int | None,
        grid_dim: int | None,
        has_zdim: bool,
    ) -> None:
        if pid_cache is None:
            pid_cache = {}
        super().__init__(
            name=name,
            var_list=[],
            var_ranges={},
            numel=numel,
            prefix=prefix,
            kernel=kernel,
            root=self,
        )
        self.index = index
        # Store all the nodes in one flat list
        self.nodes: dict[sympy.Expr, IterationRangesEntry] = {}
        # This is for re-ordering program ID in triton mm template
        # pid_cache["tl.program_id(0)"] = pid_m
        self.pid_cache: dict[str, str] = pid_cache

        # True if the dimension is implemented as a single program looping over
        # the full dimension (currently only used for non-persistent reduction)

        if is_loop and not (self.is_reduction and grid_dim is None):
            raise AssertionError("loop ranges must be reduction with no grid_dim")
        self.is_loop = is_loop
        # Index of corresponding dimension on triton tensors
        self.tensor_dim = tensor_dim
        # Index of corresponding dimension in the triton grid
        self.grid_dim = grid_dim
        self.has_zdim = has_zdim

    def __repr__(self) -> str:
        return f"IterationRangesRoot({self.name!r}, {self.numel}, ...)"

    def block_size(self) -> sympy.Expr:
        return sympy.Symbol(f"{self.prefix.upper()}BLOCK", integer=True, positive=True)

    def block_size_str(self) -> str:
        return str(self.block_size())

    def block_offset(self) -> sympy.Expr:
        # iteration_ranges_codegen_header uses this to derive the tile-local
        # base index for the tree.
        return sympy.Symbol(f"{self.prefix}offset", integer=True, nonnegative=True)

    def mask_name(self) -> str:
        return f"{self.prefix}mask"

    def owns_mask(self, mask_var: str) -> bool:
        return mask_var == self.mask_name()

    def mask_shape(self, tensor_ndim: int) -> tuple[str, ...]:
        if self.tensor_dim is None:
            return ()

        shape = ["1"] * tensor_ndim
        shape[self.tensor_dim] = self.block_size_str()
        return tuple(shape)

    def supports_constant_mask(self) -> bool:
        return True

    def has_custom_codegen_header(self) -> bool:
        return False

    def named_constants(self) -> tuple[tuple[sympy.Symbol, sympy.Expr, bool], ...]:
        return ()

    def cache_clear(self) -> None:
        for node in self.nodes.values():
            node.cache_clear()

    def index_sym(self) -> sympy.Symbol:
        return sympy_index_symbol(f"{self.prefix}index")

    def lookup(self, divisor: sympy.Expr, length: sympy.Expr) -> IterationRangesEntry:
        """
        Lookup a given RangeTreeEntry, creating it if needed
        """
        if V.graph.sizevars.statically_known_equals(divisor * length, self.numel):
            expr = FloorDiv(self.index_sym(), divisor)
        else:
            expr = ModularIndexing(self.index_sym(), divisor, length)

        if expr not in self.nodes:
            node = IterationRangesEntry(
                f"{self.prefix}{next(V.kernel.iter_vars_count)}",
                divisor,
                length,
                expr,
                self,
            )
            V.kernel.range_tree_nodes[node.symbol()] = node
            self.var_list.append(node.symbol())
            self.var_ranges[node.symbol()] = length
            self.nodes[expr] = node
        return self.nodes[expr]

    def full_range(self) -> IterationRangesEntry:
        """Return the canonical entry for this root's unsplit logical index.

        This is ``lookup(1, numel)``, so the entry is interned in
        ``range_tree_nodes`` just like split entries.
        """
        return self.lookup(sympy.S.One, self.numel)

    def construct_entries(
        self, lengths: list[sympy.Expr]
    ) -> list[IterationRangesEntry]:
        divisor = sympy.S.One
        itervars = []
        for length in reversed(lengths):
            itervars.append(self.lookup(divisor, length))
            divisor = divisor * length
        return [*reversed(itervars)]

    def construct(self, lengths: list[sympy.Expr]) -> list[sympy.Symbol]:
        return [e.symbol() for e in self.construct_entries(lengths)]

    def vars_and_sizes(
        self, index: sympy.Expr
    ) -> tuple[list[sympy.Symbol], list[sympy.Expr]]:
        """Figure out vars from this tree used in index"""

        def get_sort_key(x: IterationRangesEntry) -> tuple[int, bool]:
            """
            Gets the key for sorting nodes. When two nodes have the
            same divisor, the node with length as 1 should be handled
            first so the current divisor is not changed after multiplied
            node.length. Returns `not length_is_one_hint` for ascending
            sort.
            """
            divisor_hint = V.graph.sizevars.optimization_hint(x.divisor)
            length_is_one_hint = V.graph.sizevars.optimization_hint(x.length) == 1
            return (divisor_hint, not length_is_one_hint)

        nodes = [V.kernel.range_tree_nodes.get(s) for s in index.free_symbols]
        nodes = [n for n in nodes if n and n.root is self]
        nodes.sort(key=lambda x: get_sort_key(x))
        divisor = sympy.S.One
        index_vars = []
        sizes = []

        def add(node):
            nonlocal divisor
            index_vars.append(node.symbol())
            sizes.append(node.length)
            divisor = divisor * node.length

        for node in nodes:
            if not V.graph.sizevars.statically_known_equals(node.divisor, divisor):
                # fill in unused index var
                add(self.lookup(divisor, FloorDiv(node.divisor, divisor)))
                divisor = node.divisor
            add(node)
        if not V.graph.sizevars.statically_known_equals(self.numel, divisor):
            # fill in unused index var
            add(self.lookup(divisor, FloorDiv(self.numel, divisor)))

        return [*reversed(index_vars)], [*reversed(sizes)]


class IterationRangesEntry(IterationRanges):
    def __init__(
        self,
        name: str,
        divisor: sympy.Expr,
        length: sympy.Expr,
        expr: sympy.Expr,
        parent: IterationRanges,
    ) -> None:
        super().__init__(
            name=name,
            numel=parent.numel / length,
            var_list=parent.var_list,
            var_ranges=parent.var_ranges,
            prefix=parent.prefix,
            divisor=divisor,
            length=length,
            kernel=parent.kernel,
            root=parent.root,
        )
        self.parent = parent
        self.codegen = functools.lru_cache(None)(self._codegen)
        self.expr = expr

    def __repr__(self) -> str:
        return f"IterationRangesEntry({self.name}, {self.divisor}, {self.length}, {self.expr}, {self.var_ranges})"

    def set_name(self, name: str) -> None:
        self.codegen = lambda: name  # type: ignore[assignment]
        self.codegen.cache_clear = lambda: None  # type: ignore[method-assign]
        self.name = name

    def cache_clear(self) -> None:
        self.codegen.cache_clear()

    def _codegen(self) -> str:
        V.kernel.codegen_iteration_ranges_entry(self)
        return self.name

    def precomputed_args(self) -> list[sympy.Expr]:
        # for dynamic shapes, find parts of indexing expressions that have to be precomputed
        precomputed_args: list[sympy.Expr] = []
        if isinstance(self.expr, sympy.Symbol):
            return precomputed_args
        if not isinstance(self.expr, (FloorDiv, ModularIndexing)):
            raise AssertionError(type(self.expr))
        for arg in self.expr.args[1:]:
            if not isinstance(arg, (sympy.Integer, sympy.Symbol)):
                symbols = arg.free_symbols
                if len(symbols) > 0 and all(_is_prefix_size_symbol(s) for s in symbols):
                    precomputed_args.append(arg)
        return precomputed_args

    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, IterationRangesEntry):
            raise AssertionError(f"expected IterationRangesEntry, got {type(other)}")
        return self.name == other.name


def template_reduction_axis(
    node: scheduler.BaseSchedulerNode,
    template: ir.Buffer,
    produced: OrderedSet[str],
) -> int | None:
    """The dim of the row-major (M, N) template output that reduction node
    keeps: 0 for a row reduction, or None. produced are the template and
    epilogue buffers, which node must read in place. See
    TritonTemplateKernel.codegen_tile_reduction_epilogue."""
    m, n = template.get_size()

    # Loop merging may have collapsed a contiguous read to a single var.
    def row_major(dep):
        dep = dep.normalize()
        return dep.is_contiguous() and dep.get_numel() == m * n

    # A reduction that reads none of them (e.g. one over a template input) isn't
    # an epilogue, however its group happens to match.
    deps = [dep for dep in node.read_writes.reads if dep.name in produced]
    if (
        node.group[1] == (m, n)
        and deps
        and all(isinstance(dep, MemoryDep) and row_major(dep) for dep in deps)
    ):
        return 0
    return None


def tile_fits_reduction_epilogue(
    tile: tuple[int, int, int] | None,
    template: ir.Buffer,
    epilogue_nodes: Sequence[scheduler.BaseSchedulerNode],
) -> bool:
    """Whether epilogue_nodes, including row reductions, can be generated over
    template output tiles of shape tile (rows, cols, subtiles). See
    TritonTemplateKernel.codegen_tile_reduction_epilogue."""
    if tile is None:
        return False
    m, n = template.get_size()
    # The reduction must see whole rows in one store. Reducing across epilogue
    # subtiles or across column tiles isn't supported yet.
    if tile[2] > 1 or not V.graph.sizevars.statically_known_geq(tile[1], n):
        return False
    produced = OrderedSet([template.get_name()])
    for node in epilogue_nodes:
        produced |= node.get_buffer_names()
    return all(
        template_reduction_axis(node, template, produced) == 0
        for node in epilogue_nodes
        if node.is_reduction()
    )


class DerivedIterationRangesRoot(IterationRangesRoot):
    """A root with reduced numel/block_size derived from a parent tree.

    Used for the grouped reduction output: if the parent R tree covers 1024
    columns with local_reduction_size=128, the derived root covers 8 groups. It shares
    the parent's loop structure (same is_loop, prefix, loop variable) but
    has its own block geometry:

        parent R:  numel=1024, block_size=RBLOCK, offset=roffset
        derived R: numel=8,    block_size=RBLOCK//128, offset=roffset//128

    This lets the grouped reduction store at reduced-resolution offsets
    while still running inside the parent's reduction loop.
    """

    def __init__(
        self,
        parent: IterationRangesRoot,
        *,
        numel: sympy.Expr,
        block_size: sympy.Expr,
        block_offset: sympy.Expr,
        name_suffix: str = "reduced",
        named_constants: tuple[tuple[sympy.Symbol, sympy.Expr, bool], ...] = (),
    ) -> None:
        super().__init__(
            name=f"{name_suffix}_{parent.name}",
            numel=numel,
            prefix=parent.prefix,
            index=parent.index,
            kernel=parent.kernel,
            pid_cache=parent.pid_cache,
            # Outer reductions are not always persistent. When the parent
            # reduction tree is looped, any derived view of it must also stay
            # loop-local; otherwise its block offset is emitted once in the
            # kernel prologue and closes over a stale reduction offset from a
            # previous loop iteration.
            is_loop=parent.is_loop,
            tensor_dim=parent.tensor_dim,
            grid_dim=parent.grid_dim,
            has_zdim=parent.has_zdim,
        )
        self._block_size = block_size
        self._block_offset = block_offset
        self._named_constants = named_constants

    def block_size(self) -> sympy.Expr:
        return self._block_size

    def block_offset(self) -> sympy.Expr:
        return self._block_offset

    def index_sym(self) -> sympy.Symbol:
        return sympy_index_symbol(self.name)

    def mask_name(self) -> str:
        return f"{self.name}_mask"

    def supports_constant_mask(self) -> bool:
        # Derived roots use expressions like R0_BLOCK // G rather than
        # fixed-config block keys, so keep their masks explicit.
        return False

    def named_constants(self) -> tuple[tuple[sympy.Symbol, sympy.Expr, bool], ...]:
        return self._named_constants

    def has_custom_codegen_header(self) -> bool:
        return True


def constant_repr(value: int | float) -> str:
    if value == float("inf"):
        return 'float("inf")'
    elif value == float("-inf"):
        return 'float("-inf")'
    elif math.isnan(value):
        return 'float("nan")'
    return repr(value)


CSEVariableType = TypeVar("CSEVariableType", bound=CSEVariable, default=CSEVariable)


@dataclasses.dataclass
class PartialAccumulate:
    buffer_name: str
    reduction_type: str
    value: Any


class NodeInfo(NamedTuple):
    """
    Pre-computed node information for combo kernel partitioning.
    """

    node_schedule: list
    tiling: dict
    tiling_scores: dict | None
    numel: _IntLike
    rnumel: _IntLike
    features: SIMDKernelFeatures
    is_persistent_reduction: bool


class SIMDKernel(Kernel[CSEVariableType], Generic[CSEVariableType]):
    """
    Common base class for Triton/Halide codegen which both use flattened indexing rather than loop nests.
    """

    sexpr: Callable[[sympy.Expr], str] = pexpr
    kexpr: Callable[[sympy.Expr], str]
    allow_block_ptr: bool = False
    # Dropped from its MultiKernel instead of failing the compile if it repeats a choice or its Triton compile fails.
    optional: bool = False
    # pyrefly: ignore [bad-override]
    kernel_name: str

    def __init__(
        self,
        tiling: dict[str, sympy.Expr],
        features: SIMDKernelFeatures,
        pid_cache: dict[str, str] | None = None,
        override_persistent_reduction: bool | None = None,
        override_cooperative_reduction: bool | None = None,
        tiling_scores: dict[str, sympy.Expr] | None = None,
        mix_order_reduction: bool = False,
        mix_order_row_groups: int = 1,
        split_as_grid_reduction: int | None = None,
        # Force the index dtype (int32 or int64) instead of choosing it from the
        # sizes. Choosing int32 normally adds a guard that every size fits in int32;
        # forcing it adds no guard, so the caller has to check the sizes before
        # launching the kernel (ConditionalMultiKernel does).
        override_index_dtype: torch.dtype | None = None,
        # Optimization hints to generate the kernel with instead of the example
        # inputs' (see SizeVarAllocator.optimization_hint_overrides). Set only for the
        # int64 kernel that config.dual_index_dtype_kernels builds next to an int32
        # one: it only runs on sizes past int32, so it is tuned for those
        # (_int64_kernel_hint_overrides).
        optimization_hint_overrides: dict[sympy.Symbol, int] | None = None,
        # Write the index dtype as a placeholder that each source fills in, so that the
        # int32 and int64 versions can both be copies of this kernel
        # (config.dual_index_dtype_shared_body).
        write_index_dtype_as_placeholder: bool = False,
    ) -> None:
        if pid_cache is None:
            pid_cache = {}
        super().__init__()
        self.write_index_dtype_as_placeholder = write_index_dtype_as_placeholder
        # Why the int64 version cannot reuse this body, once something found makes the
        # body depend on the index dtype beyond what the placeholders write; see Note
        # [Shared body for the int32 and int64 versions].
        self._body_not_reusable_reason: str | None = None
        self.features = features
        self.mutations = features.get_mutations()
        self.body = IndentedBuffer()
        self.indexing_code = IndentedBuffer()
        self.numels = {
            prefix: V.graph.sizevars.simplify(val) for prefix, val in tiling.items()
        }
        self.range_trees: list[IterationRangesRoot] = []
        self.range_tree_nodes: dict[sympy.Symbol, IterationRangesEntry] = {}
        self.iter_vars_count = itertools.count()
        self.inside_reduction = features.is_reduction()
        self.cooperative_reduction: bool = (
            override_cooperative_reduction
            if override_cooperative_reduction is not None
            else self.should_use_cooperative_reduction()
        )
        self.tiling_scores: dict[str, sympy.Expr] | None = tiling_scores
        self.tiling: dict[str, sympy.Expr] = tiling
        self.persistent_reduction: bool = (
            override_persistent_reduction
            if override_persistent_reduction is not None
            else self.should_use_persistent_reduction()
        )
        self.mix_order_reduction: bool = mix_order_reduction
        # See Note [Mix-order reductions over row groups] in scheduler.py.
        if mix_order_row_groups < 1 or (
            mix_order_row_groups > 1 and not mix_order_reduction
        ):
            raise AssertionError(
                f"mix_order_row_groups={mix_order_row_groups} must be 1, or "
                "greater than 1 with mix_order_reduction"
            )
        self.mix_order_row_groups: int = mix_order_row_groups
        self.split_as_grid_reduction = split_as_grid_reduction
        if split_as_grid_reduction is not None:
            if self.cooperative_reduction:
                raise AssertionError(
                    "split_as_grid_reduction requires a non-cooperative kernel"
                )
            if self.persistent_reduction:
                raise AssertionError("split_as_grid_reduction requires a looped kernel")
        self.no_x_dim = split_as_grid_reduction is not None or self.want_no_x_dim()
        self.code_hash: str | None = None
        # Info to enable multiple store_output calls for epilogue subtiling
        self.store_output_ctr = itertools.count()
        self.is_native_matmul = False
        for node in self.features.node_schedule:
            if (
                isinstance(node, scheduler.SchedulerNode)
                and isinstance(node.node, ir.ComputedBuffer)
                and node.node.get_reduction_type() == "dot"
            ):
                self.is_native_matmul = True
                break

        # define this in a closure to make cache local to object
        @functools.cache
        def simplify_indexing(index: sympy.Expr):
            index = V.graph.sizevars.simplify_with_ranges(index, self.var_ranges())
            for tree in self.range_trees:
                index = self.combine_contiguous_dims(index, tree)

            return self.combine_modular_indexing_pairs(index)

        self.simplify_indexing = simplify_indexing
        self.initialize_range_tree(pid_cache)

        self.rsplit_size = 0
        self.min_xblock: int | None = None
        self.min_rblock: int | None = None
        self.saved_partial_accumulate: list[PartialAccumulate] = []
        # Only SIMDKernel reads or sets this; see the _index_dtype property.
        self.__index_dtype = (
            override_index_dtype
            if override_index_dtype is not None
            else self.features.select_index_dtype()
        )
        self.optimization_hint_overrides = optimization_hint_overrides

    def codegen_template_body(
        self,
        scheduling,
        template_node,
        epilogue_nodes,
        buf_name_to_prologue_group,
        store_output_input_producer_groups,
        prologue_preserves_zero_mask_fn,
        render,
    ) -> str:
        """Generate template source code with fused prologues and epilogues.

        ``epilogue_nodes`` contains the nodes ordered after the template in the
        fused scheduler group. ``buf_name_to_prologue_group`` contains producer
        groups emitted in load-input prologues.
        ``store_output_input_producer_groups`` contains producer groups emitted in
        store-output epilogues.

        Subclasses override this to implement custom code generation.
        The default implementation raises NotImplementedError — the actual
        standard path lives in ``TritonTemplateKernel.codegen_template_body``.
        """
        raise NotImplementedError

    def mix_order_partial_finishes(
        self, ws_name: str, nsplit: str, rnumel: str, rename: dict[str, str]
    ) -> list[tuple[str, str]]:
        """
        The wrapper's reduction of each mix-order partial in the workspace, as
        ``(buffer_name, expr)``. The split-size benchmark times these same
        expressions, so the two can't drift.
        """
        finishes = []
        stride = f"({nsplit}) * ({rnumel})"
        for idx, partial_accum in enumerate(self.saved_partial_accumulate):
            buffer_name = rename.get(
                partial_accum.buffer_name, partial_accum.buffer_name
            )
            if (
                buffer_name in V.graph.removed_buffers
                or buffer_name in self.removed_buffers
            ):
                continue
            finishes.append(
                (
                    buffer_name,
                    f"{ws_name}[{idx} * {stride} : ({idx} + 1) * {stride}]"
                    f".view({nsplit}, {rnumel}).{partial_accum.reduction_type}(dim=0)",
                )
            )
        return finishes

    def get_unfused_epilogues(self) -> list[Any]:
        """Return epilogue nodes that were not fused into the kernel.

        These nodes need separate codegen (via ``call_kernel``) and must
        be excluded from ``mark_run`` in ``_codegen_single_template``.

        The standard path fuses all epilogues, so this returns ``[]``.
        ``ExternalTritonTemplateKernel`` overrides this for epilogues that
        don't read exactly one template output and cannot be fused.
        """
        return []

    def _get_store_output_subgraph_name(self, i: int) -> str:
        return f"<STORE_OUTPUT_{i}>"

    def get_store_output_count(self):
        total = next(self.store_output_ctr)
        self.store_output_ctr = itertools.count(start=total - 1, step=1)
        return total

    @property
    @cache_property_on_self
    def num_reduction_dims(self) -> int:
        return sum(prefix_is_reduction(prefix) for prefix in self.numels)

    def dtype_to_str(self, dtype: torch.dtype) -> str:
        raise NotImplementedError

    @property
    def _index_dtype(self) -> torch.dtype:
        """Code outside SIMDKernel does not read or set the index dtype directly. To
        write it, it uses index_dtype_or_placeholder or index_dtype_cast_or_placeholder,
        so that both versions can reuse this body. Code that needs the actual dtype
        to decide what to write uses get_index_dtype_and_disable_body_reuse."""
        raise AttributeError(
            "SIMDKernel._index_dtype is private: use index_dtype_or_placeholder, "
            "index_dtype_cast_or_placeholder or get_index_dtype_and_disable_body_reuse"
        )

    def _access_underlying_dtype_unsafe(self) -> torch.dtype:
        """Return the concrete dtype without disabling body reuse. Only for each
        version's own signature, and for index_expr and its dtype propagation."""
        return self.__index_dtype

    def get_index_dtype_and_disable_body_reuse(self) -> torch.dtype:
        """Return the concrete dtype and disable body reuse in placeholder mode."""
        if self.write_index_dtype_as_placeholder:
            self.mark_body_not_reusable(
                "the index dtype is read outside the placeholders"
            )
        return self.__index_dtype

    @property
    def index_dtype(self) -> str:
        """Return the concrete dtype name and disable reuse in placeholder mode."""
        return self.dtype_to_str(self.get_index_dtype_and_disable_body_reuse())

    @property
    def index_dtype_or_placeholder(self) -> str:
        """Return the dtype name, or a placeholder that each version fills in."""
        if self.write_index_dtype_as_placeholder:
            return _INDEX_DTYPE
        return self.index_dtype

    def index_dtype_cast_or_placeholder(self) -> str:
        """Return a suffix that casts an int32 value to the kernel index dtype.

        The suffix is empty for int32 and .to(tl.int64) for int64. In placeholder
        mode, return a token for the whole suffix.
        """
        if self.write_index_dtype_as_placeholder:
            return _INDEX_DTYPE_CAST
        index_dtype = self.index_dtype
        return "" if index_dtype == "tl.int32" else f".to({index_dtype})"

    @contextlib.contextmanager
    def _use_index_dtype_for_value_expr(
        self, dtype: torch.dtype
    ) -> Iterator[torch.dtype]:
        """Emit a value expression with a fixed index dtype and yield the kernel dtype.

        Disable placeholders while printing because both versions use the same
        dtype for the expression.
        """
        kernel_dtype = self.__index_dtype
        placeholder = self.write_index_dtype_as_placeholder
        self.__index_dtype = dtype
        self.write_index_dtype_as_placeholder = False
        try:
            yield kernel_dtype
        finally:
            self.__index_dtype = kernel_dtype
            self.write_index_dtype_as_placeholder = placeholder

    def render_index_dtype(self, code: str) -> str:
        """Fill in the dtype name and cast suffix for this version."""
        if not self.write_index_dtype_as_placeholder:
            return code
        dtype = self.dtype_to_str(self.__index_dtype)
        cast = "" if self.__index_dtype == torch.int32 else f".to({dtype})"
        return code.replace(_INDEX_DTYPE_CAST, cast).replace(_INDEX_DTYPE, dtype)

    # make_version_from_shared_body creates the int32 kernel and the int64 kernel as
    # copies of this kernel. The three constants below say how it handles each
    # attribute, and _find_attribute_unsafe_to_copy checks that every attribute of
    # this kernel is covered by one of them.

    # Attributes that are not copied: the int32 and int64 kernels point to the same
    # object. Nothing changes these once the body is generated: the range trees, the
    # counter that names range tree entries, the kernel features, the cache of
    # simplified index expressions, and the Triton helper functions. cse and args are
    # copied by their own code in make_version_from_shared_body.
    _ATTRIBUTES_NOT_COPIED = OrderedSet(
        [
            "range_trees",
            "range_tree_nodes",
            "iter_vars_count",
            "features",
            "simplify_indexing",
            "helper_functions",
            "cse",
            "args",
        ]
    )

    # Attributes of these types get a separate copy in each of the two kernels.
    _ATTRIBUTE_TYPES_COPIED = (
        IndentedBuffer,
        OrderedSet,
        dict,
        list,
        itertools.count,
        contextlib.ExitStack,
    )

    # Values of these types cannot change, so the two kernels can point to the same
    # value.
    _IMMUTABLE_ATTRIBUTE_TYPES = (
        type(None),
        bool,
        int,
        float,
        str,
        torch.dtype,
        torch.device,
        sympy.Basic,
        enum.Enum,
    )

    def _find_attribute_unsafe_to_copy(self) -> str | None:
        """Return "name (type)" of the first attribute of this kernel that
        make_version_from_shared_body does not know how to copy, or None if there is
        none. Such an attribute is not in _ATTRIBUTES_NOT_COPIED, and its type is in
        neither _ATTRIBUTE_TYPES_COPIED nor _IMMUTABLE_ATTRIBUTE_TYPES. Both kernels
        would point to the same object, so generating one kernel's source could change
        it for the other. When there is one, the int64 version does not reuse the body:
        it is generated from the scheduler nodes."""

        def immutable(value: object) -> bool:
            if isinstance(value, (tuple, frozenset)):
                return all(immutable(v) for v in value)
            return isinstance(value, self._IMMUTABLE_ATTRIBUTE_TYPES)

        for name, value in vars(self).items():
            copied = isinstance(value, self._ATTRIBUTE_TYPES_COPIED)
            if name not in self._ATTRIBUTES_NOT_COPIED and not copied:
                if not immutable(value):
                    return f"{name} ({type(value).__name__})"
        return None

    def make_version_from_shared_body(
        self,
        index_dtype: torch.dtype | None,
        optimization_hint_overrides: dict[sympy.Symbol, int] | None,
    ) -> Self:
        """Return the int32 or int64 version of this kernel, whose body was generated
        once with placeholders (config.dual_index_dtype_shared_body). codegen_kernel
        changes the kernel it runs on, so each version is a copy, and generating its
        source changes neither this kernel nor the other version. Called only when
        _find_attribute_unsafe_to_copy returns None.

        index_dtype None keeps this kernel's index dtype. A combo kernel's sub-kernel
        whose sizes are known to fit in int32, or known not to, has one index dtype, and
        is copied into both versions that way, also when it has no placeholders."""
        if index_dtype is None:
            index_dtype = self.__index_dtype
        if (
            not self.write_index_dtype_as_placeholder
            and index_dtype != self.__index_dtype
        ):
            raise AssertionError(
                "a body generated without write_index_dtype_as_placeholder keeps its "
                "own index dtype"
            )
        clone = copy.copy(self)
        for name, value in vars(self).items():
            if name in self._ATTRIBUTES_NOT_COPIED or not isinstance(
                value, self._ATTRIBUTE_TYPES_COPIED
            ):
                continue
            if isinstance(value, IndentedBuffer):
                buf = copy.copy(value)
                buf._lines = list(value._lines)
                setattr(clone, name, buf)
            elif isinstance(value, (OrderedSet, dict, list)):
                setattr(clone, name, copy.copy(value))
            elif isinstance(value, itertools.count):
                # Each copy counts on from where the body stopped.
                next_id = next(value)
                setattr(self, name, itertools.count(next_id))
                setattr(clone, name, itertools.count(next_id))
            else:
                setattr(clone, name, contextlib.ExitStack())
        clone.cse = self.cse.clone()
        clone.cse._cache = dict(self.cse._cache)
        clone.cse.store_cache = dict(self.cse.store_cache)
        clone.cse.reduction_cache = dict(self.cse.reduction_cache)
        clone.cse.varname_map = dict(self.cse.varname_map)
        next_id = next(self.cse.iter_buffer_ids)
        self.cse.iter_buffer_ids = itertools.count(next_id)
        clone.cse.iter_buffer_ids = itertools.count(next_id)
        clone.args = self.args.copy_for_version()
        clone.__index_dtype = index_dtype
        clone.optimization_hint_overrides = optimization_hint_overrides
        return clone

    def is_generated_body_reusable(self) -> bool:
        """Whether the int64 version can reuse the body generated for this kernel, so
        that both versions are copies of it (make_version_from_shared_body): the only
        parts of the body that depend on the index dtype are the placeholders, and
        every attribute can be copied. If the body was generated with placeholders but
        cannot be reused, this logs the reason and counts it in
        counters["inductor"]["dual_index_dtype_separate_body"]."""
        if not self.write_index_dtype_as_placeholder:
            return False
        reason = self._body_not_reusable_reason
        if reason is None and (attribute := self._find_attribute_unsafe_to_copy()):
            reason = (
                f"attribute {attribute} that make_version_from_shared_body cannot copy"
            )
        if reason is None:
            return True
        _log_body_not_reusable(reason)
        return False

    def mix_order_splits(self) -> sympy.Expr:
        """Return the number of splits per row group, each of RSPLIT_SIZE rows."""
        rows = self.rsplit_size * self.mix_order_row_groups
        return (self.numels["x"] + rows - 1) // rows

    def want_no_x_dim(self) -> bool:
        return False

    def construct_range_trees(
        self,
        pid_cache: dict[str, str] | None,
        inside_reduction: bool,
        is_reduction: bool,
        numels: dict[str, sympy.Expr],
        no_x_dim: bool,
        *,
        persistent_reduction: bool | None = None,
    ) -> list[IterationRangesRoot]:
        pointwise_tensor_dims = get_pointwise_prefixes(numels)
        reduction_dims = get_reduction_prefixes(numels)
        active_prefixes = OrderedSet((*pointwise_tensor_dims, *reduction_dims))
        no_r_dim = not inside_reduction or not is_reduction

        def filtered_index_map(seq, mask) -> dict[Any, int]:
            return {
                val: idx for idx, val in enumerate(val for val in seq if val in mask)
            }

        grid_dims = tuple(reversed(pointwise_tensor_dims))
        if no_x_dim:
            # `x` becomes a grid-only axis: it keeps its grid dim but has no tensor
            # dim. Any other pointwise dims keep theirs. For kernels whose only
            # pointwise dim is `x` this is identical to dropping them all.
            tensor_dims = (
                *(dim for dim in pointwise_tensor_dims if dim != "x"),
                *reduction_dims,
            )
        elif no_r_dim:
            tensor_dims = pointwise_tensor_dims
        else:
            tensor_dims = pointwise_tensor_dims + reduction_dims

        # Filter out unused tensor dims.
        # Convert to dicts for O(1) index lookup.
        tensor_dim_map = filtered_index_map(tensor_dims, active_prefixes)
        grid_dim_map = {p: min(i, 2) for i, p in enumerate(grid_dims)}

        range_trees = []
        persistent_reduction = (
            self.persistent_reduction
            if persistent_reduction is None
            else persistent_reduction
        )
        for i, prefix in enumerate(active_prefixes):
            is_reduction = prefix_is_reduction(prefix)
            tensor_dim = tensor_dim_map.get(prefix)
            grid_dim = grid_dim_map.get(prefix)
            index = i if grid_dim is None else grid_dim
            range_trees.append(
                IterationRangesRoot(
                    f"{prefix}index",
                    numels[prefix],
                    prefix,
                    index,
                    self,  # type: ignore[arg-type]
                    pid_cache=pid_cache,
                    is_loop=is_reduction and not persistent_reduction,
                    tensor_dim=tensor_dim,
                    grid_dim=grid_dim,
                    has_zdim=bool(get_z_prefixes(numels)),
                )
            )
        return range_trees

    def initialize_range_tree(self, pid_cache: dict[str, str]) -> None:
        range_trees = self.construct_range_trees(
            pid_cache,
            self.inside_reduction,
            self.features.is_reduction(),
            self.numels,
            self.no_x_dim,
        )
        self.range_trees.extend(range_trees)

    def finalize_indexing(self, indices: Sequence[sympy.Expr]) -> None:
        """
        Hook called right before codegen with every index that will be
        used in the fused kernel.
        """

    def store_reduction(self, name: str, index: sympy.Expr, value: CSEVariable) -> None:
        prior = self.inside_reduction
        self.inside_reduction = False
        try:
            return self.store(name, index, value)
        finally:
            self.inside_reduction = prior

    def remove_kernel_local_buffers(self) -> None:
        super().remove_kernel_local_buffers()
        # decide_inplace_update() records both names of an in-place pair as
        # mutations. When none of the arg's names keeps a store here (the
        # reused input is not stored by this kernel, the stores of the
        # kernel-local outputs were just removed), the kernel only reads the
        # arg. Drop its names so it is not reported in mutated_arg_names,
        # which makes autotuning clone it or back it up to pinned host memory.
        for name in self.inplaced_to_remove:
            buf = self.args.inplace_buffers[name]
            if isinstance(buf, InplacedBuffer) and not any(
                n in self.store_buffer_names and n not in self.inplaced_to_remove
                for n in buf.other_names
            ):
                self.mutations.difference_update(buf.other_names)

    def should_use_cooperative_reduction(self) -> bool:
        return False  # defined in subclass

    def should_use_persistent_reduction(self) -> bool:
        return False  # defined in subclass

    def var_ranges(self) -> dict[sympy.Symbol, sympy.Expr]:
        return dict(
            itertools.chain.from_iterable(
                tree.var_ranges.items() for tree in self.range_trees
            )
        )

    def combine_modular_indexing_pairs(self, index: sympy.Expr) -> sympy.Expr:
        if not isinstance(index, ModularIndexing):
            return index
        x = index.args[0]
        if (tree_node := self.range_tree_nodes.get(x)) is None:
            return index
        new_index = sympy_subs(index, {x: tree_node.expr})
        new_index = V.graph.sizevars.combine_modular_indexing_pairs(new_index)
        # the index now contains xindex/etc, which is nonstandard, fix it up
        return sympy_subs(
            new_index,
            {tree_node.root.index_sym(): tree_node.root.full_range().symbol()},
        )

    def combine_contiguous_dims(
        self, index: sympy.Expr, tree: IterationRangesRoot
    ) -> sympy.Expr:
        if isinstance(index, sympy.Add) and index.has(FloorDiv):
            candidate_vars, _ = tree.vars_and_sizes(index)
        else:
            candidate_vars = None
        if expand_res := V.graph.sizevars.expand_floor_div(index, candidate_vars):
            new_index, denominator = expand_res  # type: ignore[misc]
            return FloorDiv(self._combine_contiguous_dims(new_index, tree), denominator)
        else:
            return self._combine_contiguous_dims(index, tree)

    def _combine_contiguous_dims(
        self, index: sympy.Expr, tree: IterationRangesRoot
    ) -> sympy.Expr:
        """
        More aggressive simplification to merge contiguous dims
        """
        if isinstance(index, (sympy.Integer, sympy.Symbol)):
            return index
        index_vars, sizes = tree.vars_and_sizes(index)
        if len(sizes) <= 1:
            return index
        new_sizes, reindex, _prune = V.graph.sizevars._simplify_loops(
            index_vars, sizes, index_prevent_reordering([index], index_vars, sizes)
        )
        if new_sizes == sizes:
            return index
        new_index_vars = tree.construct(new_sizes)
        new_index = sympy_subs(index, dict(zip(index_vars, reindex(new_index_vars))))
        return new_index

    def disable_reduction(self) -> contextlib.AbstractContextManager[None]:
        should_flush = self.range_trees[-1].is_loop or self.cooperative_reduction

        @contextlib.contextmanager
        def ctx():
            if not self.features.is_reduction():
                if self.inside_reduction:
                    raise AssertionError("expected not self.inside_reduction")
                yield
                return
            if should_flush:
                # calling codegen_body() will flush all the pending buffers
                # and write out a reduction loop
                self.codegen_body()
            self.inside_reduction = False
            try:
                yield
                if should_flush:
                    # flush out any code before opening the next loop
                    self.codegen_body()
            finally:
                self.inside_reduction = True

        return ctx()

    def set_ranges(self, *lengths: sympy.Expr) -> list[sympy.Symbol]:
        if len(lengths) != len(self.range_trees):
            raise AssertionError(
                f"expected len(lengths) == len(self.range_trees), "
                f"got {len(lengths)} and {len(self.range_trees)}"
            )
        return [
            ranges.construct(length)
            for length, ranges in zip(lengths, self.range_trees)
        ]

    @staticmethod
    def _split_iteration_ranges(
        groups: Iterable[sympy.Expr], lengths: Sequence[Sequence[sympy.Expr]]
    ) -> tuple[
        list[list[sympy.Expr]], list[list[Callable[[list[sympy.Expr]], sympy.Expr]]]
    ]:
        # Special case: if a node's sizes are ([], []), there's nothing to split.
        if all(len(length) == 0 for length in lengths):
            return [[] for group in groups], []

        sv = V.graph.sizevars
        new_ranges: list[list[sympy.Expr]] = [[] for _ in groups]
        remaining = [sv.simplify(g) for g in groups]
        var_count = itertools.count()

        def add_range(i: int, expr: sympy.Expr) -> int:
            expr = sv.simplify(expr)
            if not sv.statically_known_multiple_of(remaining[i], expr):
                raise CantSplit(remaining[i], expr)
            # guard on the last item out
            remaining[i] = FloorDiv(remaining[i], expr)
            new_ranges[i].append(expr)
            return next(var_count)

        def make_combined(
            sizes: list[sympy.Expr], idxs: list[int]
        ) -> Callable[[list[sympy.Expr]], sympy.Expr]:
            """
            Builds the nested expression:
              ((...((s1*v[i1] + v[i2]) * s2 + v[i3]) ... ) * sk + v[i(k+1)])
            """
            if len(idxs) != len(sizes) + 1:
                raise AssertionError(
                    f"expected len(idxs) == len(sizes) + 1, "
                    f"got {len(idxs)} and {len(sizes) + 1}"
                )

            def getter(flat_vars: list[sympy.Expr]) -> sympy.Expr:
                expr = flat_vars[idxs[0]]
                for s, idx in zip(sizes, idxs[1:]):
                    expr = s * expr + flat_vars[idx]
                return expr

            return getter

        return_getters_groups = []
        current_group = 0
        for length_group in lengths:
            return_getters = []
            for size in length_group:
                if sv.statically_known_equals(size, 1):  # type: ignore[arg-type]
                    return_getters.append(lambda _: sympy.S.Zero)
                    continue

                while current_group < len(remaining) and sv.statically_known_equals(
                    remaining[current_group],
                    1,  # type: ignore[arg-type]
                ):
                    # scroll to next group with remaining elements
                    current_group += 1

                # When fusing a node whose flat iteration size spans three
                # consecutive kernel groups, decompose it across those groups.
                # This covers both bmm-style [z, y, x, 1] groups and nested
                # reduction [outer, groups, local] groups.
                if current_group + 2 < len(remaining) and sv.statically_known_gt(
                    size, remaining[current_group] * remaining[current_group + 1]
                ):
                    # need to break size in three
                    if not sv.statically_known_multiple_of(
                        size, remaining[current_group] * remaining[current_group + 1]
                    ):
                        raise CantSplit(
                            size,
                            remaining[current_group] * remaining[current_group + 1],
                        )

                    size1 = remaining[current_group]
                    size2 = remaining[current_group + 1]
                    size3 = FloorDiv(size, size1 * size2)
                    return_getters.append(
                        # pyrefly: ignore [bad-argument-type]
                        make_combined(
                            [size2, size3],
                            [
                                add_range(current_group, size1),
                                add_range(current_group + 1, size2),
                                add_range(current_group + 2, size3),
                            ],
                        )
                    )

                # Two-dimensional tiling: split size across current_group and next group.
                elif current_group + 1 < len(remaining) and (
                    sv.statically_known_gt(size, remaining[current_group])
                    or
                    # statically_known_gt(size, remaining) may return False for symbolic
                    # expressions like 64*u0 vs u0, because both could be 0. Similarly for
                    # backed expressions like s25*(((s70 - 5)//4)) - s25 and
                    # (s25*(((s70 - 5)//4)) - s25)*64.
                    # We want to assume tensor sizes are not 0 and pass the gt
                    # using the following logic.
                    #
                    # if A//B = C and C >= 1
                    # then A = B * C + R
                    # and assuming A!=0
                    # A must be > B .
                    #
                    sv.statically_known_gt(FloorDiv(size, remaining[current_group]), 1)
                ):
                    # need to break size in two
                    if not sv.statically_known_multiple_of(
                        size, remaining[current_group]
                    ):
                        raise CantSplit(size, remaining[current_group])

                    size1 = remaining[current_group]
                    size2 = FloorDiv(size, remaining[current_group])
                    return_getters.append(
                        # pyrefly: ignore [bad-argument-type]
                        make_combined(
                            [size2],
                            [
                                add_range(current_group, size1),
                                add_range(current_group + 1, size2),
                            ],
                        )
                    )
                else:
                    if current_group >= len(remaining):
                        raise CantSplit(size, 0)
                    return_getters.append(
                        # pyrefly: ignore [bad-argument-type]
                        operator.itemgetter(add_range(current_group, size))
                    )
            return_getters_groups.append(return_getters)

        # is_size_one_or_false rather than guarding_hint_or_throw: a leftover
        # extent can be an unbacked size-like symbol, and guarding_hint_or_throw
        # raises GuardOnDataDependentSymNode on those. That escapes the
        # `except CantSplit` in is_compatible and Scheduler.speedup_by_fusion and
        # hard-fails the whole compile. Treating "cannot prove it is 1" as
        # not-splittable keeps every exit from this function a CantSplit.
        if not all(sv.is_size_one_or_false(s) for s in remaining):
            # Non-unit leftover extents mean the node's iteration space does not
            # tile onto the kernel groups -- e.g. fusing an epilogue whose row
            # count is a strict sub-multiple of a template's tiling ([s, N] into
            # [K*s, N]). Raise CantSplit (consistent with the divisibility exits
            # in add_range above) so callers like is_compatible and
            # Scheduler.speedup_by_fusion skip this fusion and fall back to
            # unfused codegen instead of hard-failing the whole compile.
            raise CantSplit(remaining, lengths)
        # pyrefly: ignore [bad-return]
        return new_ranges, return_getters_groups

    @classmethod
    def prepare_split_iteration_lengths(
        cls,
        groups: Iterable[sympy.Expr],
        lengths: Sequence[Sequence[sympy.Expr]],
        reduction_numel: sympy.Expr = sympy.S.One,
    ) -> Sequence[Sequence[sympy.Expr]]:
        "Fill in the reduction numel of lengths if missing"
        sizevars = V.graph.sizevars
        if len(lengths[1]) == 0 and (
            not sizevars.statically_known_equals(reduction_numel, sympy.S.One)
            and sizevars.statically_known_equals(
                sympy_product(groups),
                sympy_product(lengths[0]) * reduction_numel,
            )
        ):
            return (lengths[0], [reduction_numel])

        return lengths

    @classmethod
    def is_compatible(
        cls,
        groups: Iterable[sympy.Expr],
        lengths: Sequence[Sequence[sympy.Expr]],
        reduction_numel: sympy.Expr = sympy.S.One,
    ) -> bool:
        lengths = cls.prepare_split_iteration_lengths(groups, lengths, reduction_numel)

        try:
            cls._split_iteration_ranges(groups, lengths)
            return True
        except CantSplit:
            return False

    def split_and_set_ranges(
        self, lengths: Sequence[Sequence[sympy.Expr]]
    ) -> list[list[sympy.Expr]]:
        """
        Split and set iteration ranges for the kernel based on the provided lengths.

        This method maps the kernel's tiling structure to the node's iteration space,
        handling both pointwise and reduction dimensions appropriately.

        Args:
            lengths: A sequence of sequences of symbolic expressions representing
                    the sizes of different dimensions for each node.

        Returns:
            A list of lists of symbolic expressions representing the mapped
            iteration variables for each dimension.
        """
        # Create a dictionary mapping each range tree prefix to its total number of elements
        tiling = {rt.prefix: rt.numel for rt in self.range_trees}

        # If we're not inside a reduction loop, set all reduction dimensions to 1
        # This effectively disables reduction dimensions when not needed
        if not self.inside_reduction:
            for prefix in tiling:
                if prefix_is_reduction(prefix):
                    tiling[prefix] = sympy.S.One

        # Extract the values from the tiling dictionary to create groups
        groups = [*tiling.values()]

        # Map the kernel's group structure to the node's sizes and set the ranges
        # using the set_ranges method, returning the resulting iteration variables
        return self.map_kernel_groups_to_node_sizes(groups, lengths, self.set_ranges)

    @classmethod
    def map_kernel_groups_to_node_sizes(
        cls,
        groups: Sequence[sympy.Expr],
        lengths: Sequence[Sequence[sympy.Expr]],
        set_ranges,
    ) -> list[list[sympy.Expr]]:
        """
        We may want to fuse `for i0 in s0*s1` into a tiled kernel with groups (s0, s1).

        To do this we need to split up the iteration space of i0 into something like:
            for i1 in s0:
              for i2 in s1:
                i0 = i1*s1 + i2
                ....

        This function matches and resplits lengths to the groups of
        this kernel to enable tiled + non-tiled fusions.
        """
        if len(lengths) == len(groups) and all(
            V.graph.sizevars.simplify(sympy_product(x) - g) == 0
            for x, g in zip(lengths, groups)
        ):
            return set_ranges(*lengths)

        new_ranges, return_getters_groups = cls._split_iteration_ranges(groups, lengths)
        itervars = [*itertools.chain.from_iterable(set_ranges(*new_ranges))]
        return [[fn(itervars) for fn in fns] for fns in return_getters_groups]

    def is_indirect_indexing(self, index: sympy.Expr) -> bool:
        # tmpX  means indirect indexing
        return free_symbol_is_type(index, SymT.TMP)

    def is_broadcasted(self, index: sympy.Expr) -> bool:
        # Note. This may not be correct when there is indirect indexing
        if self.is_indirect_indexing(index):
            return False

        active_trees = self.active_range_trees()
        index_numels = [1] * len(active_trees)
        for symbol in index.free_symbols:
            entry = self.range_tree_nodes.get(symbol)
            if entry is None:
                # Non-iterated variables, e.g. strides
                continue
            if not isinstance(entry.parent, IterationRangesRoot):
                raise AssertionError(
                    f"expected entry.parent to be IterationRangesRoot, "
                    f"got {type(entry.parent)}"
                )
            # Find which active tree this entry belongs to (identity check
            # because derived trees may shadow the same prefix).
            tree_pos = next(
                (i for i, tree in enumerate(active_trees) if tree is entry.parent),
                None,
            )
            if tree_pos is None:
                # The symbol belongs to an inactive tree family, e.g. a
                # reduction symbol outside the reduction or a temporarily
                # swapped-out derived tree.
                continue
            index_numels[tree_pos] *= entry.length

        # If the index variables only iterate over a subset of the kernel
        # numels, then it must be broadcasted.
        simplify = V.graph.sizevars.simplify
        return any(
            simplify(idx_range) != simplify(iter_range)  # type: ignore[arg-type]
            for idx_range, iter_range in zip(
                index_numels, (tree.numel for tree in active_trees)
            )
        )

    def index_to_str(self, index: sympy.Expr) -> str:
        """
        Convert an index expr to a string that can be used in output code.
        e.g. a sympy expression "s2" may actually appear as "ks1" in the generated kernel.

        Index expressions often need to be passed in as arguments to the triton kernel.
        Rename_indexing and codegen_indexing keep track of the needed indices and add
        new parameters to the function signature.
        """
        if isinstance(index, list):
            return f"[{', '.join(map(self.index_to_str, index))}]"
        return self.kexpr(self.rename_indexing(index))  # type: ignore[call-arg]

    @staticmethod
    def _should_precompute_size_expr(index: sympy.Expr) -> bool:
        if (
            isinstance(index, (int, sympy.Symbol, sympy.Number))
            or index.is_number
            or index.is_symbol
            or index.is_integer is not True
        ):
            return False

        symbols = index.free_symbols
        return (
            bool(symbols)
            and all(
                symbol_is_type(
                    s,
                    (
                        SymT.SIZE,
                        SymT.UNBACKED_INT,
                        SymT.PRECOMPUTED_SIZE,
                    ),
                )
                for s in symbols
            )
            and sympy.count_ops(index) > _MAX_INLINE_PRECOMPUTABLE_SIZE_EXPR_OPS
        )

    def prepare_indexing(
        self,
        index: sympy.Expr,
    ) -> sympy.Expr:
        index = self.simplify_indexing(index)
        index = sympy_subs(index, V.graph.sizevars.precomputed_replacements)
        # if simple replacements didn't get rid of floor/ceil, try full subs
        if len(index.atoms(sympy.floor)) or len(index.atoms(sympy.ceiling)):
            index = index.subs(V.graph.sizevars.precomputed_replacements)
        # last resort, if no range vars are in the expr, hoist it
        # TODO instead of trying to blindly find complicated exprs, we should hoist the
        # inputs/outputs sizes and strides, but at the time indexing is generated
        # kernel inputs and outputs are not set yet, we'd need a deeper refactor
        # to do it this way

        if len(index.atoms(sympy.ceiling, FloorDiv)):
            for a in index.atoms(sympy.ceiling, FloorDiv):
                # for nested exprs, atoms yields top level first (?)
                # so if everything goes fine, lower level replacements will come up empty
                symbols = a.free_symbols
                if len(symbols) > 0 and all(
                    _is_prefix_size_symbol(s)
                    or symbol_is_type(s, SymT.PRECOMPUTED_SIZE)
                    for s in symbols
                ):
                    sizevars = V.graph.sizevars
                    # ps symbols are nonnegative, so a nonpositive atom is hoisted negated
                    if sizevars.statically_known_geq(a, 0):
                        replacements = {a: sizevars.lookup_precomputed_size(a)}
                    elif sizevars.statically_known_leq(a, 0):
                        replacements = {a: -sizevars.lookup_precomputed_size(-a)}
                    else:
                        continue
                    index = sympy_subs(index, replacements)

        simp_index = self.simplify_indexing(index)

        singleton_replacements = {}
        for tree in self.active_range_trees():
            if not V.graph.sizevars.statically_known_equals(tree.numel, 1):
                continue
            # Any active loop var ranging over a singleton extent is
            # semantically equal to zero. Canonicalizing those symbols here is
            # globally safe and lets degenerate tiles CSE identical loads/stores.
            for symbol in tree.var_list:
                singleton_replacements[symbol] = sympy.S.Zero
        if singleton_replacements:
            simp_index = sympy_subs(simp_index, singleton_replacements)

        # Now that we are done simplifying we can unwrap Identity so downstream
        # handling for its contained expression will work. In particular,
        # backend index/mask analysis needs to recognize wrapped constants.
        simp_index = (
            simp_index if not isinstance(simp_index, Identity) else simp_index.args[0]
        )

        if self._should_precompute_size_expr(simp_index):
            simp_index = V.graph.sizevars.lookup_precomputed_size(simp_index)

        return self.codegen_indexing(simp_index)

    def active_range_trees(self) -> list[IterationRangesRoot]:
        # Hide reduction trees outside reduction loops so indexing and mask
        # generation only see axes active in the current stage.
        return [
            t for t in self.range_trees if not t.is_reduction or self.inside_reduction
        ]

    @contextlib.contextmanager
    def use_range_trees(
        self, range_trees: Sequence[IterationRangesRoot]
    ) -> Iterator[None]:
        """Temporarily codegen against an alternate range-tree family."""
        saved = self.range_trees
        self.range_trees = list(range_trees)
        # simplify_indexing depends on the active range trees, so swapping the
        # tree family must invalidate any cached simplifications.
        self.simplify_indexing.cache_clear()
        try:
            yield
        finally:
            self.range_trees = saved
            self.simplify_indexing.cache_clear()

    @contextlib.contextmanager
    def use_iteration_ranges(
        self,
        range_trees: Sequence[IterationRangesRoot],
        *,
        is_reduction: bool,
    ) -> Iterator[None]:
        """Codegen in an alternate pointwise or persistent-reduction space."""
        saved_nodes = self.range_tree_nodes
        saved_numels = self.numels
        saved_inside_reduction = self.inside_reduction
        saved_persistent_reduction = self.persistent_reduction
        saved_cooperative_reduction = self.cooperative_reduction
        self.range_tree_nodes = {}
        self.numels = {tree.prefix: tree.numel for tree in range_trees}
        self.inside_reduction = is_reduction
        self.persistent_reduction = is_reduction
        self.cooperative_reduction = False
        try:
            with self.use_range_trees(range_trees):
                yield
        finally:
            self.range_tree_nodes = saved_nodes
            self.numels = saved_numels
            self.inside_reduction = saved_inside_reduction
            self.persistent_reduction = saved_persistent_reduction
            self.cooperative_reduction = saved_cooperative_reduction

    def codegen_indexing(self, expr: sympy.Expr) -> sympy.Expr:
        expr = V.graph.sizevars.simplify_with_ranges(expr, self.var_ranges())
        for sym in sorted(expr.free_symbols, key=str):
            if sym in self.range_tree_nodes:
                # if indexing expression is complicated, we precompute it on the host side
                # and send the result as a kernel argument
                replacements = {}
                for ps in self.range_tree_nodes[sym].precomputed_args():  # type: ignore[index]
                    replacements[ps] = V.graph.sizevars.lookup_precomputed_size(ps)
                if len(replacements) > 0:
                    self.range_tree_nodes[sym].expr = sympy_subs(  # type: ignore[index]
                        self.range_tree_nodes[sym].expr,
                        replacements,  # type: ignore[index]
                    )
                self.range_tree_nodes[sym].codegen()  # type: ignore[index]
        return expr

    def codegen_nan_check(self) -> None:
        raise NotImplementedError("NYI: codegen_nan_check")

    def iteration_ranges_codegen_header(
        self,
        entry: IterationRangesRoot,
        code: IndentedBuffer,
    ) -> None:
        raise NotImplementedError("NYI: iteration_ranges_codegen_header")

    def deallocate_workspaces(self):
        wrapper = V.graph.wrapper_code
        for ws in reversed(self.args.workspace_args):
            wrapper.generate_workspace_deallocation(ws)

    def call_kernel(
        self, name: str, node: IRNode | None = None, deallocate_ws: bool = True
    ) -> None:
        raise NotImplementedError("NYI: call_kernel")

    @contextlib.contextmanager
    def mask_loads(self, mask: str | OpsWrapper, value: int | float) -> Iterator[str]:
        """Context manager to add an additional mask to tl.load/store"""
        prior = self._load_mask
        prior_val = self._load_other
        if prior:
            mask = ops.logical_and(mask, prior)

        mask = OpsWrapper._unwrap(mask)
        self._load_mask = mask
        self._load_other = value
        try:
            # TODO(jansel): do we need a reshape here?
            yield mask
        finally:
            self._load_mask = prior
            self._load_other = prior_val

    def get_strides_of_load(self, index: sympy.Expr) -> dict[sympy.Symbol, sympy.Expr]:
        """
        This gets the stride of the index for each of the tiling variables
        (technically, it does it at index 0)

        For example, if
        xindex = x0 + 512*x1 + 1024*r0
        x0 = (xindex//512)
        x1 = (xindex % 512)
        r0 = rindex // 1024

        this function would return
        {xindex: 512, rindex: 1024}
        """
        index_to_tile_indexes = {k: v.expr for k, v in self.range_tree_nodes.items()}
        index_in_tile_vars = sympy_subs(index, index_to_tile_indexes)  # type: ignore[arg-type]
        strides = {}
        for range_tree in self.range_trees:
            s = sympy_index_symbol(range_tree.name)
            strides[s] = sympy_subs(index_in_tile_vars, {s: 1}) - sympy_subs(
                index_in_tile_vars, {s: 0}
            )
        return strides

    @staticmethod
    def _map_tuple_or_scalar(fn, value):
        if isinstance(value, tuple):
            return tuple(map(fn, value))
        return fn(value)

    def estimate_flops(self) -> int | None:
        flops = [
            node.estimate_flops()
            for node in NodeScheduleMarker.only_nodes(
                self.features.indexing_node_schedule
            )
        ]
        return sum(filter(None, flops))

    def estimate_kernel_num_bytes(self):
        """
        Try the best to estimate the total size (in bytes) of the
        kernel's inputs and outputs, which is used for estimating the memory
        throughput of this kernel. This information is used for checking how
        far we are from the peak memory bandwidth. It's important that
        we want to avoid overestimating the sizes of the inputs and outputs,
        because it can wrongfully give us a very large memory traffic value,
        which may be even larger than the theoretical bandwidth and thus
        become very misleading. This is particularly problematic for cases
        where we slice some inputs. In those cases, we should only count
        the size of the "slices" instead of the original inputs, because
        only the slices contribute to the real memory traffic.
        """
        nbytes = []
        ninplace_args = len(unique(self.args.inplace_buffers.values()))
        _, call_args, _, _ = self.args.python_argdefs()
        buf_accesses = self.features.buf_accesses()

        # For pointwise and reduction kernels, this is the upper-bound numels
        # for the output buffer.
        # FIXME: This is not exactly right for cases like below:
        #    def foo(tensor0, tensor1):
        #        x0 = narrow(tensor0)
        #        return cat(x0, tensor1)
        # For this example, we will end up overestimate the size for the
        # slice s0. Potentially, we could have precise inputs information
        # if we maintained the original inputs of the Pointwise kernel created
        # for the "cat". However, I think it might be a bit overwhelming that
        # we add such complexity only for handling some particular cases for
        # benchmarking.
        out_numel = V.graph.sizevars.optimization_hint(
            sympy_product(self.numels.values())
        )
        for i, arg in enumerate(call_args):
            # "buf" may be narrowed. In this case, the number of memory accesses
            # should be estimated based on the reinterpreted layout.
            # On the other hand, buf may be broadcasted. In this case,
            # counting the size of the underline storage would give us
            # a better estimation in terms of memory accesses.
            if arg not in buf_accesses:
                nbytes.append(0)
                continue
            arg_numel = V.graph.get_numel(arg)
            buf_size = V.graph.sizevars.optimization_hint(arg_numel)
            if buf_size > out_numel:
                # This arg points to a buf that has been sliced.
                # We need to count each individual slice to have
                # a better estimation.
                indices = OrderedSet[Any]()
                no_index_dep_count = 0
                for dep in buf_accesses[arg]:
                    if isinstance(dep, (StarDep, WeakDep)):
                        indices.add(f"no_index_dep_{no_index_dep_count}")
                        no_index_dep_count += 1
                    else:
                        indices.add(dep.index)
                numel = len(indices) * out_numel
            else:
                numel = buf_size
            dtype = V.graph.get_dtype(arg)
            dtype_size = get_dtype_size(dtype)
            # pyrefly: ignore [bad-argument-type]
            nbytes.append(numel * dtype_size * (1 + int(i < ninplace_args)))
        return sum(nbytes)

    def warn_mix_layout(self, kernel_name):
        """
        Print message if the kernel have mixed layout inputs.
        Only care about 4D tensor for now.
        """
        if (
            len(self.args.input_buffers) == 1
            and len(self.args.output_buffers) == 1
            and len(self.args.inplace_buffers) == 0
        ):
            # even if input buffer and output buffer have different layout,
            # this can be a layout conversion kernel. No need to warn for
            # the mix layouts.
            return

        argdefs, call_args, _signature, _ = self.args.python_argdefs()
        uniform_stride_order = None
        # pyrefly: ignore [bad-assignment]
        for arg_name in call_args:
            buf = V.graph.try_get_buffer(arg_name)
            if not buf:
                continue
            layout = buf.get_layout()
            if len(layout.size) == 4:
                # ignore the tensor if only 1 dimension is non-zero
                if len([x for x in layout.size if x == 1]) == 3:
                    continue
                stride_order = ir.get_stride_order(layout.stride)
                if uniform_stride_order is None:
                    uniform_stride_order = stride_order
                elif uniform_stride_order != stride_order:
                    msg = yellow_text(
                        f"Expected stride order {uniform_stride_order}, but found stride order"
                        + f" {stride_order} for kernel {kernel_name}"
                    )
                    log.warning(msg)

                    stride_order_list = [
                        ir.get_stride_order(
                            V.graph.get_buffer(name).get_layout().stride
                        )
                        if V.graph.try_get_buffer(name)
                        else None
                        for name in call_args
                    ]
                    size_list = [
                        V.graph.get_buffer(name).get_layout().size
                        if V.graph.try_get_buffer(name)
                        else None
                        for name in call_args
                    ]
                    source_list = [
                        "GraphInput"
                        if name in V.graph.graph_inputs
                        else "IntermediateBuffer"
                        if name in V.graph.name_to_buffer
                        else None
                        for name in call_args
                    ]

                    argdef_names = [x.name for x in argdefs]
                    msg = yellow_text(
                        f"  param names {argdef_names}\n  buf names {call_args}\n  strides {stride_order_list}"
                        + f"\n  sizes {size_list}\n  sources {source_list}\n"
                    )
                    log.warning(msg)
                    return
        msg = green_text(
            f"All the inputs for the triton kernel {kernel_name} have uniform layout"
        )
        log.warning(msg)

    def welford_reduce_fallback(self, dtype, value):
        sum_ = ops.reduction(dtype, dtype, "sum", value)
        self.inside_reduction = False
        rnumel = ops.index_expr(self.features.reduction_numel, dtype)
        mean = ops.truediv(sum_, rnumel)

        self.inside_reduction = True
        dx = ops.sub(value, mean)
        dx2 = ops.mul(dx, dx)
        m2 = ops.reduction(dtype, dtype, "sum", dx2)
        return OpsWrapper._unwrap((mean, m2, rnumel))

    def prepare_softmax_twopass_fallback(self, dtype, value):
        vmax = ops.reduction(dtype, dtype, "fmax", value)
        sub = ops.sub(value, vmax)
        exp = ops.exp(sub)
        vsum = ops.reduction(dtype, dtype, "sum", exp)
        return OpsWrapper._unwrap((vmax, vsum))

    def codegen_kernel(self):
        raise NotImplementedError

    def codegen_body(self):
        pass

    def codegen_iteration_ranges_entry(self, entry: IterationRangesEntry):
        pass


@dataclasses.dataclass(frozen=True)
class _IterationSpace:
    """Source domain used to remap a pointwise body.

    ``groups`` are source-domain extents. ``values`` are the matching
    codegen-side symbolic index expressions in the outer kernel.

    For a grouped reduction body with logical ranges [B, D // G, G],
    ``groups`` may be [B, D // G, G] while ``values`` are the concrete
    symbols the parent kernel is using for those coordinates.
    """

    groups: Sequence[sympy.Expr]
    values: Sequence[sympy.Expr]


MaterializedSubParentValue = CSEVariable | tuple[CSEVariable, ...]


@dataclasses.dataclass(frozen=True)
class _SubParentSourceContract:
    """The codegen consequences of exact relations for one source name."""

    source_is_internal: bool
    parent_lanes: frozenset[int] | None


@dataclasses.dataclass(frozen=True)
class _LaneProjection:
    """How a lane-width value relates to parent-resolution computation.

    ``lane`` names which lane of ``parent`` the value is; None means every
    lane is equal and parent resolution used the value itself (a lifted
    per-group value). While ``split`` is False the value is a placeholder
    whose tl.split has not been emitted; consumers that fold onto the parent
    chain may keep it that way forever.
    """

    parent: CSEVariable
    lane: int | None
    split: bool


class _SubParentFusion(enum.Enum):
    DEFER = enum.auto()
    REJECT = enum.auto()
    FUSE = enum.auto()


def _select_lane(
    parts: tuple[CSEVariable, ...],
    lane: sympy.Expr,
) -> CSEVariable | None:
    for i, part in enumerate(parts):
        if V.graph.sizevars.statically_known_equals(lane, i):
            return part
    return None


@dataclasses.dataclass
class _DerivedIterationFamily:
    """Alternate range trees and forwarded values for a derived stage."""

    # Trees to swap onto the kernel while this stage runs
    range_trees: tuple[IterationRangesRoot, ...]
    # Rewrite body iter-var symbols to derived tree symbols (reduced-output)
    index_subs: dict[sympy.Symbol, sympy.Expr] = dataclasses.field(default_factory=dict)
    lane_index_subs: dict[sympy.Expr, sympy.Expr] = dataclasses.field(
        default_factory=dict
    )
    lane_source_sizes: tuple[sympy.Expr, ...] = ()
    flat_index_derived_tree: DerivedIterationRangesRoot | None = None
    _headers_emitted: bool = False

    def remap_index(self, index: sympy.Expr) -> sympy.Expr:
        return index.subs(self.index_subs)

    def is_active_on(self, kernel: SIMDKernel[Any]) -> bool:
        if len(kernel.range_trees) != len(self.range_trees):
            return False
        return all(
            active is expected
            for active, expected in zip(kernel.range_trees, self.range_trees)
        )

    def sub_parent_tree(self) -> DerivedIterationRangesRoot:
        if self.flat_index_derived_tree is None:
            raise AssertionError("sub-parent family must have a derived tree")
        return self.flat_index_derived_tree

    def mask_vars_for_shape(
        self, kernel: TritonKernel, shape: Sequence[int | str] | None
    ) -> OrderedSet[str]:
        """Masks from this iteration family that do not widen ``shape``."""
        if not self.is_active_on(kernel):
            raise AssertionError("derived iteration family must be active")
        if shape is None:
            return OrderedSet()
        ndim = kernel.triton_tensor_ndim()
        if len(shape) > ndim:
            raise AssertionError(f"value rank {len(shape)} exceeds kernel rank {ndim}")
        # Align lower-rank values to trailing kernel dimensions, matching
        # Triton broadcasting (for example, [R] is [1, R] in an [X, R] tile).
        value_shape = (*([1] * (ndim - len(shape))), *shape)
        mask_vars: OrderedSet[str] = OrderedSet()
        for tree in self.range_trees:
            mask_shape = tree.mask_shape(ndim)
            mask_shape = (*([1] * (ndim - len(mask_shape))), *mask_shape)
            if all(
                str(mask_dim) == "1" or str(mask_dim) == str(value_dim)
                for value_dim, mask_dim in zip(value_shape, mask_shape)
            ):
                mask_vars.add(tree.mask_name())
        kernel.filter_masks(mask_vars)
        return mask_vars

    def set_value_masks(
        self, kernel: TritonKernel, values: Iterable[CSEVariable]
    ) -> None:
        """Mark values as valid on their materialized derived-domain tiles.

        The planner proves exact divisibility, so the target-family mask is
        equivalent to projecting the source mask through every lane.
        """
        # Internal sources may materialize before epilogue activation. Their
        # parent body is still pending, so loop-local headers stay in that pass.
        with self.ensure_active(kernel):
            for value in values:
                value = cast("TritonCSEVariable", value)
                value.mask_vars = self.mask_vars_for_shape(kernel, value.shape)

    @contextlib.contextmanager
    def ensure_active(self, kernel: SIMDKernel[Any]):
        """Activate this family if it isn't already active on ``kernel``."""
        if self.is_active_on(kernel):
            yield
        else:
            with self.activate(kernel):
                yield

    def ensure_headers(self, kernel: SIMDKernel[Any]) -> None:
        # Called lazily from activate(). Reduced-output families may activate
        # more than once (the grouped reduction stores through the family, then
        # reduced-output epilogues run inside it), so emit derived headers once.
        # Parent-full families reuse the outer trees, so this stays a no-op.
        if self._headers_emitted:
            return
        for tree in self.range_trees:
            if isinstance(tree, DerivedIterationRangesRoot):
                # Looped derived trees depend on the current reduction-loop
                # offset, so emit them in the loop-local indexing buffer.
                # Non-looped trees can be emitted once in the kernel prologue.
                emit_in_loop_body = tree.is_loop and kernel.inside_reduction
                target = kernel.indexing_code if emit_in_loop_body else kernel.body
                kernel.iteration_ranges_codegen_header(tree, target)
        self._headers_emitted = True

    @contextlib.contextmanager
    def activate(self, kernel: SIMDKernel[Any]) -> Iterator[None]:
        # Temporarily switch the kernel's active iteration family so normal
        # load/store/indexing code interprets indices in this family's space.
        self.ensure_headers(kernel)
        with kernel.use_range_trees(self.range_trees):
            yield


@dataclasses.dataclass(frozen=True)
class _GroupedReductionVars:
    """Variables used to call the grouped-reduction body.

    ``iter_remapped`` and ``reduce_remapped`` are the iteration/reduction
    arguments passed to the grouped reduction's loop body. ``passthrough`` is
    the non-grouped axis, while ``group_index`` and ``local_reduction`` are
    the two pieces of the grouped parent axis after it is split into
    [num_groups, local_reduction_size]. ``group_index_var`` is None only for
    the single-group case, where the group index is the constant 0.
    """

    iter_remapped: list[sympy.Expr]
    reduce_remapped: list[sympy.Expr]
    passthrough_iter_var: sympy.Symbol
    group_index_var: sympy.Symbol | None
    group_index_expr: sympy.Expr
    local_reduction_var: sympy.Expr


@dataclasses.dataclass(frozen=True)
class _GroupedReductionLayout:
    """Geometry for decomposing one parent-tile axis into groups and lanes."""

    x_tree: IterationRangesRoot
    r_tree: IterationRangesRoot
    local_reduction_size: sympy.Expr
    local_reduction_in_r: bool

    @classmethod
    def from_kernel(
        cls,
        kernel: SIMDKernel[Any],
        local_reduction_size: sympy.Expr,
        local_reduction_in_r: bool,
    ) -> _GroupedReductionLayout:
        if len(kernel.range_trees) != 2:
            raise AssertionError(
                f"expected exactly 2 range trees, got {len(kernel.range_trees)}"
            )
        x_tree, r_tree = kernel.range_trees
        if x_tree.prefix != "x":
            raise AssertionError(f"expected x range tree, got {x_tree.prefix!r}")
        return cls(
            x_tree=x_tree,
            r_tree=r_tree,
            local_reduction_size=local_reduction_size,
            local_reduction_in_r=local_reduction_in_r,
        )

    @property
    def group_tree(self) -> IterationRangesRoot:
        """The tree decomposed into [num_groups, local_reduction_size]."""
        return self.r_tree if self.local_reduction_in_r else self.x_tree

    @property
    def passthrough_tree(self) -> IterationRangesRoot:
        """The tree that passes through unchanged (not grouped)."""
        return self.x_tree if self.local_reduction_in_r else self.r_tree

    @property
    def parent_axis(self) -> int:
        # Axis of the grouped parent dimension within the 2D [x, r] tile.
        return 1 if self.local_reduction_in_r else 0

    @property
    def group_prefix(self) -> str:
        return "nested_" + self.group_tree.prefix.upper().removesuffix("_")

    @property
    def local_reduction_size_sym(self) -> sympy.Symbol:
        return sympy.Symbol(
            f"{self.group_prefix}_LOCAL_REDUCTION_SIZE",
            integer=True,
            positive=True,
        )

    @property
    def reduced_block_sym(self) -> sympy.Symbol:
        return sympy.Symbol(
            f"{self.group_prefix}_REDUCED_BLOCK",
            integer=True,
            positive=True,
        )

    @property
    def parent_block(self) -> str:
        return self.group_tree.block_size_str()

    @property
    def passthrough_block(self) -> str:
        return self.passthrough_tree.block_size_str()

    @property
    def num_groups(self) -> sympy.Expr:
        return FloorDiv(self.group_tree.numel, self.local_reduction_size)

    @property
    def num_groups_str(self) -> str:
        return str(self.reduced_block_sym)

    @property
    def local_reduction_size_dim(self) -> str:
        return str(self.local_reduction_size_sym)

    @property
    def reshape_shape(self) -> tuple[str, str, str]:
        """Shape used before the local group reduction."""
        if self.local_reduction_in_r:
            return (
                self.passthrough_block,
                self.num_groups_str,
                self.local_reduction_size_dim,
            )
        return (
            self.num_groups_str,
            self.local_reduction_size_dim,
            self.passthrough_block,
        )

    @property
    def reduce_axis(self) -> int:
        """Axis reduced in [passthrough, num_groups, local_reduction_size]."""
        return 2 if self.local_reduction_in_r else 1

    @property
    def output_shape(self) -> tuple[str, str]:
        if self.local_reduction_in_r:
            return (self.passthrough_block, self.num_groups_str)
        return (self.num_groups_str, self.passthrough_block)

    def _grouped_axis_named_constants(
        self, tree: IterationRangesRoot
    ) -> tuple[tuple[sympy.Symbol, sympy.Expr, bool], ...]:
        is_constexpr = isinstance(self.local_reduction_size, (int, sympy.Integer))
        return (
            (
                self.local_reduction_size_sym,
                self.local_reduction_size,
                is_constexpr,
            ),
            (
                self.reduced_block_sym,
                FloorDiv(tree.block_size(), self.local_reduction_size_sym),
                is_constexpr,
            ),
        )

    def parent_dim(self, shape: Sequence[int | str] | None) -> str | None:
        if shape is None:
            return None
        if len(shape) == 2:
            return str(shape[self.parent_axis])
        if len(shape) == 1 and V.graph.sizevars.statically_known_equals(
            self.passthrough_tree.numel, 1
        ):
            return str(shape[0])
        return None

    def construct_group_reduction_vars(
        self,
        body: Any,
    ) -> _GroupedReductionVars:
        if V.graph.sizevars.statically_known_equals(self.num_groups, 1):
            # Degenerate grouped axis: the parent dimension is exactly one
            # group. Reuse the parent full-range symbol for the group lane so
            # remapped shared-input loads CSE with the outer-reduction load.
            group_index_expr = sympy.S.Zero
            group_index_var = None
            local_reduction_var = self.group_tree.full_range().symbol()
        else:
            group_index_var, local_reduction_var = self.group_tree.construct(
                [self.num_groups, self.local_reduction_size]
            )
            group_index_expr = group_index_var
        # The passthrough axis is not split; it is reconstructed as a single
        # loop variable so the grouped body can still address the unchanged
        # parent-tile dimension.
        passthrough_var = self.passthrough_tree.construct(
            [self.passthrough_tree.numel]
        )[0]

        reduce_remapped = [local_reduction_var]
        if len(body.iter_vars) == 2:
            iter_remapped = (
                [passthrough_var, group_index_expr]
                if self.local_reduction_in_r
                else [group_index_expr, passthrough_var]
            )
        elif len(body.iter_vars) == 1:
            # 1 iter var: flatten passthrough_tree and group index into one index.
            iter_remapped = [
                passthrough_var * self.num_groups + group_index_expr
                if self.local_reduction_in_r
                else group_index_expr * self.passthrough_tree.numel + passthrough_var
            ]
        else:
            raise AssertionError("nested grouped reduction expects 1 or 2 iter vars")

        return _GroupedReductionVars(
            iter_remapped,
            reduce_remapped,
            passthrough_var,
            group_index_var,
            group_index_expr,
            local_reduction_var,
        )

    def make_reduced_output_family(
        self,
        group_reduction_vars: _GroupedReductionVars,
    ) -> _DerivedIterationFamily:
        def build(tree: IterationRangesRoot) -> IterationRangesRoot:
            if tree is not self.group_tree:
                # Only the grouped axis changes shape in the reduced-output
                # family. Reuse the passthrough tree directly so we do not emit
                # duplicate index/mask headers like reduced_xindex = xindex.
                return tree
            return DerivedIterationRangesRoot(
                tree,
                numel=FloorDiv(tree.numel, self.local_reduction_size),
                block_size=self.reduced_block_sym,
                block_offset=FloorDiv(
                    tree.block_offset(), self.local_reduction_size_sym
                ),
                named_constants=self._grouped_axis_named_constants(tree),
            )

        reduced_x_tree = build(self.x_tree)
        reduced_r_tree = build(self.r_tree)
        index_subs: dict[sympy.Symbol, sympy.Expr] = {}
        reduced_passthrough_tree = (
            reduced_x_tree if self.local_reduction_in_r else reduced_r_tree
        )
        reduced_group_tree = (
            reduced_r_tree if self.local_reduction_in_r else reduced_x_tree
        )
        index_subs[group_reduction_vars.passthrough_iter_var] = (
            reduced_passthrough_tree.full_range().symbol()
        )
        if group_reduction_vars.group_index_var is not None:
            # The single-group case uses constant 0 for the group lane, so
            # there is no constructed group-index symbol to rewrite.
            index_subs[group_reduction_vars.group_index_var] = (
                reduced_group_tree.full_range().symbol()
            )
        return _DerivedIterationFamily(
            index_subs=index_subs,
            range_trees=(reduced_x_tree, reduced_r_tree),
        )

    def make_parent_full_family(
        self,
    ) -> _DerivedIterationFamily:
        return _DerivedIterationFamily(
            range_trees=(self.x_tree, self.r_tree),
        )

    def parent_full_iteration_values(
        self, group_reduction_vars: _GroupedReductionVars
    ) -> _IterationSpace:
        if not self.local_reduction_in_r:
            source_groups = [
                self.num_groups,
                self.local_reduction_size,
                self.passthrough_tree.numel,
            ]
            source_values = [
                group_reduction_vars.group_index_expr,
                group_reduction_vars.local_reduction_var,
                group_reduction_vars.passthrough_iter_var,
            ]
            return _IterationSpace(
                source_groups,
                source_values,
            )
        return _IterationSpace(
            [self.x_tree.numel, self.r_tree.numel],
            [self.x_tree.full_range().symbol(), self.r_tree.full_range().symbol()],
        )

    def child_block(self, factor: int) -> str:
        if factor == self.local_reduction_size:
            return self.num_groups_str
        return str(FloorDiv(self.group_tree.block_size(), factor))

    def make_sub_parent_family(self, factor: int) -> _DerivedIterationFamily:
        if not self.local_reduction_in_r:
            raise AssertionError("sub-parent iteration requires a reduction in R")
        derived_tree = DerivedIterationRangesRoot(
            self.group_tree,
            numel=FloorDiv(self.group_tree.numel, factor),
            block_size=(
                self.reduced_block_sym
                if factor == self.local_reduction_size
                else FloorDiv(self.group_tree.block_size(), factor)
            ),
            block_offset=FloorDiv(self.group_tree.block_offset(), factor),
            name_suffix=f"lane{factor}",
            named_constants=self._grouped_axis_named_constants(self.group_tree),
        )
        # Usually the flattened extent directly proves divisibility by the
        # factor. Nested codegen may instead retain an opaque but equivalent
        # extent, so expose its known num_groups * group_size structure. The
        # planner has already proved that group_size is divisible by factor.
        lane_index_subs = scheduler.NestedReduction.try_get_sub_parent_extent_subs(
            self.group_tree.numel, factor
        )
        if lane_index_subs is None:
            grouped_extent = V.graph.sizevars.simplify(
                self.num_groups * self.local_reduction_size
            )
            if not V.graph.sizevars.statically_known_equals(
                self.group_tree.numel, grouped_extent
            ):
                raise AssertionError(
                    "sub-parent extent does not match its grouped layout"
                )
            lane_index_subs = {self.group_tree.numel: grouped_extent}
        return _DerivedIterationFamily(
            range_trees=(self.x_tree, derived_tree),
            flat_index_derived_tree=derived_tree,
            lane_index_subs=lane_index_subs,
            lane_source_sizes=(self.x_tree.numel, self.r_tree.numel),
        )

    def sub_parent_iteration_values(
        self,
        family: _DerivedIterationFamily,
        factor: int,
        output_lanes: int = 1,
        output_lane: int = 0,
    ) -> _IterationSpace:
        """The iteration space one lane sees: the grouped axis divided by ``factor``.

        The x extent is unchanged -- only the grouped axis shrinks, since the
        split happens inside a group.
        """
        sub_parent_tree = family.sub_parent_tree()
        group_var, pair_var = sub_parent_tree.construct(
            [self.num_groups, FloorDiv(self.local_reduction_size, factor)]
        )
        source_groups = [
            self.x_tree.numel,
            self.num_groups,
            FloorDiv(self.local_reduction_size, factor) * output_lanes,
        ]
        source_values = [
            self.x_tree.full_range().symbol(),
            group_var,
            pair_var * output_lanes + output_lane,
        ]
        return _IterationSpace(
            source_groups,
            source_values,
        )

    def maybe_broadcast_value_to_parent_resolution(
        self,
        kernel: TritonKernel,
        value: CSEVariable,
    ) -> CSEVariable:
        if value.dtype is None:
            raise AssertionError("value must have a known dtype")
        if value.shape is None or len(value.shape) < 2:
            # Some scalar or opaque CSE values do not carry block-shape
            # metadata. Pointwise consumers can still rely on Triton
            # broadcasting, unlike grouped-reduction reshape inputs.
            return value

        return self._broadcast_value_to_parent_resolution(
            kernel,
            value,
            materialize_singleton=False,
        )

    def ensure_parent_tile_resolution(
        self,
        kernel: TritonKernel,
        value: CSEVariable,
    ) -> CSEVariable:
        if value.dtype is None:
            raise AssertionError("value must have a known dtype")
        if not (value.shape is not None and len(value.shape) >= 2):
            raise AssertionError(
                "grouped reduction input must have a known parent-tile shape"
            )

        return self._broadcast_value_to_parent_resolution(
            kernel,
            value,
            materialize_singleton=True,
        )

    def materialize_value_at_sub_parent_resolution(
        self,
        kernel: TritonKernel,
        family: _DerivedIterationFamily,
        factor: int,
        value: CSEVariable,
    ) -> MaterializedSubParentValue | None:
        """Project a live value to the sub-parent tile indicated by its shape."""
        if value.dtype is None:
            raise AssertionError("sub-parent value must have a known dtype")
        shape = value.shape
        if shape is None:
            return None
        # Scalar loads are lane-invariant and need no split.
        if shape == ():
            return value
        parent_dim = self.parent_dim(shape)
        if parent_dim is None:
            return None
        if parent_dim == "1":
            return value
        # When group_size == factor, one child element is one group. Check the
        # child width before the group width so this remains a direct use.
        if parent_dim == self.child_block(factor):
            family.set_value_masks(kernel, (value,))
            return value
        if parent_dim == self.num_groups_str:
            # Lift to the parent tile and split it like a parent value. Every
            # lane is equal, but reshaping straight to lane width lands in a
            # different Triton layout than the split parent values it meets,
            # which costs a shared-memory conversion per element.
            value = self._broadcast_value_to_parent_resolution(
                kernel, value, materialize_singleton=False
            )
            shape = value.shape
            parent_dim = self.parent_block
        if parent_dim != self.parent_block or shape is None:
            return None
        reshape_shape, part_shape = self.sub_parent_split_shapes(family, factor, shape)
        parts = tuple(
            kernel.cse.newvar(bounds=value.bounds, dtype=value.dtype, shape=part_shape)
            for _ in range(factor)
        )
        kernel.emit_split_via_reshape(value, reshape_shape, tuple(map(str, parts)))
        family.set_value_masks(kernel, parts)
        return parts

    def sub_parent_split_shapes(
        self,
        family: _DerivedIterationFamily,
        factor: int,
        shape: Sequence[int | str],
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Reshape and per-lane shapes that split a parent tile into lanes."""
        child_block = family.sub_parent_tree().block_size_str()
        factor_dim = str(factor)
        if len(shape) == 2:
            # make_sub_parent_family requires the split parent axis to be R,
            # so reshape can expose the lane factor on the trailing axis.
            passthrough_dim = str(shape[1 - self.parent_axis])
            return (passthrough_dim, child_block, factor_dim), (
                passthrough_dim,
                child_block,
            )
        return (child_block, factor_dim), (child_block,)

    def _broadcast_value_to_axis_resolution(
        self,
        kernel: TritonKernel,
        value: CSEVariable,
        *,
        parent_extent: str,
        elems_per_group: str,
    ) -> CSEVariable:
        """Broadcast a per-group value across the elements of its group.

        Used for values constant within a group (a scale, say) so they can be
        combined with per-element values without a reload.
        """
        if value.dtype is None:
            raise AssertionError("broadcast value must have a known dtype")
        if value.shape is None:
            raise AssertionError("broadcast value must have a known shape")
        num_groups = self.num_groups_str
        if len(value.shape) == 1:
            if not V.graph.sizevars.statically_known_equals(
                self.passthrough_tree.numel, 1
            ):
                raise AssertionError("rank-1 broadcast requires singleton passthrough")
            prefix: tuple[str, ...] = ()
        else:
            prefix = (self.passthrough_block,)
        final_shape = (*prefix, parent_extent)
        return kernel.emit_broadcast_via_reshape(
            value=value,
            pre_broadcast_shape=(*prefix, num_groups, 1),
            broadcast_shape=(*prefix, num_groups, elems_per_group),
            final_shape=final_shape,
            dtype=value.dtype,
            out_shape=final_shape,
        )

    def _broadcast_value_to_parent_resolution(
        self,
        kernel: TritonKernel,
        value: CSEVariable,
        *,
        materialize_singleton: bool,
    ) -> CSEVariable:
        if value.dtype is None:
            raise AssertionError("value must have a known dtype")
        if not (value.shape is not None and len(value.shape) >= 2):
            raise AssertionError("value must have a known parent-tile shape")
        parent_dim = str(value.shape[self.parent_axis])
        if parent_dim == self.parent_block or (
            parent_dim == "1" and not materialize_singleton
        ):
            return value

        passthrough_extent = self.passthrough_block
        parent_extent = self.parent_block
        if parent_dim == "1":
            # A parent-axis singleton already broadcasts semantically, but the
            # grouped reduction still needs a full parent tile before reshape.
            if self.local_reduction_in_r:
                pre_broadcast_shape = (passthrough_extent, 1)
                broadcast_shape = (passthrough_extent, parent_extent)
                final_shape = (passthrough_extent, parent_extent)
            else:
                pre_broadcast_shape = (1, passthrough_extent)
                broadcast_shape = (parent_extent, passthrough_extent)
                final_shape = (parent_extent, passthrough_extent)
        elif self.local_reduction_in_r:
            num_groups = self.num_groups_str
            local_reduction_size = self.local_reduction_size_dim
            # [X, groups] -> [X, groups, 1] -> [X, groups, G] -> [X, R]
            pre_broadcast_shape = (passthrough_extent, num_groups, 1)
            broadcast_shape = (passthrough_extent, num_groups, local_reduction_size)
            final_shape = (passthrough_extent, parent_extent)
        else:
            num_groups = self.num_groups_str
            local_reduction_size = self.local_reduction_size_dim
            # [groups, R] -> [groups, 1, R] -> [groups, G, R] -> [X, R]
            pre_broadcast_shape = (num_groups, 1, passthrough_extent)
            broadcast_shape = (num_groups, local_reduction_size, passthrough_extent)
            final_shape = (parent_extent, passthrough_extent)
        value = kernel.emit_broadcast_via_reshape(
            value=value,
            pre_broadcast_shape=pre_broadcast_shape,
            broadcast_shape=broadcast_shape,
            final_shape=final_shape,
            dtype=value.dtype,
            out_shape=final_shape,
        )
        return value


@dataclasses.dataclass(frozen=True)
class _ParentFullLoadTransform:
    """Lift loaded values to parent-full resolution when needed."""

    kernel: TritonKernel
    layout: _GroupedReductionLayout

    def apply(self, value: CSEVariable) -> CSEVariable:
        return self.layout.maybe_broadcast_value_to_parent_resolution(
            self.kernel,
            value,
        )


class _GroupedReductionOpsHandler(WrapperHandler):  # type: ignore[type-arg]
    """Group-reduction stage handler: reshape parent-full tile into
    [num_groups, local_reduction_size], reduce over the local axis, and store
    the result.
    Loads go through the normal CSE path, then may be lifted to parent
    resolution before the reshape.
    """

    def __init__(
        self,
        inner,
        kernel: TritonKernel,
        *,
        layout: _GroupedReductionLayout,
        family: _DerivedIterationFamily,
        load_transform: _ParentFullLoadTransform | None = None,
    ):
        super().__init__(inner)
        self._kernel = kernel
        self._layout = layout
        self._family = family
        self._load_transform = load_transform

    def load(self, name: str, index: sympy.Expr) -> CSEVariable:
        value = self._inner.load(name, index)
        if self._load_transform is not None:
            # Used when a nested stage reads reduced values that must be lifted
            # back to parent-tile resolution before this body consumes them.
            value = self._load_transform.apply(value)
        return value

    def reduction(
        self,
        dtype: torch.dtype,
        src_dtype: torch.dtype,
        reduction_type: str,
        value: CSEVariable,
    ) -> CSEVariable:
        """Reshape the parent-full tile and reduce over the local reduction."""
        from .triton import low_precision_fp, triton_type, upcast_compute_type

        k = self._kernel
        value = self._layout.ensure_parent_tile_resolution(k, value)
        # The grouped-reduction reshape uses the grouped-axis named constants
        # from the reduced-output family, so emit the derived headers before
        # we materialize the reshape line.
        self._family.ensure_headers(k)
        value_dtype = value.dtype
        if value_dtype is None:
            raise AssertionError("value must have a known dtype")
        # As in TritonKernel.reduction, low-precision floats reduce in float32,
        # also when codegen_upcast_to_fp32 leaves the loaded tile in its dtype,
        # and the result is handed back in the compute type of its dtype.
        upcast = low_precision_fp(src_dtype) or low_precision_fp(value_dtype)
        if upcast and value_dtype != torch.float32:
            value_dtype = torch.float32
            value = k.cse.generate(
                k.compute,
                f"{value}.to(tl.float32)",
                dtype=value_dtype,
                shape=value.shape,
            )
        reshaped = k.emit_reshape(value, self._layout.reshape_shape, value_dtype)
        k.num_reduction += 1
        result = k.emit_reduce(
            reshaped,
            reduction_type,
            self._layout.reduce_axis,
            torch.float32 if upcast else dtype,
            self._layout.output_shape,
        )
        compute_dtype = upcast_compute_type(dtype)
        if upcast and result.dtype != compute_dtype:
            result = k.cse.generate(
                k.compute,
                f"{result}.to({triton_type(compute_dtype)})",
                dtype=compute_dtype,
                shape=result.shape,
            )
        return result

    def store_reduction(self, name: str, index: sympy.Expr, value: CSEVariable) -> None:
        remapped_index = self._family.remap_index(index)
        with self._family.ensure_active(self._kernel):
            self._inner.store(name, remapped_index, value)


class _NativeMatmulRowLoadHandler(WrapperHandler):  # type: ignore[type-arg]
    """Reshape native matmul [YBLOCK, XBLOCK, 1] tile values into the rank-2
    [YBLOCK, XBLOCK] row space."""

    def __init__(self, inner, kernel: TritonKernel, tile_buffers: OrderedSet[str]):
        super().__init__(inner)
        self._kernel = kernel
        self._tile_buffers = tile_buffers

    def load(self, name: str, index: sympy.Expr) -> CSEVariable:
        value = self._inner.load(name, index)
        if name in self._kernel.cse.store_cache:
            if value.dtype is None:
                raise AssertionError("native matmul row source must have a known dtype")
            buffer_dtype = V.graph.get_dtype(name)
            if value.dtype != buffer_dtype:
                compute_dtype = value.dtype
                value = self._inner.to_dtype(
                    value,
                    buffer_dtype,
                    src_dtype=compute_dtype,
                    use_compute_types=False,
                )
                value = self._inner.to_dtype(
                    value,
                    compute_dtype,
                    src_dtype=buffer_dtype,
                )
        if name in self._tile_buffers:
            if value.dtype is None:
                raise AssertionError(
                    "native matmul tile source must have a known dtype"
                )
            shape = self._kernel.dense_size_list()
            value = self._kernel.emit_reshape(value, shape, value.dtype)
        return value


class _PointwiseRemapHandler(WrapperHandler):  # type: ignore[type-arg]
    """Pointwise bodies at a remapped iteration range.

    Unlike _GroupedReductionOpsHandler (which performs reshape+reduce), this
    handler runs pure pointwise bodies for reduced/parent-full prologues
    and epilogues. Loads use forwarded values when available, then fall back to
    normal CSE after index remapping and an optional resolution transform.
    """

    def __init__(
        self,
        inner,
        kernel: SIMDKernel[Any],
        *,
        family: _DerivedIterationFamily,
        load_transform: _ParentFullLoadTransform | None = None,
        value_resolver: _SubParentValueResolver | None = None,
    ):
        super().__init__(inner)
        self._kernel = kernel
        self._family = family
        self._load_transform = load_transform
        self._value_resolver = value_resolver

    def load(self, name: str, index: sympy.Expr) -> CSEVariable:
        planned = False
        if self._value_resolver is not None:
            planned = self._value_resolver.is_planned(name)
            if planned:
                value = self._value_resolver.resolve_load(name, index)
                if value is not None:
                    return value
        remapped_index = self._family.remap_index(index)
        with self._family.ensure_active(self._kernel):
            if not planned:
                value = self._inner.load(name, remapped_index)
            else:
                value = self._load_without_store_forwarding(name, remapped_index)
        if self._load_transform is not None:
            value = self._load_transform.apply(value)
        return value

    def _load_without_store_forwarding(
        self, name: str, index: sympy.Expr
    ) -> CSEVariable:
        """Emit a normal load without name-only store forwarding.

        Keep invalidation, indirect loads, load accounting, and tracing aligned
        with CSEProxy.load; only its store-cache lookup is intentionally omitted.
        """
        kernel = self._kernel
        if name in kernel.cse.invalidated_stores:
            kernel.must_keep_buffers.add(name)
        if free_symbol_is_type(index, SymT.TMP):
            return kernel.indirect_load(name, index)
        value = kernel.load(name, index)
        if value.use_count == 1:
            kernel.num_load += 1
        kernel.record_op_trace("load", (name, index), {}, value)
        return value

    def store(
        self,
        name: str,
        index: sympy.Expr,
        value: CSEVariable,
        mode: Any = None,
    ) -> None:
        k = self._kernel
        value = self._materialize_group_width(value)
        remapped_index = self._family.remap_index(index)
        with self._family.ensure_active(k):
            self._inner.store(name, remapped_index, value, mode=mode)

    def _is_group_width_value(self, value: Any) -> bool:
        """Whether ``value`` is an ordinary CSE value at group resolution."""
        return (
            self._value_resolver is not None
            and isinstance(value, CSEVariable)
            and self._value_resolver.is_group_width_shape(value.shape)
        )

    def _materialize_group_width(self, value: Any) -> Any:
        """Widen a group-resolution CSE value when the next operation requires it."""
        if self._value_resolver is None or not isinstance(value, CSEVariable):
            return value
        return self._value_resolver.materialize_group_width(value)

    def _operation_preserves_group_width(
        self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> bool:
        if self._value_resolver is None:
            return False
        if name not in registered_pointwise_ops:
            return False
        try:
            shape = getattr(ShapePropagationOpsHandler(), name)(*args, **kwargs)
        except (AssertionError, NotImplementedError, TypeError):
            return False
        return self._value_resolver.is_group_width_shape(shape)

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if self._value_resolver is None:
            return super()._default(name, args, kwargs)
        group_width_input = any(
            self._is_group_width_value(value)
            for value in pytree.tree_leaves((args, kwargs))
        )
        if group_width_input and self._operation_preserves_group_width(
            name, args, kwargs
        ):
            result = super()._default(name, args, kwargs)
            if not self._is_group_width_value(result):
                raise AssertionError(f"ops.{name} did not preserve group width")
            return result
        args, kwargs = pytree.tree_map(self._materialize_group_width, (args, kwargs))
        return super()._default(name, args, kwargs)

    def masked(self, mask: Any, body: Callable[[], Any], other: Any) -> Any:
        """Materialize group-width values before they leave a masked callback."""
        if self._value_resolver is None:
            return self._inner.masked(mask, body, other)

        def materialized_body() -> Any:
            return pytree.tree_map(self._materialize_group_width, body())

        materialized_body.graph = body.graph  # type: ignore[attr-defined]
        return self._inner.masked(
            self._materialize_group_width(mask),
            materialized_body,
            self._materialize_group_width(other),
        )


class _SubParentValueResolver(WrapperHandler):  # type: ignore[type-arg]
    """Use exhaustive access proofs as a per-name sub-parent replay contract."""

    def __init__(
        self,
        inner,
        kernel: TritonKernel,
        layout: _GroupedReductionLayout,
        sub_parent_family: _DerivedIterationFamily,
        *,
        access_relations: tuple[scheduler.SubParentAccessRelation, ...],
        sub_parent_factor: int,
    ):
        super().__init__(inner)
        self._kernel = kernel
        self._layout = layout
        self._sub_parent_family = sub_parent_family
        self._sub_parent_factor = sub_parent_factor
        # Fusion checks each access. Replay only needs their consistent per-name
        # consequences: capture role and any permitted parent lanes.
        relations_by_name: dict[str, list[scheduler.SubParentAccessRelation]] = (
            collections.defaultdict(list)
        )
        consumer_lanes: dict[MemoryDep, int] = {}
        for relation in access_relations:
            if relation.parent_lane is not None:
                consumer = relation.consumer_access.normalize()
                prior_lane = consumer_lanes.setdefault(consumer, relation.parent_lane)
                if prior_lane != relation.parent_lane:
                    raise AssertionError(
                        f"consumer access has multiple lanes: {consumer}"
                    )
            relations_by_name[relation.consumer_access.name].append(relation)
        self._contracts: dict[str, _SubParentSourceContract] = {}
        for name, relations in relations_by_name.items():
            source_sets = OrderedSet(
                [frozenset(relation.source_accesses) for relation in relations]
            )
            source_roles = OrderedSet(
                [relation.requires_live_source for relation in relations]
            )
            parent_lanes = OrderedSet([relation.parent_lane for relation in relations])
            if len(source_sets) != 1:
                raise AssertionError(f"mixed source accesses for {name}")
            if len(source_roles) != 1:
                raise AssertionError(f"mixed source roles for {name}")
            if None in parent_lanes and len(parent_lanes) != 1:
                raise AssertionError(f"mixed direct and lane relations for {name}")
            allowed_lanes = (
                None
                if None in parent_lanes
                else cast("frozenset[int]", frozenset(parent_lanes))
            )
            self._contracts[name] = _SubParentSourceContract(
                source_is_internal=next(iter(source_roles)),
                parent_lanes=allowed_lanes,
            )
        self._values: dict[str, OrderedSet[CSEVariable]] = {}
        self._materialized: dict[CSEVariable, MaterializedSubParentValue] = {}
        self._lane_projections: dict[CSEVariable, _LaneProjection] = {}
        # Pointwise results at parent resolution, recorded as they are
        # emitted, so a lane replay of the same op can fold onto them.
        self._parent_twins: dict[str, CSEVariable] = {}

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        folded = self._try_fold_lane_op(name, args, kwargs)
        if folded is not None:
            return folded
        args, kwargs = pytree.tree_map(self._resolve_pending, (args, kwargs))
        result = getattr(self._inner, name)(*args, **kwargs)
        self._record_parent_twin(name, args, kwargs, result)
        return result

    @staticmethod
    def _twin_key(name: str, args: Sequence[Any], kwargs: dict[str, Any]) -> str:
        """The same equivalence CSE uses -- op plus operand names -- keyed
        before formatting instead of after."""
        parts = [name]
        parts.extend(
            f"v{arg}" if isinstance(arg, CSEVariable) else f"c{arg!r}" for arg in args
        )
        parts.extend(f"{key}={value!r}" for key, value in sorted(kwargs.items()))
        return "\0".join(parts)

    def _record_parent_twin(
        self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any], result: Any
    ) -> None:
        if name not in registered_pointwise_ops or self._kernel._load_mask is not None:
            return
        if not isinstance(result, CSEVariable) or result.shape is None:
            return
        if self._layout.parent_dim(result.shape) != self._layout.parent_block:
            return
        if any(isinstance(value, CSEVariable) for value in kwargs.values()):
            return
        self._parent_twins[self._twin_key(name, args, kwargs)] = result

    def _is_lane_invariant(self, value: CSEVariable) -> bool:
        shape = value.shape
        if shape is None:
            return False
        return shape == () or self._layout.parent_dim(shape) == "1"

    def _resolve_pending(self, value: Any) -> Any:
        """Split a deferred lane value now that a consumer needs it."""
        if not isinstance(value, CSEVariable):
            return value
        projection = self._lane_projections.get(value)
        if projection is None or projection.split or projection.lane is None:
            return value
        materialized = self._materialize(projection.parent)
        if not isinstance(materialized, tuple):
            raise AssertionError("pending lane value lost its parent tile")
        real = _select_lane(materialized, sympy.Integer(projection.lane))
        if real is None:
            raise AssertionError(f"invalid pending lane {projection.lane}")
        self._lane_projections[real] = dataclasses.replace(projection, split=True)
        return real

    def _try_fold_lane_op(
        self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> CSEVariable | None:
        """Replay a lane pointwise op as the lane of its parent-resolution twin.

        The epilogue body recomputes the parent's pointwise chain per lane from
        split loads. When the same op ran on the same operands at parent
        resolution, its recorded result already holds every lane, so the chain
        collapses into one split of its final value. The split is deferred so
        intermediate lanes never reach the generated code. Bitcasts of fully
        consumed sources may create that parent result first.
        """
        if name not in registered_pointwise_ops or self._kernel._load_mask is not None:
            return None
        if not self._lane_projections:
            return None
        if any(isinstance(v, CSEVariable) for v in kwargs.values()):
            return None
        lane: int | None = None
        parent_args: list[Any] = []
        for arg in args:
            if isinstance(arg, CSEVariable):
                projection = self._lane_projections.get(arg)
                if projection is not None and projection.lane is not None:
                    if lane is not None and lane != projection.lane:
                        return None
                    lane = projection.lane
                    parent_args.append(projection.parent)
                elif projection is not None or self._is_lane_invariant(arg):
                    parent_args.append(arg)
                else:
                    return None
            elif isinstance(arg, (tuple, list)):
                return None
            else:
                parent_args.append(arg)
        if lane is None:
            return None
        parent_value = self._parent_twins.get(self._twin_key(name, parent_args, kwargs))
        if parent_value is None and name == "to_dtype_bitcast":
            # Sparse readers do not amortize a new tile conversion and split.
            # Restrict synthesis to original sources, rather than cast chains.
            if not any(
                parent_args[0] in values
                and (lanes := self._contracts[source].parent_lanes) is not None
                and len(lanes) == self._sub_parent_factor
                for source, values in self._values.items()
            ):
                return None
            # An already split source would gain a second, full split.
            if parent_args[0] in self._materialized or not (
                self._kernel.cse.contains_value(parent_args[0])
            ):
                return None
            parent_value = self._inner.to_dtype_bitcast(*parent_args, **kwargs)
            self._record_parent_twin(name, tuple(parent_args), kwargs, parent_value)
        if parent_value is None or parent_value.shape is None:
            return None
        if not self._kernel.cse.contains_value(cast("TritonCSEVariable", parent_value)):
            return None
        _, part_shape = self._layout.sub_parent_split_shapes(
            self._sub_parent_family, self._sub_parent_factor, parent_value.shape
        )
        placeholder = self._kernel.cse.newvar(
            bounds=parent_value.bounds, dtype=parent_value.dtype, shape=part_shape
        )
        self._lane_projections[placeholder] = _LaneProjection(
            parent_value, lane, split=False
        )
        return placeholder

    def _record(self, name: str, value: CSEVariable, *, store: bool) -> None:
        """Cache a value when its operation can produce the planned source."""
        # Keep mask/fill ownership in TritonKernelOverrides.masked. Guarded external
        # sources reload normally; a required in-kernel source remains a loud miss.
        if self._kernel._load_mask is not None:
            return
        contract = self._contracts.get(name)
        if contract is None or store != contract.source_is_internal:
            return
        if contract.source_is_internal:
            # The unique writer may be replayed for each output lane. Its latest
            # value is the one visible to consumers in that replay.
            for prior in self._values.get(name, ()):
                self._materialized.pop(prior, None)
            self._values[name] = OrderedSet([value])
        else:
            # Equivalent external accesses can expose different live shapes.
            self._values.setdefault(name, OrderedSet()).add(value)
        self._materialized.pop(value, None)

    def load(self, name: str, index: sympy.Expr) -> TritonCSEVariable:
        """Record an external source load after ordinary codegen emits it."""
        value = cast("TritonCSEVariable", self._inner.load(name, index))
        self._record(name, value, store=False)
        return value

    def store(
        self,
        name: str,
        index: sympy.Expr,
        value: CSEVariable,
        mode: Any = None,
    ) -> None:
        """Record a non-atomic source store after ordinary codegen emits it."""
        value = self._resolve_pending(value)
        self._inner.store(name, index, value, mode=mode)
        # Atomic stores expose the update operand, not the resulting memory value.
        if mode is None:
            self._record(name, value, store=True)

    def store_reduction(self, name: str, index: sympy.Expr, value: CSEVariable) -> None:
        """Record an in-kernel reduction source after ordinary codegen emits it."""
        value = self._resolve_pending(value)
        self._inner.store_reduction(name, index, value)
        self._record(name, value, store=True)

    def _materialize(self, value: CSEVariable) -> MaterializedSubParentValue | None:
        """Cache a live source at sub-parent resolution."""
        if not self._kernel.cse.contains_value(cast("TritonCSEVariable", value)):
            return None
        if value in self._materialized:
            return self._materialized[value]
        materialized = self._layout.materialize_value_at_sub_parent_resolution(
            self._kernel,
            self._sub_parent_family,
            self._sub_parent_factor,
            value,
        )
        if materialized is not None:
            self._materialized[value] = materialized
        return materialized

    def is_group_width_shape(self, shape: Sequence[int | str] | None) -> bool:
        """Whether ``shape`` is a non-direct value at grouped resolution."""
        parent_dim = self._layout.parent_dim(shape)
        return (
            parent_dim == self._layout.num_groups_str
            and parent_dim != self._layout.child_block(self._sub_parent_factor)
        )

    def materialize_group_width(self, value: CSEVariable) -> CSEVariable:
        """Broadcast a group-resolution value to the active sub-parent family."""
        if not self.is_group_width_shape(value.shape):
            return value
        materialized = self._materialize(value)
        if isinstance(materialized, tuple):
            # Every lane of a per-group value is equal; keep the first.
            materialized = materialized[0]
        if not isinstance(materialized, CSEVariable):
            raise AssertionError("group-width value did not materialize")
        self._lane_projections[materialized] = _LaneProjection(
            materialized, None, split=True
        )
        return materialized

    def check_sources(
        self, relations: Iterable[scheduler.SubParentAccessRelation]
    ) -> None:
        """Check required sources are live; split lanes when a consumer needs them."""
        for name in OrderedSet(relation.consumer_access.name for relation in relations):
            if not self._contracts[name].source_is_internal:
                continue
            if not any(
                self._kernel.cse.contains_value(cast("TritonCSEVariable", value))
                for value in self._values.get(name, ())
            ):
                raise AssertionError(f"lost required sub-parent source {name!r}")

    def is_planned(self, name: str) -> bool:
        """Whether the final relation plan covers this source name."""
        return name in self._contracts

    def resolve_sources(self, name: str) -> tuple[CSEVariable, ...]:
        """Return live sources unless this load requires a physical fill."""
        # A concrete _load_other belongs on a physical load. When it is None,
        # TritonKernelOverrides.masked emits the outer where around forwarded values.
        if self._kernel._load_other is not None:
            return ()
        return tuple(
            value
            for value in self._values.get(name, ())
            if self._kernel.cse.contains_value(cast("TritonCSEVariable", value))
        )

    def materialize_source(
        self,
        name: str,
        source: CSEVariable,
        index: sympy.Expr,
    ) -> CSEVariable | None:
        """Materialize one source alternative and select its proved lane."""
        allowed_lanes = self._contracts[name].parent_lanes
        source_shape = source.shape
        # No deferral under a load mask: folds bail there, so the lane would
        # split anyway, and eager splitting keeps pending values out of masked
        # bodies entirely.
        deferrable = (
            allowed_lanes is not None
            and self._kernel._load_mask is None
            and source not in self._materialized
            and source_shape is not None
            and self._layout.parent_dim(source_shape) == self._layout.parent_block
        )
        if deferrable:
            # Defer the split: consumers that fold onto the parent chain never
            # need the raw lane, so it may never be emitted.
            if not self._kernel.cse.contains_value(cast("TritonCSEVariable", source)):
                return None
            lane_value = self._planned_lane(name, index)
            _, part_shape = self._layout.sub_parent_split_shapes(
                self._sub_parent_family, self._sub_parent_factor, source_shape
            )
            pending = self._kernel.cse.newvar(
                bounds=source.bounds, dtype=source.dtype, shape=part_shape
            )
            self._lane_projections[pending] = _LaneProjection(
                source, lane_value, split=False
            )
            return pending
        materialized = self._materialize(source)
        if materialized is None:
            return None
        if not isinstance(materialized, tuple):
            return materialized
        lane_value = self._planned_lane(name, index)
        value = _select_lane(materialized, sympy.Integer(lane_value))
        if value is None:
            raise AssertionError(f"invalid lane {lane_value} for {name!r}")
        self._lane_projections[value] = _LaneProjection(source, lane_value, split=True)
        return value

    def _planned_lane(self, name: str, index: sympy.Expr) -> int:
        allowed_lanes = self._contracts[name].parent_lanes
        if allowed_lanes is None:
            raise AssertionError(f"lane projection missing for {name!r}")
        lane = scheduler.NestedReduction.interleaved_sub_parent_lane(
            index,
            self._sub_parent_factor,
            self._sub_parent_family.lane_index_subs,
            self._sub_parent_family.lane_source_sizes,
        )
        lane_value = next(
            (
                candidate_lane
                for candidate_lane in allowed_lanes
                if V.graph.sizevars.statically_known_equals(lane, candidate_lane)
            ),
            None,
        )
        if lane_value is None:
            raise AssertionError(f"unplanned lane {lane} for {name!r}")
        return lane_value

    def resolve_load(self, name: str, index: sympy.Expr) -> CSEVariable | None:
        """Try each live source, requiring in-kernel values to resolve."""
        for source in self.resolve_sources(name):
            if (
                self._contracts[name].parent_lanes is None
                and self._kernel._load_mask is None
                and self.is_group_width_shape(source.shape)
            ):
                return source
            value = self.materialize_source(name, source, index)
            if value is not None:
                return value
        if self._contracts[name].source_is_internal:
            raise AssertionError(f"sub-parent stage lost required source {name!r}")
        return None


def _int64_kernel_hint_overrides(
    int32_conditions: list[sympy.Expr],
) -> dict[sympy.Symbol, int] | None:
    """Hints for the int64 kernel of a dual int32/int64 pair: every symbol in
    int32_conditions (SIMDKernelFeatures.int32_index_conditions) scaled by the
    smallest power of two at which a condition fails, i.e. the smallest input with
    the example's proportions that launches that kernel. None if there is none.

    The symbols are scaled together because which dimension grows past int32 is
    unknown; dimensions that are static in the graph are not symbols, so when only
    the batch is dynamic, only the batch is scaled."""
    sizevars = V.graph.sizevars
    symbols = sorted(
        OrderedSet(s for cond in int32_conditions for s in cond.free_symbols), key=str
    )
    hints = {s: sizevars.optimization_hint(s) for s in symbols}
    uppers = {s: sizevars.shape_env.bound_sympy(s).upper for s in symbols}
    factor = 2
    while factor <= 2**32:
        values = {
            s: hint * factor
            if is_infinite(uppers[s])
            else min(hint * factor, int(uppers[s]))
            for s, hint in hints.items()
        }
        if any(cond.xreplace(values) is sympy.false for cond in int32_conditions):
            # Inputs that break a guard of the graph never reach this kernel. That
            # happens when a guard already bounds the sizes, e.g. the full numel by
            # int32 while the condition is on a smaller buffer, so that the int64
            # version only launches past the guard; keep the example's hints then.
            if _breaks_a_guard(values):
                return None
            return values
        factor *= 2
    return None


def _breaks_a_guard(values: dict[sympy.Symbol, int]) -> bool:
    """Whether the sizes values, with the other symbols at their optimization hints,
    fail one of the shape env's guards on those symbols. Only picks hints: installs
    no guard."""
    sizevars = V.graph.sizevars
    for guard in sizevars.shape_env.guards:
        free = guard.expr.free_symbols
        if free & values.keys():
            sizes = {s: values.get(s, sizevars.optimization_hint(s)) for s in free}
            if guard.expr.xreplace(sizes) is sympy.false:
                return True
    return False


class _ComboDualIndexDtypePlan(NamedTuple):
    """How to build the int32 and int64 versions of a combo kernel when the sizes of
    some of its sub-kernels might not fit in int32. Made and used by
    SIMDScheduling.generate_combo_kernel_code."""

    # The size check done before each launch: the int32 version is launched when it
    # holds, the int64 version otherwise.
    int32_condition: sympy.Expr
    # For each sub-kernel, whether its int32 fit is unknown:
    # - unknown: int32 indexing in the int32 version, int64 in the int64 version.
    # - known (e.g. a static sub-kernel): the same index dtype in both versions,
    #   chosen from its sizes.
    unknown: list[bool]
    # Size hints to generate the int64 version with: _int64_kernel_hint_overrides scales
    # the symbols of int32_condition up until the check fails.
    int64_hints: dict[sympy.Symbol, int] | None


class SIMDScheduling(BaseScheduling):
    """
    Single Instruction Multiple Data parent class used for fusion across
    multiple different backends.
    """

    kernel_type: type[Any] = SIMDKernel  # override in subclass
    supports_sub_parent_epilogue = False

    def group_fn(self, sizes):
        return tuple(V.graph.sizevars.simplify(sympy_product(s)) for s in sizes)

    # Each program holds complete mm rows, so N is bounded by the X tile.
    MAX_NATIVE_MATMUL_ROW_SIZE = 128
    MAX_NATIVE_MATMUL_ROW_REDUCTION_K = 512

    @staticmethod
    def _is_native_matmul_node(node: BaseSchedulerNode) -> bool:
        return (
            isinstance(node, scheduler.SchedulerNode)
            and isinstance(node.node, ir.ComputedBuffer)
            and node.is_native_matmul()
        )

    @staticmethod
    def _native_matmul_row_split(
        nodes: Sequence[BaseSchedulerNode],
    ) -> tuple[sympy.Expr, int, int] | None:
        """Return (M, N, index of the first row node) for a non-batched native
        matmul [M, N] output followed by row nodes: [M, N] -> [M] reductions
        and [M] pointwise ops."""
        mm_index = next(
            (
                i
                for i, node in enumerate(nodes)
                if SIMDScheduling._is_native_matmul_node(node)
            ),
            None,
        )
        if mm_index is None:
            return None
        mm = nodes[mm_index]
        if not isinstance(mm, scheduler.SchedulerNode):
            return None
        iter_ranges, _ = mm.get_ranges()
        if len(iter_ranges) != 2 or not isinstance(iter_ranges[1], sympy.Integer):
            return None
        m, n = iter_ranges[0], int(iter_ranges[1])
        for i in range(mm_index + 1, len(nodes)):
            if SIMDScheduling._is_native_matmul_row_node(nodes[i], m, n):
                return m, n, i
        return m, n, len(nodes)

    @staticmethod
    def _is_native_matmul_row_node(
        node: BaseSchedulerNode, m: sympy.Expr, n: int
    ) -> bool:
        if not isinstance(node, scheduler.SchedulerNode):
            return False
        if any(
            isinstance(dep, MemoryDep) and free_symbol_is_type(dep.index, SymT.TMP)
            for dep in node.read_writes.reads
        ):
            return False
        sizevars = V.graph.sizevars
        iter_ranges, reduce_ranges = node.get_ranges()
        if not sizevars.statically_known_equals(sympy_product(iter_ranges), m):
            return False
        if not reduce_ranges:
            return True
        # Sorts and scans also have reduce ranges, and arg/welford reduction
        # codegen refers to r0_ by name, which is K in a native matmul kernel.
        buf = node.node
        return (
            sizevars.statically_known_equals(sympy_product(reduce_ranges), n)
            and isinstance(buf, ir.ComputedBuffer)
            and isinstance(buf.data, ir.Reduction)
            and buf.data.reduction_type in ("sum", "prod", "max", "min", "any")
        )

    def _native_matmul_row_epilogue_can_fuse(self, node1, node2) -> bool:
        """Whether node2 consumes complete rows of node1's native matmul output.

        Index alignment of node2's reads is proven by ordinary vertical fusion.
        """
        nodes1 = node1.get_nodes()
        split = self._native_matmul_row_split(nodes1)
        if split is None or split[1] > self.MAX_NATIVE_MATMUL_ROW_SIZE:
            return False
        m, n, _ = split
        if not all(
            self._is_native_matmul_row_node(sn, m, n) for sn in node2.get_nodes()
        ):
            # TODO: Support M-axis reductions by reordering the matmul loops.
            # Dot reductions (including back-to-back GEMMs) also need a separate stage.
            return False
        # Values written before the mm (prologues) live in its [M, K] tile.
        mm_index = next(
            i for i, node in enumerate(nodes1) if self._is_native_matmul_node(node)
        )
        _, reduce_ranges = nodes1[mm_index].get_ranges()
        # Conservative profitability limit from H100 matmul/matvec measurements.
        if not V.graph.sizevars.statically_known_leq(
            sympy_product(reduce_ranges), self.MAX_NATIVE_MATMUL_ROW_REDUCTION_K
        ):
            return False
        on_tile = OrderedSet(
            name for sn in nodes1[mm_index:] for name in sn.get_buffer_names()
        )
        reads = OrderedSet(dep.name for dep in node2.read_writes.reads)
        return bool(reads & on_tile) and not (
            reads & (node1.get_buffer_names() - on_tile)
        )

    def can_fuse(self, node1, node2):
        """
        Hook called by Scheduler to determine if the Triton backend
        can fuse node1 and node2.  These nodes might already be
        FusedSchedulerNodes.
        """
        if isinstance(node1, scheduler.ForeachKernelSchedulerNode) or isinstance(
            node2, scheduler.ForeachKernelSchedulerNode
        ):
            return scheduler.ForeachKernelSchedulerNode.can_fuse(node1, node2)

        split = self._native_matmul_row_split(node1.get_nodes())
        if split is not None:
            row_epilogue = self._native_matmul_row_epilogue_can_fuse(node1, node2)
            # Once the row stage has started, only row nodes can follow it.
            if row_epilogue or split[2] < len(node1.get_nodes()):
                return row_epilogue

        _, (numel1, rnumel1) = node1.group
        _, (numel2, rnumel2) = node2.group
        why = WhyNoFuse(node1, node2)

        grid_splits = (
            [scheduler.grid_split_factors(node.get_nodes()) for node in (node1, node2)]
            if config.triton.split_reductions_as_grid
            else []
        )
        if any(split is not None for splits in grid_splits for split in splits):
            if not (node1.is_reduction() and node2.is_reduction()):
                why("grid split reduction cannot fuse with pointwise node")
                return False
            if grid_splits[0] != grid_splits[1] or len(grid_splits[0]) != 1:
                why("incompatible grid split factors")
                return False
            if not (
                V.graph.sizevars.statically_known_equals(numel1, numel2)
                and V.graph.sizevars.statically_known_equals(rnumel1, rnumel2)
            ):
                why("grid split reductions must share an iteration space")
                return False

        if (
            config.triton.template_reduction_epilogue
            and node1.is_template()
            and node1.is_reduction()
            and not self.can_fuse_template_reduction_epilogue(node1, node2)
        ):
            why("template reduction epilogue not satisfied")
            return False

        if isinstance(node1, scheduler.FusedNestedReductions):
            # The scheduler already validated this vertical append. The normal
            # SIMD ladder cannot represent its two iteration spaces.
            return True
        if node1.is_split_scan() and not node2.is_split_scan():
            if node2.is_reduction():
                why("Split scan cannot fuse with reductions")
                return False
        elif node2.is_split_scan() and not node1.is_split_scan():
            if node1.is_reduction():
                why("Split scan cannot fuse with reductions")
                return False

        if node1.is_reduction() and node2.is_reduction():
            reduction_can_fuse = numel1 == numel2 and rnumel1 == rnumel2
            if not reduction_can_fuse:
                from torch._inductor.scheduler import MixOrderReduction

                reduction_can_fuse = MixOrderReduction.can_fuse(node1, node2)

            if not reduction_can_fuse:
                # Scheduler legality creates the fused nested node, but SIMD
                # still runs this backend fusion gate. The regular
                # numel/rnumel checks reject nested reductions because the two
                # reductions intentionally use different iteration spaces.
                from torch._inductor.scheduler import NestedReduction

                reduction_can_fuse = NestedReduction._is_dependent_reduction_pair(
                    node1, node2
                ) and NestedReduction.can_fuse(node1, node2)

            if not reduction_can_fuse:
                why(
                    "numel/rnumel mismatch (reduce) (%s, %s), (%s, %s)",
                    numel1,
                    numel2,
                    rnumel1,
                    rnumel2,
                )

            if reduction_can_fuse and (
                node1.is_native_matmul() or node2.is_native_matmul()
            ):
                # Ensure node1 is always the native matmul side
                if not node1.is_native_matmul():
                    node1, node2 = node2, node1

                # 1. A native matmul node keeps its original loop order.
                #    For example: C[z,y,x] = torch.bmm(A[z,y,r], B[z,r,x]) keeps (z,y,x) order.
                #    (see simplify_and_reorder in ir.py)
                #
                # 2. Triton kernels with native matmul always tile loops as (z,y,x)
                #    (see get_tiling_and_scores in this file)
                #
                # 3. If a candidate node (node2) uses a different loop order (e.g., (z,x,y,r)),
                #    its tiling is incompatible with native matmul tiling (z,y,x,r).
                #    This means _split_iteration_ranges will fail, so these nodes should not be fused.
                tiling = node1.get_tiling(numel1, rnumel1)
                if not all(
                    SIMDKernel.is_compatible(
                        tiling.values(), n2.get_ranges(), reduction_numel=rnumel1
                    )
                    for n2 in node2.get_nodes()
                ):
                    why("invalid loop order and tiling for native matmul")
                    return False

                # The dots of a kernel share its (z, y, x) tiles, so they need equal
                # [B, M, N] ranges. An mm [40, 136] and a bmm [2, 20, 136] have
                # compatible loops, but the bmm's mat2 index then depends on y // 20.
                dot_ranges = OrderedSet(
                    tuple(map(tuple, n.get_ranges()))
                    for n in (*node1.get_nodes(), *node2.get_nodes())
                    if n.is_native_matmul()
                )
                if len(dot_ranges) > 1:
                    why("native matmuls with different ranges")
                    return False

            if reduction_can_fuse and any(
                isinstance(node, scheduler.FusedStagedReduction)
                and not isinstance(node, scheduler.FusedNestedReductions)
                for node in (node1, node2)
            ):
                nodes = [*node1.get_nodes(), *node2.get_nodes()]
                if self._find_sub_parent_epilogue_plan(nodes) is None:
                    why("staged reduction plan would be lost")
                    return False

            return reduction_can_fuse

        if not node1.is_reduction() and not node2.is_reduction():
            if not (numel1 == numel2 and rnumel1 == rnumel2):
                if not node2.is_template():
                    why(
                        "numel/rnumel mismatch (non-reduce) (%s, %s), (%s, %s)",
                        numel1,
                        numel2,
                        rnumel1,
                        rnumel2,
                    )
                    return False
                else:
                    # prologue fusion input sizes differ from output group
                    # fuse so long as this node matches the group of existing prologue nodes
                    for node in node2.get_nodes():
                        # don't need to check epilogue nodes for prologue fusion, break after template
                        if node.is_template():
                            break
                        # we would have already restricted prologue from fusing if it had multiple
                        # uses, so it must be fusing into this node
                        if not node.used_buffer_names() & node1.get_buffer_names():
                            continue
                        _, (pro_numel, pro_rnumel) = node.group
                        if not (numel1 == pro_numel and rnumel1 == pro_rnumel):
                            why(
                                "numel/rnumel mismatch prologue mismatch (%s, %s), (%s, %s)",
                                numel1,
                                pro_numel,
                                rnumel1,
                                pro_rnumel,
                            )
                            return False

            for n in (node1, node2):
                if n.is_template():
                    return True

            # check for a bad combined tiling
            tiling1 = node1.get_tiling(numel1, rnumel1)
            tiling2 = node2.get_tiling(numel1, rnumel1)
            tiling3 = self.select_tiling(
                node1.get_nodes() + node2.get_nodes(), numel1, rnumel1
            )
            if config.triton.tiling_prevents_pointwise_fusion:
                cond = True
                if len(tiling1) > 2:
                    if len(tiling2) > 2:
                        cond = tiling1 == tiling2 == tiling3
                    else:
                        cond = tiling1 == tiling3
                elif len(tiling2) > 2:
                    cond = tiling2 == tiling3
                if not cond:
                    why(
                        "tiling mismatch (%s, %s, %s)",
                        tiling1,
                        tiling2,
                        tiling3,
                    )
                    return False

            return True

        if not node1.is_reduction() and node2.is_reduction():
            if not (rnumel1 == 1 and rnumel2 != 1):
                raise AssertionError(
                    f"expected rnumel1 == 1 and rnumel2 != 1, "
                    f"got {rnumel1} and {rnumel2}"
                )
            ordinary_fusion = False
            if numel1 == numel2 * rnumel2:
                ordinary_fusion = all(
                    SIMDKernel.is_compatible((numel2, rnumel2), n.get_ranges())
                    for n in node1.get_nodes()
                )
                if not ordinary_fusion:
                    why("nodes numel/rnumel incompatibility")
                elif (
                    config.triton.tiling_prevents_reduction_fusion
                    and not node1.is_template()
                ):
                    ordinary_fusion = tuple(
                        node1.get_tiling(numel1, sympy.S.One).values()
                    ) in (
                        (numel1, 1),
                        (numel2, rnumel2, 1),
                    )
                    if not ordinary_fusion:
                        why("invalid tiling for reduction")
            else:
                ordinary_fusion = numel1 == numel2
                if not ordinary_fusion:
                    why("nodes numel incompatibility")

            if ordinary_fusion and type(node2) is not scheduler.FusedStagedReduction:
                return True

            if (
                node2.get_operation_names() & node1.ancestors
                or type(node2) is scheduler.FusedStagedReduction
            ):
                sub_parent_fusion = self._sub_parent_epilogue_decision(node1, node2)
                if sub_parent_fusion is _SubParentFusion.REJECT:
                    why("invalid sub-parent epilogue fusion")
                    return False
                if sub_parent_fusion is _SubParentFusion.FUSE:
                    return True
            if type(node2) is scheduler.FusedStagedReduction:
                why("staged reduction plan would be lost")
                return False
            return ordinary_fusion

        if not node1.is_reduction() or node2.is_reduction():
            raise AssertionError(
                "expected node1 to be a reduction and node2 not a reduction"
            )
        # swap args to hit the case above
        return self.can_fuse_horizontal(node2, node1)

    can_fuse_vertical = can_fuse
    can_fuse_horizontal = can_fuse

    @staticmethod
    def _is_sub_parent_shaped(
        node: scheduler.BaseSchedulerNode,
        parent_numel: sympy.Expr,
        parent_rnumel: sympy.Expr,
    ) -> bool:
        """Whether ``node`` runs at a fraction of the parent tile.

        A group member is normally reduced ``(parent_numel, 1)``, full resolution
        ``(parent_numel * parent_rnumel, 1)``, or the reduction itself. Anything
        else only has meaning under a sub-parent plan.
        """
        if node.is_reduction():
            return False
        _, (node_numel, node_rnumel) = node.group
        if not V.graph.sizevars.statically_known_equals(node_rnumel, 1):
            return False
        return not (
            V.graph.sizevars.statically_known_equals(node_numel, parent_numel)
            or V.graph.sizevars.statically_known_equals(
                node_numel, parent_numel * parent_rnumel
            )
        )

    def _sub_parent_epilogue_decision(
        self,
        node1: scheduler.BaseSchedulerNode,
        node2: scheduler.BaseSchedulerNode,
    ) -> _SubParentFusion:
        """Decide whether sub-parent planning fuses, rejects, or defers."""
        if (
            not self.supports_sub_parent_epilogue
            or not torch._inductor.config.triton.nested_reduction
        ):
            return _SubParentFusion.DEFER
        if node1.is_reduction() == node2.is_reduction():
            return _SubParentFusion.DEFER
        reduction_node = node1 if node1.is_reduction() else node2
        consumer_node = node2 if node1.is_reduction() else node1
        _, (parent_numel, parent_rnumel) = reduction_node.group
        nodes = [*reduction_node.get_nodes(), *consumer_node.get_nodes()]
        plan = self._sub_parent_epilogue_plan(nodes, parent_numel, parent_rnumel)
        if plan is None:
            # No sub-parent plan covers the combined set, so a sub-parent-shaped
            # member would reach generic tiling and scheduling, neither of which
            # models a fraction of the parent tile. Keep it out of the group.
            # The nested append path owns its own sub-parent stage, so leave
            # those pairs to FusedNestedReductions.can_fuse_with.
            if isinstance(node1, scheduler.FusedNestedReductions) or isinstance(
                node2, scheduler.FusedNestedReductions
            ):
                return _SubParentFusion.DEFER
            return (
                _SubParentFusion.REJECT
                if any(
                    self._is_sub_parent_shaped(node, parent_numel, parent_rnumel)
                    for node in nodes
                )
                else _SubParentFusion.DEFER
            )
        stage = plan.sub_parent_stages[0]
        epilogue_nodes = stage.epilogue_nodes
        epilogue_node_set = OrderedSet(epilogue_nodes)
        if type(reduction_node) is scheduler.FusedStagedReduction:
            return _SubParentFusion.FUSE
        return (
            _SubParentFusion.FUSE
            if all(node in epilogue_node_set for node in consumer_node.get_nodes())
            else _SubParentFusion.DEFER
        )

    def _sub_parent_epilogue_plan(
        self,
        nodes: Sequence[BaseSchedulerNode],
        parent_numel: sympy.Expr,
        parent_rnumel: sympy.Expr,
    ) -> scheduler.StagedReductionPlan | None:
        """The scheduler's plan, gated on this backend being able to emit it.

        The backend gates (config, ``supports_sub_parent_epilogue``, 2D tiling)
        belong here rather than in the scheduler, which has no view of them. See
        Note [Sub-parent reduction epilogues].
        """
        if (
            not self.supports_sub_parent_epilogue
            or not torch._inductor.config.triton.nested_reduction
        ):
            return None
        plan = scheduler.NestedReduction.sub_parent_epilogue_plan(
            nodes, parent_numel, parent_rnumel
        )
        if plan is None:
            return None
        if not self._sub_parent_tiling_is_2d(nodes, parent_numel, parent_rnumel):
            return None
        if plan.requires_persistent:
            schedule = self.generate_node_schedule(
                list(plan.parent_nodes), parent_numel, parent_rnumel
            )
            features = SIMDKernelFeatures(schedule, parent_numel, parent_rnumel)
            if not V.choices.should_use_persistent_reduction(
                features, cooperative_reduction=False
            ):
                return None
        return plan

    def _sub_parent_tiling_is_2d(
        self,
        nodes: Sequence[BaseSchedulerNode],
        parent_numel: sympy.Expr,
        parent_rnumel: sympy.Expr,
    ) -> bool:
        """Whether the parent reduction tiles into exactly one x and one r tree.

        Sub-parent codegen derives its range tree from the parent's R axis and
        cannot express a y/z tiling. The staged path force-creates the 2D tiling,
        so decline when the normal heuristic would prefer a different one.
        """
        reduction_nodes = [node for node in nodes if node.is_reduction()]
        if not reduction_nodes:
            return False
        tiling, _ = self.get_tiling_and_scores(
            reduction_nodes, parent_numel, parent_rnumel, None
        )
        return len(tiling) == 2

    def has_sub_parent_epilogue(self, nodes: Sequence[BaseSchedulerNode]) -> bool:
        return self._find_sub_parent_epilogue_plan(list(nodes)) is not None

    def _find_sub_parent_epilogue_plan(
        self,
        nodes: Sequence[BaseSchedulerNode],
    ) -> scheduler.StagedReductionPlan | None:
        """Return the first valid standalone sub-parent plan for ``nodes``."""
        for node in nodes:
            if not node.is_reduction():
                continue
            _, (parent_numel, parent_rnumel) = node.group
            plan = self._sub_parent_epilogue_plan(nodes, parent_numel, parent_rnumel)
            if plan is not None:
                return plan
        return None

    def generate_node_schedule(
        self, nodes, numel, rnumel, *, required_post_reduction_index=None
    ):
        """Build a schedule, optionally requiring a main-body suffix after a reduction."""
        if required_post_reduction_index is not None and not (
            0 < required_post_reduction_index < len(nodes)
        ):
            raise AssertionError("post-reduction index must divide the node schedule")
        node_schedule: list[Any] = []
        done = OrderedSet[scheduler.BaseSchedulerNode]()
        # Writes with a reduced shape, meaning they are only present once the
        # reduction loop has ended
        not_ready_yet_nodes: OrderedSet[str] = OrderedSet()
        current_loop_buffer_usage: OrderedSet[str] = OrderedSet()
        maybe_split_index: int | None = None
        current_loop_has_reduction = False
        completed_reduction_loop = False

        def fits_in_main_body(n):
            _, (node_numel, node_rnumel) = n.group
            return (node_numel == numel and node_rnumel == rnumel) or (
                node_numel == numel * rnumel and node_rnumel == 1
            )

        def fits_outside_reduction(n):
            _, (node_numel, node_rnumel) = n.group
            return node_numel == numel and node_rnumel == 1 and rnumel != 1

        def expect_improved_memory_usage(n):
            for read in n.read_writes.reads:
                if read.name in current_loop_buffer_usage:
                    return True
            return False

        def schedule_node_in_loop(n):
            nonlocal current_loop_has_reduction
            done.add(n)
            node_schedule.append(n)
            current_loop_buffer_usage.update([x.name for x in n.read_writes.reads])
            current_loop_has_reduction |= n.is_reduction()

            # A scan is modelled as a reduction in the scheduler but has a
            # full sized output that can be used inside the loop body
            if (
                n.is_reduction()
                and isinstance(n, scheduler.SchedulerNode)
                and isinstance(n.node, ir.ComputedBuffer)
                and not isinstance(n.node.data, ir.Scan)
            ):
                not_ready_yet_nodes.add(n.get_name())
            else:  # this node is available within the loop
                current_loop_buffer_usage.update([x.name for x in n.read_writes.writes])

        @contextlib.contextmanager
        def end_current_reduction_loop():
            nonlocal completed_reduction_loop, current_loop_has_reduction
            nonlocal maybe_split_index
            completed_reduction_loop |= current_loop_has_reduction
            if node_schedule and node_schedule[-1] is EnableReduction:
                node_schedule.pop()
            else:
                node_schedule.append(DisableReduction)
            if maybe_split_index:
                node_schedule.insert(maybe_split_index, DisableReduction)
                node_schedule.insert(maybe_split_index + 1, EnableReduction)
                maybe_split_index = None
            yield
            node_schedule.append(EnableReduction)
            not_ready_yet_nodes.clear()
            current_loop_buffer_usage.clear()
            current_loop_has_reduction = False

        def requires_closing_previous_reduction(node, node_schedule):
            if rnumel == 1:
                return False
            if not not_ready_yet_nodes & node.ancestors:
                return False
            if not (
                node_schedule
                and not isinstance(
                    node_schedule[-1], (EnableReduction, DisableReduction)
                )
            ):
                raise AssertionError(
                    "expected non-empty node_schedule not ending in a reduction toggle"
                )
            return bool(not_ready_yet_nodes)

        for index, node in enumerate(nodes):
            if index == required_post_reduction_index:
                if node in done or not fits_in_main_body(node):
                    raise AssertionError(
                        "post-reduction index must identify a unique main-body node"
                    )
                if any(
                    candidate.is_reduction() or not fits_in_main_body(candidate)
                    for candidate in nodes[index:]
                ):
                    raise AssertionError(
                        "post-reduction suffix must contain only main-body pointwise nodes"
                    )
                # A required boundary supersedes an uncommitted heuristic split.
                maybe_split_index = None
                if current_loop_has_reduction:
                    with end_current_reduction_loop():
                        pass
                elif not completed_reduction_loop:
                    raise AssertionError(
                        "post-reduction index must follow a reduction loop"
                    )
            if node in done:
                continue
            done.add(node)

            if fits_in_main_body(node):
                if requires_closing_previous_reduction(node, node_schedule):
                    with end_current_reduction_loop():
                        pass  # need to start a new reduction loop

                if current_loop_buffer_usage and not expect_improved_memory_usage(node):
                    # If we don't improve memory usage, then it is better to split into two loops
                    maybe_split_index = maybe_split_index or len(node_schedule)
                else:
                    # Memory usage got improved, cancel the loop split
                    maybe_split_index = None

                schedule_node_in_loop(node)
            elif fits_outside_reduction(node):
                with end_current_reduction_loop():
                    node_schedule.append(node)
            else:
                raise NotImplementedError(
                    f"unexpected group: ({numel}, {rnumel}) != {node.group[1]}"
                )

        return node_schedule

    def codegen_mix_order_reduction(self, node):
        node1, node2 = node.node1, node.node2

        # Make sure there are no producer/consumer relationship
        if not (
            not (node1.ancestors & node2.get_operation_names())
            and not (node2.ancestors & node1.get_operation_names())
        ):
            raise AssertionError("node1 and node2 must not be ancestors of each other")
        if scheduler.MixOrderReduction.has_dependent_outer_reduction(node2):
            raise AssertionError(
                "an outer reduction in node2 must not depend on another node of node2"
            )
        if scheduler.MixOrderReduction.has_mixed_split_origins(node2):
            raise AssertionError("the reductions in node2 must not mix split origins")

        self._codegen_mix_order_reduction(node1, node2, row_groups=node.row_groups)

    @staticmethod
    def _mix_order_partial_layout(
        node: scheduler.SchedulerNode,
    ) -> tuple[Sequence[sympy.Expr], list[sympy.Expr], sympy.Expr]:
        """Return loop sizes and store strides and offset relative to the output view.

        Cancel any split first so the store targets the final output.
        Read the store before extract_pw_from_reduction() replaces it.
        """
        if not isinstance(node.node, ir.ComputedBuffer):
            raise AssertionError("expected node.node to be an ir.ComputedBuffer")
        body = node._body
        sizevars = V.graph.sizevars
        index = sizevars.simplify_with_ranges(
            body.get_write_expr(node.node.get_name()), body.var_ranges
        )
        # Not reachable, as the store index is affine by construction: a
        # strided layout stores at offset + sum(index_i * stride_i), and up to
        # here a reduction's loops are only permuted or merged; merging
        # substitutes 0 for one index and the merged index for the other.
        # Fusion's loop reindexing, which can add FloorDiv/ModularIndexing on
        # Triton, rewrites pointwise nodes and never a reduction that reads
        # along its reduction loops.
        if not is_affine_indexing(index):
            raise AssertionError(f"expected an affine store index, got {index}")
        return (
            body.sizes[0],
            sizevars.stride_vars(index, body.iter_vars),
            sizevars.offset_var(index, body.iter_vars),
        )

    def _split_mix_order_reduction_epilogue(self, node):
        # TODO: do more validation here
        nodes = node.get_nodes()
        reductions = []
        epilogues = []
        for node in nodes:
            if node.is_reduction():
                reductions.append(node)
            else:
                epilogues.append(node)
        return reductions, epilogues

    def _create_kernel_for_mix_order_reduction(
        self, kernel_features, split_size, *, row_groups: int = 1
    ) -> TritonKernel:
        numel, rnumel = kernel_features.numel, kernel_features.reduction_numel
        kernel = cast(
            "TritonKernel",
            self.create_kernel_choices(
                kernel_features,
                [{"x": numel, "r0_": rnumel}],
                {
                    "features": kernel_features,
                    "tiling_scores": None,
                    "mix_order_reduction": True,
                    "override_persistent_reduction": True,
                    "mix_order_row_groups": row_groups,
                },
            )[0],
        )
        kernel.rsplit_size = split_size
        if not kernel.persistent_reduction:
            raise AssertionError("expected kernel.persistent_reduction")
        if not kernel.mix_order_reduction:
            raise AssertionError("expected kernel.mix_order_reduction")
        if kernel.fixed_config:
            if "RSPLIT_SIZE" not in kernel.fixed_config:
                kernel.fixed_config = dataclasses.replace(
                    kernel.fixed_config,
                    config={**kernel.fixed_config.config, "RSPLIT_SIZE": split_size},
                )
            elif kernel.fixed_config["RSPLIT_SIZE"] != split_size:
                raise ValueError(
                    f"fixed RSPLIT_SIZE={kernel.fixed_config['RSPLIT_SIZE']} does not "
                    f"match scheduled RSPLIT_SIZE={split_size}"
                )
            xblock = kernel.fixed_config["XBLOCK"]
            if type(xblock) is not int or xblock <= 0 or xblock & (xblock - 1):
                raise ValueError(
                    f"fixed XBLOCK={xblock} must be a positive power of two"
                )
            if split_size % xblock:
                raise ValueError(
                    f"RSPLIT_SIZE={split_size} is incompatible with fixed "
                    f"XBLOCK={xblock}"
                )
        return kernel

    def _generate_kernel_code_for_mix_order_reduction(self, kernel, for_benchmark):
        """
        for_benchmark:
            True if the generated code is for benchmarking. We need make
            sure benchmark harness code is generated.
        """
        node_schedule = kernel.features.node_schedule
        self.codegen_node_schedule_with_kernel(node_schedule, kernel)

        # allocate workspace for this kernel
        _, ws_name, ws_off = kernel.args.workspace(
            len(kernel.saved_partial_accumulate)
            * kernel.numels["r0_"]
            * kernel.mix_order_row_groups
            * kernel.mix_order_splits(),
            False,
            dtype=torch.float,
        )
        if ws_off != 0:
            raise AssertionError(f"{ws_off=}")
        with kernel:
            kernel.codegen_body()

        stack = contextlib.ExitStack()
        with V.set_kernel_handler(kernel), stack:
            if for_benchmark:
                stack.enter_context(config.patch(benchmark_kernel=True))
            src_code = kernel.codegen_kernel()

        if for_benchmark:
            # only do this if we are doing benchmarking.
            # When we are generating final code, the kernel name
            # should be decided differently with node type, fx node name
            # etc.
            src_code = src_code.replace(str(Placeholder.KERNEL_NAME), "triton_")
        return ws_name, src_code

    # pyrefly: ignore [bad-override]
    def benchmark_codegened_module(
        self,
        mod,
        n_spills_threshold=8,
        node_names: OrderedSet[str] | None = None,
        skip_perf_cache: bool = False,
    ) -> tuple[float, str]:
        raise NotImplementedError

    @staticmethod
    def _mix_order_split_size(numel_hint: int, num_sm: int, row_groups: int) -> int:
        """Return the rows per split of numel_hint rows, for about 8 programs per SM,
        clamped to [16, 128]. With row groups, it grows so a group has at most 128
        splits, within the same cap."""
        programs_per_sm, min_split, max_split, max_group_splits = 8, 16, 128, 128
        split_size = max(
            last_power_of_2(numel_hint // (num_sm * programs_per_sm)), min_split
        )
        if row_groups > 1:
            # The host's sum over many splits per group is slow. The max_split cap still
            # wins, so B = 65536 over G = 16 groups gets 512 splits.
            rows_per_group = numel_hint // row_groups
            group_split = next_power_of_2(ceildiv(rows_per_group, max_group_splits))
            split_size = max(split_size, group_split)
        return min(split_size, max_split)

    def _codegen_mix_order_reduction(self, node1, node2, *, row_groups: int = 1):
        numel, rnumel = scheduler.MixOrderReduction.get_numel_rnumel(node1)

        def _pick_split_size():
            # the overridden has highest priority
            if config.triton.mix_order_reduction_split_size is not None:
                return config.triton.mix_order_reduction_split_size

            # heuristics based on number of SMs
            device_prop = DeviceProperties.create(node1.get_device())
            # split_size is decided based on hint.
            # optimization_hint is fine here: the result is clamped to [16, 128],
            # so any fallback value still produces a valid split size.
            return self._mix_order_split_size(
                V.graph.sizevars.optimization_hint(numel),
                device_prop.multi_processor_count,
                row_groups,
            )

        initial_split_size = _pick_split_size()

        # pyrefly: ignore [bad-assignment]
        metrics.codegen_mix_order_reduction += 1

        # split epilogue out of node2
        node2_reductions, node2_epilogue = self._split_mix_order_reduction_epilogue(
            node2
        )

        # rename intermediate reduction output to final reduction
        # output
        is_split_reduction = bool(node2_reductions[0].node._split_size)
        rename = {}
        if is_split_reduction:
            for subnode in node2_reductions:
                bufname = subnode.get_outputs()[0].node.get_name()
                rename[bufname] = subnode.split_second_stage_buffer().get_name()

        # Read before the loop below changes the groups of node2's reductions.
        fused_group = node2.group[1]
        converted_nodes = []
        partial_layouts = {}
        for subnode in node2_reductions:
            subnode.cancel_reduction_split()
            bufname = subnode.node.get_name()
            partial_layouts[rename.get(bufname, bufname)] = (
                self._mix_order_partial_layout(subnode)
            )
            converted = subnode.extract_pw_from_reduction()
            converted.swap_pw_red_dimension()
            if row_groups > 1:
                # The outer reduction visits the (B * G, F) rows of the row side.
                converted.group = (converted.group[0], (numel, rnumel))
            converted_nodes.append(converted)
        node_schedule = self.generate_node_schedule(
            node1.get_nodes() + converted_nodes, numel, rnumel
        )
        kernel_features = SIMDKernelFeatures(node_schedule, numel, rnumel)
        kernel = self._create_kernel_for_mix_order_reduction(
            kernel_features, initial_split_size, row_groups=row_groups
        )

        # The autotuning is skipped in deterministic mode
        if (
            not torch._inductor.config.deterministic_mode_enabled()
            and config.triton.mix_order_reduction_split_size is None
            and not kernel.fixed_config
            and (
                config.triton.mix_order_reduction_autotune_split_size
                or config.max_autotune
                or config.coordinate_descent_tuning
            )
        ):

            def _bench(candidate_split_size):
                candidate_kernel = self._create_kernel_for_mix_order_reduction(
                    kernel_features, candidate_split_size, row_groups=row_groups
                )
                candidate_kernel.mix_order_benchmark_rename = rename
                _, src_code = self._generate_kernel_code_for_mix_order_reduction(
                    candidate_kernel,
                    for_benchmark=True,
                )
                mod = PyCodeCache.load(src_code)
                ms, _ = self.benchmark_codegened_module(mod)
                return ms

            kernel.rsplit_size = CoordescTuner.autotune_single_field(
                _bench,
                kernel.rsplit_size,
                8,
            )

        ws_name, src_code = self._generate_kernel_code_for_mix_order_reduction(
            kernel,
            for_benchmark=False,
        )

        if is_split_reduction:
            for subnode in node2_reductions:
                if not self.scheduler:
                    raise AssertionError("expected self.scheduler to be set")
                bufname = subnode.get_outputs()[0].node.get_name()
                self.scheduler.removed_ops.add(
                    V.graph.get_buffer(rename[bufname]).get_operation_name()
                )
                V.graph.removed_buffers.add(bufname)

        kernel_name = self.define_kernel(src_code, node_schedule, kernel)
        kernel.kernel_name = kernel_name
        kernel.code_hash = code_hash(src_code)

        with V.set_kernel_handler(kernel):
            for node in kernel_features.scheduler_nodes():
                # No need to allocate buffer for split reduction
                # since we are gonna to allocate workspace to store the
                # intermediate reduction reduction
                if node.get_outputs()[0].node.get_name() not in rename:
                    node.mark_run()

        V.graph.wrapper_code.make_comment("# Call mix order reduction kernel")
        self.codegen_comment(node_schedule, None)
        # workspace args is still needed after the call
        kernel.call_kernel(kernel.kernel_name, deallocate_ws=False)
        V.graph.removed_buffers |= kernel.removed_buffers
        V.graph.inplaced_to_remove |= kernel.inplaced_to_remove

        # an extra round of reduction
        if len(converted_nodes) != len(kernel.saved_partial_accumulate):
            raise AssertionError(
                f"expected len(converted_nodes) == "
                f"len(kernel.saved_partial_accumulate), got "
                f"{len(converted_nodes)} and {len(kernel.saved_partial_accumulate)}"
            )
        wrapper = V.graph.wrapper_code

        def sizevar_list(exprs: Sequence[sympy.Expr]) -> str:
            return f"[{', '.join(map(wrapper.codegen_python_sizevar, exprs))}]"

        nsplit = wrapper.codegen_python_sizevar(kernel.mix_order_splits())
        for buffer_name, reduced in kernel.mix_order_partial_finishes(
            ws_name, nsplit, str(row_groups * rnumel), rename
        ):
            buffer = V.graph.get_buffer(buffer_name)
            if not isinstance(buffer, ir.Buffer):
                raise AssertionError(type(buffer))
            spec = buffer.get_output_spec()
            owning = type(spec) in (ir.FixedLayout, ir.FlexibleLayout)
            if not owning and not isinstance(spec, ir.NonOwningLayout):
                # Rebinding the name silently drops the write for any spec
                # that must be written through rather than bound (e.g.
                # MutationLayoutSHOULDREMOVE, CommBufferLayout). Fail loudly
                # rather than producing wrong results.
                raise AssertionError(
                    f"unsupported mix-order reduction output spec "
                    f"{type(spec).__name__} for {buffer_name}"
                )

            # The partials are dense in the loop order of the outer reduction,
            # which need not be the memory order of its buffer.
            sizes, strides, offset = partial_layouts[buffer_name]
            layout = buffer.get_layout()
            in_memory_order = offset == 0 and ir.is_contiguous_strides_for_shape(
                strides, sizes
            )
            if in_memory_order:
                # The partials are in the buffer's memory order.
                shape = sizevar_list(layout.size)
                if layout.is_contiguous():
                    reduced += f".view({shape})"
                else:
                    reduced += f".as_strided({shape}, {sizevar_list(layout.stride)})"
                if owning:
                    # The workspace tensor is in torch.float, need a cast if
                    # the buffer is not.
                    if (buffer_dtype := V.graph.get_dtype(buffer_name)) != torch.float:
                        reduced += f".to({buffer_dtype})"
                    wrapper.writeline(f"{buffer_name} = {reduced}")
                    # mark the buffer as allocated, so we don't try to allocate
                    # it again when it's later used
                    wrapper.allocated.add(buffer_name)
                    continue

            # Write through the buffer, which may be a view into another
            # buffer's storage (e.g. a cat destination, see
            # https://github.com/pytorch/pytorch/issues/193061). copy_() also
            # handles any dtype conversion from the torch.float workspace.
            wrapper.codegen_allocation(buffer)
            target = buffer_name
            if not in_memory_order:
                reduced += f".view({sizevar_list(sizes)})"
                target = wrapper.codegen_reinterpret_view(
                    buffer, list(sizes), list(strides), offset, wrapper.writeline
                )
            wrapper.writeline(f"{target}.copy_({reduced})")

        kernel.deallocate_workspaces()

        if not self.scheduler:
            raise AssertionError("expected self.scheduler to be set")
        node2_epilogue = [
            node
            for node in node2_epilogue
            if node.get_name() not in self.scheduler.removed_ops
        ]
        if node2_epilogue:
            self._codegen_nodes(
                node2_epilogue, self._kernel_group(node2_epilogue, fused_group)
            )

        self.free_buffers_in_scheduler()

    def codegen_staged_reduction(self, node):
        """See Note [Sub-parent reduction epilogues]."""
        # TODO: Share the parent-kernel pipeline and specialize only stage emission.
        if isinstance(node, scheduler.FusedNestedReductions):
            plan = scheduler.NestedReduction.plan_from_topology(
                node.node1,
                node.node2,
                node.grouped_reduction,
                node.group_size,
                node.grouped_axis,
            )
            if plan is None or plan.nested_stage is None:
                raise AssertionError("nested reduction plan was lost before codegen")
            return self._codegen_nested_reduction(node, plan)

        if not isinstance(node, scheduler.FusedStagedReduction):
            raise AssertionError(f"unexpected staged reduction type: {type(node)}")
        nodes = [
            sn
            for sn in node.get_nodes()
            if not self.scheduler or sn.get_name() not in self.scheduler.removed_ops
        ]
        plan = self._find_sub_parent_epilogue_plan(nodes)
        if plan is None:
            raise AssertionError("sub-parent reduction plan was lost before codegen")
        return self._codegen_reduction_with_sub_parent_epilogue(nodes, plan)

    def _codegen_nested_reduction(self, node, plan):
        """
        Generate a single kernel with an outer reduction, a group
        reduction, and optional reduced/parent-full epilogues for
        dependent cross-axis reductions that share a large input.

        The local group may split either parent tree. For example,
        group-in-R reshapes [XBLOCK, RBLOCK] into [XBLOCK, RBLOCK/G, G],
        while group-in-X reshapes it into [XBLOCK/G, G, RBLOCK].
        """
        outer_node = node.node1
        stage = plan.nested_stage
        if stage is None:
            raise AssertionError("expected nested reduction stage")
        sub_parent_stage = plan.sub_parent_stages[0] if plan.sub_parent_stages else None
        outer_numel = plan.parent_numel
        outer_rnumel = plan.parent_rnumel
        grouped_numel = stage.domain_context.grouped_numel
        grouped_rnumel = stage.domain_context.grouped_rnumel
        local_reduction_size = stage.group_size
        local_reduction_in_r = (
            stage.grouped_axis is scheduler.NestedReduction.GroupedAxis.R
        )
        local_reduction_size_hint = int(local_reduction_size)
        nested_pointwise_domains = stage.pointwise_domains
        pointwise_domain_by_node: dict[
            BaseSchedulerNode, scheduler.NestedReduction.PointwiseDomain
        ] = dict(nested_pointwise_domains)
        local_reduction_domain = (
            scheduler.NestedReduction.PointwiseDomain.LOCAL_REDUCTION_INPUT
        )
        outer_local_reduction_pointwise = [
            sn
            for sn, domain in nested_pointwise_domains
            if sn in outer_node.get_nodes() and domain is local_reduction_domain
        ]
        outer_codegen_nodes = list(plan.parent_nodes)
        grouped_reduction = stage.domain_context.grouped_reduction
        grouped_schedule: list[NodeScheduleEntry] = self.generate_node_schedule(
            list(stage.grouped_nodes),
            grouped_numel,
            grouped_rnumel,
        )
        if not any(sn is grouped_reduction for sn in grouped_schedule):
            raise AssertionError("grouped reduction must appear in grouped schedule")
        grouped_reduction_body = grouped_reduction._body

        combined_schedule = self.generate_node_schedule(
            outer_codegen_nodes,
            outer_numel,
            outer_rnumel,
        )
        indexing_schedule: list[NodeScheduleEntry] = [
            *combined_schedule,
            *outer_local_reduction_pointwise,
            *grouped_schedule,
        ]
        if sub_parent_stage is not None:
            indexing_schedule.extend(sub_parent_stage.epilogue_nodes)
        coalesce_analysis = (
            outer_node.get_coalesce_analysis()
            if torch._inductor.config.triton.coalesce_tiling_analysis
            else None
        )
        kernel_features = SIMDKernelFeatures(
            combined_schedule,
            outer_numel,
            outer_rnumel,
            coalesce_analysis,
            indexing_node_schedule=indexing_schedule,
        )
        # The outer reduction owns the grid and tiling choice. Index-width
        # analysis still includes every node emitted into that grid.
        tiling, tiling_score = self.get_tiling_and_scores(
            combined_schedule,
            outer_numel,
            outer_rnumel,
            coalesce_analysis,
        )
        if any(p != "x" for p in get_pointwise_prefixes(tiling)):
            raise AssertionError("nested reduction does not support tiled reductions")

        metrics.codegen_nested_reduction += 1
        kernel_kwargs: dict[str, Any] = {
            "features": kernel_features,
            "override_cooperative_reduction": False,
            "tiling_scores": tiling_score,
        }
        kernels = cast(
            "list[TritonKernel]",
            self.create_kernel_choices(
                kernel_features,
                [tiling],
                kernel_kwargs,
            ),
        )

        for kernel in kernels:
            if local_reduction_in_r:
                kernel.min_rblock = local_reduction_size_hint
            else:
                kernel.min_xblock = local_reduction_size_hint

            with kernel:
                layout: _GroupedReductionLayout = _GroupedReductionLayout.from_kernel(
                    kernel,
                    local_reduction_size,
                    local_reduction_in_r,
                )
                sub_parent_family: _DerivedIterationFamily | None = None
                value_resolver: _SubParentValueResolver | None = None
                if sub_parent_stage is not None or stage.lane_accesses:
                    factor, relations = (
                        (sub_parent_stage.factor, sub_parent_stage.access_relations)
                        if sub_parent_stage is not None
                        else (local_reduction_size_hint, stage.lane_accesses)
                    )
                    sub_parent_family = layout.make_sub_parent_family(factor)
                    value_resolver = _SubParentValueResolver(
                        V.get_ops_handler(),
                        kernel,
                        layout,
                        sub_parent_family,
                        access_relations=relations,
                        sub_parent_factor=factor,
                    )
                with V.set_ops_handler(value_resolver or V.get_ops_handler()):
                    self._codegen_node_schedule_body(combined_schedule, kernel)
                # Flush the outer reduction code:
                # - Persistent: one pass, no loops
                # - Looped: disable_reduction already flushed loop 1
                #   and post-loop code, but pending buffers may still have the next
                #   pass. Flush it now so later nested stages can consume it.
                kernel.codegen_body()

                group_reduction_vars = layout.construct_group_reduction_vars(
                    grouped_reduction_body
                )
                reduced_output_family = layout.make_reduced_output_family(
                    group_reduction_vars
                )
                parent_full_family = layout.make_parent_full_family()
                local_reduction_source: _IterationSpace = (
                    self._local_reduction_iteration_values(
                        grouped_reduction_body,
                        group_reduction_vars.iter_remapped,
                        group_reduction_vars.reduce_remapped,
                    )
                )
                parent_full_source: _IterationSpace = (
                    layout.parent_full_iteration_values(group_reduction_vars)
                )
                with V.set_ops_handler(value_resolver or V.get_ops_handler()):
                    self._codegen_remapped_pointwise(
                        kernel,
                        outer_local_reduction_pointwise,
                        parent_full_family,
                        local_reduction_source,
                        load_transform=_ParentFullLoadTransform(kernel, layout),
                    )
                    self._codegen_nested_grouped_schedule(
                        kernel,
                        grouped_schedule,
                        grouped_reduction,
                        layout,
                        group_reduction_vars,
                        local_reduction_source,
                        parent_full_source,
                        pointwise_domain_by_node,
                        reduced_output_family,
                        parent_full_family,
                        value_resolver=value_resolver if stage.lane_accesses else None,
                    )
                if sub_parent_stage is not None:
                    if sub_parent_family is None or value_resolver is None:
                        raise AssertionError("sub-parent stage requires codegen state")
                    value_resolver.check_sources(
                        relation
                        for relation in sub_parent_stage.access_relations
                        if relation.parent_lane is not None
                    )
                    self._codegen_sub_parent_output_groups(
                        kernel,
                        sub_parent_stage,
                        layout,
                        sub_parent_family,
                        value_resolver,
                    )

                kernel.codegen_body()

        self._finalize_nested_reduction_kernels(
            kernels,
            combined_schedule,
            node.get_nodes(),
            indexing_schedule,
        )

    def _finalize_nested_reduction_kernels(
        self,
        kernels,
        combined_schedule,
        nodes_to_mark,
        config_patch_schedule=None,
    ) -> SIMDKernel | BenchmarkedMultiKernel:
        BenchmarkedMultiKernel.merge_workspaces_inplace(kernels)
        config_patches = self._collect_config_patches(
            config_patch_schedule or combined_schedule
        )
        for kernel in kernels:
            with V.set_kernel_handler(kernel), config.patch(**config_patches):
                src_code = kernel.codegen_kernel()
            kernel.kernel_name = self.define_kernel(
                src_code,
                combined_schedule,
                kernel,
            )
            kernel.code_hash = code_hash(src_code)

        final_kernel: SIMDKernel | BenchmarkedMultiKernel = (
            BenchmarkedMultiKernel(kernels) if len(kernels) > 1 else kernels[0]
        )
        with V.set_kernel_handler(final_kernel):
            for sn in nodes_to_mark:
                sn.mark_run()

        base_scheduler_nodes = [
            node for node in combined_schedule if isinstance(node, BaseSchedulerNode)
        ]
        self._launch_kernel_and_cleanup(final_kernel, base_scheduler_nodes)
        return final_kernel

    def _codegen_nested_grouped_schedule(
        self,
        kernel,
        grouped_schedule,
        grouped_reduction: scheduler.SchedulerNode,
        layout: _GroupedReductionLayout,
        group_reduction_vars: _GroupedReductionVars,
        local_reduction_source: _IterationSpace,
        parent_full_source: _IterationSpace,
        pointwise_domain_by_node: dict[
            BaseSchedulerNode, scheduler.NestedReduction.PointwiseDomain
        ],
        reduced_output_family,
        parent_full_family,
        *,
        value_resolver: _SubParentValueResolver | None = None,
    ) -> None:
        """Interpret the local reduction schedule with nested emitters.

        ``local_reduction_source`` is the pre-reduction domain, including the
        local reduction lane. ``parent_full_source`` is the outer tile domain
        used by pointwise consumers after reduced values are broadcast back.
        """
        grouped_reduction_body = grouped_reduction._body
        reduced_source = _IterationSpace(
            [
                grouped_reduction_body.var_ranges[v]
                for v in grouped_reduction_body.iter_vars
            ],
            [
                reduced_output_family.remap_index(value)
                for value in group_reduction_vars.iter_remapped
            ],
        )
        parent_full_load_transform = _ParentFullLoadTransform(kernel, layout)
        for sn in grouped_schedule:
            if sn in (DisableReduction, EnableReduction):
                # These markers only control standalone reduction-loop
                # emission. Nested codegen lowers the grouped reduction as a
                # local reshape+reduce inside the outer kernel, so there is no
                # grouped loop to close or reopen here.
                continue
            if not isinstance(sn, scheduler.SchedulerNode):
                raise AssertionError(f"expected SchedulerNode, got {type(sn)}")
            if sn is grouped_reduction:
                self._codegen_grouped_reduction(
                    kernel,
                    sn,
                    layout,
                    group_reduction_vars,
                    reduced_output_family,
                )
                continue
            domain = pointwise_domain_by_node.get(sn)
            if domain is None:
                raise AssertionError(f"no pointwise domain classified for {sn}")
            if domain is scheduler.NestedReduction.PointwiseDomain.REDUCED:
                self._codegen_remapped_pointwise(
                    kernel,
                    [sn],
                    reduced_output_family,
                    reduced_source,
                    value_resolver=value_resolver,
                )
                continue
            elif (
                domain
                is scheduler.NestedReduction.PointwiseDomain.LOCAL_REDUCTION_INPUT
            ):
                source = local_reduction_source
            elif domain is scheduler.NestedReduction.PointwiseDomain.PARENT_FULL:
                source = self._select_full_resolution_pointwise_source(
                    sn,
                    parent_full_source,
                    local_reduction_source,
                )
            else:
                raise AssertionError(f"unexpected nested pointwise domain: {domain}")
            self._codegen_remapped_pointwise(
                kernel,
                [sn],
                parent_full_family,
                source,
                load_transform=parent_full_load_transform,
            )

    def _select_full_resolution_pointwise_source(
        self,
        sn: scheduler.SchedulerNode,
        parent_full_source: _IterationSpace,
        local_reduction_source: _IterationSpace,
    ) -> _IterationSpace:
        sn_ranges = sn.get_ranges()
        if self._ranges_exactly_match_groups(parent_full_source.groups, sn_ranges):
            return parent_full_source
        if self._ranges_exactly_match_groups(local_reduction_source.groups, sn_ranges):
            return local_reduction_source
        if SIMDKernel.is_compatible(parent_full_source.groups, sn_ranges):
            return parent_full_source
        if SIMDKernel.is_compatible(local_reduction_source.groups, sn_ranges):
            return local_reduction_source
        raise AssertionError(
            f"unsupported full-resolution nested pointwise ranges: {sn_ranges}"
        )

    @staticmethod
    def _ranges_exactly_match_groups(
        groups: Sequence[sympy.Expr],
        ranges: Sequence[Sequence[sympy.Expr]],
    ) -> bool:
        iter_ranges, reduction_ranges = ranges
        return (
            not reduction_ranges
            and len(iter_ranges) == len(groups)
            and all(
                V.graph.sizevars.statically_known_equals(iter_range, group)
                for iter_range, group in zip(iter_ranges, groups)
            )
        )

    def _codegen_grouped_reduction(
        self,
        kernel,
        grouped_reduction: scheduler.SchedulerNode,
        layout: _GroupedReductionLayout,
        group_reduction_vars: _GroupedReductionVars,
        reduced_output_family,
    ) -> None:
        grouped_reduction_body = grouped_reduction._body
        self._prepare_loop_body(grouped_reduction_body)
        load_transform = _ParentFullLoadTransform(kernel, layout)
        handler: WrapperHandler = _GroupedReductionOpsHandler(
            V.get_ops_handler(),
            kernel=kernel,
            layout=layout,
            family=reduced_output_family,
            load_transform=load_transform,
        )
        with V.set_ops_handler(handler), kernel.set_current_node(grouped_reduction):
            grouped_reduction_body(
                group_reduction_vars.iter_remapped,
                group_reduction_vars.reduce_remapped,
                allow_same_symbol_in_index=True,
            )

    @classmethod
    def _map_iteration_values_to_node_sizes(
        cls,
        source: _IterationSpace,
        lengths: Sequence[Sequence[sympy.Expr]],
    ) -> list[list[sympy.Expr]]:
        groups = source.groups
        values = source.values
        if len(groups) != len(values):
            raise AssertionError(
                f"groups/values length mismatch: {len(groups)} != {len(values)}"
            )

        def split_values_by_ranges(
            *new_ranges: Sequence[sympy.Expr],
        ) -> list[list[sympy.Expr]]:
            return [
                decompose_index(value, ranges)
                for value, ranges in zip(values, new_ranges)
            ]

        return SIMDKernel.map_kernel_groups_to_node_sizes(
            groups,
            lengths,
            split_values_by_ranges,
        )

    def _local_reduction_iteration_values(
        self,
        body,
        iter_remapped,
        reduce_remapped,
    ) -> _IterationSpace:
        body_vars = [*body.iter_vars, *body.reduce_vars]
        groups = [body.var_ranges[v] for v in body_vars]
        return _IterationSpace(groups, [*iter_remapped, *reduce_remapped])

    def _codegen_remapped_pointwise(
        self,
        kernel,
        pointwise_nodes,
        family: _DerivedIterationFamily,
        source: _IterationSpace,
        *,
        load_transform: _ParentFullLoadTransform | None = None,
        value_resolver: _SubParentValueResolver | None = None,
    ) -> None:
        """Emit pointwise nodes under an explicit nested iteration family.

        `source` describes the coordinate space whose values are remapped into
        each pointwise node's own loop ranges.
        """
        with family.activate(kernel):
            for sn in pointwise_nodes:
                iter_vars, reduction_vars = self._map_iteration_values_to_node_sizes(
                    source,
                    sn.get_ranges(),
                )
                if reduction_vars:
                    raise AssertionError(
                        f"pointwise node must have no reduction vars, got {reduction_vars}"
                    )
                handler = _PointwiseRemapHandler(
                    V.get_ops_handler(),
                    kernel=kernel,
                    family=family,
                    load_transform=load_transform,
                    value_resolver=value_resolver,
                )
                self._prepare_loop_body(sn._body)
                with V.set_ops_handler(handler), kernel.set_current_node(sn):
                    sn._body(iter_vars)

    def _codegen_sub_parent_output_groups(
        self,
        kernel: TritonKernel,
        stage: scheduler.SubParentEpilogueStage,
        layout: _GroupedReductionLayout,
        family: _DerivedIterationFamily,
        value_resolver: _SubParentValueResolver,
    ) -> None:
        """Replay every sub-parent output group with indexed forwarding active."""
        with V.set_ops_handler(value_resolver):
            for output_group in stage.output_groups:
                for output_lane in range(output_group.output_lanes):
                    source = layout.sub_parent_iteration_values(
                        family,
                        stage.factor,
                        output_group.output_lanes,
                        output_lane,
                    )
                    self._codegen_remapped_pointwise(
                        kernel,
                        output_group.nodes,
                        family,
                        source,
                        value_resolver=value_resolver,
                    )

    @staticmethod
    def _kernel_group(
        nodes: Sequence[BaseSchedulerNode],
        fused_group: tuple[Any, ...] | None = None,
    ) -> tuple[Any, ...]:
        """
        (numel, rnumel) of one kernel for ``nodes``: ``group[1]`` of the first
        reduction node, or of ``nodes[0]`` if there is no reduction.

        ``fused_group`` is ``group[1]`` of the fused node that held ``nodes``.
        It is returned instead only if there is no reduction and the nodes have
        different ``group[1]``: mix-order codegen can remove the only reduction
        of a fused node, and the pointwise nodes left can then fit together only
        in the fused node's loop.
        """
        _, group = max(nodes, key=lambda x: int(x.is_reduction())).group
        if (
            fused_group is not None
            and not any(node.is_reduction() for node in nodes)
            and any(node.group[1] != group for node in nodes)
        ):
            return fused_group
        return group

    def _codegen_nodes(
        self,
        nodes: Sequence[scheduler.SchedulerNode],
        group: tuple[Any, ...],
        coalesce_analysis: CoalesceVarAnalysis | None = None,
    ):
        """
        Generate a kernel for ``nodes`` in the loop ``group`` (from ``_kernel_group``).
        The caller drops removed ops from ``nodes`` and does not pass an empty list.
        """
        numel, rnumel = group
        node_schedule = self.generate_node_schedule(nodes, numel, rnumel)
        schedule_log.debug("Schedule:\n %s", node_schedule)

        return self.codegen_node_schedule(
            SIMDKernelFeatures(node_schedule, numel, rnumel, coalesce_analysis)
        )

    def _codegen_reduction_with_sub_parent_epilogue(
        self,
        nodes: Sequence[BaseSchedulerNode],
        plan: scheduler.StagedReductionPlan,
    ) -> None:
        """Emit a reduction followed by its lane-resolution epilogue.

        Parent loads still live after reduction codegen are split in registers;
        expired loads are reissued in the derived iteration space.
        """
        if plan.nested_stage is not None or len(plan.sub_parent_stages) != 1:
            raise AssertionError("expected one standalone sub-parent stage")
        stage = plan.sub_parent_stages[0]
        numel = plan.parent_numel
        rnumel = plan.parent_rnumel
        sub_parent_epilogue_nodes = stage.epilogue_nodes
        parent_nodes = list(plan.parent_nodes)
        required_lane_relations = tuple(
            relation
            for relation in stage.access_relations
            if relation.requires_live_source and relation.parent_lane is not None
        )
        parent_schedule = self.generate_node_schedule(
            parent_nodes,
            numel,
            rnumel,
            required_post_reduction_index=plan.required_post_reduction_index,
        )
        schedule_log.debug(
            "Schedule:\n %s\nSub-parent epilogue:\n %s",
            parent_schedule,
            sub_parent_epilogue_nodes,
        )
        combined_schedule = cast(
            list[NodeScheduleEntry],
            [*parent_schedule, *sub_parent_epilogue_nodes],
        )
        # TODO: Coalesce looped sub-parent lane loads into one parent-width load.
        # Tiling uses the grid-owning reduction schedule, while index-width
        # analysis must also see the derived epilogue's buffer accesses.
        kernel_features = SIMDKernelFeatures(
            parent_schedule,
            numel,
            rnumel,
            indexing_node_schedule=combined_schedule,
        )
        # Force the 2D tiling rather than re-running the heuristic. The lanes
        # are derived from the parent's R axis and cannot be expressed under a
        # y/z tiling, and _sub_parent_tiling_is_2d already declined the fusion
        # for any parent whose heuristic wanted more. Deciding it once here
        # means the fusion-time answer and the codegen-time answer cannot
        # disagree, instead of agreeing by construction of their inputs.
        tiling = self.create_tiling([numel], [rnumel])
        tiling_score = None
        kernel_kwargs = {
            "features": kernel_features,
            "tiling_scores": tiling_score,
            "override_cooperative_reduction": False,
        }
        if plan.requires_persistent:
            kernel_kwargs["override_persistent_reduction"] = True
        kernels = cast(
            "list[TritonKernel]",
            self.create_kernel_choices(kernel_features, [tiling], kernel_kwargs),
        )
        metrics.codegen_nested_reduction += 1
        sub_parent_factor = stage.factor
        parent_rnumel = plan.parent_rnumel
        for kernel in kernels:
            kernel.min_rblock = sub_parent_factor
            if len(kernel.range_trees) != 2:
                raise AssertionError("sub-parent codegen requires a 2D kernel")
            layout = _GroupedReductionLayout.from_kernel(
                kernel,
                parent_rnumel,
                local_reduction_in_r=True,
            )
            sub_parent_family = layout.make_sub_parent_family(sub_parent_factor)
            with kernel:
                value_resolver = _SubParentValueResolver(
                    V.get_ops_handler(),
                    kernel,
                    layout,
                    sub_parent_family,
                    access_relations=stage.access_relations,
                    sub_parent_factor=sub_parent_factor,
                )
                with V.set_ops_handler(value_resolver):
                    self._codegen_node_schedule_body(parent_schedule, kernel)
                if not required_lane_relations:
                    kernel.codegen_body()
                else:
                    value_resolver.check_sources(required_lane_relations)
                self._codegen_sub_parent_output_groups(
                    kernel,
                    stage,
                    layout,
                    sub_parent_family,
                    value_resolver,
                )
                kernel.codegen_body()

        self._finalize_nested_reduction_kernels(kernels, combined_schedule, nodes)

    def codegen_node(
        self, node: scheduler.FusedSchedulerNode | scheduler.SchedulerNode
    ):
        """
        Given a set of pre-fused nodes, generate a SIMD kernel.
        """
        if not self.scheduler:
            raise AssertionError("expected self.scheduler to be set")
        if isinstance(node, scheduler.FusedStagedReduction):
            raise AssertionError("staged reduction reached generic SIMD codegen")
        nodes = [
            node
            for node in node.get_nodes()
            if node.get_name() not in self.scheduler.removed_ops
        ]
        if len(nodes) == 0:
            return

        split = self._native_matmul_row_split(nodes)
        if split is not None and split[2] < len(nodes):
            return self._codegen_native_matmul_row_epilogue(nodes)

        group = self._kernel_group(nodes, node.group[1])
        if torch._inductor.config.triton.coalesce_tiling_analysis:
            if len(nodes) != len(node.get_nodes()):
                if not self.scheduler:
                    raise AssertionError("expected self.scheduler to be set")
                node = scheduler.FusedSchedulerNode(self.scheduler, nodes)
                node.group = (node.group[0], group)
            coalesce_analysis = node.get_coalesce_analysis()
        else:
            coalesce_analysis = None

        if torch._inductor.config.triton.cudagraph_kernel_annotations:
            from torch._inductor.scheduler import get_fused_kernel_module_fqn

            V.graph._current_kernel_module_fqn = get_fused_kernel_module_fqn(nodes)
        else:
            V.graph._current_kernel_module_fqn = None

        try:
            return self._codegen_nodes(nodes, group, coalesce_analysis)  # type: ignore[arg-type]
        finally:
            # Reset so non-simd kernels don't inherit a stale FQN.
            V.graph._current_kernel_module_fqn = None

    def _kernel_features_from_nodes(
        self,
        nodes: Sequence[BaseSchedulerNode],
        coalesce_analysis: CoalesceVarAnalysis | None = None,
    ) -> SIMDKernelFeatures:
        split = self._native_matmul_row_split(nodes)
        if split is not None and split[2] < len(nodes):
            outer_nodes = nodes[: split[2]]
            row_nodes = cast("Sequence[scheduler.SchedulerNode]", nodes[split[2] :])
            _, (numel, rnumel) = next(
                node for node in outer_nodes if self._is_native_matmul_node(node)
            ).group
            outer_schedule = self.generate_node_schedule(outer_nodes, numel, rnumel)
            return SIMDKernelFeatures(
                outer_schedule,
                numel,
                rnumel,
                coalesce_analysis=coalesce_analysis,
                indexing_node_schedule=[*outer_schedule, *row_nodes],
            )
        numel, rnumel = self._kernel_group(nodes)
        return SIMDKernelFeatures(
            self.generate_node_schedule(nodes, numel, rnumel),
            numel,
            rnumel,
            coalesce_analysis=coalesce_analysis,
        )

    def _codegen_native_matmul_row_epilogue(self, nodes):
        """Native matmul whose [M, N] output is reduced over complete rows.

        After the dot, K is gone and the [YBLOCK, XBLOCK] tile is an ordinary
        persistent reduction over N. min_xblock = N gives each program complete
        rows, so the row nodes run in a rank-2 space with rows on x (block
        YBLOCK) and N on r0_ (block XBLOCK).
        """
        features = self._kernel_features_from_nodes(nodes)
        outer_schedule = features.node_schedule
        combined_schedule = features.indexing_node_schedule
        tiling, tiling_score = self.get_tiling_and_scores(
            outer_schedule, features.numel, features.reduction_numel
        )
        kernel_kwargs: dict[str, Any] = {
            "features": features,
            "override_cooperative_reduction": False,
            "tiling_scores": tiling_score,
        }
        kernels = cast(
            "list[TritonKernel]",
            self.create_kernel_choices(features, [tiling], kernel_kwargs),
        )
        for kernel in kernels:
            self.codegen_node_schedule_with_kernel(combined_schedule, kernel)
        return self._finalize_nested_reduction_kernels(
            kernels, combined_schedule, nodes
        )

    def _codegen_native_matmul_row_epilogue_with_kernel(
        self, nodes, kernel, m, n, first_row_node
    ):
        outer_nodes, row_nodes = nodes[:first_row_node], nodes[first_row_node:]
        outer_schedule = kernel.features.node_schedule
        tile_buffers = OrderedSet(
            name for sn in outer_nodes for name in sn.get_buffer_names()
        )
        kernel.min_xblock = n
        with kernel:
            self._codegen_node_schedule_body(outer_schedule, kernel)
            kernel.codegen_body()
            y_tree, x_tree, _ = kernel.range_trees
            numels = {"x": m, "r0_": sympy.Integer(n)}
            roots = kernel.construct_range_trees(
                None,
                True,
                True,
                numels,
                False,
                persistent_reduction=True,
            )
            range_trees = tuple(
                DerivedIterationRangesRoot(
                    root,
                    numel=root.numel,
                    block_size=block.block_size(),
                    block_offset=block.block_offset(),
                    name_suffix="local",
                )
                for root, block in zip(roots, (y_tree, x_tree), strict=True)
            )
            with (
                patch.object(kernel, "is_native_matmul", False),
                kernel.use_iteration_ranges(range_trees, is_reduction=True),
            ):
                for tree in range_trees:
                    kernel.iteration_ranges_codegen_header(tree, kernel.body)
                handler = _NativeMatmulRowLoadHandler(
                    V.get_ops_handler(), kernel, tile_buffers
                )
                with V.set_ops_handler(handler):
                    for sn in row_nodes:
                        self._prepare_loop_body(sn._body)
                        ranges = sn.get_ranges()
                        if ranges[1]:
                            sn.codegen(kernel.split_and_set_ranges(ranges))
                        else:
                            with kernel.disable_reduction():
                                sn.codegen(kernel.split_and_set_ranges(ranges))
                kernel.codegen_body()

    @staticmethod
    def indexing_sizes(
        numel: sympy.Expr,
        buffers: Iterable[ir.Buffer | ir.TensorBox | ir.TorchBindObject | ir.IRNode],
    ) -> list[sympy.Expr]:
        """numel and the storage size of every buffer: 32-bit indexing is valid
        when all of them fit in int32."""
        # Any use of a MultiOutputLayout will create a buffer with a
        # Layout whose sizes are accounted for
        sizes = [numel]
        for buf in buffers:
            if buf.has_tensor_output():
                sizes.append(buf.get_layout().storage_size())
            elif isinstance(buf, ir.MutationOutput):
                sizes += [
                    mutated.get_layout().storage_size()
                    for mutated in buf.get_mutation_buffers()
                    if mutated.has_tensor_output()
                ]
        return sizes

    @staticmethod
    def can_use_32bit_indexing(
        numel: sympy.Expr,
        buffers: Iterable[ir.Buffer | ir.TensorBox | ir.TorchBindObject | ir.IRNode],
    ) -> bool:
        int_max = torch.iinfo(torch.int32).max
        sizes = SIMDScheduling.indexing_sizes(numel, buffers)
        if not all(expr_fits_within_32bit(size) for size in sizes):
            return False

        # Only install guards for 32-bit indexing as there is no correctness
        # issue with using 64-bit for everything
        for size in sizes:
            V.graph.sizevars.check_leq(size, int_max)  # type: ignore[arg-type]
        return True

    def process_kernel(
        self,
        kernel: Any,
        node_schedule: list[NodeScheduleEntry],
        only_gen_src_code: bool = False,
    ) -> None:
        """
        Process a kernel by generating code for its node schedule and updating graph state.
        """
        self.codegen_node_schedule_with_kernel(node_schedule, kernel)
        self._apply_combo_kernel_graph_effects(kernel, node_schedule, only_gen_src_code)

    def _apply_combo_kernel_graph_effects(
        self,
        kernel: Any,
        node_schedule: list[NodeScheduleEntry],
        only_gen_src_code: bool,
    ) -> None:
        """Apply the changes that building `kernel` makes outside it; `kernel` is one
        sub-kernel of a combo kernel, or a single-node partition. mark_run writes the
        allocation of the nodes' outputs to the wrapper code, and V.graph records the
        kernel's removed buffers, so the wrapper does not allocate or free them.

        Runs once per launch. When there is an int32 and an int64 version, it runs with
        the int32 version only; what the int64 version needs beyond that is allocated
        in its own branch, see ConditionalMultiKernel.branch_buffers."""
        if not only_gen_src_code:
            with V.set_kernel_handler(kernel):
                for node in NodeScheduleMarker.only_nodes(node_schedule):
                    node.mark_run()
        V.graph.removed_buffers |= kernel.removed_buffers
        V.graph.inplaced_to_remove |= kernel.inplaced_to_remove

    def _collect_config_patches(self, node_schedule: list[Any]) -> dict[str, Any]:
        """Collect and merge config_patches from all operations in the node schedule.

        This enables scoped config (e.g., coordinate_descent_tuning) for kernels
        that contain decomposition operations.
        """
        merged_patches: dict[str, Any] = {}
        for node in node_schedule:
            if isinstance(node, BaseSchedulerNode) and node.node is not None:
                patches = node.node.get_config_patches()
                if patches:
                    merged_patches.update(patches)
        return merged_patches

    @staticmethod
    def _can_share_index_dtype_body(kernel_features: SIMDKernelFeatures) -> bool:
        """Whether to generate the body once, with placeholders, so that the int32 and
        int64 versions can both be copies of the kernel. See
        config.dual_index_dtype_shared_body.

        The checks below only save compile time. SIMDKernel.is_generated_body_reusable
        would reject these bodies anyway, so removing a check is safe, but each such
        kernel would then generate a body that is thrown away."""
        from .triton_utils import use_block_ptr_enabled

        if (
            not config.dual_index_dtype_shared_body
            # The build gives a multi-kernel with several variants, and
            # make_version_from_shared_body copies a single kernel.
            or config.triton.multi_kernel
            # Block pointers take int32 offsets only, so their code reads the index
            # dtype, which always turns reuse off.
            or use_block_ptr_enabled()
        ):
            return False
        # argmax and argmin read the index dtype for the indices they return, which
        # always turns reuse off.
        return not any(
            node.node is not None
            and hasattr(node.node, "get_reduction_type")
            and node.node.get_reduction_type() in ("argmax", "argmin")
            for node in kernel_features.scheduler_nodes()
        )

    @staticmethod
    def _same_inplace_updates(kernels: list[Any]) -> bool:
        """Whether the versions make the same in-place updates, i.e. write the same
        outputs into the storage of an input that is dead after the kernel: one reuse
        line before the `if` (`buf1 = buf0; del buf0  # reuse`) serves both. They are
        expected to always agree, since decide_inplace_update does not read size hints,
        the index dtype or the reduction choices; the fallback for when they do not is
        only a safety net."""
        first = kernels[0]
        return all(
            k.inplace_update_buffers == first.inplace_update_buffers
            for k in kernels[1:]
        )

    @staticmethod
    def _name_index_dtype_versions(int32_kernel: Any, int64_kernel: Any) -> None:
        """Mark the leaf kernels of the int32 and the int64 version of one kernel, so
        that their names say which version they are, e.g. `triton_red_fused_sum_i32_0`
        and `triton_red_fused_sum_i64_1`."""
        for kernel, version in ((int32_kernel, "i32"), (int64_kernel, "i64")):
            for leaf in leaf_kernels(kernel):
                leaf.dual_index_dtype_version = version

    @staticmethod
    def _check_same_graph_effects(kernels: list[Any]) -> None:
        for kernel in kernels[1:]:
            for attr in (
                "removed_buffers",
                "inplaced_to_remove",
                "inplace_update_buffers",
            ):
                if getattr(kernel, attr) != getattr(kernels[0], attr):
                    raise AssertionError(f"kernel versions differ in {attr}")

    def _should_build_int32_and_int64(self) -> bool:
        """Whether config.dual_index_dtype_kernels applies to this backend's kernels in
        this graph: build an int32 and an int64 variant of each and launch the int32
        one only when the sizes fit, instead of a single kernel with a size guard."""
        from .triton import TritonScheduling
        from .wrapper_fxir import WrapperFxCodegen

        if not config.dual_index_dtype_kernels:
            return False
        skipped_for = (
            # ConditionalMultiKernel emits Triton launches.
            "a non-Triton backend"
            if not isinstance(self, TritonScheduling)
            # TODO: support the cpp and FX wrappers (they cannot emit the conditional
            # launch yet).
            else "the cpp wrapper"
            if V.graph.cpp_wrapper
            # The FX wrapper is in use with config.fx_wrapper, or when a backend
            # registers it for the device (register_backend_for_device).
            else "the FX wrapper"
            if isinstance(V.graph.wrapper_code, WrapperFxCodegen)
            # TODO: support compile-time autotuning (needed for AOTInductor, where it
            # is on by default): its block launches every captured kernel without
            # checking the branch conditions.
            else "triton.autotune_at_compile_time"
            if config.triton.autotune_at_compile_time
            # The user asked for int32 indexing (with a guard).
            else "config.assume_32bit_indexing"
            if config.assume_32bit_indexing
            else None
        )
        if skipped_for is not None:
            log.debug("dual_index_dtype_kernels: single kernel for %s", skipped_for)
        return skipped_for is None

    def _dual_index_dtype_conditions(
        self, kernel_features: SIMDKernelFeatures
    ) -> list[sympy.Expr] | None:
        """kernel_features.int32_index_conditions() when dual_index_dtype_kernels
        applies to this graph's kernels, else None. When it is not empty, the kernel
        is built as an int32 and an int64 version."""
        if not self._should_build_int32_and_int64():
            return None
        return kernel_features.int32_index_conditions()

    def codegen_node_schedule(self, kernel_features: SIMDKernelFeatures):
        """
        Generate code for one fused scheduler node. kernel_features holds its
        SchedulerNodes in codegen order (node_schedule) and its sizes; every kernel
        built below computes all of them, and one is launched. In three steps:

        1. Build (_create_node_schedule_kernel): pick the tiling, create the kernel
           objects (one, or a multi-kernel wrapping several leaf kernels) and generate
           each leaf's body: the Triton lines for the nodes' loads, compute and stores.
           A leaf has no signature, decorator or name yet, and nothing is written to
           the wrapper, so this can run more than once; the dual index dtype path
           builds an int32 and an int64 kernel, the int64 one with hints past int32,
           and wraps them in a ConditionalMultiKernel.
        2. Define (_define_node_schedule_kernels), on the leaf kernels from step 1:
           turn each leaf into its complete Triton source (decorator with size_hints,
           signature, setup lines, body) and write its definition
           (`name = async_compile.triton(...)`) into the output module, which sets its
           kernel_name. Each source includes the size of the leaf's workspace, so
           this runs once, after step 1 has built every leaf and
           merge_launch_workspaces has set every workspace size: the leaves of a
           BenchmarkedMultiKernel share one workspace, and each choice of a
           ConditionalMultiKernel has its own.
        3. Emit: allocate the nodes' output buffers in the wrapper (mark_run) and
           write the launch of the kernel from step 1.
        """
        node_schedule = kernel_features.node_schedule
        final_kernel: SIMDKernel | MultiKernelBase
        # Empty or None conditions: select_index_dtype picks int32 or int64 without a
        # guard, so a single kernel suffices.
        if int32_conditions := self._dual_index_dtype_conditions(kernel_features):
            int64_hints = _int64_kernel_hint_overrides(int32_conditions)
            build = functools.partial(
                self._create_node_schedule_kernel, kernel_features
            )
            with_placeholders = self._can_share_index_dtype_body(kernel_features)
            # Built with placeholders for the index dtype when with_placeholders is set.
            # When the int64 version can reuse this kernel's body, both versions are
            # copies of it. Otherwise it is the int32 version, and the int64 version is
            # generated from the nodes.
            kernel = build(
                torch.int32, write_index_dtype_as_placeholder=with_placeholders
            )
            if isinstance(kernel, SIMDKernel) and kernel.is_generated_body_reusable():
                # Both versions are copies of the kernel whose body was generated once.
                int32_kernel = kernel.make_version_from_shared_body(torch.int32, None)
                int64_kernel = kernel.make_version_from_shared_body(
                    torch.int64, int64_hints
                )
            else:
                if with_placeholders and not isinstance(kernel, SIMDKernel):
                    _log_body_not_reusable(
                        f"{type(kernel).__name__}, not a single SIMDKernel"
                    )
                int32_kernel = kernel
                int64_kernel = build(
                    torch.int64, optimization_hint_overrides=int64_hints
                )
                # generated_kernel_count counts the kernels of the graph as with the
                # flag off, and the int64 version is a second version of one of them.
                # pyrefly: ignore [bad-assignment]
                metrics.generated_kernel_count -= len(leaf_kernels(int64_kernel))
            if not self._same_inplace_updates([int32_kernel, int64_kernel]):
                # Not expected to happen, see _same_inplace_updates; kept as a safety
                # net. Rebuild the int64 version from the example's hints, like the
                # int32 version.
                int64_kernel = build(torch.int64)
                # pyrefly: ignore [bad-assignment]
                metrics.generated_kernel_count -= len(leaf_kernels(int64_kernel))
                self._check_same_graph_effects([int32_kernel, int64_kernel])
            # The int64 version is valid for every size, so it goes last. The int32
            # version, the common path, goes first: its memory is planned as with the flag
            # off; see ConditionalMultiKernel.
            self._name_index_dtype_versions(int32_kernel, int64_kernel)
            final_kernel = ConditionalMultiKernel(
                [
                    (sympy.And(*int32_conditions), int32_kernel),
                    (sympy.true, int64_kernel),
                ]
            )
        else:
            final_kernel = self._create_node_schedule_kernel(kernel_features)
        merge_launch_workspaces(final_kernel)
        kernels = leaf_kernels(final_kernel)
        num_leaves = len(kernels)
        self._define_node_schedule_kernels(kernels, node_schedule)
        if len(kernels) < num_leaves:
            # _define_node_schedule_kernels dropped optional choices (TMA variants) that
            # repeat another; only a single-version kernel has them.
            if len(kernels) > 1:
                final_kernel = BenchmarkedMultiKernel(kernels)
            else:
                (final_kernel,) = kernels

        with V.set_kernel_handler(final_kernel):
            for node in kernel_features.scheduler_nodes():
                node.mark_run()

        # filter out NodeScheduleMarker
        base_scheduler_nodes: list[BaseSchedulerNode] = [
            node for node in node_schedule if isinstance(node, BaseSchedulerNode)
        ]
        self._launch_kernel_and_cleanup(
            final_kernel,
            base_scheduler_nodes,
            free_buffers=False,
        )

        if (
            V.graph.wrapper_code.supports_intermediate_hooks  # type: ignore[has-type]
            and config.generate_intermediate_hooks
        ):
            # Not every node in the schedule will actually be live on output;
            # we can't check dead buffers.
            live_outs = kernels[0].args.live_output_buffers()
            for node in kernel_features.scheduler_nodes():
                name = node.get_name()
                if name not in live_outs:
                    continue
                if node.node is None:
                    raise AssertionError("expected node.node to not be None")
                origin_node = node.node.get_origin_node()
                if origin_node is not None:
                    counters["inductor"]["intermediate_hooks"] += 1
                    V.graph.wrapper_code.writeline(
                        f"run_intermediate_hooks({origin_node.name!r}, {name})"
                    )

        self.free_buffers_in_scheduler()
        return final_kernel

    def _create_node_schedule_kernel(
        self,
        kernel_features: SIMDKernelFeatures,
        index_dtype: torch.dtype | None = None,
        *,
        optimization_hint_overrides: dict[sympy.Symbol, int] | None = None,
        write_index_dtype_as_placeholder: bool = False,
    ) -> SIMDKernel | BenchmarkedMultiKernel:
        """Build step of codegen_node_schedule: pick the tiling, create the kernel
        objects (one kernel, or a multi-kernel over several leaf kernels) and generate
        each leaf's body: the Triton source lines for the nodes' loads, compute and
        stores, kept in buffers on the leaf.

        Returns the kernel (or multi-kernel) whose leaves hold those bodies. Nothing
        is written to the wrapper and no graph state changes, so this can run more
        than once for one schedule.

        index_dtype forces the index dtype instead of deriving it (and its guard)
        from the sizes. optimization_hint_overrides replaces the hints that the
        heuristics read, here and when _define_node_schedule_kernels renders the
        kernels: tiling scores included, but not the memory-coalescing analysis, which
        is computed before codegen.
        """
        with V.graph.sizevars.optimization_hint_overrides(optimization_hint_overrides):
            tiling, tiling_score = self.get_tiling_and_scores(
                kernel_features.node_schedule,
                kernel_features.numel,
                kernel_features.reduction_numel,
                kernel_features.coalesce_analysis,
            )
            kernel_kwargs: dict[str, Any] = {
                "features": kernel_features,
                "tiling_scores": tiling_score,
            }
            if index_dtype is not None:
                kernel_kwargs["override_index_dtype"] = index_dtype
            if optimization_hint_overrides is not None:
                kernel_kwargs["optimization_hint_overrides"] = (
                    optimization_hint_overrides
                )
            if write_index_dtype_as_placeholder:
                kernel_kwargs["write_index_dtype_as_placeholder"] = True
            # Preserve the 3-arg call when off for out-of-tree SIMDScheduling
            # subclasses. TODO: TMA pools for the int32 and int64 versions of a kernel.
            if (
                config.triton.autotune_tensor_descriptor != "off"
                and index_dtype is None
            ):
                kernels = self.create_kernel_choices(
                    kernel_features, [tiling], kernel_kwargs, allow_tma_variants=True
                )
            else:
                kernels = self.create_kernel_choices(
                    kernel_features, [tiling], kernel_kwargs
                )
            for kernel in kernels:
                self.codegen_node_schedule_with_kernel(
                    kernel_features.node_schedule, kernel
                )
        return BenchmarkedMultiKernel(kernels) if len(kernels) > 1 else kernels[0]

    def _define_node_schedule_kernels(
        self, kernels: list[SIMDKernel], node_schedule: list[NodeScheduleEntry]
    ) -> None:
        """Define step of codegen_node_schedule, on every leaf kernel built by
        _create_node_schedule_kernel for one launch: turn each leaf into its complete
        Triton source (codegen_kernel adds the decorator with size_hints, the
        signature and the setup lines around the body) and write its definition
        (`name = async_compile.triton(...)`) into the output module, setting its
        kernel_name and code_hash.

        Each source includes the size of the leaf's workspace, so this runs once,
        after all the leaves are built and merge_launch_workspaces has set every
        workspace size.
        """
        num_choices = len(kernels)

        # Collect config_patches from operations (e.g., decomposition ops with
        # coordinate_descent_tuning) and apply during kernel codegen
        config_patches = self._collect_config_patches(node_schedule)

        baseline_sig = None
        has_optional = (
            config.triton.autotune_tensor_descriptor != "off"
            and len(kernels) > 1
            and any(k.optional for k in kernels)
        )
        if has_optional:
            _, baseline_args, _, baseline_types = kernels[0].args.python_argdefs()
            baseline_sig = (baseline_args, baseline_types)
        for kernel in list(kernels):
            if has_optional and kernel.optional:
                _, call_args, _, arg_types = kernel.args.python_argdefs()
                # BenchmarkedMultiKernel.call_kernel passes one set of call args to every choice.
                if baseline_sig is None or (call_args, arg_types) != baseline_sig:
                    raise AssertionError(
                        f"optional kernel takes {call_args}, baseline takes {baseline_sig}"
                    )
            # Reapply the hints the kernel was built with: codegen_kernel reads hints
            # too (e.g. for size_hints).
            with (
                V.set_kernel_handler(kernel),
                config.patch(**config_patches),
                V.graph.sizevars.optimization_hint_overrides(
                    kernel.optimization_hint_overrides
                ),
            ):
                src_code = kernel.codegen_kernel()
            src_hash = code_hash(src_code)
            # A TMA choice whose accesses all fell back to tl.load repeats an earlier one.
            if (
                has_optional
                and kernel.optional
                and any(k.code_hash == src_hash for k in kernels)
            ):
                kernels.remove(kernel)
                continue
            kernel_name = self.define_kernel(src_code, node_schedule, kernel)
            log.debug("Generating kernel code with kernel_name: %s", kernel_name)
            kernel.kernel_name = kernel_name
            kernel.code_hash = src_hash
        if len(kernels) != num_choices:
            # Kernel.__init__ also counted the choices dropped above.
            metrics.generated_kernel_count -= num_choices - len(kernels)

    @staticmethod
    def _record_other_choices_provenance(kernel, node_schedule) -> None:
        """codegen_comment records the kernel's provenance under its kernel_name,
        which for a ConditionalMultiKernel names its first choice. Record the other
        choices too: they compute the same nodes."""
        if not isinstance(kernel, ConditionalMultiKernel):
            return
        from ..debug import set_kernel_post_grad_provenance_tracing

        wrapper = V.graph.wrapper_code
        for choice in kernel.kernels[1:]:
            handle = set_kernel_post_grad_provenance_tracing(
                node_schedule, choice.kernel_name
            )
            if handle is not None:
                wrapper.make_comment(
                    f"{wrapper.comment} [Provenance debug handles] "
                    f"{choice.kernel_name}:{handle}"
                )

    def _launch_kernel_and_cleanup(
        self,
        kernel,
        base_scheduler_nodes: list[BaseSchedulerNode],
        *,
        free_buffers: bool = True,
    ) -> None:
        self.codegen_comment(base_scheduler_nodes, kernel.kernel_name)
        self._record_other_choices_provenance(kernel, base_scheduler_nodes)
        with V.graph.wrapper_code.kernel_profile_scope(
            kernel.kernel_name, base_scheduler_nodes
        ):
            kernel.call_kernel(kernel.kernel_name)

        if config.nan_asserts:
            kernel.codegen_nan_check()
        if config.warn_mix_layout:
            kernel.warn_mix_layout(kernel.kernel_name)

        V.graph.removed_buffers |= kernel.removed_buffers
        V.graph.inplaced_to_remove |= kernel.inplaced_to_remove

        if free_buffers:
            self.free_buffers_in_scheduler()

    def create_kernel_choices(
        self,
        kernel_features: SIMDKernelFeatures,
        kernel_args,
        kernel_kwargs,
        *,
        allow_tma_variants: bool = False,
    ) -> list[SIMDKernel]:
        return [
            self.kernel_type(
                *kernel_args,
                **kernel_kwargs,
            )
        ]

    def codegen_node_schedule_with_kernel(
        self,
        node_schedule,
        kernel,
    ):
        nodes = list(NodeScheduleMarker.only_nodes(node_schedule))
        split = self._native_matmul_row_split(nodes)
        if split is not None and split[2] < len(nodes):
            return self._codegen_native_matmul_row_epilogue_with_kernel(
                nodes, kernel, *split
            )
        with kernel:
            self._codegen_node_schedule_body(node_schedule, kernel)

    @staticmethod
    def _prepare_loop_body(body) -> None:
        indexing_dtype_strength_reduction(body)
        convert_index_expr_to_value_expr(body)

    def _codegen_node_schedule_body(self, node_schedule, kernel) -> None:
        """Run a node schedule into ``kernel``: collect indexing, then emit.

        Split out of ``codegen_node_schedule`` so the sub-parent path can reuse
        the body without the kernel-construction and benchmarking around it.
        """
        stack = contextlib.ExitStack()
        all_indexing = {}

        # First pass to collect indexing and decide inplace updates
        for node in node_schedule:
            if node is DisableReduction:
                stack.enter_context(kernel.disable_reduction())
            elif node is EnableReduction:
                stack.close()
            else:
                node.decide_inplace_update()
                index_vars = kernel.split_and_set_ranges(node.get_ranges())
                all_indexing.update(
                    dict.fromkeys(node._body.indexing_from_args(index_vars).values())
                )

        kernel.finalize_indexing(all_indexing.keys())

        # Second pass to do codegen
        for node in node_schedule:
            if node is DisableReduction:
                stack.enter_context(kernel.disable_reduction())
            elif node is EnableReduction:
                stack.close()
            else:
                # TODO - use split ranges ?
                self._prepare_loop_body(node._body)
                index_vars = kernel.split_and_set_ranges(node.get_ranges())
                node.codegen(index_vars)

    def _codegen_single_template(
        self,
        kernel,
        render,
        template_node,
        epilogue_nodes,
        prologue_nodes,
        *,
        only_gen_src_code=False,
    ):
        """Codegen a single template kernel variant.

        ``prologue_nodes`` are upstream of the template node. Their producer groups
        are routed to either the template's load-input or store-output region.

        Template fusion has three codegen placements:

        1. Load-input prologue fusion: producers of named template inputs such as
           A/B are generated in LOAD_INPUT_A / LOAD_INPUT_B. Their values
           participate in the main accumulator loop.
        2. Store-output input-producer fusion: producers of inputs consumed by
           STORE_OUTPUT are generated before the manual epilogue. Currently, only
           prefix inputs are supported.
        3. Output epilogue fusion: consumers of the template result, such as relu
           or multiply, are generated after epilogue_fn and before the final store.
        """
        # Epilogue reductions need an output tile that can hold them (see
        # tile_fits_reduction_epilogue). The scheduler rejects choices whose
        # tile doesn't fit, so reaching here with a misfit is a bug.
        if any(node.is_reduction() for node in epilogue_nodes):
            template = template_node.node
            tile = (
                template.output_tile
                if isinstance(template, ir.TritonTemplateBuffer)
                else None
            )
            if not tile_fits_reduction_epilogue(tile, template, epilogue_nodes):
                raise AssertionError(
                    f"output tile {tile} can't hold the reduction epilogue of "
                    f"{template.get_name()} (size {template.get_size()}); the "
                    "scheduler's choice pre-check should have rejected it"
                )

        buf_name_to_prologue_group = {}
        store_output_input_producer_groups = {}
        template_reads = template_node.used_buffer_names()
        producer_group = []
        for producer in prologue_nodes:
            names = producer.get_buffer_names()
            producer_group.append(producer)
            # Scheduler ordering keeps the nodes for each template input
            # contiguous. Accumulate nodes until one produces a buffer read
            # directly by the template, which completes the producer group.
            if names & template_reads:
                if len(names) != 1:
                    raise AssertionError(f"expected len(names) == 1, got {len(names)}")
                input_name = next(iter(names))
                if input_name in kernel.store_output_fusion_allowed_inputs:
                    store_output_input_producer_groups[input_name] = producer_group
                    kernel.store_output_fused_inputs.add(input_name)
                if input_name in kernel.load_input_fusion_allowed_inputs:
                    buf_name_to_prologue_group[input_name] = producer_group
                    kernel.load_input_fused_inputs.add(input_name)
                producer_group = []

        # All producer groups should have finalized with use in the template.
        if len(producer_group) != 0:
            raise AssertionError(
                f"expected empty producer_group, got {len(producer_group)}"
            )

        # Remove producer-fused inputs from input_buffers so that
        # remove_kernel_local_buffers can remove them.
        fused_inputs = kernel.load_input_fused_inputs | kernel.store_output_fused_inputs
        for buf_name in fused_inputs:
            kernel.args.input_buffers.pop(buf_name, None)

        # Dispatch to the kernel for source generation.  TritonTemplateKernel
        # handles the standard Triton path; ExternalTritonTemplateKernel
        # handles external backends (e.g. Helion).
        src_code = kernel.codegen_template_body(
            self,
            template_node,
            epilogue_nodes,
            buf_name_to_prologue_group,
            store_output_input_producer_groups,
            prologue_preserves_zero_mask,
            render,
        )

        if config.benchmark_kernel:
            num_gb = kernel.estimate_kernel_num_bytes() / 1e9
            src_code = (
                f"{kernel.imports_for_benchmark_kernel()}\n"
                f"{src_code}\n"
                f"{kernel.codegen_kernel_benchmark(num_gb).getvalue()}"
            )

        node_schedule = [*prologue_nodes, template_node, *epilogue_nodes]

        if only_gen_src_code:
            return src_code

        # Unfused epilogues are codegen'd separately in call_kernel;
        # exclude them from mark_run.
        unfused_set = OrderedSet([id(n) for n in kernel.get_unfused_epilogues()])
        with V.set_kernel_handler(kernel):
            template_node.mark_run()
            for node in epilogue_nodes:
                if id(node) not in unfused_set:
                    node.mark_run()
            for node in prologue_nodes:
                node.mark_run()

        kernel.kernel_name = self.define_kernel(src_code, node_schedule, kernel)

        return kernel

    def _get_multikernel_shapes(
        self, node: MultiTemplateBuffer
    ) -> tuple[tuple[int, ...], ...]:
        from ..ir import IRNode

        def get_size(arg):
            if not isinstance(arg, IRNode):
                return None
            if isinstance(arg, ir.BaseView):  # triton templates want the base tensor.
                arg = arg.unwrap_view()
            if (size := arg.maybe_get_size()) is None:
                return None
            return tuple(s for s in size)

        out = []
        for arg in list(node.inputs) + [node]:
            if isinstance(arg, (list, tuple)):
                out.append(tuple(get_size(_arg) for _arg in arg))
            else:
                out.append(get_size(arg))
        return tuple(out)

    def _kernel_has_dynamic_shapes(self, node: MultiTemplateBuffer) -> bool:
        shapes = self._get_multikernel_shapes(node)
        return any(
            any(
                isinstance(s, sympy.Expr) and not isinstance(s, sympy.Integer)
                for s in shape
            )
            for shape in shapes
        )

    def _make_shape_cache_key(
        self, node: MultiTemplateBuffer, hint: int
    ) -> tuple[tuple[int, ...], ...]:
        """
        Returns cache key for hint-based multi-graph; key is tuple of shapes with hint filled in.
        """
        shapes = self._get_multikernel_shapes(node)
        return tuple(
            tuple(
                hint
                if isinstance(s, sympy.Expr) and not isinstance(s, sympy.Integer)
                else s
                for s in shape
            )
            for shape in shapes
        )

    def codegen_template(
        self,
        template_node,
        epilogue_nodes,
        prologue_nodes,
        *,
        only_gen_src_code=False,
        hint_override: int | None = None,
    ) -> str | None:
        """
        Codegen a triton template with multi-kernel dispatch support.

        ``prologue_nodes`` are upstream of the template node. Their code may be
        emitted in either the template's load-input or store-output region.

        If `only_gen_src_code=True` the src code will be returned instead of being
        codegenned into the wrapper
        """

        _, (_numel, rnumel) = template_node.group
        if rnumel != 1:
            raise AssertionError(f"expected rnumel == 1, got {rnumel}")

        if (
            isinstance(template_node.node, MultiTemplateBuffer)
            and template_node.node._make_kernel_renders
            and len(template_node.node._make_kernel_renders) > 1
            and self._kernel_has_dynamic_shapes(template_node.node)
        ):
            kernels = {}
            src_codes = []

            for (
                size_hint,
                make_kernel_render,
            ) in template_node.node._make_kernel_renders.items():
                kernel, render = make_kernel_render(
                    template_node.node, hint_override=hint_override
                )

                if only_gen_src_code:
                    src_code = self._codegen_single_template(
                        kernel,
                        render,
                        template_node,
                        epilogue_nodes,
                        prologue_nodes,
                        only_gen_src_code=True,
                    )
                    if not isinstance(src_code, str):
                        raise AssertionError(
                            f"expected src_code to be a str, got {type(src_code)}"
                        )
                    # pyrefly: ignore [bad-argument-type]
                    src_codes.append(src_code)
                else:
                    if size_hint is None:
                        continue  # skip kernel generation based on real runtime value; only use hints
                    kernel = self._codegen_single_template(
                        kernel,
                        render,
                        template_node,
                        epilogue_nodes,
                        prologue_nodes,
                        only_gen_src_code=False,
                    )
                    shape_cache_key = (
                        None
                        if size_hint is None
                        else self._make_shape_cache_key(template_node.node, size_hint)
                    )
                    # pyrefly: ignore [unsupported-operation]
                    kernels[shape_cache_key] = kernel

            if only_gen_src_code:
                return "\n\n".join(src_codes)

            BenchmarkedMultiKernel.merge_workspaces_inplace(list(kernels.values()))
            multi_kernel = SizeHintMultiKernel(kernels)
            node_schedule = [*prologue_nodes, template_node, *epilogue_nodes]
            self.codegen_comment(node_schedule, multi_kernel.kernel_name)
            with V.graph.wrapper_code.kernel_profile_scope(
                multi_kernel.launched_kernel_name(), node_schedule
            ):
                multi_kernel.call_kernel(multi_kernel.kernel_name)
            V.graph.removed_buffers |= multi_kernel.removed_buffers
            V.graph.inplaced_to_remove |= multi_kernel.inplaced_to_remove
            self.free_buffers_in_scheduler()
            return None
        else:
            kernel, render = template_node.node.make_kernel_render(
                template_node.node, hint_override=hint_override
            )

            if only_gen_src_code:
                return self._codegen_single_template(
                    kernel,
                    render,
                    template_node,
                    epilogue_nodes,
                    prologue_nodes,
                    only_gen_src_code=True,
                )
            else:
                kernel = self._codegen_single_template(
                    kernel,
                    render,
                    template_node,
                    epilogue_nodes,
                    prologue_nodes,
                    only_gen_src_code=False,
                )

                node_schedule = [*prologue_nodes, template_node, *epilogue_nodes]
                self.codegen_comment(node_schedule, kernel.kernel_name)
                with V.graph.wrapper_code.kernel_profile_scope(
                    kernel.kernel_name, node_schedule
                ):
                    kernel.call_kernel(kernel.kernel_name, template_node.node)

                V.graph.removed_buffers |= kernel.removed_buffers
                V.graph.inplaced_to_remove |= kernel.inplaced_to_remove
                self.free_buffers_in_scheduler()
                return None

    def codegen_sync(self):
        V.graph.wrapper_code.generate_debug_sync(V.graph.wrapper_code)

    def _create_combo_versions(
        self,
        int64_hints: dict[sympy.Symbol, int] | None,
        create: Callable[[torch.dtype, dict[sympy.Symbol, int] | None], Any],
        leaves: Callable[[Any], list[Any]],
    ) -> tuple[list[Any], list[dict[sympy.Symbol, int] | None]]:
        """Create the int32 version of a combo partition's kernel with the example's
        hints and the int64 version with int64_hints, by calling create(index_dtype,
        hints), which changes nothing outside the kernel. leaves(kernel) lists the
        kernels whose in-place updates must agree between the two versions: the
        kernel itself, or each sub-kernel of a combo kernel. Returns the two kernels,
        int32 first, and the hints each was created with. The kernels are named as
        the two versions before their source is generated, since the int64
        version's source records that it is compiled on its first launch."""
        versions: list[tuple[torch.dtype, dict[sympy.Symbol, int] | None]] = [
            (torch.int32, None),
            (torch.int64, int64_hints),
        ]
        kernels = [create(*version) for version in versions]
        pairs = zip(leaves(kernels[0]), leaves(kernels[1]), strict=True)
        if not all(self._same_inplace_updates(list(pair)) for pair in pairs):
            # Not expected to happen, see _same_inplace_updates; kept as a safety net.
            # Rebuild the int64 version from the example's hints, like the int32
            # version. A discarded build is not a generated kernel.
            versions[1] = (torch.int64, None)
            kernels[1] = create(*versions[1])
            # pyrefly: ignore [bad-assignment]
            metrics.generated_kernel_count -= 1
            for pair in zip(leaves(kernels[0]), leaves(kernels[1]), strict=True):
                self._check_same_graph_effects(list(pair))
        self._name_index_dtype_versions(*kernels)
        return kernels, [hints for _, hints in versions]

    def _codegen_standalone_kernel(
        self,
        node_info: NodeInfo,
        only_gen_src_code: bool,
        is_first_combo_launch: bool,
    ) -> tuple[list[str], Any]:
        """Build a combo partition that has a single node as a regular kernel. Returns
        the kernel to launch and the source code of each kernel it can launch. With
        config.dual_index_dtype_kernels, the kernel to launch can be a
        ConditionalMultiKernel, which launches an int32 or an int64 version after a
        size check; the source code of both is returned."""

        # new_kernel only makes the kernel object, with its settings: index dtype and
        # size hints. The kernel has no code yet.
        def new_kernel(
            index_dtype: torch.dtype | None = None,
            hints: dict[sympy.Symbol, int] | None = None,
            with_placeholders: bool = False,
        ) -> Any:
            kernel_kwargs: dict[str, Any] = {}
            if (
                node_info.features.indexing_node_schedule
                is not node_info.features.node_schedule
            ):
                kernel_kwargs["override_cooperative_reduction"] = False
            if index_dtype is not None:
                kernel_kwargs["override_index_dtype"] = index_dtype
            if hints is not None:
                kernel_kwargs["optimization_hint_overrides"] = hints
            if with_placeholders:
                kernel_kwargs["write_index_dtype_as_placeholder"] = True
            self.kernel_type.apply_feature_required_overrides(
                node_info.features, kernel_kwargs
            )
            apply_grid_split_kernel_kwargs(node_info.features, kernel_kwargs)
            kernel = self.kernel_type(
                node_info.tiling,
                features=node_info.features,
                tiling_scores=node_info.tiling_scores,
                **kernel_kwargs,
            )
            kernel._from_combo_codegen = True
            kernel._is_first_combo_launch = is_first_combo_launch
            return kernel

        # No conditions: the sizes are known to fit in int32, or known not to, so the
        # index dtype is picked from them without a guard and one kernel is enough.
        int32_conditions = (
            node_info.features.int32_index_conditions()
            if self._should_build_int32_and_int64()
            else None
        )
        if not int32_conditions or only_gen_src_code:
            # Code built only to be benchmarked has one version: the int32 one, which is
            # what the example's sizes launch, built without the int32 guard.
            kernel = new_kernel(torch.int32 if int32_conditions else None)
            self.process_kernel(kernel, node_info.node_schedule, only_gen_src_code)
            with V.set_kernel_handler(kernel):
                return [kernel.codegen_kernel()], kernel

        sizevars = V.graph.sizevars

        def build(
            index_dtype: torch.dtype,
            hints: dict[sympy.Symbol, int] | None,
            with_placeholders: bool = False,
        ) -> Any:
            with sizevars.optimization_hint_overrides(hints):
                kernel = new_kernel(index_dtype, hints, with_placeholders)
                self.codegen_node_schedule_with_kernel(node_info.node_schedule, kernel)
            return kernel

        # As in codegen_node_schedule: generated once, with placeholders for the index
        # dtype, this kernel is the int32 version, and the int64 version reuses its
        # body when it can.
        generic = build(
            torch.int32,
            None,
            self._can_share_index_dtype_body(node_info.features),
        )
        reuse = generic.is_generated_body_reusable()
        if reuse:
            # The two versions are copies, which are not counted: count one of them.
            # pyrefly: ignore [bad-assignment]
            metrics.generated_kernel_count += 1

        # create makes one version: the kernel object, with that version's index dtype
        # and size hints, and its body. It changes nothing outside the kernel;
        # _apply_combo_kernel_graph_effects does that once, after both are created.
        def create(
            index_dtype: torch.dtype, hints: dict[sympy.Symbol, int] | None
        ) -> Any:
            if reuse:
                return generic.make_version_from_shared_body(index_dtype, hints)
            if index_dtype == torch.int32:
                return generic
            return build(index_dtype, hints)

        kernels, versions_hints = self._create_combo_versions(
            _int64_kernel_hint_overrides(int32_conditions), create, lambda k: [k]
        )
        src_codes = []
        for kernel, hints in zip(kernels, versions_hints, strict=True):
            with (
                V.set_kernel_handler(kernel),
                sizevars.optimization_hint_overrides(hints),
            ):
                src_codes.append(kernel.codegen_kernel())
        self._apply_combo_kernel_graph_effects(
            kernels[0], node_info.node_schedule, False
        )
        # The int32 version goes first, as in codegen_node_schedule.
        return src_codes, ConditionalMultiKernel(
            [(sympy.And(*int32_conditions), kernels[0]), (sympy.true, kernels[1])]
        )

    def _probe_subkernel_heuristic(self, node_info: NodeInfo) -> tuple[list[Any], Any]:
        from ..runtime.triton_heuristics import (
            persistent_reduction,
            pointwise,
            reduction,
        )
        from .triton_utils import select_tile_hint

        kernel_kwargs: dict[str, Any] = dict(
            is_combo_kernel=True,
            override_cooperative_reduction=False,
        )
        self.kernel_type.apply_feature_required_overrides(
            node_info.features, kernel_kwargs
        )
        kernel = self.kernel_type(
            node_info.tiling,
            features=node_info.features,
            tiling_scores=node_info.tiling_scores,
            **kernel_kwargs,
        )
        with config.patch(benchmark_kernel=False), V.set_kernel_handler(kernel):
            self.codegen_node_schedule_with_kernel(node_info.node_schedule, kernel)
            _ = kernel.codegen_kernel()

        size_hints = {
            prefix: next_power_of_2(int(V.graph.sizevars.optimization_hint(numel)))
            for prefix, numel in kernel.numels.items()
            if not prefix_is_reduction(prefix) or kernel.inside_reduction
        }
        inductor_meta = cast(
            "InductorMeta",
            {
                **kernel.inductor_meta_common(),
                **kernel.inductor_meta_per_kernel(),
                "skip_extra_autotune_configs": True,
            },
        )
        if kernel.persistent_reduction:
            configs = persistent_reduction(
                size_hints,
                reduction_hint=kernel.features.get_reduction_hint(kernel.tiling_scores),
                triton_meta=kernel.triton_meta,
                inductor_meta=inductor_meta,
                return_configs=True,
            )
        elif kernel.inside_reduction:
            configs = reduction(
                size_hints,
                reduction_hint=kernel.features.get_reduction_hint(kernel.tiling_scores),
                triton_meta=kernel.triton_meta,
                inductor_meta=inductor_meta,
                return_configs=True,
            )
        else:
            _, _, signature, _ = kernel.args.python_argdefs()
            configs = pointwise(
                size_hints,
                triton_meta=kernel.triton_meta,
                tile_hint=select_tile_hint(size_hints, signature),
                inductor_meta=inductor_meta,
                return_configs=True,
            )
        return configs, kernel

    @staticmethod
    def _stitch_combo_block_config(chosen_configs: list[Any]) -> dict[str, int]:
        """Suffix each subkernel's BLOCK kwargs into one combo config dict
        (XBLOCK -> XBLOCK_0, XBLOCK_1, ...; R0_BLOCK -> R0_BLOCK_0, ...)."""
        return {
            f"{key}_{i}": int(cfg.kwargs[key])
            for i, cfg in enumerate(chosen_configs)
            for key in cfg.kwargs
            if key.endswith("BLOCK")
        }

    @staticmethod
    def _stitch_no_bench_combo_config(
        chosen_configs: list[Any], chosen_nodes: list[Any]
    ) -> Any:
        import triton

        def node_total_bytes(snode: Any) -> int:
            return sum(
                V.graph.get_dep_size_hint(d, count_bytes=True)
                for d in itertools.chain(
                    snode.read_writes.reads, snode.read_writes.writes
                )
            )

        # Heaviest subkernel by total memory traffic dominates runtime; its
        # config is authoritative for the combo. Its num_warps, num_stages,
        # and non-BLOCK kwargs (HIP backend options like waves_per_eu) apply
        # combo-wide. Per-subkernel BLOCK kwargs are suffixed (XBLOCK_0, ...).
        winner_idx = max(
            range(len(chosen_configs)),
            key=lambda i: node_total_bytes(chosen_nodes[i]),
        )
        winner_cfg = chosen_configs[winner_idx]

        stitched_kwargs: dict[str, Any] = SIMDScheduling._stitch_combo_block_config(
            chosen_configs
        )
        stitched_kwargs.update(
            {
                key: value
                for key, value in winner_cfg.kwargs.items()
                if not key.endswith("BLOCK")
            }
        )

        return triton.Config(
            stitched_kwargs,
            num_warps=int(winner_cfg.num_warps),
            num_stages=int(winner_cfg.num_stages),
        )

    def _autotune_subkernels_compile_time(
        self, group: list[Any], node_schedule_map: dict[Any, NodeInfo]
    ) -> list[Any | None]:
        """Autotune each combo subkernel standalone at compile time and read back its winning
        config (None for a subkernel whose compile or benchmark failed, which the caller
        carves out to run standalone instead of failing the compile).

        Triton precompiles are submitted to the async compile pool as each subkernel is codegened.
        The subkernels are then benchmarked in compile-completion order through the standard
        benchmark_codegened_module path, so device benchmarking overlaps the remaining precompiles
        while retaining preserve_rng_state, argument cloning and the n_spills guard. Subkernels
        with a single candidate config (unless coordinate descent tuning is on) or an autotune
        cache hit are taken directly with no benchmark.
        """
        from concurrent.futures import as_completed

        from ..async_compile import AsyncCompile
        from ..codecache import CodeCacheFuture

        async_compile = AsyncCompile()
        use_process_pool = async_compile.use_process_pool()
        work: list[tuple[Any, Any, bool, bool, Any]] = []
        futures_by_autotuner: dict[int, Any] = {}
        seen_autotuners: OrderedSet[int] = OrderedSet()

        # Benchmark codegen must not count toward generated_kernel_count: these kernels
        # are never emitted into the wrapper.
        old_kernel_count = metrics.generated_kernel_count
        for pn in group:
            node_info = node_schedule_map[pn]
            # Cooperative reductions are disabled to match how the combo emits its
            # subkernels; force_cooperative_reductions must be patched too since it
            # short-circuits should_use_cooperative_reduction before the first flag.
            with config.patch(
                {
                    "triton.cooperative_reductions": False,
                    "triton.force_cooperative_reductions": False,
                }
            ):
                src_code = self.generate_kernel_code_from_nodes(
                    pn.get_nodes(),
                    benchmark_kernel=True,
                    coalesce_analysis=node_info.features.coalesce_analysis,
                )
            mod = PyCodeCache.load(src_code)
            autotuner = mod.triton_
            configs = autotuner.configs
            already_tuned = bool(autotuner.launchers)  # from a prior compile this run
            # One candidate config -> nothing to autotune among configs, so take it directly.
            # Skip only when CDT is off: with CDT on, coordinate descent can still improve a
            # single config by searching its neighbors.
            single = (
                not config.coordinate_descent_tuning
                and configs is not None
                and len(configs) == 1
            )
            autotuner_id = id(autotuner)
            duplicate = autotuner_id in seen_autotuners
            seen_autotuners.add(autotuner_id)
            future = futures_by_autotuner.get(autotuner_id)
            if not already_tuned and not duplicate and not single and use_process_pool:
                # triton() may compile synchronously and return a raw autotuner
                # (e.g. TRITON_INTERPRET=1) despite use_process_pool being True.
                maybe_future = async_compile.triton("triton_", src_code)
                future = (
                    maybe_future if isinstance(maybe_future, CodeCacheFuture) else None
                )
                futures_by_autotuner[autotuner_id] = future
            work.append((pn, mod, already_tuned or duplicate, single, future))
        metrics.generated_kernel_count = old_kernel_count

        winners: list[Any | None] = [None] * len(work)
        failed: OrderedSet[int] = OrderedSet()

        def fallback(index: int, pn: Any) -> None:
            counters["inductor"]["combo_subkernel_autotune_fallback"] += 1
            log.warning("combo compile-time autotune failed for %s; carving out", pn)
            failed.add(index)

        def benchmark(index: int) -> None:
            pn, mod, already_tuned, single, _ = work[index]
            autotuner = mod.triton_
            configs = autotuner.configs
            benchmark_failed = False
            if not already_tuned and not single:
                # skip_perf_cache: the winner is needed in launchers, not just the timing.
                try:
                    ms, _mod_path = self.benchmark_codegened_module(
                        mod, skip_perf_cache=True
                    )
                except Exception:
                    log.debug("combo subkernel benchmark raised", exc_info=True)
                    ms = float("inf")
                # inf means the benchmark failed or spilled; launchers != 1 means the
                # autotune race never pruned to a winner.
                benchmark_failed = (
                    math.isinf(ms) and len(autotuner.launchers) != 1
                ) or len(autotuner.launchers) > 1
            if benchmark_failed:
                fallback(index, pn)
                return
            launchers = autotuner.launchers
            info = autotuner.autotune_cache_info or {}
            # cached == no fresh benchmark ran: in-process reuse (launchers already set),
            # the benchmark was skipped (no launchers), or a .best_config hit.
            cached = (
                already_tuned
                or not launchers
                or info.get("autotune_cache_state") == "hit"
            )
            counters["inductor"][
                "combo_subkernel_autotune_cached"
                if cached
                else "combo_subkernel_autotune"
            ] += 1
            if launchers:
                winners[index] = launchers[0].config
            elif configs:
                winners[index] = configs[0]
            else:
                # configs is None after a precompile that failed to produce launchers.
                fallback(index, pn)

        pending: dict[Any, list[int]] = {}
        ready: list[int] = []
        for index, (*_, future) in enumerate(work):
            raw_future = getattr(future, "future", None)
            if raw_future is None:
                ready.append(index)
            else:
                pending.setdefault(raw_future, []).append(index)

        def resolve_and_benchmark(future: Any, indices: list[int]) -> None:
            if future is not None:
                try:
                    # Waiting on the raw pool future (not the LambdaFuture wrapper)
                    # surfaces worker exceptions without repeating the wrapper's
                    # parent-side precompile of a kernel we discard: benchmark() uses
                    # mod.triton_, whose own precompile hits the now-warm disk cache.
                    future.result()
                except Exception:
                    for index in indices:
                        fallback(index, work[index][0])
                    return
            for index in indices:
                benchmark(index)

        resolved_futures: OrderedSet[int] = OrderedSet()
        for index in ready:
            future = work[index][-1]
            if future is not None and id(future) in resolved_futures:
                future = None
            elif future is not None:
                resolved_futures.add(id(future))
            resolve_and_benchmark(future, [index])

        for raw_future in as_completed(pending):
            resolve_and_benchmark(raw_future, pending[raw_future])

        if any(w is None for i, w in enumerate(winners) if i not in failed):
            raise AssertionError("expected all combo subkernels to be autotuned")
        return winners

    def _build_combo_kernel(
        self,
        fusion_pns: list[Any],
        node_schedule_map: dict[Any, NodeInfo],
        enable_autotune: bool,
        mixed_sizes: bool,
        per_subkernel_blocks: bool,
        only_gen_src_code: bool,
        index_dtypes: list[torch.dtype | None] | None = None,
    ) -> Any:
        """Build a ComboKernel and its sub-kernels from a list of partition nodes, and
        apply its effects on the graph. index_dtypes: each sub-kernel's index dtype, or
        None to choose it from its sizes."""
        kernel = self._create_combo_kernel(
            fusion_pns,
            node_schedule_map,
            enable_autotune,
            mixed_sizes,
            per_subkernel_blocks,
            index_dtypes=index_dtypes,
        )
        for sub_kernel, pn in zip(kernel.sub_kernels, fusion_pns, strict=True):
            self._apply_combo_kernel_graph_effects(
                sub_kernel, node_schedule_map[pn].node_schedule, only_gen_src_code
            )
        return kernel

    def _create_combo_kernel(
        self,
        fusion_pns: list[Any],
        node_schedule_map: dict[Any, NodeInfo],
        enable_autotune: bool,
        mixed_sizes: bool,
        per_subkernel_blocks: bool,
        index_dtypes: list[torch.dtype | None] | None = None,
        hint_overrides: dict[sympy.Symbol, int] | None = None,
        with_placeholders: list[bool] | None = None,
    ) -> Any:
        """Create a ComboKernel with a sub-kernel for each node of fusion_pns, changing
        nothing outside it.
        - index_dtypes: each sub-kernel's index dtype, or None to choose it from its
          sizes.
        - hint_overrides: size hints to use instead of the example's.
        - with_placeholders: for each sub-kernel, whether its body is generated with
          placeholders for the index dtype (SIMDKernel.write_index_dtype_as_placeholder)."""
        from .triton_combo_kernel import ComboKernel

        kernel = ComboKernel(
            triton_kernel_cls=self.kernel_type,
            enable_autotune=enable_autotune,
            mixed_sizes=mixed_sizes,
            per_subkernel_blocks=per_subkernel_blocks,
        )
        for i, pn in enumerate(fusion_pns):
            self._add_combo_sub_kernel(
                kernel,
                node_schedule_map[pn],
                index_dtypes[i] if index_dtypes else None,
                hint_overrides,
                with_placeholders[i] if with_placeholders else False,
            )
        return kernel

    def _add_combo_sub_kernel(
        self,
        kernel: Any,
        node_info: NodeInfo,
        index_dtype: torch.dtype | None,
        hint_overrides: dict[sympy.Symbol, int] | None,
        with_placeholders: bool = False,
    ) -> None:
        """Generate a sub-kernel for node_info's nodes and add it to the ComboKernel
        kernel, changing nothing outside it."""
        from .triton_combo_kernel import ComboKernel

        with V.graph.sizevars.optimization_hint_overrides(hint_overrides):
            subkernel = ComboKernel.create_triton_kernel(
                node_info.tiling,
                features=node_info.features,
                optimize_mask=not kernel.mixed_sizes,
                triton_kernel_cls=self.kernel_type,
                tiling_scores=node_info.tiling_scores,
                per_subkernel_blocks=kernel.per_subkernel_blocks,
                override_index_dtype=index_dtype,
                optimization_hint_overrides=hint_overrides,
                write_index_dtype_as_placeholder=with_placeholders,
            )
            self.codegen_node_schedule_with_kernel(
                node_info.node_schedule, kernel.create_sub_kernel(subkernel)
            )

    @staticmethod
    def _combo_launch_candidates(winners: list[Any]) -> list[Any]:
        """Deduplicate the subkernels' winner launch configs (non-block kwargs + num_warps +
        num_stages) into the candidate set for the combo's kernel-level autotune."""
        from .triton_combo_kernel import ComboLaunchConfig

        seen: dict[Any, Any] = {}
        for w in winners:
            nb = {k: int(v) for k, v in w.kwargs.items() if not k.endswith("BLOCK")}
            key = (tuple(sorted(nb.items())), int(w.num_warps), int(w.num_stages))
            seen[key] = ComboLaunchConfig(nb, int(w.num_warps), int(w.num_stages))
        return [seen[k] for k in sorted(seen)]

    def generate_combo_kernel_code(
        self,
        subkernel_nodes: list[BaseSchedulerNode],
        custom_part_algorithm: bool,
        enable_autotune: bool,
        mixed_sizes: bool,
        only_gen_src_code: bool = False,
        per_subkernel_blocks: bool = False,
    ) -> list[tuple[str | list[str] | None, Any, Any]]:
        """
        Generate kernel code for combo kernel partitions.

        Partitions subkernel_nodes using horizontal_partition(), then generates
        kernel code for each partition. Single-node partitions are generated as
        regular kernels, while multi-node partitions use ComboKernel.

        Returns one (src_code, kernel, node_group) per launch: kernel is what to launch
        and src_code its source code. With config.dual_index_dtype_kernels, kernel can
        be a ConditionalMultiKernel that launches an int32 or an int64 version, and
        src_code is then the list of both sources. For any other kernel src_code stays
        a single string, so that callers outside this file, such as overrides of
        TritonScheduling.benchmark_combo_kernel, keep working.
        """
        from .triton import TritonKernel
        from .triton_combo_kernel import ComboKernel

        def code_of(src_codes: list[str]) -> str | list[str]:
            # Only a ConditionalMultiKernel has more than one source.
            return src_codes if len(src_codes) > 1 else src_codes[0]

        # This is currently the only type supported by this method
        if not issubclass(self.kernel_type, TritonKernel):
            raise AssertionError(
                f"expected self.kernel_type to subclass TritonKernel, "
                f"got {self.kernel_type}"
            )

        def combo_dual_index_dtype_plan(
            features: list[SIMDKernelFeatures],
        ) -> _ComboDualIndexDtypePlan | None:
            """How to build the int32 and int64 versions of a combo kernel whose
            sub-kernels have features. None if one version is enough: every sub-kernel's
            sizes are known to fit in int32 or known not to, so each sub-kernel's index
            dtype is picked from its sizes without a guard."""
            if not self._should_build_int32_and_int64():
                return None
            conditions = [f.int32_index_conditions() for f in features]
            unknown = [bool(conds) for conds in conditions]
            if not any(unknown):
                return None
            all_conditions = [c for conds in conditions if conds for c in conds]
            return _ComboDualIndexDtypePlan(
                sympy.And(*all_conditions),
                unknown,
                _int64_kernel_hint_overrides(all_conditions),
            )

        def build_dual_combo_kernel(
            fusion_pns: list[Any],
            node_schedule_map: dict[Any, NodeInfo],
            enable_autotune: bool,
            mixed_sizes: bool,
            plan: _ComboDualIndexDtypePlan,
        ) -> tuple[list[str], ConditionalMultiKernel]:
            """Build the int32 and int64 versions of the combo kernel of fusion_pns as
            plan says, with the partition and tilings picked from the example's sizes, and
            return their source code and a ConditionalMultiKernel that launches one of them
            after the size check."""

            # build generates a combo kernel from the nodes, with the given index dtype
            # for the sub-kernels whose sizes might not fit in int32. It changes
            # nothing outside the kernel.
            def build(
                dtype: torch.dtype,
                hints: dict[sympy.Symbol, int] | None,
                with_placeholders: list[bool] | None = None,
            ) -> Any:
                return self._create_combo_kernel(
                    fusion_pns,
                    node_schedule_map,
                    enable_autotune,
                    mixed_sizes,
                    per_subkernel_blocks=False,
                    index_dtypes=[dtype if u else None for u in plan.unknown],
                    hint_overrides=hints,
                    with_placeholders=with_placeholders,
                )

            # As in codegen_node_schedule, the body of each sub-kernel whose sizes
            # might not fit in int32 is generated once, with placeholders for the index
            # dtype, when it can be reused. The int32 version is that combo kernel.
            # The int64 version reuses the body of each sub-kernel that allows it, and
            # of the sub-kernels with one index dtype, and generates the others from
            # the nodes.
            with_placeholders = [
                u and self._can_share_index_dtype_body(node_schedule_map[pn].features)
                for pn, u in zip(fusion_pns, plan.unknown, strict=True)
            ]
            generic = build(torch.int32, None, with_placeholders)
            unsafe = [
                (i, attribute)
                for i, sub_kernel in enumerate(generic.sub_kernels)
                if (attribute := sub_kernel._find_attribute_unsafe_to_copy())
            ]
            if any(with_placeholders) and unsafe:
                i, attribute = unsafe[0]
                _log_body_not_reusable(
                    f"attribute {attribute} of sub-kernel {i}, which "
                    "make_version_from_shared_body cannot copy"
                )
            # is_generated_body_reusable logs why a sub-kernel's body is not reused.
            reusable = (
                [
                    not u or (p and sub_kernel.is_generated_body_reusable())
                    for u, p, sub_kernel in zip(
                        plan.unknown,
                        with_placeholders,
                        generic.sub_kernels,
                        strict=True,
                    )
                ]
                if not unsafe
                else []
            )

            # create makes one version of the combo kernel, with that version's index
            # dtypes and size hints. It changes nothing outside the kernel.
            def create(
                dtype: torch.dtype, hints: dict[sympy.Symbol, int] | None
            ) -> Any:
                if not any(with_placeholders) or unsafe:
                    # No sub-kernel body is reused: as without
                    # dual_index_dtype_shared_body.
                    return generic if dtype == torch.int32 else build(dtype, hints)
                version = generic.new_version()
                for pn, u, reuse, sub_kernel in zip(
                    fusion_pns, plan.unknown, reusable, generic.sub_kernels, strict=True
                ):
                    if reuse or dtype == torch.int32:
                        version.add_sub_kernel(
                            sub_kernel.make_version_from_shared_body(
                                dtype if u else None, hints
                            )
                        )
                    else:
                        self._add_combo_sub_kernel(
                            version, node_schedule_map[pn], dtype, hints
                        )
                return version

            if any(with_placeholders) and not unsafe:
                # The two versions are new combo kernels, so this one is not counted.
                # pyrefly: ignore [bad-assignment]
                metrics.generated_kernel_count -= 1

            kernels, versions_hints = self._create_combo_versions(
                plan.int64_hints, create, lambda k: k.sub_kernels
            )
            src_codes = []
            for kernel, hints in zip(kernels, versions_hints, strict=True):
                with V.graph.sizevars.optimization_hint_overrides(hints):
                    src_codes.append(kernel.codegen_kernel())
            for i, pn in enumerate(fusion_pns):
                self._apply_combo_kernel_graph_effects(
                    kernels[0].sub_kernels[i],
                    node_schedule_map[pn].node_schedule,
                    False,
                )
            # The int32 version goes first, as in codegen_node_schedule.
            return src_codes, ConditionalMultiKernel(
                [(plan.int32_condition, kernels[0]), (sympy.true, kernels[1])]
            )

        fused_node_lists = [node.get_nodes() for node in subkernel_nodes]
        node_schedule_map: dict[Any, NodeInfo] = {}
        for pn, nodes in zip(subkernel_nodes, fused_node_lists):
            features = self._kernel_features_from_nodes(nodes)
            if (
                per_subkernel_blocks
                and config.triton.coalesce_tiling_analysis
                and features.indexing_node_schedule is features.node_schedule
            ):
                if not isinstance(
                    pn, (scheduler.FusedSchedulerNode, scheduler.SchedulerNode)
                ):
                    raise AssertionError(
                        f"expected pn to be FusedSchedulerNode or "
                        f"SchedulerNode, got {type(pn)}"
                    )
                features.coalesce_analysis = pn.get_coalesce_analysis()
            numel, rnumel = features.numel, features.reduction_numel
            node_schedule = features.indexing_node_schedule
            tiling_scores = None
            if per_subkernel_blocks:
                tiling, tiling_scores = self.get_tiling_and_scores(
                    features.node_schedule,
                    numel,
                    rnumel,
                    features.coalesce_analysis,
                )
            else:
                tiling = self.select_tiling(features.node_schedule, numel, rnumel)
            is_persistent_reduction = (
                features.is_reduction()
                and V.choices.should_use_persistent_reduction(
                    features.with_tiling_scores(tiling_scores),
                    cooperative_reduction=False,
                )
            )
            node_schedule_map[pn] = NodeInfo(
                node_schedule=node_schedule,
                tiling=tiling,
                tiling_scores=tiling_scores,
                numel=numel,
                rnumel=rnumel,
                features=features,
                is_persistent_reduction=is_persistent_reduction,
            )

        partitions = ComboKernel.horizontal_partition(
            nodes=subkernel_nodes,
            triton_scheduling=self,
            custom_algorithm=custom_part_algorithm,
            node_info_map=node_schedule_map,
        )
        # Combo launch configs do not enforce the complete-row XBLOCK minimum.
        # Keep the native matmul and its row epilogue fused in a standalone kernel.
        safe_partitions = []
        for group in partitions:
            combo_nodes = []
            for pn in group:
                features = node_schedule_map[pn].features
                if features.indexing_node_schedule is not features.node_schedule:
                    safe_partitions.append([pn])
                else:
                    combo_nodes.append(pn)
            if combo_nodes:
                safe_partitions.append(combo_nodes)
        partitions = safe_partitions
        log.debug(
            "ComboKernels: %d nodes partitioned into %s groups",
            len(subkernel_nodes),
            [len(p) for p in partitions],
        )
        kernel_code_list = []
        for node_group in partitions:
            if len(node_group) == 0:
                continue

            if len(node_group) == 1:
                # Single-node partition
                node_info = node_schedule_map[node_group[0]]
                if only_gen_src_code:
                    # Skip code generation - caller has cached benchmark results
                    kernel_code_list.append((None, None, node_group))
                else:
                    src_codes, kernel = self._codegen_standalone_kernel(
                        node_info, only_gen_src_code, not kernel_code_list
                    )
                    # pyrefly: ignore [bad-argument-type]
                    kernel_code_list.append((code_of(src_codes), kernel, node_group))
            else:
                # Compile-time subkernel autotuning is not vetted for deterministic mode.
                deterministic_compile_time_fallback = (
                    per_subkernel_blocks
                    and config.combo_kernel_compile_time_autotune
                    and config.deterministic_mode_enabled()
                )
                if (
                    enable_autotune
                    and per_subkernel_blocks
                    and config.combo_kernel_compile_time_autotune
                    and not deterministic_compile_time_fallback
                    and not only_gen_src_code
                ):
                    group = list(node_group)
                    tuned = self._autotune_subkernels_compile_time(
                        group, node_schedule_map
                    )
                    # A None winner means its compile/benchmark failed; carve it out to
                    # run standalone rather than stitch a bogus config or fail compile.
                    fusable = [(pn, w) for pn, w in zip(group, tuned) if w is not None]
                    carve_out = [pn for pn, w in zip(group, tuned) if w is None]
                    if len(fusable) >= 2:
                        fusable_pns = [pn for pn, _ in fusable]
                        winners = [w for _, w in fusable]
                        kernel = self._build_combo_kernel(
                            fusable_pns,
                            node_schedule_map,
                            enable_autotune=True,
                            mixed_sizes=mixed_sizes,
                            per_subkernel_blocks=True,
                            only_gen_src_code=only_gen_src_code,
                        )
                        kernel.combo_compile_time_autotune = True
                        kernel.combo_launch_candidates = self._combo_launch_candidates(
                            winners
                        )
                        # Compile-time autotune needs only the per-subkernel block sizes;
                        # warps / num_stages / backend kwargs are autotuned over
                        # combo_launch_candidates.
                        kernel.stitched_block_config = self._stitch_combo_block_config(
                            winners
                        )
                        src_code = kernel.codegen_kernel()
                        # pyrefly: ignore [bad-argument-type]
                        kernel_code_list.append((src_code, kernel, fusable_pns))
                    else:
                        # Fewer than two tunable sub-kernels: emit them all standalone.
                        carve_out = list(group)
                    for pn in carve_out:
                        co_srcs, co_kernel = self._codegen_standalone_kernel(
                            node_schedule_map[pn],
                            only_gen_src_code,
                            not kernel_code_list,
                        )
                        # pyrefly: ignore [bad-argument-type]
                        kernel_code_list.append((code_of(co_srcs), co_kernel, [pn]))
                    continue
                # Use heuristic block sizes when autotuning is disabled or when
                # deterministic mode prevents compile-time subkernel benchmarking.
                no_bench_mode = per_subkernel_blocks and (
                    not enable_autotune or deterministic_compile_time_fallback
                )
                fusion_pns: list[Any] = []
                fusion_configs: list[Any] = []
                carve_out_pns: list[Any] = []
                if no_bench_mode:
                    old_kernel_count = metrics.generated_kernel_count
                    try:
                        for pn in node_group:
                            configs, probe_kernel = self._probe_subkernel_heuristic(
                                node_schedule_map[pn]
                            )
                            if torch.version.hip or torch.xpu.is_available():
                                fuse_ok = configs and not probe_kernel.autotune_hints
                            else:
                                # TODO: fusing based on a hardcoded config count is
                                # arbitrary: len(configs) <= 2 fits only the stock CUDA
                                # heuristics, so any added config changes the decision
                                # and can unintentionally disable combo kernels.
                                # Currently, the skip_extra_autotune_configs
                                # inductor_meta flag mitigates this. In the long run we
                                # should use an explicit signal from the heuristic
                                # instead.
                                fuse_ok = configs and len(configs) <= 2
                            if fuse_ok:
                                fusion_pns.append(pn)
                                fusion_configs.append(configs[0])
                            else:
                                carve_out_pns.append(pn)
                    finally:
                        if only_gen_src_code:
                            metrics.generated_kernel_count = old_kernel_count
                    if len(fusion_pns) < 2:
                        fusion_pns = []
                        fusion_configs = []
                        carve_out_pns = list(node_group)
                else:
                    fusion_pns = list(node_group)

                plan = None
                index_dtypes = None
                if len(fusion_pns) >= 2:
                    if not per_subkernel_blocks:
                        features = [node_schedule_map[pn].features for pn in fusion_pns]
                        plan = combo_dual_index_dtype_plan(features)
                    elif config.dual_index_dtype_kernels and not only_gen_src_code:
                        # TODO: build int32 and int64 versions here too. Each
                        # sub-kernel's block sizes are picked from the example's sizes
                        # before the combo kernel is built. Without benchmarking
                        # (no-bench mode) they could be picked again with the int64
                        # hints, but compile-time autotuning would have to benchmark
                        # each sub-kernel at sizes past int32.
                        log.debug(
                            "dual_index_dtype_kernels: single kernel for "
                            "combo_kernel_per_subkernel_blocks"
                        )
                if plan is not None and only_gen_src_code:
                    # Benchmark code only: build the int32 version, the one the
                    # example's sizes launch, without the int32 guard that choosing
                    # the index dtype from the sizes would install.
                    index_dtypes = [torch.int32 if u else None for u in plan.unknown]
                    plan = None
                if plan is not None:
                    src_codes, kernel = build_dual_combo_kernel(
                        fusion_pns,
                        node_schedule_map,
                        enable_autotune,
                        mixed_sizes,
                        plan,
                    )
                    # pyrefly: ignore [bad-argument-type]
                    kernel_code_list.append((src_codes, kernel, fusion_pns))
                elif len(fusion_pns) >= 2:
                    kernel = self._build_combo_kernel(
                        fusion_pns,
                        node_schedule_map,
                        enable_autotune=enable_autotune
                        and not deterministic_compile_time_fallback,
                        mixed_sizes=mixed_sizes,
                        per_subkernel_blocks=per_subkernel_blocks,
                        only_gen_src_code=only_gen_src_code,
                        index_dtypes=index_dtypes,
                    )

                    if no_bench_mode and fusion_configs:
                        kernel.no_bench_stitched_config = (
                            self._stitch_no_bench_combo_config(
                                fusion_configs, fusion_pns
                            )
                        )

                    src_code = kernel.codegen_kernel()
                    # pyrefly: ignore [bad-argument-type]
                    kernel_code_list.append((src_code, kernel, fusion_pns))

                for pn in carve_out_pns:
                    co_srcs, co_kernel = self._codegen_standalone_kernel(
                        node_schedule_map[pn],
                        only_gen_src_code,
                        not kernel_code_list,
                    )
                    # pyrefly: ignore [bad-argument-type]
                    kernel_code_list.append((code_of(co_srcs), co_kernel, [pn]))
        # pyrefly: ignore [bad-return]
        return kernel_code_list

    def codegen_combo_kernel(self, combo_kernel_node):
        subkernel_nodes = combo_kernel_node.get_subkernel_nodes()
        custom_part_algorithm = combo_kernel_node.use_custom_partition_algo
        enable_autotune = combo_kernel_node.enable_autotune
        mixed_sizes = config.combo_kernel_allow_mixed_sizes > 1 or (
            config.combo_kernel_allow_mixed_sizes == 1 and custom_part_algorithm
        )

        per_subkernel_blocks = combo_kernel_node.per_subkernel_blocks

        kernel_code_list = self.generate_combo_kernel_code(
            subkernel_nodes,
            custom_part_algorithm,
            enable_autotune,
            mixed_sizes,
            per_subkernel_blocks=per_subkernel_blocks,
        )

        for src_code, kernel, _ in kernel_code_list:
            if src_code is None:
                raise AssertionError("src_code must not be None")
            src_codes = src_code if isinstance(src_code, list) else [src_code]
            for code, leaf in zip(src_codes, leaf_kernels(kernel), strict=True):
                leaf.kernel_name = self.define_kernel(code, [combo_kernel_node], leaf)
            kernel_name = kernel.kernel_name
            self.codegen_comment(combo_kernel_node.snodes, kernel_name)
            self._record_other_choices_provenance(kernel, combo_kernel_node.snodes)
            log.debug("ComboKernels: generated kernel %s.", kernel_name)
            with V.graph.wrapper_code.kernel_profile_scope(
                kernel_name, combo_kernel_node.snodes
            ):
                kernel.call_kernel(kernel_name)

        self.free_buffers_in_scheduler()

    @classmethod
    @functools.lru_cache(32)
    def candidate_tilings(
        cls,
        node,
        numel,
        reduction_numel,
        hint_overrides_key: frozenset[tuple[sympy.Symbol, int]] | None = None,
    ) -> list[CandidateTiling]:
        """Candidate tilings of node, scored from optimization hints.
        hint_overrides_key is only part of the cache key, so that scores computed
        under some overrides are not reused under others."""
        is_pointwise = reduction_numel == 1

        def tile_ranges(is_pointwise: bool, ranges, rw) -> list[CandidateTiling]:
            """
            Compute tiling candidates by dividing up the iteration ranges.
            """
            if len(rw.range_vars) != len(ranges):
                raise AssertionError(f"{rw.range_vars=} {ranges=}")

            # isinstance(dep, MemoryDep): this filters out StarDeps. StarDeps refer to reads
            # that need to access the entire tensor; they don't contribute read indexing
            # information (and practically, they don't have dep.index so they can't be used
            # for stride_hints below
            dep_sources = [rw.reads, rw.writes]
            if not all(
                isinstance(dep, (MemoryDep, StarDep))
                for dep in itertools.chain.from_iterable(dep_sources)
            ):
                raise AssertionError("expected all deps to be MemoryDep or StarDep")
            deps = [
                dep
                for dep in itertools.chain.from_iterable(dep_sources)
                if dep.name not in V.graph.removed_buffers
                and isinstance(dep, MemoryDep)
            ]
            write_names = OrderedSet([dep.name for dep in rw.writes])

            def collapse_ranges(ranges: Sequence[sympy.Expr]) -> sympy.Expr:
                return V.graph.sizevars.simplify(sympy_product(ranges))

            # Default to no tiling.
            tilings = [
                CandidateTiling(
                    tiling=cls.create_partial_tiling(
                        [collapse_ranges(ranges)], is_pointwise
                    ),
                    name="none",
                    score=0,
                )
            ]

            # Find non-trivial tiling candidates.
            for dep in deps:
                strides = V.graph.sizevars.stride_hints(dep.index, rw.range_vars)
                if len(strides) != len(ranges):
                    raise AssertionError(
                        f"expected len(strides) == len(ranges), "
                        f"got {len(strides)} and {len(ranges)}"
                    )
                try:
                    split = strides.index(1) + 1
                    if split == len(ranges):
                        continue
                    if all(s == 0 for s in strides[split:]):
                        # if this is a broadcasted tensor and all dimensions after split are broadcast,
                        # this is not a real split
                        continue

                except ValueError:
                    continue

                tiled_groups = (
                    collapse_ranges(ranges[:split]),
                    collapse_ranges(ranges[split:]),
                )

                # score by number of elements
                score = V.graph.sizevars.optimization_hint(
                    sympy_product(
                        size for size, stride in zip(ranges, strides) if stride != 0
                    )
                )
                if dep.name in write_names:
                    # ngimel said contiguous writes is more important than reads
                    score *= 2
                if CandidateTiling.is_good_size(tiled_groups[0]):
                    score *= 2
                if CandidateTiling.is_good_size(tiled_groups[1]):
                    score *= 2

                if (
                    V.graph.sizevars.optimization_hint(
                        score - sympy_product(itertools.chain(ranges, reduction_ranges))
                    )
                    >= 0
                ):
                    tilings.append(
                        CandidateTiling(
                            tiling=cls.create_partial_tiling(
                                [
                                    collapse_ranges(ranges[:split]),
                                    collapse_ranges(ranges[split:]),
                                ],
                                reduction_numel,
                            ),
                            score=score,
                            name=dep.name,
                        )
                    )

            return tilings

        pointwise_ranges, reduction_ranges = node.get_ranges()
        if len(pointwise_ranges) <= 1 and len(reduction_ranges) <= 1:
            return []

        # Hint availability only gates profitability; it does not prove that
        # a tiling is valid. Compatibility checks validate the symbolic ranges
        # separately, so this hint check needs no guards.
        if not V.graph.sizevars.all_unbacked_explicitly_hinted(
            pointwise_ranges + reduction_ranges
        ):
            return []

        # Tile either pointwise or reduction dims.
        pointwise_ranges, reduction_ranges = node.get_ranges()
        partial_tilings = tile_ranges(
            is_pointwise,
            pointwise_ranges if is_pointwise else reduction_ranges,
            node.pointwise_or_reduction_read_writes(is_pointwise),
        )

        # Fill in the missing ranges.
        full_tilings = [
            CandidateTiling(
                tiling=cls.complete_partial_tiling(
                    tiling.tiling, numel, reduction_numel
                ),
                score=tiling.score,
                name=tiling.name,
            )
            for tiling in partial_tilings
        ]

        return full_tilings

    @classmethod
    def create_tiling(
        cls, pw_tiling: Sequence[sympy.Expr], reduction_tiling: Sequence[sympy.Expr]
    ) -> immutable_dict[str, sympy.Expr]:
        """
        Create a tiling dict from pointwise and reduction splits.
        """
        return immutable_dict(
            [
                *zip(
                    pointwise_prefixes(len(pw_tiling)),
                    pw_tiling,
                    strict=True,
                ),
                *zip(
                    reduction_prefixes(len(reduction_tiling)),
                    reduction_tiling,
                    strict=True,
                ),
            ]
        )

    @classmethod
    def create_partial_tiling(
        cls,
        tiling: Sequence[sympy.Expr],
        is_pointwise: bool,
    ) -> immutable_dict[str, sympy.Expr]:
        return cls.create_tiling(
            tiling if is_pointwise else [],
            tiling if not is_pointwise else [],
        )

    @classmethod
    def complete_partial_tiling(
        cls,
        tiling: dict[str, sympy.Expr],
        numel: sympy.Expr,
        reduction_numel: sympy.Expr,
    ) -> immutable_dict[str, sympy.Expr]:
        """
        Given a tiling for only pointwise or reduction dimensions, adds the missing one.
        """
        splits = list(tiling.values())
        is_pointwise = "x" in tiling

        total_numel = numel * reduction_numel
        missing_tiling = [total_numel / sympy_product(splits)]

        tiling_args = (
            (splits, missing_tiling) if is_pointwise else (missing_tiling, splits)
        )
        return cls.create_tiling(*tiling_args)

    @classmethod
    def get_nd_tilings(
        cls,
        node_schedule,
        pointwise_numel,
        reduction_numel,
    ) -> list[immutable_dict[str, sympy.Expr]]:
        """
        Creates N-dimensional tiling candidates, attempting to simplify loads/stores
        by tiling the kernel into higher dimensions.

        Mod/div periods suggest coordinate splits, including for coupled axes.
        These matches only propose candidates; codegen retains the full indices.

        Returns a list of tilings ranked by dimensionality.
        """

        def collapse_dims(
            dims: Sequence[sympy.Expr],
            fallback_numel: sympy.Expr,
        ) -> tuple[sympy.Expr, ...]:
            """
            Collapse dimensions to the maximum allowed number of tiles.
            """
            if not dims:
                return (fallback_numel,)
            max_tiles = get_max_tiles(2)
            num_leading_dims = max(0, len(dims) - max_tiles)
            first_trailing_dim = num_leading_dims + 1
            collapsed_leading_dim = sympy_product(dims[:first_trailing_dim])
            return (collapsed_leading_dim,) + tuple(dims[first_trailing_dim:])

        def tile_var_ranges(var_ranges, total_numel) -> tuple[sympy.Expr, ...]:
            tiling = []
            for var, numel in var_ranges:
                tiling.extend(block_dims[var] if block_dims is not None else [numel])

            # Prune dimensions of size 1.
            tiling = [
                dim
                for dim in tiling
                if not V.graph.sizevars.statically_known_equals(dim, sympy.S.One)
            ]

            return collapse_dims(tiling, total_numel)

        is_pointwise = reduction_numel == 1
        tilings = OrderedSet[immutable_dict[str, sympy.Expr]]()
        for node in EnableReduction.filter(node_schedule):
            if not isinstance(node, scheduler.SchedulerNode):
                continue

            # If this is a reduction schedule, skip nodes which are missing their
            # reduction ranges.
            node_ranges = node.get_ranges()
            if not is_pointwise and len(node_ranges[1]) == 0:
                continue

            # Use the node ranges as the default tiling candidate.
            default_pointwise_tiling = collapse_dims(node_ranges[0], pointwise_numel)
            default_reduction_tiling = collapse_dims(node_ranges[1], reduction_numel)
            node_tilings = [(default_pointwise_tiling, default_reduction_tiling)]

            # Search the indexing expressions for more candidates.
            # If we see modular indexing, try to subdivide ranges into their implied
            # block shape.
            memory_deps = [
                dep
                for dep in node.read_writes.reads_and_writes()
                if isinstance(dep, MemoryDep) and len(dep.ranges) > 0
            ]
            for dep in memory_deps:
                # Attempt to partition variable ranges into pointwise and reduction groups.
                # To achieve this, merge the leading ranges until we reach the pointwise numel.
                all_var_ranges = [*dep.ranges.items()]
                pointwise_vars_numel = sympy.S.One
                sizevars = V.graph.sizevars
                pointwise_end_idx = 0
                for idx, (_var, numel) in enumerate(all_var_ranges):
                    pointwise_vars_numel *= numel
                    pointwise_end_idx = idx
                    if sizevars.statically_known_geq(
                        pointwise_vars_numel, pointwise_numel
                    ):
                        break

                # Reject the split if it does not match the total pointwise numel.
                if not sizevars.statically_known_equals(
                    pointwise_vars_numel, pointwise_numel
                ):
                    continue

                # Partition var ranges into pointwise and reduction splits, tiling them
                # separately.
                reduction_start_idx = pointwise_end_idx + 1
                pointwise_var_ranges = all_var_ranges[:reduction_start_idx]
                reduction_var_ranges = (
                    None if is_pointwise else all_var_ranges[reduction_start_idx:]
                )
                has_periodic_coordinate = any(
                    term.free_symbols.intersection(dep.ranges)
                    for term in dep.index.atoms(FloorDiv, ModularIndexing)
                )
                match = (
                    BlockPatternMatcher.match_mod_div_block_expr(dep.index, dep.ranges)
                    if has_periodic_coordinate
                    else None
                )
                block_dims = match.dims if match is not None else None
                pointwise_tiling = tile_var_ranges(
                    pointwise_var_ranges, pointwise_numel
                )
                reduction_tiling = (
                    (sympy.S.One,)
                    if is_pointwise
                    else tile_var_ranges(
                        reduction_var_ranges,
                        reduction_numel,
                    )
                )

                if len(pointwise_tiling) and len(reduction_tiling) > 0:
                    node_tilings.append((pointwise_tiling, reduction_tiling))

            # Each memory dependency contributes one pointwise and reduction tiling. We
            # take the Cartesian product of these, yielding all possible joint tilings.
            for pointwise_tiling, reduction_tiling in itertools.product(
                *zip(*node_tilings)
            ):
                tilings.add(cls.create_tiling(pointwise_tiling, reduction_tiling))

        # Rank tilings by the number of dimensions. E.g., prefer 2D to 1D.
        # Since this is a stable sort, ties are broken by schedule order.
        ranked_tilings = sorted(
            tilings,
            key=len,
            reverse=True,
        )

        return ranked_tilings

    @classmethod
    def compute_tiling_strategy(
        cls,
        node_schedule: list[NodeScheduleEntry],
        pointwise_numel: sympy.Expr,
        reduction_numel: sympy.Expr,
        coalesce_analysis: CoalesceVarAnalysis,
    ) -> _TilingSelection:
        """
        Generates a tiling, and a score of each tile according to each tile's coalesced memory accesses.
        """
        tiling_var: sympy.Expr | None = (
            None
            if not coalesce_analysis.suggested_split
            else coalesce_analysis.suggested_split.var
        )

        all_iter_vars = coalesce_analysis.norm_read_writes.index_vars
        all_red_vars = coalesce_analysis.norm_read_writes.reduce_vars
        ranges = coalesce_analysis.norm_read_writes.var_ranges

        pw_ranges = [ranges[v] for v in all_iter_vars]
        red_ranges = [ranges[v] for v in all_red_vars]

        # Sometimes dynamic shapes is unable to prove equality without hint
        get_hint = V.graph.sizevars.optimization_hint
        torch._check(
            get_hint(sympy_product(pw_ranges)) == get_hint(pointwise_numel),
            lambda: f"{pw_ranges}, {pointwise_numel}, {node_schedule}",
        )

        torch._check(
            get_hint(sympy_product(red_ranges)) == get_hint(reduction_numel),
            lambda: f"{red_ranges}, {reduction_numel}, {node_schedule}",
        )

        # score of a pointwise or reduction split
        scored_sub_split: dict[Any, _SubSplit] = {}

        score_split: list[tuple[_SubSplit, _SubSplit]] = []

        def process_node_vars(
            vars_to_use: tuple[sympy.Expr, ...] = (),
            use_split_var: bool = False,
            is_pointwise: bool = False,
        ) -> _SubSplit:
            """
            Generate a tiling, and a tiling score, given vars to use as splits.
            """

            ranges = pw_ranges if is_pointwise else red_ranges
            target_numel = pointwise_numel if is_pointwise else reduction_numel
            # Some kernels have no reduction ranges, and a reduction numel of 1
            if not ranges:
                if target_numel:
                    return _SubSplit([target_numel], [], 0)
                else:
                    return _SubSplit([], [], 0)

            key = (repr(vars_to_use), use_split_var, is_pointwise)
            if out := scored_sub_split.get(key):
                return out

            splitting_vars = all_iter_vars if is_pointwise else all_red_vars

            splits = []
            split_scores = []
            prod = 1
            prev_var_coalesced_score = 0

            # iterate from non-dense to dense
            for v, v_range in zip(splitting_vars, ranges):
                if v not in vars_to_use:
                    prod *= v_range
                    prev_var_coalesced_score = coalesce_analysis.coalesced_by_var.get(
                        v, 0
                    )
                    continue

                if use_split_var and v == tiling_var:
                    var_tiling = coalesce_analysis.suggested_split
                    if var_tiling is None:
                        raise AssertionError("expected var_tiling to not be None")

                    tile = var_tiling.tiling_factor
                    remainder = FloorDiv(v_range, var_tiling.tiling_factor)

                    splits.append(prod * remainder)
                    split_scores.append(var_tiling.score)

                    splits.append(tile)
                    split_scores.append(coalesce_analysis.coalesced_by_var.get(v, 0))

                    prod = 1
                    prev_var_coalesced_score = 0

                    continue

                prod *= v_range
                splits.append(prod)
                split_scores.append(coalesce_analysis.coalesced_by_var.get(v, 0))
                prod = 1

            if prod != 1 or (is_pointwise and len(splits) == 0):
                splits.append(prod)
                split_scores.append(prev_var_coalesced_score)

            coalesced_memory = sum(split_scores)

            # penalize splits that leave small blocks
            # where we can't fully utilize full memory transaction
            # TODO: incorporate exact bitwidth, and read/write
            # coalesced write is 2x more important
            for i in range(len(splits)):
                s = V.graph.sizevars.optimization_hint(splits[i], fallback=32)
                s = min(s, 8)
                split_scores[i] = int(split_scores[i] * s / 8)

            sub_split = _SubSplit(splits, split_scores, coalesced_memory)
            scored_sub_split[key] = sub_split
            return sub_split

        # add the default tiling
        score_split.append(
            (
                process_node_vars(is_pointwise=True),
                process_node_vars(is_pointwise=False),
            )
        )

        if tiling_var:
            score_split.append(
                (
                    process_node_vars(
                        (tiling_var,), use_split_var=True, is_pointwise=True
                    ),
                    process_node_vars(is_pointwise=False),
                )
            )

        # TODO, add tests, reduction splits if config.triton.tile_reductions
        # TODO: we should ignore tiny increases in score for extra splits
        overlapping_iter_vars = (
            all_iter_vars & coalesce_analysis.coalesced_by_var.keys()
        )
        for v in overlapping_iter_vars:
            score_split.append(
                (
                    process_node_vars((v,), is_pointwise=True),
                    process_node_vars(is_pointwise=False),
                )
            )

        if reduction_numel == 1:
            max_tiles = get_max_tiles(default=3)
            if max_tiles > 3 and len(overlapping_iter_vars) >= 3:
                perf_hint_log.info(
                    "Coalescing tiling analysis enumerates variable combinations and "
                    "can have high compilation cost when triton.max_tiles > 3. "
                    "Consider setting triton.prefer_nd_tiling=True instead.",
                )
            for vars_to_use in itertools.chain.from_iterable(
                itertools.combinations(overlapping_iter_vars, n)
                for n in range(2, min(max_tiles, len(overlapping_iter_vars) + 1))
            ):
                score_split.append(
                    (
                        process_node_vars(vars_to_use, is_pointwise=True),
                        process_node_vars(is_pointwise=False),
                    )
                )

        tilings: list[tuple[CandidateTiling, immutable_dict[str, sympy.Expr], int]] = []
        for pw, red in score_split:
            candidate = CandidateTiling(
                cls.create_tiling(pw.splits, red.splits),
                score=sum(pw.split_scores) + sum(red.split_scores),
            )
            tiling_score = cls.create_tiling(pw.split_scores, red.split_scores)
            tilings.append(
                (candidate, tiling_score, pw.coalesced_memory + red.coalesced_memory)
            )

        default_tiling = cls.create_tiling([pointwise_numel], [reduction_numel])

        # add a slight penalty for longer tilings that don't increase score much,
        # and are poor sizes
        bad_size_additional_tiling_penalty = 1.025
        good_size_tiling_penalty = 1.005

        total_uncoalesced = sum(coalesce_analysis.uncoalesced_addrs.values())
        # Every access is either coalesced or not under a given tiling, and the
        # total is tiling-independent, so the uncoalesced remainder is exact.
        total_memory = (
            sum(coalesce_analysis.coalesced_by_var.values()) + total_uncoalesced
        )

        def score_mod(t):
            score_factor = 1.0
            for tile_size in t[0].tiling.values():
                if not CandidateTiling.is_good_size(tile_size):
                    score_factor = score_factor / bad_size_additional_tiling_penalty
                else:
                    score_factor = score_factor / good_size_tiling_penalty

            # Add uncoalesced memory score to prevent small coalesced benefits
            # from dominating large amounts of uncoalesced memory
            uncoalesced_penalty = total_uncoalesced * 0.05

            return -(t[0].score + uncoalesced_penalty) * score_factor

        def make_selection(
            tiling: dict[str, sympy.Expr],
            tiling_score: immutable_dict[str, sympy.Expr],
            coalesced_memory: int,
        ) -> _TilingSelection:
            return _TilingSelection(
                tiling,
                tiling_score,
                MemoryCoalescing(
                    coalesced=coalesced_memory,
                    uncoalesced=max(total_memory - coalesced_memory, 0),
                ),
            )

        # apply penalty for longer tilings that don't increase score much
        for cand, tiling_score, coalesced_memory in sorted(tilings, key=score_mod):
            if (
                cls.tiling_is_compatible(
                    node_schedule, pointwise_numel, reduction_numel, cand.tiling
                )
                or cand.tiling == default_tiling
            ):
                # Exclude the dummy reduction axis for pointwise-only kernels.
                tiling_len = len(cand.tiling) - (1 if reduction_numel == 1 else 0)
                if tiling_len > get_max_tiles(default=3):
                    perf_hint_log.info(
                        "Found optimal tiling with %s tiles but torch._inductor.config.triton.max_tiles "
                        "set to %s. Consider increasing",
                        tiling_len,
                        torch._inductor.config.triton.max_tiles,
                    )
                    continue

                return make_selection(cand.tiling, tiling_score, coalesced_memory)

            # surprisingly, the default tiling is not always read as compatible by `tiling_is_compatible`
            # TODO - look into, occurs with dynamic shapes often
            if cand.tiling == default_tiling:
                return make_selection(cand.tiling, tiling_score, coalesced_memory)

        return _TilingSelection(default_tiling, None, None)

    @classmethod
    def tiling_is_compatible(
        cls,
        node_schedule: list[NodeScheduleEntry],
        numel: sympy.Expr,
        reduction_numel: sympy.Expr,
        tiling: dict[str, sympy.Expr],
    ):
        if not isinstance(tiling, dict):
            raise AssertionError(f"expected tiling to be a dict, got {type(tiling)}")
        return all(
            SIMDKernel.is_compatible(
                tiling.values(), node.get_ranges(), reduction_numel=reduction_numel
            )
            for node in node_schedule
            if isinstance(node, scheduler.SchedulerNode)
        )

    @classmethod
    def get_first_compatible_tiling(
        cls,
        node_schedule: list[NodeScheduleEntry],
        numel: sympy.Expr,
        reduction_numel: sympy.Expr,
        ranked_tilings: list[dict[str, sympy.Expr]],
    ):
        for tiling in ranked_tilings:
            if cls.tiling_is_compatible(node_schedule, numel, reduction_numel, tiling):
                return tiling

        return None

    @classmethod
    def select_tiling(
        cls,
        node_schedule,
        numel,
        reduction_numel=sympy.S.One,
        coalesce_analysis: CoalesceVarAnalysis | None = None,
    ) -> dict[str, sympy.Expr]:
        return cls.get_tiling_and_scores(
            node_schedule, numel, reduction_numel, coalesce_analysis
        )[0]

    @classmethod
    def get_tiling_and_scores(
        cls,
        node_schedule,
        numel,
        reduction_numel=sympy.S.One,
        coalesce_analysis: CoalesceVarAnalysis | None = None,
    ) -> tuple[dict[str, sympy.Expr], dict[str, sympy.Expr] | None]:
        """
        Heuristics to decide how to tile kernels.
        Currently, we tile based on stride-1 dimensions.

        Returns:
            `(tile1, tile2, reduction_numel)` s.t. `tile1 * tile2 == numel`
        """
        selection = cls.select_tiling_with_memory(
            node_schedule, numel, reduction_numel, coalesce_analysis
        )
        return selection.tiling, selection.tiling_scores

    @classmethod
    def _grid_split_tiling(
        cls,
        node: scheduler.SchedulerNode,
        numel: sympy.Expr,
        reduction_numel: sympy.Expr,
        split: int,
    ) -> immutable_dict[str, sympy.Expr]:
        """Pointwise tiling for a split-as-grid stage-1 kernel.

        Stage-1's ranges are ``[*kept, split]``. Each kept dim gets its own tile so
        its index stays affine, and the split goes last so it lands on x, which for
        these kernels carries no tensor dim. Leading kept dims are merged to stay
        within ``triton.max_tiles``. Falls back to the flat ``[numel // split, split]``
        tiling whenever the kept dims cannot be laid out that way.
        """
        sizevars = V.graph.sizevars
        if sizevars.statically_known_equals(numel, split):
            return cls.create_tiling([split], [reduction_numel])

        fallback = cls.create_tiling([numel // split, split], [reduction_numel])

        pointwise_ranges = list(node.get_ranges()[0])
        if not pointwise_ranges or not sizevars.statically_known_equals(
            pointwise_ranges[-1], split
        ):
            return fallback

        kept = [
            rng
            for rng in pointwise_ranges[:-1]
            if not sizevars.statically_known_equals(rng, 1)
        ]
        if not kept:
            return fallback
        # x belongs to the split; the remaining tiles go to the kept dims.
        max_kept_tiles = max(get_max_tiles(default=3) - 1, 1)
        if len(kept) > max_kept_tiles:
            merged = len(kept) - max_kept_tiles + 1
            kept = [sympy_product(kept[:merged]), *kept[merged:]]
        if not sizevars.statically_known_equals(sympy_product(kept) * split, numel):
            return fallback

        return cls.create_tiling([*kept, split], [reduction_numel])

    @classmethod
    def select_tiling_with_memory(
        cls,
        node_schedule,
        numel,
        reduction_numel=sympy.S.One,
        coalesce_analysis: CoalesceVarAnalysis | None = None,
    ) -> _TilingSelection:
        """
        Heuristics to decide how to tile kernels.
        Currently, we tile based on stride-1 dimensions.

        Same selection as get_tiling_and_scores(), additionally reporting the
        coalesced/uncoalesced memory under the selected tiling when known.
        """
        # If this is a reduction, only tile reduction dims.
        is_pointwise = reduction_numel == 1

        # Tiled reductions are gated by a config flag.
        default_tiling = cls.create_tiling([numel], [reduction_numel])

        # Force tiling compatible with matmul dimensions
        # when natively generating matmul without template calls.
        for node in EnableReduction.filter(node_schedule):
            if isinstance(node.node, ir.ComputedBuffer):
                if node.node.get_reduction_type() == "dot":
                    # A[M,K] @ B[K,N]
                    # force tiling to be {'y':M, 'x':N, 'r0_':K}
                    node_ranges = node.get_ranges()
                    range_y_x = node_ranges[0]  # (M,N)
                    range_r = node_ranges[1]  # (K)
                    tiling = cls.create_tiling(range_y_x, range_r)
                    return _TilingSelection(tiling, None, None)

        # The split takes x, which for these kernels is a grid-only axis with no
        # tensor dim (SIMDKernel sets no_x_dim for split_as_grid_reduction). The dims
        # that were not reduced keep their own tiles on y/z, so their index stays
        # affine; flattening them into one axis would force `yindex // K`, which the
        # block_ptr matcher rejects unless K is a power of two. The reduction itself
        # is a single dim, so triton.tile_reductions does not apply.
        grid_split_nodes = (
            EnableReduction.filter(node_schedule)
            if config.triton.split_reductions_as_grid
            else ()
        )
        for node in grid_split_nodes:
            if not isinstance(node.node, ir.ComputedBuffer):
                continue
            split = node.node._grid_split_factor
            if split is None:
                continue
            tiling = cls._grid_split_tiling(node, numel, reduction_numel, split)
            # Fused stage-1 nodes can order their kept dims differently.
            if not cls.tiling_is_compatible(
                node_schedule, numel, reduction_numel, tiling
            ):
                tiling = cls.create_tiling([numel // split, split], [reduction_numel])
            return _TilingSelection(tiling, None, None)

        # # TODO: enable by default
        if (
            torch._inductor.config.triton.coalesce_tiling_analysis
            and coalesce_analysis
            and not config.triton.prefer_nd_tiling
        ):
            return cls.compute_tiling_strategy(
                node_schedule, numel, reduction_numel, coalesce_analysis
            )

        hint_overrides_key = V.graph.sizevars.optimization_hint_overrides_key
        if (not is_pointwise and not config.triton.tile_reductions) or get_max_tiles(
            default=2
        ) <= 1:
            # Emit a perf hint in case we miss an opportunity to tile a reduction.
            if perf_hint_log.level <= logging.WARNING:
                for node in EnableReduction.filter(node_schedule):
                    if not config.triton.tile_reductions and cls.candidate_tilings(
                        node, numel, reduction_numel, hint_overrides_key
                    ):
                        perf_hint_log.info(
                            textwrap.dedent(
                                """
                                Reduction over non-contiguous dims.
                                Consider setting config.triton.tile_reductions to True.
                                """
                            )
                        )
                        break

            return _TilingSelection(default_tiling, None, None)

        seen_names: OrderedSet[str] = OrderedSet()
        candidate_tiles: Counter[CandidateTiling] = collections.Counter()
        for node in EnableReduction.filter(node_schedule):
            for candidate_tiling in cls.candidate_tilings(
                node, numel, reduction_numel, hint_overrides_key
            ):
                if candidate_tiling.name in seen_names:
                    continue
                elif candidate_tiling.name is not None:
                    seen_names.add(candidate_tiling.name)
                candidate_tiles[candidate_tiling] += candidate_tiling.score

        ranked_tilings: list[dict[str, sympy.Expr]] = [
            candidate_tiling.tiling
            for candidate_tiling, score in candidate_tiles.most_common()
        ]

        if get_max_tiles(default=2) >= 3 and is_pointwise:
            # Consider adding a third dimension of tiling, but only
            # when a1 is a multiple of b1; otherwise, you have a lot
            # of stragglers which is annoying to generate code for.
            #
            # NB: More than three max tiles is not enabled by default.

            def convert_tiling_to_3d(
                tiling0: dict[str, sympy.Expr], tiling1: dict[str, sympy.Expr]
            ) -> dict[str, sympy.Expr] | None:
                a0, a1 = tiling0["x"], tiling0.get("y", 1)
                b0, b1 = tiling1["x"], tiling1.get("y", 1)

                sizevars = V.graph.sizevars
                # Hints only orient or decline a candidate combination; they do
                # not assume runtime ordering and need no guards. Static divisibility
                # and get_first_compatible_tiling validate the symbolic iteration-space split.
                hint_diff = sizevars.optimization_hint(a1 - b1)
                if hint_diff == 0:
                    return None
                if hint_diff < 0:
                    (a0, a1), (b0, b1) = (b0, b1), (a0, a1)
                if not sizevars.statically_known_multiple_of(a1, b1):
                    return None

                new_tiling = {
                    "z0_": a0,
                    "y": FloorDiv(a1, b1),
                    "x": b1,
                    "r0_": tiling0["r0_"],
                }

                return new_tiling

            for i in range(1, len(ranked_tilings)):
                new_3d_tiling = convert_tiling_to_3d(
                    ranked_tilings[0], ranked_tilings[i]
                )
                if new_3d_tiling is not None:
                    ranked_tilings = [new_3d_tiling] + ranked_tilings
                    break  # only 1 choice for now

        if len(ranked_tilings) > 1:
            perf_hint_log.info("possibly bad tiling: %s", ranked_tilings)

        # Optionally, prefer tiling into as many dimensions as possible.
        # pyrefly: ignore [unbound-name]
        if config.triton.prefer_nd_tiling:
            ranked_tilings = (
                cls.get_nd_tilings(node_schedule, numel, reduction_numel)
                + ranked_tilings
            )

        if tiling := cls.get_first_compatible_tiling(
            node_schedule, numel, reduction_numel, ranked_tilings
        ):
            return _TilingSelection(tiling, None, None)

        return _TilingSelection(default_tiling, None, None)

    def flush(self):
        pass

    def ready_to_flush(self) -> bool:
        return False

    def generate_kernel_code_from_nodes(
        self,
        nodes,
        benchmark_kernel=False,
        hint_override: int | None = None,
        coalesce_analysis: CoalesceVarAnalysis | None = None,
    ):
        """The code of a kernel for nodes, generated to benchmark it
        (benchmark_kernel) or to print it, not to launch it. hint_override, if set,
        is the hint of every dynamic size."""
        if not any(n.is_template() for n in nodes):
            features = self._kernel_features_from_nodes(nodes, coalesce_analysis)
            if (
                features.coalesce_analysis is None
                and config.triton.coalesce_tiling_analysis
                and features.indexing_node_schedule is features.node_schedule
            ):
                from torch._inductor.tiling_utils import (
                    analyze_memory_coalescing_for_nodes,
                )

                features.coalesce_analysis = analyze_memory_coalescing_for_nodes(nodes)
            node_schedule = features.indexing_node_schedule
            tiling, tiling_scores = self.get_tiling_and_scores(
                features.node_schedule,
                features.numel,
                features.reduction_numel,
                features.coalesce_analysis,
            )
            kernel_kwargs: dict[str, Any] = {}
            if features.indexing_node_schedule is not features.node_schedule:
                kernel_kwargs["override_cooperative_reduction"] = False
            if int32_conditions := self._dual_index_dtype_conditions(features):
                # This kernel is benchmarked, and its time decides which fusions are
                # kept, or its code is printed for debugging; the graph does not launch
                # it. Choosing its index dtype from the sizes would install the guard
                # that a backed size fits in int32, which dual_index_dtype_kernels
                # avoids. Build, without a guard, the version that the benchmark's
                # inputs launch: they are sized by the optimization hints.
                sizevars = V.graph.sizevars
                hints = {
                    symbol: sizevars.optimization_hint_with_override(
                        symbol, hint_override
                    )
                    for condition in int32_conditions
                    for symbol in condition.free_symbols
                }
                fits = all(
                    condition.xreplace(hints) is sympy.true
                    for condition in int32_conditions
                )
                kernel_kwargs["override_index_dtype"] = (
                    torch.int32 if fits else torch.int64
                )
            if hint_override is not None:
                # The benchmark's inputs use it too.
                kernel_kwargs["hint_override"] = hint_override
            self.kernel_type.apply_feature_required_overrides(features, kernel_kwargs)
            apply_grid_split_kernel_kwargs(features, kernel_kwargs)
            kernel = self.kernel_type(
                tiling,
                features=features,
                tiling_scores=tiling_scores,
                **kernel_kwargs,
            )
            self.codegen_node_schedule_with_kernel(node_schedule, kernel)
            # Collect config_patches from operations
            config_patches = self._collect_config_patches(node_schedule)
            config_patches["benchmark_kernel"] = benchmark_kernel
            with (
                config.patch(**config_patches),
                V.set_kernel_handler(kernel),
            ):
                src_code = kernel.codegen_kernel()
        else:
            prologue, template, epilogue = nodes[0].get_prologue_template_epilogue(
                nodes
            )
            with config.patch("benchmark_kernel", benchmark_kernel):
                src_code = self.codegen_template(
                    template,
                    epilogue,
                    prologue,
                    only_gen_src_code=True,
                    hint_override=hint_override,
                )

        # pyrefly: ignore [missing-attribute]
        src_code = src_code.replace(str(Placeholder.KERNEL_NAME), "triton_")
        return src_code

    def define_kernel(self, src_code, node_schedule, kernel):
        raise NotImplementedError


@dataclasses.dataclass(frozen=True)
class _SubSplit:
    """A candidate pointwise or reduction split, and what it coalesces."""

    splits: list[sympy.Expr]
    # Intra-kernel ranking scores, penalized for small blocks.
    split_scores: list[int]
    # Absolute coalesced memory, comparable across kernels.
    coalesced_memory: int


# Use a fixed 16x heuristic for uncoalesced memory traffic.
_UNCOALESCED_MEMORY_COST_WEIGHT = 16


@dataclasses.dataclass(frozen=True)
class MemoryCoalescing:
    """Memory accessed under a tiling, split by whether it coalesces.

    These are absolute memory scores (writes weighted x2, as in
    CoalesceVarAnalysis), so unlike tiling scores they are comparable across
    different kernels - e.g. one fused kernel against two separate ones.
    """

    coalesced: int
    uncoalesced: int

    def weighted_cost(self) -> int:
        """Total cost, weighting uncoalesced traffic as more expensive."""
        return self.coalesced + _UNCOALESCED_MEMORY_COST_WEIGHT * self.uncoalesced


@dataclasses.dataclass(frozen=True)
class _TilingSelection:
    tiling: dict[str, sympy.Expr]
    tiling_scores: dict[str, sympy.Expr] | None
    # None when the tiling was forced or fell back, so memory was never scored.
    memory: MemoryCoalescing | None


@dataclasses.dataclass(frozen=True)
class CandidateTiling:
    tiling: dict[str, sympy.Expr]
    score: int  # higher is better
    name: str | None = None

    @staticmethod
    def is_good_size(s):
        """Somewhat arbitrary heuristic used to boost scores for some sizes"""
        s = V.graph.sizevars.optimization_hint(s, fallback=8192)
        return s >= 32 and (s % 32 == 0)


class CantSplit(Exception):
    def __init__(self, expr, remaining):
        super().__init__()
        self.expr = expr
        self.remaining = remaining

    def __str__(self):
        return f"{self.expr} not divisible by {self.remaining}"
