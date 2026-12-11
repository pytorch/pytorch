# mypy: allow-untyped-defs
import contextlib
import copy
import dataclasses
import functools
import hashlib
import inspect
import itertools
import json
import logging
import math
import operator
import os
import re
import sys
import textwrap
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import as_completed, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from io import StringIO
from pathlib import Path
from types import ModuleType
from typing import Any, cast, NamedTuple, Optional, Self, TYPE_CHECKING
from unittest.mock import patch

import sympy

import torch
import torch._inductor.async_compile
from torch._dynamo.device_interface import get_interface_for_device
from torch._dynamo.testing import rand_strided
from torch._dynamo.utils import (
    counters,
    dynamo_timed,
    get_chromium_event_logger,
    identity,
    preserve_rng_state,
)
from torch._inductor.await_utils import await_sync
from torch._inductor.utils import clear_on_fresh_cache
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
from torch.utils._filelock import FileLock
from torch.utils._ordered_set import OrderedSet

from ..utils._sympy.functions import CeilDiv, FloorDiv, Max, Min, ModularIndexing
from ..utils._sympy.symbol import symbol_is_type, SymT
from . import config, ir
from .autotune_process import (
    AsyncAutotuner,
    PrecompileThreadPool,
    TensorMeta,
    TritonBenchmarkRequest,
    TritonCPUBenchmarkRequest,
    TritonGPUBenchmarkRequest,
    use_pipelined_autotuning,
)
from .codecache import code_hash, PersistentCache, PyCodeCache
from .codegen.common import (
    CSEVariable,
    DeferredLine,
    IndentedBuffer,
    KernelTemplate,
    OpOverrides,
    WorkspaceArg,
    WorkspaceZeroMode,
)
from .codegen.simd import (
    BATCH_AXIS,
    BATCH_COLUMN_AXIS,
    BATCH_MATRIX_AXIS,
    batch_matrix_tiles,
    batch_reduction_partials,
    codegen_reduced_buffer,
    DerivedIterationRangesRoot,
    finished_after_kernel,
    matrix_dependents,
    PARTIAL_REDUCTION_OPS,
    reduction_output_name,
    template_output_matrix,
    template_output_size,
    template_reduction_axis,
)
from .codegen.simd_kernel_features import SIMDKernelFeatures
from .codegen.subgraph import SubgraphChoiceCaller, SubgraphCompileError
from .codegen.triton import (
    texpr,
    TMACompatibilityChecker,
    TritonKernel,
    TritonScheduling,
    TritonSymbols,
)
from .codegen.triton_utils import (
    config_of,
    equal_1_arg_indices,
    signature_to_meta,
    triton_meta_device_props,
)
from .codegen.wrapper import pexpr
from .compile_worker.subproc_pool import SubprocException
from .exc import CUDACompileError
from .fx_utils import count_flops_fx
from .ir import ChoiceCaller, PrimitiveInfoType
from .ops_handler import StoreMode
from .runtime.hints import TritonMeta
from .runtime.tiling import pointwise_prefixes
from .runtime.triton_compat import HAS_WARP_SPEC
from .runtime.triton_heuristics import FixedGrid
from .utils import (
    can_use_tma,
    ceildiv,
    do_bench_using_profiling,
    FakeIndentedBuffer,
    forwarded_cuda_compile_options,
    fp32_matmul_precision_key,
    get_dtype_size,
    get_num_sms,
    is_gpu,
    Placeholder,
    restore_stdout_stderr,
    sympy_dot,
    sympy_index_symbol,
    sympy_product,
    triton_type,
    triton_type_to_torch,
    unique,
    use_aten_gemm_kernels,
)
from .virtualized import V


log = logging.getLogger(__name__)

# correctness checks struggle with fp16/tf32
VERIFY: dict[str, Any] = {}
PRINT_AUTOTUNE = True
DEBUG = False


if TYPE_CHECKING:
    import concurrent

    from torch._inductor.autotune_process import BenchmarkRequest
    from torch._inductor.codegen.simd import IterationRangesEntry, IterationRangesRoot

    from .codegen.common import CSE


class KernelNamespace:
    pass


# these objects are imported from the generated wrapper code
extern_kernels = KernelNamespace()

WORKSPACE_ARG_PLACEHOLDER = "ws_placeholder"


@dataclasses.dataclass
class BenchmarkTensors:
    """Represents a set of inputs and outputs for autotuning with a template"""

    input_tensors: list[torch.Tensor]
    output_tensor: torch.Tensor | None

    def unpack(self):
        return self.input_tensors, self.output_tensor


@dataclasses.dataclass
class AutotuneArgs:
    """During autotuning, we need to pass the same inputs to all choices.
    Note:
        Since we typically have a mix of external choices and triton choices, we create
        two lists of inputs for the same underlying buffers:
        - External inputs (for aten kernels): Include offset for sliced tensors
        - Triton inputs: Use base pointer for sliced tensors, without offset
    """

    triton: BenchmarkTensors
    extern: BenchmarkTensors
    expected: torch.Tensor | None = None

    def get_benchmark_tensors(self, extern=False) -> BenchmarkTensors:
        """Returns the inputs and output tensors for a given choice."""
        bench_tensors = self.extern if extern else self.triton
        return bench_tensors

    @classmethod
    def from_choice_args(
        cls,
        example_inputs: list[torch.Tensor],
        example_inputs_extern: list[torch.Tensor],
        out: torch.Tensor,
        out_extern: torch.Tensor,
        expected: torch.Tensor | None = None,
    ) -> Self:
        """Factory method to create AutotuneInputs from separate inputs/outputs"""
        return cls(
            triton=BenchmarkTensors(example_inputs, out),
            extern=BenchmarkTensors(example_inputs_extern, out_extern),
            expected=expected,
        )

    def verify(self, **kwargs):
        """Verify the correctness of the benchmarking results"""

        torch.testing.assert_close(self.extern.output_tensor, self.expected, **kwargs)


class PartialRender:
    """
    Some parts of a template need to be generated at the end, but
    inserted into the template at the start.  This allows doing a bunch
    of replacements after the initial render.
    """

    HookFn = Callable[[], str]

    def __init__(self, code: str, replacement_hooks: dict[str, HookFn | None]) -> None:
        super().__init__()
        self._code: str = code
        self.replacement_hooks: dict[str, PartialRender.HookFn | None] = (
            replacement_hooks
        )

    @property
    def code(self) -> str:
        """
        The fully rendered code. Will **error** if any hooks have yet to be
        finalized.
        """
        remaining_active_hooks = [
            key for key, fn in self.replacement_hooks.items() if fn is not None
        ]
        if len(remaining_active_hooks) != 0:
            raise AssertionError(
                f"The following hooks have not yet been finalized:\n {remaining_active_hooks=}"
            )
        return self._code

    def _replace_placeholder(self, hook_key: str, result: str) -> str:
        """Replace all occurrences of a placeholder in the code with the hook result.

        During Jinja template rendering, hooks like ``def_kernel()``,
        ``load_input()``, and ``store_output()`` emit placeholder strings
        (e.g. ``<DEF_KERNEL>``, ``<LOAD_INPUT_A>``, ``<STORE_OUTPUT_0>``)
        into the rendered code and register corresponding hook functions in
        ``self.replacement_hooks``.  When ``finalize_hook()`` is called for
        each key, the hook function runs and this method replaces every
        occurrence of the placeholder with the result.

        Three replacement modes based on how each placeholder appears in
        the code:

        **Non-empty result, whole-line placeholder** — indent-propagating
        substitution.
            When the placeholder is the only non-whitespace content on a
            line, the entire line is replaced.  The placeholder line's
            leading whitespace (indent) is prepended to each result line
            that has no leading whitespace of its own; lines that are
            already indented are kept as-is.  This handles both hooks that
            return results at uniform indent 0 (e.g.
            ``ExternalTritonTemplateKernel``) and hooks that use the
            ``strip()`` convention (first line un-indented, subsequent
            lines pre-indented to the target level).

        **Non-empty result, inline placeholder** — direct substitution
        (``str.replace``).
            When the placeholder appears mid-line (e.g.
            ``{{gen_argdefs()}},``), all occurrences on that line are
            replaced with the result verbatim via ``str.replace``.

        **Empty result** — line removal.
            Every line whose only non-whitespace content is the placeholder
            is removed.  This handles cases like:

            - ``<DEF_KERNEL>`` returning ``""`` for
              ``ExternalTritonTemplateKernel`` (Helion), which emits its
              own kernel definition outside the template system.
            - ``<LOAD_INPUT_A>`` returning ``""`` when prologue fusion
              replaces the explicit load with inline computation from a
              fused producer.
            - ``<STORE_OUTPUT_0>`` returning ``""`` for
              ``ExternalTritonTemplateKernel`` outputs that have no
              matching epilogue consumer.
        """
        if hook_key not in self._code:
            return self._code

        # Empty result — remove every line that contains only the placeholder
        if not (result and result.strip()):
            lines = self._code.split("\n")
            return "\n".join(line for line in lines if line.strip() != hook_key)

        # Non-empty result — line-by-line replacement
        lines = self._code.split("\n")
        new_lines = []
        for line in lines:
            if line.strip() == hook_key:
                # Whole-line placeholder: decide how to indent the result.
                indent = line[: len(line) - len(line.lstrip())]
                result_lines = result.strip("\n").split("\n")
                non_empty = [rl for rl in result_lines if rl.strip()]
                all_unindented = bool(non_empty) and all(
                    not rl[0].isspace() for rl in non_empty
                )
                if all_unindented:
                    # Result is at uniform indent 0 (e.g.
                    # ExternalTritonTemplateKernel hooks) — apply the
                    # placeholder indent to every non-empty line.
                    indented = [
                        indent + rl if rl.strip() else rl for rl in result_lines
                    ]
                    new_lines.append("\n".join(indented).rstrip())
                else:
                    # Result has internal indentation (e.g. hooks using the
                    # strip() convention, or <DEF_KERNEL> with function
                    # bodies) — fall back to str.replace which prepends
                    # the placeholder line's whitespace to the first line
                    # only.
                    new_lines.append(line.replace(hook_key, result))
            elif hook_key in line:
                # Inline placeholder: simple substitution
                new_lines.append(line.replace(hook_key, result))
            else:
                new_lines.append(line)
        return "\n".join(new_lines)

    def finalize_hook(self, hook_key: str, strict: bool = True) -> None:
        """
        Finalize a hook by name.

        :param strict: If ``True``, raise an error if the hook wasn't found.

        NOTE: Will **error** if the hook has already been finalized.
        """
        if hook_key not in self.replacement_hooks:
            if strict:
                raise RuntimeError(
                    f"{hook_key} not registered in self.replacement_hooks"
                )
            else:
                return

        hook = self.replacement_hooks[hook_key]
        if hook is None:
            raise AssertionError(f"Hook key {hook_key} can only be called once")
        self._code = self._replace_placeholder(hook_key, hook())

        self.replacement_hooks[hook_key] = None

    def finalize_remaining(self) -> str:
        """
        Finalize the remaining active hooks. This function can be used in cases
        where the caller uses `finalize_hook` rather than `finalize_all`.
        Note: `finalize_all` errors if a hook that has already been finalized
        is attempted to be called again. This function only attempts to
        finalize active hooks.
        """
        for key, fn in self.replacement_hooks.items():
            if fn is not None:
                self.finalize_hook(key)
        return self.code

    def finalize_all(self) -> str:
        """
        Finalize all active hooks.

        NOTE: unlike ``finalize_remaining``, this method will **error** if any
        hook has already been finalized.
        """
        for key in self.replacement_hooks:
            self.finalize_hook(key)
        return self.code


# This is used to store info needed for lowering each subgraph in triton
# templates


@dataclasses.dataclass()
class SubgraphInfo:
    body: IndentedBuffer
    template_mask: str | None = None
    template_out_shape: str | tuple[str] | None = None
    compute: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    indexing_code: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    loads: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    stores: IndentedBuffer = dataclasses.field(default_factory=IndentedBuffer)
    ops_handler: V.WrapperHandler | None = None  # type: ignore[name-defined]
    cse: Optional["CSE[Any, str]"] = None

    # only copied over if not None
    range_trees: list["IterationRangesRoot"] | None = None
    range_tree_nodes: dict[sympy.Symbol, "IterationRangesEntry"] | None = None
    numels: dict[str, sympy.Expr] | None = None

    # Mapping from original range-tree root variable names (e.g. "xindex")
    # to renamed prologue variables (e.g. "_prologue_x_xindex").  Used by
    # prologue hooks to apply text-level renames in a structured way.
    root_var_renames: dict[str, str] = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        self.only_copy_if_non_none_fields = (
            "range_trees",
            "range_tree_nodes",
            "numels",
            "cse",
        )

    def to_dict(self):
        return {
            field.name: getattr(self, field.name) for field in dataclasses.fields(self)
        }


class _StoreOutputCapture(V.WrapperHandler):  # type: ignore[name-defined]
    """Ops handler used while generating code for producers fused into a template.

    Example: addmm(bias * 2.0 - 1.0, a, b) with the bias producer fused. The
    default handler would emit:

        tmp3 = tmp1 * 2.0 - 1.0
        tl.store(buf0 + idx, tmp3)   # write computed bias to memory
        ...
        bias = tl.load(buf0 + idx)   # template reads it back
        out = acc + bias

    This handler instead:
      - skips the tl.store, so buf0 is never written or allocated.
      - records every store in cse.store_cache for loads by later producer nodes.
      - records terminal prefix-input stores in captured_values for the explicit
        handoff to the template epilogue.
    """

    def __init__(self, inner: Any, capture_names: OrderedSet[str]):
        super().__init__(inner)
        self.capture_names = capture_names
        self.captured_values: dict[str, CSEVariable] = {}

    def store(
        self,
        name: str,
        index: sympy.Expr,
        value: CSEVariable,
        mode: StoreMode = None,
    ):
        V.kernel.store_buffer_names.add(name)
        V.kernel.cse.store_cache[name] = value
        if name in self.capture_names:
            self.captured_values[name] = value


class ModificationWrapper(V.WrapperHandler):  # type: ignore[name-defined]
    """Handles placeholder substitutions during subgraph processing."""

    def __init__(
        self,
        kernel,
        subgraph_number: int,
        fixed_inputs: dict[str, Any],
        mask: str | None,
        input_shapes: dict[str, tuple[str, ...]] | None = None,
        input_dtypes: dict[str, torch.dtype | str] | None = None,
    ):
        super().__init__(V.ops)
        self.name = f"PlaceholderSubstitution_{subgraph_number}"
        self.kernel = kernel
        self.fixed_inputs = fixed_inputs
        self.mask = mask
        self.input_shapes = input_shapes or {}
        self.input_dtypes = input_dtypes or {}
        extra_input_shapes = self.input_shapes.keys() - self.fixed_inputs.keys()
        extra_input_dtypes = self.input_dtypes.keys() - self.fixed_inputs.keys()
        if extra_input_shapes:
            raise AssertionError(
                f"input_shapes keys must match fixed inputs: {extra_input_shapes}"
            )
        if extra_input_dtypes:
            raise AssertionError(
                f"input_dtypes keys must match fixed inputs: {extra_input_dtypes}"
            )

    def load(self, name: str, index: sympy.Expr):
        """Handle loading from tensor or fixed input."""
        if name not in self.fixed_inputs:
            self.kernel._record_negative_offset(name, index)
            index_str = self._process_indexing(index)
            var = self._add_kernel_input(name)
            buffer = V.graph.get_buffer(name)
            var_dtype = buffer.dtype
            line = f"tl.load({var} + {index_str})"

            if (
                var_dtype in (torch.float16, torch.bfloat16)
                and config.triton.codegen_upcast_to_fp32
            ):
                line += ".to(tl.float32)"
                var_dtype = torch.float32

            out = self.kernel.cse.generate(
                self.kernel.compute,
                line,
                dtype=var_dtype,
                shape=TritonSymbols.get_block_shape(index),
            )
            return out

        shape = self.input_shapes.get(name, ())
        return self.kernel.cse.generate(
            self.kernel.compute,
            f"({self.fixed_inputs[name]})",
            dtype=self._fixed_input_dtype(name),
            shape=shape,
        )

    def _index_dtype(self) -> torch.dtype:
        return torch.int64 if self.kernel.index_dtype == "tl.int64" else torch.int32

    def _normalize_input_dtype(self, dtype: torch.dtype | str) -> torch.dtype:
        if isinstance(dtype, torch.dtype):
            return dtype
        if dtype == "index":
            return self._index_dtype()
        raise AssertionError(f"Unexpected fixed input dtype: {dtype}")

    def _fixed_input_dtype(self, name: str) -> torch.dtype:
        if name in self.input_dtypes:
            return self._normalize_input_dtype(self.input_dtypes[name])

        value = self.fixed_inputs[name]
        if isinstance(value, CSEVariable) and value.dtype is not None:
            return value.dtype
        if isinstance(value, str):
            cse_value = self.kernel.cse.varname_map.get(value)
            if cse_value is not None and cse_value.dtype is not None:
                return cse_value.dtype
        if isinstance(value, bool):
            return torch.bool
        if isinstance(value, float):
            return torch.float32
        return torch.float32

    def indirect_indexing(self, index_var: str, size, check, wrap_neg=True):
        """Convert index variable to symbolic form."""
        return sympy_index_symbol(str(index_var))

    # pyrefly: ignore [bad-override]
    def store(
        self, name: str, index: sympy.Expr, value: CSEVariable, mode: StoreMode = None
    ) -> str:
        """Currently only supports stores for atomic adds coming from scatter nodes
        This is used by flex_attention's backwards grad for captured buffers, see
        zeros_and_scatter lowering
        """
        if self.mask is None:
            raise AssertionError("Mask is required for inner stores in modifications")
        if mode != "atomic_add":
            raise AssertionError("Only atomic_add is supported for inner stores")

        # Record it on the kernel: these atomics never pass through
        # TritonKernel.store, so nothing else would mark the kernel as using them.
        self.kernel.atomic_add_found = True

        buf_name = self._add_kernel_input(name)
        index_str = self._broadcast_index(index, f"{value}.shape")
        return f"tl.atomic_add({buf_name} + {index_str}, {value}, {self.mask}, sem='relaxed')"

    def _add_kernel_input(self, name: str) -> str:
        return self.kernel.args.input(name)

    def _process_indexing(self, index: sympy.Expr) -> str:
        return self.kernel.kexpr(self.kernel.rename_indexing(index))

    def _broadcast_index(self, index: sympy.Expr, shape: str) -> str:
        index = sympy.sympify(index)
        index_str = self._process_indexing(index)
        index_shape = TritonSymbols.get_block_shape(index)
        if (
            index_shape
            and len(index_shape) == 1
            and all(
                V.graph.sizevars.statically_known_equals(sympy.sympify(d), 1)
                for d in index_shape
            )
        ):
            return f"tl.broadcast_to(tl.reshape({index_str}, []), {shape})"
        if not index_shape and len(index.free_symbols) == 0:
            return f"tl.full({shape}, {index_str}, INDEX_DTYPE)"
        return f"tl.broadcast_to({index_str}, {shape})"


# Function name, followed by args and kwargs.
RecordedEventsType = list[tuple[str, list[Any], dict[str, Any]]]


class _PartialReduction(NamedTuple):
    """A reduction fused into a template epilogue as per-tile partials. Each
    tile along the reduced dim stores size fp32 partials to the workspace at
    byte offset; the wrapper reduces them with the torch op after the kernel
    and writes buffer."""

    node: Any
    buffer: str
    op: str
    offset: int | sympy.Expr
    tiles: int | sympy.Expr
    size: int | sympy.Expr


def _partials_finish(
    ws: str, reduction: _PartialReduction, pexpr: Callable[[sympy.Expr], str]
) -> str:
    """The wrapper expression that reduces reduction's partials in workspace
    tensor ws, printing sizes with pexpr."""
    offset, tiles, size = reduction.offset, reduction.tiles, reduction.size
    end = offset + tiles * size * torch.float32.itemsize
    return (
        f"{ws}[{pexpr(offset)}:{pexpr(end)}].view(torch.float32)"
        f".view({pexpr(tiles)}, {pexpr(size)}).{reduction.op}(dim=0)"
    )


def tma_store_outputs_within_budget(
    outputs: Sequence[tuple[str, int]], budget: int
) -> OrderedSet[str]:
    """Names of the outputs, given as (name, staged bytes), to TMA-store:
    largest first, each while its staging still fits in budget."""
    kept: OrderedSet[str] = OrderedSet()
    for name, nbytes in sorted(outputs, key=lambda o: -o[1]):
        if nbytes <= budget:
            kept.add(name)
            budget -= nbytes
    return kept


# The (batch, row, col) element of a batched template output, for comparing
# loads generated over different index spaces.
_TEMPLATE_ELEMENT = sympy.symbols(
    "element_batch element_row element_col", integer=True, nonnegative=True
)


def row_tile_element(
    index: sympy.Expr, tile_syms: Sequence[sympy.Symbol], rows_per_batch: int
) -> sympy.Expr | None:
    """index, over a row pass's (B * M rows, N cols) tile roots tile_syms, as
    a function of the batched output element, or None if it isn't one."""
    batch, row, col = _TEMPLATE_ELEMENT
    element = index.xreplace(
        {tile_syms[0]: batch * rows_per_batch + row, tile_syms[1]: col}
    )
    return element if element.free_symbols <= OrderedSet(_TEMPLATE_ELEMENT) else None


def same_template_element(
    a: sympy.Expr, b: sympy.Expr, sizes: Sequence[sympy.Expr]
) -> bool:
    """Whether element indices a and b agree on every element of a batched
    output of shape sizes."""
    ranges = dict(zip(_TEMPLATE_ELEMENT, sizes))
    return V.graph.sizevars.simplify_with_ranges(a - b, ranges) == 0


class TritonTemplateKernel(TritonKernel):
    """
    A specialized kernel class for Triton templates that handles code generation
    for templated Triton kernels.

    This class extends TritonKernel to provide additional functionality for
    template-based kernel generation, including support for subgraphs, workspace
    arguments, and prologue/epilogue fusion.
    """

    def __init__(
        self,
        kernel_name,
        input_nodes: tuple[ir.IRNode, ...],
        output_node,
        defines,
        num_stages,
        num_warps,
        grid_fn,
        meta,
        call_sizes,
        num_consumer_groups=0,
        num_buffers_warp_spec=0,
        use_jit=False,
        tma_store=False,
        tma_load_for_template_epilogue=False,
        transpose_discontiguous_tensor_descriptors_override=None,
        prefix_args=0,
        suffix_args=0,
        prefix_inputs_fusion_indices: tuple[int, ...] = (),
        epilogue_fn=identity,
        subgraphs: list[ir.ComputedBuffer] | None = None,
        workspace_arg: WorkspaceArg | None = None,
        prologue_loads_all_named_inputs=False,
        hint_override: int | None = None,
        triton_meta: TritonMeta | None = None,
        always_freeze_layout: bool = False,
        index_dtype_override: str | None = None,
    ) -> None:
        if tma_load_for_template_epilogue and self._single_k_tile_two_ctas(
            input_nodes, prefix_args, meta
        ):
            # autoWS can hang on 2-CTA templates with a single K tile and a
            # TMA-loaded epilogue input.
            tma_load_for_template_epilogue = False
        tma_tiled = tma_store or tma_load_for_template_epilogue
        numel = sympy_product(output_node.get_size())
        if tma_tiled:
            output_rank = len(output_node.get_size())
            supported_ranks = (2, 3) if tma_store else (2,)
            if output_rank not in supported_ranks:
                raise AssertionError(
                    f"TMA template output rank must be in {supported_ranks}, "
                    f"got {output_rank}"
                )
            prefixes = tuple(reversed(pointwise_prefixes(output_rank)))
            tiling = dict(zip(prefixes, output_node.get_size()))
            tiling["r0_"] = sympy.S.One
        else:
            tiling = {
                "x": numel,
                "r0_": sympy.S.One,
            }
        super().__init__(
            tiling,
            features=SIMDKernelFeatures([], numel),
            hint_override=hint_override,
        )
        if tma_tiled:
            # By default `construct_range_trees` will return the range_trees in the order
            # ["z0_", "y", "x", "r0_", "r1_", "r2_"] using runtime.tiling's
            # get_pointwise_prefixes and get_reduction_prefixes filters,
            # and this order defines what the kernel block shape will be. So if the template
            # input / output has requested e.g. ["x", "y"], `construct_range_trees` will still return the
            # trees in the order ["y", "x"]. This would mean that the template would need to transpose
            # the loaded value.
            # The below sorts the range trees according to that required by the caller
            prefix_to_range_tree = {rt.prefix: rt for rt in self.range_trees}
            pw_sorted_range_trees = []
            reduction_idx = None
            for i, prefix in enumerate(tiling):
                rt = prefix_to_range_tree[prefix]

                if rt.is_reduction:
                    reduction_idx = i
                    break
                rt.index = i
                rt.grid_dim = i
                rt.tensor_dim = i
                pw_sorted_range_trees.append(rt)
            self.range_trees = pw_sorted_range_trees + self.range_trees[reduction_idx:]

        self.input_nodes = input_nodes
        self.output_node = output_node
        self.named_input_nodes = {}  # type: ignore[var-annotated]
        self.defines = defines
        self.kernel_name = kernel_name
        self.use_jit = use_jit
        self.tma_store = tma_store
        # With a reduction epilogue, the epilogue outputs that keep their TMA
        # store when tma_store is set; the rest use tl.store. See store.
        self.tma_store_epilogue_outputs: OrderedSet[str] | None = None
        # With a reduction epilogue and tma_load_for_template_epilogue, the
        # full-tile epilogue inputs the row pass TMA-loads. See _tile_tma_load.
        self.tma_load_epilogue_inputs: OrderedSet[str] = OrderedSet()
        # Which of a reduction epilogue's full-tile extra outputs and inputs use
        # TMA: "budget" (those that fit in shared memory), "plain" (none) or
        # "all". See TritonTemplateCaller.with_epilogue_tma_plan.
        self.epilogue_tma_plan = "budget"
        self.tma_load_for_template_epilogue = tma_load_for_template_epilogue
        self.transpose_discontiguous_tensor_descriptors_override = (
            transpose_discontiguous_tensor_descriptors_override
        )
        self.num_stages = num_stages
        self.num_warps = num_warps
        self.num_consumer_groups = num_consumer_groups
        self.num_buffers_warp_spec = num_buffers_warp_spec
        self.grid_fn = grid_fn
        self.meta = meta
        # Input args given a device-side TMA descriptor under HOST_SIDE_TMA.
        self.device_tma_descriptor_args = OrderedSet[str]()
        self.call_sizes = call_sizes
        # for templates with fixed epilogues
        self.prefix_args = prefix_args
        self.suffix_args = suffix_args
        # Prefix input indices that are allowed to use store-output input-producer fusion.
        self.prefix_inputs_fusion_indices = prefix_inputs_fusion_indices
        for index in prefix_inputs_fusion_indices:
            if index < 0 or index >= prefix_args:
                raise AssertionError(
                    f"prefix input fusion index {index} is out of bounds "
                    f"for {prefix_args} prefix inputs"
                )
        # pyrefly: ignore [invalid-type-var]
        self.epilogue_fn = epilogue_fn
        self.render_hooks = {}  # type: ignore[var-annotated]
        self.triton_meta: TritonMeta | None = triton_meta
        self._index_dtype_override = index_dtype_override
        # For Templated Attention this can be a list of ir.Subgraph
        self.subgraphs: list[ir.ComputedBuffer] | None = subgraphs

        # Some templates use extra global memory as a workspace
        self.workspace_arg = workspace_arg
        if workspace_arg is not None:
            self.args.workspace_args.append(workspace_arg)

        # The following attributes (body, template_mask, output_val) are all
        # used for triton kernel codegen.
        # They are swapped onto the TritonTemplateKernel object by
        # `set_subgraph_body`
        self.subgraph_bodies: dict[str, SubgraphInfo] = {}

        # Inputs that are allowed to use producer fusion, separated by codegen destination.
        self.load_input_fusion_allowed_inputs: OrderedSet[str] = OrderedSet()
        self.store_output_fusion_allowed_inputs: OrderedSet[str] = OrderedSet()
        # Track producer-fusion-supported input indices before duplicate
        # arguments are deduplicated.
        self._producer_fusion_allowed_input_indices: OrderedSet[int] = OrderedSet()

        # Inputs whose producers are actually fused, separated by destination.
        self.load_input_fused_inputs: OrderedSet[str] = OrderedSet()
        self.store_output_fused_inputs: OrderedSet[str] = OrderedSet()
        # Producer groups for inputs consumed by store_output().
        self.store_output_input_producer_groups: dict[str, list[Any]] = {}
        # Load-input fused inputs whose producers preserve a zero mask.
        self.prologue_fused_inputs_preserve_zero: OrderedSet[str] = OrderedSet()

        # The following attributes are all used for triton kernel codegen.
        # They are swapped onto the TritonTemplateKernel object by
        # `set_subgraph_body`
        # NB: the names here must match the fields in SubgraphInfo
        self.body: IndentedBuffer = FakeIndentedBuffer()
        self.compute: IndentedBuffer = FakeIndentedBuffer()
        self.indexing_code: IndentedBuffer = FakeIndentedBuffer()
        self.loads: IndentedBuffer = FakeIndentedBuffer()
        self.stores: IndentedBuffer = FakeIndentedBuffer()
        self.template_mask: str | None = None
        self.template_out_shape: str | tuple[str] | None = None
        self.ops_handler: V.WrapperHandler | None = None  # type: ignore[name-defined]
        self.root_var_renames: dict[str, str] = {}
        # Per store_output subgraph: scalar (row, col) tile origin, (rows, cols,
        # subtiles) tile shape from block indexing, and the subtile loop index,
        # used to codegen reduction epilogues over the tile.
        self.output_tiles: dict[
            int, tuple[list[sympy.Symbol], tuple[int, int, int], str | None]
        ] = {}
        # Per store_output subgraph of a batched output: the template's batch
        # loop (partial slot, last-tile condition) and value shape, and the
        # per-dim index symbols of the stored value. See
        # codegen_batch_reduction_epilogue.
        self.batch_loops: dict[int, tuple[tuple[str, str], tuple[str, ...]]] = {}
        self.output_index_symbols: dict[int, list[sympy.Symbol]] = {}
        # Loads of the current subgraph's epilogue nodes over the template's
        # own indices: buffer -> [(output element index, value)].
        self._template_loads: dict[str, list[tuple[sympy.Expr, CSEVariable]]] = {}
        # Lines emitted before the template's persistent loop.
        self.epilogue_loop_init_lines = IndentedBuffer()
        # Reductions fused into the epilogue as per-tile partials, which the
        # wrapper reduces after the kernel.
        self.partial_reductions: list[_PartialReduction] = []
        # In a row reduction pass over a whole tile, with tma_store set: the
        # tile's index symbols, origin and shape, and for a batched (B, M, N)
        # output its rows per batch M, so full-tile outputs keep their TMA
        # store. See _tile_tma_store.
        self._tile_tma_store_ctx: (
            tuple[list[sympy.Symbol], list[sympy.Expr], tuple[int, int], int | None]
            | None
        ) = None
        # In a row reduction pass with tma_load_epilogue_inputs: the tile's
        # index symbols, origin in the [B * M, N] view of the output, origin
        # within a batch (None unless batched), rows per batch and tile shape.
        # Unlike stores, loads also cover batched and partial tiles, as rows a
        # tile doesn't own are masked out. See _tile_tma_load.
        self._tile_tma_load_ctx: (
            tuple[
                list[sympy.Symbol],
                tuple[sympy.Expr, sympy.Expr],
                tuple[sympy.Expr, sympy.Expr] | None,
                int | None,
                tuple[int, int],
            ]
            | None
        ) = None
        # Epilogue nodes codegen'd after the kernel call instead of fused into it.
        self._unfused_epilogues: list[Any] = []

        # When caching is enabled, the generated code is not dependent on the input nodes names, or
        # symbolic sizes names.
        # However, some of the variables returned by generate_and_load that are computed during the
        # triton template expansions (code generation) are dependent on those.
        # In order to cache the code generation and avoid redoing it for similar inputs that varies only by
        # input names or symbol names, we do a record and replay method.
        # During template expansions we record all function calls that change input_dependent_preserved_state
        # and replay them on a cache hit to regenerate them.
        self.cached_replay_events: RecordedEventsType | None = None

        # Update each time an input is marked frozen, used to replay the freezing of inputs on a cache hit.
        self.frozen_layouts_cnt = 0

        # When prologue_loads_all_named_inputs is true, load_input_fusion_allowed_inputs
        # is populated during def_kernel by adding all named inputs.
        self.prologue_loads_all_named_inputs = prologue_loads_all_named_inputs

        # When always_freeze_layout is True, get_stride_and_maybe_freeze_layout will
        # always freeze the layout immediately, bypassing layout constraints.
        # This is used by FlexAttention templates which require frozen layouts.
        self.always_freeze_layout = always_freeze_layout

        # Extra functions to be exposed during partial template rendering.
        self.extra_template_env_fns: list[Callable[..., Any]] = []

        # Tracking for intermediate variables
        self.tmp_var_ctr = itertools.count()

    @property
    def index_dtype(self) -> str:
        if self._index_dtype_override is not None:
            return self._index_dtype_override
        return super().index_dtype

    def _gen_tmp_var(self) -> str:
        return f"_tmp_var{next(self.tmp_var_ctr)}"

    def _finalize_fusion_allowed_inputs(self) -> None:
        # Remove a producer-fusible buffer if it also appears at an unsupported
        # template input position.
        unsupported_names = OrderedSet(
            input_node.get_name()
            for index, input_node in enumerate(self.input_nodes)
            if index not in self._producer_fusion_allowed_input_indices
        )
        self.load_input_fusion_allowed_inputs -= unsupported_names
        self.store_output_fusion_allowed_inputs -= unsupported_names

    def _is_input_fused(self, input_name: str) -> bool:
        return (
            input_name in self.load_input_fused_inputs
            or input_name in self.store_output_fused_inputs
        )

    def _is_input_arg_omitted(self, input_name: str) -> bool:
        return input_name in V.graph.removed_buffers or self._is_input_fused(input_name)

    def input_dependent_preserved_state(self) -> str:
        # Not adding self.args.output_buffers on purpose. But we do not need to reproduce it on a cache hit.
        # (never accessed).
        return repr(
            [
                self.args.input_buffers,
                self.args.sizevars,
                self.args.workspace_args,
                self.load_input_fusion_allowed_inputs,
                self.store_output_fusion_allowed_inputs,
                # Record occurrence-only changes for generated-code cache replay.
                self._producer_fusion_allowed_input_indices,
                self.frozen_layouts_cnt,
            ]
        )

    def record_input_dependent_tracked_event(self) -> Callable[..., Any]:
        def decorator(fn) -> Callable[..., Any]:
            def wrapper(*args, **kwargs) -> Any:
                pre_state = self.input_dependent_preserved_state()
                result = fn(*args, **kwargs)
                post_state = self.input_dependent_preserved_state()
                if pre_state != post_state:
                    if self.cached_replay_events is None:
                        raise AssertionError("cached_replay_events must not be None")
                    self.cached_replay_events.append((fn.__name__, [*args], {**kwargs}))
                return result

            return wrapper

        return decorator

    def replay_cached_events(self, events: RecordedEventsType) -> None:
        for f, args, kwargs in events:
            getattr(self, f)(*args, **kwargs)
        self._finalize_fusion_allowed_inputs()

    @contextlib.contextmanager
    def set_subgraph_body(self, body_name: str):
        if not all(
            hasattr(self, field.name) for field in dataclasses.fields(SubgraphInfo)
        ):
            raise AssertionError("missing expected SubgraphInfo fields on self")
        old_state = {
            key.name: getattr(self, key.name)
            for key in dataclasses.fields(SubgraphInfo)
        }

        if body_name not in self.subgraph_bodies:
            raise AssertionError(body_name)

        subgraph = self.subgraph_bodies[body_name]
        for key, value in subgraph.to_dict().items():
            if value is None and key in subgraph.only_copy_if_non_none_fields:
                continue
            setattr(self, key, value)

        context = (
            contextlib.nullcontext
            if not self.ops_handler
            # pyrefly: ignore [not-callable]
            else lambda: V.set_ops_handler(self.ops_handler(V.get_ops_handler()))
        )
        with context():  # type: ignore[operator]
            yield
        self.subgraph_bodies[body_name] = SubgraphInfo(
            **{
                key.name: getattr(self, key.name)
                for key in dataclasses.fields(SubgraphInfo)
            }
        )
        for key, value in old_state.items():
            setattr(self, key, value)

    @contextlib.contextmanager
    def create_subgraph_body(self, body_name: str, clear_cse: bool = False):
        if body_name in self.subgraph_bodies:
            raise AssertionError(f"subgraph body {body_name} already exists")
        self.subgraph_bodies[body_name] = SubgraphInfo(
            IndentedBuffer(), None, None, cse=self.cse.clone() if clear_cse else None
        )
        with self.set_subgraph_body(body_name):
            yield

    def _make_independent_subgraph(self, subgraph_name, numel, **extra_fields):
        """Create a subgraph with fresh independent range trees.

        Used by external template backends for epilogue/prologue hooks
        that need their own range tree state.
        """
        groups = {"x": V.graph.sizevars.simplify(numel), "r0_": sympy.S.One}
        self.subgraph_bodies[subgraph_name] = SubgraphInfo(
            body=IndentedBuffer(),
            cse=self.cse.clone(),
            range_trees=self.construct_range_trees(
                pid_cache=None,
                inside_reduction=False,
                is_reduction=False,
                numels=groups,
                no_x_dim=False,
            ),
            range_tree_nodes={},
            numels=groups,
            **extra_fields,
        )

    def _setup_contiguous_index_state(
        self,
        indices: list[str],
        index_symbols: list[sympy.Symbol],
        lengths: list[sympy.Expr],
        mask: str | None,
        xindex_name: str = "xindex",
    ) -> sympy.Expr:
        """Set up range trees, contiguous index, mask, and template indices.

        Common boilerplate shared by store_output, _setup_epilogue_hook,
        and load_input.  Returns the contiguous index expression.
        """
        for name, range_tree_entry in zip(
            indices, self.range_trees[0].construct_entries(lengths)
        ):
            range_tree_entry.set_name(name)
        contiguous_index = sympy_dot(
            ir.FlexibleLayout.contiguous_strides(lengths), index_symbols
        )
        contiguous_index = self.rename_indexing(contiguous_index)
        self.body.writeline(f"{xindex_name} = " + texpr(contiguous_index))
        xindex_entry = self.range_trees[0].lookup(sympy.S.One, sympy_product(lengths))
        old_symbol = xindex_entry.symbol()
        xindex_entry.set_name(xindex_name)
        # Re-key only range_tree_nodes: get_block_shape resolves the renamed symbol
        # via this dict. Unlike the TMA re-key, var_list/var_ranges are left alone --
        # in the single-dim case old_symbol is the construct_entries-renamed name,
        # not the auto symbol var_list holds, so a var_list.index() re-key would raise;
        # the stale entries only cost codegen quality, not correctness.
        if self.range_tree_nodes.get(old_symbol) is xindex_entry:
            del self.range_tree_nodes[old_symbol]
        self.range_tree_nodes[xindex_entry.symbol()] = xindex_entry
        self.template_mask = mask
        self.template_indices = indices
        return contiguous_index

    def _make_codegen_hook(
        self, subgraph_name: str, indent_width: int = 0
    ) -> Callable[[], str]:
        """Create a hook closure that codegen's a subgraph body."""

        def hook():
            with self.set_subgraph_body(subgraph_name):
                self.codegen_body()
                self.cse.invalidate(OrderedSet())
                result = self.body.getvalue()
                if indent_width:
                    result = textwrap.indent(
                        textwrap.dedent(result), " " * indent_width
                    )
                return result.strip()

        return hook

    def need_numel_args(self):
        return False

    def estimate_kernel_num_bytes(self):
        """
        Estimate the total number of bytes this kernel takes.
        For in/out nodes, sizes are counted twice: once for reading and
        once for writing.
        """
        ninplace_args = len(unique(self.args.inplace_buffers.values()))
        num_bytes = []
        for i, inp in enumerate(itertools.chain(self.input_nodes, (self.output_node,))):
            size = V.graph.sizevars.optimization_hints(inp.get_size(), fallback=0)
            numel = functools.reduce(operator.mul, size, 1)
            dtype_size = get_dtype_size(inp.get_dtype())
            num_bytes.append(numel * dtype_size * (1 + int(i < ninplace_args)))
        return sum(num_bytes)

    def estimate_flops(self) -> int:
        for node in self.input_nodes:
            for fx_node in node._current_origins:
                f = count_flops_fx(fx_node)
                if f is not None:
                    if isinstance(f, torch.SymInt):
                        f = f.node.expr
                    return V.graph.sizevars.optimization_hint(f, fallback=0)
        return 0

    def body_fixed_blocks(self, sig_arg_names: OrderedSet[str]) -> dict[str, int]:
        fixed_blocks: dict[str, int] = {}
        # prologue_cache maps a block name to the size expression that emitted its
        # constexpr line; it also caches var -> descriptor name, which won't evaluate.
        numeric_meta = {
            k: v
            for k, v in self.meta.items()
            if isinstance(v, int) and not isinstance(v, bool)
        }
        for block_name, block_size in self.prologue_cache.items():
            if block_name in sig_arg_names:
                continue
            try:
                val = sympy.sympify(block_size).subs(numeric_meta)
            except (sympy.SympifyError, TypeError, SyntaxError):
                continue
            if val.is_Integer:
                fixed_blocks[block_name] = int(val)
        return fixed_blocks

    def jit_lines(self):
        """Render decorators and metadata for the generated Triton template."""
        if self.use_jit:
            return "@triton.jit"

        argdefs, _, signature, _ = self.args.python_argdefs()
        triton_meta: TritonMeta = {
            "signature": signature_to_meta(
                signature,
                size_dtype=self.index_dtype,
                argdefs=argdefs,
                is_template=True,
            ),
            "device": triton_meta_device_props(self.output_node.get_device()),
            "constants": {},
        }
        # Rendered from a deferred hook, so the body -- including any subgraph
        # modifications that emit atomics and the accesses that record negative
        # offsets -- already exists at this point.
        triton_meta["configs"] = [
            config_of(signature, pointer_range_override=self.pointer_range_override())
        ]
        for arg_num in equal_1_arg_indices(signature):  # type: ignore[index]
            triton_meta["constants"][signature[arg_num].name] = 1  # type: ignore[index,union-attr]
        matrix_instr_nonkdim = self.meta.get("matrix_instr_nonkdim", None)
        waves_per_eu = self.meta.get("waves_per_eu", None)
        kpack = self.meta.get("kpack", None)
        if matrix_instr_nonkdim is not None:
            triton_meta["matrix_instr_nonkdim"] = matrix_instr_nonkdim
        if waves_per_eu is not None:
            triton_meta["waves_per_eu"] = waves_per_eu
        if kpack is not None:
            triton_meta["kpack"] = kpack

        # Forwarded CUDA options (ctas_per_cga, tlx) carry dynamic string keys
        # outside the TritonMeta schema.
        triton_meta_extra = cast(dict[str, Any], triton_meta)
        for k in forwarded_cuda_compile_options():
            if v := self.meta.get(k, None):
                triton_meta_extra[k] = v

        if self.triton_meta is None:
            self.triton_meta = triton_meta
        else:
            self.triton_meta.update(triton_meta)
        if not config.emulate_precision_casts:
            self.triton_meta.setdefault("enable_fp_fusion", True)

        inductor_meta = {
            "kernel_name": str(Placeholder.DESCRIPTIVE_NAME),
            **self.inductor_meta_common(),
            **FixedGrid.setup_grid_as_args(),
        }
        resolved_host_tma: dict[str, Any] = {}
        if self.host_tma_descriptor_args:
            # This meta is repr'd into the generated module, so epilogue-registered
            # TensorDescriptorOptions must be resolved to plain dims first.
            resolved_host_tma = self.resolved_host_tma_descriptor_args()
            inductor_meta["host_tma_descriptor_args"] = resolved_host_tma
        if config.profile_bandwidth or config.benchmark_kernel:
            num_gb = self.estimate_kernel_num_bytes() / 1e9
            inductor_meta["kernel_num_gb"] = num_gb
        if config.benchmark_kernel:
            flops = self.estimate_flops()
            inductor_meta["kernel_flop"] = flops

        inductor_meta["config_args"] = self.meta

        template_args = f"""
            num_stages={self.num_stages},
            num_warps={self.num_warps},
            triton_meta={self.triton_meta!r},
            inductor_meta={inductor_meta!r},
        """

        if HAS_WARP_SPEC:
            template_args += f"""
            num_consumer_groups={self.num_consumer_groups},
            num_buffers_warp_spec={self.num_buffers_warp_spec},
        """

        # Forwarded CUDA options (ctas_per_cga, tlx) carry dynamic string keys
        # outside the TritonMeta schema.
        triton_meta_extra = cast(dict[str, Any], self.triton_meta)
        for k in forwarded_cuda_compile_options():
            if v := self.meta.get(k, None):
                template_args += f"""
                    {k}={v},
                """
                triton_meta_extra[k] = v

        # The signature below still shows these as pointers; _precompile_config
        # rewrites them per config, so spell out what it will produce.
        signature = self.triton_meta["signature"]
        upgrades = [
            f"#   {name} -> tensordesc<{signature[name][1:]}{desc['block_shape']}>"
            for name, desc in resolved_host_tma.items()
            if isinstance(signature.get(name), str) and signature[name].startswith("*")
        ]
        host_tma_note = ""
        if upgrades:
            body = "\n            ".join(upgrades)
            host_tma_note = f"# host-side TMA, rewritten at precompile:\n            {body}\n\n            "

        return f"""
            {host_tma_note}@triton_heuristics.template(
                {template_args}
            )
            @triton.jit
        """

    def gen_argdefs(self):
        def hook():
            # python_argdefs() cannot be run until after the rest of the template lazily adds more args
            arg_defs, *_ = self.args.python_argdefs()
            return f"{', '.join(x.full_name() for x in arg_defs)}"

        return self._register_hook("<ARGDEFS>", hook, allow_overwriting=True)

    def gen_defines(self):
        return self.defines

    def override_meta(self, **overrides: Any) -> None:
        """Render this kernel with some config values replaced, e.g. a CLC
        config with its static tile schedule. The grid and the constexpr
        defines both follow the new values."""
        self.meta = {**self.meta, **overrides}
        # Rewrite only the overridden lines; the defines also hold values that
        # aren't in meta (e.g. INDEX_DTYPE).
        lines = self.defines.splitlines()
        names = [line.split(":", 1)[0].strip() for line in lines]
        missing = OrderedSet(overrides) - OrderedSet(names)
        if missing:
            raise AssertionError(f"no constexpr define for {sorted(missing)}")
        self.defines = "".join(
            f"{name} : tl.constexpr = {overrides[name]}\n"
            if name in overrides
            else f"{line}\n"
            for name, line in zip(names, lines)
        )

    def def_kernel(self, *argnames):
        """
        Hook called from template code to generate function def and
        needed args.
        """
        if not all(isinstance(x, str) for x in argnames):
            raise AssertionError("all argnames must be str")
        renames = IndentedBuffer(initial_indent=1)

        named_args = self.input_nodes[
            self.prefix_args : len(self.input_nodes) - self.suffix_args
        ]

        if len(argnames) != len(named_args):
            raise AssertionError(
                (
                    len(argnames),
                    len(named_args),
                    self.prefix_args,
                    len(self.input_nodes),
                )
            )

        for input_index in self.prefix_inputs_fusion_indices:
            input_name = self.input_nodes[input_index].get_name()
            self.store_output_fusion_allowed_inputs.add(input_name)
            self._producer_fusion_allowed_input_indices.add(input_index)

        for input_node in self.input_nodes[: self.prefix_args]:
            if self._is_input_arg_omitted(input_node.get_name()):
                continue
            # get args in correct order
            self.args.input(input_node.get_name())

        for name, input_node in zip(argnames, named_args):
            arg_name = f"arg_{name}"
            self.named_input_nodes[name] = input_node
            if self._is_input_arg_omitted(input_node.get_name()):
                continue

            self.args.input_buffers[input_node.get_name()] = arg_name

        # The args may be duplicated, so renaming must be after args are de-duplicated.
        for named_index, name in enumerate(argnames, start=self.prefix_args):
            input_node = self.named_input_nodes[name]
            if self.prologue_loads_all_named_inputs:
                self.load_input_fusion_allowed_inputs.add(input_node.get_name())
                self._producer_fusion_allowed_input_indices.add(named_index)
            if self._is_input_arg_omitted(input_node.get_name()):
                continue

            arg_name = self.args.input_buffers[input_node.get_name()]
            offset = input_node.get_layout().offset
            if not self._has_storage_offset(input_node):
                renames.writeline(f"{name} = {arg_name}")
            else:
                self._record_negative_offset(input_node.get_name(), offset)
                offset_expr = texpr(self.rename_indexing(offset))
                renames.writeline(f"{name} = {arg_name} + {offset_expr}")

        for input_node in self.input_nodes[len(self.input_nodes) - self.suffix_args :]:
            # get args in correct order
            if self._is_input_arg_omitted(input_node.get_name()):
                continue

            self.args.input(input_node.get_name())

        def hook():
            # python_argdefs() cannot be run until after the rest of the template lazily adds more args
            arg_defs, *_ = self.args.python_argdefs()
            code = IndentedBuffer()
            code.splice(self.gen_common_triton_imports())
            code.splice(self.jit_lines())
            code.writeline(
                f"def {self.kernel_name}({', '.join(x.full_name() for x in arg_defs)}):"
            )
            with code.indent():
                code.splice(self.defines)
                code.splice(renames.getvalue())
                self.codegen_prologue(code)
            return code.getvalue()

        return self._register_hook("<DEF_KERNEL>", hook)

    def size(self, name: str | None, index: int):
        """
        Hook called from template code to get the size of an arg.
        Will add needed args to pass it in if it is dynamic.
        Automatically wraps with tl.full([], ..., dtype=INDEX_DTYPE) when
        int64 indexing is needed to prevent overflow in size arithmetic.
        """
        if not isinstance(index, int):
            raise AssertionError(f"expected index to be int, got {type(index)}")
        if name is None:
            val = self.output_node.get_size()[index]
        else:
            if not isinstance(name, str):
                raise AssertionError(f"expected name to be str, got {type(name)}")
            val = self.named_input_nodes[name].get_size()[index]
        result = texpr(self.rename_indexing(val))
        if self.index_dtype == "tl.int64":
            return f"tl.full([], {result}, dtype=INDEX_DTYPE)"
        return result

    def stride(self, name, index=None):
        """
        Hook called from template code to get the stride of an arg.
        Will add needed args to pass it in if it is dynamic.
        """
        if name is None:
            val = self.output_node.get_stride()
        else:
            if not isinstance(name, str):
                raise AssertionError(f"expected name to be str, got {type(name)}")
            val = self.get_stride_and_maybe_freeze_layout(self.named_input_nodes[name])

        if isinstance(index, int):
            return texpr(self.rename_indexing(val[index]))
        return ", ".join([texpr(self.rename_indexing(i)) for i in val])

    def tma_descriptor(
        self,
        desc_name: str,
        input_name: str | None,
        block_shape: list[int],
        dim_order: list[int] | None = None,
    ) -> str:
        """
        Hook called from template code to declare a TMA descriptor.

        When HOST_SIDE_TMA is True and the launcher can evaluate the input's
        sizes and strides (integers, or dynamic sizes it reads at launch):
        registers the input's pointer arg in host_tma_descriptor_args so the
        launcher replaces it with a TensorDescriptor. Emits an alias so the
        template can use desc_name.

        Otherwise (HOST_SIDE_TMA False, or a dim the launcher cannot evaluate):
        emits device-side descriptor creation using tl.make_tensor_descriptor().

        dim_order: permutation of dimensions for TMA layout. e.g. [1, 0]
            transposes a 2D tensor so the contiguous dim is last. If None,
            uses natural order [0, 1, ...].
        """
        if input_name is not None:
            node = self.named_input_nodes[input_name]
        else:
            node = self.output_node

        size = node.get_size()
        ndim = len(size)
        if dim_order is None:
            dim_order = list(range(ndim))

        host_side = self.meta.get("HOST_SIDE_TMA", False)
        arg_name = (
            self.args.input_buffers.get(node.get_name(), input_name)
            if input_name is not None
            else None
        )
        launch_args: OrderedSet[str] | None = None
        dims: list[sympy.Expr] = []
        if host_side and arg_name is not None:
            # Read dims off the IR node rather than via self.size()/self.stride():
            # those wrap the result in tl.full(...) under int64 indexing, which is
            # kernel-side syntax the host launcher cannot resolve.
            node_stride = self.get_stride_and_maybe_freeze_layout(node)
            dims = [
                sympy.sympify(dim)
                for dim in [size[d] for d in dim_order]
                + [node_stride[d] for d in dim_order]
            ]
            launch_args = self._host_tma_launch_args(dims)
            # def_kernel offsets the input's pointer in the kernel (A = arg_A + offset),
            # but a host descriptor's base is data_ptr(), which already includes it.
            if self._has_storage_offset(node):
                launch_args = None
            # def_kernel merges operands that view one buffer into a single arg,
            # and the launcher would hand that arg to all of them as one
            # TensorDescriptor. Views with dynamic dims have differing shapes, so
            # a shared arg keeps launch-time dims out and falls back, as do dims
            # the launcher cannot evaluate; once one view falls back, all do.
            shared = (
                sum(
                    self.args.input_buffers.get(n.get_name(), name) == arg_name
                    for name, n in self.named_input_nodes.items()
                )
                > 1
            )
            if launch_args and shared:
                launch_args = None
            device_args = self.device_tma_descriptor_args
            if arg_name in device_args or launch_args is None:
                if arg_name in self.host_tma_descriptor_args:
                    raise NotImplementedError(
                        f"host-side TMA cannot share arg {arg_name} with a "
                        "device-side descriptor for a dynamic view"
                    )
                device_args.add(arg_name)
                host_side = False
        if host_side:
            if arg_name is None:
                raise NotImplementedError(
                    "host-side TMA descriptors for template outputs are not supported"
                )
            if launch_args is None:
                raise AssertionError("host-side descriptor without resolved dims")
            rendered = [self._host_tma_dim(self.rename_indexing(d)) for d in dims]
            desc: dict[str, Any] = {
                "block_shape": [int(b) for b in block_shape],
                "shape": rendered[: len(dim_order)],
                "strides": rendered[len(dim_order) :],
            }
            if launch_args:
                # The kernel's size args these dims read; the launcher evaluates
                # the rendered expressions over them at each launch.
                desc["launch_args"] = sorted(launch_args)
                if V.graph.cpp_wrapper:
                    from .codegen.cpp_utils import cexpr

                    # Python's // floors where C++'s / truncates, so the C++
                    # wrapper takes its own rendering rather than the launcher's.
                    cpp_rendered = [
                        int(d)
                        if d.is_number
                        else cexpr(self.rename_indexing(d), simplify=False)
                        for d in map(V.graph.sizevars.simplify, dims)
                    ]
                    desc["cpp_shape"] = cpp_rendered[: len(dim_order)]
                    desc["cpp_strides"] = cpp_rendered[len(dim_order) :]
            prev = self.host_tma_descriptor_args.get(arg_name)
            if prev is not None and prev != desc:
                # def_kernel dedupes operands that alias one buffer into a single
                # kernel arg, but one tensordesc<> arg cannot describe both views.
                raise NotImplementedError(
                    f"host-side TMA cannot share arg {arg_name} between two "
                    "descriptors with different shape/strides"
                )
            self.host_tma_descriptor_args[arg_name] = desc
            return f"{desc_name} = {input_name}"

        return self._device_tma_descriptor(
            desc_name, input_name, block_shape, dim_order
        )

    def _host_tma_launch_args(self, dims: list[sympy.Expr]) -> OrderedSet[str] | None:
        """Kernel size args a host-side descriptor's dims read at launch, or None
        if a dim cannot be evaluated by the launcher.

        A dim can be read at launch when it is an integer expression whose free
        symbols are all graph sizes (dynamic shapes), which become the kernel's
        size args (ks0), built only from operations that pexpr prints as plain
        Python (see _host_tma_plain_dim). The C++ wrapper's kernel call wrapper
        takes those size args as parameters and builds the descriptor from them
        (cpp_wrapper_gpu._host_tma_cpp_dim), but only for kernels autotuned at
        compile time.
        """
        launch_args: OrderedSet[str] = OrderedSet()
        for dim in dims:
            dim = V.graph.sizevars.simplify(dim)
            if not dim.free_symbols:
                continue
            if not dim.is_integer or not self._host_tma_plain_dim(dim):
                return None
            if V.graph.cpp_wrapper and config.triton.autotune_at_compile_time is False:
                return None
            if not all(
                symbol_is_type(sym, (SymT.SIZE, SymT.PRECOMPUTED_SIZE))
                for sym in dim.free_symbols
            ):
                return None
            launch_args.update(
                str(self.rename_indexing(sym)) for sym in dim.free_symbols
            )
        return launch_args

    @staticmethod
    def _has_storage_offset(node: ir.IRNode) -> bool:
        return not V.graph.sizevars.statically_known_equals(node.get_layout().offset, 0)

    @staticmethod
    def _host_tma_plain_dim(dim: sympy.Expr) -> bool:
        """Whether pexpr renders dim with only integers, names, + * // and
        builtin max/min. Others print as math.floor(...), torch.sym_float(...)
        and so on, which the launchers do not bind."""
        if dim.is_Integer or dim.is_Symbol:
            return True
        if isinstance(dim, (sympy.Add, sympy.Mul, FloorDiv, Max, Min)):
            return all(
                TritonTemplateKernel._host_tma_plain_dim(arg) for arg in dim.args
            )
        return False

    @staticmethod
    def _host_tma_dim(dim: sympy.Expr) -> int | str:
        """A host-side descriptor dim: an int, or launcher (Python) source."""
        return int(dim) if dim.is_number else pexpr(dim)

    def _device_tma_descriptor(
        self,
        desc_name: str,
        input_name: str | None,
        block_shape: list[int],
        dim_order: list[int],
    ) -> str:
        base_name = input_name if input_name is not None else "output"
        stride_exprs = ", ".join(self.stride(input_name, d) for d in dim_order)
        size_exprs = ", ".join(self.size(input_name, d) for d in dim_order)
        block_str = ", ".join(str(b) for b in block_shape)
        return f"{desc_name} = tl.make_tensor_descriptor(base={base_name}, shape=[{size_exprs}], strides=[{stride_exprs}], block_shape=[{block_str}])"

    def _get_subgraph(self, subgraph_number: int):
        if not isinstance(subgraph_number, int):
            raise AssertionError(
                f"expected subgraph_number to be int, got {type(subgraph_number)}"
            )
        if not isinstance(self.subgraphs, list):
            raise AssertionError(
                f"expected self.subgraphs to be list, got {type(self.subgraphs)}"
            )
        if subgraph_number >= len(self.subgraphs):
            raise AssertionError(
                f"Invalid subgraph number provided to create_modification, {subgraph_number} must be < {len(self.subgraphs)}"
            )
        if self.body.getvalue() != "":
            raise AssertionError("Body should be clear before adding a modification")
        return self.subgraphs[subgraph_number]

    def _handle_scatter_graph(self, scatter_graph):
        """Handle processing for a single scatter graph.

        Args:
            scatter_graph: The scatter graph to process
        """
        if not isinstance(scatter_graph, ir.ComputedBuffer):
            raise AssertionError(
                f"scatter_graph must be an instance of ComputeBuffer but got {type(scatter_graph)}"
            )

        def contiguous_strides(x):
            # We always create a fresh contiguous grad for scattering into
            return sum(
                x_i * stride for x_i, stride in zip(x, scatter_graph.get_stride())
            )

        return scatter_graph.data.store_output(  # type: ignore[attr-defined]
            scatter_graph.name, contiguous_strides, []
        )

    def modification(
        self,
        subgraph_number: int,
        output_name: str | None,
        mask: str | None = None,
        input_shapes: dict[str, tuple[str, ...]] | None = None,
        input_dtypes: dict[str, torch.dtype | str] | None = None,
        **fixed_inputs,
    ) -> str:
        """This creates a modification function for a subgraph.
        To use this inside a template, the first argument should specify which subgraph to codegen for

        Args:
            subgraph_number (int): The index of the subgraph in self.subgraphs
            output_name (Optional[str]): The name of the output variable to store the result in
            mask (Optional[str]): An optional mask to use for the store operation. If provided, this mask
                will be applied to the store.
            input_shapes (Optional[dict[str, tuple[str, ...]]]): Optional mapping of input names to their
                block shapes. Used for proper shape propagation during codegen.
            input_dtypes (Optional[dict[str, torch.dtype | str]]): Optional dtype
                mapping. The string "index" resolves to the template index dtype.
        """
        num = 0
        out = None
        scatters = []
        while f"mod_{subgraph_number}_{num}" in self.subgraph_bodies:
            num += 1
        with self.create_subgraph_body(f"mod_{subgraph_number}_{num}"):
            subgraph = self._get_subgraph(subgraph_number)
            modification_handler = ModificationWrapper(
                self,
                subgraph_number,
                fixed_inputs,
                mask,
                input_shapes,
                input_dtypes,
            )
            with V.set_ops_handler(modification_handler):
                if not isinstance(subgraph, (ir.ComputedBuffer, list)):
                    raise AssertionError(
                        f"Expected the subgraph to be a ComputedBuffer or a List[ComputedBuffer], got {type(subgraph)}"
                    )
                # Handle scatter stores
                if isinstance(subgraph, list):
                    for scatter_graph in subgraph:
                        scatters.append(self._handle_scatter_graph(scatter_graph))
                elif isinstance(subgraph.data, ir.InputBuffer):
                    out = subgraph.data.make_loader()(())
                else:
                    out = subgraph.data.inner_fn(())

            self.codegen_body()
            if output_name is not None:
                if not isinstance(output_name, str):
                    raise AssertionError(
                        f"expected output_name to be str, got {type(output_name)}"
                    )
                if out is None:
                    raise AssertionError("out must not be None")
                self.body.writeline(f"{output_name} = {out.value}")
            else:
                if out is not None:
                    raise AssertionError("out must be None when output_name is None")
                for scatter in scatters:
                    self.body.writeline(str(scatter))

            body_val = self.body.getvalue()
            self.cse.invalidate(OrderedSet())
            return body_val

    def load_input(
        self,
        input_name: str,
        output_name: str,
        indices: list[Any] | tuple[Any],
        mask: str | None = None,
        other: float | int | None = 0.0,
        indent_width: int = 4,
        index_shape: tuple[str] | None = None,
    ):
        """Loads an input and applies any necessary preprocessing or masking.

        Args:
            input_name (str): The name of the input to load.
            indices (Union[List, Tuple]): The index for each dimension of the input.
            val (str): The name of the variable to store the loaded value.
            mask (Optional[str]): An optional mask to use for the load operation.
            other (Optional[Union[float, int]]): The value to use for masked elements. Default is 0.0.
            indent_width (int): The number of spaces to use for indentation.
        """

        input_node = self.named_input_nodes[input_name]
        if not self.prologue_loads_all_named_inputs:
            self.load_input_fusion_allowed_inputs.add(input_node.get_name())
            named_input_index = self.prefix_args + list(self.named_input_nodes).index(
                input_name
            )
            self._producer_fusion_allowed_input_indices.add(named_input_index)

        tilings = (sympy_product(input_node.get_size()), sympy.Integer(1))
        groups = {
            "x": tilings[0],
            "r0_": tilings[1],
        }

        range_trees = self.construct_range_trees(
            pid_cache=None,
            inside_reduction=False,
            is_reduction=False,
            numels=groups,
            no_x_dim=False,
        )
        load_code = None

        with self.create_subgraph_body(f"<LOAD_INPUT_{input_name}>"):
            if not isinstance(indices, (list, tuple)):
                raise AssertionError(
                    f"expected indices to be list or tuple, got {type(indices)}"
                )
            if not isinstance(output_name, str):
                raise AssertionError(
                    f"expected output_name to be str, got {type(output_name)}"
                )
            if not isinstance(mask, (str, type(None))):
                raise AssertionError(
                    f"expected mask to be str or None, got {type(mask)}"
                )
            self.range_trees = range_trees
            self.numels = {k: V.graph.sizevars.simplify(v) for k, v in groups.items()}
            indices = list(map(OpOverrides.paren, indices))
            index_symbols = [sympy.Symbol(x, integer=True) for x in indices]

            lengths = [V.graph.sizevars.simplify(s) for s in input_node.get_size()]
            if len(indices) != len(lengths):
                raise AssertionError(
                    f"expected len(indices) == len(lengths), got {len(indices)} and {len(lengths)}"
                )

            # MM templates use out-of-bounds wrapping (e.g. `rm % M`) so no mask
            # is needed on the load.  Pass "None" when mask is unset to override
            # the mask that would otherwise be inherited.
            contiguous_index = self._setup_contiguous_index_state(
                indices,
                index_symbols,
                lengths,
                mask=mask if mask is not None else "None",
            )
            self.template_out_shape = index_shape if index_shape else "xindex"
            self.cse.invalidate(OrderedSet())

            template_mask = self.template_mask

            class StoreOutputSubstitution(V.WrapperHandler):  # type: ignore[name-defined]
                name = "StoreOutputSubstitution"

                def store(
                    self,
                    name: str,
                    index: sympy.Expr,
                    value: "CSEVariable",
                    mode: "StoreMode" = None,
                ):
                    V.kernel.store_buffer_names.add(name)
                    V.kernel.cse.store_cache[name] = value
                    if name in V.kernel.load_input_fused_inputs:
                        # We load masked out values with 0, then apply a prologue.
                        # The masked out values may not necessarily be 0 any more
                        # so we need to reapply the mask.
                        value_dtype = value.dtype
                        value_str = str(value)
                        if template_mask != "None" and (
                            name not in V.kernel.prologue_fused_inputs_preserve_zero
                            or other != 0
                        ):
                            value_str = (
                                f"tl.where({template_mask}, {value_str}, {other})"
                            )

                        if value_dtype != V.graph.get_buffer(name).dtype:
                            value_str = f"{value_str}.to({triton_type(V.graph.get_buffer(name).dtype)})"

                        # TODO: we should have intermediary var shapes
                        V.kernel.compute.writeline(
                            f"{output_name} = {value_str}.broadcast_to(xindex.shape)"
                        )

            # pyrefly: ignore [bad-assignment]
            self.ops_handler = StoreOutputSubstitution

            input_node = self.named_input_nodes[input_name]
            if isinstance(input_node.layout, ir.FlexibleLayout):
                # This will set a layout constraint on the template
                self.get_stride_and_maybe_freeze_layout(input_node)
                with patch.object(ir.FlexibleLayout, "allow_indexing", True):
                    output_index = input_node.make_indexer()(index_symbols)
            else:
                output_index = input_node.make_indexer()(index_symbols)

            # in def_kernel above we define the inputs with the storage offset adjusted
            # creating the load in input_node.make_indexer() will also adjust by storage offset
            # so subtract here to not double increment
            if self._has_storage_offset(input_node):
                output_index = output_index - self.rename_indexing(
                    input_node.get_layout().offset
                )

            output_index = self.rename_indexing(output_index)

            if output_index == contiguous_index:
                output_index_str = "xindex"
            else:
                out_indexing = self.indexing(
                    output_index,
                    copy_shape=self.template_out_shape,
                    override_mask=self.template_mask,
                )
                from .codegen.triton import IndexingOptions

                if not isinstance(out_indexing, IndexingOptions):
                    raise AssertionError(
                        f"expected out_indexing to be IndexingOptions, got {type(out_indexing)}"
                    )
                output_index_str = (
                    f"({out_indexing.index_str}).broadcast_to(xindex.shape)"
                )

            # Generate load code
            load_code = f"{output_name} = tl.load({input_name} + ({output_index_str})"

            if mask:
                load_code += f", mask={mask}, other={other})"
            else:
                load_code += ")"

        hook_key = f"<LOAD_INPUT_{input_name}>"

        def hook():
            with self.set_subgraph_body(hook_key):
                self.cse.invalidate(OrderedSet())
                self.codegen_body()
                self.cse.invalidate(OrderedSet())
                if input_node.get_name() not in self.load_input_fused_inputs:
                    if load_code is None:
                        raise AssertionError("load_code must not be None")
                    self.body.writeline(load_code)

                result = self.body.getvalue()
                if indent_width:
                    result = textwrap.indent(result, " " * indent_width)
                return result.strip()

        return self._register_hook(hook_key, hook)

    def _generate_index_from_tma_index(
        self,
        output_name: str,
        offset_name: str,
        tma_index: sympy.Symbol,
        block_size: str,
        dim: int,
        num_dims: int,
        block_name: str | None = None,
    ) -> list[str]:
        """
        Generate the logic to compute the regular tl.load index from the provided
        tma index. This is used to ensure variables can support fusions.

        Args:
            output_name (str): The output variable name.
            offset_name (str): The name used for the intermediate offset.
            tma_index (sympy.Symbol): The symbol used for the original TMA index.
            block_size (str): The block size of the index.
            dim (int): Which dimension to project the index in.
            num_dims (int): The total number of dimensions in the output.
            block_name (Optional[str]): The name of the block variable. If not passed
                in then we aren't reusing standard symbol names.

        Returns:
            list[str]: The lines used to generate the index.

        """
        if block_name:
            # Generate the expected names for the structure:
            # XBLOCK/YBLOCK and xoffset/yoffset. We append XBLOCK/YBLOCK
            # to the top of the kernel so we can safely extract the tensor
            # descriptor construction to the top of the kernel.
            if block_name in self.prologue_cache:
                if self.prologue_cache[block_name] != block_size:
                    raise AssertionError(
                        f"Constant {block_name} must be used for all stores"
                    )
            else:
                self.prologue_cache[block_name] = block_size
                self.prologue.writeline(f"{block_name}: tl.constexpr = {block_size}")
        else:
            block_name = block_size
        line0 = f"{offset_name} = {texpr(tma_index)}"
        expr = f"({offset_name} + tl.arange(0, {block_name}))"
        prefix_none = "".join(["None, "] * dim)
        suffix_none = ", ".join(["None"] * (num_dims - (dim + 1)))
        line1 = f"{output_name} = {expr}[{prefix_none}:, {suffix_none}]"
        return [line0, line1]

    def _generated_mask_for_tma(
        self,
        index_name: str,
        shape_val: str,
        output_name: str,
    ) -> str:
        """
        Generate the mask logic to feed to fusions for mask. The expectation
        is that if we have X/Y there will be a variable named xmask and ymask.

        Args:
            index_name (str): The index used in the mask. Should be one of
                xindex or yindex.
            shape_val (str): The expression for the upper bound shape.
            output_name (str): The expression used for the output.

        Returns:
            str: The mask generation line.
        """
        return f"{output_name} = {index_name} < {shape_val}"

    def _config_supports_reduction_epilogue(self) -> bool:
        """Whether this config may host a reduction epilogue."""
        return not (
            # Automatic warp specialization's data partitioning is untested
            # with reduction epilogues.
            self.meta.get("DATA_PARTITION_FACTOR", 1) > 1
            # 2CTA is supported by the bmm template (the only one that sets
            # LOGICAL_N): the phantom row tile a cluster adds stores no result
            # or partial. The persistent TMA mm template hangs with one.
            or (self.meta.get("TWO_CTAS", False) and "LOGICAL_N" not in self.meta)
            # The bmm template's rank-2 output path; untested.
            or self.meta.get("FLATTEN_OUTPUT", False)
        )

    def store_output(
        self,
        indices: list[Any] | tuple[Any],
        val: str,
        mask: str | None = None,
        indent_width: int = 4,
        val_shape: tuple[str] | None = None,
        block_indexing: bool = False,
        subtile_loop: tuple[str, str] | None = None,
        tile_origin: tuple[str, ...] | None = None,
        batch_loop: tuple[str, str] | None = None,
    ):
        """Generates store-output input producers fusion, applies output epilogue fusions,
        and stores the final output unless it has been optimized away.

        Args:
            indices (Union[List, Tuple]): The index for each dimension of the output. The dot product of
                these indices and output strides must match `val`.
            val (str): The value to store.
            mask (Optional[str]): An optional mask to use for the store operation. If provided, this mask
                will be applied to the store.
            indent_width (int): The number of spaces to use for indentation. This is used when the call to
                store_output is indented in the kernel definition.
            block_indexing (bool): Are the input indices presented as offsets for creating the block (e.g.
                inputs to TMA) or are they tensors that should be passed in directly.
            subtile_loop (Optional[Tuple[str, str]]): (index, count) of an enclosing unrolled
                `tl.static_range` loop in which this call stores subtile `index` of `count`
                subtiles that split the output tile's columns.
            tile_origin (Optional[Tuple[str, ...]]): Scalar offsets of the output tile, one per
                output dim, so reduction epilogues can fuse over the tile. For a batched output,
                (batch, row, col): the tile is one batch's rows and columns.
            batch_loop (Optional[Tuple[str, str]]): For a batched output whose persistent loop
                gives each program the same (row, col) tile of a series of batches, the
                program's partial-sum slot and the condition that this is its last tile, so
                reductions over the batch dim can accumulate across the loop.
        """
        subgraph_idx = next(self.store_output_ctr)
        subgraph_name = self._get_store_output_subgraph_name(subgraph_idx)
        with self.create_subgraph_body(subgraph_name, clear_cse=True):
            if not isinstance(indices, (list, tuple)):
                raise AssertionError(
                    f"expected indices to be list or tuple, got {type(indices)}"
                )
            if not isinstance(val, str):
                raise AssertionError(f"expected val to be str, got {type(val)}")
            if not isinstance(mask, (str, type(None))):
                raise AssertionError(
                    f"expected mask to be str or None, got {type(mask)}"
                )
            if not isinstance(val_shape, (tuple, type(None))):
                raise AssertionError(
                    f"expected val_shape to be tuple or None, got {type(val_shape)}"
                )
            if not isinstance(block_indexing, bool):
                raise AssertionError(
                    f"expected block_indexing to be bool, got {type(block_indexing)}"
                )
            if self.template_mask is not None:
                raise AssertionError("template_mask must be None")
            indices = list(map(OpOverrides.paren, indices))
            index_symbols = [sympy.Symbol(x, integer=True) for x in indices]
            lengths = [
                V.graph.sizevars.simplify(s) for s in self.output_node.get_size()
            ]
            if len(indices) != len(lengths):
                raise AssertionError(
                    f"expected len(indices) == len(lengths), got {len(indices)} and {len(lengths)}"
                )

            output_layout = self.output_node.get_layout()
            self.template_out = val
            if val_shape and (tile_origin or (block_indexing and len(val_shape) == 2)):
                meta = {
                    sympy.Symbol(k): v
                    for k, v in self.meta.items()
                    if isinstance(v, int)
                }
                subtile_index, subtiles = subtile_loop or (None, "1")
                tile = [
                    sympy.sympify(s).subs(meta) for s in (*val_shape[-2:], subtiles)
                ]
                if (
                    all(isinstance(t, sympy.Integer) for t in tile)
                    and self._config_supports_reduction_epilogue()
                ):
                    origin = index_symbols
                    if tile_origin:
                        if len(tile_origin) != len(lengths):
                            raise AssertionError(
                                "tile_origin needs one offset per output dimension"
                            )
                        origin = [
                            sympy.Symbol(f"({x})", integer=True) for x in tile_origin
                        ]
                    self.output_tiles[subgraph_idx] = (
                        origin,
                        (int(tile[0]), int(tile[1]), int(tile[2])),
                        subtile_index,
                    )
                    if batch_loop:
                        self.batch_loops[subgraph_idx] = (batch_loop, val_shape)
            if block_indexing:
                if not val_shape:
                    raise AssertionError(
                        "Blocking indexing requires passing in val_shape"
                    )
                # Same ranks the constructor allows for TMA tiling: 3D only
                # for TMA stores, so the pointer path stays 2D.
                supported_ranks = (2, 3) if self.tma_store else (2,)
                if len(lengths) not in supported_ranks:
                    raise AssertionError(
                        f"Blocking indexing supports output ranks {supported_ranks}, "
                        f"got {len(lengths)}"
                    )
                if len(val_shape) != len(lengths):
                    raise AssertionError(
                        "Blocking indexing requires one value dimension per output "
                        f"dimension, got {len(val_shape)} and {len(lengths)}"
                    )
                if mask:
                    raise AssertionError("Mask is not supported with blocking indexing")
                intermediate_lines: list[str] = []
                epilogue_index_symbols: list[sympy.Symbol] = []
                if self.tma_store or self.tma_load_for_template_epilogue:
                    val_shape_copy = list(val_shape)
                    for i, range_tree in enumerate(self.range_trees[:-1]):
                        name = range_tree.name
                        symbol = range_tree.symbol()
                        epilogue_index_symbols.append(symbol)
                        lookup_output = range_tree.lookup(sympy.S.One, lengths[i])
                        old_symbol = lookup_output.symbol()
                        lookup_output.set_name(name)
                        # Update var_list and var_range
                        range_tree.var_list[range_tree.var_list.index(old_symbol)] = (
                            symbol
                        )
                        range_val = range_tree.var_ranges[old_symbol]
                        del range_tree.var_ranges[old_symbol]
                        range_tree.var_ranges[symbol] = range_val
                        # Keep block-shape inference metadata in sync with the
                        # renamed epilogue range symbols used below.
                        if self.range_tree_nodes.get(old_symbol) is lookup_output:
                            del self.range_tree_nodes[old_symbol]
                        self.range_tree_nodes[symbol] = lookup_output
                        intermediate_lines.extend(
                            self._generate_index_from_tma_index(
                                name,
                                name.replace("index", "offset"),
                                index_symbols[i],
                                val_shape[i],
                                i,
                                len(val_shape),
                                block_name=f"{range_tree.prefix.upper()}BLOCK",
                            )
                        )
                        # Generate the xmask and ymask
                        intermediate_lines.append(
                            self._generated_mask_for_tma(
                                name,
                                self.size(None, i),
                                name.replace("index", "mask"),
                            )
                        )
                        # Update the val_shape information to use consistent naming
                        # after the remapping.

                        val_shape_copy[i] = f"{range_tree.prefix.upper()}BLOCK"
                    # pyrefly: ignore [bad-assignment]
                    val_shape = tuple(val_shape_copy)
                else:
                    mask_vars: list[str] = []
                    for i, (index, shape) in enumerate(zip(index_symbols, val_shape)):
                        index_name = self._gen_tmp_var()
                        offset_name = self._gen_tmp_var()
                        intermediate_lines.extend(
                            self._generate_index_from_tma_index(
                                index_name,
                                offset_name,
                                index,
                                shape,
                                i,
                                len(index_symbols),
                            )
                        )
                        epilogue_index_symbols.append(
                            sympy.Symbol(index_name, integer=True)
                        )
                        mask_name = self._gen_tmp_var()
                        intermediate_lines.append(
                            self._generated_mask_for_tma(
                                index_name,
                                self.size(None, i),
                                mask_name,
                            )
                        )
                        mask_vars.append(mask_name)
                    final_mask_var = self._gen_tmp_var()
                    final_mask_rhs = " & ".join(
                        f"{mask_name}" for mask_name in mask_vars
                    )
                    intermediate_lines.append(f"{final_mask_var} = {final_mask_rhs}")
                    self.template_mask = final_mask_var
                index_symbols = epilogue_index_symbols
                contiguous_index = sympy_dot(output_layout.stride, index_symbols)
                if not (self.tma_store or self.tma_load_for_template_epilogue):
                    # Convert to just use xindex.
                    contiguous_index = self.rename_indexing(contiguous_index)
                    intermediate_lines.append(f"xindex = {texpr(contiguous_index)}")
                    self.range_trees[0].lookup(
                        sympy.S.One, sympy_product(lengths)
                    ).set_name("xindex")
                index_symbols = epilogue_index_symbols
                output_index = contiguous_index
                # Write out the intermediate lines
                for line in intermediate_lines:
                    self.body.writeline(line)
            else:
                if self.tma_store:
                    raise AssertionError("TMA store requires block indexing")
                contiguous_index = self._setup_contiguous_index_state(
                    indices, index_symbols, lengths, mask
                )
                output_index = self.output_node.get_layout().make_indexer()(
                    index_symbols
                )
                output_index = self.rename_indexing(output_index)
                if output_index == contiguous_index:
                    output_index = sympy.Symbol("xindex", integer=True)
            # Batch reduction epilogues index a batched output's tiles by these.
            if subgraph_idx in self.output_tiles and len(index_symbols) == 3:
                self.output_index_symbols[subgraph_idx] = index_symbols

            self.template_out_shape = val_shape if val_shape else val
            acc_dtype = (
                triton_type_to_torch(self.meta["ACC_TYPE"])
                if "ACC_TYPE" in self.meta
                else torch.float32
            )
            output_dtype = self.output_node.get_dtype()

            # Generate fused prefix-input producers and capture their values for
            # the template epilogue. The store cache connects nodes within a group.
            capture_names = OrderedSet(self.store_output_input_producer_groups)
            store_output_capture = _StoreOutputCapture(
                V.get_ops_handler(), capture_names
            )
            for input_index in self.prefix_inputs_fusion_indices:
                input_node = self.input_nodes[input_index]
                input_name = input_node.get_name()
                fused_producer_group = self.store_output_input_producer_groups.get(
                    input_name
                )
                if not fused_producer_group:
                    continue

                # Preserve standalone pointwise numerics by upcasting low-precision
                # arithmetic unless every producer is safe without upcasts.
                # Load-input prologue fusion uses the same policy below.
                can_codegen_without_upcast = all(
                    node.can_codegen_without_upcasts() for node in fused_producer_group
                )
                with (
                    config.patch(
                        "triton.codegen_upcast_to_fp32",
                        not can_codegen_without_upcast,
                    ),
                    V.set_ops_handler(store_output_capture),
                ):
                    for producer_node in fused_producer_group:
                        producer_node.codegen(
                            self.split_and_set_ranges(producer_node.get_ranges())
                        )

                if input_name not in store_output_capture.captured_values:
                    raise AssertionError(
                        f"failed to capture store-output input producer for {input_name}"
                    )

            epilogue_args = [
                V.kernel.cse.namedvar(val, dtype=acc_dtype, shape=val_shape)
            ]
            epilogue_nodes_by_subgraph = getattr(
                self, "_epilogue_nodes_by_subgraph", None
            )
            has_epilogue_fusion = bool(
                epilogue_nodes_by_subgraph[subgraph_idx]
                if epilogue_nodes_by_subgraph is not None
                else False
            )
            for input_node in itertools.chain(
                self.input_nodes[: self.prefix_args],
                self.input_nodes[len(self.input_nodes) - self.suffix_args :],
            ):
                input_node.freeze_layout()
                input_name = input_node.get_name()
                if input_name in self.store_output_input_producer_groups:
                    input_value = store_output_capture.captured_values[input_name]
                else:
                    input_value = input_node.make_loader()(index_symbols)
                # For captured values, this only updates CSE use-count bookkeeping.
                epilogue_arg = V.kernel.cse.generate(
                    self.compute,
                    input_value,
                    dtype=acc_dtype,
                    shape=input_node.get_size(),
                )
                epilogue_args.append(epilogue_arg)
                # We update frozen_layouts_cnt in order to replay this function on a cache hit.
                self.frozen_layouts_cnt += 1

            # Apply the template's manual epilogue (e.g., bias add for addmm)
            epilogue_result = self.epilogue_fn(*epilogue_args)

            # When acc_dtype differs from output_dtype and there are fused
            # epilogue ops, emulate unfused numerics by truncating AFTER the
            # manual epilogue (so bias add happens in full precision)
            if acc_dtype != output_dtype and has_epilogue_fusion:
                epilogue_result = V.ops.to_dtype(
                    epilogue_result,
                    output_dtype,
                    src_dtype=acc_dtype,
                    use_compute_types=False,
                )
                epilogue_result = V.ops.to_dtype(
                    epilogue_result, acc_dtype, src_dtype=output_dtype
                )

            V.ops.store(
                self.output_node.get_name(),
                output_index,
                epilogue_result,
                mode="tma" if self.tma_store else None,
            )
            self.codegen_body()

        return self._register_hook(
            subgraph_name, self._make_codegen_hook(subgraph_name, indent_width)
        )

    def epilogue_loop_init(self, indent_width: int = 4) -> str:
        """Placeholder for lines the epilogue needs before the template's
        persistent loop, e.g. the accumulators of batch reductions."""

        def hook() -> str:
            return textwrap.indent(
                self.epilogue_loop_init_lines.getvalue(), " " * indent_width
            ).strip()

        return self._register_hook("<EPILOGUE_LOOP_INIT>", hook)

    def _register_hook(
        self,
        hook_name: str,
        hook_fn: PartialRender.HookFn,
        *,
        allow_overwriting: bool = False,
    ) -> str:
        """
        Register a hook function with a name.

        ``hook_name`` should match the string that will be replaced via
        ``hook_fn``, and should not already be in use for a hook.

        If ``allow_overwriting`` is ``False``, will assert that there isn't
        currently a registered hook of the same name before registering the new
        one.
        """

        if not allow_overwriting:
            if hook_name in self.render_hooks:
                raise AssertionError(
                    f"Tried to register the hook {hook_name} multiple times. If "
                    "desired, pass allow_overwriting=True to _register_hook"
                )
        self.render_hooks[hook_name] = hook_fn
        return hook_name

    def _register_extra_template_env_fns(self, *fns: Callable[..., Any]):
        """
        Register some extra functions to expose when performing the initial
        template render, so that they're in scope to by used by jinja
        expressions.

        These can be used to, for example, implement extra replacement hooks,
        if the given function:

        * Returns the name of their hook, which should also be the string to
          replace via the hook function. The convention is to use the format
          <HOOK_NAME>.
        * Assigns the corresponding entry in ``self.render_hooks`` to a hook
          function.
        """
        self.extra_template_env_fns.extend(fns)

    def render(self, template, kwargs, record_input_dependent_tracked_event=False):
        if record_input_dependent_tracked_event:
            self.cached_replay_events = []

        template_env = {
            fn.__name__: (
                self.record_input_dependent_tracked_event()(fn)
                if record_input_dependent_tracked_event
                else fn
            )
            for fn in [
                self.def_kernel,
                self.size,
                self.stride,
                self.store_output,
                self.epilogue_loop_init,
                self.load_input,
                self.make_load,
                self.modification,
                self.gen_argdefs,
                self.gen_defines,
                self.tma_descriptor,
                *self.extra_template_env_fns,
            ]
        }
        rendered_template = template.render(**template_env, **kwargs)
        self._finalize_fusion_allowed_inputs()
        return PartialRender(rendered_template, self.render_hooks)

    def make_load(self, name, indices, mask):
        """
        Optional helper called from template code to generate the code
        needed to load from a tensor.
        """
        if not isinstance(indices, (list, tuple)):
            raise AssertionError(
                f"expected indices to be list or tuple, got {type(indices)}"
            )
        if not isinstance(name, str):
            raise AssertionError(f"expected name to be str, got {type(name)}")
        if not isinstance(mask, str):
            raise AssertionError(f"expected mask to be str, got {type(mask)}")
        stride = self.get_stride_and_maybe_freeze_layout(self.named_input_nodes[name])
        indices = list(map(OpOverrides.paren, indices))
        if len(indices) != len(stride):
            raise AssertionError(
                f"expected len(indices) == len(stride), got {len(indices)} and {len(stride)}"
            )
        index = " + ".join(
            f"{texpr(self.rename_indexing(s))} * {i}" for s, i in zip(stride, indices)
        )
        return f"tl.load({name} + ({index}), {mask}, other=0.0)"

    def indexing(
        self,
        index: sympy.Expr,
        *,
        dense_indexing=False,
        copy_shape=None,
        override_mask=None,
        block_ptr=False,
        tma_compatibility_checker: TMACompatibilityChecker | None = None,
        mask_constant_index=False,
        allow_reduction_invariant_indexing=False,
    ):
        """
        Override the default indexing to use our custom mask and output shape.
        """
        return super().indexing(
            index,
            dense_indexing=False,
            # We pass template_out as the shape to broadcast the indexing to as
            # the mask might be broadcast to the output shape
            copy_shape=self.template_out_shape,
            override_mask=self.template_mask,
            block_ptr=block_ptr,
            tma_compatibility_checker=tma_compatibility_checker,
            mask_constant_index=mask_constant_index,
            allow_reduction_invariant_indexing=allow_reduction_invariant_indexing,
        )

    def codegen_range_tree(self):
        pass  # ignore default codegen

    def additional_call_args_and_types(self):
        if isinstance(self.grid_fn, SymbolicGridFn):
            grid_args = self.grid_fn.sympy_call(*self.call_sizes, self.meta)
            if len(grid_args) not in (0, 3):
                raise AssertionError("grid_fn should return 3 values")
            return (grid_args, map(type, grid_args))
        elif all(isinstance(x, (int, sympy.Integer)) for x in self.call_sizes):
            grid_args = self.grid_fn(*map(int, self.call_sizes), self.meta)
            if len(grid_args) not in (0, 3):
                raise AssertionError("grid_fn should return 3 values")
            return (grid_args, map(type, grid_args))
        return ((), ())

    def call_kernel(
        self, name: str, node: ir.IRNode | None = None, deallocate_ws: bool = True
    ):
        wrapper = V.graph.wrapper_code
        _, call_args, _, arg_types = self.args.python_argdefs()

        additional_call_args, additional_arg_types = (
            self.additional_call_args_and_types()
        )

        if not additional_call_args:
            if V.graph.cpp_wrapper:
                raise AssertionError("cpp_wrapper requires SymbolicGridFn")
            wrapper.add_import_once(f"import {self.grid_fn.__module__}")
            meta = wrapper.add_meta_once(self.meta)
            fn_name = f"{self.grid_fn.__module__}.{self.grid_fn.__name__}"
            call_args.append(
                f"*{fn_name}({', '.join(map(pexpr, self.call_sizes))}, {meta})"
            )
            arg_types.append(None)

        call_args.extend(additional_call_args)
        arg_types.extend(additional_arg_types)

        if self.workspace_arg is not None:
            wrapper.generate_workspace_allocation(self.workspace_arg)

        # Use FixedGrid which properly handles grid values passed as arguments
        inductor_meta = FixedGrid.setup_grid_as_args() if additional_call_args else None
        if self.asserts_need_real_inputs:
            inductor_meta = {**(inductor_meta or {}), "asserts_need_real_inputs": True}
        wrapper.generate_kernel_call(
            name,
            call_args,
            arg_types=arg_types,
            triton_meta=self.triton_meta,
            inductor_meta=inductor_meta,
            triton=True,
        )
        self._emit_post_kernel_code(wrapper, name)
        if self.workspace_arg is not None:
            wrapper.generate_workspace_deallocation(self.workspace_arg)

    def _emit_post_kernel_code(self, wrapper, kernel_name: str) -> None:
        """Finish reduction partials after the kernel call, before workspace
        dealloc, then generate the epilogue nodes that read them."""
        from .scheduler import FusedSchedulerNode

        if not self.partial_reductions:
            return
        if self.workspace_arg is None:
            raise AssertionError("reduction partials need a workspace")
        ws = self.workspace_arg.outer_name
        pexpr = V.graph.wrapper_code.codegen_python_sizevar
        for reduction in self.partial_reductions:
            codegen_reduced_buffer(
                reduction.buffer, _partials_finish(ws, reduction, pexpr)
            )
        scheduler = V.graph.scheduler
        backend = scheduler.get_backend(self.output_node.get_device())
        # The buffers the template's fused nodes last read are already queued
        # for freeing, and each kernel below frees the queue when it finishes,
        # so hold them until the last one has run.
        to_free = scheduler.buffer_names_to_free
        scheduler.buffer_names_to_free = OrderedSet()
        try:
            # Consecutive nodes over the same ranges run as one kernel.
            groups = itertools.groupby(self._unfused_epilogues, lambda n: n.group)
            for _, group in groups:
                nodes = list(group)
                backend.codegen_node(
                    nodes[0]
                    if len(nodes) == 1
                    else FusedSchedulerNode(scheduler, nodes)
                )
        finally:
            scheduler.buffer_names_to_free |= to_free

    def get_unfused_epilogues(self) -> list[Any]:
        return self._unfused_epilogues

    def codegen_benchmark_post_call(self, result, call_args, signature) -> None:
        # Epilogue benchmarking should pay for the wrapper's finish of the
        # reduction partials, not just the kernel.
        if not self.partial_reductions:
            return
        if self.workspace_arg is None:
            raise AssertionError("reduction partials need a workspace")
        idx = next(
            i
            for i, sig in enumerate(signature)
            if isinstance(sig, WorkspaceArg)
            and sig.outer_name == self.workspace_arg.outer_name
        )

        def hint(expr: sympy.Expr) -> str:
            # Same hints as get_args, so the slices match the workspace.
            return str(
                V.graph.sizevars.optimization_hint_with_override(
                    expr, hint_override=self.hint_override
                )
            )

        for reduction in self.partial_reductions:
            finish = _partials_finish(f"args[{idx}]", reduction, hint)
            # Like the wrapper, cast the fp32 partials to the output dtype.
            if (dtype := V.graph.get_dtype(reduction.buffer)) != torch.float:
                finish += f".to({dtype})"
            result.writeline(finish)

    def kernel_benchmark_extra_args(self) -> list[str]:
        # Grid args are only used for benchmarking, not correctness
        return [
            str(x)
            for x in self.grid_fn(
                *V.graph.sizevars.optimization_hints(self.call_sizes), self.meta
            )
        ]

    def get_stride_and_maybe_freeze_layout(self, node) -> list[int]:
        """
        Get the stride of an input node for template code generation, with deferred
        layout freezing:
        - If the layout is FlexibleLayout, compute speculative strides without freezing
        - Record the expected layout (as FixedLayout) as a constraint for later validation
        - Only freeze at finalization time after validating no conflicts exist

        Scheduler falls back to aten if layout constraint violated. If no aten,
        freeze right away.
        """

        # realizing for safety
        ir.ExternKernel.realize_input(node)
        layout = node.data.layout
        node_name = node.get_name()

        # For ReinterpretView, the view's strides are already determined by its layout.
        # We skip constraint tracking because node.get_name() returns the underlying
        # buffer name, not the view's identity, so constraints would be incorrectly
        # associated with the underlying buffer rather than the view.
        if isinstance(layout, ir.FlexibleLayout) and not isinstance(
            node, ir.ReinterpretView
        ):
            if not use_aten_gemm_kernels() or self.always_freeze_layout:
                # No ExternKernel fallback available, or always_freeze_layout is set
                # (e.g., for FlexAttention templates), freeze immediately
                node.data.freeze_layout()
            else:
                # Compute what strides WOULD be if frozen, without actually freezing
                fixed_layout_copy = layout.get_fixed_layout_without_freezing()
                # Save to graph-level constraints instead of per-kernel
                existing = V.graph.buffer_layout_constraints.get(node_name)
                if existing is not None and existing != fixed_layout_copy:
                    raise AssertionError(
                        f"Layout constraint mismatch for {node_name}: "
                        f"existing {existing} vs new {fixed_layout_copy}"
                    )
                else:
                    V.graph.buffer_layout_constraints[node_name] = fixed_layout_copy

                return list(fixed_layout_copy.stride)
        # Already frozen or not a FlexibleLayout, just return current strides
        return node.get_stride()

    def store(
        self, name: str, index: sympy.Expr, value: CSEVariable, mode: StoreMode = None
    ) -> None:
        if (
            mode is None
            and self.tma_store
            and self.tma_store_epilogue_outputs is not None
            and name != self.output_node.get_name()
            and name not in self.tma_store_epilogue_outputs
        ):
            with patch.object(self, "tma_store", False):
                return super().store(name, index, value, mode)
        if mode is None and self._tile_tma_store(name, index, value):
            return None
        return super().store(name, index, value, mode)

    @staticmethod
    def _single_k_tile_two_ctas(
        input_nodes: Sequence[ir.IRNode], prefix_args: int, meta: dict[str, Any]
    ) -> bool:
        """Whether a 2-CTA template's K may fit in one BLOCK_K tile."""
        block_k = meta.get("BLOCK_K")
        if (
            not meta.get("TWO_CTAS")
            or block_k is None
            or len(input_nodes) <= prefix_args
        ):
            return False
        k = input_nodes[prefix_args].get_size()[-1]
        return not V.graph.sizevars.statically_known_gt(k, block_k)

    def _tile_tma_store(self, name: str, index: sympy.Expr, value: CSEVariable) -> bool:
        """TMA-store a full-tile output of a row reduction pass, e.g. a
        normalized output, whose index is row-major in the tile's symbols. The
        descriptor uses the tile's origin as offsets, so it needs no standard
        block symbols. Returns False to fall back to tl.store."""
        if name not in (self.tma_store_epilogue_outputs or ()):
            return False
        access = self._tile_tma_descriptor(name, index, self.args.output(name))
        ctx = self._tile_tma_store_ctx
        if access is None or ctx is None:
            return False
        desc, offsets, block = access
        rows, cols = ctx[2]
        dtype = V.graph.get_buffer(name).get_dtype()
        tile = f"tl.broadcast_to({value}, [{rows}, {cols}])"
        if len(block) == 3:
            tile = f"tl.reshape({tile}, [{', '.join(map(str, block))}])"
        self.stores.writeline(
            DeferredLine(
                name,
                f"{desc}.store([{offsets}], {tile}.to({triton_type(dtype)}))",
            )
        )
        return True

    def _tile_tma_load(self, name: str, index: sympy.Expr) -> CSEVariable | None:
        """TMA-load a full-tile epilogue input of a row reduction pass, e.g. the
        incoming gradient of a norm backward, as _tile_tma_store writes
        full-tile outputs. Returns None to fall back to tl.load."""
        if name not in self.tma_load_epilogue_inputs:
            return None
        access = self._tile_tma_load_descriptor(name, index, self.args.input(name))
        ctx = self._tile_tma_load_ctx
        if access is None or ctx is None:
            return None
        desc, offsets = access
        line, dtype = f"{desc}.load([{offsets}])", V.graph.get_buffer(name).get_dtype()
        if (
            dtype in (torch.float16, torch.bfloat16)
            and config.triton.codegen_upcast_to_fp32
        ):
            line, dtype = f"{line}.to(tl.float32)", torch.float32
        return self.cse.generate(self.loads, line, dtype=dtype, shape=ctx[4])

    def _tile_tma_load_descriptor(
        self, name: str, index: sympy.Expr, var: str
    ) -> tuple[str, str] | None:
        """The rank-2 tensor descriptor of input name (kernel arg var) over the
        row pass's tile, and its offsets. An input the size of the output is
        read as its [B * M, N] view at the tile's flat origin: rows past a
        batch's M read the next batch's, or TMA's zeros past the end, which the
        row pass masks out. A row-major [M, N] input broadcast over the batches
        is read at the tile's origin within its batch. None if index is
        neither."""
        ctx = self._tile_tma_load_ctx
        if ctx is None:
            return None
        (x, r), flat, within, rows_per_batch, (rows, cols) = ctx
        layout = V.graph.get_buffer(name).get_layout()
        tile_index = index.xreplace(
            {s: e.expr for s, e in self.range_tree_nodes.items()}
        )
        shape = [sympy_product(layout.size[:-1]), layout.size[-1]]
        strides = [layout.stride[-2], layout.stride[-1]]
        # A [B, M, N] input indexed by batch and row within it, e.g.
        # 12288 * (x // 96) + 128 * ModularIndexing(x, 1, 96), is row-major in x.
        flat_index = sympy.expand(
            tile_index.replace(
                lambda e: isinstance(e, ModularIndexing) and e.args[1] == 1,
                lambda e: e.args[0] - e.args[2] * FloorDiv(e.args[0], e.args[2]),
            )
        )
        if flat_index == sympy.expand(strides[0] * x + r):
            origin = flat
        elif (
            within is not None
            and len(layout.size) == 2
            and V.graph.sizevars.statically_known_equals(layout.size[0], rows_per_batch)
            and tile_index == strides[0] * ModularIndexing(x, 1, rows_per_batch) + r
        ):
            origin = within
        else:
            return None
        if not all(self._tma_dim_fits_int32(name, size) for size in shape):
            return None
        offsets = ", ".join(
            texpr(o) if self.index_dtype == "tl.int32" else f"({texpr(o)}).to(tl.int32)"
            for o in origin
        )
        # Keyed apart from a template descriptor of the same arg, e.g. rank 3.
        key = f"{var}:tile"
        desc = self.prologue_cache.get(key)
        if desc is None:
            desc = f"tma_descriptor{next(self.block_ptr_id)}"
            self.prologue.writeline(
                DeferredLine(
                    name,
                    f"{desc} = tl.make_tensor_descriptor({var}, "
                    f"shape={self.index_to_str(shape)}, strides={strides}, "
                    f"block_shape=[{rows}, {cols}])",
                )
            )
            self.prologue_cache[key] = desc
        self._device_tma_buffers.add(name)
        return desc, offsets

    def _tile_tma_descriptor(
        self, name: str, index: sympy.Expr, var: str
    ) -> tuple[str, str, list[int]] | None:
        """The tensor descriptor of buffer name (kernel arg var) over the row
        pass's tile, the tile's origin as its offsets, and its block shape, if
        index is row-major in the tile's symbols; else None. A batched tile's
        origin is (batch, row, col), so its descriptor is rank 3: see below."""
        ctx = self._tile_tma_store_ctx
        if ctx is None:
            return None
        (x, r), origin, (rows, cols), rows_per_batch = ctx
        layout = V.graph.get_buffer(name).get_layout()
        tile_index = index.xreplace(
            {s: e.expr for s, e in self.range_tree_nodes.items()}
        )
        # The descriptor sees the buffer as [M, N], also when it's a row-major
        # view such as [B, S, N].
        shape = [sympy_product(layout.size[:-1]), layout.size[-1]]
        strides = [layout.stride[-2], layout.stride[-1]]
        if tile_index != strides[0] * x + r or not all(
            self._tma_dim_fits_int32(name, size) for size in shape
        ):
            return None
        block, key = [rows, cols], var
        if len(origin) == 3:
            # A batched tile is one batch's rows, which may end past the
            # batch's M. View the buffer as [B, M, N] with a (1, rows, cols)
            # block, so TMA clips those rows at the batch boundary instead of
            # writing the next batch's.
            if rows_per_batch is None:
                raise AssertionError("a batched tile origin needs rows_per_batch")
            sizevars = V.graph.sizevars
            if not sizevars.statically_known_equals(
                sympy.Mod(shape[0], rows_per_batch), 0
            ):
                return None
            shape = [
                sizevars.simplify(FloorDiv(shape[0], rows_per_batch)),
                rows_per_batch,
                shape[1],
            ]
            strides = [rows_per_batch * strides[0], *strides]
            block, key = [1, rows, cols], f"{var}:batched"
        offsets = ", ".join(
            texpr(o) if self.index_dtype == "tl.int32" else f"({texpr(o)}).to(tl.int32)"
            for o in origin
        )
        desc = self.prologue_cache.get(key)
        if desc is None:
            desc = f"tma_descriptor{next(self.block_ptr_id)}"
            self.prologue.writeline(
                DeferredLine(
                    name,
                    f"{desc} = tl.make_tensor_descriptor({var}, "
                    f"shape={self.index_to_str(shape)}, strides={strides}, "
                    f"block_shape=[{', '.join(map(str, block))}])",
                )
            )
            self.prologue_cache[key] = desc
        self._device_tma_buffers.add(name)
        return desc, offsets, block

    @staticmethod
    def _tma_dim_fits_int32(name: str, size: sympy.Expr) -> bool:
        """Whether a TMA descriptor dim, and so every coordinate along it,
        fits in int32. Admitting a TMA template already guards its output size
        (use_triton_tma_template); this guards a dynamic size below 2**31 if
        not, so a larger one recompiles. One that can't be guarded falls back
        to tl.store."""
        limit = 2**31
        sizevars = V.graph.sizevars
        if sizevars.statically_known_lt(size, limit):
            return True
        if free_unbacked_symbols(size):
            reason = "is unbacked"
        elif sizevars.optimization_hint(size) >= limit:
            reason = "is at least 2**31"
        elif sizevars.guard_or_false(sympy.Lt(size, limit)):
            return True
        else:
            reason = "can't be guarded below 2**31"
        log.debug("Storing %s with tl.store: its size %s %s", name, size, reason)
        return False

    def _staged_tile_elems(self) -> int | None:
        """Elements in one TMA store's shared-memory staging buffer: an
        epilogue subtile, BLOCK_M x BLOCK_N / EPILOGUE_SUBTILE, single-buffered."""
        bm, bn = self.meta.get("BLOCK_M"), self.meta.get("BLOCK_N")
        if bm is None or bn is None:
            return None
        return bm * (bn // self.meta.get("EPILOGUE_SUBTILE", 1))

    def _epilogue_tma_store_budget(self, template_stored: bool) -> int:
        """Shared memory left for staging the TMA stores of epilogue outputs,
        after the operand ring and, if it's stored, the template output's own
        staging."""
        device = self.output_node.get_device()
        tile = [self.meta.get(k) for k in ("BLOCK_M", "BLOCK_N", "BLOCK_K")]
        staged = self._staged_tile_elems()
        if device is None or device.type != "cuda" or None in tile or staged is None:
            return 0
        bm, bn, bk = tile
        props = torch.cuda.get_device_properties(device)
        # ROCm reports only shared_memory_per_block. With neither, budget
        # nothing: all-plain costs ~2%, an overflow costs the fused choice.
        limit = getattr(
            props,
            "shared_memory_per_block_optin",
            getattr(props, "shared_memory_per_block", 0),
        )
        operands = self.input_nodes[
            self.prefix_args : len(self.input_nodes) - self.suffix_args
        ]
        elem = max(node.get_dtype().itemsize for node in operands)
        ring = self.num_stages * (bm * bk + bk * bn) * elem
        template_out = staged * self.output_node.get_dtype().itemsize
        # An overflow drops the fused choice to num_stages=1, or fails it
        # outright. Besides the ring, the staging buffers and the layout
        # scratch _tma_epilogue_accesses charges, B200 fused kernels
        # measured at most 1.6 KB of barriers and reduction scratch.
        margin = 2 * 1024
        if not template_stored:
            template_out = 0
        return limit - ring - template_out - margin

    def _operand_ring_slack(self) -> int:
        """Shared memory autoWS can free for epilogue staging by giving the
        operand ring fewer copies: its memory planner grows the ring only into
        what's left, down to 2 copies when loads and MMAs are in different
        stages. 0 for templates autoWS doesn't plan (USE_META_WS off)."""
        tile = [self.meta.get(k) for k in ("BLOCK_M", "BLOCK_N", "BLOCK_K")]
        if not self.meta.get("USE_META_WS") or None in tile:
            return 0
        bm, bn, bk = tile
        operands = self.input_nodes[
            self.prefix_args : len(self.input_nodes) - self.suffix_args
        ]
        elem = max(node.get_dtype().itemsize for node in operands)
        return max(self.num_stages - 2, 0) * (bm * bk + bk * bn) * elem

    def _plain_store_scratch(self, itemsizes: Sequence[int]) -> int:
        """Shared memory the full-tile tensors an epilogue reads or plain-stores
        take to convert the subtile's layout, shared by all of them: measured at
        BLOCK_M x BLOCK_N / EPILOGUE_SUBTILE x itemsize / 4 bytes for the widest
        dtype, and 8 KB at small subtiles."""
        if not itemsizes:
            return 0
        return max((self._staged_tile_elems() or 0) * max(itemsizes) // 4, 8 * 1024)

    def _full_tile_epilogue_outputs(
        self, template_node, epilogue_nodes
    ) -> tuple[list[tuple[str, int]], list[int]]:
        """The epilogue outputs a TMA store can write whole, with the bytes of
        their staged (sub)tile: materialized, the template output's shape or
        a row-major view of it, and 16-byte aligned. Also the itemsizes of the
        other materialized outputs with the template output's elements, which
        use tl.store. epilogue_nodes are the ones this kernel computes."""
        staged = self._staged_tile_elems()
        scheduler = V.graph.scheduler
        if staged is None or scheduler is None:
            return [], []
        fused = OrderedSet(
            [template_node.get_name(), *(n.get_name() for n in epilogue_nodes)]
        )
        size = self.output_node.get_size()
        outputs, plain = [], []
        for node in epilogue_nodes:
            if node.is_reduction():
                continue
            for name in node.get_buffer_names():
                if scheduler.can_buffer_be_removed_through_fusion(name, fused):
                    continue
                layout = V.graph.get_buffer(name).get_layout()
                if sympy_product(layout.size) != sympy_product(size):  # not full-tile
                    continue
                if not self._is_full_tile_tma_layout(name, layout):
                    plain.append(layout.dtype.itemsize)
                    continue
                outputs.append((name, staged * layout.dtype.itemsize))
        return outputs, plain

    def _tma_epilogue_accesses(
        self, template_node, epilogue_nodes
    ) -> tuple[OrderedSet[str], OrderedSet[str]]:
        """The full-tile epilogue outputs that keep their TMA store, the
        largest first while their staging fits in shared memory, and under
        tma_load_for_template_epilogue the full-tile inputs the row pass
        TMA-loads, if their staging fits too."""
        from torch._inductor.dependencies import MemoryDep

        bm, bn = self.meta.get("BLOCK_M"), self.meta.get("BLOCK_N")
        scheduler = V.graph.scheduler
        if bm is None or bn is None or scheduler is None:
            return OrderedSet(), OrderedSet()
        subtiles = self.meta.get("EPILOGUE_SUBTILE", 1)
        template = template_node.node
        # Nodes reading reduction results run after the kernel.
        _, after = finished_after_kernel(
            (bm, bn // subtiles, subtiles), template, epilogue_nodes
        )
        nodes = [n for n in epilogue_nodes if n not in after]
        produced = OrderedSet([template.get_name()]).union(
            *(n.get_buffer_names() for n in nodes)
        )
        # A removed template output stores nothing, unless a column pass reloads
        # it after invalidating the CSE cache, which keeps it.
        columns = any(
            n.is_reduction() and template_reduction_axis(n, template, produced) == 1
            for n in nodes
        )
        template_stored = columns or not scheduler.can_buffer_be_removed_through_fusion(
            template.get_name(),
            OrderedSet([template_node.get_name(), *(n.get_name() for n in nodes)]),
        )
        outputs, plain = self._full_tile_epilogue_outputs(template_node, nodes)
        staged = self._staged_tile_elems() or 1
        if not self.tma_store:
            plain += [nbytes // staged for _, nbytes in outputs]
            outputs = []
        budget = self._epilogue_tma_store_budget(template_stored)
        # The column pass needs scratch for the transposed tile, measured at
        # under BLOCK_M x BLOCK_N / EPILOGUE_SUBTILE bytes.
        if columns:
            budget -= self._staged_tile_elems() or 0
        # Full-tile tensors the epilogue reads, including the template's own
        # extra inputs such as addmm's bias, and plain-stores share one layout
        # conversion buffer. Read through TMA, each also has its own staging.
        numel = sympy_product(template.get_size())
        # Each buffer stages once, however many epilogue nodes read it.
        reads = {
            node.get_name(): node.get_dtype().itemsize
            for node in (
                *self.input_nodes[: self.prefix_args],
                *self.input_nodes[len(self.input_nodes) - self.suffix_args :],
            )
            if sympy_product(node.get_size()) == numel
        }
        for n in nodes:
            for dep in n.read_writes.reads:
                buf = V.graph.try_get_buffer(dep.name)
                if (
                    dep.name not in produced
                    and dep.name not in reads
                    and isinstance(dep, MemoryDep)
                    and buf is not None
                    and dep.get_numel() == numel
                    and V.graph.sizevars.statically_known_geq(
                        sympy_product(buf.get_size()), numel
                    )
                ):
                    reads[dep.name] = buf.get_dtype().itemsize
        if self.epilogue_tma_plan == "all":
            return OrderedSet(name for name, _ in outputs), OrderedSet(
                name
                for name, _ in self._full_tile_epilogue_inputs(template_node, nodes)
                if self.tma_load_for_template_epilogue
            )
        scratch = self._plain_store_scratch([*plain, *reads.values()])
        kept = tma_store_outputs_within_budget(outputs, budget - scratch)
        if len(kept) < len(outputs):
            # Some outputs fall back to tl.store, so they need the scratch too.
            scratch = self._plain_store_scratch(
                [*plain, *reads.values(), *(nbytes // staged for _, nbytes in outputs)]
            )
            kept = tma_store_outputs_within_budget(outputs, budget - scratch)
        inputs: OrderedSet[str] = OrderedSet()
        if self.tma_load_for_template_epilogue:
            # Stage full-tile inputs in what the kept TMA stores leave, plus
            # what autoWS frees by shortening the operand ring, largest first;
            # the rest keep tl.load.
            left = (
                budget
                - scratch
                - sum(n for name, n in outputs if name in kept)
                + self._operand_ring_slack()
            )
            for name, nbytes in sorted(
                self._full_tile_epilogue_inputs(template_node, nodes),
                key=lambda x: -x[1],
            ):
                if nbytes <= left:
                    inputs.add(name)
                    left -= nbytes
        return kept, inputs

    def _full_tile_epilogue_inputs(
        self, template_node, epilogue_nodes
    ) -> list[tuple[str, int]]:
        """The buffers the epilogue reads, other than the template's and the
        epilogue's own, that a TMA load can read whole, with the bytes of their
        staged tile. Smaller inputs, e.g. a norm weight, keep tl.load."""
        staged = self._staged_tile_elems()
        if staged is None:
            return []
        produced = OrderedSet(
            [self.output_node.get_name(), *template_node.get_buffer_names()]
        ).union(*(node.get_buffer_names() for node in epilogue_nodes))
        inputs: dict[str, int] = {}
        for node in epilogue_nodes:
            for dep in node.read_writes.reads:
                if dep.name in produced or dep.name in inputs:
                    continue
                buf = V.graph.try_get_buffer(dep.name)
                # A graph input's data pointer may be unaligned (e.g. a slice)
                # with a layout offset of 0; only is_unaligned knows.
                if (
                    buf is not None
                    and not ir.is_unaligned(buf)
                    and (
                        self._is_full_tile_tma_layout(
                            dep.name, layout := buf.get_layout()
                        )
                        or self._is_batch_broadcast_tma_layout(layout)
                    )
                ):
                    inputs[dep.name] = staged * layout.dtype.itemsize
        return list(inputs.items())

    def _is_batch_broadcast_tma_layout(self, layout: ir.Layout) -> bool:
        """Whether layout is a static row-major [M, N] input broadcast over the
        batches of a [B, M, N] output, which a rank-2 descriptor reads."""
        size = self.output_node.get_size()
        return (
            len(size) == 3
            and len(layout.size) == 2
            and all(
                isinstance(x, (int, sympy.Integer))
                for x in (*size[1:], *layout.size, *layout.stride, layout.offset)
            )
            and list(layout.size) == list(size[1:])
            and layout.offset == 0
            and layout.stride[-1] == 1
            and layout.stride[0] == layout.size[1]
            and can_use_tma(output_layout=layout)
        )

    def _is_full_tile_tma_layout(self, name: str, layout: ir.Layout) -> bool:
        """Whether a TMA descriptor can cover the buffer with this layout in
        template output tiles: the template output's shape or a row-major view
        of it, and 16-byte aligned."""
        size = self.output_node.get_size()
        return (
            all(
                isinstance(x, (int, sympy.Integer))
                for x in (layout.size[-1], *layout.stride, layout.offset)
            )  # static, other than the outer sizes
            # [M, N] or a row-major view of it, e.g. [B, S, N]
            and sympy_product(layout.size) == sympy_product(size)
            and layout.size[-1] == size[-1]
            and layout.offset == 0
            and layout.stride[-1] == 1
            and all(
                layout.stride[i] == layout.stride[i + 1] * layout.size[i + 1]
                for i in range(len(layout.size) - 2)
            )
            and can_use_tma(output_layout=layout)
            and all(
                self._tma_dim_fits_int32(name, dim)
                for dim in (sympy_product(layout.size[:-1]), layout.size[-1])
            )
        )

    # DO NOT change the name, parameter count, or parameter order of this method, and
    # keep calling it positionally. TorchTLX (triton 3.8:
    # /tlx/language/tlx/inductor/registry.py) replaces it with a wrapper that
    # takes exactly these four positional args, so any change raises a TypeError.
    def _compute_fusion_metadata(
        self, scheduling, epilogue_nodes, prologue_nodes, buf_name_to_prologue_group
    ):
        """Route epilogue nodes to store-output subgraphs before render().

        By default, all epilogue nodes are emitted in every store-output subgraph.
        ExternalTritonTemplateKernel overrides this for per-output routing,
        retaining epilogues that cannot be fused, and prologue-source metadata.

        Nodes are classified by graph position, not by where their code is emitted:
        ``epilogue_nodes`` are downstream consumers of the template output, emitted
        in store_output(). ``prologue_nodes`` are all fused upstream producers:
        load-input producers (grouped in ``buf_name_to_prologue_group``, emitted in
        load_input()) and prefix-input producers such as a computed addmm bias
        (emitted in store_output()). ``prologue_nodes`` is unused here; it is kept
        only for the signature constraint above.

        The ``prologue``/``epilogue`` names are misleading now that producers can be
        emitted in store_output(); ``producer_nodes``/``consumer_nodes`` would be
        accurate. Unfortunately the signature is frozen by TorchTLX (see the comment
        above), so the parameters stay as they are.
        """
        self._epilogue_nodes_by_subgraph: defaultdict[int, list[Any]] = defaultdict(
            lambda: epilogue_nodes
        )
        self._unfused_epilogues: list[Any] = []
        self._prologue_sources: dict[str, frozenset[str]] = {}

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
        store-output epilogues and is copied to kernel state for use during render().

        Returns the final source code string.
        """
        self.store_output_input_producer_groups = store_output_input_producer_groups
        prologue_nodes = list(
            OrderedSet(
                node
                for groups in (
                    buf_name_to_prologue_group,
                    store_output_input_producer_groups,
                )
                for group in groups.values()
                for node in group
            )
        )
        self._compute_fusion_metadata(
            scheduling, epilogue_nodes, prologue_nodes, buf_name_to_prologue_group
        )
        self.tma_store_epilogue_outputs = None
        self.tma_load_epilogue_inputs = OrderedSet()
        if any(node.is_reduction() for node in epilogue_nodes) and (
            self.tma_store or self.tma_load_for_template_epilogue
        ):
            # Each TMA store or load stages its whole tile in its own
            # shared-memory buffer, so a reduction epilogue's many, often fp32,
            # outputs and inputs can overflow it. Keep the largest on TMA while
            # they fit. Epilogue inputs are TMA-loaded only under
            # tma_load_for_template_epilogue (off by default), which on
            # fb-triton builds without facebookexperimental/triton#3938-#3940
            # can give wrong results for single-K-tile templates.
            outputs, self.tma_load_epilogue_inputs = (
                (OrderedSet(), OrderedSet())
                if self.epilogue_tma_plan == "plain"
                else self._tma_epilogue_accesses(template_node, epilogue_nodes)
            )
            if self.tma_store:
                self.tma_store_epilogue_outputs = outputs
        with self:
            partial_code = render()

            num_store_subgraphs = self.get_store_output_count()
            for i in range(num_store_subgraphs):
                subgraph_name = self._get_store_output_subgraph_name(i)
                with self.set_subgraph_body(subgraph_name):
                    nodes = self._epilogue_nodes_by_subgraph[i]
                    partials = []
                    if any(node.is_reduction() for node in nodes):
                        partials, after = finished_after_kernel(
                            self.output_tiles[i][1], template_node.node, nodes
                        )
                        # Keep the nodes deferred from earlier subgraphs.
                        self._unfused_epilogues.extend(after)
                        nodes = [n for n in nodes if n not in after]
                    produced = template_node.get_buffer_names().union(
                        *(node.get_buffer_names() for node in nodes)
                    )
                    axes = {
                        node: template_reduction_axis(
                            node, template_node.node, produced
                        )
                        for node in nodes
                        if node.is_reduction()
                    }
                    columns = [n for n in nodes if axes.get(n) == 1]
                    batches = [n for n in nodes if axes.get(n) == BATCH_AXIS]
                    batch_columns = [
                        n for n in nodes if axes.get(n) == BATCH_COLUMN_AXIS
                    ]
                    matrices = [n for n in nodes if axes.get(n) == BATCH_MATRIX_AXIS]
                    matrices_in_tile = bool(matrices) and not any(
                        n in partials for n in matrices
                    )
                    nodes = [
                        n
                        for n in nodes
                        if n not in columns + batches + batch_columns + matrices
                    ]
                    first_red = next(
                        (j for j, n in enumerate(nodes) if n.is_reduction()), len(nodes)
                    )
                    if first_red < len(nodes) and self.output_tiles[i][1][2] == 1:
                        # Nodes over rows only can't be generated in the
                        # output's (M * N) space, but the tile pass handles them
                        # when it isn't looped over subtiles.
                        rows = (self.output_node.get_size()[0], sympy.S.One)
                        first_red = next(
                            j
                            for j, n in enumerate(nodes)
                            if n.is_reduction() or n.group[1] == rows
                        )
                    # Readers of matrix reductions finished in the tile run
                    # after them.
                    matrix_readers = (
                        matrix_dependents(nodes[:first_red], matrices)
                        if matrices_in_tile
                        else []
                    )
                    self._template_loads = {}
                    with self._recording_template_loads(i):
                        for node in nodes[:first_red]:
                            if node not in matrix_readers:
                                node.codegen(
                                    self.split_and_set_ranges(node.get_ranges())
                                )
                    if batches:
                        self.codegen_batch_reduction_epilogue(batches, i)
                        # Its values have the template's symbolic shape, which
                        # the passes below restate as the concrete tile.
                        self.cse.invalidate(OrderedSet(self.cse.store_cache.values()))
                    if matrices:
                        self.codegen_batch_matrix_reduction_epilogue(
                            matrices, i, matrices_in_tile
                        )
                        self.cse.invalidate(OrderedSet(self.cse.store_cache.values()))
                        for node in matrix_readers:
                            # pyrefly: ignore [missing-attribute]
                            node.codegen(self.split_and_set_ranges(node.get_ranges()))
                    row_loads = {}
                    if first_red < len(nodes):
                        # Values the nodes before it computed from the stored
                        # tile have the template's symbolic shape, which the
                        # row pass restates as the concrete tile.
                        self.cse.invalidate(OrderedSet(self.cse.store_cache.values()))
                        row_loads = self.codegen_tile_reduction_epilogue(
                            nodes[first_red:], i
                        )
                    # Nothing reads a column result, so they go last, in
                    # passes whose range trees reuse the row pass's names.
                    for per_batch, column_nodes in enumerate((columns, batch_columns)):
                        if column_nodes:
                            self.cse.invalidate(
                                OrderedSet(self.cse.store_cache.values())
                            )
                            # Per-batch columns index loads differently.
                            self.codegen_tile_reduction_epilogue(
                                column_nodes,
                                i,
                                {} if per_batch else row_loads,
                                per_batch=bool(per_batch),
                            )
                    self.cse.invalidate(OrderedSet())

            self.codegen_prologues_in_subgraphs(
                buf_name_to_prologue_group, prologue_preserves_zero_mask_fn
            )

        partial_code = self._finalize_partial_render(partial_code)

        # Template hooks must be finalised after kernel.remove_kernel_local_buffers
        # is called (this is called when the kernel context is exited above), and when
        # the kernel handler is set (as below). This is because the hooks may add
        # DeferredLine type lines, which preclude lines involving buffers that have
        # been removed

        # finalize must be called after adding epilogue above
        with V.set_kernel_handler(self):
            if isinstance(partial_code, str):
                src_code = partial_code
            else:
                # This is used to calculate flops in TritonTemplateKernels
                with ir.IRNode.current_origins(template_node.node.origins):
                    partial_code.finalize_hook("<DEF_KERNEL>")
                partial_code.finalize_hook("<ARGDEFS>", strict=False)

                # TODO: Maybe unify CUTLASSTemplateKernel to also use PartialRender for flexible epilogue fusion.

                for input_name in self.named_input_nodes:
                    subgraph_name = f"<LOAD_INPUT_{input_name}>"
                    partial_code.finalize_hook(subgraph_name, strict=False)

                num_store_subgraphs = self.get_store_output_count()
                for i in range(num_store_subgraphs):
                    subgraph_name = self._get_store_output_subgraph_name(i)
                    partial_code.finalize_hook(subgraph_name)

                # Ensure all hooks are finalized before the kernel is defined.
                # Note: some of these hooks may have been registered by a kernel subclass
                src_code = partial_code.finalize_remaining()

        return src_code

    def _reduction_workspace(self, nbytes: sympy.Expr) -> tuple[str, sympy.Expr]:
        """Allocate nbytes of the kernel's workspace for fp32 partials, 16-byte
        aligned. Returns the workspace pointer name and the byte offset."""
        ws = next(
            (w for w in self.args.workspace_args if w.inner_name == "ws_ptr"), None
        )
        # Partials share ws_ptr with the template's workspace (e.g. TMA
        # descriptors): align them to 16 bytes, and rebind workspace_arg to the
        # joined arg so the wrapper allocates both. Regions are padded to 16
        # bytes, so only the template's own (static) workspace needs a leading
        # pad, even when M is dynamic.
        count = ws.count if ws is not None else sympy.S.Zero
        if V.graph.sizevars.statically_known_multiple_of(count, 16):
            pad = 0
        elif isinstance(count, (int, sympy.Integer)):
            pad = -int(count) % 16
        else:
            raise AssertionError(
                f"can't 16-byte align partials after {count} workspace bytes"
            )
        ws_ptr, ws_name, offset = self.args.workspace(
            pad + 16 * ceildiv(nbytes, 16), False
        )
        self.workspace_arg = next(
            w for w in self.args.workspace_args if w.outer_name == ws_name
        )
        return ws_ptr, offset + pad

    def codegen_batch_reduction_epilogue(self, nodes, subgraph_idx: int) -> None:
        """Codegen sums over the batch dim of a (B, M, N) output. Each program of
        the persistent template sees the same (row, col) tile of a series of
        batches (see batch_reduction_partials), so it adds each one into an fp32
        accumulator declared before the template's loop and, on its last tile,
        stores the accumulator as its partial sum. The wrapper adds up the
        partials after the kernel. Nodes run over the stored value with the
        template's own indices and mask, like pointwise epilogues."""
        (slot, last), val_shape = self.batch_loops[subgraph_idx]
        origin, tile, _ = self.output_tiles[subgraph_idx]
        two_ctas = bool(self.meta.get("TWO_CTAS", False))
        partials = batch_reduction_partials(tile, self.output_node, two_ctas)
        if partials is None:
            raise AssertionError(
                f"batch sums have no partials layout for template tile {tile}"
            )
        if self.meta.get("NUM_SMS") != get_num_sms(two_ctas=two_ctas):
            raise AssertionError(
                f"batch sums need the template's NUM_SMS ({self.meta.get('NUM_SMS')}) "
                f"to match the device's SM count ({get_num_sms(two_ctas=two_ctas)})"
            )
        m, n = map(int, self.output_node.get_size()[1:])
        batch, row, col = self.output_index_symbols[subgraph_idx]
        stored: list[str] = []
        for node in nodes:
            unsplit = node.unsplit_reduction()
            pointwise, _ = unsplit.get_ranges()
            index_vars = [row * n + col] if len(pointwise) == 1 else [row, col]
            acc = f"_batch_acc{len(self.partial_reductions)}"
            self.epilogue_loop_init_lines.writeline(
                f"{acc} = tl.zeros(({', '.join(val_shape)}), tl.float32)"
            )

            def reduction(dtype, src_dtype, reduction_type, value, acc=acc):
                if reduction_type != "sum":
                    raise AssertionError(reduction_type)
                self.compute.writeline(f"{acc} = {acc} + {value}.to(tl.float32)")
                return self.cse.namedvar(acc, dtype=torch.float32, shape=value.shape)

            def store_reduction(name, index, value, node=node, acc=acc):
                stored.append(name)
                ws_ptr, offset = self._reduction_workspace(
                    partials * m * n * torch.float32.itemsize
                )
                self.partial_reductions.append(
                    _PartialReduction(
                        node,
                        reduction_output_name(node),
                        "sum",
                        offset,
                        partials,
                        m * n,
                    )
                )
                indexing = self.indexing(index, block_ptr=False)
                # The phantom row tile a 2-CTA cluster adds to an odd count
                # shares its partner's slot; it holds none of the batch.
                mask = f"({last}) & ({origin[1]} < {m})"
                if indexing.mask_str != "None":
                    mask = f"{indexing.mask_str} & {mask}"
                self.stores.writeline(
                    f"tl.store(({ws_ptr} + {self.index_to_str(offset)})"
                    f".to(tl.pointer_type(tl.float32)) + "
                    f"{m * n} * ({slot}) + {indexing.index_str}, {acc}, {mask})"
                )

            with patch.multiple(
                self, reduction=reduction, store_reduction=store_reduction
            ):
                unsplit.codegen([index_vars, [batch]])
        # The sums are only complete after the kernel.
        for name in stored:
            self.cse.store_cache.pop(name, None)

    def _template_element_index(
        self, index: sympy.Expr, subgraph_idx: int
    ) -> sympy.Expr | None:
        """index, over the template's own range trees, as a function of the
        batched output element (_TEMPLATE_ELEMENT), or None if it isn't one."""
        if (out_syms := self.output_index_symbols.get(subgraph_idx)) is None:
            return None

        def to_roots(expr):
            for _ in range(4):
                exprs = {
                    sym: entry.expr
                    for sym in expr.free_symbols
                    if (entry := self.range_tree_nodes.get(sym)) is not None
                    and entry.expr != sym
                }
                if not exprs:
                    break
                expr = expr.xreplace(exprs)
            return expr

        dims = [to_roots(sym) for sym in out_syms]
        if (
            all(isinstance(d, sympy.Symbol) for d in dims)
            and len(OrderedSet(dims)) == 3
            and self.range_trees[0].index_sym() in dims
        ):
            # One range tree per output dim, as for TMA stores.
            subs = dict(zip(dims, _TEMPLATE_ELEMENT))
        else:
            # One range tree over the contiguous output (xindex); the output
            # symbols are then the template's own index variables.
            strides = ir.FlexibleLayout.contiguous_strides(self.output_node.get_size())
            subs = {
                self.range_trees[0].index_sym(): sympy_dot(_TEMPLATE_ELEMENT, strides)
            }
        expr = to_roots(index).xreplace(subs)
        return expr if expr.free_symbols <= OrderedSet(_TEMPLATE_ELEMENT) else None

    @contextlib.contextmanager
    def _recording_template_loads(self, subgraph_idx: int):
        """Record the loads of the epilogue nodes generated over the template's
        own indices by the output element they load, so the tile reduction pass
        can reuse them. See codegen_tile_reduction_epilogue."""
        load = self.load

        def recording_load(name, index):
            var = load(name, index)
            # A load under a mask (e.g. one branch of a cat) is only valid
            # where that mask holds, so don't record it.
            if self._load_mask is not None:
                return var
            element = self._template_element_index(index, subgraph_idx)
            if element is not None and var.shape is not None:
                self._template_loads.setdefault(name, []).append((element, var))
            return var

        with patch.object(self, "load", recording_load):
            yield

    def codegen_batch_matrix_reduction_epilogue(
        self, nodes, subgraph_idx: int, in_tile: bool
    ) -> None:
        """Codegen reductions over the M and N dims of a (B, M, N) output, one
        result per batch. Each (sub)tile reduces its in-range elements to one
        fp32 value. When in_tile (a tile holds a batch's whole matrix, see
        finished_after_kernel), that is the result: it is stored, and nodes
        generated after it (e.g. RMSNorm's normalize) read it in place.
        Otherwise it is a partial, stored at its tile index within the batch,
        which the wrapper reduces after the kernel.
        Nodes run over the stored value with the template's own indices and
        mask, like pointwise epilogues."""
        origin, tile_shape, _ = self.output_tiles[subgraph_idx]
        rows, cols, _ = tile_shape
        b, *mn = template_output_size(self.output_node)
        m, n = map(int, mn)
        tiles = batch_matrix_tiles(tile_shape, self.output_node)
        batch_origin, row_origin, col_origin = origin
        tile_index = (
            f"(({row_origin} // {rows}) * {ceildiv(n, cols)} + {col_origin} // {cols})"
        )
        # Subtiles past N, and the phantom row tile a 2-CTA cluster adds when a
        # batch has an odd number of row tiles, hold none of the matrix: their
        # value is the identity, and their slot isn't theirs.
        in_matrix = f"({col_origin} < {n}) & ({row_origin} < {m})"
        batch, row, col = self.output_index_symbols[subgraph_idx]
        stored: list[str] = []
        for node in nodes:
            unsplit = node.unsplit_reduction()
            _, reduced = unsplit.get_ranges()
            index_vars = [row * n + col] if len(reduced) == 1 else [row, col]

            def reduction(dtype, src_dtype, reduction_type, value):
                # Rows past the batch's M and columns past N aren't its elements.
                tile = self.cse.generate(
                    self.compute,
                    f"tl.reshape({value}.to(tl.float32), ({rows}, {cols}))",
                    dtype=torch.float32,
                    shape=(str(rows), str(cols)),
                )
                in_range = (
                    f"(({row_origin} + tl.arange(0, {rows}))[:, None] < {m}) & "
                    f"(({col_origin} + tl.arange(0, {cols}))[None, :] < {n})"
                )
                identity, combine = {
                    "sum": ("0.0", "tl.sum"),
                    "max": ('float("-inf")', "tl.max"),
                    "min": ('float("inf")', "tl.min"),
                }[reduction_type]
                return self.cse.generate(
                    self.compute,
                    f"{combine}(tl.where({in_range}, {tile}, {identity}))",
                    dtype=torch.float32,
                    shape=(),
                )

            def store_reduction(name, index, value, node=node, unsplit=unsplit):
                if in_tile:
                    name = reduction_output_name(node)
                    buffer = V.graph.get_buffer(name)
                    dtype = buffer.get_dtype()
                    result = self.cse.generate(
                        self.compute,
                        f"{value}.to({triton_type(dtype)})",
                        dtype=dtype,
                        shape=(),
                    )
                    size = buffer.get_size()
                    offset = buffer.get_layout().make_indexer()(
                        [batch_origin, *[sympy.S.Zero] * (len(size) - 1)]
                    )
                    self.stores.writeline(
                        DeferredLine(
                            name,
                            f"tl.store({self.args.output(name)} + {texpr(offset)}, "
                            f"{result}, {in_matrix})",
                        )
                    )
                    self.cse.store_cache[name] = result
                    return
                stored.append(name)
                ws_ptr, offset = self._reduction_workspace(
                    tiles * b * torch.float32.itemsize
                )
                self.partial_reductions.append(
                    _PartialReduction(
                        node,
                        reduction_output_name(node),
                        PARTIAL_REDUCTION_OPS[unsplit.node.get_reduction_type()],
                        offset,
                        tiles,
                        b,
                    )
                )
                self.stores.writeline(
                    f"tl.store(({ws_ptr} + {self.index_to_str(offset)})"
                    f".to(tl.pointer_type(tl.float32)) + "
                    f"{self.index_to_str(b)} * {tile_index} + {batch_origin}, "
                    f"{value}, {in_matrix})"
                )

            with patch.multiple(
                self, reduction=reduction, store_reduction=store_reduction
            ):
                unsplit.codegen([[batch], index_vars])
        # The results are only complete after the kernel.
        for name in stored:
            self.cse.store_cache.pop(name, None)

    def codegen_tile_reduction_epilogue(
        self,
        nodes,
        subgraph_idx: int,
        row_loads: dict[tuple[str, sympy.Expr], CSEVariable] | None = None,
        per_batch: bool = False,
    ) -> dict[tuple[str, sympy.Expr], CSEVariable]:
        """Codegen row reductions of the output, and the nodes after them, as a
        reduction over the output tile: x spans the tile's rows and r0_ its
        columns, so loads of the output buffer resolve to the in-register tile.
        A tile split into subtiles by an unrolled loop is a looped reduction whose
        loop is the template's: accumulators start at the first subtile and the
        reduction finishes at the last.

        Column reductions swap the roles (x spans columns, r0_ rows), are
        persistent over each (sub)tile, and store fp32 partials per row tile to
        the workspace, which the wrapper reduces after the kernel (see
        _emit_post_kernel_code). Split column reductions are generated whole.
        Row reductions do the same, per column (sub)tile, when the tile doesn't
        span the output's columns.

        A row pass returns its loads keyed by buffer and tile position; the
        column pass takes them as row_loads and reuses them transposed.

        A batched (B, M, N) output is the (B * M, N) matrix, except that a
        per_batch column pass reduces each batch's M rows: x spans the (B, N)
        columns and partials are per row tile of a batch."""
        columns = row_loads is not None
        m, n = template_output_matrix(self.output_node)
        origin, (rows, cols, subtiles), subtile_index = self.output_tiles[subgraph_idx]
        spans = V.graph.sizevars.statically_known_geq(cols * subtiles, n)
        partial = columns or not spans
        col = origin[-1]
        if len(origin) == 3:
            # A batched output is the (B * M, N) matrix. A tile is one batch's
            # rows, so rows past M are masked rather than read as the next
            # batch's, and a row tile's partial index counts tiles per batch.
            batch, row = origin[:2]
            batches, rows_per_batch = template_output_size(self.output_node)[:2]
            rows_per_batch = int(rows_per_batch)
            row_tiles = ceildiv(rows_per_batch, rows)
            row = batch * rows_per_batch + row
            row_bound = (batch + 1) * rows_per_batch
            row_tile = f"({batch} * {row_tiles} + {origin[1]} // {rows})"
            row_tiles *= batches
        else:
            row = origin[0]
            row_bound = m
            row_tile = f"({row} // {rows})"
            row_tiles = ceildiv(m, rows)
        numels = {"x": m, "r0_": n}
        sizes, offsets, bounds = (rows, cols), (row, col), (row_bound, n)
        persistent = subtiles == 1 or partial
        if columns:
            numels = {"x": n, "r0_": m}
            sizes, offsets, bounds = (cols, rows), (col, row), (n, row_bound)
        if per_batch:
            batch, row = origin[:2]
            batches, rows_per_batch = template_output_size(self.output_node)[:2]
            rows_per_batch = int(rows_per_batch)
            numels = {"x": batches * n, "r0_": rows_per_batch}
            offsets = (batch * n + col, row)
            bounds = ((batch + 1) * n, rows_per_batch)
            row_tile = f"({row} // {rows})"
            row_tiles = ceildiv(rows_per_batch, rows)
        with patch.object(self, "persistent_reduction", persistent):
            roots = self.construct_range_trees(None, True, True, numels, False)
        range_trees = [
            DerivedIterationRangesRoot(
                root,
                numel=root.numel,
                block_size=sympy.Integer(size),
                block_offset=offset,
                name_suffix="tile",
                mask_bound=bound,
            )
            for root, size, offset, bound in zip(roots, sizes, offsets, bounds)
        ]
        # The epilogue nodes before the first reduction are still buffered;
        # flush them so the restated values below follow their definitions.
        for buf in (self.indexing_code, self.loads, self.compute, self.stores):
            self.body.splice(buf)
            buf.clear()
        # Stored tile values carry the template's symbolic shape; restate it as
        # the concrete tile so they broadcast against loads in the tile space.
        read_names = OrderedSet(
            dep.name for node in nodes for dep in node.read_writes.reads
        )
        store_cache = {}
        for name, v in self.cse.store_cache.items():
            if columns and name not in read_names:
                continue
            if v.shape is not None and len(v.shape) == 3:
                # A rank-3 TMA store's (1, rows, cols) block.
                reshaped = self.cse.newvar(v.bounds, v.dtype, (str(rows), str(cols)))
                self.body.writeline(f"{reshaped} = tl.reshape({v}, ({rows}, {cols}))")
                v = reshaped
            if columns:
                store_cache[name] = self.cse.newvar(
                    v.bounds, v.dtype, (str(cols), str(rows))
                )
                self.body.writeline(f"{store_cache[name]} = tl.trans({v})")
            else:
                store_cache[name] = self.create_cse_var(
                    str(v), v.bounds, v.dtype, (str(rows), str(cols))
                )

        def store_partials(reduction_node, reduction_type, name, index, value):
            # The whole reduction replaces a split's second stage.
            name = reduction_output_name(reduction_node)
            # One partial per tile along the reduced dim.
            if columns:
                tiles, size, tile_idx = row_tiles, numels["x"], row_tile
            else:
                tiles, size = ceildiv(n, cols), m
                tile_idx = f"({col} // {cols})"
            ws_ptr, offset = self._reduction_workspace(
                tiles * size * torch.float32.itemsize
            )
            self.partial_reductions.append(
                _PartialReduction(
                    reduction_node,
                    name,
                    PARTIAL_REDUCTION_OPS[reduction_type],
                    offset,
                    tiles,
                    size,
                )
            )
            indexing = self.indexing(index, block_ptr=False)
            mask = indexing.mask_str
            if columns:
                # A column partial's slot is its row tile. A 2-CTA cluster
                # rounds the row tile count (of each batch) up to even, so a
                # phantom tile past the last row must not store into the next
                # region's (or batch's) first slot.
                in_rows = (
                    f"({origin[1]} < {rows_per_batch})"
                    if len(origin) == 3
                    else f"({origin[0]} < {self.index_to_str(m)})"
                )
                mask = in_rows if mask == "None" else f"{mask} & {in_rows}"
            if not columns and subtiles > 1:
                # A trailing subtile can start past the last column; its slot
                # would be past this partial's region in the workspace.
                in_bounds = f"({col} < {n})"
                mask = in_bounds if mask == "None" else f"{mask} & {in_bounds}"
            self.post_loop_store.writeline(
                f"tl.store(({ws_ptr} + {self.index_to_str(offset)})"
                f".to(tl.pointer_type(tl.float32)) + "
                f"{self.index_to_str(size)} * ({tile_idx}) + {indexing.index_str}, "
                f"{value}, {mask})"
            )

        tile_syms = [tree.index_sym() for tree in range_trees]
        tile_loads: dict[tuple[str, sympy.Expr], CSEVariable] = {}
        load = self.load

        def reuse_template_load(name, key):
            # The row pass of a batched output reloads elements that epilogue
            # nodes before it loaded over the template's own indices; reuse
            # those, restated as the tile, rather than hold both in registers.
            # Masked-out lanes may differ, but reductions and stores mask them.
            if columns or per_batch or len(origin) != 3:
                return None
            element = row_tile_element(key, tile_syms, rows_per_batch)
            if element is None:
                return None
            sizes = template_output_size(self.output_node)
            for recorded, var in self._template_loads.get(name, ()):
                if var.shape is None or not same_template_element(
                    element, recorded, sizes
                ):
                    continue
                shape = tuple(
                    "1" if str(d) == "1" else str(size)
                    for d, size in zip(var.shape[-2:], (rows, cols))
                )
                return self.cse.generate(
                    self.loads,
                    f"tl.reshape({var}, ({', '.join(shape)}))",
                    bounds=var.bounds,
                    dtype=var.dtype,
                    shape=shape,
                )
            return None

        def tile_load(record, name, index):
            # A load under a mask (e.g. one branch of a cat) is only valid
            # where that mask holds, so neither record nor reuse it.
            if self._load_mask is not None:
                return load(name, index)
            key = index.xreplace({s: e.expr for s, e in self.range_tree_nodes.items()})
            if columns:
                key = key.xreplace(dict(zip(tile_syms, tile_syms[::-1])))
                if (v := row_loads.get((name, key))) is not None:
                    shape = v.shape[::-1] if v.shape is not None else None
                    return self.cse.generate(
                        self.loads,
                        f"tl.trans({v})",
                        bounds=v.bounds,
                        dtype=v.dtype,
                        shape=shape,
                    )
            var = (
                reuse_template_load(name, key)
                or (None if columns else self._tile_tma_load(name, index))
                or load(name, index)
            )
            if record:
                tile_loads[(name, key)] = var
            return var

        codegen_nodes = [
            node.unsplit_reduction() if columns else node for node in nodes
        ]
        header, init, tail = self.body, IndentedBuffer(), IndentedBuffer()
        tile_tma_store_ctx = (
            (
                tile_syms,
                origin,
                (rows, cols),
                # pyrefly: ignore [unbound-name]
                rows_per_batch if len(origin) == 3 else None,
            )
            if self.tma_store and not partial and subtiles == 1
            else None
        )
        tile_tma_load_ctx = None
        if self.tma_load_epilogue_inputs and not (columns or per_batch):
            within = origin[1:] if len(origin) == 3 else None
            tile_tma_load_ctx = (
                tile_syms,
                offsets,
                within,
                # pyrefly: ignore [unbound-name]
                rows_per_batch if len(origin) == 3 else None,
                (rows, cols),
            )
        with (
            self.use_range_trees(range_trees),
            patch.object(self.cse, "store_cache", store_cache),
            patch.multiple(
                self,
                numels=numels,
                range_tree_nodes={},
                inside_reduction=True,
                persistent_reduction=persistent,
                template_mask=None,
                template_out_shape=None,
                features=SIMDKernelFeatures(codegen_nodes, numels["x"], numels["r0_"]),
                # Tensor descriptors expect standard block symbols, not the tile's.
                tma_store=False,
                tma_load_for_template_epilogue=False,
                _tile_tma_store_ctx=tile_tma_store_ctx,
                _tile_tma_load_ctx=tile_tma_load_ctx,
            ),
        ):
            for tree in range_trees:
                self.iteration_ranges_codegen_header(tree, header)
            header.writeline(f"rindex = {range_trees[1].name}")
            if not persistent:
                # The tile spans all columns, so its column origin is the reduction offset.
                header.writeline(f"roffset = {col}")
            # Looped reductions emit accumulator inits into self.body.
            with patch.object(self, "body", init):
                for original, node in zip(nodes, codegen_nodes):
                    # Nodes over rows only (e.g. mean's division) run after the reduction.
                    self.inside_reduction = node.group[1] != (numels["x"], sympy.S.One)
                    after_loop = not (persistent or self.inside_reduction)
                    with (
                        (
                            patch.multiple(
                                self,
                                indexing_code=tail,
                                loads=tail,
                                compute=tail,
                                stores=tail,
                            )
                            if after_loop
                            else contextlib.nullcontext()
                        ),
                        (
                            patch.object(
                                self,
                                "store_reduction",
                                functools.partial(
                                    store_partials,
                                    original,
                                    node.node.get_reduction_type(),
                                ),
                            )
                            if partial
                            else contextlib.nullcontext()
                        ),
                        # Tail loads run under the last subtile's branch only.
                        patch.object(
                            self,
                            "load",
                            functools.partial(tile_load, not (columns or after_loop)),
                        ),
                    ):
                        node.codegen(self.split_and_set_ranges(node.get_ranges()))
            if persistent:
                header.splice(init)
                self.codegen_body()
                return tile_loads
            # The subtile loop is an unrolled tl.static_range, so names defined
            # under the first subtile's branch stay visible in later ones.
            header.writeline(f"if {subtile_index} == 0:")
            with header.indent():
                header.splice(init or "pass")
            for buf in (self.indexing_code, self.loads, self.compute, self.stores):
                header.splice(buf)
                buf.clear()
            header.writeline(f"if {subtile_index} == {subtiles - 1}:")
            with header.indent():
                for buf in (self.post_loop_combine, self.post_loop_store, tail):
                    header.splice(buf)
                    buf.clear()
        return tile_loads

    def codegen_prologues_in_subgraphs(
        self, buf_name_to_prologue_group, prologue_preserves_zero_mask_fn
    ):
        """Run prologue codegen in each load-input subgraph body."""
        for input_name, buffer in self.named_input_nodes.items():
            subgraph_name = f"<LOAD_INPUT_{input_name}>"
            prologue_group = buf_name_to_prologue_group.get(buffer.get_name(), [])
            if not prologue_group:
                continue
            # Preserve standalone pointwise numerics by upcasting low-precision
            # arithmetic unless every producer is safe without upcasts.
            can_codegen_without_upcast = all(
                p_n.can_codegen_without_upcasts() for p_n in prologue_group
            )
            with config.patch(
                "triton.codegen_upcast_to_fp32", not can_codegen_without_upcast
            ):
                with self.set_subgraph_body(subgraph_name):
                    for prologue_node in prologue_group:
                        if (
                            len(prologue_node.get_buffer_names()) == 1
                            and len(prologue_group) == 1
                        ):
                            if prologue_preserves_zero_mask_fn(prologue_node):
                                self.prologue_fused_inputs_preserve_zero |= (
                                    prologue_node.get_buffer_names()
                                )
                        # Masked lanes of a prologue load reach the template's tl.dot,
                        # and zero-preserving prologues are not re-masked, so the load
                        # itself must fill them with zeros.
                        with patch.object(self, "_load_other", 0):
                            prologue_node.codegen(
                                self.split_and_set_ranges(prologue_node.get_ranges())
                            )
                    self.cse.invalidate(OrderedSet())

    def _finalize_partial_render(
        self, partial_code: str | PartialRender
    ) -> str | PartialRender:
        """Hook to intercept or replace the PartialRender before hook finalization.

        Called after Inductor has populated subgraph buffers (epilogue stores,
        prologue loads) but before ``finalize_hook`` resolves placeholders.
        Subclasses may return a replacement ``PartialRender`` — e.g. to capture
        the rendered hook outputs and supply entirely new source code (as
        ``ExternalTritonTemplateKernel`` does for fusion-aware autotuning).
        """
        return partial_code


class ExternalTritonTemplateKernel(TritonTemplateKernel):
    """TritonTemplateKernel variant for external template backends (e.g. Helion).

    Orchestrates prologue/epilogue fusion by running Inductor's codegen ops
    (store, load, indexing) on fused scheduler nodes, capturing the generated
    code into subgraph buffers.  The backend's ``render()`` callable handles
    hook setup and AST generation, while the standard ``codegen_template_body``
    handles hook finalization and subgraph codegen.

    Also implements ``call_kernel`` and ``emit_kernel_override`` for
    post-codegen emission of the fused kernel.

    Subclasses TritonTemplateKernel for subgraph body management and
    template indexing support.
    """

    def __init__(self, template_buffer: "ir.TemplateBuffer") -> None:
        class _RealOutputNode:
            def get_size(self) -> list:
                return list(template_buffer.get_size())

            def get_layout(self):
                return template_buffer.get_layout()

            def get_name(self) -> str:
                return template_buffer.get_name()

        # Pass dummy values for TritonTemplateKernel params that are only
        # relevant for standalone Triton kernel codegen (grid, warps, etc.).
        super().__init__(
            kernel_name="",
            input_nodes=(),
            output_node=_RealOutputNode(),
            defines={},
            num_stages=0,
            num_warps=1,
            grid_fn=None,
            meta={},
            call_sizes=[],
            hint_override=None,
        )
        self._template_buffer = template_buffer
        # External templates currently support producer fusion only in prologues.
        self.load_input_fusion_allowed_inputs.update(
            template_buffer.load_input_fusion_allowed_inputs
        )
        # Extra inputs needed by fused ops beyond the template's own I/O
        self._extra_inputs: dict[str, str] = {}
        # Prologue primary source buffers, populated by load_input
        self._prologue_source_buffers: dict[str, str | None] = {}
        # Simplified epilogue interface: {output_param: epilogue_idx}
        self._epilogue_idx_by_param: dict[str, int] = {}
        # Output params that must keep their original tl.store
        self._epilogue_keep_store: OrderedSet[str] = OrderedSet()
        # Store target buffers: {buf_name: param_name}
        self._extra_store_targets: dict[str, str] = {}
        # Prologue variable names per input param
        self._prologue_vars: dict[str, dict[str, str]] = {}
        # Import lines for emit_kernel_override, populated by external render
        self._kernel_imports: list[str] = []
        # Call emission state, populated by _setup_fusion_hooks / external render
        self._call_preamble: list[str] = []
        self._call_args: list[str] = []
        # Reference to the scheduler, set by _compute_fusion_metadata;
        # used in call_kernel() to codegen unfused epilogue nodes
        self._scheduling_ref: Any = None

    def _finalize_partial_render(
        self, partial_code: str | PartialRender
    ) -> str | PartialRender:
        # Capture hook outputs.
        hook_outputs: dict[str, str] = {}
        with V.set_kernel_handler(self):
            for key, hook in self.render_hooks.items():
                hook_outputs[key] = hook()

        # Delegate to template buffer.
        result = self._template_buffer._finalize_codegen(hook_outputs)
        if result is None:
            return partial_code

        # Apply structured result to kernel state.
        self._kernel_imports = result.imports
        self._call_preamble = result.call_preamble
        self._call_args = result.call_args

        # Freeze hooks and clear subgraph buffers.
        if hook_outputs:
            self.render_hooks = {
                k: (lambda captured=v: captured) for k, v in hook_outputs.items()
            }
            for info in self.subgraph_bodies.values():
                info.loads = IndentedBuffer()
                info.compute = IndentedBuffer()
                info.stores = IndentedBuffer()
                info.indexing_code = IndentedBuffer()

        return PartialRender(result.source, self.render_hooks)

    def _compute_fusion_metadata(
        self, scheduling, epilogue_nodes, prologue_nodes, buf_name_to_prologue_group
    ):
        """Compute external fusion metadata before render().

        Hook setup (_setup_epilogue_hook / _setup_prologue_hook) cannot
        happen here because it requires V.kernel context, which is only
        active during codegen_template_body → render().
        """
        self._scheduling_ref = scheduling
        from torch._inductor.dependencies import MemoryDep

        tb = self._template_buffer
        self._eligible_epilogues = self._find_eligible_epilogues(
            epilogue_nodes, tb.epilogue_fusable_outputs
        )
        self._epilogue_nodes_by_subgraph = defaultdict(
            list,
            {i: [sn] for i, (sn, _, _, _) in enumerate(self._eligible_epilogues)},
        )
        fused_ids = OrderedSet(id(sn) for sn, _, _, _ in self._eligible_epilogues)
        self._unfused_epilogues = [
            n
            for n in epilogue_nodes
            if id(n) not in fused_ids and not isinstance(n.node, ir.MultiOutput)
        ]
        self._prologue_sources = {
            buf_name: frozenset(
                d.name for d in pro_node.read_writes.reads if isinstance(d, MemoryDep)
            )
            for buf_name, pro_nodes in buf_name_to_prologue_group.items()
            for pro_node in pro_nodes
        }

        # Build simplified epilogue interface: _epilogue_idx_by_param,
        # _epilogue_keep_store, and _extra_store_targets.
        from torch._inductor.codegen.common import RemovedArg

        scheduler = V.graph.scheduler
        epilogues = self._eligible_epilogues

        # Compute fused node names for buffer removability
        fused_node_names = None
        if scheduler is not None:
            all_store_names = OrderedSet([tb.get_name()])
            all_store_names.update(tb._multi_output_children)
            all_store_names.update(st for _, _, _, st in epilogues if st)
            fused_node_names = OrderedSet(
                scheduler.name_to_buf[n].defining_op_name()
                for n in all_store_names
                if n in scheduler.name_to_buf
            )

        # Pre-register store_target buffers so we know their param names
        for _, _, _, store_target in epilogues:
            if (
                store_target is not None
                and store_target not in self.args.output_buffers
            ):
                self.args.output(store_target)

        # Build per-epilogue metadata
        for i, (_, output_buf, output_param, store_target) in enumerate(epilogues):
            self._epilogue_idx_by_param[output_param] = i

            can_remove = (
                store_target is not None
                and fused_node_names is not None
                and scheduler.can_buffer_be_removed_through_fusion(
                    output_buf, fused_node_names
                )
            )

            store_target_param_raw = (
                self.args.output_buffers.get(store_target)
                if store_target is not None
                else None
            )
            store_target_param = (
                None
                if isinstance(store_target_param_raw, RemovedArg)
                else store_target_param_raw
            )

            if store_target_param is not None:
                self._extra_store_targets[store_target] = store_target_param
                if can_remove:
                    self.removed_buffers.add(output_buf)
                else:
                    self._epilogue_keep_store.add(output_param)

    def _setup_fusion_hooks(self):
        """Set up epilogue/prologue render hooks and mark prologue buffers.

        Must be called during render() (inside V.kernel context), after
        _compute_fusion_metadata has run.
        """
        tb = self._template_buffer

        # Mark prologue buffers on the kernel.
        for pro_buf, source_bufs in self._prologue_sources.items():
            self.store_buffer_names.add(pro_buf)
            if not source_bufs:
                self.removed_buffers.add(pro_buf)

        # Set up epilogue hooks.
        epilogues = self._eligible_epilogues
        for epilogue_idx in range(len(tb.epilogue_fusable_outputs)):
            epi = epilogues[epilogue_idx] if epilogue_idx < len(epilogues) else None
            self._setup_epilogue_hook(
                output_buf=epi[1] if epi else None,
                output_param=epi[2] if epi else None,
            )

        # Set up prologue hooks.
        for param_name in tb._named_inputs:
            self._setup_prologue_hook(
                param_name, prologue_sources=self._prologue_sources
            )

        # Register no-op <DEF_KERNEL> hook (standard path requires it).
        self.render_hooks["<DEF_KERNEL>"] = lambda: ""

    def _find_eligible_epilogues(self, epilogue_nodes, output_param_mapping):
        """Compute fusion eligibility and register extra inputs.

        Returns list of eligible epilogue tuples:
            [(snode, output_buf, output_param, store_target), ...]
        """
        from torch._inductor.dependencies import MemoryDep

        # Filter eligible epilogues
        epilogues = []
        for epilogue_node in epilogue_nodes:
            if isinstance(epilogue_node.node, ir.MultiOutput):
                continue
            dep_names = OrderedSet(
                d.name
                for d in epilogue_node.read_writes.reads
                if isinstance(d, MemoryDep) and d.name in output_param_mapping
            )
            if len(dep_names) != 1:
                continue
            output_buf = next(iter(dep_names))
            epilogue_writes = epilogue_node.read_writes.writes
            raw_st = next(iter(epilogue_writes)).name if epilogue_writes else None
            epilogues.append(
                (
                    epilogue_node,
                    output_buf,
                    output_param_mapping[output_buf],
                    raw_st if raw_st != output_buf else None,
                )
            )

        # Register extra inputs needed by fused epilogues
        for snode, _, _, _ in epilogues:
            for dep in snode.read_writes.reads:
                if isinstance(dep, MemoryDep) and dep.name not in output_param_mapping:
                    if dep.name not in self._extra_inputs:
                        param = f"_extra_input_{len(self._extra_inputs)}"
                        self._extra_inputs[dep.name] = param
                        self.args.input_buffers[dep.name] = param

        return epilogues

    def _setup_epilogue_hook(self, output_buf=None, output_param=None):
        store_idx = next(self.store_output_ctr)
        subgraph_name = self._get_store_output_subgraph_name(store_idx)
        if output_buf is None:
            self.subgraph_bodies[subgraph_name] = SubgraphInfo(body=IndentedBuffer())
            self.render_hooks[subgraph_name] = lambda: ""
            return

        n_dims = len(self._template_buffer.get_size())
        indices = [f"x_epilogue{store_idx}_{d}" for d in range(n_dims)]
        val = f"_kernel_val_{store_idx}"
        mask = f"_tile_mask_{store_idx}"

        buf = output_buf
        node = V.graph.get_buffer(buf) if buf else None
        output_size = (
            list(node.get_size())
            if node is not None
            else list(self.output_node.get_size())
        )
        self._make_independent_subgraph(subgraph_name, sympy_product(output_size))
        with self.set_subgraph_body(subgraph_name):
            indices = list(map(OpOverrides.paren, indices))
            index_symbols = [sympy.Symbol(x, integer=True) for x in indices]
            lengths = [V.graph.sizevars.simplify(s) for s in output_size]
            if len(indices) != len(lengths):
                raise AssertionError(
                    f"expected len(indices) == len(lengths), got {len(indices)} and {len(lengths)}"
                )
            self.template_out = val
            self._setup_contiguous_index_state(
                indices,
                index_symbols,
                lengths,
                mask,
                xindex_name=f"x_epilogue{store_idx}_index",
            )
            self.template_out_shape = val

            # Set up CSE state for epilogue codegen
            block_shape = tuple(
                f"{rt.prefix.upper()}BLOCK"
                for rt in self.range_trees
                if not rt.is_reduction
            )
            if not block_shape:
                block_shape = ("XBLOCK",)
            self.cse.store_cache[buf] = self.cse.namedvar(
                val, dtype=torch.float32, shape=block_shape
            )
            if output_param is None:
                raise AssertionError("output_param must not be None")
            self.args.output_buffers[buf] = output_param

        self.render_hooks[subgraph_name] = self._make_codegen_hook(subgraph_name)

    def _setup_prologue_hook(self, input_name, prologue_sources=None):
        ir_node = self._template_buffer._named_inputs.get(input_name)
        if ir_node is None:
            return
        self.named_input_nodes[input_name] = ir_node
        input_buf = ir_node.get_name()
        source_bufs = (
            prologue_sources.get(input_buf) if prologue_sources is not None else None
        )
        if source_bufs is None:
            return
        source_buffer = next(iter(source_bufs)) if source_bufs else None
        self._prologue_source_buffers[input_name] = source_buffer
        if source_buffer is not None:
            self.args.input_buffers[source_buffer] = input_name
        for src in source_bufs:
            if src != source_buffer:
                if src not in self._extra_inputs:
                    self._extra_inputs[src] = f"_extra_input_{len(self._extra_inputs)}"
                self.args.input_buffers[src] = self._extra_inputs[src]

        subgraph_name = f"<LOAD_INPUT_{input_name}>"
        result_var = f"_prologue_{input_name}_result"

        # Compute prologue variable names once and store them.
        renames = {
            "xindex": f"_prologue_{input_name}_xindex",
            "xmask": f"_prologue_{input_name}_xmask",
        }
        self._prologue_vars[input_name] = {
            "xindex": renames["xindex"],
            "xmask": renames["xmask"],
            "result": result_var,
        }

        class _CaptureStoreHandler(V.WrapperHandler):  # type: ignore[name-defined]
            def store(self, name, index, value, mode=None):
                V.kernel.store_buffer_names.add(name)
                V.kernel.cse.store_cache[name] = value
                V.kernel.compute.writeline(f"{result_var} = {value}")

        self._make_independent_subgraph(
            subgraph_name,
            sympy_product(ir_node.get_size()),
            ops_handler=_CaptureStoreHandler,
            root_var_renames=renames,
        )

        def hook(_name=subgraph_name, _input=input_name, _self=self):
            with _self.set_subgraph_body(_name):
                _self.codegen_body()
                _self.cse.invalidate(OrderedSet())
                body = _self.body.getvalue()
            # Rename range-tree root variables (xindex/xmask) to avoid collisions
            # across prologue subgraphs.  tmp/x0 names are already unique (shared
            # kernel-level counters).  Read renames from the subgraph info.
            subgraph = _self.subgraph_bodies[_name]
            for orig, renamed in subgraph.root_var_renames.items():
                body = re.sub(rf"\b{orig}\b", renamed, body)
            return body.rstrip()

        self.render_hooks[f"<LOAD_INPUT_{input_name}>"] = hook

    def call_kernel(self, name, node=None, deallocate_ws=True):
        """Emit the kernel call, multi-output unpacking, and unfused epilogues."""
        tb = self._template_buffer
        wrapper = V.graph.wrapper_code
        for line in self._call_preamble:
            wrapper.writeline(line)
        output_name = tb.get_name()
        wrapper.writeline(f"{output_name} = {name}({', '.join(self._call_args)})")
        # Unpack multi-output children from the kernel result
        for mo_name, mo in sorted(tb._multi_output_children.items()):
            if mo_name not in self.removed_buffers:
                idx_str = output_name
                for _, idx in mo.indices:
                    idx_str = f"{idx_str}[{idx}]"
                wrapper.writeline(f"{mo_name} = {idx_str}")
        # Unfused epilogues are codegen'd separately after the kernel call
        for epi_node in self._unfused_epilogues:
            self._scheduling_ref.codegen_node(epi_node)

    def emit_kernel_override(
        self,
        wrapper,
        src_code,
        kernel_name,
        node_schedule,
        kernel_path,
        get_kernel_metadata,
    ):
        origins, detailed = get_kernel_metadata(node_schedule, wrapper)
        wrapper.header.writeline(f"# kernel path: {kernel_path}\n{origins}\n{detailed}")
        for imp in self._kernel_imports:
            wrapper.add_import_once(imp)
        # Hooks may reference standard Inductor runtime modules
        wrapper.add_import_once(
            "from torch._inductor.runtime import triton_helpers, triton_heuristics"
        )
        wrapper.add_import_once(
            "from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math"
        )
        wrapper.header.splice(src_code, strip=True)
        wrapper.header.writeline("")
        return True


@functools.cache
def _jinja2_env():
    try:
        import jinja2

        return jinja2.Environment(
            undefined=jinja2.StrictUndefined,
        )
    except ImportError:
        return None


class GenerateAndLoadResult(NamedTuple):
    """
    Return type of TritonTemplate.generate_and_load.
    """

    mod: ModuleType
    extra: str
    input_call_args: tuple[str, ...]
    load_input_fusion_allowed_inputs: OrderedSet[str]
    store_output_fusion_allowed_inputs: OrderedSet[str]
    kernel_args_sizevars_keys: tuple[sympy.Expr, ...]
    kernel_options: dict[str, Any]
    output_tile: tuple[int, int, int] | None


class GeneratedCodeCacheEntry(NamedTuple):
    code: str
    extra: str
    events: list[Any]
    output_tile: tuple[int, int, int] | None


def template_subgraph_index_dtype_nodes(
    subgraphs: Sequence[Any] | None,
) -> tuple[ir.IRNode, ...]:
    """Return graph buffers referenced by template subgraphs for index-width selection."""
    if subgraphs is None:
        return ()

    nodes: list[ir.IRNode] = []
    seen_names: OrderedSet[str] = OrderedSet()
    pending: list[Any] = list(reversed(subgraphs))
    while pending:
        subgraph = pending.pop()
        if isinstance(subgraph, (list, tuple)):
            pending.extend(reversed(subgraph))
            continue
        if subgraph is None:
            continue
        for dep in subgraph.get_read_writes().reads_and_writes():
            if dep.name in seen_names:
                continue
            buffer = V.graph.try_get_buffer(dep.name)
            if isinstance(buffer, ir.IRNode):
                nodes.append(buffer)
                seen_names.add(dep.name)
    return tuple(nodes)


class GeneratedCodeCache:
    """
    Cache for generated code. The cache key is a string representation of the input nodes,
    number of stages, number of warps, and call sizes. The cache value is a tuple of the
    generated code, extra code, and events.
    """

    def __init__(self, *args, **kwargs):
        self._cache: dict[str, GeneratedCodeCacheEntry] = {}

    def cache_clear(self) -> None:
        self._cache.clear()

    def __repr__(self):
        return repr(self._cache)

    def make_key(
        self,
        input_nodes: tuple[ir.IRNode, ...],
        num_stages: int,
        num_warps: int,
        call_sizes: Sequence[sympy.core.symbol.Symbol],
        prefix_args: int,
        suffix_args: int,
        epilogue_fn: Callable[..., Any] | None,
        epilogue_fn_hash: str | None,
        tma_store: bool,
        tma_load_for_template_epilogue: bool,
        transpose_discontiguous_tensor_descriptors_override: bool | None,
        subgraphs: list[ir.Buffer] | None,  # has to be none to cache
        workspace_arg: WorkspaceArg | None,  # has to be none to cache
        layout: ir.Layout,
        num_consumer_groups: int,
        num_buffers_warp_spec: int,
        kwargs: dict[str, Any],
        hint_override: int | None = None,
        triton_meta: TritonMeta | None = None,
    ) -> str | None:
        def layout_key(layout: ir.Layout) -> str:
            if isinstance(layout, ir.FlexibleLayout):
                raise AssertionError("layout must not be a FlexibleLayout")
            return repr(
                [
                    layout.size,
                    layout.stride,
                    layout.dtype,
                    layout.device,
                    layout.offset,
                ]
            )

        def has_flexible_layout() -> bool:
            if isinstance(layout, ir.FlexibleLayout):
                return True

            for input_node in input_nodes:
                if isinstance(input_node.get_layout(), ir.FlexibleLayout):
                    return True
            return False

        if epilogue_fn is identity:
            if epilogue_fn_hash is not None:
                raise AssertionError("epilogue_fn_hash must be None")
            epilogue_fn_hash = "identity"

        # we do not cache under those conditions right now.
        if (
            has_flexible_layout()
            or subgraphs is not None
            or workspace_arg is not None
            or epilogue_fn_hash is None
        ):
            return None

        # def_kernel deduplicates kernel arguments by buffer name, so inputs
        # with identical layouts can still generate different code depending
        # on which of them alias the same buffer, e.g. mm(x, x) (one kernel
        # arg) vs mm(a, b) (two). Key the aliasing structure name-insensitively.
        #
        # def_kernel also drops inputs found in V.graph.removed_buffers or in
        # kernel.load_input_fused_inputs/store_output_fused_inputs, but neither
        # needs keying: the cache is
        # only read and written while lowering generates autotune choices, and
        # both sets are populated only later, during scheduling, whose template
        # renders (SIMDScheduling.codegen_template via make_kernel_render)
        # bypass this cache entirely.
        names = [node.get_name() for node in input_nodes]
        first_seen: dict[str, int] = {}
        input_aliasing = tuple(
            first_seen.setdefault(name, i) for i, name in enumerate(names)
        )

        return repr(
            {
                "input_nodes": [
                    layout_key(input.get_layout()) for input in input_nodes
                ],
                "input_aliasing": input_aliasing,
                "num_stages": num_stages,
                "num_warps": num_warps,
                "prefix_args": prefix_args,
                "suffix_args": suffix_args,
                "call_sizes": call_sizes,
                "layout": layout_key(layout),
                "num_consumer_groups": num_consumer_groups,
                "num_buffers_warp_spec": num_buffers_warp_spec,
                "epilogue_fn_hash": epilogue_fn_hash,
                "tma_store": tma_store,
                "tma_load_for_template_epilogue": tma_load_for_template_epilogue,
                "transpose_discontiguous_tensor_descriptors_override": transpose_discontiguous_tensor_descriptors_override,
                "kwargs": kwargs,
                "hint_override": hint_override,
                "emulate_precision_casts": config.emulate_precision_casts,
                "triton_meta": triton_meta,
            }
        )

    def get_entry(self, cache_key: str | None) -> GeneratedCodeCacheEntry | None:
        if cache_key is None:
            return None

        entry = self._cache.get(cache_key, None)
        if entry is None:
            torch._dynamo.utils.counters["inductor"]["generated_module_cache_miss"] += 1
        else:
            torch._dynamo.utils.counters["inductor"]["generated_module_cache_hit"] += 1
        return entry

    def put_entry(
        self,
        cache_key: str | None,
        code: str,
        extra: str,
        events: list[Any],
        output_tile: tuple[int, int, int] | None,
    ) -> None:
        if cache_key is None:
            return
        entry = GeneratedCodeCacheEntry(code, extra, events, output_tile)
        self._cache.update({cache_key: entry})


class TritonTemplate(KernelTemplate):
    """
    A Triton template is a template that can be used to generate a Triton kernel.
    """

    # Allow subclasses to override the kernel type
    kernel_type: type[Any] = TritonTemplateKernel
    index_counter = itertools.count()
    all_templates: dict[str, "TritonTemplate"] = {}

    def __init__(
        self,
        name: str,
        grid: Any,
        source: str,
        debug=False,
        cache_codegen_enabled_for_template=False,
        prologue_loads_all_named_inputs=False,
        always_freeze_layout: bool = False,
    ) -> None:
        super().__init__(name, hash=hashlib.sha256(source.encode("utf-8")).hexdigest())
        self.grid = grid
        self.template = self._template_from_string(source)
        # A module that registers templates can be initialized more than once in
        # a single process (e.g. a double-import path). Tolerate re-registration
        # under an existing name as long as the template source matches, but
        # reject a genuine name collision between different templates.
        existing = self.all_templates.get(name)
        if existing is not None and existing.src_hash != self.src_hash:
            raise AssertionError("duplicate template name")
        TritonTemplate.all_templates[name] = self
        self.debug = debug
        self._cache_codegen_enabled_for_template = cache_codegen_enabled_for_template
        self._generated_code_cache: GeneratedCodeCache = GeneratedCodeCache()
        clear_on_fresh_cache(self._generated_code_cache)
        # When prologue_loads_all_named_inputs is true, load_input_fusion_allowed_inputs
        # is populated during def_kernel by adding all named inputs.
        self.prologue_loads_all_named_inputs = prologue_loads_all_named_inputs
        # When always_freeze_layout is True, the kernel will always freeze layouts
        # immediately instead of using layout constraints. This is used by
        # FlexAttention templates which require frozen layouts.
        self.always_freeze_layout = always_freeze_layout

    # When this flag is on, we ensure that the cached results and the generated result if cache
    # was not used are the same.
    test_cache = False

    @property
    def uid(self) -> str:
        # unique by prefixing with triton
        return f"triton::{self.name}"

    def maybe_append_choice(
        self, choices: list[Any], **kwargs: Any
    ) -> NotImplementedError | None:
        """
        Maybe generates a new ChoiceCaller and appends it into existing choices.
        Returns None if success, otherwise returns the error.

        choices: A list of ChoiceCallers.
        kwargs: Additional kwargs to be passed to self.generate() to generate a new ChoiceCaller.
        """

        try:
            choice = self.generate(generate_with_caching=True, **kwargs)
            if choice is not None:
                choices.append(choice)
            return None
        except NotImplementedError as e:
            log.info(
                "Cannot Append Choice: %s. KernelTemplate type is %s",
                e,
                type(self),
                stack_info=log.getEffectiveLevel() < logging.INFO,
            )
            return e

    # NOTE: MAKE SURE THAT ANY ARGUMENT ADDED TO THIS FUNCTION IS PROPERLY HANDLED IN _generated_code_cache.make_key.
    def generate_and_load(
        self,
        input_nodes: tuple[ir.IRNode, ...],
        num_stages: int,
        num_warps: int,
        call_sizes: Sequence[sympy.core.symbol.Symbol],
        prefix_args: int,
        suffix_args: int,
        prefix_inputs_fusion_indices: tuple[int, ...],
        epilogue_fn: Callable[..., Any] | None,
        epilogue_fn_hash: str | None,
        subgraphs: list[ir.Buffer] | None,
        workspace_arg: WorkspaceArg | None,
        num_consumer_groups: int,
        num_buffers_warp_spec: int,
        layout: ir.Layout,
        kwargs: dict[str, Any],
        generate_with_caching,
        hint_override: int | None = None,
        tma_store: bool = False,
        tma_load_for_template_epilogue: bool = False,
        transpose_discontiguous_tensor_descriptors_override: bool | None = None,
        triton_meta: TritonMeta | None = None,
    ) -> GenerateAndLoadResult | None:
        """Generate the python code and load it into the current process"""
        caching_enabled = (
            generate_with_caching
            and torch._inductor.config.enable_caching_generated_triton_templates
        )

        cache_key = None
        if caching_enabled:
            cache_key = self._generated_code_cache.make_key(
                input_nodes,
                num_stages,
                num_warps,
                call_sizes,
                prefix_args,
                suffix_args,
                epilogue_fn,
                epilogue_fn_hash,
                tma_store,
                tma_load_for_template_epilogue,
                transpose_discontiguous_tensor_descriptors_override,
                subgraphs,
                workspace_arg,
                layout,
                num_consumer_groups,
                num_buffers_warp_spec,
                kwargs,
                hint_override,
                triton_meta,
            )

        if not self.template:
            raise AssertionError("requires jinja2")
        defines = StringIO()

        for name, val in kwargs.items():
            defines.write(f"{name} : tl.constexpr = {val}\n")

        fake_out = ir.Buffer(name="buf_out", layout=layout)
        kernel_name = f"triton_{self.name}"

        numel = sympy_product(layout.size)
        buffers = itertools.chain(
            input_nodes,
            template_subgraph_index_dtype_nodes(subgraphs),
            (fake_out,),
        )

        if TritonScheduling.can_use_32bit_indexing(numel, buffers):
            index_dtype = "tl.int32"
        else:
            index_dtype = "tl.int64"

        # Add index dtype to defines so it's available in the template
        defines.write(f"INDEX_DTYPE : tl.constexpr = {index_dtype}\n")
        defines = defines.getvalue()

        kernel_options = {
            "input_nodes": input_nodes,
            "defines": defines,
            "num_stages": num_stages,
            "num_warps": num_warps,
            "grid_fn": self.grid,
            "meta": kwargs,
            "call_sizes": call_sizes,
            "prefix_args": prefix_args,
            "suffix_args": suffix_args,
            "prefix_inputs_fusion_indices": prefix_inputs_fusion_indices,
            "epilogue_fn": epilogue_fn,
            "subgraphs": subgraphs,
            "prologue_loads_all_named_inputs": self.prologue_loads_all_named_inputs,
            "always_freeze_layout": self.always_freeze_layout,
            "index_dtype_override": index_dtype,
        }

        if HAS_WARP_SPEC:
            kernel_options.update(
                {
                    "num_consumer_groups": num_consumer_groups,
                    "num_buffers_warp_spec": num_buffers_warp_spec,
                }
            )

        def make_kernel():
            return self.kernel_type(
                kernel_name=kernel_name,
                output_node=fake_out,
                workspace_arg=workspace_arg,
                use_jit=False,
                hint_override=hint_override,
                tma_store=tma_store,
                tma_load_for_template_epilogue=tma_load_for_template_epilogue,
                transpose_discontiguous_tensor_descriptors_override=transpose_discontiguous_tensor_descriptors_override,
                triton_meta=triton_meta,
                **kernel_options,
            )

        def generate_code(kernel) -> tuple[str, str] | None:
            def make_extra() -> str:
                extra_parts = [
                    f"{kwarg}={repr(kwargs[kwarg])}" for kwarg in sorted(kwargs.keys())
                ]

                extra_parts.extend(
                    [
                        f"num_stages={num_stages}",
                        f"num_warps={num_warps}",
                    ]
                )
                if HAS_WARP_SPEC:
                    extra_parts.extend(
                        [
                            f"num_consumer_groups={num_consumer_groups}",
                            f"num_buffers_warp_spec={num_buffers_warp_spec}",
                        ]
                    )
                extra = "-".join(extra_parts) + "-"
                return extra

            try:
                template = kernel.render(self.template, kwargs, caching_enabled)
                code = template.finalize_all()
            except ZeroDivisionError:
                # TODO(nmacchioni): fix sympy division by zero
                return None
            if self.debug:
                print("Generated Code:\n", code)

            extra = make_extra()
            return code, extra

        def maybe_test_cache(code: str, extra: str, kernel):
            if self.test_cache or self.debug:
                with (
                    patch.object(V.graph, "get_dtype", self._fake_get_dtype(fake_out)),
                    V.graph.set_current_device(layout.device),
                    make_kernel() as kernel_test,
                ):
                    result2 = generate_code(kernel_test)
                    if result2 is None:
                        raise AssertionError("result2 must not be None")
                    code_test, extra_test = result2
                    if not (
                        code == code_test
                        and extra == extra_test
                        and kernel.args.input_buffers == kernel_test.args.input_buffers
                        and kernel.load_input_fusion_allowed_inputs
                        == kernel_test.load_input_fusion_allowed_inputs
                        and kernel.store_output_fusion_allowed_inputs
                        == kernel_test.store_output_fusion_allowed_inputs
                        and kernel.args.sizevars == kernel_test.args.sizevars
                    ):
                        raise AssertionError(
                            "Generated code cache results in wrong output"
                        )

        # Generate code, extra.
        code: str | None = None
        extra: str | None = None
        with (
            patch.object(V.graph, "get_dtype", self._fake_get_dtype(fake_out)),
            V.graph.set_current_device(layout.device),
            make_kernel() as kernel,
        ):
            cache_entry = self._generated_code_cache.get_entry(cache_key)
            cache_hit = False

            if cache_entry is not None:
                code, extra, events, output_tile = cache_entry
                kernel.replay_cached_events(events)
                cache_hit = True

            else:
                result = generate_code(kernel)
                if result is None:  # happens at ZeroDivisionError:
                    return None
                code, extra = result
                tiles = [tile for _, tile, _ in kernel.output_tiles.values()]
                # Templates with several store_output calls don't host
                # reduction epilogues.
                output_tile = tiles[0] if len(tiles) == 1 else None
                self._generated_code_cache.put_entry(
                    cache_key, code, extra, kernel.cached_replay_events, output_tile
                )

        if not (code is not None and extra is not None):
            raise AssertionError("code and extra must not be None")

        # Key by code alone, as the precompile worker does: the module name is part
        # of @triton.jit helper names, so another key misses the worker's compile.
        mod = PyCodeCache.load(code, set_sys_modules=False)

        input_call_args = tuple(kernel.args.input_buffers.keys())
        load_input_fusion_allowed_inputs = (
            kernel.load_input_fusion_allowed_inputs.copy()
        )
        store_output_fusion_allowed_inputs = (
            kernel.store_output_fusion_allowed_inputs.copy()
        )
        kernel_args_sizevars_keys = tuple(kernel.args.sizevars.keys())

        if cache_hit:
            maybe_test_cache(code, extra, kernel)

        return GenerateAndLoadResult(
            mod,
            extra,
            input_call_args,
            load_input_fusion_allowed_inputs,
            store_output_fusion_allowed_inputs,
            kernel_args_sizevars_keys,
            kernel_options,
            output_tile,
        )

    def generate(  # type: ignore[override]
        self,
        input_nodes: tuple[ir.IRNode, ...],
        layout: ir.Layout,
        num_stages: int,
        num_warps: int,
        num_consumer_groups: int = 0,
        num_buffers_warp_spec: int = 0,
        prefix_args: int = 0,
        suffix_args: int = 0,
        prefix_inputs_fusion_indices: tuple[int, ...] = (),
        epilogue_fn: Callable[..., Any] | None = identity,
        epilogue_fn_hash: str | None = None,
        subgraphs: list[ir.Buffer] | None = None,
        mutated_inputs: list[ir.IRNode] | None = None,
        call_sizes: Sequence[sympy.core.symbol.Symbol] | None = None,
        workspace_arg: WorkspaceArg | None = None,
        generate_with_caching=False,
        hint_override: int | None = None,
        tma_store: bool = False,
        tma_load_for_template_epilogue: bool = False,
        transpose_discontiguous_tensor_descriptors_override: bool | None = None,
        triton_meta: TritonMeta | None = None,
        **kwargs,
    ):
        """This function generates a TritonTemplateCaller

        Args:
            input_nodes: Template inputs ordered as [prefix inputs, named inputs,
                suffix inputs]. Named inputs correspond to the arguments passed to
                def_kernel().
            layout: Output layout
            num_stages: Number of stages for triton launch
            num_warps: Number of warps for triton launch
            prefix_args: Number of leading input nodes consumed exclusively by
                store_output(). They are loaded over the output iteration domain and
                passed to epilogue_fn immediately after the accumulator.
            suffix_args: Number of trailing input nodes consumed exclusively by
                store_output(). They are loaded over the output iteration domain and
                passed to epilogue_fn after the prefix inputs.
            prefix_inputs_fusion_indices: Prefix input indices allowed to use
                store-output input-producer fusion.
            epilogue_fn: Optional function called as
                epilogue_fn(accumulator, *prefix_inputs, *suffix_inputs).
            subgraphs: Optional subgraphs to be passed as arguments, these will be inlined
                into the triton template string
            mutated_inputs: Optional list of input nodes that are mutated by the kernel, this is helpful
                if you need to return multiple outputs. You can pass them as inputs and mark them as
                being mutated by the kernel.
        """
        # HACK: Triton currently breaks if TF32 floats are requested, but the CUDA
        # capability doesn't support them.  This is a bug in Triton, but for now we'll
        # patch around it here.  See https://github.com/triton-lang/triton/issues/3011
        # for one example issue with this problem.
        if torch.cuda.is_available() and not torch.cuda.is_tf32_supported():
            kwargs["ALLOW_TF32"] = "False"

        if call_sizes is None:
            call_sizes = layout.size

        result = self.generate_and_load(
            input_nodes,
            num_stages,
            num_warps,
            call_sizes,
            prefix_args,
            suffix_args,
            prefix_inputs_fusion_indices,
            epilogue_fn,
            epilogue_fn_hash,
            subgraphs,
            workspace_arg,
            num_consumer_groups,
            num_buffers_warp_spec,
            layout,
            kwargs,
            generate_with_caching and self._cache_codegen_enabled_for_template,
            hint_override=hint_override,
            tma_store=tma_store,
            tma_load_for_template_epilogue=tma_load_for_template_epilogue,
            transpose_discontiguous_tensor_descriptors_override=transpose_discontiguous_tensor_descriptors_override,
            triton_meta=triton_meta,
        )

        # May happen as result of dev by 0.
        if result is None:
            return None

        # We expect the input_buffer order to be [*input_nodes, *captured_buffers]
        expected_input_args = tuple(unique(x.get_name() for x in input_nodes))
        if result.input_call_args[: len(expected_input_args)] != expected_input_args:
            raise AssertionError(
                (
                    result.input_call_args,
                    expected_input_args,
                )
            )

        # `kernel_input_nodes` are the actual inputs that will be passed to the kernel,
        # so e.g. views of the same input are not included. `codegen_input_nodes`
        # includes views of inputs to preserve the kernel semantics. The shape and
        # strides of `codegen_input_nodes` will be used to infer read/writes in
        # TemplateBuffer.extract_read_writes
        kernel_input_nodes = tuple(
            [V.graph.get_buffer(k) for k in result.input_call_args]
        )
        # Here we have (*input_nodes, *captured_buffers)
        codegen_input_nodes = (
            tuple(input_nodes) + kernel_input_nodes[len(expected_input_args) :]
        )

        extra_args = tuple(
            V.graph.sizevars.optimization_hint_with_override(
                sympy.expand(e),
                hint_override=hint_override,
            )
            for e in result.kernel_args_sizevars_keys
        )

        kernel_hash_name = f"triton_{self.name}_{next(self.index_counter)}"

        # Extract workspace metadata for async autotuning (don't create tensor here
        # as it can't be pickled for subprocess communication)
        workspace_size_bytes: int | None = None
        workspace_zero_fill = False
        workspace_args = []
        if workspace_arg is not None:
            ws_count = V.graph.sizevars.optimization_hint(workspace_arg.count)
            workspace_size_bytes = ws_count * get_dtype_size(workspace_arg.dtype)
            workspace_zero_fill = (
                workspace_arg.zero_mode != WorkspaceZeroMode.UNINITIALIZED
            )

            workspace_args.append(WORKSPACE_ARG_PLACEHOLDER)

        options = result.kernel_options

        def make_kernel_render(out_node, hint_override: int | None = None):
            if result is None:
                raise AssertionError("result must not be None")
            # Create a new unique name for the workspace arg buffer for each render
            # to prevent buffer reuse of the same workspace arg
            kernel_workspace_arg = workspace_arg
            if workspace_arg is not None:
                kernel_workspace_arg = WorkspaceArg(
                    count=workspace_arg.count,
                    zero_mode=workspace_arg.zero_mode,
                    device=workspace_arg.device,
                    outer_name=WorkspaceArg.unique_name(),
                    inner_name=workspace_arg.inner_name,
                    dtype=workspace_arg.dtype,
                )
            kernel = self.kernel_type(
                kernel_name=str(Placeholder.KERNEL_NAME),
                output_node=out_node,
                workspace_arg=kernel_workspace_arg,
                use_jit=False,
                hint_override=hint_override,
                tma_store=tma_store,
                tma_load_for_template_epilogue=tma_load_for_template_epilogue,
                transpose_discontiguous_tensor_descriptors_override=transpose_discontiguous_tensor_descriptors_override,
                triton_meta=triton_meta,
                **options,
            )
            kernel.load_input_fusion_allowed_inputs.update(
                result.load_input_fusion_allowed_inputs
            )
            kernel.store_output_fusion_allowed_inputs.update(
                result.store_output_fusion_allowed_inputs
            )
            render = functools.partial(
                kernel.render,
                self.template,
                kwargs,
            )
            return kernel, render

        # create the BenchmarkRequest
        if result.mod.__file__ is None:
            raise AssertionError("result.mod.__file__ must not be None")

        grid = self.grid(
            *V.graph.sizevars.optimization_hints_with_override(
                call_sizes,
                hint_override=hint_override,
            ),
            kwargs,
        )
        bmreq_cls: type[TritonBenchmarkRequest]
        if layout.device.type == "cpu":
            bmreq_cls = TritonCPUBenchmarkRequest
        else:
            bmreq_cls = TritonGPUBenchmarkRequest
        bmreq = bmreq_cls(
            module_path=result.mod.__file__,
            module_cache_key=result.mod.key,
            kernel_name=f"triton_{self.name}",
            extra_args=[*extra_args, *workspace_args, *grid],
            num_stages=num_stages,
            num_warps=num_warps,
            num_consumer_groups=num_consumer_groups,
            num_buffers_warp_spec=num_buffers_warp_spec,
            matrix_instr_nonkdim=kwargs.get("matrix_instr_nonkdim", 0),
            waves_per_eu=kwargs.get("waves_per_eu", 0),
            kpack=kwargs.get("kpack", 2),
            workspace_size=workspace_size_bytes,
            workspace_zero_fill=workspace_zero_fill,
            input_tensor_meta=TensorMeta.from_irnodes(kernel_input_nodes),  # type: ignore[arg-type]
            output_tensor_meta=TensorMeta.from_irnodes(layout),
        )

        # Convolution-specific parameters to include in logging
        CONV_TUNABLE_KEYS = [
            "KERNEL_H",
            "KERNEL_W",
            "KERNEL_D",
            "STRIDE_H",
            "STRIDE_W",
            "STRIDE_D",
            "PADDING_H",
            "PADDING_W",
            "PADDING_D",
            "GROUPS",
            "UNROLL",
        ]

        return TritonTemplateCaller(
            kernel_hash_name,
            codegen_input_nodes,
            layout,
            make_kernel_render,
            result.extra.strip("-").replace("-", ", "),
            bmreq,
            log_info={
                "tile_shape": str(
                    (
                        kwargs.get("BLOCK_M", -1),
                        kwargs.get("BLOCK_K", -1),
                        kwargs.get("BLOCK_N", -1),
                    )
                ),
                "num_stages": num_stages,
                "num_warps": num_warps,
                "GROUP_M": kwargs.get("GROUP_M", -1),
                "allow_tf32": str(kwargs.get("ALLOW_TF32")),
                "acc_type": str(kwargs.get("ACC_TYPE")),
                "matrix_instr_nonkdim": kwargs.get("matrix_instr_nonkdim", 0),
                "waves_per_eu": kwargs.get("waves_per_eu", 0),
                "kpack": kwargs.get("kpack", 2),
                "epilogue_subtile": kwargs.get("EPILOGUE_SUBTILE", 0),
                **{
                    k: kwargs[k]
                    for k in AlgorithmSelectorCache.FLEX_ATTENTION_TUNABLE_KEYS
                    if k in kwargs
                },
                **{k: kwargs[k] for k in CONV_TUNABLE_KEYS if k in kwargs},
            },
            mutated_inputs=mutated_inputs,
            workspace_arg=workspace_arg,
            load_input_fusion_allowed_inputs=result.load_input_fusion_allowed_inputs,
            store_output_fusion_allowed_inputs=(
                result.store_output_fusion_allowed_inputs
            ),
            hint_override=hint_override,
            output_tile=result.output_tile,
            output_two_ctas=bool(result.kernel_options["meta"].get("TWO_CTAS", False)),
        )


class ExternKernelChoice:
    """Represents an external kernel that can participate in autotuning.

    Each instance is registered as a singleton by name in ``_registry`` and
    on the ``extern_kernels`` module so that codegen can emit a stable
    reference.  Use ``lookup(name)`` to retrieve an existing instance
    before creating a new one to avoid duplicate registrations.
    """

    _registry: dict[str, "ExternKernelChoice"] = {}

    def __init__(
        self,
        kernel: Callable[..., Any],
        cpp_kernel: str | None = None,
        *,
        name: str | None = None,
        has_out_variant: bool = True,
        op_overload: torch._ops.OpOverload | None = None,
        use_fallback_kernel: bool = False,
        kernel_creator: Callable[..., ir.ExternKernel] | None = None,
    ) -> None:
        super().__init__()
        name = name or kernel.__name__
        if not callable(kernel):
            raise AssertionError("kernel must be callable")
        # A module that registers an extern kernel can be initialized more than
        # once in a single process (e.g. a double-import path). Tolerate
        # re-registration under an existing name as long as it wraps the same
        # callable, but reject a genuine name collision between different kernels.
        existing = getattr(extern_kernels, name, None)
        if existing is not None and existing is not kernel:
            raise AssertionError(f"duplicate extern kernel: {name}")
        self.name = name
        self.cpp_kernel_name = cpp_kernel
        self.has_out_variant = has_out_variant
        setattr(extern_kernels, name, kernel)
        self.op_overload = op_overload
        self.use_fallback_kernel = use_fallback_kernel
        self.kernel_creator = kernel_creator
        # match the API for KernelTemplate as they can be treated the same
        # There is no src hash for ExternKernelChoice in the traditional sense
        # so we indicate this by returning None
        self.src_hash = None
        # By default GraphModule is None for extern kernels if not set
        self.gm = None
        ExternKernelChoice._registry[name] = self

    @classmethod
    def lookup(cls, name: str) -> Optional["ExternKernelChoice"]:
        return cls._registry.get(name)

    def to_callable(self) -> Callable[..., Any]:
        return getattr(extern_kernels, self.name)

    def call_name(self):
        return f"extern_kernels.{self.name}"

    @functools.cache  # noqa: B019
    def hash_key(self):
        fn = self.to_callable()
        parts = [
            self.name,
            getattr(fn, "__name__", ""),
            getattr(fn, "__module__", ""),
        ]
        try:
            parts.append(inspect.getsource(fn))
        except Exception:
            pass
        return code_hash("-".join(parts))

    def bind(
        self,
        input_nodes,
        layout,
        ordered_kwargs_for_cpp_kernel=(),
        benchmark_request_kwargs=None,
        **kwargs,
    ):
        self.ordered_kwargs_for_cpp_kernel = ordered_kwargs_for_cpp_kernel
        return ExternKernelCaller(
            self,
            input_nodes,
            layout,
            kwargs,
            has_out_variant=self.has_out_variant,
            benchmark_request_kwargs=benchmark_request_kwargs,
        )

    @property
    def uid(self) -> str:
        # unique by prefixing with aten
        return f"aten::{self.name}"

    def choice_or_none(self, **kwargs: Any) -> ChoiceCaller | None:
        """
        Maybe generates a new ChoiceCaller and returns it, or None if generation fails.

        kwargs: Additional kwargs to be passed to generate a new ChoiceCaller.
        """
        temp_choices: list[Any] = []
        result = self.maybe_append_choice(temp_choices, **kwargs)
        if result is None and len(temp_choices) == 1:
            return temp_choices[0]
        return None

    def maybe_append_choice(
        self, choices: list[Any], **kwargs: Any
    ) -> NotImplementedError | None:
        # convenience function to match the Template interface, so that
        # templates and ExternKernelChoice can be treated the same when
        # generating choice callers
        if "input_nodes" not in kwargs:
            raise AssertionError("input_nodes argument required")
        if "layout" not in kwargs:
            raise AssertionError("layout argument required")
        input_nodes = kwargs.pop("input_nodes")
        layout = kwargs.pop("layout")
        choices.append(self.bind(input_nodes=input_nodes, layout=layout, **kwargs))
        return None


class TritonTemplateCaller(ir.TritonTemplateCallerBase):
    """
    Represents a ChoiceCaller for a TritonTemplate
    """

    def __init__(
        self,
        name,
        input_nodes,
        layout,
        make_kernel_render,
        description,
        bmreq,
        log_info: dict[str, PrimitiveInfoType | list[PrimitiveInfoType]] | None = None,
        mutated_inputs=None,
        workspace_arg: WorkspaceArg | None = None,
        load_input_fusion_allowed_inputs: OrderedSet[str] | None = None,
        store_output_fusion_allowed_inputs: OrderedSet[str] | None = None,
        hint_override: int | None = None,
        output_tile: tuple[int, int, int] | None = None,
        output_two_ctas: bool = False,
    ) -> None:
        super().__init__(name, input_nodes, layout, description)
        self.make_kernel_render = make_kernel_render
        self.bmreq: TritonBenchmarkRequest = bmreq
        if log_info is None:
            log_info = {}
        self.log_info: dict[str, Any] = log_info
        self.log_info.update(
            {
                "backend": "Triton",
                "num_stages": self.bmreq.num_stages,
                "num_warps": self.bmreq.num_warps,
            }
        )
        self.mutated_inputs = mutated_inputs
        self.workspace_arg = workspace_arg
        self.load_input_fusion_allowed_inputs = (
            load_input_fusion_allowed_inputs
            if load_input_fusion_allowed_inputs is not None
            else OrderedSet()
        )
        self.store_output_fusion_allowed_inputs = (
            store_output_fusion_allowed_inputs
            if store_output_fusion_allowed_inputs is not None
            else OrderedSet()
        )
        self.hint_override = hint_override
        self.output_tile = output_tile
        self.output_two_ctas = output_two_ctas

        self.n_regs = None

    def benchmark(self, *args, out):
        if self.bmreq is None:
            raise AssertionError("self.bmreq must not be None")
        if (
            config.profile_bandwidth_with_do_bench_using_profiling
            and not self._benchmark_with_cudagraphs
            and not self.bmreq.config_cudagraph_benchmarking
        ):
            algo = self.bmreq.make_run_fn(*args, out=out)
            return do_bench_using_profiling(algo)
        self.bmreq.benchmark_with_cudagraphs = self._benchmark_with_cudagraphs
        return self.bmreq.benchmark(*args, out=out)

    def precompile(self):
        if self.bmreq is None:
            raise AssertionError("self.bmreq must not be None")
        self.bmreq.precompile()

        self.n_regs = self.bmreq.n_regs

    def __str__(self) -> str:
        return f"TritonTemplateCaller({self.bmreq.module_path}, {self.description})"

    def call_name(self):
        return f"template_kernels.{self.name}"

    def hash_key(self):
        return "-".join(
            [
                self.name.rsplit("_", 1)[0],
                self.bmreq.module_cache_key,
            ]
        )

    def output_node(self):
        buffer = ir.TritonTemplateBuffer(
            layout=self.layout,
            inputs=self.input_nodes,
            make_kernel_render=self.make_kernel_render,
            mutated_inputs=self.mutated_inputs,
            load_input_fusion_allowed_inputs=self.load_input_fusion_allowed_inputs,
            store_output_fusion_allowed_inputs=(
                self.store_output_fusion_allowed_inputs
            ),
            output_tile=self.output_tile,
            output_two_ctas=self.output_two_ctas,
        )
        # Pass KTC annotation to the buffer for encoding
        if "ktc" in self.annotations:
            buffer.annotations["ktc"] = self.annotations["ktc"]
        return ir.TensorBox.create(buffer)

    def info_dict(self) -> dict[str, PrimitiveInfoType | list[PrimitiveInfoType]]:
        """Information returned here is logged to the autotune log file when that is enabled."""
        return self.log_info

    def get_make_kernel_render(self):
        return self.make_kernel_render

    def with_epilogue_tma_plan(self, plan: str) -> "TritonTemplateCaller":
        """This choice with its reduction epilogue's full-tile extra outputs and
        inputs all off TMA (plan "plain") or all on it ("all"), for when keeping
        only those that fit in shared memory spills registers."""
        make_kernel_render = self.make_kernel_render

        def make_plan_kernel_render(out_node, hint_override: int | None = None):
            kernel, render = make_kernel_render(out_node, hint_override=hint_override)
            kernel.epilogue_tma_plan = plan
            return kernel, render

        variant = copy.copy(self)
        variant.make_kernel_render = make_plan_kernel_render
        return variant

    def autoheuristic_id(self):
        type_name = "triton"
        info = self.info_dict()
        # TODO(AlnisM): Does tile_shape always exist?
        tile = info["tile_shape"]
        tile_vals = eval(tile)  # type: ignore[arg-type]
        BLOCK_M = tile_vals[0]
        BLOCK_K = tile_vals[1]
        BLOCK_N = tile_vals[2]
        num_stages = info["num_stages"]
        num_warps = info["num_warps"]
        return f"type={type_name}_BLOCK-M={BLOCK_M}_BLOCK-K={BLOCK_K}_BLOCK-N={BLOCK_N}_numstages={num_stages}_numwarps={num_warps}"


class ExternKernelCaller(ChoiceCaller):
    """
    Caller for external kernel implementations
    """

    def __init__(
        self,
        choice: ExternKernelChoice,
        input_nodes,
        layout,
        kwargs=None,
        *,
        has_out_variant=True,
        benchmark_request_kwargs=None,
    ) -> None:
        super().__init__(choice.name, input_nodes, layout, description="")
        self.choice = choice
        self.kwargs = kwargs or {}
        self.benchmark_request_kwargs = benchmark_request_kwargs or {}
        self.has_out_variant = has_out_variant
        self.gm = choice.gm
        self.bmreq: BenchmarkRequest | None = None
        # Per-op dynamic-dims mask stamped by choices.py to drive TunableOp
        # wildcard persistence during autotune; only extern (aten) callers use it.
        self.tunable_dyn_dims_mask: tuple[bool, bool, bool, bool] | None = None

        from torch._inductor.autotune_process import (
            ExternKernelBenchmarkRequest,
            ExternKernelCPUBenchmarkRequest,
            ExternKernelGPUBenchmarkRequest,
        )

        # Determine if this is a GPU or CPU kernel
        if self.layout:
            device = self.layout.device
        else:
            device = None
            for inp_node in self.input_nodes:
                dev = inp_node.get_device()
                if dev and dev.type != "cpu":
                    device = dev
                    break

            if not device:
                device = torch.device("cpu")

        self.input_tensor_meta: list[TensorMeta] | TensorMeta
        self.output_tensor_meta: list[TensorMeta] | TensorMeta
        self.input_tensor_meta, self.output_tensor_meta = [], []
        if device.type == "cpu":
            benchmark_cls = ExternKernelCPUBenchmarkRequest
        else:
            try:
                self.input_tensor_meta = TensorMeta.from_irnodes(self.input_nodes)
                self.output_tensor_meta = TensorMeta.from_irnodes(self.layout)
            except Exception:
                log.warning(
                    "Constructing input/output tensor meta failed for Extern Choice"
                )

            benchmark_cls = ExternKernelGPUBenchmarkRequest

        self.bmreq: ExternKernelBenchmarkRequest = benchmark_cls(
            kernel_name=self.choice.name,
            input_tensor_meta=self.input_tensor_meta,
            output_tensor_meta=self.output_tensor_meta,
            extra_args=(),
            callable_path=self.choice.call_name(),
            kwargs=self.kwargs,
            has_out_variant=self.has_out_variant,
            benchmark_device_type=device.type,
            **self.benchmark_request_kwargs,
        )

    def __str__(self) -> str:
        return f"ExternKernelCaller({self.choice.call_name()})"

    def benchmark(self, *args, out):
        if self.bmreq is None:
            raise AssertionError("self.bmreq must not be None")
        # pyrefly: ignore[missing-attribute]
        self.bmreq.benchmark_with_cudagraphs = self._benchmark_with_cudagraphs
        mask = self.tunable_dyn_dims_mask
        # TunableOp only exists in CUDA/ROCm builds; gate on the output device
        # so a non-empty mask on a CPU op does not hit a missing _C binding.
        if mask is not None and any(mask) and out.is_cuda:
            with torch.cuda.tunable.dynamic_dims_mask(
                M=mask[0], N=mask[1], K=mask[2], BATCH=mask[3]
            ):
                return self.bmreq.benchmark(*args, out=out)
        return self.bmreq.benchmark(*args, out=out)

    def benchmark_collective(self, *args, out):
        """
        Called by benchmark_collective_choice, only run once, timing handled externally with barrier sync.
        """
        if out.numel() == 0:
            return

        algo = self.to_callable()
        if self.has_out_variant:
            algo(*args, out=out)
        else:
            algo(*args)

    def to_callable(self):
        # pyrefly: ignore [missing-attribute]
        return self.bmreq.to_callable()

    def hash_key(self):
        return "-".join(
            [
                self.choice.name,
                *[
                    f"{kwarg}={repr(self.kwargs[kwarg])}"
                    for kwarg in sorted(self.kwargs.keys())
                ],
                *[
                    f"benchmark_{kwarg}={repr(self.benchmark_request_kwargs[kwarg])}"
                    for kwarg in sorted(self.benchmark_request_kwargs.keys())
                ],
                self.choice.hash_key(),
            ]
        )

    def output_node(self):
        if self.choice.use_fallback_kernel:
            if self.choice.op_overload is None:
                raise AssertionError(
                    "Please provide an op_overload to use ir.FallbackKernel"
                )
            inner: ir.IRNode = ir.FallbackKernel.create(
                self.choice.op_overload, *self.input_nodes, **self.kwargs
            )
        elif self.choice.kernel_creator is not None:
            inner = self.choice.kernel_creator(*self.input_nodes, **self.kwargs)
        else:
            cls = ir.ExternKernelOut if self.has_out_variant else ir.ExternKernelAlloc
            inner = cls(
                layout=self.layout,
                inputs=self.input_nodes,
                python_kernel_name=self.choice.call_name(),
                cpp_kernel_name=self.choice.cpp_kernel_name,
                ordered_kwargs_for_cpp_kernel=self.choice.ordered_kwargs_for_cpp_kernel,
                op_overload=self.choice.op_overload,
                kwargs=self.kwargs,
            )

        # Pass KTC annotation to the buffer for encoding
        if "ktc" in self.annotations:
            inner.annotations["ktc"] = self.annotations["ktc"]
        if isinstance(inner, ir.ExternKernel):
            inner.tunable_dyn_dims_mask = self.tunable_dyn_dims_mask
        return ir.TensorBox.create(inner)

    def info_dict(self) -> dict[str, PrimitiveInfoType | list[PrimitiveInfoType]]:
        """Information returned here is logged to the autotune log file when that is enabled."""
        return {
            "backend": "extern",
            "kernel_call_name": self.choice.call_name(),
        }

    def autoheuristic_id(self):
        return f"extern_{self.choice.name}"


def prefer_extern_choice(
    best_choice: ChoiceCaller, timings: dict[ChoiceCaller, float]
) -> ChoiceCaller:
    """Keeps the fastest extern choice unless ``best_choice`` beats it by
    ``V.choices.extern_choice_preference``. Timings stay raw."""
    if isinstance(best_choice, ExternKernelCaller):
        return best_choice
    pref = V.choices.extern_choice_preference(timings)
    if not pref > 1.0:
        return best_choice
    externs = [
        c
        for c, t in timings.items()
        if isinstance(c, ExternKernelCaller) and not math.isinf(t)
    ]
    if not externs:
        return best_choice
    extern = min(externs, key=timings.__getitem__)
    if timings[extern] < timings[best_choice] * pref:
        log.debug(
            "Extern %s within %.2fx of template %s, keeping the extern",
            extern.name,
            pref,
            best_choice.name,
        )
        return extern
    return best_choice


def extern_preference_factor(
    winner: ChoiceCaller, timings: dict[ChoiceCaller, float]
) -> float:
    """Factor a fused template's timing is scaled by before it is compared with the
    unfused ``winner``: templates must beat an extern winner by the preference."""
    if not isinstance(winner, ExternKernelCaller):
        return 1.0
    return max(1.0, V.choices.extern_choice_preference(timings))


@functools.cache
def get_mm_log_filename() -> str | None:
    mm_file_name = os.environ.get("TORCHINDUCTOR_MM_LOGGING_FILE", None)
    if not mm_file_name:
        return None

    if "json" not in mm_file_name:
        mm_file_name = f"{mm_file_name}.json"

    return mm_file_name


@functools.cache
def get_flex_attention_log_filename() -> str | None:
    flex_attention_file_name = os.environ.get(
        "TORCHINDUCTOR_FLEX_ATTENTION_LOGGING_FILE", None
    )
    if not flex_attention_file_name:
        return None

    return str(Path(flex_attention_file_name).with_suffix(".json"))


@functools.cache
def get_conv_log_filename() -> str | None:
    conv_file_name = os.environ.get("TORCHINDUCTOR_CONV_LOGGING_FILE", None)
    if not conv_file_name:
        return None

    return str(Path(conv_file_name).with_suffix(".json"))


def append_to_log(filename, data):
    lock_file = filename.replace(".json", ".lock")
    lock = FileLock(lock_file)
    with lock:
        try:
            with open(filename) as f:
                log_data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            log_data = []

        log_data.append(data)

        with open(filename, "w") as f:
            json.dump(log_data, f, indent=4)


class DataProcessorChoiceCallerWrapper:
    def __init__(self, wrapped, preprocessor, postprocessor) -> None:
        self._wrapped = wrapped
        if preprocessor is not None:
            self._preprocessor = preprocessor
        else:
            self._preprocessor = lambda x, y: (x, y)
        if postprocessor is not None:
            self._postprocessor = postprocessor
        else:
            self._postprocessor = lambda x: x

    def __getattr__(self, name):
        return getattr(self._wrapped, name)

    def benchmark(self, *args, out) -> float:
        new_args, new_out = self._preprocessor(args, out)
        result = self._wrapped.benchmark(*new_args, out=new_out)
        new_out = self._postprocessor(new_out)
        if out is not new_out:
            out.copy_(new_out)
        return result

    def output_node(self) -> ir.TensorBox:
        result = self._wrapped.output_node()
        return self._postprocessor(result)

    def __repr__(self) -> str:
        return f"DataProcessorChoiceCallerWrapper({self._wrapped})"


class DataProcessorTemplateWrapper:
    """
    A wrapper class for a kernel template.

    This class together with `DataProcessorChoiceCallerWrapper` provides a convenient way to
    preprocess and postprocess data before and after using the wrapped template. A typical
    usage is to reorder or filter the input nodes in order to match the expected input of other
    kernel choices like a ATen kernel. A more complicated usage is to prepack the weights.
    See the example from :mod:`cpp_gemm_template` for more details.
    """

    def __init__(
        self,
        wrapped_template_cls,
        preprocessor,
        postprocessor,
        **kwargs,
    ) -> None:
        if preprocessor is not None:
            self._preprocessor = preprocessor
        else:
            self._preprocessor = lambda x, y: (x, y)
        if postprocessor is not None:
            self._postprocessor = postprocessor
        else:
            self._postprocessor = lambda x: x
        if "input_nodes" not in kwargs:
            raise AssertionError("input_nodes argument required")
        if "layout" not in kwargs:
            raise AssertionError("layout argument required")

        kwargs["input_nodes"], kwargs["layout"] = preprocessor(
            kwargs["input_nodes"], kwargs["layout"]
        )
        self._wrapped = wrapped_template_cls(**kwargs)

    def __getattr__(self, name):
        return getattr(self._wrapped, name)

    def maybe_append_choice(self, choices, **kwargs):
        return type(self._wrapped).maybe_append_choice(self, choices, **kwargs)

    def generate(self, **kwargs):
        choice_caller = self._wrapped.generate(**kwargs)
        return DataProcessorChoiceCallerWrapper(
            choice_caller, self._preprocessor, self._postprocessor
        )

    def __repr__(self) -> str:
        return f"DataProcessorTemplateWrapper({self._wrapped})"


class ErrorFromChoice(RuntimeError):
    def __init__(self, msg, choice: ChoiceCaller, inputs_str) -> None:
        msg += f"\nFrom choice {choice}\n{inputs_str}"
        super().__init__(msg)
        self.choice = choice


class NoValidChoicesError(RuntimeError):
    pass


@functools.cache
def get_num_workers() -> int:
    if "TORCHINDUCTOR_COMPILE_THREADS" in os.environ:
        return int(os.environ["TORCHINDUCTOR_COMPILE_THREADS"])

    cpu_count = torch._utils.cpu_count()
    if not cpu_count:
        raise AssertionError(f"expected nonzero cpu_count, got {cpu_count}")

    # Divide the number of CPUs by the number of GPUs for distributed workloads
    if (
        config.is_fbcode()
        and torch.cuda.is_available()
        and torch.cuda.device_count() > 0
    ):
        cpu_count = cpu_count // torch.cuda.device_count()

    return cpu_count


def create_inputs_key(input_nodes) -> str:
    return repr([AlgorithmSelectorCache.key_of(x) for x in input_nodes])


def create_benchmark_cache_key(
    inputs_key: str,
    device_type: str,
    benchmark_with_cudagraphs: bool,
) -> str:
    """Separate timing and prescreen caches by the effective benchmark policy."""
    if benchmark_with_cudagraphs:
        policy = "cudagraph_required"
    elif (
        device_type == "cuda"
        and config.autotune_cudagraph_benchmarking
        and config.max_autotune
    ):
        policy = "cudagraph_auto"
    else:
        policy = "eager"
    cache_key = f"{inputs_key}:benchmark_policy={policy}"
    if policy != "eager":
        cache_key += (
            f":cudagraph_unroll={max(1, config.autotune_cudagraph_benchmarking_iters)}"
        )
    return cache_key


def create_precompile_key(
    name: str, inputs_key: str, choices: list[ChoiceCaller]
) -> str:
    return ":".join(
        [
            name,
            inputs_key,
            fp32_matmul_precision_key(),
        ]
        + [choice.kernel_hash_key() for choice in choices]
    )


@dataclasses.dataclass(frozen=True, slots=True)
class PrecompileFunction:
    """Callable precompile wrapper that carries its cache key for scoped cleanup."""

    fn: Callable[[], dict[ChoiceCaller, float]]
    precompile_key: str | None = None

    def __call__(self) -> dict[ChoiceCaller, float]:
        return self.fn()


def _benchmark_request_for_choice(choice: ChoiceCaller) -> Any | None:
    bmreq = getattr(choice, "_bmreq", None)
    if bmreq is not None:
        return bmreq
    try:
        return vars(choice).get("bmreq")
    except TypeError:
        return None


# Args to FeedbackFunctions
# timings: mapping from choices to the benchmark time
# name: name of the op
# input_nodes: list of input ir.py Nodes
# choices: list of choices
# profiled time: Callable that returns a dict mapping from choices to the profiled time
# precompile_times: mapping from choices to their precompilation time in seconds
FeedbackFunction = Callable[
    [
        dict[ChoiceCaller, float],
        str,
        list[Any],
        list[ChoiceCaller],
        Callable[[], dict[ChoiceCaller, float]],
        dict[ChoiceCaller, float],
    ],
    None,
]

# Args to PreprocessingFunctions
# choices: list of ChoiceCaller objects to preprocess
# Returns: modified list of ChoiceCaller objects
PreprocessingFunction = Callable[[list[ChoiceCaller]], list[ChoiceCaller]]


def filter_choices_by_name_regex(choices: list[ChoiceCaller]) -> list[ChoiceCaller]:
    """Filter choices based on autotune_choice_name_regex config."""
    if config.test_configs.autotune_choice_name_regex is not None:
        return [
            c
            for c in choices
            if re.search(
                config.test_configs.autotune_choice_name_regex,
                c.name,
            )
        ]
    return choices


def filter_choices_by_desc_regex(choices: list[ChoiceCaller]) -> list[ChoiceCaller]:
    """Filter choices based on autotune_choice_desc_regex config."""
    if config.test_configs.autotune_choice_desc_regex is not None:
        return [
            c
            for c in choices
            if re.search(
                config.test_configs.autotune_choice_desc_regex,
                c.description,
            )
        ]
    return choices


def _maybe_pretune_tunableop(choice: ChoiceCaller) -> None:
    """Widen TunableOp coverage when an extern (aten) kernel wins autotune.

    Fires on every concrete extern-winner path (single-choice, deterministic,
    empty-timings fallback, best-choice) so all of them are covered, not just
    the deferred multi-template path handled by
    Scheduler.finalize_multi_template_buffers. These paths fire while lowering,
    before finalize() decides layouts, so a GEMM whose operand is still
    flexible is skipped here; #201769 defers the ladder past that instead.
    Function-local tunableop import: select_algorithm is imported widely and
    must not gain a module-level edge.
    """
    if not isinstance(choice, ExternKernelCaller):
        return
    from . import tunableop

    tunableop.maybe_range_pretune(choice)


def _classify_kernel_operation(
    name: str, choices: list[ChoiceCaller], input_nodes
) -> str:
    """
    Classify the operation type for logging and filtering purposes.
    Returns one of: "mm", "conv", "flex", or "other"

    This is more robust than simple string matching as it:
    1. Checks template types from choices
    2. Uses input shape patterns
    3. Falls back to exact name matching (not substring)
    """
    # First, try to classify from choice types
    if choices:
        for choice in choices:
            if isinstance(choice, TritonTemplateCaller):
                # Extract template name (e.g., "mm" from "mm_1", "convolution2d" from "convolution2d_3")
                template_name = choice.name.rsplit("_", 1)[0]

                # Check known template patterns
                if template_name in (
                    "mm",
                    "bmm",
                    "mm_persistent_tma",
                    "grouped_mm",
                    "scaled_grouped_mm",
                    "mm_plus_mm",
                    "blackwell_ws_persistent_tma",
                    "scaled_mm_device_tma_main_loop_scaling",
                ):
                    return "mm"
                elif template_name in ("convolution2d", "convolution3d"):
                    return "conv"
                elif template_name.startswith("flex_"):
                    return "flex"

            elif isinstance(choice, ExternKernelCaller):
                # Check extern kernel names
                choice_name = choice.name
                if choice_name in (
                    "mm",
                    "bmm",
                    "addmm",
                    "baddbmm",
                    "_int_mm",
                    "_scaled_mm",
                ):
                    return "mm"
                elif "conv" in choice_name:
                    return "conv"

    # Second, use input shape heuristics for additional validation
    if len(input_nodes) >= 2:
        try:
            input_0_shape = input_nodes[0].get_size()
            input_1_shape = input_nodes[1].get_size()

            # Matrix multiplication patterns
            if len(input_0_shape) == 2 and len(input_1_shape) == 2:
                return "mm"
            elif len(input_0_shape) == 3 and len(input_1_shape) == 3:
                return "mm"  # bmm

            # Convolution patterns: input NCHW/NCDHW, weight OIHW/OIDHW
            elif len(input_0_shape) in (4, 5) and len(input_1_shape) in (4, 5):
                # Could be conv or flex_attention, prefer template name if available
                if len(input_0_shape) == 4 and len(input_1_shape) == 4:
                    # Check if it looks like conv (channel dims match)
                    # Conv: input[N,C,H,W] @ weight[O,C,kH,kW] where input[1] == weight[1]
                    try:
                        if input_0_shape[1] == input_1_shape[1]:
                            return "conv"
                    except (IndexError, TypeError):
                        pass

        except (ValueError, IndexError, AttributeError):
            pass

    # Last resort: exact name matching (not substring to avoid false positives)
    name_lower = name.lower()
    if name_lower in ("mm", "bmm", "addmm", "baddbmm"):
        return "mm"
    elif name_lower in (
        "convolution",
        "convolution2d",
        "convolution3d",
        "conv2d",
        "conv3d",
    ):
        return "conv"
    elif name_lower.startswith("flex_"):
        return "flex"

    return "other"


def _worker_exception(choice: ChoiceCaller, e: SubprocException) -> Exception:
    """The exception a compile-pool job raised (its ``__cause__``), or ``e`` itself
    if the pool broke and no job exception came back."""
    orig: BaseException | None = e
    while isinstance(orig, SubprocException):
        orig = orig.__cause__
    if not isinstance(orig, Exception):
        log.error(
            "Autotune compile pool broke while compiling %s; this is a pool failure, "
            "not a kernel compile error",
            choice,
            exc_info=e,
        )
        return e
    log.warning("Autotune choice %s failed in a compile worker", choice, exc_info=e)
    return orig


class AlgorithmSelectorCache(PersistentCache):
    """
    A persistent cache for algorithm selection results used in autotuning of GEMMs
    and convolutions.

    This classes includes precompilation and benchmarking of the kernels.

    The cache is keyed by input characteristics (sizes, strides, dtypes, etc.) but
    doesn't depend on the output layout.
    """

    FLEX_ATTENTION_TUNABLE_KEYS = tuple(
        dict.fromkeys(
            [
                "num_warps",
                "num_stages",
                "BLOCK_M",
                "BLOCK_N",
                "BLOCK_M1",
                "BLOCK_N1",
                "BLOCK_M2",
                "BLOCK_N2",
                "USE_TMA",
                "kpack",
                "matrix_instr_nonkdim",
                "waves_per_eu",
                "NUM_XCCS",
            ]
        )
    )

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # the autotuning will get occur in the scheduler, so there is
        # no guarantee that the first lowering for a given key will also be the
        # first to benchmark it. share a single precompilation function for all lowerings
        # of a particular key
        self.precompile_cache: dict[str, PrecompileFunction] = {}
        # cache for prescreening results to ensure deterministic candidate selection
        self.prescreening_cache: dict[str, OrderedSet[str]] = {}
        # list of callbacks that are called after benchmarking
        self.feedback_saver_fns: list[FeedbackFunction] = []
        # list of callbacks that are called to preprocess choices
        self.preprocessing_fns: list[PreprocessingFunction] = []

        self._register_default_preprocessing_fns()

        # registers `self.cache_clear(...)` to be called when a fresh Inductor cache is requested
        clear_on_fresh_cache(self)

    def _register_default_preprocessing_fns(self):
        """Register default preprocessing functions."""
        # Note: broken out into its own function so that we can avoid clearing
        # them (i.e. so we can restore them after clearing user provided ones)
        self.add_preprocessing_fn(filter_choices_by_name_regex)
        self.add_preprocessing_fn(filter_choices_by_desc_regex)

    def cache_clear(self) -> None:
        self.precompile_cache.clear()
        self.prescreening_cache.clear()

    def pick_deterministic_choice(self, choices: list[ChoiceCaller]) -> ChoiceCaller:
        if len(choices) < 2:
            raise AssertionError(f"expected at least 2 choices, got {len(choices)}")
        externs = [
            choice for choice in choices if isinstance(choice, ExternKernelCaller)
        ]
        if len(externs) > 0:
            return externs[0]
        else:
            return choices[0]

    def __call__(
        self,
        name,
        choices: list[ChoiceCaller],
        input_nodes,
        layout,
        # optional dict mapping arg indices to the functions
        # generating a torch.Tensor for that input from the
        # corresponding ir.Buffer. if passed for a given
        # arg, the function will be called instead of
        # generating a random torch.Tensor for benchmarking.
        input_gen_fns: dict[int, Callable[[ir.Buffer], torch.Tensor]] | None = None,
        precompilation_timeout_seconds: int = 60 * 60,
        return_multi_template=False,
        best_config_future=None,
        is_collective=False,
        min_speedup_threshold: float = 1.0,  # Only pick non-fallback if faster by this ratio
        benchmark_with_cudagraphs: bool = False,  # Use CUDA graphs for ExternKernelCaller benchmarking
    ):
        from .codegen.cutlass.kernel import CUTLASSTemplateCaller

        # Run preprocessing functions on choices
        for preprocessing_fn in self.preprocessing_fns:
            choices = preprocessing_fn(choices)

        # Apply benchmark_with_cudagraphs to all choices
        if benchmark_with_cudagraphs:
            for choice in choices:
                choice._benchmark_with_cudagraphs = True
                bmreq = _benchmark_request_for_choice(choice)
                if bmreq is not None:
                    bmreq.benchmark_with_cudagraphs = True

        # Templates selected with input_gen_fns require specific input data to avoid IMA
        # Passing custom input gen fns to benchmark_fusion NYI, so skip deferred template selection
        # TODO(jgong5): support multi-template on CPU C++ backend
        if input_gen_fns is not None or (
            layout.device.type == "cpu" and config.cpu_backend != "triton"
        ):
            return_multi_template = False

        # TODO - assert that we have not mutating kernels here

        if len(choices) == 0:
            raise self.create_no_valid_choices(name, "No choices exist for backend.")
        log.debug("Max autotune selects from %s choices.", len(choices))

        if len(choices) == 1:
            if not isinstance(choices[0], CUTLASSTemplateCaller):
                # CUTLASSTemplateCaller still needs to go through the autotuning process to retrieve workspace size.
                node = choices[0].output_node()
                _maybe_pretune_tunableop(choices[0])
                return node, choices[0]

        if config.deterministic_mode_enabled():
            choice = self.pick_deterministic_choice(choices)
            node = choice.output_node()
            _maybe_pretune_tunableop(choice)
            return node, choice

        inputs_key = create_inputs_key(input_nodes)
        benchmark_inputs_key = create_benchmark_cache_key(
            inputs_key,
            layout.device.type,
            benchmark_with_cudagraphs,
        )

        has_cutlass = any(isinstance(c, CUTLASSTemplateCaller) for c in choices)
        if config.autotune_in_subproc or has_cutlass:
            # Initialize the worker pool (subprocess or thread) so it will warmup early.
            torch._inductor.autotune_process.get_tuning_pool()

        precompile_fn = self.make_precompile_fn(
            choices,
            name,
            inputs_key,
            benchmark_inputs_key=benchmark_inputs_key,
            precompilation_timeout_seconds=precompilation_timeout_seconds,
        )

        if return_multi_template and (config.max_autotune or config.max_autotune_gemm):
            if use_pipelined_autotuning():
                if config.benchmark_template_fusion:
                    raise AssertionError(
                        "Benchmarking template fusion will cause gpu contention with pipelined autotuning"
                    )
                extern_kernels = [
                    c for c in choices if AlgorithmSelectorCache._is_extern(c)
                ]
                # Make sure the autotune subprocess for benchmarking is fed as much as possible
                # Extern kernels do not have to precompile, so can feed them before triton
                AsyncAutotuner.start(extern_kernels, benchmark_inputs_key)
                triton_kernels = [
                    c for c in choices if not AlgorithmSelectorCache._is_extern(c)
                ]

                if triton_kernels:
                    precompile_instance = PrecompileThreadPool.get_instance()
                    precompile_future = precompile_instance.submit(
                        self.do_autotuning,
                        name,
                        input_nodes,
                        layout,
                        input_gen_fns,
                        benchmark_inputs_key,
                        triton_kernels,
                        precompile_fn,
                    )
                else:
                    precompile_future = None

                def get_timings(hint_override: int | None = None):
                    if hint_override:
                        raise AssertionError(
                            "Hint not supported with pipelined autotuning"
                        )
                    # Await precompilation future, thread pool
                    precompile_start_ts = time.time()
                    final_choices = choices
                    if precompile_future:
                        try:
                            precompile_future.result()
                        except NoValidChoicesError:
                            log.error(
                                "Runtime error for autotuning triton choices, defaulting to extern kernels.",
                            )
                            final_choices = extern_kernels
                    precompile_elapse = time.time() - precompile_start_ts

                    # Await autotuning in subproc pool
                    autotune_start_ts = time.time()
                    results = AsyncAutotuner.get_results(
                        final_choices, benchmark_inputs_key
                    )
                    if not any(math.isfinite(timing) for timing in results.values()):
                        raise self.create_no_valid_choices(
                            name, "All choices failed to benchmark for backend."
                        )
                    autotune_wait_ts = time.time() - autotune_start_ts
                    AlgorithmSelectorCache.log_results(
                        name,
                        input_nodes,
                        results,
                        precompile_elapse,
                        autotune_wait_ts,
                    )

                    return results
            else:

                def get_timings(hint_override: int | None = None):
                    filtered_choices = [
                        c
                        for c in choices
                        if not hasattr(c, "hint_override")
                        or c.hint_override == hint_override
                    ]
                    timings = self.do_autotuning(
                        name,
                        input_nodes,
                        layout,
                        input_gen_fns,
                        benchmark_inputs_key,
                        filtered_choices,
                        precompile_fn,
                        hint_override=hint_override,
                        best_config_future=best_config_future,
                    )
                    min_extern_choice = float("inf")
                    for choice, timing in timings.items():
                        if isinstance(choice, ExternKernelCaller):
                            min_extern_choice = min(min_extern_choice, timing)

                    timings = {
                        choice: time
                        for choice, time in timings.items()
                        if (
                            time <= min_extern_choice
                            or not isinstance(choice, ExternKernelCaller)
                        )
                    }

                    return timings

            # No choice has won yet, so take the union of inputs allowed at each
            # producer-fusion placement. During benchmark fusion, only consider
            # choices that support every input produced by the fused producers.
            load_input_fusion_allowed_inputs: OrderedSet[str] = OrderedSet()
            store_output_fusion_allowed_inputs: OrderedSet[str] = OrderedSet()
            for c in choices:
                if isinstance(c, TritonTemplateCaller):
                    load_input_fusion_allowed_inputs |= (
                        c.load_input_fusion_allowed_inputs
                    )
                    store_output_fusion_allowed_inputs |= (
                        c.store_output_fusion_allowed_inputs
                    )

            # No single winning choice yet; selection is deferred to benchmark fusion
            return (
                torch._inductor.ir.TensorBox.create(
                    torch._inductor.ir.MultiTemplateBuffer(
                        layout,
                        input_nodes,
                        get_timings,
                        choices,
                        load_input_fusion_allowed_inputs,
                        store_output_fusion_allowed_inputs,
                    )
                ),
                None,
            )

        timings = self.do_autotuning(
            name,
            input_nodes,
            layout,
            input_gen_fns,
            benchmark_inputs_key,
            choices,
            precompile_fn,
            best_config_future=best_config_future,
            is_collective=is_collective,
        )
        # if timings is empty, we really have no choice but to return a semi-random
        # choice. returning the first `ExternKernelCaller` is probably the safest bet
        # in this case, since it will generally be the ATen kernel. if there are no
        # `ExternKernelCaller`s to return, then returning the 0th kernel is our next
        # best option (ideally we'd fail whenever there is no ATen kernel to fallback
        # to, but that's not trivial to figure out)
        if timings == {}:
            for choice in choices:
                if isinstance(choice, ExternKernelCaller):
                    node = choice.output_node()
                    log.debug(
                        "Autotuning returned empty timings, falling back to first `ExternKernelCaller`: %s",
                        node,
                    )
                    _maybe_pretune_tunableop(choice)
                    return node, choice
            node = choices[0].output_node()
            choice = choices[0]
            log.debug(
                "Autotuning returned empty timings, falling back to first choice: %s",
                node,
            )
            _maybe_pretune_tunableop(choice)
            return node, choice

        # if we got any timings at all, pick the best of those
        best_choice = min(timings, key=timings.__getitem__)
        best_time = timings[best_choice]

        # All benchmarks failed; fall back to ATen if available (#171094)
        if math.isinf(best_time):
            extern_choices = [c for c in choices if isinstance(c, ExternKernelCaller)]
            if extern_choices:
                best_choice = extern_choices[0]
                log.warning(
                    "All autotuning benchmarks failed (timing=inf). Falling back to ExternKernelCaller: %s",
                    getattr(best_choice, "name", "<unknown>"),
                )
            else:
                log.warning(
                    "All autotuning benchmarks failed (timing=inf) and no ExternKernelCaller fallback available. "
                    "Selected kernel %s may cause runtime errors.",
                    getattr(best_choice, "name", "<unknown>"),
                )

        # Apply min_speedup_threshold: only pick non-fallback if it beats fallback by threshold
        elif min_speedup_threshold > 1.0:

            def is_fallback(c: ChoiceCaller) -> bool:
                return isinstance(c, ExternKernelCaller) and getattr(
                    c.choice, "use_fallback_kernel", False
                )

            fallback_choices = [c for c in timings if is_fallback(c)]
            if fallback_choices and not is_fallback(best_choice):
                fallback_time = min(timings[c] for c in fallback_choices)
                speedup = fallback_time / best_time if best_time > 0 else 0

                if speedup < min_speedup_threshold:
                    # Best choice doesn't beat fallback by enough, use fallback instead
                    log.debug(
                        "Best choice %s speedup %.2fx < threshold %.2fx, using fallback",
                        best_choice.name,
                        speedup,
                        min_speedup_threshold,
                    )
                    best_choice = min(fallback_choices, key=lambda c: timings[c])

        best_choice = prefer_extern_choice(best_choice, timings)
        best_choice = V.choices.override_best_choice(best_choice, timings)

        # Test-only: force choosing decomposition (non-fallback) if available
        if config.test_configs.force_custom_op_decomposition:

            def is_fallback(c: ChoiceCaller) -> bool:
                return isinstance(c, ExternKernelCaller) and getattr(
                    c.choice, "use_fallback_kernel", False
                )

            non_fallback_choices = [c for c in timings if not is_fallback(c)]
            if non_fallback_choices:
                best_choice = min(non_fallback_choices, key=lambda c: timings[c])

        choice = best_choice
        node = choice.output_node()
        _maybe_pretune_tunableop(choice)

        log.debug("Autotuning selected choice: %s", node)
        return node, choice

    def benchmark(
        self,
        choices,
        input_nodes,
        layout,
        input_gen_fns,
        hint_override: int | None = None,
        is_collective=False,
        precompile_key: str | None = None,
    ):
        counters["inductor"]["select_algorithm_autotune"] += 1
        # TODO(nmacchioni): remove this layer of abstraction
        # construct `benchmark_fn` which should pick between in-process and sub-process autotuning
        benchmark_fn = self.make_benchmark_fn(
            choices,
            input_nodes,
            layout,
            input_gen_fns,
            hint_override=hint_override,
            is_collective=is_collective,
        )
        # `benchmark_fn(choices)` will execute each choice, and return a dict[choice, timing] which
        # maps each choice to its runtime, calculated by the specified benchmarker, in milliseconds
        try:
            return benchmark_fn(choices)
        finally:
            # Safety net for failures before individual BenchmarkRequest cleanup
            # can run; request-level cleanup remains the authoritative owner cleanup.
            evict_paths = OrderedSet(
                [
                    path
                    for choice in choices
                    for bmreq in (_benchmark_request_for_choice(choice),)
                    for path in (getattr(bmreq, "module_path", None),)
                    if path is not None
                ]
            )
            if evict_paths:
                for path in evict_paths:
                    PyCodeCache.modules_no_attr.pop(path, None)
                    PyCodeCache.linemaps.pop(path, None)
                PyCodeCache.modules[:] = [
                    module
                    for module in PyCodeCache.modules
                    if getattr(module, "__file__", None) not in evict_paths
                ]

            if precompile_key is not None:
                self.precompile_cache.pop(precompile_key, None)

    def autotune(
        self,
        name,
        input_nodes,
        layout,
        input_gen_fns,
        choices,
        hint_override: int | None = None,
        is_collective=False,
        precompile_key: str | None = None,
    ):
        log.debug("Starting autotuning")

        with dynamo_timed(
            f"{name}_template_autotuning",
            log_pt2_compile_event=True,
            dynamo_compile_column_us="compile_time_autotune_time_us",
            metadata=_autotune_metadata(input_nodes),
        ):
            benchmark_results = self.benchmark(
                choices,
                input_nodes,
                layout,
                input_gen_fns,
                hint_override=hint_override,
                is_collective=is_collective,
                precompile_key=precompile_key,
            )
            if config.max_autotune_report_choices_stats:
                _log_autotune_choices_stats(
                    f"{name}_template_autotuning", benchmark_results
                )
            return benchmark_results

    def do_autotuning(
        self,
        name,
        input_nodes,
        layout,
        input_gen_fns,
        inputs_key,
        choices,
        precompile_fn,
        hint_override: int | None = None,
        best_config_future=None,
        is_collective=False,
    ):
        """Execute the autotuning process for kernel algorithm selection.

        This method orchestrates the complete autotuning pipeline including precompilation,
        prescreening, benchmarking, and feedback collection to select the optimal kernel
        implementation for given inputs.

        Args:
            name: Name identifier for the operation being autotuned (e.g., 'mm', 'convolution').
            input_nodes: List of input IR nodes used for benchmarking.
            layout: Layout information specifying device and memory format for the operation.
            input_gen_fns: Optional dict mapping argument indices to functions that generate
                torch.Tensor inputs from ir.Buffer for benchmarking. If provided, these are
                used instead of random tensors.
            inputs_key: Cache key representing the input characteristics (sizes, strides, dtypes).
            choices: List of ChoiceCaller objects representing candidate kernel implementations.
            precompile_fn: Callable that precompiles all kernel choices before benchmarking.
            hint_override: Optional index to override which choice is selected, used for testing
                or forced selection.
            best_config_future: Optional future containing pre-determined best configuration to
                filter choices by specific config parameters.

        Returns:
            dict: Mapping from ChoiceCaller to benchmark timing in seconds. Choices with
                non-finite timings (inf/nan) indicate failures.

        Raises:
            NoValidChoicesError: When all choices fail to compile or benchmark, or when all
                timing results are non-finite.
        """
        precompile_key = getattr(precompile_fn, "precompile_key", None)

        if log.isEnabledFor(logging.DEBUG) and not use_pipelined_autotuning():
            # Log shape information for debugging timeout issues
            sizevars = V.graph.sizevars

            shapes = [
                "x".join(
                    map(
                        str,
                        sizevars.optimization_hints_with_override(
                            node.get_size(),
                            hint_override=hint_override,
                        ),
                    )
                )
                for node in input_nodes
            ]
            log.debug(
                "[BENCHMARK DEBUG] Starting autotuning for '%s' with shapes: %s, device: %s",
                name,
                shapes,
                layout.device.type if layout else "unknown",
            )

        precompile_start_ts = time.time()

        if not use_pipelined_autotuning():
            with dynamo_timed(
                f"{name}_template_precompiling",
                log_pt2_compile_event=True,
                dynamo_compile_column_us="compile_time_autotune_time_us",
            ):
                precompile_times = precompile_fn()
        else:
            precompile_times = precompile_fn()

        precompile_elapse = time.time() - precompile_start_ts
        log.debug("Precompilation elapsed time: %.02fs", precompile_elapse)
        # Prune anything that failed to compile
        choices = [c for c in choices if not c.failed]
        if len(choices) == 0:
            raise self.create_no_valid_choices(
                name, "All choices failed to compile for backend."
            )

        candidates = self.prescreen_choices(
            choices, name, inputs_key, self.prescreening_cache
        )
        prescreening_elapse: float | None = None
        if candidates:
            prescreening_start_ts = time.time()
            timings = self.lookup(
                candidates,
                name,
                inputs_key,
                lambda choices: self.autotune(
                    name,
                    input_nodes,
                    layout,
                    input_gen_fns,
                    choices,
                    hint_override=hint_override,
                ),
                hint_override=hint_override,
            )
            choices = self.prune_choices_postscreen(
                choices, timings, name, inputs_key, self.prescreening_cache
            )
            prescreening_elapse = time.time() - prescreening_start_ts
            log.debug("Prescreening elapsed time: %.02fs", prescreening_elapse)

        if use_pipelined_autotuning():
            AsyncAutotuner.start(choices, inputs_key)
            return

        autotune_start_ts = time.time()

        if best_config_future is not None:
            best_config = await_sync(best_config_future)

            important_keys = [
                "ACC_TYPE",
                "ALLOW_TF32",
                "BLOCK_K",
                "BLOCK_M",
                "BLOCK_N",
                "EVEN_K",
                "GROUP_M",
                "USE_FAST_ACCUM",
                "num_stages",
                "num_warps",
                "num_consumer_groups",
                "num_buffers_warp_spec",
            ]
            choices = [
                choice
                for choice in choices
                if all(
                    f"{k}={best_config[k]}" in choice.description
                    for k in important_keys
                )
                for k in important_keys
            ]
            log.info("Filtered to %d choices based on best_config", len(choices))

        has_autotuned: bool = False

        def track_has_autotuned(choices):
            nonlocal has_autotuned
            has_autotuned = True
            return self.autotune(
                name,
                input_nodes,
                layout,
                input_gen_fns,
                choices,
                hint_override=hint_override,
                is_collective=is_collective,
                precompile_key=precompile_key,
            )

        timings = self.lookup(
            choices,
            name,
            inputs_key,
            track_has_autotuned,
            hint_override=hint_override,
        )

        autotune_elapse = time.time() - autotune_start_ts
        log.debug("Autotuning elapsed time: %.02fs", autotune_elapse)

        # For collective: if any choice returned inf (timeout or failure), fallback to default
        if is_collective and timings:
            has_inf = any(not math.isfinite(timing) for timing in timings.values())
            if has_inf:
                log.warning(
                    "At least one choice failed or timed out during collective benchmarking. "
                    "Falling back to default implementation."
                )
                return {}

        # For regular: if all choices returned inf, raise error
        if timings and all(not math.isfinite(timing) for timing in timings.values()):
            raise NoValidChoicesError

        if (
            has_autotuned
            or log.getEffectiveLevel() == logging.DEBUG
            or config.trace.log_autotuning_results
        ):
            self.log_results(
                name,
                input_nodes,
                timings,
                autotune_elapse,
                precompile_elapse,
                prescreening_elapse,
                hint_override=hint_override,
                is_collective=is_collective,
            )

        def profiler_bench_function(choices_override=None):
            # we're not running through the normal caching autotuner method here because we want to avoid returning
            # the cached value.
            # Avoid benchmarking in a separate process because it's not easy to signal to the TuningProcess that we
            # should use the profiler.
            # If choices_override is provided, only benchmark those choices instead of all choices.
            choices_to_benchmark = (
                choices_override if choices_override is not None else choices
            )
            with config.patch(
                profile_bandwidth_with_do_bench_using_profiling=True,
                autotune_in_subproc=False,
            ):
                return self.benchmark(
                    choices_to_benchmark, input_nodes, layout, input_gen_fns
                )

        for feedback_fn in self.feedback_saver_fns:
            # re-benchmarking the same choices with profiler is a bit expensive, so pass it in as a thunk.
            feedback_fn(
                timings,
                name,
                input_nodes,
                choices,
                profiler_bench_function,
                precompile_times,
            )

        return timings

    def create_no_valid_choices(self, name: str, reason: str) -> NoValidChoicesError:
        backend_config = (
            "max_autotune_gemm_backends"
            if name != "convolution"
            else "max_autotune_conv_backends"
        )
        return NoValidChoicesError(
            f"No choices to select. Provided reason: {reason} "
            f"please consider adding ATEN into {backend_config} "
            "config (defined in torch/_inductor/config.py) to allow at least one choice. "
        )

    def make_precompile_fn(
        self,
        choices,
        name: str,
        inputs_key: str,
        benchmark_inputs_key: str | None = None,
        precompilation_timeout_seconds: int | None = 60 * 60,
    ) -> Callable[[], dict[ChoiceCaller, float]]:
        """
        Returns a function that precompiles the given choices.
        """
        log.debug("Starting precompilation")

        def no_op(*args, **kwargs) -> dict[ChoiceCaller, float]:
            return {}

        if (
            precompilation_timeout_seconds is None
            or precompilation_timeout_seconds <= 0
        ):
            log.debug("Precompilation timeout is None or <= 0, returning no_op")
            return no_op

        num_workers = min(get_num_workers(), len(choices))

        if num_workers <= 0:
            return no_op

        # https://github.com/python/cpython/issues/106905
        if (
            sys.version_info.major == 3
            and sys.version_info.minor == 11
            and sys.version_info.micro <= 8
        ):
            return no_op

        # check local and global cache before precompiling
        timings = self.lookup(
            choices,
            name,
            benchmark_inputs_key or inputs_key,
            benchmark=None,
        )

        if timings and len(timings) == len(choices):
            # compilation in precompile stage is much cheaper than that in
            # autotuning stage
            log.debug("Found all %d timings in cache, returning no_op", len(timings))
            return no_op

        precompile_key = create_precompile_key(name, inputs_key, choices)
        if precompile_func := self.precompile_cache.get(precompile_key):
            log.debug("Precompile function found in cache, returning it")
            return precompile_func

        try:
            from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
                NVUniversalGemmCaller,
            )
        except ImportError:
            NVUniversalGemmCaller = None  # type: ignore[assignment, misc]

        log.info(
            "Multithreaded precompilation for %d choices using %d worker threads",
            len(choices),
            num_workers,
        )

        # In rare circumstances, because python threads inherit global state,
        # thread pool executor can race and leave stdout/stderr in a state
        # different than the original values. we explicitly restore the state
        # here to avoid this issue.

        def precompile_with_captured_stdout(choice) -> tuple[None, int]:
            log.debug("Precompiling choice with captured stdout: %s", choice)
            start_ns = time.time_ns()
            with restore_stdout_stderr():
                choice.precompile()
            elapsed_ns = time.time_ns() - start_ns
            # Return tuple as triton async compile (_worker_compile_triton)
            # returns tuple[CachingAutotuner, int]
            return None, elapsed_ns // 1000

        def on_complete(future):
            if not future.exception():
                _, precompile_elapsed_us = future.result()
                elapsed_seconds = precompile_elapsed_us / 1e6
                elapsed_times[future] = elapsed_seconds
                log.debug(
                    "Precompilation complete for future: %s, elapsed time: %.02fs",
                    future,
                    elapsed_seconds,
                )

        if use_pipelined_autotuning():
            executor = PrecompileThreadPool.get_instance()
        else:
            executor = ThreadPoolExecutor(max_workers=num_workers)

        async_compile = torch._inductor.async_compile.AsyncCompile()

        futures: dict[concurrent.futures.Future[Any], ChoiceCaller] = {}
        elapsed_times: dict[concurrent.futures.Future[Any], float] = {}

        # Some choices only differ in runtime arguments, so we
        # skip a choice if it has the same hash as a previously seen choice
        seen_choices: OrderedSet[str] = OrderedSet()

        # Count NVGEMM choices to decide whether subprocess precompile is worth
        # the pool-warmup/IPC overhead. Measured break-even is ~8: below ~4
        # serial wins (~1.4s), from 8 up subprocess wins and the gap grows with
        # count (e.g. 32 configs: 12.5s vs 22.0s serial). The break-even used to
        # be ~20 because each worker rebuilt the ~14s kernel manifest; that
        # overhead is gone now (workers reconstruct the one operator from
        # metadata), so the threshold drops accordingly.
        _NVGEMM_SUBPROCESS_PRECOMPILE_THRESHOLD = 8
        nvgemm_count = sum(
            1
            for c in choices
            if NVUniversalGemmCaller is not None
            and isinstance(c, NVUniversalGemmCaller)
        )
        # Block for pool warmup when there are enough NVGEMM choices to justify
        # it: the serial fallback (lazy compile at benchmark time) is ~15x
        # slower, and the non-blocking use_process_pool() check can otherwise
        # race the pool warmup when little other compilation precedes this point.
        use_nvgemm_subprocess = (
            nvgemm_count >= _NVGEMM_SUBPROCESS_PRECOMPILE_THRESHOLD
            and async_compile.wait_process_pool_ready()
        )

        for c in choices:
            # Skip choices which we have already issued a precompile
            if c.kernel_hash_key() in seen_choices:
                log.debug("Skipping already seen choice: %s", c)
                continue
            else:
                seen_choices.add(c.kernel_hash_key())

            if hasattr(c, "precompile"):
                triton_cuda_choice = isinstance(c, TritonTemplateCaller) and isinstance(
                    c.bmreq, TritonGPUBenchmarkRequest
                )
                nvgemm_choice = (
                    isinstance(c, NVUniversalGemmCaller)
                    if NVUniversalGemmCaller is not None
                    else False
                )
                if triton_cuda_choice and async_compile.use_process_pool():
                    with open(c.bmreq.module_path) as file:
                        source_code = file.read()
                    future = async_compile.triton(
                        kernel_name=c.bmreq.kernel_name, source_code=source_code
                    ).future
                    log.debug("Submitted triton async compile for choice: %s", c)
                elif nvgemm_choice and use_nvgemm_subprocess:
                    from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_kernel import (
                        CUDAContextMetadata,
                    )

                    cuda_ctx = CUDAContextMetadata.from_kernel(
                        c.bmreq.kernel, c.bmreq.input_tensor_meta[0].device
                    )
                    try:
                        future = async_compile.nvgemm_precompile(
                            kernel_name=c.bmreq.kernel.metadata.operator_name,
                            variant_name=c.bmreq.variant.name,
                            accumulator_type=c.bmreq.accumulator_type,
                            input_tensor_meta=c.bmreq.input_tensor_meta,
                            output_tensor_meta=c.bmreq.output_tensor_meta,
                            cuda_ctx=cuda_ctx,
                            scale_type_a=c.bmreq.scale_type_a,
                            scale_type_b=c.bmreq.scale_type_b,
                            swizzle_type_a=c.bmreq.swizzle_type_a,
                            swizzle_type_b=c.bmreq.swizzle_type_b,
                            has_bias_epilogue=c.bmreq.has_bias_epilogue,
                            has_output_scale=c.bmreq.has_output_scale,
                            swap_ab=c.bmreq.swap_ab,
                            metadata=c.bmreq.kernel.metadata,
                        )
                    except (BrokenProcessPool, RuntimeError) as e:
                        # A precompile worker crashed and closed the pool. Stop
                        # using the subprocess pool and compile the remaining
                        # choices lazily in-process rather than aborting the
                        # whole compilation with a closed-pool error.
                        log.warning(
                            "NVGEMM subprocess precompile pool unusable (%s); "
                            "falling back to lazy in-process compile",
                            e,
                        )
                        use_nvgemm_subprocess = False
                        continue
                    log.debug(
                        "Submitted nvgemm subprocess precompile for choice: %s", c
                    )
                elif nvgemm_choice:
                    # CuTeDSL compilation is not thread-safe; below the
                    # subprocess threshold or without the process pool,
                    # skip precompile and compile lazily at benchmark time.
                    log.debug("Skipping nvgemm precompile: %s", c)
                    continue
                else:
                    future = executor.submit(precompile_with_captured_stdout, c)
                    log.debug("Submitted precompile for choice: %s", c)

                future.add_done_callback(on_complete)
                futures[future] = c

        @functools.cache
        @restore_stdout_stderr()
        def wait_on_futures() -> dict[ChoiceCaller, float]:
            """Wait for all precompilation futures to complete.

            Returns:
                Dict mapping each choice to its precompilation time in seconds.
            """
            log.debug("Waiting on futures")
            counters["inductor"]["select_algorithm_precompile"] += 1
            exceptions: list[tuple[ChoiceCaller, BaseException]] = []
            try:
                for future in as_completed(
                    futures,
                    timeout=precompilation_timeout_seconds,
                ):
                    if e := future.exception():
                        counters["inductor"][
                            "select_algorithm_num_precompilation_exceptions"
                        ] += 1
                        exceptions.append((futures[future], e))
                        log.exception(
                            "Exception %s for benchmark choice %s",
                            e,
                            futures[future],
                            exc_info=e,
                        )
                        futures[future].mark_failed()
                    else:
                        counters["inductor"]["select_algorithm_num_precompiles"] += 1
                        log.info(
                            "Precompiling benchmark choice %s took %.02fs",
                            futures.get(future),
                            elapsed_times.get(future),
                        )
            except TimeoutError:
                # Don't force the entire process to crash due to a timeout
                # in compilation. Just mark those futures as failed.
                completed_futures = OrderedSet([f for f in futures if f.done()])
                remaining_futures = OrderedSet(futures.keys()) - completed_futures

                log.warning(
                    "Precompilation timeout after %ds: %d of %d futures did not complete",
                    precompilation_timeout_seconds,
                    len(remaining_futures),
                    len(futures),
                )

                # Mark remaining futures as failed and log them
                for future in remaining_futures:
                    choice = futures[future]
                    log.warning(
                        "Marking choice as failed due to timeout: %s",
                        choice,
                    )
                    choice.mark_failed()
                    # Add timeout exception to the exceptions list
                    timeout_exc = TimeoutError(
                        f"Precompilation timed out after {precompilation_timeout_seconds}s"
                    )
                    exceptions.append((choice, timeout_exc))
            if exceptions:
                _log_autotune_exceptions(exceptions)

            if not use_pipelined_autotuning():
                # pyrefly: ignore [missing-attribute]
                executor.shutdown(wait=True)

            # Build and return dict mapping choices to their precompilation times
            precompile_times: dict[ChoiceCaller, float] = {}
            for future, choice in futures.items():
                if future in elapsed_times:
                    precompile_times[choice] = elapsed_times[future]
            return precompile_times

        precompile_fn = PrecompileFunction(wait_on_futures, precompile_key)
        self.precompile_cache[precompile_key] = precompile_fn

        return precompile_fn

    @classmethod
    def get_inputs(
        cls,
        choices: Sequence[ChoiceCaller],
        input_nodes: list[ir.IRNode],
        layout: ir.Layout,
        input_gen_fns: dict[int, Callable[[ir.Buffer], torch.Tensor]] | None,
        hint_override: int | None = None,
    ) -> AutotuneArgs:
        """
        Factory method to create AutotuneArgs from a list of ChoiceCallers.
        """
        if input_gen_fns is None:
            input_gen_fns = {}

        # de-duplicate args
        unique_example_inputs = {
            x.get_name(): input_gen_fns.get(
                i,
                lambda x: cls.benchmark_example_value(x, hint_override=hint_override),
                # pyrefly: ignore [bad-argument-type]
            )(x)
            for i, x in enumerate(input_nodes)
        }

        def addmm_unique_example_inputs_extern():
            additional_example_inputs = {}
            for input_node, extern_node in zip(input_nodes, extern_input_nodes):
                extern_name = extern_node.get_name()
                if extern_name in unique_example_inputs:
                    continue

                # Aten addmm benchmarks the original 1D bias while Triton
                # benchmarks the expanded 2D input; keep both backed by the
                # same values by making all rows identical.
                global_tensor = unique_example_inputs[input_node.get_name()]
                if global_tensor.shape[0] == 0:
                    # No row to copy, and the 1D bias does not depend on M.
                    bias = cls.benchmark_example_value(extern_node, hint_override)
                else:
                    global_tensor[:] = global_tensor[0:1].expand_as(global_tensor)
                    bias = global_tensor[0].contiguous()
                additional_example_inputs[extern_name] = bias

            return {
                **unique_example_inputs,
                **additional_example_inputs,
            }

        extern_choice = next(
            (
                choice
                for choice in choices
                if cls._uses_layout_preserving_inputs(choice)
            ),
            None,
        )
        extern_input_nodes = input_nodes
        unique_example_inputs_extern = unique_example_inputs

        if extern_choice is not None:
            if len(extern_choice.input_nodes) != len(input_nodes):
                raise AssertionError(
                    "extern_choice.input_nodes length must match input_nodes: "
                    f"{len(extern_choice.input_nodes)} != {len(input_nodes)}"
                )
            extern_input_nodes = extern_choice.input_nodes

            if cls._is_extern(extern_choice) and extern_choice.name == "addmm":
                unique_example_inputs_extern = addmm_unique_example_inputs_extern()

        example_inputs = list(unique_example_inputs.values())
        example_inputs_extern = []
        for i, input_node in enumerate(extern_input_nodes):
            input_tensor = unique_example_inputs_extern[input_node.get_name()]
            if input_tensor.is_mkldnn:
                example_inputs_extern.append(input_tensor)
            else:
                base = (
                    input_tensor if input_tensor._base is None else input_tensor._base
                )

                if i in input_gen_fns:
                    # Use tensor's actual shape from input_gen_fn
                    sizes = tuple(input_tensor.size())
                    strides = tuple(input_tensor.stride())
                    storage_offset = input_tensor.storage_offset()
                else:
                    # Use IR node's shape resolved via size hints
                    sizes = V.graph.sizevars.optimization_hints_with_override(
                        input_node.get_size(),
                        hint_override=hint_override,
                    )
                    strides = V.graph.sizevars.optimization_hints_with_override(
                        get_strides_with_layout_constraints(input_node),
                        hint_override=hint_override,
                    )
                    storage_offset = V.graph.sizevars.optimization_hint_with_override(
                        input_node.get_layout().offset,
                        hint_override=hint_override,
                    )

                storage_offset = cast(int, storage_offset)
                # Layout offsets are relative to the input data pointer, so views
                # reaching before it have a negative offset and as_strided
                # rejects those. Allocate the base to cover the rebased view and
                # shift the offset into it instead. The base comes from
                # benchmark_example_value, which already put the data pointer
                # -storage_offset elements in, so this stays absolute.
                shift = max(0, -storage_offset)
                storage_offset += shift

                # Check if the required storage size exceeds the current storage
                # to avoid illegal memory access
                needed_size = (
                    torch._prims_common.compute_required_storage_length(
                        sizes, strides, storage_offset
                    )
                    + shift
                )
                current_size = base.untyped_storage().size() // base.element_size()
                if needed_size > current_size:
                    # Create a new base tensor with sufficient storage
                    if base.dtype == torch.float4_e2m1fn_x2:
                        new_base = torch.randint(
                            0,
                            256,
                            (needed_size,),
                            dtype=torch.uint8,
                            device=base.device,
                        ).view(torch.float4_e2m1fn_x2)
                    else:
                        new_base = torch.randn(
                            needed_size,
                            dtype=base.dtype,
                            device=base.device,
                            requires_grad=base.requires_grad,
                        )
                    base = new_base.as_strided(
                        base.size(), base.stride(), base.storage_offset()
                    )

                example_inputs_extern.append(
                    torch.as_strided(base, sizes, strides, storage_offset)
                )
        out = cls.benchmark_example_value(layout, hint_override=hint_override)

        # Also check the output tensor for storage size
        out_base = out if out._base is None else out._base
        # Only used for benchmarking tensor setup, not correctness.
        # Offset is almost always 0; use that as fallback.
        out_offset = V.graph.sizevars.optimization_hint(layout.offset, fallback=0)
        out_shift = max(0, -out_offset)
        out_offset += out_shift
        needed_out_size = (
            torch._prims_common.compute_required_storage_length(
                out.size(), out.stride(), out_offset
            )
            + out_shift
        )
        # untyped_storage() counts bytes, unlike the deprecated TypedStorage.size().
        current_out_size = out_base.untyped_storage().size() // out_base.element_size()

        if needed_out_size > current_out_size:
            # Create a new base tensor with sufficient storage
            if out_base.dtype == torch.float4_e2m1fn_x2:
                new_out_base = torch.randint(
                    0,
                    256,
                    (needed_out_size,),
                    dtype=torch.uint8,
                    device=out_base.device,
                ).view(torch.float4_e2m1fn_x2)
            else:
                new_out_base = torch.randn(
                    needed_out_size,
                    dtype=out_base.dtype,
                    device=out_base.device,
                    requires_grad=out_base.requires_grad,
                )
            out_base = new_out_base.as_strided(
                out_base.size(), out_base.stride(), out_base.storage_offset()
            )

        out_extern = torch.as_strided(out_base, out.size(), out.stride(), out_offset)
        expected = None
        if VERIFY:
            choices[0].benchmark(*example_inputs_extern, out=out_extern)
            expected = out_extern.clone()

        return AutotuneArgs.from_choice_args(
            example_inputs,
            example_inputs_extern,
            out,
            out_extern,
            expected,
        )

    @staticmethod
    def _is_extern(choice: ChoiceCaller) -> bool:
        return isinstance(choice, (ExternKernelCaller, SubgraphChoiceCaller))

    @staticmethod
    def _uses_layout_preserving_inputs(choice: ChoiceCaller) -> bool:
        """Return whether benchmark inputs must preserve their original layout.

        In-process template benchmarks use these tensors when generated kernels
        consume runtime layout metadata. Subprocess reconstruction currently
        preserves sizes and strides, but not nonzero storage offsets.
        """
        from torch._inductor.codegen.flydsl.flydsl_template import FlyDSLTemplateCaller

        return AlgorithmSelectorCache._is_extern(choice) or isinstance(
            choice, FlyDSLTemplateCaller
        )

    @classmethod
    def benchmark_choice(
        cls, choice: ChoiceCaller, autotune_args: AutotuneArgs
    ) -> float:
        benchmark_tensors = autotune_args.get_benchmark_tensors(
            cls._uses_layout_preserving_inputs(choice)
        )
        inputs, output = benchmark_tensors.unpack()
        output.zero_()
        try:
            result = choice.benchmark(*inputs, out=output)
            device_type = next(
                (tensor.device.type for tensor in inputs if is_gpu(tensor.device.type)),
                "cuda",
            )
            device_interface = get_interface_for_device(device_type)
            if device_interface.is_available():
                device_interface.synchronize()  # shake out any CUDA errors

            if VERIFY and autotune_args.expected is not None:
                autotune_args.verify(**VERIFY)
            return result
        finally:
            bmreq = _benchmark_request_for_choice(choice)
            cleanup_run_fn = getattr(bmreq, "cleanup_run_fn", None)
            if cleanup_run_fn is not None:
                # In-process autotuning owns the loaded benchmark module, so clean it
                # immediately after each choice. The outer benchmark cleanup is a fallback.
                cleanup_run_fn()

    @classmethod
    def _run_collective_benchmark(
        cls,
        choice: ChoiceCaller,
        inputs: tuple,
        output: torch.Tensor,
        nruns: int,
        process_group,
        timeout,
    ) -> float:
        """
        Single function for benchmarking collective operations.
        Used for both warmup and actual benchmarking.

        Returns total time in milliseconds, or raises TimeoutError if any collective times out.
        """
        import torch.distributed as dist

        work = dist.barrier(group=process_group, async_op=True)
        if not work.wait(timeout):
            raise TimeoutError("Barrier timeout before benchmarking")

        torch.accelerator.synchronize()

        total_time = 0.0

        for i in range(nruns):
            torch.accelerator.synchronize()

            start_evt = torch.Event(enable_timing=True)
            end_evt = torch.Event(enable_timing=True)

            start_evt.record()
            choice.benchmark_collective(*inputs, out=output)  # type: ignore[attr-defined]
            end_evt.record()
            end_evt.synchronize()

            total_time += start_evt.elapsed_time(end_evt)

        return total_time

    @classmethod
    def benchmark_collective_choice(
        cls,
        choice: ChoiceCaller,
        autotune_args: AutotuneArgs,
    ) -> float:
        """
        Benchmark a choice for collective operations with cross-rank synchronization.
        This method ensures all ranks synchronize before benchmarking
        to get accurate measurements for distributed collective operations.

        Timeout/Error handling: If ANY rank times out or encounters an error during
        the collective operations, ALL ranks will naturally time out (since the collective
        won't complete), allowing the autotuner to fall back to the default implementation.
        """
        from datetime import timedelta

        import torch.distributed as dist

        timeout_seconds = config.collective_benchmark_timeout

        nruns = config.collective_benchmark_nruns
        nwarmup = config.inductor_default_autotune_warmup

        # Use default process group (None = all ranks)
        process_group = None

        benchmark_tensors: BenchmarkTensors = autotune_args.get_benchmark_tensors(
            cls._uses_layout_preserving_inputs(choice)
        )
        inputs, output = benchmark_tensors.unpack()
        output.zero_()

        timeout = timedelta(seconds=timeout_seconds)

        try:
            # Do n warmups
            cls._run_collective_benchmark(
                choice, inputs, output, nwarmup, process_group, timeout
            )

            # Do n actual benchmarking runs
            total_time = cls._run_collective_benchmark(
                choice, inputs, output, nruns, process_group, timeout
            )

            avg_time = total_time / nruns
            # All-reduce to get avg time across ranks
            time_tensor = torch.tensor(
                [avg_time], dtype=torch.float32, device=f"{inputs[0].device}"
            )
            work = dist.all_reduce(
                time_tensor,
                op=dist.ReduceOp.AVG,
                group=process_group,
                async_op=True,
            )
            if not work.wait(timeout):
                raise TimeoutError(
                    "All-reduce timeout when collecting benchmark results"
                )

            timing = time_tensor.item()

            log.info(
                "Collective benchmark for %s: %.6f ms",
                choice.name,
                timing,
            )

            return timing

        except Exception:
            log.warning(
                "Collective benchmark exception for choice %s. Skipping this choice.",
                getattr(choice, "name", "<unknown>"),
                exc_info=True,
            )
            return float("inf")

    @classmethod
    def benchmark_choices(
        cls,
        choices: Sequence[ChoiceCaller],
        autotune_args: AutotuneArgs,
        is_collective: bool = False,
    ) -> dict[ChoiceCaller, float]:
        """
        Benchmark a list of choices and return timing dict.
        """
        from torch._inductor.codegen.cutlass.kernel import CUTLASSTemplateCaller

        # Reorder only when CUTLASS is present: benchmark ATen/cuBLAS before
        # CUTLASS to collect valid fallback timings before any CUTLASS kernel
        # can corrupt the CUDA context (#171094)
        if any(isinstance(c, CUTLASSTemplateCaller) for c in choices):

            def choice_priority(c: ChoiceCaller) -> int:
                if isinstance(c, ExternKernelCaller):
                    return 0  # ATen/cuBLAS first
                elif isinstance(c, CUTLASSTemplateCaller):
                    return 2  # CUTLASS last
                else:
                    return 1  # Triton and others in the middle

            choices = sorted(choices, key=choice_priority)

        if is_collective:
            import torch.distributed as dist

            if not dist.is_initialized():
                log.warning(
                    "Collective op detected but distributed not initialized. "
                    "Falling back to regular benchmarking."
                )
                is_collective = False
            else:
                rank = dist.get_rank(None)  # Use default process group
                log.debug(
                    "Using collective benchmarking for %d choices on rank %d",
                    len(choices),
                    rank,
                )
        timings = {}
        for choice in choices:
            pool_exc = None
            timing = float("inf")
            try:
                try:
                    if is_collective:
                        timing = cls.benchmark_collective_choice(choice, autotune_args)
                    else:
                        timing = cls.benchmark_choice(choice, autotune_args)
                except SubprocException as e:
                    pool_exc = e
                if pool_exc is not None:
                    # Handle a compile-pool job's own exception like the in-process one.
                    raise _worker_exception(choice, pool_exc)
            except CUDACompileError:
                if not isinstance(choice, CUTLASSTemplateCaller):
                    log.exception(
                        "CUDA compilation error during autotuning. Ignoring this choice."
                    )
                timing = float("inf")
            except NotImplementedError:
                log.warning("Not yet implemented", exc_info=True)
                timing = float("inf")
            except SubgraphCompileError:
                log.exception(
                    "Subgraph benchmark compile failed during autotuning for %s. "
                    "Ignoring this choice.",
                    choice,
                )
                timing = float("inf")
            except RuntimeError as e:
                msg = str(e)
                if "invalid argument" in msg:
                    msg += "\n\nThis may mean this GPU is too small for max_autotune mode.\n\n"
                elif "illegal memory access" in msg:
                    msg += "\n\nEither error in template or triton bug.\n"
                elif "unspecified launch failure" in msg:
                    msg += "\n\nAn unrecoverable unspecified launch failure was caught during autotuning."
                    msg += "\nPlease try re-running with TORCHINDUCTOR_AUTOTUNE_IN_SUBPROC=1.\n\n"

                if isinstance(choice, CUTLASSTemplateCaller):
                    log.debug(
                        "Runtime error during autotuning: \n%s. \nIgnoring this choice.",
                        msg,
                        exc_info=True,
                    )
                else:
                    log.error(
                        "Runtime error during autotuning: \n%s. \nIgnoring this choice.",
                        msg,
                    )
                timing = float("inf")
            except AssertionError as e:
                raise AssertionError(  # noqa: B904
                    f"Incorrect result from choice {choice}\n\n{e}"
                )
            except Exception as e:
                try:
                    from triton.runtime.autotuner import OutOfResources

                    if isinstance(e, OutOfResources):
                        log.warning(e)
                        timing = float("inf")
                    else:
                        raise pool_exc or e
                except ImportError:
                    raise pool_exc or e from None

            timings[choice] = timing

            # If a collective choice failed or timed out, skip the rest of the choices
            if is_collective and not math.isfinite(timing):
                log.warning(
                    "Choice %s failed or timed out during collective benchmarking. "
                    "Stopping further benchmarking to avoid NCCL corruption.",
                    getattr(choice, "name", "<unknown>"),
                )
                timings.update({c: float("inf") for c in choices if c not in timings})
                break

            # Skip remaining CUTLASS choices after first failure (#171094)
            if not math.isfinite(timing) and isinstance(choice, CUTLASSTemplateCaller):
                has_valid_fallback = any(
                    math.isfinite(t) and not isinstance(c, CUTLASSTemplateCaller)
                    for c, t in timings.items()
                )
                if has_valid_fallback:
                    log.warning(
                        "CUTLASS choice %s failed during benchmarking. "
                        "Skipping remaining CUTLASS choices to avoid CUDA context corruption.",
                        getattr(choice, "name", "<unknown>"),
                    )
                    for c in choices:
                        if c not in timings and isinstance(c, CUTLASSTemplateCaller):
                            timings[c] = float("inf")
                    break

        return timings

    @classmethod
    def benchmark_in_current_process(
        cls,
        choices: Sequence[ChoiceCaller],
        input_nodes: list[ir.IRNode],
        layout: ir.Layout,
        input_gen_fns: dict[int, Callable[[ir.Buffer], torch.Tensor]] | None,
        hint_override: int | None = None,
        is_collective=False,
    ) -> dict[ChoiceCaller, float]:
        inputs = cls.get_inputs(
            choices, input_nodes, layout, input_gen_fns, hint_override=hint_override
        )
        return cls.benchmark_choices(
            choices,
            inputs,
            is_collective=is_collective,
        )

    @classmethod
    def benchmark_in_sub_process(
        cls,
        choices: Sequence[ChoiceCaller],
        input_nodes: list[ir.IRNode],
        layout: ir.Layout,
        input_gen_fns: dict[int, Callable[[ir.Buffer], torch.Tensor]] | None,
        hint_override: int | None = None,
    ):
        from . import autotune_process
        from .codegen.cutlass.kernel import CUTLASSTemplateCaller

        # ATen/Extern kernels are safe to benchmark in the current process.
        extern = [c for c in choices if cls._is_extern(c)]
        non_cutlass = [
            c
            for c in choices
            if not cls._is_extern(c) and not isinstance(c, CUTLASSTemplateCaller)
        ]
        cutlass = [c for c in choices if isinstance(c, CUTLASSTemplateCaller)]

        timings = cls.benchmark_in_current_process(
            extern, input_nodes, layout, input_gen_fns, hint_override=hint_override
        )
        # Order Triton before CUTLASS so valid Triton timings are collected
        # before any CUTLASS kernel can crash the subprocess (#171094)
        timings.update(autotune_process.benchmark_in_sub_process(non_cutlass + cutlass))  # type: ignore[arg-type]
        return timings

    @classmethod
    def make_benchmark_fn(
        cls,
        choices: Sequence[ChoiceCaller],
        input_nodes: list[ir.IRNode],
        layout: ir.Layout,
        input_gen_fns: dict[int, Callable[[ir.Buffer], torch.Tensor]] | None,
        hint_override: int | None = None,
        is_collective=False,
    ):
        from .codegen.cutlass.kernel import CUTLASSTemplateCaller

        if DEBUG:
            print(f"{len(choices)} tuning requests:")

        has_cutlass = any(isinstance(c, CUTLASSTemplateCaller) for c in choices)

        # Collective ops must use current process
        if is_collective:
            return functools.partial(
                cls.benchmark_in_current_process,
                input_nodes=input_nodes,
                layout=layout,
                input_gen_fns=input_gen_fns,
                hint_override=hint_override,
                is_collective=is_collective,
            )
        # CUTLASS kernels can cause sticky CUDA errors that permanently corrupt
        # the CUDA context, so always benchmark them in a subprocess (#171094)
        elif config.autotune_in_subproc or has_cutlass:
            return functools.partial(
                cls.benchmark_in_sub_process,
                input_nodes=input_nodes,
                layout=layout,
                input_gen_fns=input_gen_fns,
                hint_override=hint_override,
            )
        else:
            return functools.partial(
                cls.benchmark_in_current_process,
                input_nodes=input_nodes,
                layout=layout,
                input_gen_fns=input_gen_fns,
                hint_override=hint_override,
            )

    @staticmethod
    def prescreen_choices(
        choices: list[ChoiceCaller],
        name: str,
        inputs_key: str,
        prescreen_cache: dict[str, OrderedSet[str]],
    ) -> list[ChoiceCaller]:
        """
        Figure out what choices need to be prescreened before autotuning with runtime
        params.

        Prescreening is a process of reducing the number of autotuning for choices with
        runtime params via a two stage autotuning process. First, we fix a set of runtime
        params (here we use swizzle=2) and run autotuning to get a set of candidates.
        Then, we run autotuning again with the candidates and the full set of runtime
        params.

        Since have the concept of runtime params, we need to differentiate between
        choice's hash_key and choice's kernel_hash_key. The former includes information
        like runtime params, while the latter does not. prescreen_cache, if exists, stores
        the set of hash_key that should win the prescreening.

        Right now, only CUTLASS choices have runtime params.
        """
        # Create a cache key for prescreening results
        prescreen_key = f"{name}:{inputs_key}"

        # Check if we have cached prescreening results (prescreen_winners)
        if prescreen_key in prescreen_cache:
            prescreen_winners = [
                choice
                for choice in choices
                if choice.hash_key() in prescreen_cache[prescreen_key]
            ]
            return prescreen_winners

        # prescreen cutlass
        from .codegen.cutlass.kernel import CUTLASSTemplateCaller

        candidates = []
        if (
            config.cutlass.cutlass_prescreening
            and len(config.cutlass.cutlass_max_profiling_swizzle_options) > 1
        ):
            candidates.extend(
                [
                    c
                    for c in choices
                    if isinstance(c, CUTLASSTemplateCaller)
                    # hardcoded to only look at swizzle=2
                    if c.info_dict().get("swizzle") == "2"
                ]
            )

        # skip prescreening if the number of candidates is too small
        if len(candidates) < 10:
            return []

        # Include ATen in prescreening as fallback (#171094)
        extern_choices = [c for c in choices if isinstance(c, ExternKernelCaller)]
        candidates = extern_choices + candidates

        return candidates  # type: ignore[return-value]

    @staticmethod
    def prune_choices_postscreen(
        choices: list[ChoiceCaller],
        candidate_timings: dict[ChoiceCaller, float],
        name: str,
        inputs_key: str,
        prescreen_cache: dict[str, OrderedSet[str]],
    ) -> list[ChoiceCaller]:
        """
        Prune the choices after prescreening.
        """
        from .codegen.cutlass.kernel import CUTLASSTemplateCaller

        prescreen_key = f"{name}:{inputs_key}"

        # Check if we have cached postscreen results
        if prescreen_key in prescreen_cache:
            # candidate_timings are from choices that have won prescreening already
            winner_kernel_hashes = [
                candidate.kernel_hash_key() for candidate in candidate_timings
            ]

            pruned_choices = [
                choice
                for choice in choices
                if not isinstance(choice, CUTLASSTemplateCaller)
                or choice.kernel_hash_key() in winner_kernel_hashes
            ]
            return pruned_choices

        log.debug("Before pruning using prescreening timings, %d choices", len(choices))
        sorted_candidates = sorted(
            candidate_timings.keys(), key=lambda choice: candidate_timings[choice]
        )

        # Print prescreening timings
        if (
            candidate_timings
            and PRINT_AUTOTUNE
            and config.autotune_num_choices_displayed != 0
        ):
            n = config.autotune_num_choices_displayed
            top_k = sorted_candidates[:n]
            best = top_k[0]
            best_time = candidate_timings[best]

            lines = ["PRESCREENING CANDIDATE TIMINGS"]
            for choice in top_k:
                result = candidate_timings[choice]
                if result:
                    lines.append(
                        f"  {choice.name} {result:.4f} ms {best_time / result:.1%} {choice.description}"
                    )
                else:
                    lines.append(
                        f"  {choice.name} {result:.4f} ms <DIVIDED BY ZERO ERROR>"
                    )

            log.info("\n".join(lines))
        num_to_keep = max(int(math.sqrt(len(choices)) / 4), 8)

        # prune choices based on prescreening timings
        candidates_to_prune = OrderedSet(
            candidate.kernel_hash_key() for candidate in sorted_candidates[num_to_keep:]
        )
        winner_hashes: OrderedSet[str] = OrderedSet()
        for candidate in sorted_candidates[:num_to_keep]:
            if candidate_timings[candidate] == float("inf"):
                candidates_to_prune.add(candidate.kernel_hash_key())
            else:
                winner_hashes.add(candidate.hash_key())
                if isinstance(candidate, CUTLASSTemplateCaller):
                    candidate.bmreq.ensure_dll_loaded()

        pruned_choices = [
            choice
            for choice in choices
            if choice.kernel_hash_key() not in candidates_to_prune  # type: ignore[attr-defined]
        ]

        # Cache the hash_key of winners of prescreening
        prescreen_cache[prescreen_key] = winner_hashes

        log.debug(
            "After pruning using prescreening timings, %d choices", len(pruned_choices)
        )
        return pruned_choices

    @staticmethod
    def maybe_log_mm_results(
        name: str, input_nodes: list[ir.IRNode], timings: dict[ChoiceCaller, float]
    ) -> None:
        """Log matrix multiplication autotuning results."""
        mm_filename = get_mm_log_filename()
        if not mm_filename:
            return

        # Classify operation to ensure it's actually an MM operation
        choices_list = list(timings.keys())
        operation_type = _classify_kernel_operation(name, choices_list, input_nodes)
        if operation_type != "mm":
            return

        if len(input_nodes) < 2:
            return

        M, K = input_nodes[-2].get_size()[:2]
        N = input_nodes[-1].get_size()[-1]

        def get_choice_info(choice):
            if isinstance(choice, ExternKernelCaller):
                return {"type": "cublas", "time": timings[choice]}

            if isinstance(choice, TritonTemplateCaller):
                info = choice.info_dict()
                tile = info["tile_shape"]

                tile_vals = eval(tile)  # type: ignore[arg-type]
                BLOCK_M = tile_vals[0]
                BLOCK_K = tile_vals[1]
                BLOCK_N = tile_vals[2]

                return {
                    "type": "triton",
                    "time": timings[choice],
                    "BLOCK_M": BLOCK_M,
                    "BLOCK_K": BLOCK_K,
                    "BLOCK_N": BLOCK_N,
                    "num_stages": info["num_stages"],
                    "num_warps": info["num_warps"],
                    "waves_per_eu": info.get("waves_per_eu", 0),
                    "matrix_instr_nonkdim": info.get("matrix_instr_nonkdim", 0),
                    "kpack": info.get("kpack", 2),
                }
            return None

        out_dict = {
            str((M, K, N)): [get_choice_info(choice) for choice in timings],
            "kernel_type": name,
        }

        append_to_log(mm_filename, out_dict)

    @staticmethod
    def maybe_log_conv_results(
        name: str, input_nodes: list[ir.IRNode], timings: dict[ChoiceCaller, float]
    ) -> None:
        """Log convolution autotuning results."""
        conv_filename = get_conv_log_filename()
        if not conv_filename:
            return

        # Classify operation to ensure it's actually a conv operation
        choices_list = list(timings.keys())
        operation_type = _classify_kernel_operation(name, choices_list, input_nodes)
        if operation_type != "conv":
            return

        if len(input_nodes) < 2:
            return

        x_size = input_nodes[0].get_size()
        w_size = input_nodes[1].get_size()

        def get_conv_choice_info(choice):
            if choice not in timings:
                return None
            info = choice.info_dict()

            # Start with timing and backend type
            result = {
                "time": timings[choice],
                "backend": info.get("backend", "unknown"),
            }

            # Add all parameters from info_dict
            for key, value in info.items():
                if key != "backend":  # Already added
                    # Convert non-serializable types to strings
                    try:
                        import json

                        json.dumps(value)  # Test if serializable
                        result[key] = value
                    except (TypeError, ValueError):
                        result[key] = str(value)

            return result

        out_dict = {
            "input_shape": str(x_size),
            "weight_shape": str(w_size),
            "choices": [
                get_conv_choice_info(choice)
                for choice in timings
                if get_conv_choice_info(choice) is not None
            ],
            "kernel_type": name,
        }

        append_to_log(conv_filename, out_dict)

    @staticmethod
    def get_flex_attention_choice_info(
        choice: ChoiceCaller, timings: dict[ChoiceCaller, float]
    ) -> dict[str, Any]:
        if isinstance(choice, torch._inductor.select_algorithm.ExternKernelCaller):
            return {"type": "extern", "time": timings[choice]}

        if not isinstance(
            choice, torch._inductor.select_algorithm.TritonTemplateCaller
        ):
            raise AssertionError(
                f"expected choice to be TritonTemplateCaller, got {type(choice)}"
            )

        info = choice.info_dict()
        result = {
            "type": "triton",
            "time": timings[choice],
        }

        for key in AlgorithmSelectorCache.FLEX_ATTENTION_TUNABLE_KEYS:
            if key in info:
                # pyrefly: ignore [unsupported-operation]
                result[key] = info[key]

        return result

    @staticmethod
    def _flex_attention_log_dim(dim: int | torch.SymInt | sympy.Expr) -> int:
        if isinstance(dim, torch.SymInt):
            dim = dim.node.expr

        if type(dim) is int or isinstance(dim, sympy.Integer):
            return int(dim)

        if isinstance(dim, sympy.Expr):
            return V.graph.sizevars.optimization_hint(dim)

        raise TypeError(
            f"Unexpected flex attention log dimension type {type(dim).__name__}: {dim}"
        )

    @staticmethod
    def _flex_attention_log_shape(
        size: Sequence[int | torch.SymInt | sympy.Expr],
    ) -> str:
        dims = [AlgorithmSelectorCache._flex_attention_log_dim(dim) for dim in size]
        return f"[{', '.join(map(str, dims))}]"

    @staticmethod
    def maybe_log_flex_attention_results(
        name: str, input_nodes: list[ir.IRNode], timings: dict[ChoiceCaller, float]
    ) -> None:
        """Log flex attention autotuning choices when logging is enabled."""
        flex_attention_filename = get_flex_attention_log_filename()
        # Support both flex_attention and flex_decoding
        if not flex_attention_filename or (
            "flex_attention" not in name and "flex_decoding" not in name
        ):
            return

        if len(input_nodes) < 3:
            return

        query_size = input_nodes[0].get_size()
        key_size = input_nodes[1].get_size()
        value_size = input_nodes[2].get_size()

        # Handle both 4D (forward/backward) and 5D (decode) tensor formats
        # 4D: [B, H, seq_len, head_dim]
        # 5D: [B, H, 1, 1, head_dim] (decode mode has extra dimension)
        if len(query_size) == 5:
            # Decode mode with 5D tensors
            B = query_size[0]
            Hq = query_size[1]
            # query_size[2] and query_size[3] are both 1 for decode
            seq_len_q = query_size[2]  # This will be 1
            qk_head_dim = query_size[4]  # Head dim is at index 4 for 5D
            Hkv = key_size[1]
            seq_len_kv = key_size[2]
            v_head_dim = value_size[4] if len(value_size) == 5 else value_size[3]
        else:
            # Forward/backward mode with 4D tensors
            B = query_size[0]
            Hq = query_size[1]
            seq_len_q = query_size[2]
            qk_head_dim = query_size[3]
            Hkv = key_size[1]
            seq_len_kv = key_size[2]
            v_head_dim = value_size[3]

        kernel_type = (
            "backward"
            if "backward" in name
            else ("decode" if "decoding" in name else "forward")
        )

        # Create shape info dictionary
        shape_info = {
            "kernel_type": kernel_type,
            "B": AlgorithmSelectorCache._flex_attention_log_dim(B),
            "Hq": AlgorithmSelectorCache._flex_attention_log_dim(Hq),
            "Hkv": AlgorithmSelectorCache._flex_attention_log_dim(Hkv),
            "seq_len_q": AlgorithmSelectorCache._flex_attention_log_dim(seq_len_q),
            "seq_len_kv": AlgorithmSelectorCache._flex_attention_log_dim(seq_len_kv),
            "qk_head_dim": AlgorithmSelectorCache._flex_attention_log_dim(qk_head_dim),
            "v_head_dim": AlgorithmSelectorCache._flex_attention_log_dim(v_head_dim),
        }

        sorted_choices = sorted(timings, key=timings.__getitem__)

        # Include shape info in each choice
        choices_with_shapes = []
        for choice in sorted_choices:
            choice_info = AlgorithmSelectorCache.get_flex_attention_choice_info(
                choice, timings
            )
            # Merge shape info with choice info
            choice_info.update(shape_info)
            choices_with_shapes.append(choice_info)

        out_dict = {
            "query_shape": AlgorithmSelectorCache._flex_attention_log_shape(query_size),
            "key_shape": AlgorithmSelectorCache._flex_attention_log_shape(key_size),
            "value_shape": AlgorithmSelectorCache._flex_attention_log_shape(value_size),
            "kernel_type": kernel_type,
            "choices": choices_with_shapes,
        }
        append_to_log(flex_attention_filename, out_dict)

    @staticmethod
    def log_results(
        name: str,
        input_nodes: list[ir.IRNode],
        timings: dict[ChoiceCaller, float],
        elapse: float,
        precompile_elapse: float,
        prescreening_elapse: float | None = None,
        hint_override: int | None = None,
        is_collective: bool = False,
    ):
        """Log the autotuning results, currently only handles mm and flex. Log Collective op autotuning result"""
        if is_collective and timings:
            import torch.distributed as dist

            # Only rank 0 logs to avoid duplicate logs
            rank = dist.get_rank() if dist.is_initialized() else 0
            if rank == 0:
                best_choice = min(timings, key=timings.__getitem__)
                log.warning("[COLLECTIVE AUTOTUNING] All timings:")
                for c, t in sorted(timings.items(), key=lambda x: x[1]):
                    choice_name = getattr(c, "name", str(c))
                    log.warning(
                        "  - %s: %.6f ms %s",
                        choice_name,
                        t if math.isfinite(t) else float("inf"),
                        "← SELECTED" if c == best_choice else "",
                    )

        V.debug.log_autotuning_results(
            name, input_nodes, timings, elapse, precompile_elapse, prescreening_elapse
        )
        if not (config.max_autotune or config.max_autotune_gemm) or not PRINT_AUTOTUNE:
            return

        sizes = ", ".join(
            [
                "x".join(
                    map(
                        str,
                        V.graph.sizevars.optimization_hints_with_override(
                            n.get_size(),
                            hint_override=hint_override,
                        ),
                    )
                )
                for n in input_nodes
            ]
        )

        strides = ", ".join(
            [str(get_strides_with_layout_constraints(n)) for n in input_nodes]
        )
        dtypes = ", ".join([str(n.get_dtype()) for n in input_nodes])
        if config.autotune_num_choices_displayed == 0:
            return

        # when autotune_num_choices_displayed is None, [:None] means all
        n = config.autotune_num_choices_displayed
        top_k = sorted(timings, key=timings.__getitem__)[:n]

        best = top_k[0]

        # Log autotuning results for each operation type
        AlgorithmSelectorCache.maybe_log_mm_results(name, input_nodes, timings)
        AlgorithmSelectorCache.maybe_log_conv_results(name, input_nodes, timings)
        AlgorithmSelectorCache.maybe_log_flex_attention_results(
            name, input_nodes, timings
        )

        best_time = timings[best]
        sys.stderr.write(f"AUTOTUNE {name}({sizes})\n")
        sys.stderr.write(f"strides: {strides}\n")
        sys.stderr.write(f"dtypes: {dtypes}\n")

        for choice in top_k:
            result = timings[choice]
            if result:
                kernel_description = choice.description
                sys.stderr.write(
                    f"  {choice.name} {result:.4f} ms {best_time / result:.1%} {kernel_description}\n"
                )
            else:
                sys.stderr.write(
                    f"  {choice.name} {result:.4f} ms <DIVIDED BY ZERO ERROR>\n"
                )

        autotune_type_str = (
            "SubProcess" if config.autotune_in_subproc else "SingleProcess"
        )
        prescreening_msg = (
            f" and {prescreening_elapse:.4f} seconds prescreening"
            if prescreening_elapse is not None
            else ""
        )
        sys.stderr.write(
            f"{autotune_type_str} AUTOTUNE benchmarking takes {elapse:.4f} seconds and {precompile_elapse:.4f}"
            f" seconds precompiling for {len(timings)} choices"
            + prescreening_msg
            + "\n"
        )

    @staticmethod
    def benchmark_example_value(node, hint_override: int | None = None):
        """
        Convert an ir.Buffer into a concrete torch.Tensor we can use for
        benchmarking.
        """
        if isinstance(node, ir.Layout):
            node = ir.Buffer(name="fake", layout=node)
        # triton templates want the base tensor.
        # Preserve the original dtype before unwrapping, since dtype views
        # (e.g. uint8 -> float4_e2m1fn_x2) would be lost by unwrap_view.
        original_dtype = node.get_dtype()
        # Read before unwrapping: the view's offset is relative to the buffer
        # being unwrapped away, and unwrap_view would drop it.
        view_offset = V.graph.sizevars.optimization_hint_with_override(
            node.get_layout().offset,
            hint_override=hint_override,
        )
        # The kernel indexes the whole view, which reaches past the buffer for a
        # positive offset, so size the fake input for the view's span as well.
        view_span = torch._prims_common.compute_required_storage_length(
            V.graph.sizevars.optimization_hints_with_override(
                node.get_size(),
                hint_override=hint_override,
            ),
            V.graph.sizevars.optimization_hints_with_override(
                get_strides_with_layout_constraints(node),
                hint_override=hint_override,
            ),
            0,
        )
        if isinstance(node, ir.BaseView):
            node = node.unwrap_view()

        # Inplace padding may reinterpret a tensor to a larger tensor if the
        # stride is large enough. The V.graph.get_allocation_size takes this into account.
        # So we need call as_strided in the end to 'view' the tensor with the correct
        # sizes/strides
        result = AlgorithmSelectorCache.generate_example_value(
            V.graph.sizevars.optimization_hints_with_override(
                node.get_size(),
                hint_override=hint_override,
            ),
            V.graph.sizevars.optimization_hints_with_override(
                get_strides_with_layout_constraints(node),
                hint_override=hint_override,
            ),
            node.get_device(),
            node.get_dtype(),
            V.graph.sizevars.optimization_hint_with_override(
                node.layout.offset,
                hint_override=hint_override,
            ),
            V.graph.sizevars.optimization_hints_with_override(
                V.graph.get_allocation_size(node),
                hint_override=hint_override,
            ),
            view_offset,
            view_span,
        )
        # Restore dtype if it was lost by unwrapping a dtype view
        if result.dtype != original_dtype:
            result = result.view(original_dtype)
        return result

    @staticmethod
    def generate_example_value(
        size,
        stride,
        device,
        dtype,
        extra_size,
        allocation_size=None,
        view_offset=0,
        view_span=None,
    ):
        # Named for rand_strided, which the generated code calls positionally.
        reserve = size if allocation_size is None else allocation_size
        reserve_span = torch._prims_common.compute_required_storage_length(
            reserve, stride, 0
        )
        if view_span is None:
            # No separate view: the kernel indexes the buffer itself.
            view_span = torch._prims_common.compute_required_storage_length(
                size, stride, 0
            )
        # A negative view_offset reaches before the buffer and cannot be given
        # to as_strided, so place the data pointer that much further in.
        shift = max(0, -view_offset)
        # The kernel can index both the buffer and the whole view, so the
        # storage holds shift elements in front of the data pointer and then
        # whichever of the two reaches further past it. A negative extra_size
        # means the buffer has no leading region, not that it needs less of one.
        backing_size = max(extra_size, 0) + shift + max(reserve_span, view_span)
        # rand_strided allocates reserve_span + extra_size, and only pads behind,
        # so the view's room in front of the buffer is requested as padding.
        pad_after = backing_size - reserve_span
        # preserve rng states to avoid the rand_strided call below changes
        # the rng states for the real model code.
        # Triton codegen relies on rand_strided filling non-float tensors with
        # zeros (see TritonKernel._is_zero_in_autotune_block).
        with preserve_rng_state():
            return rand_strided(
                reserve,
                stride,
                device=device,
                dtype=dtype,
                extra_size=pad_after,
            ).as_strided(size, stride, shift)

    @staticmethod
    def key_of(node):
        """
        Extract the pieces of an ir.Buffer that we should invalidate cached
        autotuning results on.
        """
        sizevars = V.graph.sizevars
        return (
            node.get_device().type,
            str(node.get_dtype()),
            *sizevars.optimization_hints(node.get_size()),
            *V.graph.sizevars.optimization_hints(
                get_strides_with_layout_constraints(node)
            ),
            sizevars.optimization_hint(node.get_layout().offset),
        )

    def add_feedback_saver(self, fn: FeedbackFunction):
        self.feedback_saver_fns.append(fn)

    def clear_feedback_savers(self):
        self.feedback_saver_fns = []

    def add_preprocessing_fn(self, fn: PreprocessingFunction):
        self.preprocessing_fns.append(fn)

    def clear_preprocessing_fns(self, clear_defaults: bool = False):
        """Clear preprocessing functions.

        Args:
            clear_defaults: If True, clears all functions including defaults.
                           If False, clears only user-added functions and re-registers defaults.
        """
        self.preprocessing_fns.clear()
        if not clear_defaults:
            self._register_default_preprocessing_fns()


_ALGORITHM_SELECTOR_CACHE: AlgorithmSelectorCache | None = None


def get_algorithm_selector_cache() -> AlgorithmSelectorCache:
    """Get the global algorithm selector cache, creating it if it doesn't exist."""
    global _ALGORITHM_SELECTOR_CACHE
    if _ALGORITHM_SELECTOR_CACHE is None:
        _ALGORITHM_SELECTOR_CACHE = AlgorithmSelectorCache()
    return _ALGORITHM_SELECTOR_CACHE


def autotune_select_algorithm(*args, **kwargs):
    cache = get_algorithm_selector_cache()

    if "return_multi_template" not in kwargs:
        kwargs["return_multi_template"] = (
            torch._inductor.config.benchmark_template_fusion
            or torch._inductor.config.pipeline_max_autotune_gemm
        )

    if "precompilation_timeout_seconds" not in kwargs:
        kwargs["precompilation_timeout_seconds"] = config.precompilation_timeout_seconds

    return cache(*args, **kwargs)


def add_feedback_saver(
    fn: FeedbackFunction,
):
    cache = get_algorithm_selector_cache()
    cache.add_feedback_saver(fn)


def clear_feedback_savers():
    """Clear all feedback saver functions."""
    cache = get_algorithm_selector_cache()
    cache.clear_feedback_savers()


def add_preprocessing_fn(
    fn: PreprocessingFunction,
):
    """Add a preprocessing function to be applied to choices before autotuning.

    Preprocessing functions are called sequentially in the order they were registered,
    with each function receiving the output of the previous one. They can filter,
    reorder, transform, or modify the list of choices in any way.

    Args:
        fn: A function that takes a list of ChoiceCaller objects and returns
            a modified list of ChoiceCaller objects.

    Example:
        def my_filter(choices):
            # Filter out choices with certain names
            return [c for c in choices if 'slow' not in c.name.lower()]

        add_preprocessing_fn(my_filter)
    """
    cache = get_algorithm_selector_cache()
    cache.add_preprocessing_fn(fn)


def clear_preprocessing_fns(clear_defaults: bool = False):
    """Clear preprocessing functions at module level.

    Args:
        clear_defaults: If True, clears all functions including defaults.
                       If False, clears only user-added functions and re-registers defaults.
    """
    cache = get_algorithm_selector_cache()
    cache.clear_preprocessing_fns(clear_defaults)


def realize_inputs(*args):
    if len(args) == 1:
        realized = ir.ExternKernel.realize_input(args[0])
        # Shape scalars are represented as scalar IR, e.g. ShapeAsConstantBuffer.
        # Tensor layout constraints such as stride-1 only apply to tensor IR.
        if not realized.has_tensor_output():
            return realized
        return ir.ExternKernel.require_stride1(realized)
    return [realize_inputs(x) for x in args]


def should_use_layout_constraints(node):
    # View has its own fixed layout that is not constrained
    if (
        getattr(node, "layout", None) is not None
        and not isinstance(node, ir.ReinterpretView)
        and not isinstance(node.get_layout(), ir.NonOwningLayout)
        and node.get_name() in V.graph.buffer_layout_constraints
    ):
        return True
    return False


def get_strides_with_layout_constraints(node):
    if should_use_layout_constraints(node):
        return V.graph.buffer_layout_constraints[node.get_name()].stride
    return node.get_stride()


class SymbolicGridFn:
    """
    Wrapper around a grid function that allows either int or sympy inputs.

        @SymbolicGridFn
        def grid(x, meta, *, cdiv):
            return cdiv(x, meta["BLOCK_X"])
    """

    def __init__(self, fn: Callable[..., tuple[Any, Any, Any]]):
        self.fn = fn
        self.kwargs_int = {}
        self.kwargs_sym = {}
        params = inspect.signature(fn).parameters
        for name, fn_sym, fn_int in [
            ("cdiv", CeilDiv, ceildiv),
            ("min", Min, min),
            ("max", Max, max),
        ]:
            if name in params:
                self.kwargs_int[name] = fn_int
                self.kwargs_sym[name] = fn_sym

    def __call__(self, *args, **kwargs) -> tuple[int, int, int]:
        return self.fn(*args, **kwargs, **self.kwargs_int)

    def sympy_call(self, *args, **kwargs):
        return self.fn(*args, **kwargs, **self.kwargs_sym)


def _autotune_metadata(input_nodes):
    """Helper function to extract autotune metadata from input nodes."""
    return {
        "autotune_strides": ", ".join([str(n.get_stride()) for n in input_nodes]),
        "autotune_dtypes": ", ".join([str(n.get_dtype()) for n in input_nodes]),
        "autotune_shape": ", ".join(
            ["x".join(map(str, n.get_size())) for n in input_nodes]
        ),
        "autotune_offset": ", ".join([str(n.get_layout().offset) for n in input_nodes]),
        # TODO(coconutruben): replace this with taking KernelInputs as the
        # argument, and extracting those out there directly
        "autotune_strides_hinted": ", ".join(
            [
                str(V.graph.sizevars.optimization_hints(n.get_stride()))
                for n in input_nodes
            ]
        ),
        "autotune_shape_hinted": ", ".join(
            [
                "x".join(
                    map(
                        str,
                        V.graph.sizevars.optimization_hints(n.get_size()),
                    )
                )
                for n in input_nodes
            ]
        ),
    }


def _log_autotune_choices_stats(
    event_name: str, timings: dict[ChoiceCaller, float]
) -> None:
    """Helper function to extract autotune metadata from benchmark results."""
    if not timings:
        return None

    metadata: dict[str, int | float | str] = {
        "num_choices": len(timings),
        "num_triton_choices": len(
            [c for c in timings if isinstance(c, TritonTemplateCaller)]
        ),
    }

    sorted_choices = sorted(timings, key=timings.__getitem__)
    best_choice = sorted_choices[0]
    metadata["best_kernel"] = best_choice.name
    if best_choice.description:
        metadata["best_kernel_desc"] = best_choice.description
    metadata["best_time"] = timings[best_choice]

    best_triton_pos = next(
        (
            i
            for i, choice in enumerate(sorted_choices)
            if isinstance(choice, TritonTemplateCaller)
        ),
        None,
    )
    if best_triton_pos is not None:
        metadata["best_triton_pos"] = best_triton_pos
        best_triton_kernel = sorted_choices[best_triton_pos]
        if best_triton_pos != 0:
            metadata["best_triton_time"] = timings[best_triton_kernel]
            metadata["best_triton_kernel"] = best_triton_kernel.name
            if best_triton_kernel.description:
                metadata["best_triton_kernel_desc"] = best_triton_kernel.description

    payload = json.dumps(metadata)
    get_chromium_event_logger().add_event_data(
        event_name, autotune_choices_stats=payload
    )
    sys.stderr.write(f"Autotune Choices Stats:\n{payload}\n")


def _log_autotune_exceptions(
    exceptions: list[tuple[ChoiceCaller, BaseException]],
) -> None:
    """Log autotune exceptions to chromium event logger."""
    if not exceptions:
        return

    try:
        pt2_compile_substack = get_chromium_event_logger().get_pt2_compile_substack()
        if not pt2_compile_substack:
            return

        current_event = pt2_compile_substack[-1]
        if not current_event.endswith("_template_precompiling"):
            return

        exception_details = []
        for choice, exc in exceptions:
            try:
                choice_type = (
                    "triton" if isinstance(choice, TritonTemplateCaller) else "other"
                )
                data = {
                    "choice_type": choice_type,
                    "choice": choice.description,
                    "exception_message": str(exc),
                }

                exc_type_match = re.search(r"(\w+):", str(exc))
                if exc_type_match:
                    data["exception"] = exc_type_match.group(1)

                if "OutOfMemoryError" in str(exc):
                    required_match = re.search(r"Required: (\d+)", str(exc))
                    if required_match:
                        data["required_memory"] = required_match.group(1)

                    limit_match = re.search(r"Hardware limit:\s*(\d+)", str(exc))
                    if limit_match:
                        data["hardware_limit"] = limit_match.group(1)

                exception_details.append(data)
            except Exception:
                # Don't let logging errors break the main flow
                continue

        if exception_details:
            metadata = json.dumps({"exceptions": exception_details})
            get_chromium_event_logger().try_add_event_data(
                current_event, metadata=metadata
            )
    except Exception:
        # Silently ignore logging errors to avoid breaking autotune
        pass


# ensure lowering is imported so that `extern_kernels.*` is populated
from . import lowering  # noqa: F401
