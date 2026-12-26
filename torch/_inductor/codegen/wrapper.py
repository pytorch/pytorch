# mypy: allow-untyped-defs
from __future__ import annotations

import ast
import collections
import contextlib
import dataclasses
import dis
import functools
import inspect
import logging
import operator
import os
import re
import secrets
import sys
import tempfile
import textwrap
from collections.abc import Callable, Iterator
from itertools import chain, count
from typing import Any, cast, Literal, Protocol, TYPE_CHECKING

import sympy
from sympy import Expr

import torch
import torch._ops
import torch.utils._pytree as pytree
from torch import dtype as torch_dtype
from torch._dynamo.utils import counters, dynamo_timed, get_debug_dir
from torch._inductor.codegen.debug_utils import DebugPrinterManager
from torch._inductor.codegen.multi_kernel import MultiKernelState
from torch._inductor.runtime.runtime_utils import cache_dir
from torch._library.opaque_object import get_opaque_obj_repr, is_opaque_constant_type
from torch._logging import trace_structured
from torch.fx.experimental._size_hinting import consistent_hints, ConsistentHintState
from torch.fx.experimental.proxy_tensor import (
    _coor_check_current_accelerator,
    _coor_current_accelerator,
    _coor_enabled,
)
from torch.fx.experimental.symbolic_shapes import (
    CallMethodKey,
    ConvertIntKey,
    DivideByKey,
    resolve_unbacked_bindings,
    SymTypes,
)
from torch.fx.node import _get_qualified_name
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import CleanDiv, Max, Min
from torch.utils._sympy.singleton_int import SingletonInt
from torch.utils._sympy.symbol import symbol_is_type, SymT
from torch.utils._triton import get_triton_constexpr_function_type

from .. import async_compile, config, debug as inductor_debug, ir
from ..codecache import get_hash, output_code_log
from ..ir import IRNode, ReinterpretView
from ..runtime import triton_heuristics
from ..runtime.hints import KERNEL_CONFIGS_NAME
from ..runtime.namedtuple_helpers import namedtuple_type
from ..stream_constants import DEFAULT_STREAM, DEFAULT_STREAM_IDX, STREAM_NAME_TEMPLATE
from ..stream_utils import (
    COOR_DEVICE_IDX_VAR,
    coor_device_str,
    get_raw_stream_name,
    get_stream_name,
)
from ..utils import (
    cache_on_self,
    DeferredLineBase,
    DelayReplaceLine,
    get_benchmark_name,
    get_constexpr_repr_children,
    get_dtype_size,
    get_importable_constexpr_types,
    GPU_ALIGN_BYTES,
    IndentedBuffer,
    is_codegen_graph_partition_subgraph,
    is_gpu,
    LineContext,
    make_codegen_buffer,
    sanitize_constexpr_for_repr,
    sympy_product,
    sympy_str,
    sympy_subs,
    triton_version_uses_attrs_dict,
)
from ..virtualized import V
from .common import (
    ArgName,
    CodeGen,
    DeferredLine,
    PythonPrinter,
    WorkspaceArg,
    WorkspaceZeroMode,
)
from .cpp_utils import cexpr
from .custom_extern_kernel_codegen import CUSTOM_EXTERN_KERNEL_CODEGEN
from .triton_utils import (
    config_of,
    should_unwrap_unspec_arg,
    signature_to_meta,
    triton_meta_device_props,
)


if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence
    from types import BuiltinFunctionType, FunctionType

    import triton

    from ..graph import GraphLowering
    from ..ir import ExternKernel
    from ..runtime.hints import TritonMeta
    from ..scheduler import BaseSchedulerNode
    from .wrapper_fxir import FxConverter


log = logging.getLogger(__name__)

# The autotune block's dict of whether each kernel it keeps at its first config would
# have had a config choice to make.
KEPT_KERNELS_HAD_CHOICES = "kept_kernels_had_choices"

pexpr = PythonPrinter().doprint


def _constant_offload_targets(
    device: torch.device,
) -> tuple[list[tuple[Any, int]], int]:
    """Unique storages backing the graph constants on `device`.

    Deduped by data pointer: constants are deduplicated by value, so several
    names can share one storage and offloading per name would copy the same
    bytes repeatedly. Constants can span devices (see
    GraphLowering.constant_name), so only one device's are taken.

    Non-resizable storages are excluded. resize_ raises on them even for a
    zero-size resize, and discovering that mid-free would leave earlier
    constants already freed.
    """
    targets: list[tuple[Any, int]] = []
    seen: OrderedSet[int] = OrderedSet()
    for tensor in V.graph.constants.values():
        if not isinstance(tensor, torch.Tensor) or tensor.device != device:
            continue
        storage = tensor.untyped_storage()
        ptr, nbytes = storage.data_ptr(), storage.nbytes()
        if ptr == 0 or nbytes == 0 or ptr in seen or not storage.resizable():
            continue
        seen.add(ptr)
        targets.append((storage, nbytes))
    return targets, sum(nbytes for _, nbytes in targets)


@contextlib.contextmanager
def _constants_offloaded_to_disk() -> Iterator[None]:
    """Free the graph constants from device memory across the autotune block.

    The block benchmarks kernels against freshly generated random tensors and
    reads only size/stride/dtype/device off the constants, so their bytes are
    not needed while it runs. They are parked in an mmap'd file rather than
    anonymous host memory: file-backed pages are clean page cache the kernel can
    evict and re-read, where anonymous pages are reclaimable only to swap and
    have been observed to drive an OOM kill on an already memory-heavy lowering.
    """
    state = None

    # autotune_at_compile_time is reachable from plain JIT compile too, but the
    # reasoning here -- that constant values are only needed until AOTI
    # serialization reads them back -- is specific to AOT, as is the config this
    # is gated on. Constants can span devices; spill only the one being lowered
    # for, so the capacity the fraction is measured against matches what is freed.
    # Read `current_device` rather than get_current_device_or_throw(): it is set
    # only while codegen'ing a device-specific kernel, so a graph can reach here
    # with none set -- the cpp_wrapper path does. That means there is nothing to
    # offload, not that something is wrong.
    device = V.graph.current_device
    if (
        device is not None
        and device.type != "cpu"
        and V.graph.aot_mode
        # The constant-folding subgraph has no kernels to autotune and no
        # allocator growth to relieve, so spilling it is pure wall clock.
        and not V.graph.is_const_graph
    ):
        targets, total = _constant_offload_targets(device)
        fraction = config.aot_inductor.autotune_offload_constants_min_device_fraction
        if targets and total >= fraction * torch.accelerator.get_memory_info(device)[1]:
            state = _spill_constants(targets, total)

    try:
        yield
    finally:
        # Captured before the restore's own handler, which would otherwise
        # overwrite what sys.exc_info() reports.
        block_failed = sys.exc_info()[0] is not None
        if state is not None:
            try:
                _restore_constants(*state)
            except Exception as exc:
                # The spill file is the only copy of these bytes, and a partial
                # restore leaves some constants at size zero -- codegen would then
                # emit silently wrong results rather than fail. Nothing can
                # recover that, so surface it as a clear fatal error instead of
                # letting a bare exception escape the finally block.
                log.exception(
                    "Failed to restore %d offloaded constant storages to device",
                    len(state[0]),
                )
                # Raising here when the block itself already failed would
                # bury the original cause. A partial restore is still fatal, but
                # the in-flight exception is the one worth surfacing.
                if not block_failed:
                    raise RuntimeError(
                        "Graph constants could not be restored to device after "
                        "the autotune offload; the graph is no longer usable"
                    ) from exc


def _spill_constants(
    targets: list[tuple[Any, int]], total: int
) -> tuple[list[tuple[Any, int]], list[int], Any] | None:
    """Copy constants into an mmap'd file and free their device storage.

    Returns None if the copy could not be completed, in which case no device
    storage has been freed and lowering proceeds unchanged.

    The free loop is deliberately outside that handler. Once a storage has been
    resized away the spill file is the only copy, so a failure there has to
    restore rather than report -- returning None would leave the caller with no
    state to restore from.
    """
    # Not tempfile.gettempdir(): /tmp is tmpfs on many hosts, which would make
    # the mapping anonymous RAM and defeat the point of spilling to disk.
    path = os.path.join(
        cache_dir(), f"inductor_const_spill_{os.getpid()}_{id(V.graph)}"
    )
    backing = None
    offsets = []
    try:
        with dynamo_timed("offload_constants_spill", log_pt2_compile_event=True):
            backing = torch.UntypedStorage.from_file(path, shared=True, nbytes=total)
            # Unlink while the mapping holds the inode. The bytes stay readable
            # and the space is reclaimed on process exit by any route, including
            # the SIGKILL under which cleanup code would never run.
            os.unlink(path)
            offset = 0
            # Copy everything before freeing anything, so a failure here leaves
            # every constant intact on device.
            for storage, nbytes in targets:
                backing[offset : offset + nbytes].copy_(storage)
                offsets.append(offset)
                offset += nbytes
    except (OSError, RuntimeError):
        log.warning(
            "Could not spill %.1f GiB of constants to %s; "
            "continuing without the autotune offload",
            total / 2**30,
            path,
            exc_info=True,
        )
        backing = None
        try:
            os.unlink(path)
        except OSError:
            pass
        return None

    freed = 0
    try:
        for storage, _ in targets:
            storage.resize_(0)
            freed += 1
        torch.accelerator.empty_cache()
    except Exception:
        log.exception(
            "Failed to free constant %d of %d after spilling; restoring",
            freed,
            len(targets),
        )
        _restore_constants(targets[:freed], offsets[:freed], backing)
        raise

    # Warning rather than info: this is an automatic, default-on behaviour that
    # materially changes peak memory and adds wall clock, and the inductor logger
    # sits at WARNING in the lowering harness, so info would be invisible to
    # anyone debugging a run. Fires at most once per graph, and only for models
    # large enough to clear the threshold.
    log.warning(
        "Offloaded %d constant storages (%.1f GiB) to disk for autotuning",
        len(targets),
        total / 2**30,
    )
    return (targets, offsets, backing)


def _restore_constants(
    targets: list[tuple[Any, int]], offsets: list[int], backing: Any
) -> None:
    with dynamo_timed("offload_constants_restore", log_pt2_compile_event=True):
        for (storage, nbytes), offset in zip(targets, offsets):
            storage.resize_(nbytes)
            storage.copy_(backing[offset : offset + nbytes])
    del backing


def _rewrite_symbol_solution_for_int_codegen(expr: sympy.Expr) -> sympy.Expr:
    expr = sympy.together(sympy.sympify(expr))
    numerator, denominator = sympy.fraction(expr)
    if denominator == 1:
        return numerator
    return CleanDiv(numerator, denominator)


def _sanitize_for_repr(obj: object) -> object:
    # Infrastructure NamedTuples such as DeviceProperties must retain their
    # runtime methods. Only user constexpr constants need structural aliases.
    return sanitize_constexpr_for_repr(obj, canonicalize_namedtuples=False)


ReuseKey = tuple[torch.device, torch.dtype, str, bool, int, tuple[int, int] | None]
CommBufferReuseKey = tuple[torch.device, torch.dtype, str, "ir.CommBufferType", str]
BufferLike = ir.Buffer | WorkspaceArg
FxConversionFunc = Callable[["WrapperLine"], None]


@dataclasses.dataclass
class BenchmarkStorageGroup:
    buffer_name: str
    nbytes: int
    device: Any
    dtype: Any
    inputs: dict[str, tuple[list[int], list[int]]]


@dataclasses.dataclass(frozen=True)
class AutotuneStorageArg:
    """Storage information for one logical kernel argument."""

    # Supplies the logical argument's size, stride, and offset.
    tensor: ir.IRNode
    # Owns the allocation shared by this argument and any aliases.
    base_buffer: ir.Buffer


@dataclasses.dataclass(frozen=True)
class AutotuneStorage:
    """Entry in an autotune backing-storage cache."""

    # Python variable holding the generated one-dimensional storage tensor.
    name: str
    # The allocation is deleted after this kernel's autotune call.
    last_kernel: str


@dataclasses.dataclass(frozen=True)
class AutotuneExampleArg:
    """Entry in the wrapper-wide example-argument cache."""

    # Python variable passed to the generated autotune kernel call.
    name: str
    # The logical tensor is deleted after this kernel's autotune call.
    last_kernel: str
    # Owning buffer name used to find shared storage, or None when this
    # argument has its own independent allocation.
    storage_key: str | None = None


def buffer_reuse_key(node: BufferLike) -> ReuseKey:
    storage_size = V.graph.get_allocation_storage_size(node)
    alignment = node.get_name() not in V.graph.unaligned_buffers
    stream = V.graph.scheduler.get_buf_stream(node.get_name())
    mempool = V.graph.scheduler.get_buf_mempool(node.get_name())
    return (
        node.get_device_or_error(),
        node.get_dtype(),
        # NB: this is symbolic so that we don't try to reuse a buffer
        # for s0 for s1, just because they happen to share the same
        # size hint
        sympy_str(V.graph.sizevars.simplify(storage_size)),
        alignment,
        stream,
        mempool,
    )


def comm_buffer_reuse_key(node: BufferLike) -> CommBufferReuseKey:
    # Comm buffers can only be reused by other comm buffers with the same (device, dtype, size, comm_buffer_type, group_name).
    storage_size = V.graph.get_allocation_storage_size(node)
    layout = node.get_output_spec()
    if not isinstance(layout, ir.CommBufferLayout):
        raise AssertionError(f"expected CommBufferLayout, got {type(layout)}")
    return (
        node.get_device_or_error(),
        node.get_dtype(),
        sympy_str(V.graph.sizevars.simplify(storage_size)),
        layout.comm_buffer_type,
        layout.group_name,
    )


def can_match_buffer_size(input_buf: BufferLike, output_buf: BufferLike):
    # Return True if input_buf can be re-inplaced for output_buf.
    # This differs from `buffer_reuse_key` for general buffer reuse.
    if input_buf.get_device_or_error() != output_buf.get_device_or_error():
        return False

    if input_buf.get_dtype() != output_buf.get_dtype():
        return False

    input_size = V.graph.sizevars.simplify(
        V.graph.get_allocation_storage_size(input_buf)
    )
    output_size = V.graph.sizevars.simplify(
        V.graph.get_allocation_storage_size(output_buf)
    )

    if (
        # NB: this is symbolic so that we don't try to reuse a buffer
        # for s0 for s1, just because they happen to share the same
        # size hint
        sympy_str(input_size) == sympy_str(output_size)
    ) or (
        # statically known that 0.95 * input_size <= output_size <= input_size
        V.graph.sizevars.statically_known_geq(output_size, 0.95 * input_size)
        and V.graph.sizevars.statically_known_leq(output_size, input_size)
    ):
        return True

    return False


def codegen_reinterpret_view_helper(data):
    """
    Collapse a chain of ReinterpretView <- StorageBox
    <- ReinterpretView <- StorageBox.... <- buffer wrappers if every layer
    has the same offset as the innermost (base) buffer.

    Returns:
        (size, stride, offset, dtype, collapsible: bool)
    """
    if isinstance(data, ir.Buffer):
        lay = data.get_layout()
        return lay.size, lay.stride, lay.offset, lay.dtype, True

    layouts: list[Any] = []
    cur = data
    while isinstance(cur, (ir.TensorBox, ir.StorageBox, ir.ReinterpretView)):
        lay = cur.get_layout()
        if lay is None:
            return None, None, None, None, False
        layouts.append(lay)
        cur = cur.data  # unwrap

    if not isinstance(cur, ir.Buffer):
        return None, None, None, None, False

    # All wrapper offsets must match base offset to be collapsible
    for lay in layouts:
        if lay.offset != cur.get_layout().offset:
            return None, None, None, None, False

    base_lay = cur.get_layout()
    return base_lay.size, base_lay.stride, base_lay.offset, base_lay.dtype, True


def codegen_reinterpret_view_layout_match(data, size, stride, offset):
    """Whether wrapper codegen reuses `data`, and its dtype before any cast."""
    d_size, d_stride, d_offset, d_dtype, collapsible = codegen_reinterpret_view_helper(
        data
    )
    if collapsible and offset == d_offset:
        return size == d_size and stride == d_stride, d_dtype
    return (
        size == data.layout.size
        and stride == data.layout.stride
        and offset == data.layout.offset,
        data.dtype,
    )


# TODO: Move to a well known place
TritonMetaParams = dict[str, int]
TritonGrid = (
    tuple[int | sympy.Expr, ...] | Callable[[TritonMetaParams], tuple[int, ...]]
)


def user_defined_kernel_grid_fn_code(
    name: str,
    configs: list[triton.Config],  # type: ignore[name-defined]
    grids: list[TritonGrid],
    wrapper: PythonWrapperCodegen | None = None,
    original_fxnode_name: str | None = None,
) -> tuple[str, str]:
    output = IndentedBuffer()

    def _convert_to_sympy_expr(item: int | sympy.Expr) -> sympy.Expr:
        return item if isinstance(item, sympy.Expr) else sympy.Integer(item)

    def determine_grid(
        grid: TritonGrid,
        example_grid: TritonGrid | None = None,
    ):
        """
        This function returns a tuple of two values: the first one is for the real grid
        which is used in the generated code; the second one is an example grid with
        concrete values which is used in the autotune block to run the generated
        kernels at compile time.
        """
        if wrapper is None or callable(grid):
            # return as-is when used in eager mode or when grid is callable
            return grid, grid
        # Grid contains ints/Expr, so utilize wrapper's expr printer for codegen
        sympy_grid = tuple(_convert_to_sympy_expr(g) for g in grid)
        if not example_grid:
            example_grid = sympy_grid
        return (
            wrapper.codegen_python_shape_tuple(sympy_grid),
            (
                wrapper.codegen_python_shape_tuple(
                    tuple(
                        wrapper.generate_example_arg_value(g, type(g))
                        for g in example_grid  # type: ignore[union-attr]
                    )
                )
                if config.triton.autotune_at_compile_time
                else None
            ),
        )

    def writeline(line: str, example_grid: str | None = None):
        output.writeline(line)
        if (
            wrapper
            and config.triton.autotune_at_compile_time
            and name not in wrapper.kernel_autotune_names
        ):
            wrapper.kernel_autotune_calls.writeline(example_grid or line)

    fn_name = f"grid_wrapper_for_{name}"
    writeline(f"def {fn_name}(meta):")
    kernel_autotune_calls_indent = (
        wrapper.kernel_autotune_calls.indent()
        if wrapper and config.triton.autotune_at_compile_time
        else contextlib.nullcontext()
    )
    with output.indent(), kernel_autotune_calls_indent:
        if (
            config.triton.autotune_at_compile_time
            and original_fxnode_name
            and V.graph.autotuning_grids
            and original_fxnode_name in V.graph.autotuning_grids
        ):
            example_grids = V.graph.autotuning_grids[original_fxnode_name]
        else:
            example_grids = [None] * len(grids)
        if len(grids) == 1:
            grid, example_grid = determine_grid(grids[0], example_grids[0])
            writeline(f"return {grid}", f"return {example_grid}")
        else:
            if len(grids) <= 1:
                raise AssertionError(f"expected more than 1 grid, got {len(grids)}")
            if len(grids) != len(configs):
                raise AssertionError(
                    f"expected len(grids) == len(configs), got {len(grids)} != {len(configs)}"
                )
            seen: OrderedSet[str] = OrderedSet()
            # sort the configs from the largest # of kwargs to the smallest to
            # emit the grids in the order of (approximately) decreasing specificity
            # TODO(aakhundov): the sorting below is generally not sufficient, so
            # maybe we'll need to restrict the supported cases to identical kwarg
            # names in all autotuning configs.
            for grid, c, example_grid in sorted(
                zip(grids, configs, example_grids),
                key=lambda x: len(x[1].kwargs),
                reverse=True,
            ):
                guardslist = []
                if c.kwargs:
                    # Remove AMD specific kwargs.
                    for kwarg in c.kwargs:
                        if kwarg not in [
                            "matrix_instr_nonkdim",
                            "waves_per_eu",
                            "kpack",
                        ]:
                            guardslist.append(f"meta['{kwarg}'] == {c.kwargs[kwarg]}")
                if guardslist:
                    guards = " and ".join(guardslist)
                else:
                    guards = "True"  # for configs with empty kwargs
                grid, example_grid = determine_grid(grid, example_grid)
                statement = f"if {guards}: return {grid}"
                if statement in seen:
                    continue
                seen.add(statement)
                writeline(statement, f"if {guards}: return {example_grid}")

    return fn_name, output.getvalue()


def _triton_jit_decorator_for_helper(symbol) -> str:
    # Triton helper calls only consume noinline from the callee; launch and
    # specialization options belong to the root kernel compiled by Inductor.
    noinline = getattr(symbol, "noinline", False)
    return "@triton.jit(noinline=True)" if noinline else "@triton.jit"


def _collect_namedtuple_types(
    value: Any, seen: OrderedSet[type] | None = None
) -> list[type]:
    """Return NamedTuple types referenced by ``value``, dependencies first.

    Used so generated Triton modules can eval ``triton_meta={...!r}`` when a
    user passes a NamedTuple as a ``tl.constexpr`` (see #192288).
    """
    if seen is None:
        seen = OrderedSet()
    result: list[type] = []
    visited: OrderedSet[int] = OrderedSet()

    def visit(obj: Any) -> None:
        if id(obj) in visited:
            return
        visited.add(id(obj))
        repr_children = get_constexpr_repr_children(obj)
        if repr_children is not None:
            for child in repr_children.values:
                visit(child)
        if pytree.is_namedtuple_instance(obj):
            cls = type(obj)
            if cls not in seen:
                seen.add(cls)
                result.append(cls)

    visit(value)
    return result


def codegen_namedtuple_defs(constants: dict[str, Any]) -> str:
    """Emit NamedTuple defs so ``repr`` of constexpr constants can eval.

    Always reconstructs via ``namedtuple_helpers.namedtuple_type`` (never
    ``from user_module import ...``): generated sources are cached and may be
    reloaded on another machine, and classes defined in
    ``compile_tasks.<hash>`` are not pickle-safe across compile workers.
    """
    types: list[type] = []
    seen: OrderedSet[type] = OrderedSet()
    for value in constants.values():
        types.extend(_collect_namedtuple_types(value, seen))

    if not types:
        return ""

    buf = IndentedBuffer()
    lines: list[str] = []
    emitted: OrderedSet[str] = OrderedSet()
    for cls in types:
        name = cls.__name__
        fields = tuple(cls._fields)
        alias = namedtuple_type(name, fields).__qualname__
        if alias in emitted:
            continue
        emitted.add(alias)
        lines.append(f"{alias} = namedtuple_type({name!r}, {fields!r})")

    buf.writeline(
        "from torch._inductor.runtime.namedtuple_helpers import namedtuple_type"
    )
    # Type definitions do not reference each other. Keep source deterministic
    # even when constexpr values contain sets.
    for line in sorted(lines):
        buf.writeline(line)
    buf.newline()
    return buf.getvalue()


@dataclasses.dataclass(frozen=True)
class TritonKernelSource:
    """A source fragment and the kernel-global names that refer to its symbols.

    symbol_map maps names used by the kernel to names defined by source.
    """

    module_name: str | None
    source: str
    symbol_map: dict[str, str]


def _triton_aggregate_class_def(aggregate: type, kernel_name: str) -> ast.ClassDef:
    name = f"{aggregate.__module__}.{aggregate.__qualname__}"
    copied = "torch.compile copies the aggregates a Triton kernel uses into its source"
    if aggregate.__qualname__ != aggregate.__name__:
        raise NotImplementedError(
            f"Triton kernel {kernel_name} uses the aggregate {name}, which is not "
            f"defined at module level. {copied}, which only works for module-level "
            "classes: move the class to module scope."
        )
    try:
        node = ast.parse(textwrap.dedent(inspect.getsource(aggregate))).body[0]
    except (OSError, TypeError, SyntaxError, IndexError):
        node = None
    if isinstance(node, ast.ClassDef) and node.name == aggregate.__name__:
        return node
    # Before Triton 3.9, the replacement class loses __firstlineno__ on Python 3.13+,
    # so inspect cannot find it; search the module source instead.
    try:
        tree = ast.parse(inspect.getsource(sys.modules[aggregate.__module__]))
    except (KeyError, OSError, TypeError, SyntaxError) as e:
        raise RuntimeError(
            f"Cannot read the source of the Triton aggregate {name}, which Triton "
            f"kernel {kernel_name} uses. {copied}: define the aggregate at module "
            "level in a Python source file."
        ) from e
    pending: list[ast.AST] = [tree]
    matches: list[ast.ClassDef] = []
    while pending:
        node = pending.pop()
        if isinstance(node, ast.ClassDef):
            if node.name == aggregate.__name__:
                matches.append(node)
        elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            pending.extend(ast.iter_child_nodes(node))
    if len(matches) != 1:
        raise RuntimeError(
            f"Cannot locate the Triton aggregate {name}, which Triton kernel "
            f"{kernel_name} uses: its module has {len(matches)} module-level classes "
            f"named {aggregate.__name__}. {copied}: give the aggregate a unique name."
        )
    return matches[0]


class _TritonAggregateGlobals(ast.NodeVisitor):
    """Collects the names a Triton aggregate's class body loads.

    Method bodies are skipped: their locals cannot be told apart from globals here,
    and the closure collects what the JIT methods use from their bytecode instead.
    """

    def __init__(self) -> None:
        self.loads: OrderedSet[str] = OrderedSet()

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self.loads.add(node.id)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for decorator in node.decorator_list:
            self.visit(decorator)
        self.visit(node.args)
        if node.returns is not None:
            self.visit(node.returns)


def _triton_aggregate_source(
    aggregate: type, kernel_name: str
) -> tuple[str, OrderedSet[str]]:
    """Return a module-level Triton aggregate's class definition and the names its
    class body loads."""
    class_def = _triton_aggregate_class_def(aggregate, kernel_name)
    for stmt in class_def.body:
        if (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.annotation, ast.Constant)
            and isinstance(stmt.annotation.value, str)
        ):
            # The generated module is not in sys.modules yet when aggregate
            # resolves its fields with get_type_hints.
            stmt.annotation = ast.parse(stmt.annotation.value, mode="eval").body
    visitor = _TritonAggregateGlobals()
    visitor.visit(class_def)
    # Unparsing (needed for the rewritten annotations) drops the user's comments and
    # formatting; the copy only has to define the same class.
    return ast.unparse(class_def), visitor.loads


def user_defined_triton_kernel_transitive_closure(
    kernel, epilogue_fusion: tuple[ir.ComputedBuffer, str] | None = None
) -> list[TritonKernelSource]:
    """
    Given a triton kernel function pointer collect the transitive closure of
    its dependencies.

    epilogue_fusion: Optional[(fused epilogue node, modified kernel src code)]
    """
    # Also include any possible kernel being called indirectly
    from triton import JITFunction  # type: ignore[name-defined, attr-defined]
    from triton.language import constexpr  # type: ignore[name-defined]
    from triton.language.core import dtype as triton_dtype

    ConstexprFunction = get_triton_constexpr_function_type()
    source_modules: list[TritonKernelSource] = []

    def add_source_module(
        source_owner: JITFunction
        | triton.runtime.jit.ConstexprFunction
        | FunctionType
        | BuiltinFunctionType
        | type
        | triton_dtype
        | None,
        source: IndentedBuffer,
        symbol_name: str | None = None,
    ) -> None:
        if isinstance(source_owner, JITFunction) or (
            ConstexprFunction is not None
            and isinstance(source_owner, ConstexprFunction)
        ):
            source_owner = source_owner.fn
        module_name = source_owner.__module__ if source_owner is not None else None
        source_name = (
            source_owner.__name__
            if source_owner is not None and not isinstance(source_owner, triton_dtype)
            else None
        )
        source_modules.append(
            TritonKernelSource(
                module_name=module_name,
                source=source.getvalue(),
                symbol_map=(
                    {symbol_name: source_name}
                    if symbol_name is not None
                    and source_name is not None
                    and symbol_name != source_name
                    else {}
                ),
            )
        )

    kernel_src = kernel.src
    if epilogue_fusion:
        kernel_src = epilogue_fusion[1]
    source = IndentedBuffer()
    source.splice(kernel_src, strip=True)
    add_source_module(None, source)
    # global constexpr vars handled above
    symbols_included = {kernel.__name__: kernel}
    aggregates_included: OrderedSet[type] = OrderedSet()

    def conflicting_global(name: str) -> NotImplementedError:
        return NotImplementedError(
            f"Triton kernel {kernel.__name__} uses two different globals named "
            f"{name}, at least one of them a Triton aggregate. torch.compile copies "
            "both into one module, where one would shadow the other: rename one."
        )

    def traverse(cur_kernel) -> None:
        # here we extract the unqualified names (i.e., not attributes and
        # without prepended module name) loaded in the kernel code, which
        # are matched with the co_names and __globals__ below to codegen
        # the respective imports necessary for the kernel compilation
        unqualified_loads = OrderedSet(
            inst.argval
            for inst in dis.Bytecode(cur_kernel.fn)
            if inst.opname == "LOAD_GLOBAL"
        )
        traverse_globals(
            cur_kernel,
            cur_kernel.fn.__code__.co_names,
            cur_kernel.fn.__globals__,
            unqualified_loads,
        )

    def traverse_globals(source_owner, names, global_scope, unqualified_loads) -> None:
        global_annotations = global_scope.get("__annotations__", {})
        for symbol_name in names:
            if symbol_name in symbols_included:
                previous = symbols_included[symbol_name]
                symbol = global_scope.get(symbol_name)
                if (
                    symbol_name in unqualified_loads
                    and symbol_name in global_scope
                    and symbol is not previous
                    and any(
                        isinstance(value, type)
                        and getattr(value, "__triton_aggregate__", False)
                        for value in (symbol, previous)
                    )
                ):
                    raise conflicting_global(symbol_name)
                continue
            if symbol_name in global_scope:
                symbol = global_scope[symbol_name]
                if (
                    symbol_name in unqualified_loads
                    and isinstance(symbol, type)
                    and getattr(symbol, "__triton_aggregate__", False)
                    # Aggregates that ship with Triton are imported below.
                    and not symbol.__module__.startswith("triton")
                ):
                    symbols_included[symbol_name] = symbol
                    if symbol in aggregates_included:
                        add_source_module(symbol, IndentedBuffer(), symbol_name)
                        continue
                    aggregates_included.add(symbol)
                    # The class is emitted under its own name, not symbol_name.
                    name = symbol.__name__
                    if symbols_included.setdefault(name, symbol) is not symbol:
                        raise conflicting_global(name)
                    class_source, class_loads = _triton_aggregate_source(
                        symbol, kernel.__name__
                    )
                    class_globals = vars(sys.modules[symbol.__module__])
                    traverse_globals(symbol, class_loads, class_globals, class_loads)
                    source = IndentedBuffer()
                    source.newline()
                    source.splice(class_source, strip=True)
                    add_source_module(symbol, source, symbol_name)
                    # hash_attrs (Triton 3.6+) holds __init__ and the methods; Triton
                    # 3.4 and 3.5 only set the methods on the class.
                    for method in getattr(symbol, "hash_attrs", vars(symbol).values()):
                        if isinstance(method, JITFunction) or (
                            ConstexprFunction is not None
                            and isinstance(method, ConstexprFunction)
                        ):
                            traverse(method)
                elif isinstance(symbol, JITFunction):
                    source = IndentedBuffer()
                    source.newline()
                    source.splice(_triton_jit_decorator_for_helper(symbol), strip=True)
                    source.splice(symbol.src, strip=True)
                    add_source_module(symbol, source, symbol_name)
                    symbols_included[symbol_name] = symbol
                    traverse(symbol)
                elif ConstexprFunction is not None and isinstance(
                    symbol, ConstexprFunction
                ):
                    # Import dtype class if used in type annotations
                    if "dtype" in symbol.src and "dtype" not in symbols_included:
                        dtype_symbol = symbol.fn.__globals__.get("dtype")
                        if (
                            dtype_symbol
                            and hasattr(dtype_symbol, "__module__")
                            and dtype_symbol.__module__.startswith("triton")
                        ):
                            source = IndentedBuffer()
                            source.writeline(
                                f"from {dtype_symbol.__module__} import dtype as dtype"
                            )
                            add_source_module(dtype_symbol, source)
                            symbols_included["dtype"] = dtype_symbol
                    source = IndentedBuffer()
                    source.newline()
                    source.writeline("@triton.constexpr_function")
                    source.splice(symbol.src, strip=True)
                    add_source_module(symbol, source, symbol_name)
                    symbols_included[symbol_name] = symbol
                    traverse(symbol)
                elif isinstance(symbol, (int, str, bool, constexpr)):
                    source = IndentedBuffer()
                    source.newline()
                    if isinstance(symbol, constexpr):
                        symbol_str = f"tl.constexpr({symbol.value!r})"
                    else:
                        symbol_str = f"{symbol!r}"
                    if annotation := global_annotations.get(symbol_name):
                        if isinstance(annotation, type):
                            annotation_code = (
                                f": {annotation.__module__}.{annotation.__name__}"
                            )
                        else:
                            annotation_code = f": {annotation!r}"
                        source.writeline(
                            f"{symbol_name}{annotation_code} = {symbol_str}"
                        )
                    else:
                        source.writeline(f"{symbol_name} = {symbol_str}")
                    add_source_module(source_owner, source)
                    symbols_included[symbol_name] = symbol
                elif (
                    symbol_name in unqualified_loads
                    and symbol_name not in ("triton", "tl")
                    and inspect.ismodule(symbol)
                    and (
                        symbol.__name__ == "triton"
                        or symbol.__name__.startswith("triton.")
                        or symbol.__name__ == "math"
                    )
                ):
                    # Module objects have __name__ but not __module__, so they
                    # need a qualified import rather than a from-import.
                    source = IndentedBuffer()
                    source.writeline(f"import {symbol.__name__} as {symbol_name}")
                    add_source_module(None, source)
                    symbols_included[symbol_name] = symbol
                elif (
                    symbol_name in unqualified_loads
                    and symbol_name != "tl"  # already imported
                    and hasattr(symbol, "__module__")
                    # only codegen imports from triton; JITFunctions
                    # imported from other modules will be codegened
                    # in the separate branch above
                    and symbol.__module__.startswith("triton")
                ):
                    # a global symbol imported from triton is referenced
                    # without module qualification (i.e., `store` instead
                    # of `tl.store`): need to codegen an import

                    # Triton dtype instances have .name instead of .__name__
                    source = IndentedBuffer()
                    if isinstance(symbol, triton_dtype):
                        source.writeline(f"{symbol_name} = tl.{symbol.name}")
                    elif hasattr(symbol, "__name__"):
                        source.writeline(
                            f"from {symbol.__module__} import "
                            f"{symbol.__name__} as {symbol_name}"
                        )
                    add_source_module(symbol, source)
                    symbols_included[symbol_name] = symbol

    traverse(kernel)
    return source_modules


def render_user_defined_triton_kernel_transitive_closure(
    source_modules: Sequence[TritonKernelSource],
    *,
    imported_modules: Sequence[str] = (),
) -> str:
    """Render collected Triton sources and their required global bindings."""

    rendered: list[str] = []
    for source_module in source_modules:
        if source_module.module_name not in imported_modules:
            rendered.append(source_module.source)
        rendered.extend(
            f"{symbol_name} = {source_name}\n"
            for symbol_name, source_name in source_module.symbol_map.items()
        )
    return "".join(rendered)


def user_defined_triton_kernel_transitive_closure_source_code(
    kernel, epilogue_fusion: tuple[ir.ComputedBuffer, str] | None = None
) -> str:
    """Collect and render a Triton kernel's transitive closure."""

    source_modules = user_defined_triton_kernel_transitive_closure(
        kernel, epilogue_fusion
    )
    return render_user_defined_triton_kernel_transitive_closure(source_modules)


def user_defined_triton_kernel_specialization(
    kernel,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return root specialization controls that affect Inductor codegen.

    The generated closure source omits the root decorator, so cache-key callers
    must record this metadata separately.
    """
    do_not_specialize = tuple(p.num for p in kernel.params if p.do_not_specialize)
    # Older Triton KernelParam instances predate do_not_specialize_on_alignment.
    do_not_specialize_on_alignment = tuple(
        p.num
        for p in kernel.params
        if getattr(p, "do_not_specialize_on_alignment", False)
    )
    # do_not_specialize disables both value and alignment specialization.
    alignment_exclusions = tuple(
        OrderedSet(do_not_specialize + do_not_specialize_on_alignment)
    )
    return do_not_specialize, alignment_exclusions


def _rename_kernel_module_globals(src: str, kernel_name: str, subs_name: str) -> str:
    """Make what a kernel's source binds at its top level unique to the kernel.

    The def named subs_name becomes kernel_name, and every other def, class and
    assignment (helpers, aggregates, and globals like ``BLOCK = tl.constexpr(64)``
    from a user kernel's closure) gets a ``_<kernel_name>`` suffix, as does every
    import after the first def or class, which a user kernel's closure emits
    (``from triton.language import exp as op``). The imports above it are the
    common kernel header, the same in every kernel, and a repeat of one of them
    after the first def or class keeps its name: a template that defines
    ``@triton.jit`` helpers above ``def_kernel`` gets the header again where
    ``def_kernel`` is. A name is renamed only where it refers to the global, so a
    parameter or local that shares it keeps its name: autotune configs and launches
    pass parameters by name.
    """
    defs = re.findall(r"^(?:def|class) (\w+)[(:]", src, re.MULTILINE)
    assigns = re.search(r"^\w+\s*(:[^=\n]*)?=", src, re.MULTILINE)
    body = src[src.find("\ndef ") :]
    imports = re.search(r"^(from|import) ", body, re.MULTILINE)
    if defs == [subs_name] and not assigns and not imports:
        # Nearly every kernel inductor generates: one def, after its imports.
        return src.replace(f"\ndef {subs_name}(", f"\ndef {kernel_name}(", 1)
    tree = ast.parse(src)
    renames: dict[str, str] = {}
    aliases: list[ast.alias] = []
    header: OrderedSet[str] = OrderedSet()
    seen_def = False
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
            seen_def = True
            renames[stmt.name] = ""
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            renames.update((t.id, "") for t in targets if isinstance(t, ast.Name))
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            if not seen_def:
                header.add(ast.unparse(stmt))
            elif ast.unparse(stmt) not in header:
                # `import a.b` binds `a`, which cannot be renamed in place; the
                # closure only emits aliased imports (`from a import b as c`,
                # `import a.b as c`).
                bound = [a for a in stmt.names if a.asname or "." not in a.name]
                aliases += bound
                renames.update((a.asname or a.name, "") for a in bound)
    for name in renames:
        renames[name] = kernel_name if name == subs_name else f"{name}_{kernel_name}"
    # ast column offsets are in UTF-8 bytes, so edit the lines as bytes.
    lines = [line.encode() for line in src.splitlines(keepends=True)]
    spans: list[tuple[int, int, str, str]] = []  # (line, start, old, new)
    for a in aliases:
        line, start = a.lineno - 1, a.col_offset
        old = lines[line][start : a.end_col_offset].decode()
        spans.append((line, start, old, f"{a.name} as {renames[a.asname or a.name]}"))

    def rename_references(node, local, *, rename_stores=True):
        globals_here = renames.keys() - local
        for name in ast.walk(node):
            if (
                isinstance(name, ast.Name)
                and name.id in globals_here
                and (rename_stores or isinstance(name.ctx, ast.Load))
            ):
                spans.append(
                    (name.lineno - 1, name.col_offset, name.id, renames[name.id])
                )

    def rename_statement(stmt, *, rename_definition=True, enclosing=()):
        local: OrderedSet[str] = OrderedSet()
        if isinstance(stmt, ast.ClassDef):
            line = stmt.lineno - 1
            start = lines[line].index(f"class {stmt.name}".encode()) + len("class ")
            spans.append((line, start, stmt.name, renames[stmt.name]))
            for node in [*stmt.decorator_list, *stmt.bases, *stmt.keywords]:
                rename_references(node, local)
            for member in stmt.body:
                if isinstance(member, ast.FunctionDef):
                    rename_statement(member, rename_definition=False, enclosing=local)
                    local.add(member.name)
                else:
                    rename_references(member, local, rename_stores=False)
                    if isinstance(member, ast.Assign) or (
                        isinstance(member, ast.AnnAssign) and member.value is not None
                    ):
                        local.update(
                            node.id
                            for node in ast.walk(member)
                            if isinstance(node, ast.Name)
                            and isinstance(node.ctx, ast.Store)
                        )
            return
        if isinstance(stmt, ast.FunctionDef):
            for node in [*stmt.decorator_list, stmt.args]:
                rename_references(node, enclosing)
            if stmt.returns is not None:
                rename_references(stmt.returns, enclosing)
            args = stmt.args
            params = [*args.posonlyargs, *args.args, *args.kwonlyargs]
            params += [a for a in (args.vararg, args.kwarg) if a is not None]
            local.update(a.arg for a in params)
            for member in stmt.body:
                for node in ast.walk(member):
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                        local.add(node.id)
            if rename_definition:
                line = stmt.lineno - 1
                start = lines[line].index(f"def {stmt.name}(".encode()) + len("def ")
                spans.append((line, start, stmt.name, renames[stmt.name]))
            for member in stmt.body:
                rename_references(member, local)
            return
        rename_references(stmt, local)

    for stmt in tree.body:
        rename_statement(stmt)
    for line, start, old, new in sorted(spans, reverse=True):
        end = start + len(old.encode())
        lines[line] = lines[line][:start] + new.encode() + lines[line][end:]
    return b"".join(lines).decode()


def _escape_triton_kernel_source_for_wrapper(src: str) -> str:
    """Escape src for a '''...''' literal, optionally nested in an r\"\"\"...\"\"\" block."""
    src = src.replace("\\", "\\\\")
    if config.cpp_wrapper:
        # With cpp_wrapper + autotune_at_compile_time=False, the source is
        # further embedded in a C++ raw string inside a Python r"""...""" wrapper.
        # So we need to add backslash here.
        src = src.replace('"""', '\\"\\"\\"')
    return src.replace("'''", "\\'\\'\\'")


class _LineIfNamesUsed(DeferredLineBase):
    """A line emitted only if the module uses one of ``names``: by default the names
    the import or binding on it binds.

    Which bindings a graph needs is not known when write_header runs, before anything
    is lowered, and several are only ever emitted by interpolation
    (``empty_strided_{device.type}``) or via ``repr()`` (``device(...)``, ``inf``), so
    the question is asked of the finished module rather than at each use site.
    """

    def __init__(
        self,
        line: str,
        names: tuple[str, ...],
        wrapper: PythonWrapperCodegen,
        binds: bool,
    ) -> None:
        super().__init__(line)
        self.names = names
        self.wrapper = wrapper
        # Whether ``names`` are the ones the line binds, so only its right-hand side,
        # not the whole line, is a use.
        self.binds = binds

    def __call__(self) -> str | None:
        if self.wrapper.scanning_for_uses:
            # Absent from the text being scanned, so that a line is not a use of its
            # own names: `aten = torch.ops.aten` is not a use of aten.
            return None
        used = self.wrapper.used_names
        return self.line if used is None or not used.isdisjoint(self.names) else None

    def _new_line(self, line: str) -> _LineIfNamesUsed:
        return _LineIfNamesUsed(line, self.names, self.wrapper, self.binds)


class _OmittedFromScan(DeferredLineBase):
    """A block of the module that is not looked at for uses of the preamble's names:
    a module-level kernel, which brings its own imports, or a subgraph's code, which
    reported its uses when it was generated."""

    def __init__(self, line: str, wrapper: PythonWrapperCodegen) -> None:
        super().__init__(line)
        self.wrapper = wrapper

    def __call__(self) -> str | None:
        return None if self.wrapper.scanning_for_uses else self.line

    def _new_line(self, line: str) -> _OmittedFromScan:
        # IndentedBuffer re-indents or slices a line as a whole, which would apply to
        # only the first line of the block.
        if line != self.line:
            raise AssertionError("a block omitted from the scan must stay at indent 0")
        return _OmittedFromScan(line, self.wrapper)


class _KernelConfigs(DeferredLineBase):
    """``KERNEL_CONFIGS``: the config compile-time autotuning chose for each module-level
    kernel, which the kernel launches with when the module is run on its own (see
    cached_autotune).

    It is written ahead of the kernels, which read it when they are defined, but is only
    known once the autotune block has run, after every kernel, subgraphs' included, has
    been emitted.
    """

    def __init__(self, wrapper: PythonWrapperCodegen) -> None:
        super().__init__("")
        self.wrapper = wrapper

    def __call__(self) -> str | None:
        configs = self.wrapper.kernel_configs
        if self.wrapper.scanning_for_uses or not configs:
            return None
        pinned = {name: cfg for name, cfg in configs.items() if cfg is not None}
        rows = "".join(f"    {name!r}: {cfg!r},\n" for name, cfg in pinned.items())
        return (
            "# The config each kernel below launches with when this file is run on its own,\n"
            "# chosen at compile time: by autotuning, or the first config of a kernel with a\n"
            "# device assert that autotuning inputs could trip. A kernel missing here\n"
            "# autotunes on its first launch, as does one whose config does not fit the GPU\n"
            "# (after a retry with pipelining off).\n"
            f"{KERNEL_CONFIGS_NAME} = {{\n{rows}}}"
        )

    def _new_line(self, line: str) -> _KernelConfigs:
        return _KernelConfigs(self.wrapper)


@dataclasses.dataclass
class SymbolicCallArg:
    inner: sympy.Symbol
    # the original symbolic expression represented by inner
    inner_expr: sympy.Expr

    def __str__(self):
        return str(self.inner)


class MemoryPlanningState:
    def __init__(self):
        super().__init__()
        # Regular buffer reuse pool
        self.reuse_pool: dict[ReuseKey, list[FreeIfNotReusedLine]] = (
            collections.defaultdict(list)
        )
        # Separate pool for comm buffers (comm-comm reuse only)
        self.comm_buffer_reuse_pool: dict[
            CommBufferReuseKey, list[FreeIfNotReusedLine]
        ] = collections.defaultdict(list)
        self.total_allocated_buffer_size: int = 0

    def __contains__(self, key: ReuseKey) -> bool:
        return bool(self.reuse_pool.get(key, None))

    def pop(self, key: ReuseKey) -> FreeIfNotReusedLine:
        item = self.reuse_pool[key].pop()
        if item.is_reused:
            raise AssertionError("expected popped reuse pool item to not be reused")
        return item

    def push(self, key: ReuseKey, item: FreeIfNotReusedLine) -> None:
        if item.is_reused:
            raise AssertionError("expected pushed reuse pool item to not be reused")
        self.reuse_pool[key].append(item)

    def comm_buffer_contains(self, key: CommBufferReuseKey) -> bool:
        return bool(self.comm_buffer_reuse_pool.get(key, None))

    def comm_buffer_pop(self, key: CommBufferReuseKey) -> FreeIfNotReusedLine:
        item = self.comm_buffer_reuse_pool[key].pop()
        if item.is_reused:
            raise AssertionError(
                "expected popped comm buffer reuse pool item to not be reused"
            )
        return item

    def comm_buffer_push(
        self, key: CommBufferReuseKey, item: FreeIfNotReusedLine
    ) -> None:
        if item.is_reused:
            raise AssertionError(
                "expected pushed comm buffer reuse pool item to not be reused"
            )
        self.comm_buffer_reuse_pool[key].append(item)


class HasWriteLine(Protocol):
    def writeline(self, line: LineContext | DeferredLineBase | str) -> None: ...


class WrapperLine:
    def codegen(self, code: Any) -> None:
        raise NotImplementedError(f"Codegen not yet supported for type {type(self)}")

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        raise NotImplementedError(f"FX codegen not yet supported for type {type(self)}")


@dataclasses.dataclass
class ProfilerMarkerLine(WrapperLine):
    marker: str

    def codegen(self, code: IndentedBuffer) -> None:
        # No `_is_profiler_enabled` guard: that Python flag stays False for
        # on-demand (Kineto daemon) sessions, while _RecordFunctionFast checks
        # the native profiler state and does nothing when no profiler is active.
        code.writeline(
            f"with torch._C._profiler._RecordFunctionFast({self.marker!r}): pass"
        )

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_profiler_marker


@dataclasses.dataclass
class EnterSubgraphLine(WrapperLine):
    wrapper: PythonWrapperCodegen
    graph: GraphLowering

    def __post_init__(self) -> None:
        self.wrapper.push_computed_sizes(self.wrapper.computed_sizes)

    def codegen(self, code: IndentedBuffer) -> None:
        self.wrapper.push_codegened_graph(self.graph)
        code.do_indent()

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_enter_subgraph


@dataclasses.dataclass
class EnterKernelProfileScopeLine(WrapperLine):
    """Opens the `{` of a kernel profiling block.

    The block is a real C++ scope, so everything a kernel call declares inside
    it dies at the closing brace. Every memo that decides whether a
    declaration is emitted has to be scoped with it, or a later line outside
    the block names a variable that no longer exists: the buffer reuse pool
    (a workspace freed inside would be handed to an allocation outside as
    `auto new = std::move(inner)`), the precomputed-size memo, and the int
    array cache.
    """

    wrapper: PythonWrapperCodegen

    def __post_init__(self) -> None:
        self.wrapper.push_computed_sizes(self.wrapper.computed_sizes)

    def codegen(self, code: IndentedBuffer) -> None:
        self.wrapper.push_kernel_profile_scope_state()
        code.writeline("{")


@dataclasses.dataclass
class ExitKernelProfileScopeLine(WrapperLine):
    """Closes the `{` that EnterKernelProfileScopeLine opened."""

    wrapper: PythonWrapperCodegen

    def __post_init__(self) -> None:
        self.wrapper.computed_sizes = self.wrapper.pop_computed_sizes()

    def codegen(self, code: IndentedBuffer) -> None:
        self.wrapper.pop_kernel_profile_scope_state()
        code.writeline("}")


@dataclasses.dataclass
class SwitchLine(WrapperLine):
    wrapper: PythonWrapperCodegen
    node: ir.Switch

    def codegen(self, code: IndentedBuffer) -> None:
        raise NotImplementedError("Only supports FX codegen")

    @staticmethod
    def codegen_fx(converter: FxConverter) -> FxConversionFunc:
        return converter._generate_switch


@dataclasses.dataclass
class CommentLine(WrapperLine):
    line: LineContext

    def codegen(self, code: IndentedBuffer) -> None:
        code.writeline(self.line)

    @staticmethod
    def codegen_fx(converter: FxConverter) -> FxConversionFunc:
        return converter._generate_comment


@dataclasses.dataclass
class SizeAssertLine(WrapperLine):
    wrapper: PythonWrapperCodegen
    name: str
    size: list[sympy.Expr]
    stride: list[sympy.Expr]
    op_name: str | None = None

    def codegen(self, code: IndentedBuffer) -> None:
        size_str = self.wrapper.codegen_python_shape_tuple(self.size)
        stride_str = self.wrapper.codegen_python_shape_tuple(self.stride)
        if self.op_name is not None:
            code.writeline(
                f"assert_size_stride({self.name}, {size_str}, {stride_str}, {self.op_name!r})"
            )
        else:
            code.writeline(f"assert_size_stride({self.name}, {size_str}, {stride_str})")

    @staticmethod
    def codegen_fx(converter: FxConverter) -> FxConversionFunc:
        return converter._generate_assert_size_stride


@dataclasses.dataclass
class NanAssertLine(WrapperLine):
    """
    Checks for both NaN and Inf values.  This matches the existing behavior of
    PythonWrapperCodegen.codegen_input_nan_asserts() which checks both despite
    the config flag being named ``nan_asserts``.
    """

    wrapper: PythonWrapperCodegen
    name: str
    tensor_name: str | None = None

    def codegen(self, code: IndentedBuffer) -> None:
        if self.tensor_name is None:
            code.writeline(f"assert not {self.name}.isnan().any().item()")
            code.writeline(f"assert not {self.name}.isinf().any().item()")
        else:
            nan_msg = f"{self.tensor_name} contains NaN"
            inf_msg = f"{self.tensor_name} contains Inf"
            code.writeline(f"assert not {self.name}.isnan().any().item(), {nan_msg!r}")
            code.writeline(f"assert not {self.name}.isinf().any().item(), {inf_msg!r}")

    @staticmethod
    def codegen_fx(converter: FxConverter) -> FxConversionFunc:
        return converter._generate_nan_assert


@dataclasses.dataclass
class ScalarAssertLine(WrapperLine):
    wrapper: PythonWrapperCodegen
    scalar: sympy.Basic
    msg: str
    output_name: str

    def codegen(self, code: IndentedBuffer) -> None:
        sizevar = self.wrapper.codegen_python_sizevar(self.scalar, simplify=False)
        code.writeline(f"if not ({sizevar}):")
        code.writeline(f"    raise RuntimeError({repr(self.msg)})")
        code.writeline(f"{self.output_name} = None")

    @staticmethod
    def codegen_fx(converter: FxConverter) -> FxConversionFunc:
        return converter._generate_scalar_assert


@dataclasses.dataclass
class DynamicScalarLine(WrapperLine):
    wrapper: PythonWrapperCodegen
    node: ir.DynamicScalar

    def codegen(self, code: IndentedBuffer) -> None:
        self.wrapper._codegen_dynamic_scalar(self.node)

    @staticmethod
    def codegen_fx(converter: FxConverter) -> FxConversionFunc:
        return converter._generate_dynamic_scalar


@dataclasses.dataclass
class ExitSubgraphLine(WrapperLine):
    wrapper: PythonWrapperCodegen

    def __post_init__(self) -> None:
        self.wrapper.computed_sizes = self.wrapper.pop_computed_sizes()

    def codegen(self, code: IndentedBuffer) -> None:
        self.wrapper.pop_codegened_graph()
        code.do_unindent()

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_exit_subgraph


# [device-as-parameter] Name of the call()-local variable holding the runtime current
# device index under compile-on-one-rank, so the wrapper is byte-identical across ranks.
_COOR_DEVICE_IDX_VAR = COOR_DEVICE_IDX_VAR


def _coor_device_idx_ref(device_idx: int) -> int | str:
    """Device index to emit in the wrapper. Under compile-on-one-rank, the call()-local
    runtime current-device variable (so the wrapper is byte-identical across ranks);
    otherwise the literal compile-time index.

    Safe to ignore ``device_idx`` under CooR: make_fx rejects any operand that is not the
    current accelerator (_coor_check_current_accelerator), so every ``device_idx`` reaching
    codegen is already the current device's index; redirecting it to the runtime variable
    just follows each rank's own device.
    """
    return _COOR_DEVICE_IDX_VAR if _coor_enabled() else device_idx


EXCHANGE_DEVICE = "_exchange_device"
MAYBE_EXCHANGE_DEVICE = "_maybe_exchange_device"


@dataclasses.dataclass
class EnterDeviceContextManagerLine(WrapperLine):
    device_idx: int
    last_seen_device_guard_index: int | None
    # Set when the device has exchange functions, which replace device_guard():
    # the variable holding the previous device, which the matching
    # ExitDeviceContextManagerLine restores. None means device_guard() is used.
    prev_device_var: str | None = None

    def codegen(self, code: IndentedBuffer) -> None:
        if V.graph.cpp_wrapper:
            code.writeline("\n")
            # AOTI stream is bound to a device, so CUDAStreamGuard sets both
            # stream and device, and the device cannot change later.
            if self.last_seen_device_guard_index is None:
                code.writeline_aot(
                    f"{V.graph.device_ops.cpp_aoti_stream_guard()} stream_guard(stream, this->device_idx_);"
                )
                code.writeline_jit(
                    f"{V.graph.device_ops.cpp_aoti_device_guard()} device_guard({self.device_idx});"
                )
            else:
                if V.graph.aot_mode:
                    # AOTI emits a single stream_guard on first use; later
                    # contexts can only re-enter the same device. In dual-wrapper
                    # mode the JIT side still needs device_guard updates.
                    if self.last_seen_device_guard_index != self.device_idx:
                        raise AssertionError(
                            "AOTInductor only supports running on one CUDA device"
                        )
                if not V.graph.aot_mode or V.graph.is_dual_wrapper_mode:
                    code.writeline_jit(f"device_guard.set_index({self.device_idx});")
        else:
            # Note _DeviceGuard has less overhead than device, but only accepts
            # integers
            if _coor_enabled():
                # compile-on-one-rank: resolve the device at runtime so the wrapper is
                # byte-identical across ranks -- a shared artifact follows each rank's
                # current device instead of the compile-time index.
                idx = _COOR_DEVICE_IDX_VAR
                code.writeline(
                    f"{idx} = {V.graph.device_ops.current_device_idx_expr()}"
                )
            else:
                idx = self.device_idx
            if self.prev_device_var is not None:
                code.writeline(f"{self.prev_device_var} = {EXCHANGE_DEVICE}({idx})")
                code.writeline("try:")
            else:
                code.writeline(f"with {V.graph.device_ops.device_guard(idx)}:")
            code.do_indent()
            code.writeline(V.graph.device_ops.set_device(idx))

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_enter_device_context_manager


@dataclasses.dataclass
class ExitDeviceContextManagerLine(WrapperLine):
    prev_device_var: str | None = None

    def codegen(self, code: IndentedBuffer) -> None:
        if not V.graph.cpp_wrapper:
            code.do_unindent()
            if self.prev_device_var is not None:
                code.writeline("finally:")
                with code.indent():
                    code.writeline(f"{MAYBE_EXCHANGE_DEVICE}({self.prev_device_var})")

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_exit_device_context_manager


@dataclasses.dataclass
class ExternKernelAllocLine(WrapperLine):
    wrapper: PythonWrapperCodegen
    node: ir.ExternKernelAlloc

    def codegen(self, code: IndentedBuffer) -> None:
        node = self.node
        args = [*node.codegen_args(), *node.codegen_kwargs()]
        self.wrapper._generate_extern_kernel_alloc_helper(self.node, args)

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_extern_kernel_alloc


def kernel_profile_enabled() -> bool:
    """Whether the C shim emits kernel-profiling instrumentation.

    The RAIIAtenRecordFunctionHandle declaration reaches the generated code
    through an include that only these platforms emit. Callers that build
    profiling metadata must use this rather than the config flag alone:
    `_get_profiling_args` emits codegen for ReinterpretView arguments, so
    building metadata the shim then declines to emit would leak a handle.

    `config.memory_planning` disables it: every record sits in a `{}` block,
    and those blocks are a boundary only to memory_plan_reuse. MemoryPlanner
    runs in its place and does not see them, so a pool first created inside one
    would be declared there and named by a line after it."""
    return (
        config.cpp.enable_kernel_profile
        and sys.platform in ("linux", "win32")
        and not config.memory_planning
    )


def _profiling_arg_entry(value: Any) -> str | None:
    """Profiling metadata for one argument value: an expression yielding a
    tensor handle, or None for a value the C shim records as a placeholder.

    A ReinterpretView re-derives its codegen expression so the recorded shape
    is the logical view shape; get_name() would name the base buffer, which a
    trace consumer would read as a real but wrong shape.

    Generators, torchbind objects and the stand-ins for a None or SymInt
    argument are IRNodes that no tensor handle can be made from, so they take
    a placeholder like any other non-tensor."""
    if isinstance(value, ReinterpretView):
        return value.codegen_reference()
    if isinstance(
        value, (ir.NonTensorObj, ir.NoneAsConstantBuffer, ir.ShapeAsConstantBuffer)
    ):
        return None
    if isinstance(value, IRNode):
        return value.get_name()
    return None


def _profiling_arg_entries(values: Sequence[Any]) -> list[str | None]:
    """One entry per value, except that a tensor list expands to one entry per
    element so the element shapes survive. Eager records a list as a single
    IValue; expanding it is the one deliberate deviation, and it keeps the
    shape data for ops like cat, whose list is its only tensor argument. A
    list holding no tensor, such as a SymInt[] stride, stays a single
    placeholder."""
    entries: list[str | None] = []
    for value in values:
        if isinstance(value, (list, tuple)) and any(
            isinstance(element, IRNode) for element in value
        ):
            entries.extend(_profiling_arg_entry(element) for element in value)
        else:
            entries.append(_profiling_arg_entry(value))
    return entries


def _get_profiling_args(node: ir.ExternKernel) -> list[str | None]:
    """Profiling metadata for an extern kernel: one entry per operator schema
    argument, in schema order, except for a tensor list, which expands per
    element. `out` is left out, so a caller holding an output buffer can append
    it last, where eager records it.

    The argument list is rebuilt the same way the kernel's own call arguments
    are, which is what keeps the two in step. A FallbackKernel restores the
    original interleaving of tensor and non-tensor arguments through
    unflatten_args, since partitioning into inputs and constant_args discards
    it; every other ExternKernel follows the tensors-before-constants
    convention that ExternKernel.codegen_args relies on. Filling in unprovided
    positional arguments matches the call the shim actually makes; those
    arguments are then skipped in the keyword pass, because
    ordered_kwargs_for_cpp_kernel can name a positional argument that was
    supplied as a keyword (convolution passes its whole stride/padding/groups
    tail that way) and it must still be recorded once."""
    if isinstance(node, ir.FallbackKernel):
        args, kwargs = node.unflatten_args(node.inputs, node.constant_args)
    else:
        args, kwargs = [*node.inputs, *node.constant_args], node.kwargs
    arg_properties = node.arg_properties or []
    schema_args: Sequence[Any] = (
        node.fill_non_provided_args(args, kwargs)
        if arg_properties and isinstance(node.op_overload, torch._ops.OpOverload)
        else args
    )
    profiling_args = _profiling_arg_entries(schema_args)
    positional_names = OrderedSet(
        [
            arg_property.get("name")
            for arg_property in arg_properties[: len(schema_args)]
        ]
    )
    for arg_name in node.ordered_kwargs_for_cpp_kernel:
        if arg_name == "out" or arg_name in positional_names:
            continue
        profiling_args.append(
            _profiling_arg_entry(node.get_kwargs_value(arg_name, **kwargs))
        )
    return profiling_args


@dataclasses.dataclass
class ExternKernelOutLine(WrapperLine):
    wrapper: PythonWrapperCodegen
    node: ir.ExternKernelOut

    def codegen(self, code: IndentedBuffer) -> None:
        node = self.node
        args = [*node.codegen_args(), *node.codegen_kwargs(skip_out=True)]
        kernel_name = node.get_kernel_name()
        if (
            V.graph.cpp_wrapper
            and node.cpp_kernel_name == "torch::inductor::_mm_plus_mm"
        ):
            # For https://github.com/pytorch/pytorch/issues/128474
            kernel_name = "aoti_torch__mm_plus_mm_out"
        else:
            kernel_name = node.get_kernel_name()
        device = d.type if (d := node.get_device()) else V.graph.device_type
        # profiling_args is consumed only inside the C shim's
        # enable_kernel_profile branch, so build it only when the C++ wrapper
        # is generating code and profiling is on.
        profiling_args = None
        if V.graph.cpp_wrapper and kernel_profile_enabled():
            profiling_args = _get_profiling_args(node)
        self.wrapper._generate_extern_kernel_out_helper(
            kernel_name,
            node.codegen_reference(),
            node.output_view.codegen_reference() if node.output_view else None,
            args,
            device,
            self.node.get_stack_traces(),
            profiling_args=profiling_args,
            tunable_dyn_dims_mask=node.tunable_dyn_dims_mask,
        )

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_extern_kernel_out


@dataclasses.dataclass
class ExternKernelMultiOutLine(WrapperLine):
    """Codegen line for multi-output .out() variant calls.

    Generates a kernel call with pre-allocated output buffers passed as
    keyword arguments. E.g. kernel(x, out0=buf0, out1=buf1).
    """

    wrapper: PythonWrapperCodegen
    node: ir.ExternKernelMultiOut

    def codegen(self, code: IndentedBuffer) -> None:
        node = self.node
        kernel_name = node.get_kernel_name()

        args = [*node.codegen_args(), *node.codegen_kwargs()]
        for out_name, out_node in zip(
            node.out_arg_names, node.out_variant_output_nodes
        ):
            args.append(f"{out_name}={out_node.get_name()}")

        code.writeline(f"{node.get_name()} = {kernel_name}({', '.join(args)})")


@dataclasses.dataclass
class FreeLine(WrapperLine):
    wrapper: PythonWrapperCodegen
    node: BufferLike | ir.TorchBindObject

    def codegen(self, code: IndentedBuffer) -> None:
        if self.node.get_name() in V.graph.removed_buffers:
            raise AssertionError(
                f"buffer {self.node.get_name()} was removed but is being freed"
            )
        code.writeline(self.wrapper.make_buffer_free(self.node))

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_free


@dataclasses.dataclass
class KernelCallLine(WrapperLine):
    wrapper: PythonWrapperCodegen
    kernel_name: str
    call_args: tuple[Any, ...]
    raw_keys: tuple[Any, ...]
    raw_args: tuple[Any, ...]
    arg_types: list[str]
    triton: bool
    triton_meta: TritonMeta
    inductor_meta: dict[str, Any] | None
    device: torch.device
    graph_name: str
    original_fxnode_name: str
    current_stream_idx: int | None = None

    def codegen(self, code: IndentedBuffer) -> None:
        self.wrapper._generate_kernel_call_helper(
            self.kernel_name,
            self.call_args,
            triton=self.triton,
            arg_types=self.arg_types,
            raw_keys=self.raw_keys,
            raw_args=self.raw_args,
            triton_meta=self.triton_meta,
            inductor_meta=self.inductor_meta,
            device=self.device,
            graph_name=self.graph_name,
            original_fxnode_name=self.original_fxnode_name,
            current_stream_idx=self.current_stream_idx,
        )

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_kernel_call


@dataclasses.dataclass
class AnnotatedKernelCallLine(WrapperLine):
    """Wraps a KernelCallLine with mark_kernels for per-kernel CUDA graph FQN annotation."""

    inner: KernelCallLine
    module_fqn: str

    def codegen(self, code: IndentedBuffer) -> None:
        code.writeline(
            "with _graph_annotations.mark_kernels("
            f"{{'module_name': {self.module_fqn!r}}}):"
        )
        with code.indent():
            self.inner.codegen(code)

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return self.inner.codegen_fx(converter)


@dataclasses.dataclass
class AnnotatedExternKernelBlock(WrapperLine):
    """Wraps extern kernel codegen lines with mark_kernels for per-kernel CUDA graph FQN annotation."""

    inner_lines: list[Any]
    module_fqn: str

    def codegen(self, code: IndentedBuffer) -> None:
        code.writeline(
            "with _graph_annotations.mark_kernels("
            f"{{'module_name': {self.module_fqn!r}}}):"
        )
        with code.indent():
            start = len(code._lines)
            for line in self.inner_lines:
                if isinstance(line, WrapperLine):
                    # pyrefly: ignore [missing-attribute]
                    line.codegen(code)
                else:
                    code.writeline(line)
            # An empty (or comment-only) with-body is a SyntaxError.
            if all(
                isinstance(x, str) and (not x.strip() or x.lstrip().startswith("#"))
                for x in code._lines[start:]
            ):
                code.writeline("pass")


@dataclasses.dataclass
class ConditionalKernelDispatchLine(WrapperLine):
    """Launches the first kernel whose condition holds, as an `if`/`elif`/`else` chain.

    For example, with choices
    `[("s0*s1 <= 2147483647", [<launch of k_i32>]), (None, [<launch of k_i64>])]`:

        if s0*s1 <= 2147483647:
            k_i32.run(...)
        else:
            k_i64.run(...)

    Only the last condition is None, so some branch always launches.
    """

    wrapper: PythonWrapperCodegen
    # One (condition, lines) per branch, highest priority first. The condition is
    # Python over the wrapper's size symbols, or None for the final `else`. The lines
    # are wrapper lines not yet generated (see ConditionalMultiKernel.call_kernel);
    # codegen generates them indented under their branch.
    choices: list[tuple[str | None, list[Line]]]

    def __post_init__(self) -> None:
        conds = [cond for cond, _ in self.choices]
        if conds[-1] is not None or None in conds[:-1]:
            raise AssertionError(f"only the last condition may be None: {conds}")

    def codegen(self, code: IndentedBuffer) -> None:
        for i, (cond, lines) in enumerate(self.choices):
            if cond is None:
                code.writeline("else:")
            else:
                code.writeline(f"{'if' if i == 0 else 'elif'} {cond}:")
            with code.indent():
                for line in lines:
                    if isinstance(line, WrapperLine):
                        line.codegen(code)
                    else:
                        code.writeline(line)

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        raise NotImplementedError(
            "ConditionalKernelDispatchLine is not supported by the FX wrapper"
        )


@dataclasses.dataclass
class KernelDefinitionLine(WrapperLine):
    wrapper: PythonWrapperCodegen
    kernel_name: str
    kernel_body: str
    metadata: str | None = None
    gpu: bool = True
    cpp_definition: str | None = None
    standalone: bool = False
    autotune_body: str | None = None

    def codegen(self, code: IndentedBuffer) -> None:
        self.wrapper._define_kernel_helper(
            self.kernel_name,
            self.kernel_body,
            metadata=self.metadata,
            gpu=self.gpu,
            cpp_definition=self.cpp_definition,
            standalone=self.standalone,
            autotune_body=self.autotune_body,
        )

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_kernel_definition


@dataclasses.dataclass
class MemoryPlanningLine(WrapperLine):
    wrapper: PythonWrapperCodegen

    def plan(self, state: MemoryPlanningState) -> MemoryPlanningLine:
        """First pass to find reuse"""
        return self

    def codegen(self, code: IndentedBuffer) -> None:
        """Second pass to output code"""

    def __str__(self) -> str:
        """
        Emits a string representation that fits on one line.
        """
        args: list[str] = []
        for field in dataclasses.fields(self):
            if field.name == "wrapper":
                continue
            val = getattr(self, field.name)
            args.append(
                f"{field.name}={val.get_name() if field.type is ir.Buffer else val}"
            )
        return f"{type(self).__name__}({', '.join(args)})"


@dataclasses.dataclass
class EnterDeviceContextManagerWithStreamInfoLine(EnterDeviceContextManagerLine):
    """Enter a device context and retrieve user stream objects.

    Attributes:
        num_streams: Number of streams (determined by user annotations on nodes).
        stream_idx_to_user_obj_idx: Maps stream_idx → user_object_index for
            retrieving user stream objects via _get_stream_by_index.
    """

    num_streams: int = 1
    stream_idx_to_user_obj_idx: dict[int, int] = dataclasses.field(default_factory=dict)
    setup_stream_cache: bool = True

    def codegen(self, code: IndentedBuffer) -> None:
        """Generate context switching and stream retrieval code."""
        if V.graph.cpp_wrapper:
            super().codegen(code)
            V.graph.wrapper_code.codegen_stream_info_prologue(
                code, self.num_streams, self.stream_idx_to_user_obj_idx
            )
        else:
            super().codegen(code)

            if self.setup_stream_cache:
                code.writeline(
                    f"{DEFAULT_STREAM} = {V.graph.device_ops.current_stream()}"
                )

            if self.num_streams > 1:
                for i in range(1, self.num_streams):
                    user_obj_idx = self.stream_idx_to_user_obj_idx[i]
                    code.writeline(
                        f"{STREAM_NAME_TEMPLATE.format(stream_idx=i)} "
                        f"= _get_stream_by_index({user_obj_idx})",
                    )


@dataclasses.dataclass
class ExitDeviceContextManagerWithStreamInfoLine(ExitDeviceContextManagerLine):
    """Exit a device context.

    Attributes:
        num_streams: Number of streams that were allocated (must match Enter).
    """

    num_streams: int = 1


@dataclasses.dataclass
class EnterCudaStreamContextLine(WrapperLine):
    """Enter a context executed by the respective device stream.

    Attributes:
        stream_idx: The index number for the entering device stream context.
    """

    stream_idx: int

    def codegen(self, code: IndentedBuffer) -> None:
        wrapper_code = getattr(V.graph, "wrapper_code", None)
        if wrapper_code is None:
            code.writeline(f"with {get_stream_name(self.stream_idx)}:")
            code.do_indent()
        else:
            wrapper_code.codegen_enter_cuda_stream_context(code, self.stream_idx)


@dataclasses.dataclass
class ExitCudaStreamContextLine(WrapperLine):
    """Generate code to exit the current stream context."""

    def codegen(self, code: IndentedBuffer) -> None:
        wrapper_code = getattr(V.graph, "wrapper_code", None)
        if wrapper_code is None:
            code.do_unindent()
        else:
            wrapper_code.codegen_exit_cuda_stream_context(code)


@dataclasses.dataclass
class EnterCudaMemPoolContextLine(WrapperLine):
    """Enter a torch.cuda.use_mem_pool context for scheduler node codegen."""

    mempool_index: int
    device_index: int

    def codegen(self, code: IndentedBuffer) -> None:
        code.writeline(
            "with torch.cuda.use_mem_pool("
            f"get_external_object_by_index({self.mempool_index}), "
            f"device={self.device_index}):"
        )
        code.do_indent()


class ExitCudaMemPoolContextLine(WrapperLine):
    """Exit the active torch.cuda.use_mem_pool context."""

    def codegen(self, code: IndentedBuffer) -> None:
        code.do_unindent()


class EfficientPeakEstimate:
    def __init__(self):
        from ..memory import estimate_peak_memory, get_freeable_input_buf

        scheduler_nodes = V.graph.scheduler.nodes
        graph_inputs = OrderedSet(V.graph.graph_inputs.keys())
        graph_outputs = OrderedSet(V.graph.get_output_names())
        names_to_freeable_bufs = get_freeable_input_buf(scheduler_nodes, graph_inputs)
        self.overall_peak_memory, peak_by_scheduler_node = estimate_peak_memory(
            scheduler_nodes,
            names_to_freeable_bufs,
            graph_outputs,
        )

        from .segmented_tree import SegmentedTree

        self.segmented_tree = SegmentedTree(
            peak_by_scheduler_node, operator.add, max, 0
        )

    def _get_size(self, node: BufferLike) -> int:
        return V.graph.sizevars.optimization_hint(
            V.graph.get_allocation_storage_size(node), fallback=0
        ) * get_dtype_size(node.get_dtype())

    def peak_between(self, line_a: FreeIfNotReusedLine, line_b: AllocateLine):
        return self.segmented_tree.summarize_range(
            line_a.scheduler_node_index + 1, line_b.scheduler_node_index - 1
        )

    def update_peak_between(self, line_a: FreeIfNotReusedLine, line_b: AllocateLine):
        if line_a.scheduler_node_index + 1 == line_b.scheduler_node_index:
            return
        self.segmented_tree.update_range(
            line_a.scheduler_node_index + 1,
            line_b.scheduler_node_index - 1,
            self._get_size(line_b.node),
        )


@dataclasses.dataclass
class AllocateLine(MemoryPlanningLine):
    """Represents a buffer allocation during memory planning."""

    node: BufferLike
    comm_buffer: bool = False

    def __post_init__(self):
        if V.graph.scheduler.current_node is None:
            raise AssertionError("expected scheduler.current_node to be set")
        # The index is only meaningful within this scheduler's node list: an inlined
        # subgraph emits its lines into the parent's list while V.graph is the
        # SUBGRAPH. See should_reuse_buffer.
        self.scheduler = V.graph.scheduler
        self.scheduler_node_index = V.graph.scheduler.nodes.index(
            V.graph.scheduler.current_node
        )

    def should_reuse_buffer(self, free_line: FreeIfNotReusedLine, size: int) -> bool:
        if self.comm_buffer:
            return True
        if free_line.scheduler is not self.scheduler:
            # A parent free paired with an allocation from an inlined invoke_subgraph
            # region. codegen_invoke_subgraph inlines without the EnterSubgraphLine /
            # ExitSubgraphLine bracket codegen_switch and codegen_while_loop wrap their
            # branches in, and only that bracket makes memory_plan_reuse push a fresh
            # MemoryPlanningState and swap estimate_peak. So the region's lines land in
            # the parent's pool, scored against the parent's tree, and the two
            # scheduler_node_index values index different node lists: the adjacency
            # test below is meaningless and summarize_range raises on the inverted
            # range. Bailing out costs regions the cross-boundary reuse that cond and
            # while_loop keep.
            # TODO: bracket the region instead. EnterSubgraphLine.codegen calls
            # code.do_indent(), which needs an enclosing Python block statement -- an
            # if/while branch emits one, a region does not.
            return False
        if free_line.scheduler_node_index + 1 == self.scheduler_node_index:
            return True
        overall_peak_memory = self.wrapper.estimate_peak.overall_peak_memory
        peak_memory_in_range = self.wrapper.estimate_peak.peak_between(free_line, self)
        new_peak_memory = size + peak_memory_in_range
        return new_peak_memory <= overall_peak_memory

    def plan(self, state: MemoryPlanningState) -> MemoryPlanningLine:
        if self.node.get_name() in V.graph.removed_buffers:
            return NullLine(self.wrapper)

        if self.comm_buffer:
            # Comm buffers use separate pool (comm-comm reuse only)
            key = comm_buffer_reuse_key(self.node)
            if config.allow_buffer_reuse and state.comm_buffer_contains(key):
                free_line = state.comm_buffer_pop(key)
                free_line.is_reused = True
                return ReuseLine(
                    self.wrapper, free_line.node, self.node, comm_buffer=True
                )
            return self

        # Regular buffer reuse
        # Stream is part of the key, so cross-stream reuse is naturally prevented.
        key = buffer_reuse_key(self.node)
        if config.allow_buffer_reuse and key in state:
            free_line = state.pop(key)
            if not self.wrapper.borrows(self.node) and self.wrapper.borrows(
                free_line.node
            ):
                # A buffer that doesn't borrow (e.g. an output) must not take
                # over borrowed memory.
                state.push(key, free_line)
                return self
            size = V.graph.sizevars.optimization_hint(
                V.graph.get_allocation_storage_size(self.node), fallback=0
            ) * get_dtype_size(self.node.get_dtype())
            if self.should_reuse_buffer(free_line, size):
                free_line.is_reused = True
                self.wrapper.estimate_peak.update_peak_between(free_line, self)
                return ReuseLine(self.wrapper, free_line.node, self.node)
            else:
                state.push(key, free_line)
                return self

        if self.node.get_device_or_error().type == "cpu":
            static_shape = self.wrapper.static_shape_for_buffer_or_none(self.node)
            if static_shape is not None:
                state.total_allocated_buffer_size += int(
                    functools.reduce(operator.mul, static_shape, 1)
                )

        return self

    def codegen(self, code: IndentedBuffer) -> None:
        if self.node.get_name() in V.graph.removed_buffers:
            raise AssertionError(
                f"buffer {self.node.get_name()} was removed but is being freed"
            )
        if self.comm_buffer:
            self._codegen_comm_buffer(code)
        else:
            code.writeline(self.wrapper.make_buffer_allocation(self.node))

    def _codegen_comm_buffer(self, code: IndentedBuffer) -> None:
        """Generate allocation code for comm buffers."""
        name = self.node.get_name()
        device = self.node.get_device()
        if not (device is not None and device.index is not None):
            raise AssertionError(
                f"Comm buffer requires a valid accelerator device with index, got {device}"
            )
        dtype = self.node.get_dtype()
        shape = tuple(self.node.get_size())
        stride = tuple(self.node.get_stride())
        layout = self.node.get_output_spec()
        if not isinstance(layout, ir.CommBufferLayout):
            raise AssertionError(f"expected CommBufferLayout, got {type(layout)}")
        comm_buffer_type = layout.comm_buffer_type
        group_name = layout.group_name

        if comm_buffer_type == ir.CommBufferType.SYMM_MEM:
            # [device-as-parameter] under compile-on-one-rank the comm buffer must follow
            # the running rank's device, not the compile-time index.
            if _coor_enabled():
                device_arg = (
                    f'torch.device("{device.type}", '
                    f"{V.graph.device_ops.current_device_idx_expr()})"
                )
            else:
                device_arg = f'torch.device("{device.type}:{device.index}")'
            line = (
                f"{name} = empty_strided_p2p("
                f"{self.wrapper.codegen_shape_tuple(shape)}, "
                f"{self.wrapper.codegen_shape_tuple(stride)}, "
                f"{dtype}, "
                f"{device_arg}, "
                f'group_name="{group_name}", '
                # alloc_id keys a process-global persistent-allocation map
                # (SymmetricMemory.cpp) that outlives the graph and rejects
                # same-id allocations of differing size. Draw from secrets, not
                # the global random module, which is frequently reseeded (e.g.
                # TestCase.setUp calls random.seed()) and would yield colliding
                # ids across graphs.
                f"alloc_id={secrets.randbits(64)})"
            )
        else:
            raise NotImplementedError(
                f"Unsupported comm buffer type: {comm_buffer_type}"
            )
        code.writeline(line)

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        if self.comm_buffer:
            return converter._generate_comm_buffer_allocate
        return converter._generate_allocate


@dataclasses.dataclass
class FreeIfNotReusedLine(MemoryPlanningLine):
    node: BufferLike
    is_reused: bool = False
    comm_buffer: bool = False

    def __post_init__(self):
        if V.graph.scheduler.current_node is None:
            raise AssertionError("expected scheduler.current_node to be set")
        # See AllocateLine.__post_init__ -- the index is only meaningful
        # relative to this scheduler's node list.
        self.scheduler = V.graph.scheduler
        self.scheduler_node_index = V.graph.scheduler.nodes.index(
            V.graph.scheduler.current_node
        )

    def plan(self, state: MemoryPlanningState) -> MemoryPlanningLine:
        if len(self.node.get_inputs_that_alias_output()) > 0:
            return self
        if isinstance(self.node.layout, ir.MultiOutputLayout):
            return self
        if self.is_reused:
            raise AssertionError("expected line to not be reused")
        if self.node.get_name() in V.graph.removed_buffers:
            return NullLine(self.wrapper)
        if self.node.get_name() in V.graph.never_reuse_but_free_buffers:
            # Emit the free but keep the storage out of the reuse pool: freeing
            # only drops inductor's own reference, so a tensor retained behind
            # inductor's back (stashed away by an effectful op) survives.
            return self
        if config.allow_buffer_reuse:
            if self.comm_buffer:
                # Comm buffers use separate pool (comm-comm reuse only)
                key = comm_buffer_reuse_key(self.node)
                state.comm_buffer_push(key, self)
            else:
                key = buffer_reuse_key(self.node)
                state.push(key, self)
        return self

    def codegen(self, code: IndentedBuffer) -> None:
        if self.node.get_name() in V.graph.removed_buffers:
            raise AssertionError(
                f"buffer {self.node.get_name()} was removed but is being freed"
            )
        if not self.is_reused:
            line = self.wrapper.make_buffer_free(self.node)
            if self.comm_buffer:
                layout = self.node.get_output_spec()
                if not isinstance(layout, ir.CommBufferLayout):
                    raise AssertionError(
                        f"expected CommBufferLayout, got {type(layout)}"
                    )
                code.writeline(f"{line} # {layout.comm_buffer_type.value} buffer free")
            else:
                code.writeline(line)

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        if self.comm_buffer:
            return converter._generate_comm_buffer_free
        return converter._generate_free_if_not_reused


@dataclasses.dataclass
class ReinterpretLine(MemoryPlanningLine):
    node: BufferLike
    reused_as: BufferLike
    layout: ir.Layout

    def plan(self, state: MemoryPlanningState) -> MemoryPlanningLine:
        return self

    def codegen(self, code: IndentedBuffer) -> None:
        if not isinstance(self.layout, ir.NonOwningLayout):
            raise AssertionError(f"expected NonOwningLayout, got {type(self.layout)}")
        if not isinstance(self.layout.view, ir.ReinterpretView):
            raise AssertionError(
                f"expected ReinterpretView, got {type(self.layout.view)}"
            )
        self.wrapper.codegen_deferred_allocation(
            self.reused_as.get_name(), self.layout.view
        )

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_reinterpret


@dataclasses.dataclass
class ReuseLine(MemoryPlanningLine):
    node: BufferLike
    reused_as: BufferLike
    delete_old: bool = True
    comm_buffer: bool = False

    def plan(self, state: MemoryPlanningState) -> MemoryPlanningLine:
        if self.node.get_name() in V.graph.removed_buffers:
            if self.reused_as.get_name() not in V.graph.removed_buffers:
                raise AssertionError(
                    f"reuse target {self.reused_as.get_name()} expected to be removed"
                )
            return NullLine(self.wrapper)
        if self.reused_as.get_name() in V.graph.removed_buffers:
            raise AssertionError(
                f"reuse target {self.reused_as.get_name()} was removed unexpectedly"
            )
        return self

    def codegen(self, code: IndentedBuffer) -> None:
        if self.node.get_name() in V.graph.removed_buffers:
            raise AssertionError(
                f"buffer {self.node.get_name()} was removed but is being freed"
            )
        if self.reused_as.get_name() in V.graph.removed_buffers:
            raise AssertionError(
                f"reuse target {self.reused_as.get_name()} was removed unexpectedly"
            )
        code.writeline(
            self.wrapper.make_buffer_reuse(self.node, self.reused_as, self.delete_old)
        )

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_reuse


class NullLine(MemoryPlanningLine):
    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_null


@dataclasses.dataclass
class MultiOutputLine(WrapperLine):
    """
    Given a MultiOutputLayout buffer, indexes actual buffer(s) from the result.
    """

    wrapper: PythonWrapperCodegen
    result_name: str
    arg_name: str
    indices: Sequence[Any]

    def codegen(self, code: IndentedBuffer) -> None:
        def codegen_list_tuple_access(basename, indices):  # type: ignore[no-untyped-def]
            if len(indices) > 0:
                itype, i = indices[0]
                if issubclass(itype, list):
                    return codegen_list_tuple_access(f"{basename}[{i}]", indices[1:])
                elif issubclass(itype, tuple):
                    # cpp wrapper code needs to use std::get<> to access a tuple
                    tuple_access = self.wrapper.codegen_tuple_access(
                        basename, self.result_name, str(i)
                    )
                    return codegen_list_tuple_access(tuple_access, indices[1:])
                elif issubclass(itype, dict):
                    return codegen_list_tuple_access(f"{basename}['{i}']", indices[1:])
                else:
                    raise AssertionError("non supported index type: ", itype)
            else:
                return basename

        value = codegen_list_tuple_access(self.arg_name, self.indices)
        code.writeline(
            f"{self.wrapper.declare}{self.result_name} = {value}{self.wrapper.ending}"
        )

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_multi_output


@dataclasses.dataclass
class IndexPutFallbackLine(WrapperLine):
    wrapper: PythonWrapperCodegen
    node: ir.IndexPutFallback
    indices: list[ir.IRNode | None]

    def codegen(self, code: IndentedBuffer) -> None:
        node = self.node
        if not ir.is_node_sequence(node.inputs):
            raise AssertionError("expected node.inputs to be a node sequence")
        (x, values) = (t.codegen_reference() for t in node.inputs[:2])
        indices = [
            idx.codegen_reference() if idx else self.wrapper.none_str
            for idx in self.indices
        ]
        # index_put_ takes (self, indices, values, accumulate), but the index
        # list is spread across inputs and the wrapper hook passes it as a
        # flattened array, so the profiling metadata is built here rather than
        # from the node's inputs. Each entry gets its own expression instead of
        # reusing the one passed to the kernel: a reinterpret view's expression
        # owns the handle it names, so the same one used in two statements
        # would be freed by the first.
        profiling_args = self.wrapper.make_profiling_args(
            [node.inputs[0], *self.indices, node.inputs[1], None]
        )

        with self.wrapper.profiled_kernel_scope(
            node.get_kernel_name(), node, profiling_args
        ):
            self.wrapper._generate_index_put_fallback(
                node.get_kernel_name(), x, indices, values, *node.codegen_const_args()
            )

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_index_put_fallback


@dataclasses.dataclass
class ScatterFallbackLine(WrapperLine):
    wrapper: PythonWrapperCodegen
    node: ir.ScatterFallback

    def codegen(self, code: IndentedBuffer) -> None:
        node = self.node
        if not ir.is_node_sequence(node.inputs):
            raise AssertionError("expected node.inputs to be a node sequence")
        if node.src_is_tensor:
            (x, index, src) = (t.codegen_reference() for t in node.inputs)
        else:
            (x, index) = (t.codegen_reference() for t in node.inputs)
            src = node.constant_args[1]
        device = d.type if (d := node.get_device()) else V.graph.device_type
        kwargs = node.codegen_kwargs()
        # scatter keeps `dim` in constant_args between its tensors, so the
        # profiling metadata is built here, in the schema order the wrapper
        # hook passes: (self, dim, index, src) followed by one entry per
        # argument codegen_kwargs emits. `src` is a scalar for the value
        # overloads.
        profiling_args = self.wrapper.make_profiling_args(
            [
                node.inputs[0],
                None,
                node.inputs[1],
                node.inputs[2] if node.src_is_tensor else None,
                *([None] * len(kwargs)),
            ]
        )
        # Record the shim the hook actually calls, not the ATen symbol the node
        # carries: a trace consumer keys on the emitted name.
        record_name = self.wrapper.scatter_fallback_kernel_name(node.get_kernel_name())
        with self.wrapper.profiled_kernel_scope(record_name, node, profiling_args):
            self.wrapper._generate_scatter_fallback(
                x,
                [x, node.constant_args[0], index, src],
                node.cpp_kernel_name,
                node.python_kernel_name,
                node.src_is_tensor,
                node.kwargs["reduce"],
                kwargs,
                device,
            )

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_scatter_fallback


@dataclasses.dataclass
class SymbolicCallArgLine(WrapperLine):
    wrapper: PythonWrapperCodegen
    arg: SymbolicCallArg
    graph: GraphLowering
    in_profile_scope: bool = False

    def codegen(self, code: IndentedBuffer) -> None:
        self.wrapper._generate_symbolic_call_arg_helper(
            self.arg, self.graph, self.in_profile_scope
        )

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_symbolic_call_arg


@dataclasses.dataclass
class UnbackedSymbolDefsLine(WrapperLine):
    wrapper: PythonWrapperCodegen
    output_name: str
    outputs: Any
    unbacked_bindings: dict[sympy.Symbol, pytree.KeyPath] | None

    def codegen(self, code: IndentedBuffer) -> None:
        self.wrapper._codegen_unbacked_symbol_defs_for_outputs(
            self.output_name, self.outputs, self.unbacked_bindings
        )

    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_unbacked_symbol_defs


@dataclasses.dataclass
class AssertSizeStrideLine(WrapperLine):
    wrapper: PythonWrapperCodegen
    name: str
    size: Sequence[Expr]
    stride: Sequence[Expr]
    op_name: str = "input"
    dtype: torch.dtype | None = None

    def codegen(self, code: IndentedBuffer) -> None:
        self.wrapper._codegen_assert_size_stride(
            code,
            self.name,
            self.wrapper.codegen_shape_tuple(self.size),
            self.wrapper.codegen_shape_tuple(self.stride),
            self.op_name,
            self.dtype,
        )

    @staticmethod
    def codegen_fx(converter: FxConverter) -> FxConversionFunc:
        return converter._generate_assert_size_stride


@dataclasses.dataclass
class GroupedAssertSizeStrideLine(WrapperLine):
    wrapper: PythonWrapperCodegen
    asserts: list[tuple[str, Sequence[Expr], Sequence[Expr]]]
    op_name: str = "input"

    def codegen(self, code: IndentedBuffer) -> None:
        self.wrapper._codegen_assert_size_stride_grouped(
            code,
            [
                (
                    name,
                    self.wrapper.codegen_shape_tuple(size),
                    self.wrapper.codegen_shape_tuple(stride),
                )
                for name, size, stride in self.asserts
            ],
            self.op_name,
        )

    @staticmethod
    def codegen_fx(converter: FxConverter) -> FxConversionFunc:
        return converter._generate_assert_size_stride


@dataclasses.dataclass
class AssertAlignmentLine(WrapperLine):
    wrapper: PythonWrapperCodegen
    name: str
    alignment: int
    op_name: str

    def codegen(self, code: IndentedBuffer) -> None:
        self.wrapper._codegen_assert_alignment(
            code, self.name, self.alignment, self.op_name
        )

    @staticmethod
    def codegen_fx(converter: FxConverter) -> FxConversionFunc:
        return converter._generate_assert_alignment


@dataclasses.dataclass
class AssertDivByZeroLine(WrapperLine):
    """Deferred AOTI runtime check that a sizevar divisor is non-zero.

    Queued from CppWrapperCpu.codegen_cpp_sizevar during the build phase
    and replayed at the position of use so the check lands after the
    declarations of any unbacked symbols it references.
    """

    wrapper: PythonWrapperCodegen
    divisor: str
    op_name: str

    def codegen(self, code: IndentedBuffer) -> None:
        self.wrapper._codegen_assert_div_by_zero(code, self.divisor, self.op_name)


BufferName = str
Line = MemoryPlanningLine | LineContext


def _resolve_nested_output(
    outputs: Any, keypath: pytree.KeyPath
) -> tuple[ir.IRNode, pytree.KeyPath]:
    """Follow ``SequenceKey`` entries into (possibly nested) custom-op outputs
    until reaching the IR node an unbacked symbol is bound to, returning that
    node together with the keypath entries that still apply to it.
    """
    # Fast path for a single output. When a fallback kernel returns a list
    # consisting of a single tensor, the output is a MultiOutput with non-empty
    # indices, and we strip the leading keypath entry.
    if len(outputs) == 1 and isinstance(outputs[0], ir.IRNode):
        single_output = outputs[0]
        remaining = (
            keypath[1:]
            if isinstance(single_output, ir.MultiOutput) and single_output.indices
            else keypath
        )
        return single_output, remaining

    # Otherwise descend through nested list/tuple containers via SequenceKeys.
    current_output = outputs
    remaining_keypath = keypath
    while isinstance(current_output, (list, tuple)):
        if not remaining_keypath or not isinstance(
            remaining_keypath[0], pytree.SequenceKey
        ):
            raise AssertionError(
                "expected SequenceKey while traversing nested "
                f"outputs, got {remaining_keypath}"
            )
        key = remaining_keypath[0]
        if not 0 <= key.idx < len(current_output):
            raise AssertionError(
                f"output index {key.idx} is out of range for "
                f"{type(current_output).__name__} with "
                f"{len(current_output)} elements"
            )
        current_output = current_output[key.idx]
        remaining_keypath = remaining_keypath[1:]
    if not isinstance(current_output, ir.IRNode):
        raise AssertionError(f"expected IRNode output, got {type(current_output)}")
    return current_output, remaining_keypath


def _borrow_graph_pool_device(graph: GraphLowering) -> int | None:
    """The device whose cudagraph pool the graph's `call` borrows, if any; see
    config.triton.borrow_cudagraph_pool."""
    if (
        not config.triton.borrow_cudagraph_pool
        # Its pool allocations bypass the escape analysis.
        or config.memory_planning
        # A cudagraphed graph's call runs only to warm up and record, or, with
        # graph partitions, replays its partitions in the middle of the call,
        # over memory a borrow scope would hand out.
        or config.triton.cudagraphs
        or graph.cpp_wrapper
        or "cuda" not in graph.device_types
        or len(graph.device_idxs) != 1
    ):
        return None
    return next(iter(graph.device_idxs))


def _mutated_names(node: ir.IRNode) -> list[str]:
    """Buffers `node` mutates, including through a fallback's MutationOutputs."""
    names = list(node.get_mutation_names())
    for out in getattr(node, "mutation_outputs", ()):
        names.extend(out.get_mutation_names())
    return names


def borrow_escaping_buffers(graph: GraphLowering) -> OrderedSet[str]:
    """Buffers whose storage an output or a mutated input of `graph` can share.

    For a graph partition `graph` is the root graph; for a subgraph, its own
    outputs, which may reach the root's.
    """
    escaping = OrderedSet[str]()
    pending = [*graph.get_output_names(), *graph.mutated_inputs]
    scheduler = getattr(graph, "scheduler", None)
    mutation_real_name = scheduler.mutation_real_name if scheduler is not None else {}
    while pending:
        name = pending.pop()
        if name in escaping:
            continue
        escaping.add(name)
        if name in mutation_real_name:
            pending.append(mutation_real_name[name])
        buf = graph.try_get_buffer(name)
        if not isinstance(buf, ir.Buffer):
            continue
        layout = buf.get_output_spec()
        if isinstance(layout, ir.NonOwningLayout):
            pending.append(layout.view.get_name())
        elif isinstance(layout, ir.MutationLayoutSHOULDREMOVE):
            pending.append(layout.get_buffer().get_name())
        op = buf.get_defining_op()
        if isinstance(op, (ir.InvokeSubgraph, ir.Switch, ir.SubgraphBuffer)):
            # A subgraph can return its operands (e.g. a forward subgraph saving
            # an input for backward), so treat them all as escaping.
            for inp in op.inputs:
                if not isinstance(inp, ir.IRNode):
                    continue
                try:
                    pending.append(inp.get_name())
                except (AttributeError, NotImplementedError):
                    pass
        elif isinstance(op, ir.MultiOutput):
            # The storage comes from the kernel that returned the tuple.
            pending.extend(
                inp.get_name() for inp in op.inputs if isinstance(inp, ir.IRNode)
            )
        elif op is not None:
            # Extern kernels whose output is a view or alias of an input:
            # aliasing fallbacks (e.g. _c10d_functional.wait_tensor),
            # ComplexView, SetSourceTensorKernel, ShallowCopyDataKernel.
            if not isinstance(op, ir.Buffer):
                raise AssertionError(f"expected a buffer, got {op}")
            pending.extend(op.get_inputs_that_alias_output())
    return escaping


class PythonWrapperCodegen(CodeGen):
    """
    Generate outer wrapper in Python that calls the kernels.
    """

    supports_caching: bool = True  # Whether the output code is cacheable.
    preserve_zero_dim_tensor_args: bool = False

    def __init__(self):
        super().__init__()
        self._last_default_stream_device: int | None = None
        self._pending_input_asserts: dict[
            str, tuple[Sequence[Expr], Sequence[Expr]]
        ] = {}
        self._pending_alignment_copies: OrderedSet[str] = OrderedSet()
        # Inputs read on more than one stream get a copy_if_misaligned per
        # consuming stream (each cloning a preserved copy of the original), so
        # every stream is ordered after its own aligned clone.  A single shared
        # copy would leave other streams reading a clone made on -- and ordered
        # only after -- the first reader's stream, a cross-stream race.  These
        # track the reclassified inputs, the saved originals, and the stream
        # each working name is currently aligned for.
        self._multistream_alignment_copies: OrderedSet[str] = OrderedSet()
        self._alignment_orig_saved: OrderedSet[str] = OrderedSet()
        self._alignment_aligned_stream: dict[str, int] = {}
        self._names_iter: Iterator[int] = count()
        self.args_to_buffers: dict[
            str, None | ir.TensorBox | ir.Buffer | ir.TorchBindObject
        ] = {}
        self.imports = IndentedBuffer()
        self.header = make_codegen_buffer()
        self.prefix = make_codegen_buffer()
        self.suffix = IndentedBuffer()
        self.kernel_declarations = IndentedBuffer()
        self.wrapper_call = make_codegen_buffer()
        self.kernel_autotune_defs = IndentedBuffer()
        self.kernel_autotune_calls = IndentedBuffer()
        self.subgraph_definitions = IndentedBuffer()
        # Each module-level Triton kernel's (name in source, source,
        # compile_on_first_launch), which AsyncCompile builds it from; see
        # PyCodeCache.load_by_key_path.
        self.kernel_sources: dict[str, tuple[str, str, bool]] = {}
        # Cache keys of the kernel modules whose benchmark harness
        # emit_triton_kernel_definition cut from the module-level kernel.
        self.kernel_harness_modules: list[str] = []
        # The names the finished module uses, which decide each _LineIfNamesUsed; None
        # until _generate scans the module, and until then every such line is emitted.
        self.used_names: OrderedSet[str] | None = None
        self.scanning_for_uses = False
        # The lines write_if_used wrote. The FX wrapper writes this header too but has
        # its own _generate, which never scans, so it keeps every line.
        self.conditional_lines: list[_LineIfNamesUsed] = []
        # The names each subgraph uses, which the subgraph's own scan adds, since the
        # root splices its code in unscanned.
        self.names_used_unscanned: OrderedSet[str] = OrderedSet()
        # Each module-level kernel that reads its launch config from KERNEL_CONFIGS, and
        # that config, which generate_and_run_autotune_block fills in.
        self.kernel_configs: dict[str, dict[str, Any] | None] = {}
        # kernel_autotune_names across the root and its subgraphs: the kernels whose
        # config the autotune block chooses.
        self.kernel_autotune_names_all_graphs: OrderedSet[str] = OrderedSet()
        self.kernel_autotune_names: OrderedSet[str] = OrderedSet()
        # The device type of each kernel, across the root and its subgraphs, that the
        # autotune block keeps at its first config because of its device asserts.
        self.kernels_kept_for_asserts: dict[str, str] = {}
        # Kernel argument name -> cached tensor and its lifetime/storage metadata.
        self.kernel_autotune_example_arg_cache: dict[str, AutotuneExampleArg] = {}
        # Base buffer name -> generated backing tensor and its last consuming kernel.
        self.kernel_autotune_storage_cache: dict[str, AutotuneStorage] = {}
        self.kernel_autotune_tmp_arg_idx: int = 0
        self.kernel_autotune_storage_idx: int = 0
        # Values chosen for unbacked symbols in the autotune block, so all
        # example values agree; created on first use.
        self.kernel_autotune_hint_state: ConsistentHintState | None = None
        # If the generated source code is exactly the same, reuse the
        # pre-existing kernel for it
        self.src_to_kernel: dict[str, str] = {}
        self.kernel_numel_expr: OrderedSet[tuple[str, GraphLowering]] = OrderedSet()
        # Nesting depth of the kernel-profiling {} scope blocks currently open.
        # A symbolic numel emitted inside one is block-scoped, so it has to be
        # redeclared rather than assigned. Only the guard begin/end pair keeps
        # this up to date, so a block opened any other way -- the C shim writes
        # its own braces -- does not register; anything emitting a numel inside
        # one has to maintain the depth too.
        self.kernel_profile_scope_depth: int = 0
        # Index in self.lines of the `{` opening the outermost profiling block
        # currently being collected, or None when there is none. A declaration
        # that has to stay visible after the block closes is inserted there,
        # which puts it in front of the brace, instead of appended.
        self.kernel_profile_scope_hoist_index: int | None = None
        self.lines: list[Line] = []
        self.declare = ""
        self.declare_maybe_reference = ""
        self.ending = ""
        self.comment = "#"
        self.none_str = "None"
        self.move_begin = "std::move(" if V.graph.cpp_wrapper else ""
        self.move_end = ")" if V.graph.cpp_wrapper else ""
        # See borrow_graph_pool_device.
        self._borrow_device = _borrow_graph_pool_device(V.graph)
        # Set by codegen this design doesn't cover; the graph then doesn't borrow.
        self._borrow_opt_out: str | None = None
        self.last_seen_device_guard_index: int | None = None
        # Number of device guards currently open. Guards can nest, so each level
        # gets its own EnterDeviceContextManagerLine.prev_device_var.
        self._device_guard_depth = 0
        # [device-as-parameter] CooR harness render mode, resolved once and cached:
        # None = unresolved, False = compile-on-one-rank off, else the current accelerator.
        self._coor_current_accelerator: torch.device | Literal[False] | None = None
        self.supports_intermediate_hooks = True
        self.user_defined_kernel_cache: dict[
            tuple[Any, ...], tuple[str, Any, dict[str, Any]]
        ] = {}
        self.unbacked_symbol_decls: OrderedSet[str] = (
            OrderedSet()
        )  # str of sympy.Symbol
        self.computed_sizes: OrderedSet[sympy.Symbol] = OrderedSet()
        self.launcher_fn_name = None
        # This function can be overridden to change the launcher name
        self.set_launcher_fn_name()

        # this is used for tracking which GraphLowering instance---parent graph
        # or (nested) subgraph---is currently codegened; the primary use case is
        # including the graph instance into a cache key to avoid cross-graph
        # caching during lowering of nested subgraphs
        self.codegened_graph_stack = []
        self.computed_sizes_stack = []

        self.write_header()

        if not is_codegen_graph_partition_subgraph(self):
            # See [Note: Removed Graph Partition Arguments]
            self.write_prefix()

        # Queue before kernel codegen; partition prefixes are written afterwards.
        if config.size_asserts and not V.graph.is_const_graph:
            self.codegen_input_size_asserts()

        self.write_kernel_autotune_defs_header()

        if not V.graph.aot_mode:
            for name, hashed in V.graph.constant_reprs.items():
                # include a hash so our code cache puts different constants into different files
                self.write_constant(name, hashed)

        self.allocated = OrderedSet[BufferName]()
        self.freed = OrderedSet[BufferName]()

        # maps from reusing buffer to reused buffer
        self.reuses: dict[BufferName, BufferName] = {}

        self.write_get_raw_stream = functools.lru_cache(None)(  # type: ignore[assignment]
            self.write_get_raw_stream
        )

        @functools.cache
        def add_import_once(line: str) -> None:
            self.imports.writeline(line)
            if config.triton.autotune_at_compile_time:
                self.kernel_autotune_calls.writeline(line)

        self.add_import_once = add_import_once
        self._metas: dict[str, str] = {}
        self._meta_vars: OrderedSet[str] = OrderedSet()
        self.multi_kernel_state = MultiKernelState()
        self.already_codegened_subgraphs: OrderedSet[str] = OrderedSet()
        self.allocated_workspaces: dict[str, Any] = {}
        # True inside capture_lines(). While set, generate_workspace_allocation and
        # generate_workspace_deallocation write nothing: the captured lines go into
        # a branch of a dispatch line (ConditionalKernelDispatchLine), and the caller
        # allocates and frees the workspaces once around it instead. They cannot live
        # inside a branch: memory planning only sees top-level lines, and a per-graph
        # workspace (e.g. cooperative-reduction semaphores) is allocated by the first
        # kernel that needs it and reused by later ones, so it must not be in a
        # branch that may not run.
        self._capturing_lines = False

        # intermediate tensor value printing utility
        self.debug_printer = DebugPrinterManager(
            debug_printer_level=config.aot_inductor.debug_intermediate_value_printer,
            use_array_ref=config.aot_inductor.allow_stack_allocation,
        )

        # Additional files that are dependent to the wrapper (ex. cubin files)
        self.additional_files = []

        # Precompiled kernel .so paths to link into the JIT cpp_wrapper
        # (e.g. CUTLASS, ROCm CK). Populated by the scheduling layer when
        # cpp_wrapper is set and not aot_mode.
        self.external_kernel_libs: OrderedSet[str] = OrderedSet()

    @staticmethod
    def create(
        is_subgraph: bool,
        subgraph_name: str | None,
        parent_wrapper: PythonWrapperCodegen | None,
        partition_signatures: ir.GraphPartitionSignature | None = None,
    ):
        if is_subgraph:
            if subgraph_name is None:
                raise AssertionError("expected subgraph_name to be set")
            if parent_wrapper is None:
                raise AssertionError("expected parent_wrapper to be set")
            return SubgraphPythonWrapperCodegen(
                subgraph_name, parent_wrapper, partition_signatures
            )
        return PythonWrapperCodegen()

    def set_launcher_fn_name(self) -> None:
        # pyrefly: ignore [bad-assignment]
        self.launcher_fn_name = "call"

    def write_constant(self, name: str, hashed: str) -> None:
        self.header.writeline(f"{name} = None  # {hashed}")

    def _preamble_imports(self) -> tuple[str, ...]:
        return (
            "from ctypes import c_void_p, c_long, c_int",
            "import torch",
            "import math",
            "import random",
            "import os",
            "import tempfile",
            "from math import inf, nan",
            "from cmath import nanj",
            "from torch._inductor.hooks import run_intermediate_hooks",
            "from torch._inductor.utils import maybe_profile",
            "from torch._inductor.codegen.memory_planning import _align as align",
            "from torch import device, empty_strided",
            "from torch._inductor.select_algorithm import extern_kernels",
        )

    def _preamble_bindings(self) -> tuple[str, ...]:
        guards = "torch._C._dynamo.guards"
        return (
            "aten = torch.ops.aten",
            "inductor_ops = torch.ops.inductor",
            "_quantized = torch.ops._quantized",
            f"assert_size_stride = {guards}.assert_size_stride",
            f"assert_size_stride_grouped = {guards}.assert_size_stride_grouped",
            f"assert_alignment = {guards}.assert_alignment",
            f"empty_strided_cpu = {guards}._empty_strided_cpu",
            f"empty_strided_cpu_pinned = {guards}._empty_strided_cpu_pinned",
            f"empty_strided_cuda = {guards}._empty_strided_cuda",
            f"empty_strided_xpu = {guards}._empty_strided_xpu",
            f"empty_strided_mtia = {guards}._empty_strided_mtia",
            f"empty_strided_mps = {guards}._empty_strided_mps",
            f"reinterpret_tensor = {guards}._reinterpret_tensor",
            f"alloc_from_pool = {guards}._alloc_from_pool",
            "async_compile = AsyncCompile()",
        )

    def write_if_used(
        self, buf: IndentedBuffer, line: str, names: tuple[str, ...] | None = None
    ) -> None:
        """Write a line that is kept only if the module uses a name in ``names``, by
        default the names the import or binding on it binds. A kept line uses the names
        it reads: a binding's right-hand side, or all of a line given ``names``."""
        binds = names is None
        if names is None:
            names = self._names_bound_by(line)
            if "torch" in names:
                # The rest of the preamble is written in terms of it.
                buf.writeline(line)
                return
        self.conditional_lines.append(_LineIfNamesUsed(line, names, self, binds))
        buf.writeline(self.conditional_lines[-1])

    @staticmethod
    def _names_bound_by(line: str) -> tuple[str, ...]:
        """The names bound by ``line``: ``x = ...``, ``import a.b[ as c], ...`` or
        ``from m import a[ as b], ...`` on a single line."""
        if m := re.fullmatch(r"(\w+) = .+", line):
            return (m.group(1),)
        if m := re.fullmatch(r"(import|from [\w.]+ import) ([\w., ]+)", line):
            names = []
            for item in m.group(2).split(","):
                target, _, alias = item.strip().partition(" as ")
                # `import a.b` binds `a`.
                name = alias or target.split(".")[0]
                if re.fullmatch(r"\w+", name):
                    names.append(name)
            if len(names) == m.group(2).count(",") + 1:
                return tuple(names)
        raise AssertionError(
            f"cannot tell what {line!r} binds; write it with an explicit `names`"
        )

    def write_omitted_from_scan(self, buf: IndentedBuffer, code: str) -> None:
        """Splice ``code`` into ``buf`` as one line, so that leaving it out of the scan
        costs nothing per line of it."""
        block = IndentedBuffer()
        block.splice(code)
        text = block.getvalue().rstrip("\n")
        # Written as lines of their own: splice takes a line's leading whitespace,
        # newlines included, as its indent.
        code_start = len(text) - len(text.lstrip("\n"))
        buf.writelines([""] * code_start)
        if text:
            buf.writeline(_OmittedFromScan(text[code_start:], self))

    def needs_use_scan(self) -> bool:
        """Whether _generate scans the finished module for uses of the preamble's names."""
        return bool(self.conditional_lines)

    def names_used_in(self, module: IndentedBuffer) -> OrderedSet[str]:
        """The names ``module`` uses, leaving out what write_omitted_from_scan wrote."""
        self.scanning_for_uses = True
        try:
            text = module.getvalue()
        finally:
            self.scanning_for_uses = False
        # Each kernel's provenance comment names its source ops ("Original ATen:
        # [aten.mul, ...]"), so whole-line comments are not uses. Trailing comments and
        # strings still count, which can only keep a line.
        return OrderedSet(
            word
            for line in text.splitlines()
            if not line.lstrip().startswith("#")
            for word in re.findall(r"\w+", line)
        )

    def scan_for_used_names(self, module: IndentedBuffer) -> None:
        """Record which names ``module``, the finished wrapper, uses."""
        used = self.names_used_in(module) | self.names_used_unscanned
        if self.kernel_sources:
            # Run as a script, the module compiles its module-level kernels, which the
            # scan leaves out, at async_compile.wait.
            used.add("async_compile")
        # A kept line uses the names it reads, which another line may bind:
        # `async_compile = AsyncCompile()`.
        reads = []
        for line in self.conditional_lines:
            text = line.line.partition(" = ")[2] if line.binds else line.line
            reads.append((line.names, re.findall(r"(?<![.\w])\w+", text)))
        while (
            new := OrderedSet(
                word
                for names, words in reads
                if not used.isdisjoint(names)
                for word in words
            )
            - used
        ):
            used |= new
        self.used_names = used

    def write_header(self) -> None:
        """Write the header section of the generated Python wrapper code."""
        context = torch._guards.TracingContext.try_get()
        aot_config_comment = ""
        if context is not None and context.aot_graph_name is not None:
            aot_config_comment = f"# AOT ID: {context.aot_graph_name}"
        inductor_debug_utils = ""
        if int(config.aot_inductor.debug_intermediate_value_printer) > 0:
            inductor_debug_utils = "from torch._inductor.codegen.debug_utils import _print_debugging_tensor_value_info"
        elif torch._inductor.config.test_configs.track_memory_lifecycle:
            inductor_debug_utils = (
                "from torch._inductor.runtime.debug_utils import tracked_empty_strided"
            )

        if aot_config_comment:
            self.imports.writeline(aot_config_comment)
        for line in self._preamble_imports():
            self.write_if_used(self.imports, line)
        async_compile_import = f"from {async_compile.__name__} import AsyncCompile"
        self.write_if_used(self.imports, async_compile_import)
        if inductor_debug_utils:
            self.imports.writeline(inductor_debug_utils)
        for line in self._preamble_bindings():
            self.write_if_used(self.header, line)
        try:
            # Only add empty_strided_p2p() if distributed and SymmetricMemory
            # is available
            from torch._C._distributed_c10d import _SymmetricMemory  # noqa: F401

            p2p = "torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p"
            self.write_if_used(self.header, f"empty_strided_p2p = {p2p}")
        except (AttributeError, ImportError):
            pass
        if config.annotate_training:
            self.header.writeline("from torch.cuda import nvtx")
        if config.triton.cudagraph_kernel_annotations:
            self.header.writeline("from torch.cuda import _graph_annotations")
        if config.triton.proton_profiling:
            self.header.writeline("import triton.profiler as proton")
            self.header.writeline("import triton.profiler.language as pl")
            self.header.writeline(
                "from triton.profiler.hooks import HookManager as _ProtonHookManager"
            )
            self.header.writeline("import triton")
            self.header.writeline("import atexit")
            self.header.writeline("import os")
            self.header.writeline(
                "triton.set_allocator(lambda size, align, stream: "
                "torch.empty(size, dtype=torch.uint8, device='cuda'))"
            )
            output_dir = config.triton.proton_output_dir or os.path.join(
                get_debug_dir(), "proton"
            )
            self.header.writeline(f'os.makedirs("{output_dir}", exist_ok=True)')
            proton_name = f'os.path.join("{output_dir}", "inductor")'
            trace_path = f'os.path.join("{output_dir}", "inductor.chrome_trace")'
            group_by_sm = config.triton.proton_group_by_sm
            split_invocations = config.triton.proton_split_invocations
            per_cta_occupancy = config.triton.proton_per_cta_occupancy
            self.header.writeline(
                "from torch._inductor.runtime.proton_utils import process_proton_trace as _proton_process_trace"
            )
            self.header.splice(
                f"""
                def _proton_finalize_and_postprocess():
                    proton.finalize()
                    _trace_path = {trace_path}
                    if os.path.exists(_trace_path):
                        _proton_process_trace(
                            _trace_path,
                            group_by_sm={group_by_sm},
                            split_invocations={split_invocations},
                            per_cta_occupancy={per_cta_occupancy},
                        )
                """
            )
            # Start proton before kernel compilation (instrumentation backend needs to hook JIT)
            self.header.writeline(
                "if not _ProtonHookManager.active_hooks: "
                f'proton.start({proton_name}, backend="instrumentation", data="trace"); '
                "atexit.register(_proton_finalize_and_postprocess)"
            )
            self.header.writeline('pl.enable_semantic("triton")')

    def include_extra_header(self, header: str):
        pass

    def write_kernel_autotune_defs_header(self) -> None:
        self.kernel_autotune_defs.splice(
            f"""
                import torch
                from math import inf, nan
                from torch._dynamo.testing import rand_strided
                from torch._dynamo.utils import preserve_rng_state
                from torch._inductor.select_algorithm import AlgorithmSelectorCache
                from {async_compile.__name__} import AsyncCompile

                async_compile = AsyncCompile()
                generate_example_value = AlgorithmSelectorCache.generate_example_value
                empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
                empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
            """
        )

        try:
            from torch._C import _cuda_getCurrentRawStream  # noqa: F401

            self.kernel_autotune_defs.splice(
                """
                get_raw_stream = torch._C._cuda_getCurrentRawStream
                """,
                strip=True,
            )
        except (ImportError, AttributeError):
            pass

    @cache_on_self
    def write_triton_header_once(self) -> None:
        graph_utils = f"from {triton_heuristics.__name__} import start_graph, end_graph"
        triton_imports = ("import triton", "import triton.language as tl", graph_utils)
        if config.triton.autotune_at_compile_time:
            self.kernel_autotune_calls.writeline("")
            self.kernel_autotune_calls.writelines(triton_imports)
            self.kernel_autotune_calls.writeline(
                V.graph.device_ops.import_get_raw_stream_as("get_raw_stream")
            )
        if not V.graph.cpp_wrapper:
            for line in triton_imports:
                self.write_if_used(self.imports, line)
            self.imports.writeline(
                V.graph.device_ops.import_get_raw_stream_as("get_raw_stream")
            )

    def write_get_raw_stream_header(self) -> None:
        import_get_raw_stream_str = V.graph.device_ops.import_get_raw_stream_as(
            "get_raw_stream"
        )
        if config.triton.autotune_at_compile_time:
            if not self.kernel_autotune_calls.contains(import_get_raw_stream_str):
                self.kernel_autotune_calls.writeline(import_get_raw_stream_str)
        if not V.graph.cpp_wrapper:
            if not self.imports.contains(import_get_raw_stream_str):
                self.imports.writeline(import_get_raw_stream_str)

    @cache_on_self
    def write_get_raw_stream_header_once(self) -> None:
        self.write_get_raw_stream_header()

    def add_meta_once(self, meta: TritonMetaParams) -> str:
        # pyrefly: ignore [bad-assignment]
        meta = repr(meta)
        if meta not in self._metas:
            var = f"meta{len(self._metas)}"
            # pyrefly: ignore [unsupported-operation]
            self._metas[meta] = var
            self.header.writeline(f"{var} = {meta}")
            if config.triton.autotune_at_compile_time:
                self.kernel_autotune_calls.writeline(f"{var} = {meta}")
                self._meta_vars.add(var)
        # pyrefly: ignore [bad-index, index-error]
        return self._metas[meta]

    @cache_on_self
    def get_output_refs(self) -> list[str]:
        # Graph partition returns the mutated buffer, so the mutating op's name is
        # only bound inside the partition function.
        scheduler = V.graph.scheduler
        mutations = scheduler.mutation_real_name.items() if scheduler else ()
        # A mutated graph input may already be freed, since only the mutating op's
        # buffer is tracked for liveness.
        real_names = {k: v for k, v in mutations if v in V.graph.name_to_buffer}
        return [
            real_names.get(ref := x.codegen_reference(self.wrapper_call), ref)
            for x in self.get_graph_outputs()
        ]

    def mark_output_type(self) -> None:
        return

    def get_graph_inputs(
        self,
    ) -> dict[str, ir.TensorBox | ir.TorchBindObject | sympy.Expr]:
        return V.graph.graph_inputs

    def get_graph_outputs(self) -> list[IRNode]:
        return V.graph.graph_outputs

    def codegen_input_size_asserts(self) -> None:
        for name, buf in self.get_graph_inputs().items():
            if isinstance(
                buf,
                (
                    sympy.Basic,
                    ir.TorchBindObject,
                    ir.GeneratorState,
                    ir.OpaqueObjectState,
                ),
            ):
                continue

            # a graph partition may take an IRNode output from a previous partition
            if name not in V.graph.graph_input_names:
                continue

            # comparing strides for 0 size tensor is tricky. Ignore them for now.
            if sympy_product(buf.get_size()) == 0:
                continue
            self._codegen_input_size_assert(name, buf)

    def _codegen_input_size_assert(self, name: str, buf: ir.IRNode) -> None:
        self._pending_input_asserts[name] = (
            tuple(buf.get_size()),
            tuple(buf.get_stride()),
        )

    def codegen_input_nan_asserts(self) -> None:
        self.prefix.writeline("# make sure graph inputs are not nan/inf")
        for name, buf in self.get_graph_inputs().items():
            if isinstance(buf, (sympy.Basic, ir.TorchBindObject)):
                continue
            self._codegen_input_nan_assert(name)

    def _codegen_input_nan_assert(self, name: str) -> None:
        NanAssertLine(self, name).codegen(self.prefix)

    def codegen_nan_assert(self, name: str, tensor_name: str | None = None) -> None:
        if V.graph.cpp_wrapper:
            self.writeline(
                f'AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_check_inf_and_nan("{tensor_name or name}", {name}));'
            )
        else:
            self.writeline(NanAssertLine(self, name, tensor_name))

    def codegen_scalar_assert(
        self,
        scalar: sympy.Basic,
        msg: str,
        output_name: str,
        symbol: sympy.Symbol | None,
    ) -> None:
        if V.graph.cpp_wrapper:
            symbol_str = (
                f"std::to_string({symbol})"
                if symbol is not None
                else f'std::string("{scalar}")'
            )
            sizevar = self.codegen_cpp_sizevar(scalar, simplify=False)
            self.writeline(
                f'if (!({sizevar})) {{ throw std::runtime_error("Expected {msg} but received " + {symbol_str}); }}'
            )
        else:
            self.writeline(ScalarAssertLine(self, scalar, msg, output_name))

    def write_async_compile_wait(self) -> None:
        # None of these lines is a use of async_compile: a module that compiles nothing
        # has no need of them.
        for line in ("", "", "async_compile.wait(globals())", "del async_compile"):
            self.write_if_used(self.prefix, line, ("async_compile",))

    def write_args(self, input_names: list[str]):
        lhs = ", ".join(input_names)
        if len(input_names) == 1:
            lhs += ","
        self.prefix.writeline(f"{lhs} = args")
        self.prefix.writeline("args.clear()")

    def write_launcher_fn_call_get_indent(self) -> int:
        if V.graph.partition_plan.uses_graph_partition:
            self.prefix.splice(
                """
                class Runner:
                    def __init__(self, partitions):
                        self.partitions = partitions

                    def recursively_apply_fns(self, fns):
                        new_callables = []
                        for fn, c in zip(fns, self.partitions):
                            new_callables.append(fn(c))
                        self.partitions = new_callables

                    def call(self, args):
                """
            )
            prefix_indent = 2
        else:
            self.prefix.splice(
                f"""
                def {self.launcher_fn_name}(args):
                """
            )
            prefix_indent = 1

        return prefix_indent

    def get_graph_input_names(self) -> list[str]:
        return V.graph.graph_input_names

    def write_prefix(self) -> None:
        if self.launcher_fn_name is None:
            raise AssertionError("expected launcher_fn_name to be set")
        self.write_async_compile_wait()
        prefix_indent = self.write_launcher_fn_call_get_indent()

        with self.prefix.indent(prefix_indent):
            if config.triton.debug_sync_graph:
                self.generate_debug_sync(self.prefix)
            phase = V.graph.get_training_phase()
            if config.annotate_training:
                self.prefix.writeline(
                    f"training_annotation = nvtx._device_range_start('{phase}')"
                )

            if graph_input_names := self.get_graph_input_names():
                self.write_args(graph_input_names)

            self.codegen_inputs()

            # Under cudagraph partitioning, leave NaN/alignment checks to partitions
            # to avoid duplicates; call()-only inputs do not get these checks.
            if not (
                V.graph.partition_plan.cudagraphs_per_partition
                and not is_codegen_graph_partition_subgraph(self)
            ):
                self.codegen_input_alignment_and_nan_asserts()

    def codegen_input_alignment_and_nan_asserts(self) -> None:
        if config.alignment_asserts_inputs:
            self.codegen_input_alignment_asserts()
        if config.nan_asserts:
            self.codegen_input_nan_asserts()

    def codegen_input_alignment_asserts(self) -> None:
        # Partition prefixes are generated after their kernels.
        body = self.lines
        self.lines = []
        inputs = self.get_graph_inputs()
        for name, buf in V.graph.graph_inputs.items():
            if (
                name not in inputs
                or name in V.graph.unaligned_buffers
                or not isinstance(buf, ir.TensorBox)
            ):
                continue
            device = buf.get_device()
            if device is not None and is_gpu(device.type):
                self.write_assert_alignment(name, GPU_ALIGN_BYTES, "input")
        self.lines.extend(body)

    # Input size/stride assertions are deferred from the start of each wrapper
    # function to just before the first kernel that uses each input. This avoids
    # a block of N sequential assert calls (~1 us each) on the critical path
    # before the first GPU kernel launch. Called from the scheduler codegen loop.
    def codegen_deferred_input_asserts(self, input_names: Iterable[str]) -> None:
        grouped_asserts: list[tuple[str, Sequence[Expr], Sequence[Expr]]] = []
        for name in input_names:
            if name in self._pending_input_asserts:
                size, stride = self._pending_input_asserts.pop(name)
                grouped_asserts.append((name, size, stride))
        if len(grouped_asserts) == 1:
            name, size, stride = grouped_asserts[0]
            self.write_assert_size_stride(name, size, stride, "input")
        elif len(grouped_asserts) > 1:
            self.write_assert_size_stride_grouped(grouped_asserts, "input")

    def write_assert_size_stride(
        self,
        name: str,
        size: Sequence[Expr],
        stride: Sequence[Expr],
        op_name: str,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Queue an assert_size_stride for emission during replay."""
        self.writeline(
            AssertSizeStrideLine(self, name, tuple(size), tuple(stride), op_name, dtype)
        )

    def _codegen_assert_size_stride(
        self,
        code: IndentedBuffer,
        name: str,
        size: str,
        stride: str,
        op_name: str,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Emit one assert_size_stride line to `code` (replay-phase target).

        Subclasses override to change the emitted form (e.g., C++ assert with
        an AOTI runtime env guard).
        """
        if dtype is None:
            code.writeline(f"assert_size_stride({name}, {size}, {stride}, {op_name!r})")
        else:
            self.add_import_once(
                "from torch._inductor.runtime.runtime_utils import assert_tensor_metadata"
            )
            code.writeline(
                f"assert_tensor_metadata({name}, {size}, {stride}, {dtype}, {op_name!r})"
            )

    def write_assert_div_by_zero(self, divisor_str: str, op_name: str) -> None:
        """Queue a div-by-zero AOTI check for emission during replay.

        codegen_cpp_sizevar is called in both build and replay phases;
        set_writeline routes the WrapperLine appropriately in either case.
        """
        self.writeline(AssertDivByZeroLine(self, divisor_str, op_name))

    def _codegen_assert_div_by_zero(
        self, code: IndentedBuffer, divisor_str: str, op_name: str
    ) -> None:
        """Emit one div-by-zero AOTI check to `code` (replay-phase target).

        Only emitted by C++ wrappers; the Python wrapper relies on Python's
        native ZeroDivisionError instead of pre-checking divisors.
        """
        raise NotImplementedError(
            "AOTI div-by-zero check is only emitted by C++ wrappers"
        )

    def write_assert_size_stride_grouped(
        self,
        asserts: list[tuple[str, Sequence[Expr], Sequence[Expr]]],
        op_name: str,
    ) -> None:
        """Queue a grouped assert_size_stride for emission during replay."""
        self.writeline(GroupedAssertSizeStrideLine(self, asserts, op_name))

    def _codegen_assert_size_stride_grouped(
        self, code: IndentedBuffer, asserts: list[tuple[str, str, str]], op_name: str
    ) -> None:
        names = ", ".join(name for name, _, _ in asserts)
        sizes = ", ".join(size for _, size, _ in asserts)
        strides = ", ".join(stride for _, _, stride in asserts)
        code.writeline(
            f"assert_size_stride_grouped(({names}), ({sizes}), ({strides}), {op_name!r})"
        )

    def write_assert_alignment(self, name: str, alignment: int, op_name: str) -> None:
        """Queue an assert_alignment for emission during replay."""
        self.writeline(AssertAlignmentLine(self, name, alignment, op_name))

    def _codegen_assert_alignment(
        self, code: IndentedBuffer, name: str, alignment: int, op_name: str
    ) -> None:
        """Emit one assert_alignment line to `code` (replay-phase target)."""
        code.writeline(f"assert_alignment({name}, {alignment}, {op_name!r})")

    def register_alignment_check_inputs(self) -> None:
        """Populate pending alignment copies for non-mutated inputs.
        Called from the scheduler after mutated_input_idxs is computed."""
        if V.graph.cpp_wrapper:
            return
        inputs_to_check = V.graph.inputs_to_check
        if not inputs_to_check:
            return
        # Mutated inputs are handled separately by the runtime wrapper,
        # which needs to copy back the mutation after the call.
        mutated_idxs = OrderedSet(V.graph.mutated_input_idxs)
        for idx in inputs_to_check:
            if idx not in mutated_idxs:
                name = V.graph.graph_input_names[idx]
                self._pending_alignment_copies.add(name)
        if self._pending_alignment_copies:
            V.graph._defers_input_alignment = True
            self.imports.writeline(
                "from torch._C._dynamo.guards import copy_if_misaligned"
            )

    def codegen_deferred_alignment_copies(
        self, input_names: Iterable[str], stream: int = 0
    ) -> None:
        """Emit alignment checks/clones for the given stream.

        An input with an alignment constraint needs that input to be
        potentially reallocated. This emits the proper copy_if_misaligned calls
        to perform that realignment.

        For inputs read on a simple stream this is trivial: we emit immediately
        before the first reader. Inputs read on multiple streams get 1 copy per
        stream, each reading from a preserved version of the original input.
        This ensures we do not need to worry about ordering between multiple
        streams.
        """
        if V.graph.cpp_wrapper:
            return
        for name in input_names:
            if name in self._pending_alignment_copies:
                self._pending_alignment_copies.discard(name)
                self.writeline(f"{name} = copy_if_misaligned({name})")
            elif name in self._multistream_alignment_copies:
                # TODO: if the same input is read again on a stream after an
                # intervening different stream (e.g. s1, s2, s1) this re-clones
                # on the second s1 use -- correct, but an extra copy.  Tracking
                # stream joins / per-(name, stream) clone names would let the
                # later same-stream use reuse the earlier clone.
                if self._alignment_aligned_stream.get(name) == stream:
                    continue
                if name not in self._alignment_orig_saved:
                    # Preserve the original (still un-rewritten here) so every
                    # stream clones from it, not from another stream's clone.
                    self._alignment_orig_saved.add(name)
                    self.writeline(f"{name}_orig = {name}")
                self.writeline(f"{name} = copy_if_misaligned({name}_orig)")
                self._alignment_aligned_stream[name] = stream

    def mark_multistream_alignment(self, names: Iterable[str]) -> None:
        """Reclassify inputs read on more than one stream so their alignment
        copy is emitted per consuming stream (see codegen_deferred_alignment_copies)
        rather than once at the first reader by line order -- which would place
        the only copy inside one branch's stream and race the other branches."""
        for name in names:
            if name in self._pending_alignment_copies:
                self._pending_alignment_copies.discard(name)
                self._multistream_alignment_copies.add(name)

    # this function (and below) takes the graph name as input so
    # that stream caching happens per graph instance. this
    # is important for nested subgraph codegening.
    def write_get_raw_stream(self, device_idx: int, graph_name: str) -> str:
        self.write_get_raw_stream_header()
        name = get_raw_stream_name(device_idx)
        if config.triton.autotune_at_compile_time:
            self._write_autotune_get_raw_stream(name, device_idx)
            if V.graph.cpp_wrapper:
                # For cpp wrapper, no need to continue codegen for the main body
                return name
        self.writeline(f"{name} = get_raw_stream({_coor_device_idx_ref(device_idx)})")
        return name

    def _write_autotune_get_raw_stream(self, name: str, device_idx: int) -> None:
        # compile-on-one-rank: resolve at runtime so the autotune block matches the
        # rank-agnostic call() body (see codegen_device_guard_enter).
        autotune_idx = (
            V.graph.device_ops.current_device_idx_expr()
            if _coor_enabled()
            else device_idx
        )
        self.kernel_autotune_calls.writeline(f"{name} = get_raw_stream({autotune_idx})")

    def get_codegened_graph(self):
        return self.codegened_graph_stack[-1]

    def push_codegened_graph(self, graph):
        self.codegened_graph_stack.append(graph)

    def pop_codegened_graph(self):
        return self.codegened_graph_stack.pop()

    def push_kernel_profile_scope_state(self):
        """Save the declaration memos a profiling block is about to shadow.

        Nothing to save for the Python wrapper, which has no block scope.
        """

    def pop_kernel_profile_scope_state(self):
        """Restore what push_kernel_profile_scope_state saved."""

    def writeline_outside_kernel_profile_scope(self, line):
        """Emit a declaration that has to outlive every open profiling block,
        such as a workspace allocated once per graph and never freed.

        The line is hoisted in front of the outermost block, not the enclosing
        one, so this is only correct for something whose lifetime is the whole
        graph. A block-local declaration hoisted this way would be lifted too
        far."""
        index = self.kernel_profile_scope_hoist_index
        if index is None:
            self.writeline(line)
        else:
            self.lines.insert(index, line)
            self.kernel_profile_scope_hoist_index = index + 1

    def push_computed_sizes(self, computed_sizes):
        from copy import deepcopy

        return self.computed_sizes_stack.append(deepcopy(computed_sizes))

    def pop_computed_sizes(self):
        return self.computed_sizes_stack.pop()

    def next_kernel_suffix(self) -> str:
        return f"{next(self._names_iter)}"

    def codegen_device_guard_enter(
        self,
        device_idx: int,
        num_streams: int = 1,
        stream_idx_to_user_obj_idx: dict[int, int] | None = None,
    ) -> None:
        exchange_fns = V.graph.device_ops.device_exchange_functions()
        if exchange_fns is not None and not V.graph.cpp_wrapper:
            # Bind the functions to module globals once, so call() does not look
            # up torch._C attributes on every run.
            for name, fn in zip((EXCHANGE_DEVICE, MAYBE_EXCHANGE_DEVICE), exchange_fns):
                self.add_import_once(f"{name} = {fn}")
        prev_device_var = self._device_guard_prev_var()
        self._device_guard_depth += 1
        if num_streams > 1:
            if stream_idx_to_user_obj_idx is None:
                raise AssertionError("expected stream_idx_to_user_obj_idx to be set")
            if not V.graph.cpp_wrapper:
                import_line = (
                    "from torch._dynamo.variables.streams import _get_stream_by_index"
                )
                if not self.imports.contains(import_line):
                    self.imports.writeline(import_line)
            setup_stream_cache = self._last_default_stream_device != device_idx
            self._last_default_stream_device = device_idx
            self.writeline(
                EnterDeviceContextManagerWithStreamInfoLine(
                    device_idx,
                    self.last_seen_device_guard_index,
                    prev_device_var=prev_device_var,
                    num_streams=num_streams,
                    stream_idx_to_user_obj_idx=stream_idx_to_user_obj_idx,
                    setup_stream_cache=setup_stream_cache,
                ),
            )
        else:
            self.writeline(
                EnterDeviceContextManagerLine(
                    device_idx,
                    self.last_seen_device_guard_index,
                    prev_device_var=prev_device_var,
                )
            )
        if config.triton.autotune_at_compile_time:
            # mimic logic of EnterDeviceContextManagerLine.codegen for the autotune code block
            self.write_triton_header_once()
            # compile-on-one-rank: resolve the device at runtime (like the call() body) so
            # the autotune block is byte-identical across ranks, not baked to this rank's idx.
            autotune_idx = (
                V.graph.device_ops.current_device_idx_expr()
                if _coor_enabled()
                else device_idx
            )
            self.kernel_autotune_calls.writeline(
                f"with {V.graph.device_ops.device_guard(autotune_idx)}:"
            )
            self.kernel_autotune_calls.do_indent()
            if is_codegen_graph_partition_subgraph(self):
                # Need get_raw_stream for subgraph
                self.write_get_raw_stream_header()
            self._write_autotune_get_raw_stream(
                get_raw_stream_name(device_idx), device_idx
            )
        self.last_seen_device_guard_index = device_idx
        self._num_streams: int = num_streams

    def _device_guard_prev_var(self) -> str | None:
        """Return the name of the variable that holds the previous device for
        the innermost open device guard, or None if guards use device_guard()."""
        if (
            V.graph.cpp_wrapper
            or V.graph.device_ops.device_exchange_functions() is None
        ):
            return None
        return f"_prev_device_{self._device_guard_depth}"

    def codegen_device_guard_exit(self) -> None:
        self._device_guard_depth -= 1
        prev_device_var = self._device_guard_prev_var()
        if hasattr(self, "_num_streams") and self._num_streams > 1:
            self.writeline(
                ExitDeviceContextManagerWithStreamInfoLine(
                    prev_device_var=prev_device_var, num_streams=self._num_streams
                )
            )
        else:
            self.writeline(
                ExitDeviceContextManagerLine(prev_device_var=prev_device_var)
            )
        if config.triton.autotune_at_compile_time:
            self.kernel_autotune_calls.do_unindent()

    def codegen_cuda_stream_enter(
        self,
        stream_idx: int,
    ) -> EnterCudaStreamContextLine:
        """Generate data structure for entering a CUDA Stream context.

        Args:
            stream_idx: The index number of the entering CUDA Stream context.

        Raises:
            ValueError: If this function is called while the previous stream context isn't exited.
        """
        # pyre-fixme[16]: scheduler.current_stream_name added in scheduler commit
        if (current_stream_name := V.graph.scheduler.current_stream_name) is not None:
            raise ValueError(
                f"Nested stream context switching: {current_stream_name} -> "
                f"{get_stream_name(stream_idx)}",
            )
        if stream_idx != DEFAULT_STREAM_IDX:
            # Borrowed blocks are ordered with the tree only on the call's stream.
            self.borrow_opt_out("multiple streams")
        ctx_entrance = EnterCudaStreamContextLine(stream_idx=stream_idx)
        self.writeline(ctx_entrance)
        return ctx_entrance

    def codegen_cuda_stream_exit(self) -> None:
        """Generate data structure for exiting a CUDA Stream context."""
        self.writeline(ExitCudaStreamContextLine())

    def codegen_enter_cuda_stream_context(
        self, code: IndentedBuffer, stream_idx: int
    ) -> None:
        code.writeline(f"with {get_stream_name(stream_idx)}:")
        code.do_indent()

    def codegen_exit_cuda_stream_context(self, code: IndentedBuffer) -> None:
        code.do_unindent()

    def codegen_stream_info_prologue(
        self,
        code: IndentedBuffer,
        num_streams: int,
        stream_idx_to_user_obj_idx: dict[int, int],
    ) -> None:
        raise NotImplementedError

    def codegen_cuda_mempool_enter(self, mempool: tuple[int, int]) -> None:
        """Generate a CUDA MemPool context around code that may allocate."""
        if V.graph.cpp_wrapper:
            raise AssertionError("CUDA MemPool contexts require Python wrapper")
        import_line = (
            "from torch._dynamo.graph_bytecode_inputs import "
            "get_external_object_by_index"
        )
        if not self.imports.contains(import_line):
            self.imports.writeline(import_line)
        mempool_index, device_index = mempool
        # Its routing would compete with the borrow scope's.
        self.borrow_opt_out("a MemPool context")
        self.writeline(EnterCudaMemPoolContextLine(mempool_index, device_index))

    def codegen_cuda_mempool_exit(self) -> None:
        """Generate data structure for exiting the current CUDA MemPool context."""
        if V.graph.cpp_wrapper:
            raise AssertionError("CUDA MemPool contexts require Python wrapper")
        self.writeline(ExitCudaMemPoolContextLine())

    def generate_return(self, output_refs: list[str]) -> None:
        if output_refs:
            if config.nan_asserts:
                self.wrapper_call.writeline(
                    "return_vars = (" + ", ".join(output_refs) + ", )"
                )
                self.wrapper_call.writeline("for var in return_vars:")
                self.wrapper_call.do_indent()
                self.wrapper_call.writeline("if isinstance(var, torch.Tensor):")
                self.wrapper_call.do_indent()
                self.wrapper_call.writeline("assert not var.isnan().any().item()")
                self.wrapper_call.writeline("assert not var.isinf().any().item()")
                self.wrapper_call.do_unindent(2)

            self.wrapper_call.writeline("return (" + ", ".join(output_refs) + ", )")
        else:
            self.wrapper_call.writeline("return ()")

    def generate_before_suffix(self, result: IndentedBuffer) -> None:
        return

    def generate_after_suffix(self, result: IndentedBuffer) -> None:
        if V.graph.partition_plan.uses_graph_partition:
            all_partition_name_list = ", ".join(self.all_partition_names) + (
                "," if len(self.all_partition_names) == 1 else ""
            )

            result.splice(
                f"""
                runner = Runner(partitions=[{all_partition_name_list}])
                call = runner.call
                recursively_apply_fns = runner.recursively_apply_fns
                """
            )
        device_index = self.borrow_graph_pool_device()
        if device_index is not None and self._borrow_opt_out is None:
            result.splice(
                f"""
                from torch._C import _cuda_borrowEmptyStrided as borrow_empty_strided_cuda
                from torch._inductor.cudagraph_pool_borrow import (
                    borrowing_graph_pool,
                    GRAPH_POOL_BORROW,
                )
                call = borrowing_graph_pool(call, {device_index})
                """
            )
        elif device_index is not None:
            result.splice(
                """
                import contextlib
                borrow_empty_strided_cuda = empty_strided_cuda
                GRAPH_POOL_BORROW = contextlib.nullcontext()
                """
            )

    def generate_end(self, result: IndentedBuffer) -> None:
        return

    def generate_fallback_kernel(self, node: ir.FallbackKernel) -> None:
        # Check if this op has a custom codegen implementation
        op_name = node.python_kernel_name
        if op_name is not None and op_name in CUSTOM_EXTERN_KERNEL_CODEGEN:
            custom_codegen = CUSTOM_EXTERN_KERNEL_CODEGEN[op_name].python
            if custom_codegen is not None:
                custom_codegen(node, self.writeline)
                return
        self.writeline(ExternKernelAllocLine(self, node))

    def generate_extern_kernel_multi_out(self, node: ir.ExternKernelMultiOut) -> None:
        """Generate .out() call with pre-allocated output buffers."""
        for out_node in node.out_variant_output_nodes:
            self.codegen_allocation(out_node)
        self.writeline(ExternKernelMultiOutLine(self, node))
        for out_node in node.out_variant_output_nodes:
            if isinstance(out_node.layout, ir.Layout):
                out_node.codegen_size_asserts(self)

    def generate_extern_kernel_alloc(self, node: ir.ExternKernelAlloc):
        node.codegen_comment(self)
        self.writeline(ExternKernelAllocLine(self, node))
        if isinstance(node.layout, ir.Layout):
            node.codegen_size_asserts(self)
        self.codegen_free_unused_outputs(node)

    def _generate_extern_kernel_alloc_helper(self, extern_kernel, args):
        # If it's a NoneLayout then the extern_kernel should essentially be
        # treated as if it doesn't return anything
        no_return = isinstance(extern_kernel.layout, ir.NoneLayout)
        output_name = extern_kernel.get_name()
        origin_node = extern_kernel.get_origin_node()
        kernel_name = extern_kernel.get_kernel_name()
        ending = self.ending
        if config.memory_planning and "view_as_complex" in kernel_name:
            # view operation fallbacks cause issues since inductor
            # doesn't know the memory is still needed and might reuse it.
            ending = f".clone(){ending}"

        if config.trace.provenance_tracking_to_timeline:
            wrapper_name = self.define_extern_kernel_profile_wrapper(
                kernel_name, self.next_kernel_suffix()
            )
        else:
            wrapper_name = kernel_name

        if no_return:
            self.writeline(f"{self.declare}{wrapper_name}({', '.join(args)}){ending}")
        else:
            borrow = "with GRAPH_POOL_BORROW: " if self.borrows(extern_kernel) else ""
            self.writeline(
                f"{borrow}{self.declare}{output_name} = {wrapper_name}({', '.join(args)}){ending}"
            )
            if (
                self.supports_intermediate_hooks
                and config.generate_intermediate_hooks
                and origin_node is not None
            ):
                counters["inductor"]["intermediate_hooks"] += 1
                self.writeline(
                    f"run_intermediate_hooks({origin_node.name!r}, {output_name})"
                )

    def generate_extern_kernel_out(
        self,
        node: ir.ExternKernelOut,
    ) -> None:
        node.codegen_comment(self)
        self.writeline(ExternKernelOutLine(self, node))

    def _generate_extern_kernel_out_helper(
        self,
        kernel: str,
        out: str,
        out_view: str | None,
        args: list[str],
        device: str,
        stack_traces: OrderedSet[str] | None = None,
        profiling_args: Sequence[str | None] | None = None,
        tunable_dyn_dims_mask: tuple[bool, bool, bool, bool] | None = None,
    ) -> None:
        # profiling_args is consumed only by the CppWrapperCpu override (to
        # record profiling metadata); the Python wrapper ignores it.
        # tunable_dyn_dims_mask is consumed only by the GPU C++ wrapper.
        # add debug printer code for triton kernel calls at (jit) inductor level
        debug_printer_manager = V.graph.wrapper_code.debug_printer
        debug_printer_manager.set_printer_args(args, kernel, None, None, "extern")
        args.append(f"out={out_view or out}")
        with debug_printer_manager:
            if config.trace.provenance_tracking_to_timeline:
                wrapper_name = self.define_extern_kernel_profile_wrapper(
                    kernel, self.next_kernel_suffix()
                )
            else:
                wrapper_name = kernel
            self.writeline(f"{wrapper_name}({', '.join(args)})")

    def _tma_descriptor_tensor_ref(self, desc, in_autotune_block):
        """Reference to the descriptor's source tensor.

        The compile-time autotune block is Python even when the wrapper emits C++,
        and it already materializes an example tensor in the descriptor tensor's
        own layout. Referring to that buffer by name keeps the block valid Python;
        codegen_reference() would emit a C++ reinterpret (e.g. a `0L` literal).
        """
        if in_autotune_block:
            return desc.get_tensor().get_name()
        return desc.tensor.codegen_reference()

    def _generate_tma_descriptor_call_experimental(self, desc, apply_size_hints=False):
        dims = desc.dims
        block_dims = desc.block_dims
        if apply_size_hints:
            dims = V.graph.sizevars.optimization_hint(dims)
            block_dims = V.graph.sizevars.optimization_hints(block_dims)

        ptr = f"{self._tma_descriptor_tensor_ref(desc, apply_size_hints)}.data_ptr()"
        # Explicitly call the Python version of val_to_arg_str
        dims = ", ".join(PythonWrapperCodegen.val_to_arg_str(self, dim) for dim in dims)
        block_dims = ", ".join(
            PythonWrapperCodegen.val_to_arg_str(self, dim) for dim in block_dims
        )
        element_size = PythonWrapperCodegen.val_to_arg_str(self, desc.element_size)
        prefix = "triton.tools.experimental_descriptor"
        fn = f"{prefix}.create_{desc.rank}d_tma_descriptor"
        args = f"{ptr}, {dims}, {block_dims}, {element_size}"
        call = f"{fn}({args})"
        return call

    def _generate_tma_descriptor_call_stable(
        self, desc, apply_size_hints=False, tensor_ref: str | None = None
    ):
        block_shape = desc.block_shape
        if apply_size_hints:
            block_shape = V.graph.sizevars.optimization_hints(block_shape)

        import_line = f"import {desc.descriptor_module}"
        if not V.graph.cpp_wrapper:
            self.add_import_once(import_line)
        elif config.triton.autotune_at_compile_time:
            self.kernel_autotune_calls.writeline(import_line)
        prefix = f"{desc.descriptor_module}.{desc.descriptor_class}"
        fn = f"{prefix}.from_tensor"
        if tensor_ref is None:
            tensor_ref = self._tma_descriptor_tensor_ref(desc, apply_size_hints)
        args = f"{tensor_ref}, {block_shape}"
        call = f"{fn}({args})"
        return call

    def _generate_tma_descriptor_call(self, desc, apply_size_hints=False):
        if isinstance(desc, ir.TMADescriptorExperimental):
            return self._generate_tma_descriptor_call_experimental(
                desc, apply_size_hints
            )
        else:
            if not isinstance(desc, ir.TMADescriptorStable):
                raise AssertionError(f"expected TMADescriptorStable, got {type(desc)}")
            return self._generate_tma_descriptor_call_stable(desc, apply_size_hints)

    def generate_tma_descriptor(self, desc):
        call = self._generate_tma_descriptor_call(desc)
        line = f"{desc.name} = {call}{self.ending}"
        self.writeline(line)

    def generate_scatter_fallback(self, node: ir.ScatterFallback):
        node.codegen_comment(
            self, self.scatter_fallback_kernel_name(node.get_kernel_name())
        )
        self.writeline(ScatterFallbackLine(self, node))

    def scatter_fallback_kernel_name(self, kernel_name: str) -> str:
        """The name the scatter fallback is emitted under, given the name the
        wrapper resolves the node to.

        The Python wrapper calls the ATen op under that name; CppWrapperCpu
        calls the `_out` variant of the C shim symbol, which is what its
        RecordFunction has to say.
        """
        return kernel_name

    def _generate_scatter_fallback(
        self,
        output,
        inputs,
        cpp_kernel_name,
        python_kernel_name,
        src_is_tensor,
        reduce,
        kwargs,
        device,
    ):
        orig_python_kernel_name = python_kernel_name
        if config.trace.provenance_tracking_to_timeline:
            python_kernel_name = self.define_extern_kernel_profile_wrapper(
                python_kernel_name, self.next_kernel_suffix()
            )
        line = f"{python_kernel_name}({','.join(map(str, inputs))}"
        if orig_python_kernel_name.startswith("aten.scatter_reduce"):
            line += ", ".join([""] + kwargs)
        elif reduce:
            line += f", reduce={repr(reduce)}"
        line += ")"
        self.writeline(line)

    def define_extern_kernel_profile_wrapper(self, kernel_name: str, suffix: str):
        """Wrap extern calls so profiler events use names with provenance metadata."""
        wrapper_kernel_name = re.sub(
            r"\W",
            "_",
            f"extern_kernels_{kernel_name}_{suffix}",
        )
        inductor_debug.alias_kernel_provenance(kernel_name, wrapper_kernel_name)
        self.header.splice(f"def {wrapper_kernel_name}(*args, **kwargs):")
        with self.header.indent():
            self.header.splice(
                "# Extra indirection is only enabled for profiler timeline provenance."
            )
            self.header.splice(f"return {kernel_name}(*args, **kwargs)")
        return wrapper_kernel_name

    def generate_index_put_fallback(self, node: ir.IndexPutFallback) -> None:
        # Collect index tensors into a list.
        indices: list[ir.IRNode | None] = []
        valid_indices = node.inputs[2:]
        iter_valid_indices = iter(valid_indices)
        for i, _ in enumerate(node.indices):
            if node.indices[i] is not None:
                index = next(iter_valid_indices)
                if not isinstance(index, ir.IRNode):
                    raise AssertionError(f"expected IRNode, got {type(index)}")
                indices.append(index)
            else:
                indices.append(None)

        node.codegen_comment(self)
        self.writeline(IndexPutFallbackLine(self, node, indices))

    def _generate_index_put_fallback(self, kernel, x, indices, values, accumulate):
        indices_str = f"[{', '.join(indices)}]"
        args = [x, indices_str, values, accumulate]
        self.writeline(self.wrap_kernel_call(kernel, args))

    def generate_fallback_kernel_with_runtime_lookup(
        self,
        buf_name: str,
        python_kernel_name: str,
        get_args: Callable[[], Sequence[str]],
        op_overload: torch._ops.OpOverload | torch._ops.HigherOrderOperator,
        raw_args: Sequence[Any],
        outputs: Sequence[ir.Buffer],
    ) -> None:
        borrow = (
            "with GRAPH_POOL_BORROW: "
            if self.borrow_graph_pool_device() is not None
            and self.borrows(V.graph.get_buffer(buf_name))
            else ""
        )
        self.writeline(
            f"{borrow}{buf_name} = {python_kernel_name}({', '.join(get_args())})"
        )

    def generate(self, is_inference):
        with dynamo_timed("PythonWrapperCodegen.generate"):
            return self._generate(is_inference)

    def get_wrapper_call_indent(self) -> int:
        if V.graph.partition_plan.uses_graph_partition:
            return 2
        else:
            return 1

    @contextlib.contextmanager
    def capture_lines(
        self,
    ) -> Iterator[list[Line]]:
        """Collect the lines written inside the block instead of emitting them.

        Workspace allocations and frees inside the block write nothing (see
        _capturing_lines), and any other memory-planning line raises.
        """
        captured: list[Line] = []
        outer_lines, self.lines = self.lines, captured
        outer_capturing, self._capturing_lines = self._capturing_lines, True
        try:
            yield captured
        finally:
            self.lines = outer_lines
            self._capturing_lines = outer_capturing
        for line in captured:
            if isinstance(line, (MemoryPlanningLine, FreeLine)):
                raise AssertionError(f"cannot capture a memory-planning line: {line}")

    @contextlib.contextmanager
    def set_writeline(
        self,
        target: IndentedBuffer,
        writeline: Callable[..., None],
    ) -> Iterator[Callable[..., None]]:
        """Temporarily redirect self.writeline to write into `target`.

        Plain strings go through `writeline`.
        WrapperLines are codegen'd into `target` directly.
        """
        old = self.writeline

        def dispatch(line: LineContext | DeferredLineBase | WrapperLine | str) -> None:
            if isinstance(line, WrapperLine):
                # pyrefly: ignore [missing-attribute]
                line.codegen(target)
            else:
                writeline(line)

        try:
            self.writeline = dispatch  # type: ignore[method-assign]
            yield dispatch
        finally:
            self.writeline = old  # type: ignore[method-assign]

    def _write_multi_kernel_defs(self) -> None:
        kernel_defs = self.multi_kernel_state.kernel_defs
        if config.triton.autotune_at_compile_time:
            self.kernel_autotune_defs.splice(kernel_defs)
            if V.graph.cpp_wrapper:
                return
        self.header.splice(kernel_defs)

    def _generate(self, is_inference):
        if config.profile_bandwidth:
            self.write_triton_header_once()

        with contextlib.ExitStack() as stack:
            stack.enter_context(self.wrapper_call.indent())
            if config.profiler_mark_wrapper_call:
                self.generate_profiler_mark_wrapper_call(stack)
            self.generate_wrapper_call_locals()
            if config.profile_bandwidth:
                self.generate_start_graph()

            self.run_wrapper_ir_passes(is_inference)

            if config.triton.store_cubin and not config.triton.autotune_at_compile_time:
                self.generate_reset_kernel_saved_flags()

            # At this point, we shouldn't generate any new memory planning lines.
            # Override writeline to point at the wrapper call, in case it gets called.
            with self.set_writeline(self.wrapper_call, self.wrapper_call.writeline):
                for line in self.lines:
                    if isinstance(line, WrapperLine):
                        # pyrefly: ignore [missing-attribute]
                        line.codegen(self.wrapper_call)
                    else:
                        self.wrapper_call.writeline(line)

            self._write_multi_kernel_defs()

            output_refs = self.get_output_refs()
            self.mark_output_type()
            if config.triton.debug_sync_graph:
                self.generate_debug_sync(self.wrapper_call)

            if config.profile_bandwidth:
                self.generate_end_graph()

            if config.triton.proton_profiling:
                self.generate_proton_finalize()

            if config.triton.store_cubin and not config.triton.autotune_at_compile_time:
                self.generate_save_uncompiled_kernels()

            if config.triton.autotune_at_compile_time:
                self.generate_and_run_autotune_block()

            # cpp_wrapper currently doesn't support nvtx
            if config.annotate_training and not config.cpp_wrapper:
                self.wrapper_call.writeline(
                    "nvtx._device_range_end(training_annotation)"
                )
            self.generate_return(output_refs)

        # Assemble the final code from sections.
        result = IndentedBuffer()
        result.splice(self.imports)
        result.writeline("")
        result.splice(self.header)
        # Intermediate const graphs normally use headers rendered by the main
        # module. In dual-wrapper-mode, the const graph's JIT wrapper is emitted as
        # standalone C++ and needs its own header.
        if (
            V.graph.aot_mode
            and V.graph.cpp_wrapper
            and V.graph.is_const_graph
            and not V.graph.is_dual_wrapper_mode
        ):
            result = IndentedBuffer()

        # Add subgraph definitions to the result
        result.splice(self.subgraph_definitions)
        self.finalize_prefix()
        result.splice(self.prefix)

        wrapper_call_indent = self.get_wrapper_call_indent()

        with result.indent(wrapper_call_indent):
            result.splice(self.wrapper_call)

        self.generate_before_suffix(result)
        result.splice(self.suffix)
        self.generate_after_suffix(result)

        self.generate_end(result)

        self.add_benchmark_harness(result)
        if self.needs_use_scan():
            self.scan_for_used_names(result)

        return (
            result.getvaluewithlinemap(),
            self.kernel_declarations.getvaluewithlinemap(),
        )

    def generate_and_run_autotune_block(self):
        """
        Compose self.kernel_autotune_defs and self.kernel_autotune_calls into a single block of
        code and execute it to trigger Triton kernel compilation and auto-tuning
        """
        from ..runtime.triton_heuristics import CachingAutotuner, config_to_dict

        self.kernel_autotune_defs.splice(
            """
            async_compile.wait(globals())
            del async_compile
        """
        )
        if self.kernels_kept_for_asserts:
            self.kernel_autotune_defs.writeline(f"{KEPT_KERNELS_HAD_CHOICES} = {{}}")
        scope: dict[str, Any] = {}
        if config.triton.autotune_at_compile_time and V.graph.autotuning_inputs:
            scope = {
                self.get_autotuning_input_name(idx): v  # type: ignore[attr-defined]
                for idx, v in enumerate(V.graph.autotuning_inputs)
            }
        tuning_code = (
            self.kernel_autotune_defs.getvalue()
            + "\n"
            + self.kernel_autotune_calls.getvalue()
        )
        if output_code_log.level == logging.DEBUG:
            # Save the autotuning code block into a file
            # Create a temporary file
            with tempfile.NamedTemporaryFile(
                dir=cache_dir(), suffix=".py", delete=False
            ) as f:
                f.write(tuning_code.encode("utf-8"))
                file_path = f.name
            output_code_log.debug(
                "Auto-tuning code written to %s",
                file_path,
            )
        trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "inductor_autotune_at_compile_time_code",
                "encoding": "string",
            },
            payload_fn=lambda: tuning_code,
        )
        # Execute the code to autotune kernels
        with _constants_offloaded_to_disk():
            try:
                exec(tuning_code, scope)
            except Exception as e:
                raise RuntimeError(f"Failed to run autotuning code block: {e}") from e
        untuned = [
            name
            for name, had_choices in scope.get(KEPT_KERNELS_HAD_CHOICES, {}).items()
            if had_choices
        ]
        if untuned:
            message = (
                "Did not autotune %d Triton kernel(s) at compile time, because they have "
                "device-side asserts that the generated autotuning inputs could trip. "
                "They use their first config and may run slower."
            )
            # The C++ wrapper builds CPU Triton kernels only in this block, so turning
            # it off is not an option for them.
            if not V.graph.cpp_wrapper or all(
                self.kernels_kept_for_asserts[name] != "cpu" for name in untuned
            ):
                message += (
                    " To tune them on real inputs, set "
                    "torch._inductor.config.triton.autotune_at_compile_time=False "
                    "(AOTInductor then tunes them on the example inputs, torch.compile "
                    "on the first call)."
                )
            log.warning(message, len(untuned))
        # Only the kernels whose config the block chose: async_compile precompiles
        # every kernel, so one launcher alone does not show that a config was chosen.
        for name in self.kernel_configs.keys() & self.kernel_autotune_names_all_graphs:
            kernel = scope.get(name)
            if isinstance(kernel, CachingAutotuner) and len(kernel.launchers) == 1:
                launched = kernel.launchers[0].config
                row = config_to_dict(launched)
                # A third-party backend's options, which config_from_dict restores.
                if extra_options := getattr(launched, "extra_options", None):
                    row["extra_options"] = extra_options
                # A row the module could not read back, such as one holding an enum, is
                # left out, so that its kernel tunes on first launch. So is a config with
                # fields a row does not carry.
                carried = launched.num_ctas == 1 and launched.pre_hook is None
                with contextlib.suppress(ValueError, SyntaxError, TypeError):
                    if carried and ast.literal_eval(repr(row)) == row:
                        self.kernel_configs[name] = row

    def memory_plan(self):
        from .memory_planning import MemoryPlanner

        self.lines = MemoryPlanner(self).plan(self.lines)

    def memory_plan_reuse(self):
        outputs = self.get_graph_outputs()
        out_names = V.graph._get_output_names(outputs)

        while (
            self.lines
            and isinstance(self.lines[-1], MemoryPlanningLine)
            # TODO: this seems legit, NullLine has no node
            and self.lines[-1].node.name not in out_names  # type: ignore[attr-defined]
        ):
            # these lines will be pointless
            self.lines.pop()

        # codegen allocations in two passes
        planning_states = [MemoryPlanningState()]
        past_planning_states = []
        peak_estimate_stack: list[EfficientPeakEstimate] = []
        for i in range(len(self.lines)):
            line = self.lines[i]
            if isinstance(line, MemoryPlanningLine):
                self.lines[i] = line.plan(planning_states[-1])
            elif isinstance(line, EnterSubgraphLine):
                planning_states.append(MemoryPlanningState())
                if config.allow_buffer_reuse:
                    peak_estimate_stack.append(self.estimate_peak)
                    with V.set_graph_handler(line.graph):
                        self.estimate_peak = EfficientPeakEstimate()
            elif isinstance(line, ExitSubgraphLine):
                past_planning_states.append(planning_states.pop())
                if config.allow_buffer_reuse:
                    self.estimate_peak = peak_estimate_stack.pop()
            elif isinstance(line, EnterKernelProfileScopeLine):
                # A buffer freed inside the block must not be offered to an
                # allocation after it, and one freed before it must not be
                # reused inside: either way the ReuseLine declares its new name
                # on the wrong side of a brace. The state is the same graph's,
                # so estimate_peak is left alone.
                planning_states.append(MemoryPlanningState())
            elif isinstance(line, ExitKernelProfileScopeLine):
                past_planning_states.append(planning_states.pop())
        past_planning_states.append(planning_states.pop())
        if len(planning_states) != 0:
            raise AssertionError(
                f"expected no remaining planning states, got {len(planning_states)}"
            )

        # conservatively use the sum of all allocated buffer sizes
        # in potentially nested scopes as the total allocated size
        # FIXME(rec): not used
        _total_allocated_buffer_size = sum(
            s.total_allocated_buffer_size for s in past_planning_states
        )

    def run_wrapper_ir_passes(self, is_inference: bool):
        # We disable planning during training because it presently increases peak memory consumption.
        if is_inference and config.memory_planning:
            self.memory_plan()
        else:
            if config.allow_buffer_reuse:
                self.estimate_peak = EfficientPeakEstimate()
            self.memory_plan_reuse()

    def maybe_emit_replacement_aliases(
        self,
        sym: sympy.Symbol,
        bound_vars: OrderedSet[sympy.Symbol],
    ) -> None:
        # Deferred runtime asserts and graph input metadata can reference
        # either side of a backed-symbol replacement. Emit aliases so both
        # the pre-replacement and canonical names are defined. Skip unbacked
        # symbols - they are defined separately by the unbacked symbol
        # codegen path.
        sizevars = getattr(V.graph, "sizevars", None)
        shape_env = getattr(sizevars, "shape_env", None)
        if shape_env is None:
            return

        def is_backed_symbol(s: sympy.Symbol) -> bool:
            return not symbol_is_type(s, (SymT.UNBACKED_INT, SymT.UNBACKED_FLOAT))

        for src, tgt in shape_env.replacements.items():
            if (
                tgt == sym
                and isinstance(src, sympy.Symbol)
                and src not in bound_vars
                and is_backed_symbol(src)
                and is_backed_symbol(sym)
            ):
                self.prefix.writeline(f"{src} = {sym}")
                bound_vars.add(src)
            elif (
                src == sym
                and isinstance(tgt, sympy.Symbol)
                and tgt not in bound_vars
                and is_backed_symbol(sym)
                and is_backed_symbol(tgt)
            ):
                self.prefix.writeline(f"{tgt} = {sym}")
                bound_vars.add(tgt)

    def codegen_input_symbol_assignment(
        self,
        name: str,
        value: ir.TensorBox | sympy.Expr,
        bound_vars: OrderedSet[sympy.Symbol],
        deferred_symbol_assignments=None,
    ):
        if isinstance(value, sympy.Expr):
            raw_value = value
            value = V.graph.sizevars.simplify(raw_value)
            if isinstance(value, sympy.Symbol) and value not in bound_vars:
                self.prefix.writeline(f"{value} = {name}")
                bound_vars.add(value)
                self.maybe_emit_replacement_aliases(value, bound_vars)
            if isinstance(raw_value, sympy.Symbol):
                if raw_value not in bound_vars:
                    self.prefix.writeline(f"{raw_value} = {name}")
                    bound_vars.add(raw_value)
                return
            if not isinstance(value, sympy.Symbol):
                return
        elif isinstance(
            value,
            (
                ir.TensorBox,
                ir.TorchBindObject,
                ir.GeneratorState,
                ir.OpaqueObjectState,
            ),
        ):
            return
        else:
            if V.graph.partition_plan.uses_graph_partition:
                pass
            else:
                raise AssertionError(f"Unknown value type: {type(value)}")

    def _retry_deferred_symbol_assignments(self, deferred_symbol_assignments) -> None:
        while deferred_symbol_assignments:
            next_deferred_symbol_assignments = []
            progress = False
            for assignment in deferred_symbol_assignments:
                progress = assignment(next_deferred_symbol_assignments) or progress
            if not progress:
                break
            deferred_symbol_assignments = next_deferred_symbol_assignments

    def bind_input_symbol(
        self,
        sym: sympy.Symbol,
        input_name: str,
        kind: Literal["size", "stride"],
        dim: int,
        bound_vars: OrderedSet[sympy.Symbol],
    ) -> None:
        if sym in bound_vars:
            return
        if kind == "size":
            self.prefix.writeline(f"{sym} = {input_name}.size()[{dim}]")
        else:
            self.prefix.writeline(f"{sym} = {input_name}.stride()[{dim}]")
        bound_vars.add(sym)
        self.maybe_emit_replacement_aliases(sym, bound_vars)

    def codegen_inputs(self):
        """Assign input symbolic shapes to wrapper-local variables."""
        bound_vars = OrderedSet[sympy.Symbol]()
        # There is a subtle case in the cpp wrapper codegen which requires generating
        # symbol inputs first followed by non-symbol ones.
        #
        # When a dynamic size constraint specified at the Export time is an expression,
        # we need to solve that expression to proper define a symbol in cpp. Thus we
        # are enforcing this iterating order here to make sure all plain size symbols
        # are defined first.
        graph_inputs = self.get_graph_inputs()
        inputs = [
            (k, v) for k, v in graph_inputs.items() if isinstance(v, sympy.Symbol)
        ] + [(k, v) for k, v in graph_inputs.items() if not isinstance(v, sympy.Symbol)]
        deferred_symbol_assignments = []
        for name, value in inputs:
            self.codegen_input_symbol_assignment(
                name, value, bound_vars, deferred_symbol_assignments
            )
        self._retry_deferred_symbol_assignments(deferred_symbol_assignments)

        @functools.cache
        def sizeof(name):
            self.prefix.writeline(f"{name}_size = {name}.size()")
            return f"{name}_size"

        @functools.cache
        def strideof(name):
            self.prefix.writeline(f"{name}_stride = {name}.stride()")
            return f"{name}_stride"

        def bind_input_expr_symbols(
            expr: sympy.Symbol | sympy.Expr,
            input_name: str,
            kind: Literal["size", "stride"],
            dim: int,
            deferred_symbol_assignments=None,
        ) -> bool:
            name_fn = sizeof if kind == "size" else strideof
            if isinstance(expr, sympy.Symbol):
                if expr in bound_vars:
                    return False
                self.prefix.writeline(f"{expr} = {name_fn(input_name)}[{dim}]")
                bound_vars.add(expr)
                self.maybe_emit_replacement_aliases(expr, bound_vars)
                return True

            if not isinstance(expr, sympy.Expr):
                return False

            undefined_symbols = [
                sym for sym in expr.free_symbols if sym not in bound_vars
            ]
            if len(undefined_symbols) != 1:
                if (
                    len(undefined_symbols) > 1
                    and deferred_symbol_assignments is not None
                ):

                    def retry(deferred_symbol_assignments):
                        return bind_input_expr_symbols(
                            expr,
                            input_name,
                            kind,
                            dim,
                            deferred_symbol_assignments,
                        )

                    deferred_symbol_assignments.append(retry)
                return False

            from torch.utils._sympy.solve import try_solve

            free_symbol = undefined_symbols.pop()
            base_name = name_fn(input_name)
            dim_symbol = sympy.Symbol(f"{base_name}_{dim}", integer=True)
            solution = try_solve(sympy.Eq(expr, dim_symbol), free_symbol)
            if solution is None:
                return False

            self.prefix.writeline(f"{dim_symbol} = {base_name}[{dim}]")
            solution_expr = _rewrite_symbol_solution_for_int_codegen(solution[1])
            self.prefix.writeline(f"{free_symbol} = {pexpr(solution_expr)}")
            bound_vars.add(free_symbol)
            self.maybe_emit_replacement_aliases(free_symbol, bound_vars)
            return True

        for sym, (input_name, kind, dim) in V.graph.symbolic_input_sources.items():
            sym = V.graph.sizevars.simplify(sym)
            if not isinstance(sym, sympy.Symbol):
                continue
            if sym in bound_vars:
                continue
            if input_name not in graph_inputs:
                continue
            self.bind_input_symbol(sym, input_name, kind, dim, bound_vars)

        for input_name, value in inputs:
            if not isinstance(value, ir.TensorBox):
                continue
            is_named_graph_input = input_name in V.graph.graph_input_names
            bind_assert_symbols = config.size_asserts and (
                is_named_graph_input and sympy_product(value.get_size()) != 0
            )
            for dim, raw_size in enumerate(value.get_size()):
                if bind_assert_symbols:
                    bind_input_expr_symbols(
                        raw_size,
                        input_name,
                        "size",
                        dim,
                        deferred_symbol_assignments,
                    )
                size = V.graph.sizevars.simplify(raw_size)
                if bind_assert_symbols and size != raw_size:
                    bind_input_expr_symbols(
                        size,
                        input_name,
                        "size",
                        dim,
                        deferred_symbol_assignments,
                    )
            for dim, raw_stride in enumerate(value.get_stride()):
                if bind_assert_symbols:
                    bind_input_expr_symbols(
                        raw_stride,
                        input_name,
                        "stride",
                        dim,
                        deferred_symbol_assignments,
                    )
                stride = V.graph.sizevars.simplify(raw_stride)
                if bind_assert_symbols and stride != raw_stride:
                    bind_input_expr_symbols(
                        stride,
                        input_name,
                        "stride",
                        dim,
                        deferred_symbol_assignments,
                    )
        self._retry_deferred_symbol_assignments(deferred_symbol_assignments)

        def _verify_input_symbol_assignment(
            input_name: str,
            value: ir.TensorBox,
            bound_vars: OrderedSet[sympy.Symbol],
        ):
            is_named_graph_input = input_name in V.graph.graph_input_names
            verify_assert_symbols = config.size_asserts and (
                is_named_graph_input and sympy_product(value.get_size()) != 0
            )
            for expr in chain.from_iterable([value.get_size(), value.get_stride()]):
                if not isinstance(expr, Expr) or isinstance(expr, sympy.Symbol):
                    continue
                expr = V.graph.sizevars.simplify(expr)
                if not isinstance(expr, Expr):
                    continue

                undefined_symbols = [
                    sym
                    for sym in expr.free_symbols
                    if sym not in bound_vars and verify_assert_symbols
                ]
                if len(undefined_symbols) > 0:
                    raise AssertionError(
                        f"For {expr}, expected {undefined_symbols} to have been codegen-ed."
                    )

        # For inputs with size/strides which contain sympy expressions, we can
        # encounter symbols that weren't defined yet. Now, let's check each
        # symbol is defined.
        for input_name, value in inputs:
            if not isinstance(value, ir.TensorBox):
                continue
            _verify_input_symbol_assignment(input_name, value, bound_vars)

    def ensure_size_computed(self, sym: sympy.Symbol):
        if isinstance(sym, sympy.Symbol) and symbol_is_type(sym, SymT.PRECOMPUTED_SIZE):
            if sym in self.computed_sizes:
                return
            self.computed_sizes.add(sym)
            expr = V.graph.sizevars.inv_precomputed_replacements[sym]
            arg = SymbolicCallArg(sym, expr)
            self.writeline(SymbolicCallArgLine(self, arg, V.graph))

    def finalize_prefix(self):
        pass

    def codegen_cpp_sizevar(self, x: Expr, *, simplify: bool = True) -> str:
        raise RuntimeError("codegen_cpp_sizevar is only implemented for cpp_wrapper!")

    def codegen_python_sizevar(self, x: Expr, *, simplify: bool = True) -> str:
        return pexpr(x, simplify=simplify)

    def codegen_sizevar(self, x: Expr) -> str:
        return self.codegen_python_sizevar(x)

    def codegen_tuple_access(self, basename: str, name: str, index: str) -> str:
        return f"{basename}[{index}]"

    def codegen_python_shape_tuple(self, shape: Sequence[Expr]) -> str:
        parts = [*map(self.codegen_python_sizevar, shape)]
        if len(parts) == 0:
            return "()"
        if len(parts) == 1:
            return f"({parts[0]}, )"
        return f"({', '.join(parts)})"

    def codegen_shape_tuple(self, shape: Sequence[Expr]) -> str:
        return self.codegen_python_shape_tuple(shape)

    def codegen_alloc_from_pool(
        self, name, offset, dtype, shape, stride
    ) -> tuple[str, list[str]]:
        return "alloc_from_pool({})".format(
            ", ".join(
                [
                    name,
                    pexpr(offset),  # bytes not numel
                    str(dtype),
                    self.codegen_python_shape_tuple(shape),
                    self.codegen_python_shape_tuple(stride),
                ]
            )
        ), []

    def codegen_reinterpret_view(
        self,
        data,
        size,
        stride,
        offset,
        writeline: Callable[..., None],
        dtype=None,
    ) -> str:
        # Get the innermost buffer's layout info to help reinterpret view.
        # Consider a chain of (ReinterpretView <- TensorBox| StorageBox)... <- buffer
        # If we only use x.data to determine the reinterpret, we may get wrong layout.
        # For example:
        # x = ReinterpretView(
        #       Storage(
        #         ReinterpretView(
        #           storage(
        #             Buffer(name='buf0', layout=(size=(2, 5, 10), ...)
        #           ),
        #           layout=(10, 10),
        #         ),
        #       ),
        #       layout=(10, 10),
        #     )
        # In this case, x.data.layout == x.layout is (10, 10), the reinterpret view will return buf0,
        # but buf0 need to be viewed from (2, 5, 10) to (10, 10).
        # So we need to dig into the chain to find the innermost buffer's layout.
        def apply_reinterpret(
            name, tgt_size, tgt_stride, tgt_offset, cast_dtype, base_dtype
        ):
            s = self.codegen_python_shape_tuple(tgt_size)
            st = self.codegen_python_shape_tuple(tgt_stride)
            off = self.codegen_sizevar(tgt_offset)
            expr = f"reinterpret_tensor({name}, {s}, {st}, {off})"
            if cast_dtype is not None and cast_dtype != base_dtype:
                return f"aten.view.dtype({expr}, {cast_dtype})"
            return expr

        name = data.get_name()
        same_layout, base_dtype = codegen_reinterpret_view_layout_match(
            data, size, stride, offset
        )

        if same_layout:
            if dtype is not None and dtype != base_dtype:
                return f"aten.view.dtype({name}, {dtype})"
            return f"{name}"

        return apply_reinterpret(name, size, stride, offset, dtype, base_dtype)

    def codegen_device_copy(self, src, dst, non_blocking: bool | str):
        self.writeline(f"{dst}.copy_({src}, {non_blocking})")

    def sync_d2h_copy(self, buffer_name: str) -> None:
        event_var = f"_d2h_event_{buffer_name}"
        self.writeline(f"{event_var} = torch.Event()")
        self.writeline(f"{event_var}.record()")
        self.writeline(f"{event_var}.synchronize()")

    def codegen_multi_output(self, node: ir.MultiOutput):
        result_name = node.get_name()
        arg_name = node.input_name(0)
        self.writeline(MultiOutputLine(self, result_name, arg_name, node.indices))

    def codegen_dynamic_select_index(self, node, clamp):
        index_str = f"{node.index} + {node.size} if {node.index} < 0 else {node.index}"
        if clamp:
            index_str = f"max(0, min({node.size}, {index_str}))"
        self.writeline(
            f"{node.unbacked_offset_symbol} = {node.base_offset} + {node.base_dim_stride} * ({index_str})"
        )
        # record in unbacked_symbol_decls so we won't generate a declaration of the symbol again
        self.unbacked_symbol_decls.add(str(node.unbacked_offset_symbol))

    def codegen_dynamic_slice_size(self, node):
        def clamp_index(x):
            pos = self.codegen_sizevar(Max(0, Min(x, node.size)))
            neg = self.codegen_sizevar(Max(0, Min(x + node.size, node.size)))
            x_cond = self.codegen_sizevar(x)
            return f"{pos} if {x_cond} >= 0 else {neg}"

        def codegen_with_step(start_var, end_var, step):
            if step == 1:
                return f"{end_var} - {start_var}"
            step_ = self.codegen_sizevar(step)
            return f"({end_var} - {start_var} + {step_} - 1) // {step_}"

        # codegen start, end
        sym = node.unbacked_size_symbol
        start = clamp_index(node.start)
        end = clamp_index(node.end)
        self.writeline(f"{sym}_start = {start}")
        self.writeline(f"{sym}_end = {end}")
        with_step = codegen_with_step(f"{sym}_start", f"{sym}_end", node.step)
        self.writeline(f"{sym} = max(0, {with_step})")
        self.unbacked_symbol_decls.add(str(node.unbacked_size_symbol))

    def codegen_dynamic_scalar(self, node):
        self.writeline(DynamicScalarLine(self, node))

    def _codegen_dynamic_scalar(self, node):
        (data,) = (t.codegen_reference() for t in node.inputs)
        if len(node.keypath) == 0:
            self.writeline(f"{node.sym} = {data}.item()")
        elif len(node.keypath) == 1 and isinstance(node.keypath[0], ConvertIntKey):
            self.writeline(f"{node.sym} = 1 if {data}.item() else 0")
        elif len(node.keypath) == 1 and isinstance(node.keypath[0], DivideByKey):
            self.writeline(f"{node.sym}_undivided = {data}.item()")
            self.writeline(
                f"assert {node.sym}_undivided % {node.keypath[0].divisor} == 0, "
                f"f'{{{node.sym}_undivided}} not divisible by {node.keypath[0].divisor}'"
            )
            self.writeline(
                f"{node.sym} = {node.sym}_undivided // {node.keypath[0].divisor}"
            )
        else:
            raise AssertionError(f"unrecognized keypath {node.keypath}")
        # No one should ever use this buffer, but for uniformity
        # define the variable and assign it None
        self.writeline(f"{node.get_name()} = None")

    def _coor_device_type_str(self, device: torch.device) -> str:
        """Render a device for the benchmark harness rank-agnostically: the bare device type
        (no rank-specific index), so it is byte-identical across ranks. cpu/meta have no index
        and pass through unchanged; a non-current accelerator violates the single-device
        invariant and is refused. Under compile-on-one-rank the current accelerator is read
        once per compilation and cached on the wrapper; once cached, the per-input/buffer
        harness loops repeat neither the enabled check nor the cudaGetDevice.
        """
        cur = self._coor_current_accelerator
        if cur is None:
            cur = _coor_current_accelerator() if _coor_enabled() else False
            self._coor_current_accelerator = cur
        if cur is False:
            return str(device)
        _coor_check_current_accelerator(device, cur)
        return device.type

    def benchmark_compiled_module(self, output):
        """Write out codegen for benchmarking the output code"""

        def add_fake_input(name, shape, stride, device, dtype):
            output.writeline(
                f"{name} = rand_strided("
                f"{self.codegen_python_shape_tuple(shape)}, "
                f"{self.codegen_python_shape_tuple(stride)}, "
                f"device='{self._coor_device_type_str(device)}', dtype={dtype})"
            )

        def add_expr_input(name, val):
            output.writeline(f"{name} = {val}")

        def add_torchbind_input(name, value):
            if value is None:
                output.writeline(f"{name} = None")
                return

            import pickle

            try:
                output.writeline(f"{name} = pickle.loads({pickle.dumps(value)!r})")
            except (TypeError, AttributeError, pickle.PicklingError) as e:
                output.writeline(
                    f'raise TypeError("Failed to pickle opaque type {type(value)} for variable {name}: {str(e)}")'
                )

        # Preserve shared non-empty input storages so benchmark code does not
        # explode large aliased views into separate allocations.
        storage_groups: dict[StorageWeakRef, BenchmarkStorageGroup] = {}
        aliased_input_specs: dict[str, tuple[str, Any, Any]] = {}
        example_inputs = V.graph.example_inputs

        if example_inputs is not None:
            for name, ex in zip(V.graph.graph_inputs.keys(), example_inputs):
                if not isinstance(ex, torch.Tensor):
                    continue
                storage = ex.untyped_storage()
                nbytes = storage.nbytes()
                storage_key = StorageWeakRef(storage)
                group = storage_groups.get(storage_key)
                if group is None:
                    group = BenchmarkStorageGroup(
                        buffer_name=f"_shared_storage_{len(storage_groups)}",
                        nbytes=nbytes,
                        device=ex.device,
                        dtype=ex.dtype,
                        inputs={},
                    )
                    storage_groups[storage_key] = group

                group.inputs[name] = (list(ex.shape), list(ex.stride()))

        # Generate get_args() to create input tensors separately from benchmarking
        output.writelines(["", "", "def get_args():"])
        with output.indent():
            output.splice(
                """
                from torch._dynamo.testing import rand_strided
                """,
                strip=True,
            )

            for name, value in V.graph.constants.items():
                # all the constants are global variables, that's why we need
                # these 'global var_name' lines
                output.writeline(f"global {name}")
                add_fake_input(
                    name, value.size(), value.stride(), value.device, value.dtype
                )

            if len(V.graph.torchbind_constants) > 0:
                output.writeline("import pickle")
                for name, torchbind_obj in V.graph.torchbind_constants.items():
                    # all the constants are global variables, that's why we need
                    # these 'global var_name' lines
                    output.writeline(f"global {name}")
                    add_torchbind_input(name, torchbind_obj)

            # Generate shared storage buffers for aliased inputs
            for group in storage_groups.values():
                if len(group.inputs) < 2:
                    continue
                numel = group.nbytes // torch._utils._element_size(group.dtype)
                output.writeline(
                    f"{group.buffer_name} = rand_strided(({numel},), (1,), device='{self._coor_device_type_str(group.device)}', dtype={group.dtype})"
                )
                for name, (shape, stride) in group.inputs.items():
                    aliased_input_specs[name] = (group.buffer_name, shape, stride)

            for name, value in V.graph.graph_inputs.items():
                if isinstance(value, sympy.Symbol) and isinstance(
                    V.graph.sizevars.backed_var_to_val.get(value, None), SingletonInt
                ):
                    # Inductor should only work with dense -> dense graph, and
                    # SingletonInts belong to metadata that should only live on
                    # the subclass.
                    continue
                if isinstance(value, ir.TorchBindObject):
                    output.writeline(f"{name} = None")
                elif isinstance(value, sympy.Expr):  # Don't need to add symbolic
                    # TODO: this fallback and those below actually will generate possibly
                    # invalid benchmark code, because it's not guaranteed 42
                    # is actually a valid value for the kernel in question.
                    # See https://github.com/pytorch/pytorch/issues/124686
                    add_expr_input(
                        name, V.graph.sizevars.optimization_hint(value, fallback=42)
                    )
                elif isinstance(value, sympy.Basic):
                    # sympy.Boolean (e.g. StrictLessThan from torch.cond predicates)
                    # is not a sympy.Expr so optimization_hint cannot handle it.
                    # Use False as a fallback for benchmark harness purposes.
                    add_expr_input(name, False)
                elif isinstance(value, ir.GeneratorState):
                    # Harness runs outside the runtime device guard, so resolve the index
                    # with current_device() (the _coor_device_idx var is not in scope here).
                    gen_idx = (
                        V.graph.device_ops.current_device_idx_expr()
                        if _coor_enabled()
                        else value.device.index
                    )
                    add_expr_input(
                        name,
                        f"torch.{value.device.type}.default_generators[{gen_idx}].graphsafe_get_state()",
                    )
                elif isinstance(value, ir.OpaqueObjectState):
                    output.writeline(f"{name} = None")
                elif name in aliased_input_specs:
                    buf_name, shape, stride = aliased_input_specs[name]
                    output.writeline(
                        f"{name} = torch.as_strided({buf_name}, "
                        f"{self.codegen_python_shape_tuple(shape)}, "
                        f"{self.codegen_python_shape_tuple(stride)})"
                    )
                else:
                    shape = V.graph.sizevars.optimization_hints(
                        value.get_size(), fallback=42
                    )
                    stride = V.graph.sizevars.optimization_hints(
                        value.get_stride(), fallback=42
                    )

                    add_fake_input(
                        name,
                        shape,
                        stride,
                        value.get_device(),
                        value.get_dtype(),
                    )

            output.writeline(f"return [{', '.join(V.graph.graph_inputs.keys())}]")

        # Generate benchmark_compiled_module() that takes args as parameter
        output.writelines(
            ["", "", "def benchmark_compiled_module(args, times=10, repeat=10):"]
        )
        with output.indent():
            output.splice(
                f"""
                from torch._inductor.utils import print_performance
                fn = lambda: call(list(args))
                return print_performance(fn, times=times, repeat=repeat, device='{V.graph.device_type}')
                """,
                strip=True,
            )

    def add_benchmark_harness(self, output):
        """
        Append a benchmark harness to generated code for debugging
        """
        if not config.benchmark_harness:
            return

        self.benchmark_compiled_module(output)
        # A module-level kernel's harness stays in its own module, which a run of this
        # one as a script does not otherwise load (see emit_triton_kernel_definition).
        kernel_modules = self.kernel_harness_modules
        modules_arg = f", kernel_modules={kernel_modules!r}" if kernel_modules else ""

        output.writelines(["", "", 'if __name__ == "__main__":'])
        with output.indent():
            output.writelines(
                [
                    "from torch._inductor.wrapper_benchmark import compiled_module_main",
                    "args = get_args()",
                    (
                        f"compiled_module_main('{get_benchmark_name()}', "
                        "lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat)"
                        f"{modules_arg})"
                    ),
                ]
            )

    def define_kernel(
        self,
        kernel_name: str,
        kernel_body: str,
        metadata: str | None = None,
        gpu: bool = True,
        cpp_definition: str | None = None,
        standalone: bool = False,
        autotune_body: str | None = None,
    ):
        self.writeline(
            KernelDefinitionLine(
                self,
                kernel_name,
                kernel_body,
                metadata=metadata,
                gpu=gpu,
                cpp_definition=cpp_definition,
                standalone=standalone,
                autotune_body=autotune_body,
            )
        )

    @staticmethod
    def _format_kernel_definition(
        kernel_name: str,
        kernel_body: str,
        metadata: str | None = None,
        standalone: bool = False,
    ):
        if config.triton.autotune_at_compile_time and metadata:
            # Generating autotune block
            # Need to replace C++ comment starter with Python comment starter
            metadata = re.sub(r"^// ", "# ", metadata, flags=re.MULTILINE)
        metadata_comment = f"{metadata}\n" if metadata else ""
        # A standalone body already binds kernel_name itself (it is a decorated def, not
        # an expression), so assigning it would be a syntax error rather than a rebind.
        if standalone:
            return f"\n\n{metadata_comment}{kernel_body}"
        body = f"\n\n{metadata_comment}{kernel_name} = {kernel_body}"
        return body

    def _define_kernel_helper(
        self,
        kernel_name: str,
        kernel_body: str,
        metadata: str | None = None,
        gpu: bool = True,
        cpp_definition: str | None = None,
        standalone: bool = False,
        autotune_body: str | None = None,
    ):
        if config.triton.autotune_at_compile_time and gpu:
            # The autotune block is exec'd rather than emitted, so it wants whichever
            # form runs there, not the one meant to be read: a standalone kernel carries
            # filename=__file__, which is undefined in that exec.
            body = self._format_kernel_definition(
                kernel_name,
                autotune_body if autotune_body is not None else kernel_body,
                metadata=metadata,
                standalone=standalone and autotune_body is None,
            )
            self.kernel_autotune_defs.splice(body)
            if V.graph.cpp_wrapper:
                # For cpp wrapper, no need to continue codegen for the main body
                return

        body = self._format_kernel_definition(
            kernel_name, kernel_body, metadata=metadata, standalone=standalone
        )
        if not standalone:
            self.header.splice(body)
            return
        self.write_omitted_from_scan(self.header, body)

    def emit_triton_kernel_definition(
        self,
        kernel_name: str,
        subs_name: str,
        src_code: str,
        device_type: str,
        metadata: str | None = None,
        pin_config: bool = False,
        optional: bool = False,
        compile_on_first_launch: bool = False,
    ) -> None:
        """Bind ``kernel_name`` to a launchable Triton kernel at module scope.

        The python wrapper defines the kernel as code. Wrappers that consume a kernel's
        ``async_compile.triton(...)`` source themselves get that string form instead.
        With ``pin_config``, set for an inductor-generated kernel, the module run on its
        own launches the kernel with the config compile-time autotuning chose
        (KERNEL_CONFIGS). An ``optional`` kernel keeps the string form, so AsyncCompile
        returns its compile failure for MultiKernelCall to drop instead of raising it.
        A ``compile_on_first_launch`` kernel is not compiled when the module loads, but
        by its first launch (Kernel.compile_on_first_launch).
        """
        if optional or not self.defines_triton_kernels_as_code():
            self.define_kernel(
                kernel_name,
                self.async_compile_triton_body(
                    subs_name,
                    src_code,
                    device_type,
                    optional=optional,
                    compile_on_first_launch=compile_on_first_launch,
                ),
                metadata,
            )
            return
        if "\\" in src_code:
            # The string form compiles what its ''' literal decodes to, and codegen
            # escapes for that (inline asm doubles its backslashes), so decode it here.
            src_code = ast.literal_eval(f"'''{src_code}'''")
        # When inductor loads this module, the def binds the kernel AsyncCompile built
        # from this source rather than compiling itself in process, so the worker pool
        # can start on it now, as it does for a string kernel. It gets the source the
        # string form would have compiled, so both forms share every compile cache.
        # The int64 version of a dual kernel (compile_on_first_launch) is not sent to
        # the compile pool: when the module loads, AsyncCompile builds it uncompiled
        # from its kernel_sources entry, as in the string form, and its first launch
        # compiles it.
        self.kernel_sources[kernel_name] = (
            subs_name,
            src_code,
            compile_on_first_launch,
        )
        kernel_key = get_hash(src_code.strip())
        kernel_file = f"{kernel_key}.py"
        if (
            not compile_on_first_launch
            and async_compile.AsyncCompile.use_process_pool()
        ):
            async_compile.AsyncCompile().triton(subs_name, src_code)
        autotune_body = (
            self.async_compile_triton_body(
                subs_name,
                _escape_triton_kernel_source_for_wrapper(src_code),
                device_type,
            )
            if config.triton.autotune_at_compile_time
            else None
        )
        # benchmark_kernel and benchmark_combo_kernel append a get_args()/call()/__main__
        # harness to every kernel. It stays in the per-kernel modules the pool builds,
        # which is where benchmark_all_kernels looks for it, but at module level each
        # kernel's __main__ block would run whenever the wrapper does.
        if harness := re.search(r"^def get_args\(\):$", src_code, re.MULTILINE):
            src_code = src_code[: harness.start()]
            self.kernel_harness_modules.append(kernel_key)
        if "if __name__ == '__main__':" in src_code:
            raise AssertionError(f"kernel {kernel_name} kept its benchmark harness")
        # The string form passes filename=__file__ from its own module, which
        # AsyncCompile writes to cache_dir()/<hash[1:3]>/<hash>.py for this source's
        # hash, and the autotune cache keeps the kernel's .best_config beside it. Here
        # __file__ is the wrapper, which a loader may put anywhere, so name that file.
        if "filename=__file__" in src_code:
            path = f"os.path.join(cache_dir(), {kernel_file[1:3]!r}, {kernel_file!r})"
            src_code = src_code.replace("filename=__file__", f"filename={path}")
            runtime_utils = "torch._inductor.runtime.runtime_utils"
            src_code = f"import os\nfrom {runtime_utils} import cache_dir\n{src_code}"
        # src_code is already a complete module: the triton imports, the
        # @triton_heuristics.* decorator that builds the CachingAutotuner, and the
        # @triton.jit def. Spliced at module level it binds kernel_name to the same
        # object async_compile.triton would have returned, so the launch site
        # (KERNEL.run(...)) is unchanged. Its def is named subs_name, which is `triton_`
        # for every kernel without unique_kernel_names, and kernels bind other top-level
        # names that are only unique per kernel: @triton.jit helpers (scan combine_fns,
        # flex attention's forward_inner, ...) and, from a user kernel's closure, helper
        # defs and constants. In one shared namespace the later binding would win for
        # all of them, so _rename_kernel_module_globals makes each kernel-unique.
        src_code = _rename_kernel_module_globals(src_code, kernel_name, subs_name)
        if pin_config and config.triton.autotune_at_compile_time:
            # The autotune block below chooses this kernel's config, and the module
            # launches it with that one rather than tuning again on first launch:
            # cached_autotune looks the kernel up in its module's KERNEL_CONFIGS.
            if not self.kernel_configs:
                # Here rather than in write_header, which a subclass may replace. The
                # root's header comes before every kernel, subgraphs' included.
                root = self.get_root_graph()
                root.header.writeline(_KernelConfigs(root))
            self.kernel_configs[kernel_name] = None
        self.define_kernel(
            kernel_name,
            src_code,
            metadata,
            standalone=True,
            # The compile-time autotune block execs its kernels instead of emitting
            # them, and a module-level kernel there has no __file__ to name itself by,
            # so that block keeps the AsyncCompile form. It runs at compile time only
            # and is not carried in the emitted module.
            autotune_body=autotune_body,
        )

    def defines_triton_kernels_as_code(self) -> bool:
        return True

    @staticmethod
    def async_compile_triton_body(
        subs_name: str,
        src_code: str,
        device_type: str,
        optional: bool = False,
        compile_on_first_launch: bool = False,
    ) -> str:
        """The string-form definition of a Triton kernel, as text for the output
        module:

            async_compile.triton('<subs_name>', '''
            <src_code>
            ''', device_str='<device_type>')

        with `, optional=True` or `, compile_on_first_launch=True` added to the call
        when one is set (AsyncCompile.triton rejects both). Running that line in the
        module returns the kernel's CachingAutotuner (AsyncCompile.triton)."""
        compile_wrapper = IndentedBuffer()
        compile_wrapper.writeline(f"async_compile.triton({subs_name!r}, '''")
        compile_wrapper.splice(src_code, strip=True)
        optional_arg = ", optional=True" if optional else ""
        if compile_on_first_launch:
            optional_arg += ", compile_on_first_launch=True"
        compile_wrapper.writeline(f"''', device_str='{device_type}'{optional_arg})")
        return compile_wrapper.getvalue()

    @cache_on_self
    def get_root_graph(self) -> PythonWrapperCodegen:
        root: PythonWrapperCodegen | SubgraphPythonWrapperCodegen = self
        while isinstance(root, SubgraphPythonWrapperCodegen):
            root = root.parent_wrapper

        if not isinstance(root, PythonWrapperCodegen):
            raise AssertionError(f"expected PythonWrapperCodegen, got {type(root)}")
        return root

    def define_subgraph_launcher_fn(self, name: str, subgraph_code):
        self.write_omitted_from_scan(self.subgraph_definitions, subgraph_code.value)

    @classmethod
    def _get_triton_info_kernel_cls(cls):
        # Other inductor triton backends may subclass from
        # the `TritonKernel` class. An override of this method
        # allows them to set which subclass to use to get information
        # such as common triton imports or inductor metadata
        from .triton import TritonKernel

        return TritonKernel

    def define_user_defined_triton_kernel(
        self,
        kernel,
        configs,
        kwargs,
        restore_value_args,
        reset_to_zero_args,
        grids: list[list[int | sympy.Expr]],
        epilogue_fusion: tuple[ir.ComputedBuffer, str] | None,
        launch_kwargs: tuple[str, ...],
    ):
        """Codegen a user-defined Triton kernel and return its cache entry.

        Emits the kernel's definition (see ``emit_triton_kernel_definition``, or an
        ``async_compile.triton(...)`` source string), assigns a graph-unique
        name (with a leading dunder stripped to avoid Python class-based name
        mangling at the call site), and records the kernel in
        ``user_defined_kernel_cache``. Returns ``(name, triton_meta,
        inductor_meta, extra_launcher_call_args)``; subsequent calls with the
        same ``cache_key`` reuse the previously assigned name.
        """
        from torch._dynamo.device_interface import get_interface_for_device

        from ..runtime.triton_compat import GPUTarget
        from ..runtime.triton_helpers import try_filter_backend_options_for_target
        from ..runtime.triton_heuristics import (
            config_to_dict,
            FixedGrid,
            PrecomputedGrid,
        )
        from .common import (
            ConstexprArg,
            KernelArgType,
            SizeArg,
            TensorArg,
            TMADescriptorArg,
        )

        original_name = kernel.__name__
        signature: list[KernelArgType] = []
        constants: dict[str, Any] = {}
        arg_indices: list[int] = []

        def add_to_signature(idx, arg):
            signature.append(arg)
            arg_indices.append(idx)

        def add_arg(idx, arg, is_constexpr=False, equals_1=False, equals_none=False):
            if is_constexpr:
                if triton_version_uses_attrs_dict():
                    # tl.constexpr args appear in the signature in new versions of triton,
                    # but not in old versions of triton.
                    add_to_signature(idx, arg)

                if arg.name in kwargs:
                    # the arg may not appear in kwargs if it is an autotuned arg.
                    # in this case, it will be added in triton_heuristics after autotuning.
                    # Keep NamedTuple constexprs as-is; codegen_namedtuple_defs emits
                    # their type into the generated module so triton_meta={...!r} evals
                    # (see #192288). Do not substitute a non-tuple stand-in.
                    constants[arg.name] = kwargs[arg.name]

            else:
                # the only case where arg name isn't in kwargs, should be
                # when the arg is a constexpr.
                if arg.name not in kwargs:
                    raise AssertionError(f"expected {arg.name} in kwargs")

                if equals_1:
                    if triton_version_uses_attrs_dict():
                        # new versions of triton: add the equal-to-1 arg in the signature (labeled as "constexpr"),
                        #                         and add the arg as a constant.
                        # new versions of triton: add the equal-to-1 arg in the signature (labeled as, e.g., "i32"),
                        #                         and add the arg as a constant.
                        add_to_signature(idx, ConstexprArg(name=arg.name))
                    else:
                        add_to_signature(idx, arg)
                    constants[arg.name] = 1
                elif equals_none:
                    if triton_version_uses_attrs_dict():
                        # new versions of triton: add the none arg in the signature (as a constexpr arg) and as a constant
                        # old versions of triton: include the none arg as a constant (but not in the signature)
                        add_to_signature(idx, ConstexprArg(name=arg.name))
                    constants[arg.name] = None
                else:
                    add_to_signature(idx, arg)

        arg_names = [p.name for p in kernel.params]
        constexprs = [p.num for p in kernel.params if p.is_constexpr]
        # Root decorator text is omitted from generated source, but the original
        # JITFunction parameters still carry Triton's specialization controls.
        do_not_specialize, alignment_exclusions = (
            user_defined_triton_kernel_specialization(kernel)
        )
        for idx, key in enumerate(arg_names):
            if idx in constexprs:
                add_arg(idx, ConstexprArg(name=key), is_constexpr=True)
                continue

            if key not in kwargs:
                continue

            arg = kwargs[key]

            if kwargs[key] is None:
                add_arg(idx, ConstexprArg(name=key), equals_none=True)
            else:
                if isinstance(arg, ir.TMADescriptor):
                    api_type, block_shape, dtype = (
                        ("stable", arg.block_shape, arg.tensor.get_dtype())
                        if isinstance(arg, ir.TMADescriptorStable)
                        else ("experimental", None, None)
                    )
                    add_arg(
                        idx,
                        TMADescriptorArg(
                            name=key,
                            api_type=api_type,
                            block_shape=block_shape,
                            dtype=dtype,
                        ),
                    )
                elif isinstance(arg, ir.Buffer):
                    add_arg(
                        idx,
                        TensorArg(
                            name=key,
                            buffer=arg.get_name(),
                            dtype=arg.get_dtype(),
                        ),
                    )
                elif isinstance(arg, ir.ReinterpretView):
                    # for ReinterpretView we use the underlying
                    # buffer name and note the (possibly non-zero)
                    # offset relative to the underlying buffer
                    add_arg(
                        idx,
                        TensorArg(
                            name=key,
                            buffer=arg.data.get_name(),
                            dtype=arg.get_dtype(),
                            offset=arg.layout.offset,
                        ),
                    )
                else:
                    equals_1 = (
                        isinstance(arg, (int, sympy.Integer))
                        and idx not in do_not_specialize
                        and V.graph.sizevars.statically_known_equals(
                            arg,
                            1,  # type: ignore[arg-type]
                        )
                    )
                    add_arg(idx, SizeArg(key, arg), equals_1=equals_1)

        triton_signature = signature_to_meta(
            signature,
            size_dtype=None,  # try to infer based on symints
            indices=arg_indices,
            argdefs=[ArgName(x) for x in kernel.arg_names],
            use_fp64_for_python_float=False,
            equal_to_1_exclusions=do_not_specialize,
        )
        device = V.graph.get_current_device_or_throw()
        device_props = triton_meta_device_props(device)
        triton_meta: TritonMeta = {
            "signature": triton_signature,
            "device": device_props,
            # Triton compiler includes equal_to_1 args into constants even
            # when they are not constexpr. otherwise there may be a segfault
            # during launching the Inductor-compiled Triton kernel.
            # TODO(aakhundov): add None args to constants, too. currently, this
            # causes CUDA errors in test_aot_inductor.test_triton_kernel_with_none_input.
            # https://github.com/pytorch/pytorch/issues/120478#issuecomment-1962822307
            # https://github.com/triton-lang/triton/blob/231efe9ed2d200be0f69a07c298e4342b08efe3d/python/triton/runtime/jit.py#L384
            "constants": constants,
            "configs": [
                config_of(
                    signature,
                    indices=arg_indices,
                    pointer_range_override=(),
                    divisible_by_16_exclusions=alignment_exclusions,
                    equal_to_1_exclusions=do_not_specialize,
                )
            ],
        }

        if restore_value_args:
            triton_meta["restore_value"] = tuple(restore_value_args)

        if reset_to_zero_args:
            triton_meta["reset_to_zero"] = tuple(reset_to_zero_args)

        backend_option_candidates = {
            name: kwargs[name] for name in launch_kwargs if name in kwargs
        }
        if backend_option_candidates:
            get_interface_for_device(device).raise_if_triton_unavailable(device)
            if GPUTarget is None:
                raise AssertionError("expected GPUTarget to be not None")
            target = GPUTarget(
                device_props.type,
                device_props.cc,
                device_props.warp_size_or_default,
            )
            # HOP capture deliberately keeps an over-approximation of launch kwargs so
            # a concrete kwarg can still have Triton's direct-call dual meaning:
            # kernel parameter plus backend option. Once the target backend is known,
            # only names accepted by parse_options() should be serialized into
            # triton_meta["backend_options"]. Names that are neither kernel parameters
            # nor backend options are invalid launch kwargs, matching eager Triton.
            filtered_backend_options = try_filter_backend_options_for_target(
                target, backend_option_candidates, kernel.arg_names
            )
            if filtered_backend_options:
                triton_meta["backend_options"] = filtered_backend_options

        if len(grids) == 1:
            # compute the grid in the wrapper and pass it in as an arg
            inductor_meta: dict[str, Any] = FixedGrid.setup_grid_as_args()
            extra_launcher_call_args = [*map(sympy.sympify, grids[0])]
        else:

            def rename_sizes_for_launcher(expr: int | sympy.Expr) -> sympy.Expr:
                if isinstance(expr, sympy.Expr):
                    symbols = [*expr.free_symbols]
                    if not symbols:
                        return expr
                    symbols.sort(key=str)
                    for sym in symbols:
                        if sym in extra_launcher_args:
                            continue
                        extra_launcher_args[sym] = sympy.Symbol(
                            f"_launcher_s{len(extra_launcher_args)}"
                        )
                    return sympy_subs(expr, extra_launcher_args)
                if not isinstance(expr, int):
                    raise AssertionError(f"expected int, got {type(expr)}")
                return sympy.Integer(expr)

            extra_launcher_args: dict[sympy.Symbol, sympy.Symbol] = {}
            grids = [[*map(rename_sizes_for_launcher, grid)] for grid in grids]

            if not (grids and len(grids) == len(configs)):
                raise AssertionError(
                    f"expected non-empty grids matching configs, got {len(grids)} grids and {len(configs)} configs"
                )
            precomputed_grids = []
            for grid, cfg in sorted(
                zip(grids, configs), key=lambda x: len(x[1].kwargs), reverse=True
            ):
                precomputed_grids.append(
                    {
                        "config": config_to_dict(cfg),
                        "python": [*map(pexpr, grid)],
                        "cpp": [*map(cexpr, grid)],
                        "python_slow": [*map(pexpr, grid)],
                    }
                )
            inductor_meta = {
                "grid_type": PrecomputedGrid.__name__,
                "precomputed_grids": precomputed_grids,
                "extra_launcher_args": [*map(str, extra_launcher_args.values())],
            }
            extra_launcher_call_args = [*extra_launcher_args.keys()]

        if constexprs:
            inductor_meta["declared_constexpr_names"] = [
                arg_names[i] for i in constexprs
            ]

        # Prepare constants before both cache-key construction and type discovery.
        sanitized_constants = sanitize_constexpr_for_repr(triton_meta["constants"])
        triton_meta["constants"] = cast(dict[str, Any], sanitized_constants)
        triton_meta = cast("TritonMeta", _sanitize_for_repr(triton_meta))

        # Distinguish between different functions using function id
        cache_key: Any = [id(kernel.fn)]
        if len(configs) > 0:
            for arg in kwargs.values():
                # We need to key on non tensor arg only in autotune mode
                if not isinstance(arg, (ir.Buffer, ir.ReinterpretView)):
                    cache_key.append(arg)
        cache_key.append(str(triton_meta))
        cache_key.extend(str(inductor_meta))

        if epilogue_fusion is not None:
            cache_key.append((epilogue_fusion[0].get_name(), epilogue_fusion[1]))

        cache_key = tuple(cache_key)
        if cache_key in self.user_defined_kernel_cache:
            name, triton_meta, cached_inductor_meta = self.user_defined_kernel_cache[
                cache_key
            ]
            return (
                name,
                triton_meta,
                cached_inductor_meta,
                extra_launcher_call_args,
            )

        name = f"{original_name}_{len(self.user_defined_kernel_cache)}"
        # Prevent Python class-based name mangling (``__x`` -> ``_Class__x``)
        # when the generated call site is inside a class body.
        # See https://github.com/pytorch/pytorch/issues/170398
        if name.startswith("__") and not name.endswith("__"):
            name = name[1:]

        subs_name = name if config.triton.unique_user_kernel_names else original_name
        inductor_meta["kernel_name"] = name
        triton_info_kernel_cls = self._get_triton_info_kernel_cls()
        inductor_meta.update(triton_info_kernel_cls.inductor_meta_common())

        compile_wrapper = IndentedBuffer()
        compile_wrapper.splice(triton_info_kernel_cls.gen_common_triton_imports())
        # NamedTuple tl.constexpr values stringify with stable aliases; emit the
        # type so triton_meta={triton_meta!r} can eval in this module (#192288).
        if namedtuple_defs := codegen_namedtuple_defs(triton_meta.get("constants", {})):
            compile_wrapper.splice(namedtuple_defs)
        for type_spec in get_importable_constexpr_types(
            triton_meta.get("constants", {}).values()
        ):
            compile_wrapper.writeline(
                f"from {type_spec.module} import "
                f"{type_spec.root_name} as {type_spec.root_name}"
            )
        if config.triton.proton_profiling:
            compile_wrapper.writeline('pl.enable_semantic("triton")')

        compile_wrapper.splice(
            f"""
            @triton_heuristics.user_autotune(
                configs={[*map(config_to_dict, configs)]!r},
                inductor_meta={inductor_meta!r},
                triton_meta={triton_meta!r},
                filename=__file__,
                custom_kernel=True,
            )
            @triton.jit
            """
        )
        kernel_src = user_defined_triton_kernel_transitive_closure_source_code(
            kernel, epilogue_fusion
        )
        if config.triton.unique_user_kernel_names:
            # We replace the original_name with the unique name.
            kernel_src = kernel_src.replace(f"def {original_name}(", f"def {name}(")

        device_type = V.graph.get_current_device_or_throw().type
        _, lineno = inspect.getsourcelines(kernel.fn)
        srcfile = inspect.getsourcefile(kernel.fn)
        metadata = f"# Original path: {srcfile}:{lineno}"
        compile_wrapper.splice(kernel_src)
        # The string form compiles what its ''' literal decodes to, and
        # emit_triton_kernel_definition decodes a module-level kernel the same way, so
        # both take the whole source escaped: the meta reprs as well as the kernel.
        src_code = _escape_triton_kernel_source_for_wrapper(compile_wrapper.getvalue())
        if self.defines_triton_kernels_as_code():
            self.emit_triton_kernel_definition(
                name, subs_name, src_code, device_type, metadata
            )
        else:
            string_form = IndentedBuffer()
            string_form.writeline(f"async_compile.triton({subs_name!r}, '''")
            string_form.splice(src_code)
            string_form.writeline(f"''', device_str='{device_type}')")
            self.define_kernel(name, string_form.getvalue(), metadata)
        # Add to the cache for the next use
        self.user_defined_kernel_cache[cache_key] = (name, triton_meta, inductor_meta)
        return name, triton_meta, inductor_meta, extra_launcher_call_args

    def generate_numel_expr(self, kernel_name: str, tree, suffix: str | None = None):
        sym_name = f"{kernel_name}_{tree.prefix}numel"
        if suffix is not None:
            sym_name += f"_{suffix}"
        sym = sympy.Symbol(sym_name, is_integer=True, is_positive=True)

        # We can get symbolic expressions here, like s0*64
        # It is fine to have them here, but we need to handle them correctly as their own type
        # This is tricky to do, so we wrap in a custom type, distinct from scalars, but also from sympy*
        # scalars as well.
        # This is handled in `generate_args_decl` which has a correct comment of: TODO: only works for
        # constant now, need type info. I agree, this needs type info, and while this is not true type info
        # it suffices as a type hint for the purposes of producing the correct code for this type.
        arg = SymbolicCallArg(sym, tree.numel)

        is_benchmark_kernel = kernel_name == ""
        if not is_benchmark_kernel:
            self.writeline(
                SymbolicCallArgLine(
                    self,
                    arg,
                    V.graph,
                    in_profile_scope=self.kernel_profile_scope_depth > 0,
                )
            )

        return arg

    def _generate_symbolic_call_arg_helper(
        self, arg: SymbolicCallArg, graph: GraphLowering, in_profile_scope: bool = False
    ) -> None:
        self.writeline(f"{arg.inner} = {pexpr(arg.inner_expr)}")

    def generate_workspace_allocation(self, ws: WorkspaceArg):
        if self._capturing_lines:
            return
        name = ws.get_name()
        line = AllocateLine(self, ws)
        if ws.zero_mode == WorkspaceZeroMode.UNINITIALIZED:
            self.writeline(line)
        elif ws.zero_mode == WorkspaceZeroMode.ZERO_ON_CALL:
            self.writeline(line)
            self.writeline(self.make_zero_buffer(name))
        elif ws.zero_mode == WorkspaceZeroMode.ZERO_PER_GRAPH:
            prior = self.allocated_workspaces.get(name)
            if prior:
                if not (
                    isinstance(prior, AllocateLine)
                    and isinstance(prior.node, WorkspaceArg)
                ):
                    raise AssertionError(
                        "expected prior to be an AllocateLine with a WorkspaceArg node"
                    )
                # expand existing allocation
                prior.node = WorkspaceArg.maximum(prior.node, ws)
            else:
                # Allocated once at first use and never freed, so it has to be
                # declared outside any profiling block: the first kernel to
                # need it may sit inside one, and every later kernel that
                # names it sits in a different block.
                self.writeline_outside_kernel_profile_scope(line)
                self.writeline_outside_kernel_profile_scope(self.make_zero_buffer(name))
                self.allocated_workspaces[name] = line
        else:
            raise AssertionError(ws.zero_mode)

        if config.triton.autotune_at_compile_time:
            self.kernel_autotune_calls.writeline(
                PythonWrapperCodegen.make_allocation(
                    self,
                    name,
                    ws.device,
                    ws.dtype,
                    shape=(V.graph.sizevars.optimization_hint(ws.count),),
                    stride=(1,),
                )
            )
            if ws.zero_mode != WorkspaceZeroMode.UNINITIALIZED:
                self.kernel_autotune_calls.writeline(
                    PythonWrapperCodegen.make_zero_buffer(self, name)
                )

    def generate_workspace_deallocation(self, ws: WorkspaceArg):
        if self._capturing_lines:
            return
        if ws.zero_mode != WorkspaceZeroMode.ZERO_PER_GRAPH:
            self.writeline(FreeIfNotReusedLine(self, ws))

    def make_zero_buffer(self, name):
        return f"{name}.zero_(){self.ending}"

    def wrap_kernel_call(self, name, call_args):
        return f"{name}({', '.join(call_args)}){self.ending}"

    def generate_debug_sync(self, buffer):
        buffer.writeline(V.graph.device_ops.synchronize())

    def generate_profiler_mark_wrapper_call(self, stack):
        self.wrapper_call.writeline("from torch.profiler import record_function")
        self.wrapper_call.writeline(
            f"with record_function('graph_{V.graph.graph_id}_inductor_wrapper_call'):"
        )
        stack.enter_context(self.wrapper_call.indent())

    def generate_wrapper_call_locals(self) -> None:
        """Declare locals after the wrapper call's profiler record, so they are destroyed first."""

    def generate_start_graph(self):
        self.wrapper_call.writeline("start_graph()")

    def generate_end_graph(self):
        self.wrapper_call.writeline(f"end_graph({config.profile_bandwidth_output!r})")

    def generate_proton_finalize(self):
        """Synchronize GPU to ensure proton captures all kernel events."""
        self.wrapper_call.writeline(V.graph.device_ops.synchronize())

    def generate_reset_kernel_saved_flags(self):
        self.wrapper_call.splice(
            f"""
            for kernel in globals().values():
                if isinstance(kernel, {triton_heuristics.__name__}.CachingAutotuner):
                    kernel.cuda_kernel_saved = False
                    kernel.cpu_kernel_saved = False
            """
        )

    def generate_save_uncompiled_kernels(self):
        """
        Precompile and save the per-config kernel artifacts (CUBINs on GPU,
        ``.so`` + launcher ``.so`` on CPU) for Triton kernels that haven't
        been precompiled and saved as a side effect of running the generated
        JIT model (Python wrapper). This can happen when the model contains
        control flow: only one pass through the control flow operators covers
        the kernels that are saved, the remaining kernels are not launched,
        hence not saved. The main purpose of this codegen is to compile and
        save the Triton kernels outside the active control flow path for
        subsequent AOTInductor code generation and compilation.
        """
        self.wrapper_call.splice(
            f"""
            for kernel in globals().values():
                if isinstance(kernel, {triton_heuristics.__name__}.CachingAutotuner):
                    if kernel.device_props.type == "cpu":
                        if not kernel.cpu_kernel_saved:
                            if len(kernel.launchers) == 0:
                                kernel.precompile()
                            kernel.save_cpu_kernel(launcher=kernel.launchers[0])
                    else:
                        if not kernel.cuda_kernel_saved:
                            if len(kernel.launchers) == 0:
                                kernel.precompile()
                            kernel.save_gpu_kernel(
                                stream="stream",  # use dummy stream
                                launcher=kernel.launchers[0],
                            )
            """
        )

    def prepare_triton_kernel_call(self, call_args):
        def wrap_arg(arg):
            if isinstance(arg, str):
                # dynamo wraps unspec variable as 0d CPU tensor, need convert to scalar
                return arg + ".item()" if should_unwrap_unspec_arg(arg) else arg
            elif isinstance(arg, (int, float, bool, SymbolicCallArg)):
                return str(arg)
            else:
                return pexpr(V.graph.sizevars.simplify(arg))

        return [wrap_arg(arg) for arg in call_args]

    def _get_tensor_arg_ir_node(
        self,
        arg: str,
        raw_arg: ir.IRNode | ir.TMADescriptor | None,
    ) -> ir.IRNode | None:
        """Return the IR tensor that supplies storage for a kernel argument."""
        buffer = self.args_to_buffers.get(arg)
        if buffer is not None:
            return buffer
        # A TMA raw argument is a descriptor, not its underlying tensor, and
        # descriptor generation requires that tensor to be registered above.
        if isinstance(raw_arg, ir.TMADescriptor):
            raise AssertionError(f"No underlying buffer found for TMA argument {arg}")
        return raw_arg

    @staticmethod
    def _get_autotune_storage_arg(buf: ir.IRNode, raw_arg) -> AutotuneStorageArg | None:
        if isinstance(raw_arg, ir.TMADescriptor):
            return None

        def unwrap_alias_layouts(node: ir.IRNode) -> ir.IRNode:
            # These layouts describe aliasing without adding a view transform.
            # Strip them from both the logical-tensor and owner paths.
            while isinstance(node, ir.Buffer):
                layout = node.get_layout()
                if isinstance(layout, ir.MutationLayoutSHOULDREMOVE):
                    node = layout.target
                elif isinstance(layout, ir.NonOwningLayout):
                    node = layout.view
                else:
                    break
            return node

        # The logical tensor supplies the kernel argument's size, stride, and
        # offset after transparent alias layouts are removed.
        tensor = unwrap_alias_layouts(buf)

        # torch.as_strided requires the logical tensor to expose an affine
        # layout. Owner resolution below rejects unsupported view types.
        if not isinstance(
            tensor.get_layout(),
            (ir.FixedLayout, ir.FlexibleLayout),
        ):
            return None

        # The owner is the terminal Buffer supplying physical storage. Resolve
        # it from the logical tensor, stripping alias layouts along the way.
        # More than one ReinterpretView requires composing their offsets.
        owner: ir.IRNode = tensor
        seen_reinterpret_view = False
        while True:
            if isinstance(owner, ir.MutableBox):
                owner = owner.data
            elif isinstance(owner, ir.ReinterpretView):
                if seen_reinterpret_view:
                    return None
                seen_reinterpret_view = True
                owner = owner.data
            elif isinstance(owner, ir.Buffer):
                break
            else:
                return None
            owner = unwrap_alias_layouts(owner)

        if not isinstance(owner, ir.Buffer):
            return None
        # Only an explicitly owning affine layout can back shared storage.
        if not isinstance(
            owner.get_layout(),
            (ir.FixedLayout, ir.FlexibleLayout),
        ):
            return None
        # torch.as_strided interprets offsets in units of the backing dtype.
        if tensor.get_dtype() != owner.get_dtype():
            return None

        return AutotuneStorageArg(tensor, owner)

    def _collect_autotune_storage_args(
        self,
        call_args: Sequence[Any],
        arg_types: Sequence[Any],
        raw_keys: Sequence[Any],
        raw_args: Sequence[Any],
        autotune_args: dict[Any, Any] | None,
    ) -> dict[str, AutotuneStorageArg]:
        """Collect backing-storage information for supported tensor arguments."""
        storage_args: dict[str, AutotuneStorageArg] = {}
        for arg, arg_type, raw_key, raw_arg in zip(
            call_args, arg_types, raw_keys, raw_args
        ):
            # Scalar and symbolic arguments have no tensor storage to collect.
            if not isinstance(arg_type, torch_dtype):
                continue
            # Normalize keyword-style call arguments such as "out=buf0".
            if isinstance(arg, str) and "=" in arg:
                _, arg = arg.split("=", 1)
            # Literal arguments have no stable buffer name, while workspaces and
            # semaphores are allocated separately by TritonKernel.call_kernel().
            if not isinstance(arg, str) or re.match(r"^(workspace|semaphore)", arg):
                continue
            # TMA descriptors and their underlying tensors are constructed by
            # the dedicated descriptor-generation path.
            if isinstance(raw_arg, ir.TMADescriptor):
                continue
            # Captured user-defined Triton inputs are bound directly into the
            # autotuning scope and bypass synthetic storage generation.
            if autotune_args and raw_key in autotune_args:
                if self.get_autotuning_input_name(  # type: ignore[attr-defined]
                    autotune_args[raw_key]
                ):
                    continue

            ir_node = self._get_tensor_arg_ir_node(arg, raw_arg)
            if ir_node is None:
                continue
            storage_arg = self._get_autotune_storage_arg(ir_node, raw_arg)
            if storage_arg is not None:
                storage_args[arg] = storage_arg

        return storage_args

    def _get_or_create_autotune_storage(
        self,
        storage_arg: AutotuneStorageArg,
        *,
        kernel_name: str,
        storage_cache: dict[str, AutotuneStorage],
    ) -> tuple[str, str]:
        base_buffer = storage_arg.base_buffer
        storage_key = base_buffer.get_name()
        storage: AutotuneStorage | None = storage_cache.get(storage_key)
        if storage is None:
            storage_name = f"_autotune_storage_{self.kernel_autotune_storage_idx}"
            self.kernel_autotune_storage_idx += 1
            storage_size = V.graph.sizevars.optimization_hint(
                V.graph.get_allocation_storage_size(base_buffer)
            )
            device = base_buffer.get_device()
            dtype = base_buffer.get_dtype()
            value = f"generate_example_value(({storage_size},), (1,), '{coor_device_str(device)}', {dtype}, 0, ({storage_size},))"
            self.kernel_autotune_calls.writeline(f"{storage_name} = {value}")
        else:
            storage_name = storage.name

        storage_cache[storage_key] = AutotuneStorage(storage_name, kernel_name)
        return storage_key, storage_name

    def _get_autotune_tensors_to_delete(self, kernel_name: str) -> OrderedSet[str]:
        tensors_to_delete = OrderedSet(
            example_arg.name
            for example_arg in self.kernel_autotune_example_arg_cache.values()
            if example_arg.last_kernel == kernel_name
        )
        tensors_to_delete.update(
            storage.name
            for storage in self.kernel_autotune_storage_cache.values()
            if storage.last_kernel == kernel_name
        )
        return tensors_to_delete

    def generate_example_arg_value(
        self,
        arg,
        arg_type,
        raw_arg=None,
        *,
        kernel_name: str | None = None,
        storage_cache: dict[str, AutotuneStorage] | None = None,
        storage_arg: AutotuneStorageArg | None = None,
    ):
        """Emit code that creates one synthetic argument for autotuning.

        Tensor arguments use shared backing storage when ``storage_arg`` is
        provided; unsupported arguments retain independent allocation.
        """
        # Example values must agree with each other: a view must fit its
        # backing storage and scalars must match tensor shapes.
        if self.kernel_autotune_hint_state is None:
            self.kernel_autotune_hint_state = ConsistentHintState(
                V.graph.sizevars.shape_env
            )
        with consistent_hints(self.kernel_autotune_hint_state):
            return self._generate_example_arg_value(
                arg,
                arg_type,
                raw_arg,
                kernel_name=kernel_name,
                storage_cache=storage_cache,
                storage_arg=storage_arg,
            )

    def _generate_example_arg_value(
        self,
        arg,
        arg_type,
        raw_arg=None,
        *,
        kernel_name: str | None = None,
        storage_cache: dict[str, AutotuneStorage] | None = None,
        storage_arg: AutotuneStorageArg | None = None,
    ):
        if isinstance(arg_type, torch_dtype):
            if isinstance(raw_arg, ir.TMADescriptor):
                # first we generate the underlying buffer
                buf_name = raw_arg.get_tensor().get_name()
            elif self.args_to_buffers.get(arg):
                buf_name = arg
            else:
                if raw_arg is None:
                    raise AssertionError(
                        "V.graph.get_buffer(arg) and raw_arg can't be None at the same time"
                    )
                buf_name = f"tmp_arg_{self.kernel_autotune_tmp_arg_idx}"
                self.kernel_autotune_tmp_arg_idx += 1

            buf = self._get_tensor_arg_ir_node(arg, raw_arg)
            if buf is None:
                raise AssertionError(f"Failed to find a buffer for arg {arg}")

            if storage_arg is not None:
                if kernel_name is None:
                    raise AssertionError(
                        "kernel_name is required for shared autotune storage"
                    )
                if storage_cache is None:
                    raise AssertionError(
                        "storage_cache is required for shared storage arguments"
                    )
                _, storage_name = self._get_or_create_autotune_storage(
                    storage_arg,
                    kernel_name=kernel_name,
                    storage_cache=storage_cache,
                )
                tensor = storage_arg.tensor
                size = V.graph.sizevars.optimization_hints(tensor.get_size())
                stride = V.graph.sizevars.optimization_hints(tensor.get_stride())
                offset = V.graph.sizevars.optimization_hint(tensor.get_layout().offset)
                self.kernel_autotune_calls.writeline(
                    f"{buf_name} = torch.as_strided({storage_name}, {size}, {stride}, {offset})"
                )
            else:
                layout = buf.get_layout()
                size = V.graph.sizevars.optimization_hints(buf.get_size())
                allocation_node = cast(
                    ir.TensorBox | ir.StorageBox | ir.Buffer | ir.TorchBindObject,
                    buf,
                )
                allocation_size = V.graph.sizevars.optimization_hints(
                    V.graph.get_allocation_size(allocation_node)
                )
                stride = V.graph.sizevars.optimization_hints(buf.get_stride())

                device = buf.get_device()
                dtype = buf.get_dtype()
                offset = V.graph.sizevars.optimization_hint(layout.offset)
                value = f"generate_example_value({size}, {stride}, '{coor_device_str(device)}', {dtype}, {offset}, {allocation_size})"
                self.kernel_autotune_calls.writeline(f"{buf_name} = {value}")

            if isinstance(raw_arg, ir.TMADescriptor):
                # generate another line initializing a host-side TMA
                # descriptor from the underlying buffer created above
                value = self._generate_tma_descriptor_call(
                    desc=raw_arg,
                    apply_size_hints=True,
                )
                buf_name = arg
                self.kernel_autotune_calls.writeline(f"{buf_name} = {value}")

            return buf_name
        elif issubclass(arg_type, sympy.Basic) or isinstance(arg, SymbolicCallArg):
            # arg is a symbol or symbolic expression
            if isinstance(arg, str):
                if arg in self._meta_vars:
                    return arg
                if raw_arg is None:
                    return "None"
                arg = raw_arg
            if isinstance(arg, SymbolicCallArg):
                arg = arg.inner_expr
            if arg in V.graph.sizevars.inv_precomputed_replacements:
                arg = V.graph.sizevars.inv_precomputed_replacements[arg]

            return str(V.graph.sizevars.optimization_hint(arg))

        elif isinstance(arg, (str, int, float, bool)):
            return str(arg)
        elif isinstance(arg, list):
            return f"[{', '.join(self.generate_example_arg_value(a, type(a)) for a in arg)}]"
        else:
            raise NotImplementedError(f"Unsupported type {type(arg)}")

    def _grid_dim_str(self, grid_per_dim):
        if isinstance(grid_per_dim, list):
            return (
                "[" + ", ".join(self._grid_dim_str(item) for item in grid_per_dim) + "]"
            )
        else:
            return pexpr(grid_per_dim)

    def generate_kernel_call(
        self,
        kernel_name: str,
        call_args,
        *,
        device=None,
        triton=True,
        arg_types=None,
        raw_keys=None,
        raw_args=None,
        triton_meta: TritonMeta | None = None,
        inductor_meta=None,
        original_fxnode_name=None,
    ):
        """
        Generates kernel call code.

        triton: Defines whether the backend uses Triton for codegen. Otherwise it uses the CUDA language when gpu=True,
                and C++ when gpu=False.
        """

        # Store buffers corresponding to each call arg.
        # This is used to generate example args for autotuning later on.
        self.args_to_buffers.update(
            {
                arg: V.graph.try_get_buffer(arg)
                for arg in call_args
                if isinstance(arg, str)
            }
        )

        device = device or V.graph.get_current_device_or_throw()
        current_stream_idx = V.graph.scheduler.current_stream_idx
        kernel_line = KernelCallLine(
            self,
            kernel_name=kernel_name,
            call_args=call_args,
            # pyrefly: ignore [bad-argument-type]
            raw_keys=raw_keys,
            # pyrefly: ignore [bad-argument-type]
            raw_args=raw_args,
            # pyrefly: ignore [bad-argument-type]
            arg_types=arg_types,
            triton=triton,
            # pyrefly: ignore [bad-argument-type]
            triton_meta=triton_meta,
            inductor_meta=inductor_meta,
            device=device,
            graph_name=V.graph.name,
            # pyrefly: ignore [bad-argument-type]
            original_fxnode_name=original_fxnode_name,
            current_stream_idx=current_stream_idx,
        )
        module_fqn = V.graph._current_kernel_module_fqn
        if (
            module_fqn
            and config.triton.cudagraph_kernel_annotations
            and not V.graph.cpp_wrapper
            and not V.graph.fx_wrapper
        ):
            self.writeline(AnnotatedKernelCallLine(kernel_line, module_fqn))
        else:
            self.writeline(kernel_line)

    def _generate_kernel_call_helper(
        self,
        kernel_name: str,
        call_args,
        *,
        device=None,
        triton=True,
        arg_types=None,
        raw_keys=None,
        raw_args=None,
        triton_meta: TritonMeta | None = None,
        inductor_meta=None,
        graph_name="",
        original_fxnode_name=None,
        current_stream_idx=None,
    ):
        device = device or V.graph.get_current_device_or_throw()
        if not triton and device.type not in ("cuda", "xpu"):
            if device.type == "cpu":
                self.writeline(self.wrap_kernel_call(kernel_name, call_args))
            elif device.type == "mps":
                # TODO: Fix me, MPS does not expose streams now
                self.writeline(self.wrap_kernel_call(kernel_name, call_args))
            else:
                raise RuntimeError(f"device {device.type} nyi")
            return

        call_args_str = self.prepare_triton_kernel_call(call_args)
        call_args_str = ", ".join(call_args_str)
        if current_stream_idx is not None and current_stream_idx != DEFAULT_STREAM_IDX:
            # Inside a user stream context: emit a fresh get_raw_stream call so
            # it picks up the active stream at runtime, rather than reusing the
            # LRU-cached stream0 variable which captured the default stream.
            self.write_get_raw_stream_header()
            stream_name = "raw_stream"
            if config.triton.autotune_at_compile_time:
                self._write_autotune_get_raw_stream(stream_name, device.index)
            self.writeline(
                f"{stream_name} = get_raw_stream({_coor_device_idx_ref(device.index)})"
            )
        else:
            stream_name = PythonWrapperCodegen.write_get_raw_stream(
                self, device.index, graph_name
            )
        if not triton:
            stream_ptr = f"c_void_p({stream_name})"
            self.writeline(
                f"{kernel_name}.{kernel_name}({call_args_str}, {stream_ptr})"
            )
            return

        self.write_triton_header_once()

        autotune_in_block = (
            config.triton.autotune_at_compile_time
            and kernel_name not in self.kernel_autotune_names
        )
        if (
            autotune_in_block
            and inductor_meta
            and inductor_meta.get("asserts_need_real_inputs")
        ):
            # The block runs kernels on generated tensors, which need not hold
            # what the asserts check (an index computed from zeros can be out of
            # range), and a failed device assert leaves the device unusable. So
            # the kernel keeps its first config: the C++ wrapper needs its binary
            # now, and a Python module launches it from KERNEL_CONFIGS, because a
            # precompiled module must not tune when it runs. A multi-kernel has no
            # row and picks its sub-kernel at its first launch, which is why
            # precompile turns multi-kernels off.
            log.info(
                "Skipping compile-time autotuning for kernel %s, which has device asserts.",
                kernel_name,
            )
            # A kernel the root and a subgraph both call is kept once, so that the
            # second call does not overwrite whether it had choices.
            if kernel_name not in self.kernels_kept_for_asserts and (
                V.graph.cpp_wrapper or not kernel_name.startswith("multi_kernel_")
            ):
                self.kernel_autotune_calls.writeline(
                    f"{KEPT_KERNELS_HAD_CHOICES}[{kernel_name!r}] = "
                    f"{kernel_name}.use_first_config(stream={stream_name})"
                )
                self.kernels_kept_for_asserts[kernel_name] = device.type
        elif autotune_in_block:
            # Create example args for autotune in a separate epilogue
            if not (arg_types is not None and len(call_args) == len(arg_types)):
                raise AssertionError("call_args and arg_types do not match")

            autotune_args = None
            if original_fxnode_name and V.graph.autotuning_mapping:
                autotune_args = V.graph.autotuning_mapping.get(
                    original_fxnode_name, None
                )

            _per_kernel = config.aot_inductor.autotune_per_kernel_alloc

            def get_autotune_deletion_call() -> str:
                """Returns del for tensors whose last consumer is this kernel."""
                tensors_to_delete = self._get_autotune_tensors_to_delete(kernel_name)
                if tensors_to_delete:
                    return f"del {', '.join(tensors_to_delete)}\n"
                return ""

            def infer_arg_by_inputs(raw_keys, raw_args, idx, reused_args):
                """We try to infer raw_arg (i.e. raw_args[idx]) from remaining raw_args.
                This is particularly useful for jagged cases, where the dimension is often
                being passed in as an input."""

                target_arg = raw_args[idx]
                if target_arg in reused_args:
                    return True

                for i, (raw_key, raw_arg) in enumerate(zip(raw_keys, raw_args)):
                    if i == idx or not isinstance(raw_arg, IRNode):
                        continue

                    triton_input = ""
                    if autotune_args and raw_key in autotune_args:
                        triton_input = self.get_autotuning_input_name(  # type: ignore[attr-defined]
                            autotune_args[raw_key]
                        )
                    if triton_input == "":
                        continue

                    try:
                        layout = raw_arg.get_layout()
                        for dim, s in enumerate(layout.size):
                            if s == target_arg:
                                reused_args[target_arg] = f"{triton_input}.shape[{dim}]"
                                return True
                    except NotImplementedError:
                        # If layout for this IRNode is not implemented, we could just skip.
                        # Only raise for other Error cases.
                        continue
                return False

            all_args = []
            tensor_arg_strs = []  # used only when _per_kernel is True
            # Base buffer name -> backing tensor generated for this kernel.
            per_kernel_storage_cache: dict[str, AutotuneStorage] = {}
            if raw_args is None:
                # create a dummy raw_args for uniform behavior in the following loop
                if raw_keys is not None:
                    raise AssertionError("keys are not None but args are")
                raw_keys = [None] * len(call_args)
                raw_args = [None] * len(call_args)
            else:
                if raw_keys is None:
                    raise AssertionError("raw_keys must be provided with raw_args")
                if len(raw_args) != len(call_args):
                    raise AssertionError("call_args and raw_args do not match")

            # Kernel argument name -> its logical tensor and canonical backing buffer.
            # Arguments omitted from this map use independent synthetic storage and
            # do not share a backing allocation with other arguments.
            autotune_storage_args: dict[str, AutotuneStorageArg] = (
                self._collect_autotune_storage_args(
                    call_args,
                    arg_types,
                    raw_keys,
                    raw_args,
                    autotune_args,
                )
            )

            reused_args = {}
            for i, (arg, arg_type, raw_key, raw_arg) in enumerate(
                # pyrefly: ignore [bad-argument-type, no-matching-overload]
                zip(call_args, arg_types, raw_keys, raw_args)
            ):
                key = None
                if isinstance(arg, str) and "=" in str(arg):
                    # arg may be passed in a kwarg style, and then we need to extract its value
                    key, arg = arg.split("=")

                triton_input: str | None = None
                if autotune_args and raw_key in autotune_args:
                    triton_input = self.get_autotuning_input_name(  # type: ignore[attr-defined]
                        autotune_args[raw_key]
                    )

                # The captured sample input of a TMA argument is the descriptor's
                # underlying tensor, not the descriptor the kernel expects.
                if triton_input and isinstance(raw_arg, ir.TMADescriptor):
                    if isinstance(raw_arg, ir.TMADescriptorStable):
                        desc_call = self._generate_tma_descriptor_call_stable(
                            raw_arg, apply_size_hints=True, tensor_ref=triton_input
                        )
                        self.kernel_autotune_calls.writeline(f"{arg} = {desc_call}")
                        triton_input = arg
                    else:
                        # Experimental descriptors take explicit dims, which are
                        # size hints here and may not match the sample tensor, so
                        # fall back to a synthetic tensor and descriptor.
                        triton_input = None

                if triton_input:
                    arg_str = triton_input
                    if not isinstance(arg_type, torch_dtype) and (
                        issubclass(arg_type, sympy.Basic)
                        or isinstance(arg, SymbolicCallArg)
                    ):
                        reused_args[raw_arg] = arg_str
                elif raw_key == "" and infer_arg_by_inputs(
                    raw_keys, raw_args, i, reused_args
                ):
                    # Empty raw_key means this is an arg that's not native to the triton kernel,
                    # and is being added by inductor.
                    arg_str = reused_args[raw_arg]
                elif isinstance(arg_type, torch_dtype):
                    # workspace allocation is already generated by `generate_workspace_allocation()`
                    # in `TritonKernel.call_kernel()`.
                    if re.match(r"^(workspace|semaphore)", arg):
                        arg_str = arg
                    elif _per_kernel:
                        # Generate a fresh argument for this kernel.
                        storage_plan = autotune_storage_args.get(arg)
                        arg_str = self.generate_example_arg_value(
                            arg,
                            arg_type,
                            raw_arg,
                            kernel_name=kernel_name,
                            storage_cache=per_kernel_storage_cache,
                            storage_arg=storage_plan,
                        )
                        tensor_arg_strs.append(arg_str)
                    else:
                        cached_example_arg = self.kernel_autotune_example_arg_cache.get(
                            arg
                        )
                        if cached_example_arg is not None:
                            arg_str = cached_example_arg.name
                            storage_key = cached_example_arg.storage_key
                            # A cache hit skips _get_or_create_autotune_storage(),
                            # so record this kernel as the backing allocation's
                            # last consumer here.
                            if storage_key is not None:
                                storage = self.kernel_autotune_storage_cache[
                                    storage_key
                                ]
                                self.kernel_autotune_storage_cache[storage_key] = (
                                    AutotuneStorage(
                                        storage.name,
                                        kernel_name,
                                    )
                                )
                        else:
                            storage_plan = autotune_storage_args.get(arg)
                            arg_str = self.generate_example_arg_value(
                                arg,
                                arg_type,
                                raw_arg,
                                kernel_name=kernel_name,
                                storage_cache=self.kernel_autotune_storage_cache,
                                storage_arg=storage_plan,
                            )
                            storage_key = (
                                storage_plan.base_buffer.get_name()
                                if storage_plan is not None
                                else None
                            )

                        self.kernel_autotune_example_arg_cache[arg] = (
                            AutotuneExampleArg(
                                arg_str,
                                kernel_name,
                                storage_key,
                            )
                        )
                else:
                    arg_str = self.generate_example_arg_value(arg, arg_type, raw_arg)

                if isinstance(arg, str) and should_unwrap_unspec_arg(arg):
                    arg_str += ".item()"
                all_args.append(arg_str if key is None else f"{key}={arg_str}")

            # Make sure kernel launch under a device guard because models don't always run on device 0
            # The autotune block inlines the current-device expression rather than using the
            # call()-local _coor_device_idx variable, which is not in scope here.
            guard_idx = (
                V.graph.device_ops.current_device_idx_expr()
                if _coor_enabled()
                else device.index
            )
            self.kernel_autotune_calls.writeline(
                f"with {V.graph.device_ops.device_guard(guard_idx)}:"
            )
            self.kernel_autotune_calls.do_indent()
            self.kernel_autotune_calls.writeline(
                f"{kernel_name}.run({', '.join(all_args)}, stream={stream_name})"
            )
            self.kernel_autotune_calls.do_unindent()

            if _per_kernel and tensor_arg_strs:
                tensors_to_delete = OrderedSet(tensor_arg_strs)
                tensors_to_delete.update(
                    storage.name for storage in per_kernel_storage_cache.values()
                )
                self.kernel_autotune_calls.writeline(
                    f"del {', '.join(tensors_to_delete)}"
                )
            elif not _per_kernel:
                self.kernel_autotune_calls.writeline(
                    DelayReplaceLine(
                        "<del_call>",
                        get_autotune_deletion_call,
                        "<del_call>",
                    )
                )
        if autotune_in_block:
            self.kernel_autotune_names.add(kernel_name)
            self.kernel_autotune_names_all_graphs.add(kernel_name)
            if V.graph.cpp_wrapper:
                # For cpp wrapper, no need to continue codegen for the main body
                return

        # add debug printer code for triton kernel calls at (jit) inductor level
        debug_printer_manager = V.graph.wrapper_code.debug_printer
        debug_printer_manager.set_printer_args(call_args, kernel_name, arg_types, None)
        with debug_printer_manager:
            self.writeline(f"{kernel_name}.run({call_args_str}, stream={stream_name})")
        self.write_triton_header_once()

    def writeline(self, line):
        self.lines.append(line)

    def writelines(self, lines):
        for line in lines:
            self.writeline(line)

    def enter_context(self, ctx):
        self.lines.append(LineContext(ctx))

    def val_to_arg_str(self, s, type_=None):
        from torch.utils._triton import has_triton_package

        if has_triton_package():
            import triton

        if isinstance(s, SymTypes):
            return pexpr(s.node.expr)
        elif isinstance(s, sympy.Expr):
            return pexpr(s)
        elif isinstance(s, (tuple, list)):

            @dataclasses.dataclass
            class Shim:
                ref: Any

                def __repr__(self):
                    return self.ref

            # Explicitly call the Python version of val_to_arg_str
            return repr(
                type(s)(Shim(PythonWrapperCodegen.val_to_arg_str(self, a)) for a in s)
            )
        elif isinstance(s, torch._ops.OpOverload):
            return _get_qualified_name(s)
        elif isinstance(s, (ir.Buffer, ir.MutableBox, ReinterpretView)):
            return s.codegen_reference()
        elif has_triton_package() and isinstance(s, triton.language.dtype):  # type: ignore[possibly-undefined]
            return repr(s)
        elif isinstance(s, (ir.GeneratorState, ir.OpaqueObjectState)):
            return s.codegen_reference()
        elif is_opaque_constant_type(type(s)):
            obj_repr, opaque_types = get_opaque_obj_repr(s)
            for n, t in opaque_types.items():
                V.graph.opaque_value_type_classes[n] = t
            return obj_repr
        elif isinstance(s, torch.device) and _coor_enabled() and s.index is not None:
            # compile-on-one-rank: repr() of an indexed device would bake this rank's
            # index into the wrapper (e.g. an aten fallback's device= arg renders as
            # device(type='cuda', index=0)), which the "cuda:N" checks do not catch.
            # Emit the bare type so the value follows the enclosing runtime device guard.
            return repr(torch.device(s.type))
        else:
            return repr(s)

    # The following methods are for memory management
    def make_buffer_allocation(self, buffer: BufferLike):
        device = buffer.get_device()
        dtype = buffer.get_dtype()
        shape = tuple(buffer.get_size())
        allocation_shape = tuple(V.graph.get_allocation_size(buffer))
        stride = tuple(buffer.get_stride())
        is_pinned = buffer.get_is_pinned()
        return self.make_allocation(
            buffer.get_name(),
            device,
            dtype,
            shape,
            stride,
            allocation_shape,
            is_pinned,
            borrow=self.borrows(buffer),
        )

    @cache_on_self
    def write_memory_track_allocation_once(self):
        import_str = """
            from torch._inductor.runtime.debug_utils import check_memory_step, track_tensor
            """
        if not V.graph.cpp_wrapper:
            self.imports.splice(import_str, strip=True)

    def make_allocation(
        self,
        name,
        device,
        dtype,
        shape,
        stride,
        allocation_shape=None,
        is_pinned=False,
        borrow=False,
    ):
        if allocation_shape is None:
            allocation_shape = shape

        codegen_shape_tuple = self.codegen_python_shape_tuple(shape)
        codegen_allocation_shape_tuple = self.codegen_python_shape_tuple(
            allocation_shape
        )
        codegen_stride_tuple = self.codegen_python_shape_tuple(stride)
        sizes = f"{codegen_allocation_shape_tuple}, {codegen_stride_tuple}"
        # The fast paths allocate plain TensorImpls, which reinterpret_tensor can view
        fast = False
        if torch._inductor.config.test_configs.track_memory_lifecycle:
            alloc = f"tracked_empty_strided({sizes}, dtype={dtype}, device='{device.type}', name='{name}')"
        elif device.type == "cpu" and is_pinned:
            alloc, fast = f"empty_strided_cpu_pinned({sizes}, {dtype})", True
        elif device.type in ("cpu", "cuda", "xpu", "mtia", "mps"):
            # optimized path for faster allocations, saving ~2us versus the stuff below
            # (borrow_empty_strided_cuda: see borrow_graph_pool_device)
            prefix = "borrow_" if borrow and device.type == "cuda" else ""
            alloc, fast = f"{prefix}empty_strided_{device.type}({sizes}, {dtype})", True
        # all other devices:
        else:
            alloc = f"empty_strided({sizes}, device='{device.type}', dtype={dtype})"
        if codegen_shape_tuple == codegen_allocation_shape_tuple:
            return f"{name} = {alloc}"
        view = f"{codegen_shape_tuple}, {codegen_stride_tuple}"
        if fast:
            # A fresh tensor has offset 0, so this matches as_strided at far lower cost
            return f"{name} = reinterpret_tensor({alloc}, {view})"
        # as_strided preserves backend-specific TensorImpl subclasses
        return f"{name} = {alloc}.as_strided({view})"

    def make_comment(self, line):
        self.writeline(CommentLine(line))

    def make_tensor_alias(self, new_name, old_name, comment=""):
        return f"{self.declare}{new_name} = {old_name}{self.ending}  {self.comment} {comment}"

    def make_buffer_free(self, buffer: BufferLike | ir.TorchBindObject):
        return f"del {buffer.get_name()}"

    def make_free_by_names(self, names_to_del: list[str]):
        return f"del {', '.join(name for name in names_to_del)}"

    def codegen_free_unused_outputs(self, node: ir.ExternKernelAlloc) -> None:
        # The Python wrapper drops unused outputs when it deletes the result tuple.
        pass

    def codegen_exact_buffer_reuse(self, old_name: str, new_name: str, del_line: str):
        return f"{self.declare_maybe_reference}{new_name} = {old_name}{del_line}{self.ending}  {self.comment} reuse"

    def write_provenance_debug_handle(
        self,
        kernel_name,
        debug_handle: int | None = None,
    ):
        if debug_handle is not None:
            self.make_comment(
                f"{self.comment} [Provenance debug handles] {kernel_name}:{debug_handle}"
            )
            if config.trace.provenance_profiler_markers:
                self.write_provenance_profiler_marker(
                    f"inductor_provenance:{kernel_name}:{debug_handle}"
                )

    def write_provenance_profiler_marker(self, marker: str) -> None:
        self.writeline(ProfilerMarkerLine(marker))

    def make_buffer_reuse(self, old: BufferLike, new: BufferLike, delete_old: bool):
        if old.get_dtype() != new.get_dtype():
            raise AssertionError(
                f"expected matching dtypes, got {old.get_dtype()} and {new.get_dtype()}"
            )
        old_name = old.get_name()
        new_name = new.get_name()
        del_line = ";"
        if old_name not in V.graph.get_output_names() and delete_old:
            del_line = f"; {self.make_buffer_free(old)}"

        if old.get_size() == new.get_size() and old.get_stride() == new.get_stride():
            return self.codegen_exact_buffer_reuse(old_name, new_name, del_line)

        reinterpret_view = self.codegen_reinterpret_view(
            old, new.get_size(), new.get_stride(), 0, self.wrapper_call.writeline
        )
        return f"{self.declare}{new_name} = {reinterpret_view}{del_line}  {self.comment} reuse"

    def codegen_deferred_allocation(self, name: str, view: ir.ReinterpretView) -> None:
        self.writeline(
            DeferredLine(
                name,
                f"{self.declare}{name} = {view.codegen_reference()}{self.ending}  {self.comment} alias",
            )
        )

    def codegen_allocation(self, buffer: ir.Buffer):
        name = buffer.get_name()

        if (
            name in V.graph.removed_buffers
            or name in self.allocated
            or isinstance(buffer, (ir.DonatedBuffer, ir.SubgraphBuffer, ir.InputBuffer))
        ):
            return
        self.allocated.add(name)
        if (
            isinstance(
                buffer.get_defining_op(),
                (ir.ExternKernelAlloc, ir.MultiOutput),
            )
            and not buffer.should_allocate()
        ):
            return

        layout = buffer.get_output_spec()
        if isinstance(layout, ir.MutationLayoutSHOULDREMOVE):
            return
        if isinstance(layout, ir.NoneLayout):
            return
        if isinstance(layout, ir.NonOwningLayout):
            if not isinstance(layout.view, ir.ReinterpretView):
                raise AssertionError(f"unexpected {type(layout.view)}: {layout.view}")
            box = layout.view.data
            if not isinstance(box, ir.StorageBox):
                raise AssertionError(type(box))
            input_buffer = box.data
            if not isinstance(input_buffer, (ir.Buffer, ir.ReinterpretView)):
                raise AssertionError(type(input_buffer))
            if isinstance(input_buffer, ir.ReinterpretView):

                def unwrap_views(target) -> ir.Buffer:
                    if isinstance(target, ir.BaseView):
                        return unwrap_views(target.unwrap_view())
                    if isinstance(target, ir.MutableBox):
                        return unwrap_views(target.data)
                    if not isinstance(target, ir.Buffer):
                        raise AssertionError(type(target))
                    return target

                input_buffer = unwrap_views(input_buffer)
            self.codegen_allocation(input_buffer)
            self.writeline(ReinterpretLine(self, input_buffer, buffer, layout))
            return

        if isinstance(layout, ir.CommBufferLayout):
            self.writeline(AllocateLine(self, buffer, comm_buffer=True))
            return

        self.writeline(AllocateLine(self, buffer))

    def codegen_free(self, buffer):
        name = buffer.get_name()

        # can be freed but not reused
        if isinstance(buffer, (ir.InputBuffer, ir.TorchBindObject)):
            self.writeline(FreeLine(self, buffer))
            # A multistream input keeps a preserved copy of its original
            # ({name}_orig, see codegen_deferred_alignment_copies) that each
            # per-stream clone reads from; its lifetime matches the input's, so
            # free it here on the normal last_usage -> codegen_free path.
            if name in self._alignment_orig_saved:
                self._alignment_orig_saved.discard(name)
                self.writeline(self.make_free_by_names([f"{name}_orig"]))
            return

        if isinstance(buffer.get_output_spec(), ir.CommBufferLayout):
            # Comm buffers are not eligible for in-place reuse. Their reuse is
            # achieved exclusively via buffer planning.
            self.writeline(FreeIfNotReusedLine(self, buffer, comm_buffer=True))
            return

        if not self.can_free(buffer):
            return
        self.freed.add(name)

        self.writeline(FreeIfNotReusedLine(self, buffer))

    def can_free(self, input_buffer):
        name = input_buffer.get_name()
        return not (
            name in V.graph.removed_buffers
            or (
                name in V.graph.graph_inputs
                and not isinstance(
                    V.graph.graph_inputs_original[name], ir.DonatedBuffer
                )
            )
            or name in V.graph.constants
            or name in V.graph.torchbind_constants
            or name in V.graph.never_reuse_buffers
            or name in self.freed
        )

    def can_reuse(self, input_buffer, output_buffer=None):
        return self.can_free(input_buffer) and (
            input_buffer.get_name() not in V.graph.never_reuse_but_free_buffers
        )

    def borrow_graph_pool_device(self) -> int | None:
        """The device whose cudagraph pool the graph borrows, if any.
        See config.triton.borrow_cudagraph_pool."""
        return self._borrow_device

    def borrow_opt_out(self, reason: str) -> None:
        """Codegen that emits allocations outside the escape analysis calls
        this; the graph then runs without borrowing."""
        root = self.get_root_graph()
        if root._borrow_device is not None and root._borrow_opt_out is None:
            log.info("borrow_cudagraph_pool: not borrowing, graph uses %s", reason)
            root._borrow_opt_out = reason

    @cache_on_self
    def _borrow_escaping_buffers(self) -> OrderedSet[str]:
        # Computed during codegen, once V.graph.scheduler is final.
        return borrow_escaping_buffers(V.graph)

    def borrow_escapes(self, name: str) -> bool:
        """Whether a graph output can alias buffer `name`, so it must not be borrowed."""
        return (
            self.borrow_graph_pool_device() is not None
            and name in self._borrow_escaping_buffers()
        )

    def borrows(self, buffer: BufferLike | ir.IRNode) -> bool:
        """Whether `buffer`, allocated by the graph, borrows: an intermediate that
        no output can alias, written by an op that mutates no such buffer."""
        return (
            self.borrow_graph_pool_device() is not None
            and not isinstance(buffer, ir.InputBuffer)
            and not self.borrow_escapes(buffer.get_name())
            and not (
                isinstance(buffer, ir.IRNode)
                and any(self.borrow_escapes(m) for m in _mutated_names(buffer))
            )
        )

    def did_reuse(self, buffer, reused_buffer):
        # Check whether a given buffer was reused by a possible reuser in the wrapper codegen
        # Can be consulted from inside ir codegen, e.g. to determine whether a copy is needed
        return (
            buffer.get_name() in self.reuses
            and self.reuses[buffer.get_name()] == reused_buffer.get_name()
        )

    def codegen_inplace_reuse(self, input_buffer: ir.Buffer, output_buffer: ir.Buffer):
        if not can_match_buffer_size(input_buffer, output_buffer):
            raise AssertionError(
                "expected input_buffer and output_buffer sizes to match"
            )
        self.codegen_allocation(input_buffer)
        self.freed.add(input_buffer.get_name())
        self.allocated.add(output_buffer.get_name())
        self.reuses[output_buffer.get_name()] = input_buffer.get_name()
        self.writeline(ReuseLine(self, input_buffer, output_buffer))

    def codegen_unbacked_symbol_decl(self, symbol):
        name = str(symbol)
        if name in self.unbacked_symbol_decls:
            return name
        else:
            # When in CppWrapperCpu, we should only generate the declaration once
            self.unbacked_symbol_decls.add(name)
            return self.declare + name

    def codegen_unbacked_symbol_defs_for_outputs(
        self,
        output_name: str,
        outputs: Any,
        unbacked_bindings: dict[sympy.Symbol, pytree.KeyPath] | None,
    ) -> None:
        unbacked_bindings = resolve_unbacked_bindings(
            V.graph.sizevars.shape_env, unbacked_bindings
        )
        self.writeline(
            UnbackedSymbolDefsLine(self, output_name, outputs, unbacked_bindings)
        )

    def _codegen_unbacked_symbol_defs_for_outputs(
        self,
        output_name: str,
        outputs: Any,
        unbacked_bindings: dict[sympy.Symbol, pytree.KeyPath] | None,
    ) -> None:
        if not unbacked_bindings:
            return

        # This code is designed to generate code expressions from symbolic paths (keypaths)
        # associated with certain symbols (unbacked bindings). These keypaths describe how
        # to access the unbacked symbol in a structured way.
        # For example, we might want to generate "u0 = outs[0].stride(1)"", where s = u0, and the keypath
        # describes the structure of "outs[0].stride(1)", like [SequenceKey(0), CallMethodKey("stride"), SequenceKey[1]].
        for s, keypath in unbacked_bindings.items():
            # `go` recursively constructs a code expression by processing each element of
            # the keypath and construct the expression incrementally.
            # For example, given output name outs and keypath [SequenceKey(0), CallMethodKey("stride", 1)],
            # it generates "outs[0]" based on SequenceKey(0), then recursively go("outs[0]", [CallMethodKey("stride"), ...])
            def go(expr: str, keypath: pytree.KeyPath):
                if keypath == ():
                    return expr

                if (
                    len(keypath) >= 2
                    and isinstance(keypath[0], CallMethodKey)
                    and isinstance(keypath[1], pytree.SequenceKey)
                ):
                    return go(
                        f"{expr}.{keypath[0].name}({keypath[1].idx})", keypath[2:]
                    )
                elif isinstance(keypath[0], CallMethodKey):
                    return go(f"{expr}.{keypath[0].name}()", keypath[1:])
                elif isinstance(keypath[0], pytree.SequenceKey):
                    return (
                        go(f"std::get<{keypath[0].idx}>({expr})", keypath[1:])
                        if V.graph.cpp_wrapper
                        else go(f"{expr}[{keypath[0].idx}]", keypath[1:])
                    )
                elif isinstance(keypath[0], DivideByKey):
                    # TODO: need to assert divisibility
                    if V.graph.cpp_wrapper:
                        return go(f"({expr} / {keypath[0].divisor})", keypath[1:])
                    return go(f"{expr}.__floordiv__({keypath[0].divisor})", keypath[1:])
                else:
                    raise AssertionError(f"unrecognized keypath {keypath}")

            # `go_outer` manages the top-level logic for generating the final expression.
            # It handles special cases for C++ code generation and adjusts
            # the keypath based on the context (e.g., single vs. multiple outputs).
            def go_outer():  # type: ignore[no-untyped-def]
                if V.graph.cpp_wrapper:
                    # Special handling for the top level buffer access,
                    # because self.get_name() is actually never bound; the
                    # individual output arguments are bound by
                    # generate_c_shim_fallback_kernel
                    node, remaining_keypath = _resolve_nested_output(outputs, keypath)
                    return go(node.get_name(), remaining_keypath)
                else:
                    return go(output_name, keypath)

            self.writeline(
                f"{self.codegen_unbacked_symbol_decl(s)} = {go_outer()}{self.ending}"
            )

    def codegen_subgraph_by_inlining(self, subgraph, outer_inputs, outer_outputs):
        # TODO (desertfire) - This function is the old way of supporting
        # subgraph codegen by inlining subgraphs in the output code. For python
        # wrapper, we have moved to lifting subgraphs as functions, supported by
        # `codegen_subgraph` function.
        #
        # However this does not work with cpp wrapper. With cpp wrapper, we make
        # two passes and the kernels are shared from the first pass to the next.
        # Therefore, both the Python and CppWrapper need to share the some
        # codegen infra. For now, CppWrapperCpu has not been updated to lift the
        # subgraph as functions. Therefore for cpp_wrapper first pass with
        # PythonWrapper, we still fallback to the old way of inlining subgraphs
        # in the output code. Once we update CppWrapperCpu, we can remove this
        # function.
        def _codegen_subgraph_prefix():
            if len(subgraph.graph.graph_inputs) != len(outer_inputs):
                raise AssertionError(
                    f"expected matching input counts, got {len(subgraph.graph.graph_inputs)} != {len(outer_inputs)}"
                )
            for inner_input, outer_input in zip(
                subgraph.graph.graph_inputs, outer_inputs
            ):
                self.writeline(
                    f"{self.declare}{inner_input} = {outer_input}{self.ending}"
                )

        def _codegen_subgraph_suffix():
            if len(subgraph.graph.graph_outputs) != len(outer_outputs):
                raise AssertionError(
                    f"expected matching output counts, got {len(subgraph.graph.graph_outputs)} != {len(outer_outputs)}"
                )
            for inner_output, outer_output in zip(
                subgraph.graph.graph_outputs, outer_outputs
            ):
                self.writeline(
                    f"{outer_output} = {inner_output.codegen_reference()}{self.ending}"
                )

        try:
            self.push_codegened_graph(subgraph.graph)
            # Only ir.Subgraph (invoke_subgraph regions) carries nested config
            # patches; other subgraph adapters (e.g. the CodegenGraph used for
            # decompose_k) have none.
            inductor_config_patches = getattr(subgraph, "inductor_config_patches", None)
            ctx = (
                config.patch(inductor_config_patches)
                if inductor_config_patches
                else contextlib.nullcontext()
            )
            with ctx:
                self.writeline(f"{self.comment} subgraph: {subgraph.name}")
                _codegen_subgraph_prefix()
                parent_graph = V.graph
                with V.set_graph_handler(subgraph.graph):
                    subgraph.graph.codegen_subgraph(
                        parent_graph=parent_graph,
                    )
                _codegen_subgraph_suffix()
        finally:
            self.pop_codegened_graph()

    def codegen_partition_call(
        self,
        partition_id: int,
        partition_signatures: ir.GraphPartitionSignature,
    ):
        """Generate code to call a graph partition"""
        input_deallocation = partition_signatures.input_deallocation
        output_nodes = partition_signatures.output_nodes

        input_names = list(input_deallocation.keys()) + [
            symbol_input.name for symbol_input in partition_signatures.symbol_inputs
        ]

        inputs = ", ".join(input_names) + ("," if len(input_names) == 1 else "")

        output_names = [node.get_name() for node in output_nodes]
        outputs = ", ".join(output_names) + ("," if len(output_nodes) == 1 else "")

        # Create a list of inputs for the subgraph call
        self.writeline(f"partition{partition_id}_args = [{inputs}]")

        names_to_del = [
            name for name, deallocate in input_deallocation.items() if deallocate
        ]
        if names_to_del:
            self.writeline(f"del {', '.join(names_to_del)}")

        # Call the subgraph launcher function
        self.writeline(
            f"({outputs}) = self.partitions[{partition_id}](partition{partition_id}_args)"
        )
        self.writeline(f"del partition{partition_id}_args")

    def get_partition_name(self, partition_id: int) -> str:
        return f"partition_{partition_id}"

    def set_all_partition_names(self, num_partitions: int):
        self.all_partition_names = list(
            map(self.get_partition_name, range(num_partitions))
        )

    def codegen_subgraph_call_with_flattened_outputs(
        self, subgraph, outer_inputs, outer_flattened_outputs
    ):
        # Get the input and output names of the subgraph
        outer_output_names = ", ".join(outer_flattened_outputs) + (
            "," if len(outer_flattened_outputs) == 1 else ""
        )
        outer_input_names = ", ".join(outer_inputs) + (
            "," if len(outer_inputs) == 1 else ""
        )

        self.writeline(f"{subgraph.graph.name}_args = [{outer_input_names}]")

        # Call the subgraph launcher function
        self.writeline(
            f"({outer_output_names}) = {subgraph.graph.name}({subgraph.graph.name}_args)"
        )

    def codegen_subgraph_call(self, subgraph, outer_inputs, outer_buffer_name):
        # Get the input and output names of the subgraph
        outer_input_names = ", ".join(outer_inputs) + (
            "," if len(outer_inputs) == 1 else ""
        )

        self.writeline(f"{subgraph.graph.name}_args = [{outer_input_names}]")

        # Since the buffers are already put into the args list, we can free the
        # buffers here.
        V.graph.scheduler.free_buffers()

        # Call the subgraph launcher function
        self.writeline(
            f"{outer_buffer_name} = {subgraph.graph.name}({subgraph.graph.name}_args)"
        )

    def codegen_subgraph_common(self, subgraph):
        self.push_codegened_graph(subgraph.graph)
        self.make_comment("")
        self.make_comment(f"{self.comment} subgraph: {subgraph.name}")

        parent_graph = V.graph
        subgraph.graph.cpp_wrapper = parent_graph.cpp_wrapper
        subgraph.graph.fx_wrapper = parent_graph.fx_wrapper

        if subgraph.graph.name not in self.already_codegened_subgraphs:
            # If it is already codegened, the parent wrapper already has
            # subgraph fn by name subgraph.graph.name
            # Only ir.Subgraph (invoke_subgraph regions) carries nested config
            # patches; other subgraph adapters (e.g. the CodegenGraph used for
            # decompose_k) have none.
            inductor_config_patches = getattr(subgraph, "inductor_config_patches", None)
            ctx = (
                config.patch(inductor_config_patches)
                if inductor_config_patches
                else contextlib.nullcontext()
            )
            with ctx, V.set_graph_handler(subgraph.graph):
                # Call the codegen of subgraph recursively
                subgraph_code, _ = subgraph.graph.codegen()
            subgraph_name = subgraph.graph.name
            self.already_codegened_subgraphs.add(subgraph_name)
            self.define_subgraph_launcher_fn(subgraph_name, subgraph_code)

    def codegen_subgraph_with_flattened_outputs(
        self, subgraph, outer_inputs, outer_flattened_outputs
    ):
        self.codegen_subgraph_common(subgraph)
        self.codegen_subgraph_call_with_flattened_outputs(
            subgraph, outer_inputs, outer_flattened_outputs
        )

    def codegen_subgraph(self, subgraph, outer_inputs, outer_buffer_name):
        # Codegen subgraph by recursively calling the codegen for the subgraph.
        # This lifts the subgraph as a function in the output code.
        self.codegen_subgraph_common(subgraph)
        self.codegen_subgraph_call(subgraph, outer_inputs, outer_buffer_name)

    def codegen_invoke_subgraph(self, invoke_subgraph):
        name = invoke_subgraph.get_name()

        self.writeline(f"{name} = [None] * {len(invoke_subgraph.outputs)}")
        outer_inputs = [buf.codegen_reference() for buf in invoke_subgraph.inputs]

        if V.graph.aot_mode:
            outer_outputs = [
                f"{name}[{i}]" for i in range(len(invoke_subgraph.outputs))
            ]
            self.codegen_subgraph_by_inlining(
                invoke_subgraph.subgraph, outer_inputs, outer_outputs
            )
        else:
            self.codegen_subgraph(invoke_subgraph.subgraph, outer_inputs, name)

    def codegen_switch(self, node) -> None:
        name = node.get_name()

        outer_inputs = [buf.codegen_reference() for buf in node.operands]

        selector_ref = node.selector.codegen_reference()
        # Evaluate the selector once into a named local.
        selector_var = f"{name}_selector"
        if not isinstance(node.selector, ir.ShapeAsConstantBuffer):
            # move the Tensor selector to host; always as int so the branch loop
            # can use uniform index comparisons (cond: True==1, False==0)
            self.writeline(f"{selector_var} = int({selector_ref}.item())")
        else:
            # ShapeAsConstantBuffer yields a Python bool/int expression; wrap in
            # int() so "== <idx>" comparisons don't form a Python chained comparison.
            self.writeline(f"{selector_var} = int({selector_ref})")

        self.writeline(f"{name} = [None] * {len(node.outputs)}")

        def _emit_branch(keyword: str, condition: str, branch) -> None:
            self.writeline(f"{keyword}{condition}:")
            self.writeline(EnterSubgraphLine(self, branch.graph))
            if V.graph.aot_mode:
                outer_outputs = [f"{name}[{i}]" for i in range(len(node.outputs))]
                self.codegen_subgraph_by_inlining(branch, outer_inputs, outer_outputs)
            else:
                self.codegen_subgraph(branch, outer_inputs, name)
            self.writeline(ExitSubgraphLine(self))

        num_branches = len(node.branches)
        for b_idx, branch in enumerate(node.branches):
            if b_idx == 0:
                keyword, condition = "if", f" {selector_var} == 0"
            elif b_idx < num_branches - 1:
                keyword, condition = "elif", f" {selector_var} == {b_idx}"
            else:
                keyword, condition = "else", ""
            _emit_branch(keyword, condition, branch)

    def codegen_while_loop(self, while_loop, stack_output):
        """while_loop is codegened as a host side while_loop"""
        # Its output clones and stacks bypass the escape analysis.
        self.borrow_opt_out("while_loop")

        def codegen_subgraph(subgraph, outer_inputs, outer_outputs):
            """Helper method to deduplicate subgraph codegen logic"""
            if V.graph.aot_mode:
                self.codegen_subgraph_by_inlining(subgraph, outer_inputs, outer_outputs)
            else:
                self.codegen_subgraph_with_flattened_outputs(
                    subgraph, outer_inputs, outer_outputs
                )

        name = while_loop.get_name()
        outer_carried_inputs = [
            buf.codegen_reference() for buf in while_loop.carried_inputs
        ]
        outer_additional_inputs = [
            buf.codegen_reference() for buf in while_loop.additional_inputs
        ]

        ckp_offset = len(outer_carried_inputs)
        self.writeline(f"{name} = [None] * {len(outer_carried_inputs)}")
        if stack_output:
            self.writeline(
                f"{name}.extend([[] for _ in range({len(outer_carried_inputs)})])"
            )

        for i, inp in enumerate(outer_carried_inputs):
            # set the initial state before the loop
            self.writeline(f"{name}[{i}] = {inp}")

        cond_outer_inputs = [
            *[f"{name}[{i}]" for i in range(len(outer_carried_inputs))],
            *outer_additional_inputs,
        ]
        cond_outer_outputs = [f"{name}_cond_result"]
        body_outer_inputs = list(
            cond_outer_inputs
        )  # same inputs for cond_fn and body_fn
        # Carry over the state from body_fn. Note: We only carry over
        # the carried_inputs part of the inputs, the additional ones
        # are passed in as they're before.
        body_outer_outputs = body_outer_inputs[: len(outer_carried_inputs)]
        # Check condition at the beginning and set up flag
        codegen_subgraph(
            while_loop.cond_subgraph, cond_outer_inputs, cond_outer_outputs
        )
        self.writeline(f"should_loop = {cond_outer_outputs[0]}")
        self.writeline("if not should_loop:")
        if stack_output:
            # Handle the case when loop never executes
            for i, carried_input in enumerate(outer_carried_inputs):
                self.writeline(EnterSubgraphLine(self, while_loop.body_subgraph.graph))
                self.writeline(f"{name}[{i}] = {carried_input}.unsqueeze(0).clone()")
                self.writeline(ExitSubgraphLine(self))
        else:
            for i, carried_input in enumerate(outer_carried_inputs):
                self.writeline(EnterSubgraphLine(self, while_loop.body_subgraph.graph))
                self.writeline(f"{name}[{i}] = {carried_input}.clone()")
                self.writeline(ExitSubgraphLine(self))

        self.writeline("while should_loop:")
        # Body execution
        self.writeline(EnterSubgraphLine(self, while_loop.body_subgraph.graph))
        codegen_subgraph(
            while_loop.body_subgraph, body_outer_inputs, body_outer_outputs
        )
        self.writeline(ExitSubgraphLine(self))

        # Collect outputs if enabled
        if stack_output:
            self.writeline(EnterSubgraphLine(self, while_loop.body_subgraph.graph))
            for i in range(len(outer_carried_inputs)):
                self.writeline(f"{name}[{i + ckp_offset}].append({name}[{i}])")
            self.writeline(ExitSubgraphLine(self))

        # Condition check at end of loop
        self.writeline(EnterSubgraphLine(self, while_loop.cond_subgraph.graph))
        codegen_subgraph(
            while_loop.cond_subgraph, cond_outer_inputs, cond_outer_outputs
        )
        self.writeline(ExitSubgraphLine(self))
        self.writeline(f"    should_loop = {cond_outer_outputs[0]}")

        # Stack outputs after loop completion
        if stack_output:
            self.writeline("# Stack outputs after loop completion")
            for i in range(len(outer_carried_inputs)):
                self.writeline(f"if len({name}[{i + ckp_offset}]) > 0:")
                self.writeline(EnterSubgraphLine(self, while_loop.body_subgraph.graph))
                self.writeline(
                    f"{name}[{i}] = torch.stack({name}[{i + ckp_offset}], dim=0)"
                )
                self.writeline(ExitSubgraphLine(self))

    @staticmethod
    def statically_known_int_or_none(x):
        try:
            if getattr(x, "free_symbols", None):
                # _maybe_evaluate_static will return (s0 // (2 // s0)) as 2, but
                # the actual codegen will still generate the full expression here.
                return None
            if isinstance(x, int):
                return x
            val = V.graph._shape_env._maybe_evaluate_static(x)
            if val is None:
                return val
            return int(val)  # type: ignore[call-overload]
        except Exception:
            return None

    @staticmethod
    def statically_known_list_of_ints_or_none(lst):
        result = []
        for x in lst:
            num = PythonWrapperCodegen.statically_known_int_or_none(x)
            if num is None:
                return None
            result.append(num)
        return result

    @staticmethod
    def is_statically_known_list_of_ints(lst):
        return (
            PythonWrapperCodegen.statically_known_list_of_ints_or_none(lst) is not None
        )

    @staticmethod
    def static_shape_for_buffer_or_none(buffer):
        return PythonWrapperCodegen.statically_known_list_of_ints_or_none(
            buffer.get_size()
        )

    @staticmethod
    def can_prove_buffer_has_static_shape(buffer):
        return PythonWrapperCodegen.static_shape_for_buffer_or_none(buffer) is not None

    @contextlib.contextmanager
    def kernel_profile_scope(
        self,
        kernel_name: str,
        node_schedule: Sequence[BaseSchedulerNode] | ExternKernel,
        enabled: bool | None = None,
    ):
        """Emit a kernel call inside a profiling {} scope block.

        A profiling block is a C++ construct, so this does nothing for the
        Python wrapper; CppWrapperCpu overrides it to emit the real block.
        There, `enabled` left as None means "read the config", which is not the
        same as False: a caller that also records a RecordFunction passes
        kernel_profile_enabled() so the block opens on the same condition as
        the handle.
        """
        yield

    def write_record_function_handle(
        self,
        kernel_name: str,
        profiling_args: Sequence[str | None] | None = None,
    ):
        return

    def records_profiling_args(self) -> bool:
        """Whether write_record_function_handle consumes argument metadata.

        Building that metadata is not free: a reinterpret view mints a tensor
        handle whose only owner is the expression handed back, so a wrapper
        that discards the list leaks the handle. Such a wrapper says so here
        instead, and nothing is built for it.
        """
        return False

    def make_profiling_args(self, values: Sequence[Any]) -> list[str | None] | None:
        """Profiling metadata for a caller whose wrapper hook reorders the
        kernel's arguments, so `_get_profiling_args` cannot derive it.

        Values are the IR nodes in the order the hook passes them, with None
        for each non-tensor. Returns None when nothing would record the result,
        which is what keeps a reinterpret view from emitting an owner-less
        handle.
        """
        if not (self.records_profiling_args() and kernel_profile_enabled()):
            return None
        return _profiling_arg_entries(values)

    @contextlib.contextmanager
    def profiled_kernel_scope(
        self,
        kernel_name: str,
        node_schedule: Sequence[BaseSchedulerNode] | ExternKernel,
        profiling_args: Sequence[str | None] | None = None,
    ):
        """A kernel_profile_scope that also records a
        RAIIAtenRecordFunctionHandle for the kernel.

        The record function only exists on the platforms
        kernel_profile_enabled() accepts, so that is the gate, and it is passed
        down so the surrounding block opens on the same condition.

        A caller whose codegen reorders the kernel's arguments passes
        profiling_args itself; otherwise the metadata is derived from
        node_schedule."""
        enabled = kernel_profile_enabled()
        with self.kernel_profile_scope(kernel_name, node_schedule, enabled=enabled):
            if enabled:
                # Deriving the metadata emits codegen for ReinterpretView
                # arguments, so it is skipped for a wrapper that records none.
                if not self.records_profiling_args():
                    profiling_args = None
                elif profiling_args is None:
                    profiling_args = self._get_extern_kernel_profiling_args(
                        node_schedule
                    )
                self.write_record_function_handle(kernel_name, profiling_args)
            yield

    @staticmethod
    def _get_extern_kernel_profiling_args(
        node_schedule: Sequence[BaseSchedulerNode] | ExternKernel,
    ) -> list[str | None] | None:
        """Profiling metadata for an ExternKernel codegen'd through a dedicated
        wrapper hook instead of the C shim helper.

        This covers the kernels whose argument order the shared builder already
        reproduces; the ones that reorder their arguments on the way to the
        shim supply their own metadata."""
        if not isinstance(node_schedule, ir.ExternKernel):
            return None
        return _get_profiling_args(node_schedule)


class SubgraphPythonWrapperCodegen(PythonWrapperCodegen):
    """
    A wrapper codegen that generates code for a subgraph. For most of the
    methods, we rely on the implementation in the PythonWrapperCodegen. But we
    override a few functions to produce cleaner code (like avoiding writing
    imports twice in the output code)
    """

    def __init__(
        self,
        subgraph_name: str,
        parent_wrapper: PythonWrapperCodegen,
        partition_signatures: ir.GraphPartitionSignature | None = None,
    ):
        # It is necessary to set the subgraph_name before calling super __init__
        # because __init__ calls set_launcher_fn_name
        self.subgraph_name = subgraph_name
        self.parent_wrapper = parent_wrapper
        self.partition_signatures = partition_signatures

        super().__init__()

        root = self.get_root_graph()
        # Only generate auto-tuning block in the main graph
        self.kernel_autotune_defs = root.kernel_autotune_defs
        self.kernel_autotune_calls = root.kernel_autotune_calls
        # Only store kernel src to name mapping in the main graph
        self.src_to_kernel = root.src_to_kernel
        # Same here, only define user-defined Triton kernels in the main graph
        self.user_defined_kernel_cache = root.user_defined_kernel_cache
        # This subgraph's kernels are spliced into the root module.
        self.kernel_sources = root.kernel_sources
        self.kernel_harness_modules = root.kernel_harness_modules
        self.multi_kernel_state = MultiKernelState(parent_wrapper.multi_kernel_state)
        # Its code goes into the root unscanned, so it reports its own uses. The set is
        # the root's, as kernel_sources is, so that a nested subgraph reports straight to
        # the root rather than through each parent; a name reported for code the root
        # does not splice in can only keep a preamble line, never drop one.
        self.names_used_unscanned = root.names_used_unscanned
        self.kernel_configs = root.kernel_configs
        self.kernel_autotune_names_all_graphs = root.kernel_autotune_names_all_graphs
        self.kernels_kept_for_asserts = root.kernels_kept_for_asserts

    def set_launcher_fn_name(self) -> None:
        # This sets up the name of the function containing the launcher code of
        # the subgraph.
        # pyrefly: ignore [bad-assignment]
        self.launcher_fn_name = self.subgraph_name

    def write_header(self) -> None:
        pass

    def add_benchmark_harness(self, output):
        pass

    def needs_use_scan(self) -> bool:
        # The root needs this subgraph's uses even if it writes no conditional line.
        return True

    def scan_for_used_names(self, module: IndentedBuffer) -> None:
        """Add the names ``module``, this subgraph's code, uses to the set shared with
        the root, which splices that code in unscanned. Unlike the root's scan, it sets
        no ``used_names``: it keeps or drops no line of its own."""
        if self.conditional_lines:
            # Only the root keeps or drops them; this scan never would.
            name = self.subgraph_name
            raise AssertionError(f"subgraph {name} wrote a line kept only if used")
        self.names_used_unscanned |= self.names_used_in(module)

    def benchmark_compiled_module(self, output):
        pass

    def write_async_compile_wait(self):
        pass

    def next_kernel_suffix(self) -> str:
        # Ensures that subgraphs kernels do not clash with each other
        return self.parent_wrapper.next_kernel_suffix()

    def generate_after_suffix(self, result: IndentedBuffer) -> None:
        return

    def write_launcher_fn_call_get_indent(self) -> int:
        self.prefix.splice(
            f"""
            def {self.launcher_fn_name}(args):
            """
        )
        prefix_indent = 1
        return prefix_indent

    def get_wrapper_call_indent(self) -> int:
        return 1

    def get_graph_inputs(
        self,
    ) -> dict[str, ir.TensorBox | ir.TorchBindObject | sympy.Expr | None]:
        if signature := self.partition_signatures:
            inputs = signature.input_nodes | {
                str(s): s for s in signature.symbol_inputs
            }
        else:
            inputs = V.graph.graph_inputs
        return inputs

    def get_graph_input_names(self) -> list[str]:
        if signature := self.partition_signatures:
            names = list(signature.input_nodes.keys()) + [
                symbol_input.name for symbol_input in signature.symbol_inputs
            ]
        else:
            names = V.graph.graph_input_names
        return names

    def get_graph_outputs(self) -> list[IRNode]:
        if signature := self.partition_signatures:
            outputs = signature.output_nodes
        else:
            outputs = V.graph.graph_outputs
        return outputs

    def borrow_graph_pool_device(self) -> int | None:
        # Subgraphs and graph partitions run inside the root's `call`, so inside
        # its borrow scope.
        return self.get_root_graph().borrow_graph_pool_device()

    def codegen_allocation(self, buffer: ir.Buffer):
        name = buffer.get_name()
        if (signature := self.partition_signatures) and name in signature.input_nodes:
            # skip allocation if buffer is a subgraph input.
            # This allows reusing an input buffer in graph partition,
            # although this is not allowed in general.
            return

        super().codegen_allocation(buffer)

    def _write_get_raw_stream(
        self, device_idx: int, graph: GraphLowering | None = None
    ) -> str:
        self.write_triton_header_once()
        # pyre-fixme[16]: scheduler.current_stream_name added in scheduler commit
        if (current_stream_name := V.graph.scheduler.current_stream_name) is not None:
            name = f"{current_stream_name}_raw"
            self.writeline(
                f"{name} = {V.graph.device_ops.stream_handle(current_stream_name)}"
            )
        else:
            name = get_raw_stream_name(device_idx)
            self.writeline(
                f"{name} = get_raw_stream({_coor_device_idx_ref(device_idx)})"
            )
        return name

    def codegen_graph_nvtx_range_push(self, post_grad_graph_id: int) -> None:
        """Generate NVTX range push for graph."""
        self.writeline(f"torch.cuda.nvtx.range_push('graph {post_grad_graph_id}')")

    def codegen_graph_nvtx_range_pop(self) -> None:
        """Generate NVTX range pop for graph."""
        self.writeline("torch.cuda.nvtx.range_pop()")

    @cache_on_self
    def write_triton_header_once(self) -> None:
        # TODO: Uncomment in future. This will be needed to support subgraph
        # codegen for cpp wrapper.
        # if config.triton.autotune_at_compile_time:
        #     import_str = self.triton_header_str()
        #     self.kernel_autotune_calls.splice(import_str)
        self.parent_wrapper.write_triton_header_once()

    @cache_on_self
    def write_get_raw_stream_header_once(self) -> None:
        # TODO: Uncomment in future. This will be needed to support subgraph
        # codegen for cpp wrapper.
        # if config.triton.autotune_at_compile_time:
        #     self.kernel_autotune_calls.writeline(
        #         V.graph.device_ops.import_get_raw_stream_as("get_raw_stream")
        #     )
        self.parent_wrapper.write_get_raw_stream_header_once()

    def generate_and_run_autotune_block(self):
        # Only execute auto-tuning block in the main graph
        pass
