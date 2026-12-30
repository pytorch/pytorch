from __future__ import annotations

import collections
import contextlib
import copy
import dataclasses
import enum
import functools
import hashlib
import importlib
import inspect
import io
import itertools
import logging
import operator
import os
import platform
import re
import shutil
import statistics
import sys
import sysconfig
import tempfile
import time
import unittest
from collections.abc import (
    Callable,
    Collection,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    MutableSet,
    Set as AbstractSet,
)
from datetime import datetime
from functools import lru_cache
from typing import (
    Any,
    cast,
    Concatenate,
    Generic,
    Literal,
    NamedTuple,
    Protocol,
    TYPE_CHECKING,
    TypeAlias,
    TypeGuard,
)
from typing_extensions import dataclass_transform, ParamSpec, TypeVar
from unittest import mock

import sympy
from sympy.polys.polyerrors import BasePolynomialError

import torch
import torch.utils._pytree as pytree
from torch._inductor.analysis.device_info import datasheet_dram_bw_gbs, datasheet_tops
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.runtime.namedtuple_helpers import namedtuple_type
from torch._inductor.runtime.tiling import (
    get_axis_prefix,
    is_reduction_prefix,
    is_z_prefix,
)
from torch.fx.passes.regional_inductor import _needs_inductor_compile
from torch.utils._dtype_abbrs import dtype_abbrs

# The IndentedBuffer primitive and its line-map helpers live in torch.utils so
# they can be shared across layers (dynamo guards, AOTAutograd codegen) without
# importing this heavy module. Re-exported here for existing inductor call sites.
from torch.utils._indented_buffer import (
    DeferredLineBase,
    IndentedBuffer,
    LineContext,  # noqa: F401
    ValueWithLineMap,  # noqa: F401
)
from torch.utils._ordered_set import OrderedSet
from torch.utils._pytree import tree_flatten, tree_map_only
from torch.utils._triton import has_triton_package


OPTIMUS_EXCLUDE_POST_GRAD = [
    "activation_quantization_aten_pass",
    "inductor_autotune_lookup_table",
]

from torch.fx.experimental._size_hinting import _sympy_subs
from torch.fx.experimental.symbolic_shapes import (
    free_symbols,
    free_unbacked_symbols,
    GuardOnDataDependentSymNode,
    has_free_unbacked_symbols,
    IterateExprs,
    ShapeEnv,
)


if TYPE_CHECKING:
    from collections.abc import Sequence, ValuesView
    from pathlib import Path

    from torch import SymBool, SymFloat, SymInt
    from torch._prims_common import ELEMENTWISE_TYPE_PROMOTION_KIND, NumberType
    from torch.fx import GraphModule
    from torch.fx.node import Node
    from torch.nn.functional import ScalingType  # type: ignore[attr-defined]

    from .codegen.common import WorkspaceArg
    from .codegen.wrapper import PythonWrapperCodegen
    from .dependencies import Dep
    from .graph import GraphLowering
    from .ir import Buffer, ExternKernel, IRNode, Layout, Operation, ReinterpretView
    from .output_code import CompiledFxGraph
    from .scheduler import BaseSchedulerNode, SchedulerBuffer


T = TypeVar("T")


# Defined before the torch._dynamo import below to avoid a circular import
# when pulled in from dynamo; hence the lazy registry imports in the bodies.
def _gpu_types() -> list[str]:
    """Freshly scan the DeviceInterface registry for GPU-class device types,
    skipping indexed aliases such as "cuda:0". Production code should use the
    GPU_TYPES snapshot below; this scan exists to compute it and for tests.
    """
    from torch._dynamo.device_interface import get_registered_device_interfaces

    return [
        name
        for name, device_interface in get_registered_device_interfaces()
        if ":" not in name and device_interface.is_gpu()
    ]


def _device_is_available(device: str) -> bool:
    """Whether a registered DeviceInterface reports the device available.

    Tolerates partially-implemented out-of-tree interfaces: the base-class
    is_available() raises NotImplementedError, which must not propagate out
    of registry-driven consumers (some run at module import time). Device
    types with no registered interface are likewise treated as unavailable.
    """
    from torch._dynamo.device_interface import get_interface_for_device

    try:
        return get_interface_for_device(device).is_available()
    except NotImplementedError:
        return False


@functools.cache
def get_gpu_type() -> str:
    avail_gpus = [gpu for gpu in GPU_TYPES if _device_is_available(gpu)]

    if not avail_gpus:
        return "cuda"
    if len(avail_gpus) == 1:
        return avail_gpus[0]

    # >1 GPU type available: disambiguate via the current accelerator.
    acc = torch.accelerator.current_accelerator()
    if acc is not None and acc.type in avail_gpus:
        return acc.type
    # Registry order is insertion order and may differ between processes
    # (out-of-tree backends register at import time), so fall back to a
    # stable choice rather than a positional one.
    chosen = "cuda" if "cuda" in avail_gpus else sorted(avail_gpus)[0]
    log.warning(
        "Multiple GPU types %s are available but the current accelerator (%s) "
        "is not one of them; defaulting to %r. Codegen may target the wrong "
        "device.",
        avail_gpus,
        acc,
        chosen,
    )
    return chosen


def has_free_threaded_python() -> bool:
    """
    Detect if Python is running in free-threaded mode (without GIL).

    Uses the sys._is_gil_enabled() API available in Python 3.13+ with
    the --disable-gil flag or PEP 703 implementation.

    Returns:
        bool: True if running free-threaded Python, False otherwise
    """
    # Python 3.13+ with free-threading support
    # Standard Python (always has GIL)
    return hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled()


def should_use_thread_workers() -> bool:
    """
    Determine if compilation workers should use threads instead of processes.

    Checks the compile_worker_mode config and nogil availability.

    Returns:
        bool: True if thread workers should be used, False for process workers
    """
    from torch._inductor import config

    mode = config.compile_worker_mode

    if mode == "thread":
        return True
    elif mode == "process":
        return False
    elif mode == "auto":
        return has_free_threaded_python()
    else:
        raise ValueError(
            f"Invalid compile_worker_mode: {mode!r}. Expected one of 'thread', 'process', or 'auto'."
        )


from torch._dynamo.device_interface import get_interface_for_device
from torch._dynamo.utils import detect_fake_mode
from torch.autograd import DeviceType
from torch.autograd.profiler_util import EventList
from torch.fx.passes.graph_transform_observer import GraphTransformObserver
from torch.fx.passes.shape_prop import ShapeProp
from torch.utils._sympy.functions import (
    CeilDiv,
    CleanDiv,
    FloorDiv,
    Identity,
    Max,
    Mod,
    ModularIndexing,
)
from torch.utils._sympy.symbol import make_symbol, symbol_is_type, SymT
from torch.utils._sympy.value_ranges import bound_sympy, ValueRanges

from . import config
from .runtime.runtime_utils import ceildiv as runtime_ceildiv


_IS_WINDOWS = sys.platform == "win32"

log = logging.getLogger(__name__)


# FX metadata marking a compiler-created ``_scaled_mm(..., scale_result=...)``
# that represents an explicit post-GEMM scalar multiply.  Unlike the public
# operator argument, this scale must still be applied for BF16 output.
FOLDED_SCALED_MM_OUTPUT_SCALE = "inductor_folded_scaled_mm_output_scale"

# Scanned exactly once, when this module is imported. Safe because both
# registration paths precede any import of inductor: autoloaded out-of-tree
# backends register during `import torch` (TORCH_DEVICE_BACKEND_AUTOLOAD, end
# of torch/__init__.py) and explicit ones at their package import (e.g.
# `import torch_npu`), while in-tree backends are registered by
# init_device_reg() inside the scan itself. Registering after this module is
# imported is not supported (see register_interface_for_device).
GPU_TYPES: list[str] = _gpu_types()


_DO_BENCH_PROFILE_EVENT_NAME = "inductor_do_bench_using_profiling"


_T = TypeVar("_T")
VarRanges = dict[sympy.Expr, sympy.Expr]
InputType = torch.Tensor | int | torch.SymInt | None


class ImportableConstexprType(NamedTuple):
    module: str
    qualname: str
    root_name: str


# Keep this aligned with names that generated Triton kernel modules bind before
# evaluating constexpr reprs. Launcher-specific bindings are checked at its call site.
_TRITON_CONSTEXPR_RESERVED_NAMES = frozenset(
    (
        "AttrsDescriptor",
        "AutotuneHint",
        "DeviceProperties",
        "ReductionHint",
        "TileHint",
        "libdevice",
        "math",
        "pl",
        "proton",
        "tl",
        "tl_math",
        "tlx",
        "torch",
        "triton",
        "triton_helpers",
        "triton_heuristics",
    )
)


class ConstexprReprChildren(NamedTuple):
    values: tuple[object, ...]
    rebuild: Callable[[tuple[object, ...]], object]


def get_constexpr_repr_children(value: object) -> ConstexprReprChildren | None:
    """Describe the immediate values included in an object's repr."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = tuple(field for field in dataclasses.fields(value) if field.repr)

        def rebuild_dataclass(children: tuple[object, ...]) -> object:
            # Avoid constructors that could coerce sanitized values back to Enum.
            result = copy.copy(value)
            for field, child in zip(fields, children):
                object.__setattr__(result, field.name, child)
            return result

        return ConstexprReprChildren(
            tuple(getattr(value, field.name) for field in fields),
            rebuild_dataclass,
        )

    attrs_fields = getattr(type(value), "__attrs_attrs__", None)
    if attrs_fields is not None:
        # attrs permits callable repr formatters, so only False hides a field.
        fields = tuple(
            field for field in attrs_fields if getattr(field, "repr", True) is not False
        )

        def rebuild_attrs(children: tuple[object, ...]) -> object:
            result = copy.copy(value)
            for field, child in zip(fields, children):
                object.__setattr__(result, field.name, child)
            return result

        return ConstexprReprChildren(
            tuple(getattr(value, field.name) for field in fields),
            rebuild_attrs,
        )

    repr_args = getattr(value, "__repr_args__", None)
    if callable(repr_args):
        items = tuple(cast(Callable[[], Iterable[tuple[object, object]]], repr_args)())

        def rebuild_repr_args(children: tuple[object, ...]) -> object:
            result = copy.copy(value)
            for (name, _), child in zip(items, children):
                if not isinstance(name, str):
                    raise TypeError(
                        "Cannot sanitize an unnamed value returned by __repr_args__"
                    )
                object.__setattr__(result, name, child)
            return result

        return ConstexprReprChildren(
            tuple(item for _, item in items),
            rebuild_repr_args,
        )

    if isinstance(value, Mapping):
        items = tuple(value.items())
        mapping_constructor = cast(
            Callable[[Mapping[object, object]], object], type(value)
        )

        def rebuild_mapping(children: tuple[object, ...]) -> object:
            # children is the flattened key, value, key, value stream.
            child_iter = iter(children)
            sanitized = dict(zip(child_iter, child_iter))
            if isinstance(value, collections.defaultdict):
                return type(value)(value.default_factory, sanitized)
            return mapping_constructor(sanitized)

        return ConstexprReprChildren(
            tuple(item for pair in items for item in pair),
            rebuild_mapping,
        )

    if isinstance(value, list):
        return ConstexprReprChildren(
            tuple(value), lambda children: type(value)(children)
        )

    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return ConstexprReprChildren(
            tuple(value),
            lambda children: getattr(type(value), "_make")(children),  # noqa: B009
        )

    if isinstance(value, tuple):
        return ConstexprReprChildren(tuple(value), tuple)

    if isinstance(value, AbstractSet):
        set_constructor = cast(Callable[[Iterable[object]], object], type(value))
        return ConstexprReprChildren(tuple(value), set_constructor)

    return None


def _constexpr_type_repr_prefix(value: object) -> str | None:
    value_type = type(value)
    type_name = getattr(value_type, "__name__", None)
    type_qualname = getattr(value_type, "__qualname__", None)
    if type_name is None or type_qualname is None:
        return None
    value_repr = repr(value)
    for prefix in (f"{type_qualname}(", f"{type_name}("):
        if value_repr.startswith(prefix):
            return prefix
    return None


def sanitize_constexpr_for_repr(
    value: object, *, canonicalize_namedtuples: bool = True
) -> object:
    """Prepare constexpr reprs with Enum values and collision-safe NamedTuples."""
    if isinstance(value, enum.Enum):
        return sanitize_constexpr_for_repr(
            value.value, canonicalize_namedtuples=canonicalize_namedtuples
        )
    repr_children = get_constexpr_repr_children(value)
    if repr_children is not None:
        children = tuple(
            sanitize_constexpr_for_repr(
                child, canonicalize_namedtuples=canonicalize_namedtuples
            )
            for child in repr_children.values
        )
        unchanged = all(
            child is original for child, original in zip(children, repr_children.values)
        )
        if canonicalize_namedtuples and pytree.is_namedtuple_instance(value):
            cls = cast(type[NamedTuple], type(value))
            helper_type = namedtuple_type(cls.__name__, tuple(cls._fields))
            if cls is helper_type and unchanged:
                return value
            return helper_type(*children)
        # Rebuilding arbitrary attrs, pydantic, and container subclasses can
        # invoke user code, so preserve the original when sanitization is a no-op.
        if unchanged:
            return value
        return repr_children.rebuild(children)
    return value


def _collect_importable_constexpr_types(
    value: object,
    result: dict[str, ImportableConstexprType],
    seen: OrderedSet[int],
) -> None:
    if id(value) in seen:
        return
    seen.add(id(value))

    # NamedTuple tl.constexpr values are reconstructed by
    # namedtuple_helpers.namedtuple_type (pickle-safe, works for __main__).
    # Do not emit a user-module import for them.
    if pytree.is_namedtuple_instance(value):
        repr_children = get_constexpr_repr_children(value)
        if repr_children is not None:
            for child in repr_children.values:
                _collect_importable_constexpr_types(child, result, seen)
        return

    value_type = type(value)
    type_module = getattr(value_type, "__module__", None)
    type_qualname = getattr(value_type, "__qualname__", None)
    repr_prefix = (
        _constexpr_type_repr_prefix(value) if type_module != "builtins" else None
    )
    if (
        type_module is not None
        and type_qualname is not None
        and type_module != "builtins"
        and repr_prefix is not None
    ):
        if type_module == "__main__" or "<locals>" in type_qualname:
            raise ImportError(
                "Triton constexpr value type "
                f"{type_module}.{type_qualname} is not importable. "
                "Define constexpr config classes at module scope in an importable module."
            )
        repr_qualname = repr_prefix.removesuffix("(")
        if repr_qualname != type_qualname:
            raise ImportError(
                "Triton constexpr nested value type "
                f"{type_module}.{type_qualname} uses the bare name "
                f"{repr_qualname} in its repr, which generated code cannot import. "
                "Use the type's qualified name in its repr."
            )
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            for field in dataclasses.fields(value):
                if field.repr and not field.init:
                    raise ImportError(
                        "Triton constexpr dataclass value type "
                        f"{type_module}.{type_qualname} has repr-visible field "
                        f"{field.name} with init=False, so its repr cannot be "
                        "evaluated as a constructor call. Set repr=False or init=True."
                    )
        root_name = type_qualname.split(".", 1)[0]
        # Structural NamedTuple aliases are emitted before user-type imports.
        # Reserve their namespace so an import cannot replace an emitted type.
        if root_name in _TRITON_CONSTEXPR_RESERVED_NAMES or root_name.startswith(
            "_NamedTuple_"
        ):
            raise ImportError(
                "Triton constexpr value type "
                f"{type_module}.{type_qualname} requires import name {root_name}, "
                "which would shadow a name reserved by generated Triton code. "
                "Rename the root type."
            )
        existing = result.get(root_name)
        # Generated imports bind the root, so sibling nested types from the
        # same module intentionally share one entry.
        if existing is not None and (existing.module, existing.root_name) != (
            type_module,
            root_name,
        ):
            raise ImportError(
                "Triton constexpr values require conflicting imports for "
                f"{root_name}: {existing.module}.{existing.qualname} and "
                f"{type_module}.{type_qualname}"
            )
        result[root_name] = ImportableConstexprType(
            module=type_module,
            qualname=type_qualname,
            root_name=root_name,
        )

    repr_children = get_constexpr_repr_children(value)
    if repr_children is not None:
        for child in repr_children.values:
            _collect_importable_constexpr_types(child, result, seen)


def get_importable_constexpr_types(
    values: Iterable[object],
) -> list[ImportableConstexprType]:
    """Collect imports for constructor-style constexpr reprs that use the type's
    ``__qualname__`` and can be evaluated in the generated module."""
    result: dict[str, ImportableConstexprType] = {}
    seen: OrderedSet[int] = OrderedSet()
    for value in values:
        _collect_importable_constexpr_types(value, result, seen)
    # Import lines are part of the generated kernel source and its cache key, so
    # their order must not depend on set iteration or PYTHONHASHSEED.
    return sorted(result.values(), key=lambda spec: (spec.module, spec.root_name))


XPU_KERNEL_FORMAT = (
    "spv" if _IS_WINDOWS else os.getenv("TORCHINDUCTOR_XPU_KERNEL_FORMAT", "zebin")
)

GPU_KERNEL_BIN_EXTS = {
    "cuda": ".cubin",
    "hip": ".hsaco",
    "xpu": f".{XPU_KERNEL_FORMAT}",
}

GPU_ALIGN_BYTES = 16
ALIGNMENT = 16

TMA_ALIGNMENT = 16
TMA_DESCRIPTOR_SIZE = 128

# AMD TDM descriptor thresholds. Three distinct rules, deliberately separate:
#
# 1. Legality. `make_tensor_descriptor` enforces rank 1-5, a unit innermost
#    stride, and an innermost *block* extent of at least 16 bytes. This is the
#    only alignment-shaped rule Triton actually checks. Note what it does NOT
#    constrain: the logical innermost *extent*. `can_use_tma` requires that to
#    be a 16-byte multiple; TDM has no such rule, because a descriptor load
#    bounds-checks against the logical shape and zero-fills beyond it, so a
#    block may legally overhang the extent. That is what admits FP16 head_dim
#    65 (a 130-byte extent under a 128-element block). Do not copy TMA's rule
#    here: it would reject padded head dimensions that are correct on TDM.
# 2. Operand policy. Inductor additionally requires 16-byte storage offset and
#    outer strides. Conservative, not required: it constrains where an operand
#    may start, and does not establish base-pointer alignment.
# 3. Direct-path policy. 128-byte relative alignment is a *performance* choice.
#    A 16-byte-but-not-128-byte descriptor still compiles and is still correct;
#    it only forgoes the direct request path. Being relative, it never proves a
#    tile starts at a 128-byte address, and it rejects shapes that would have
#    worked (FP16 head_dim 32 is 64 bytes).
_TDM_MIN_INNERMOST_REQUEST_BYTES = TMA_ALIGNMENT
_TDM_OPERAND_ALIGNMENT_BYTES = TMA_ALIGNMENT
_TDM_DIRECT_PATH_RELATIVE_POLICY_BYTES = 128
_TDM_SUPPORTED_DTYPES: OrderedSet[torch.dtype] = OrderedSet(
    [torch.float16, torch.bfloat16, torch.float32]
)

TRITON_FLOAT8_DTYPES = (
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.float8_e4m3fnuz,
    torch.float8_e5m2fnuz,
)

# PyTorch dtypes with valid CUtensorMapDataType mappings.
# Ref: triton/backends/nvidia/include/cuda.h (CUtensorMapDataType enum)
#      triton/_internal_testing.py (tma_dtypes test list)
_TMA_SUPPORTED_DTYPES: OrderedSet[torch.dtype] = OrderedSet(
    [
        torch.uint8,
        torch.int8,
        torch.uint16,
        torch.int16,
        torch.uint32,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        *TRITON_FLOAT8_DTYPES,
    ]
)

ALIGN_BYTES = 64
if not ((ALIGN_BYTES & (ALIGN_BYTES - 1)) == 0 and ALIGN_BYTES >= 8):
    raise AssertionError("must be power of 2")


def _align(nbytes: int) -> int:
    """Round up to the nearest multiple of ALIGN_BYTES"""
    return (nbytes + ALIGN_BYTES - 1) & -ALIGN_BYTES


def _is_aligned(v: sympy.Expr) -> bool:
    """v can be statically proven to be a multiple of ALIGN_BYTES"""
    if isinstance(v, (sympy.Add, sympy.Max, Max)):
        return all(map(_is_aligned, v.args))
    return isinstance(v, align) or sympy.gcd(v, ALIGN_BYTES) == ALIGN_BYTES


class align(sympy.Function):
    """Symbolically round up to the nearest multiple of ALIGN_BYTES"""

    nargs = (1,)
    is_integer = True

    @classmethod
    def eval(cls, value: sympy.Expr) -> sympy.Expr | None:
        if isinstance(value, (int, sympy.Integer)):
            return _align(int(value))
        if _is_aligned(value):
            return value


@dataclasses.dataclass(frozen=True)
class GraphPartitionMap:
    """
    Mapping from the partition info (e.g., input/output) to the graph info
    """

    # a unique id of graph partition
    id: int

    # map partition input indices to graph input indices. None indicates a
    # partition input is not a graph input.
    input_index_mapping: list[int | None]
    # map partition output indices to graph output indices. Empty indicates a
    # partition output is not a graph output. Multiple graph outputs can map to
    # the same partition output when graph outputs alias the same buffer.
    output_index_mapping: list[list[int]]

    # name of constants read/written by the graph partition
    constant_names: list[str]


class GraphPartitionMode(enum.Enum):
    """Whether, and why, a compile is split into partition functions."""

    # One callable: graph_partition is off, unsupported (cpp_wrapper, fx_wrapper,
    # AOT) or unwanted (subgraph bodies, benchmark-only lowerings).
    NONE = "none"
    # config.graph_partition=True.
    FROM_CONFIG = "from_config"


@dataclasses.dataclass(frozen=True)
class GraphPartitionPlan:
    """How one compile is split into partitions, and what the partitions are for.

    Decided once before lowering; GraphLowering and CompiledFxGraph carry it
    instead of reading config.graph_partition. ConstructorMoverPass,
    the cpp_wrapper/fx_wrapper setup and compile_fx's override_cudagraphs
    handling still read the config itself, and the scheduler's
    partition-minimizing reorder requires both it and config.triton.cudagraphs,
    preserving that optimization's opt-in.
    """

    mode: GraphPartitionMode = GraphPartitionMode.NONE
    # The partitions are for CUDA Graphs or a customized partition wrapper: the
    # scheduler splits off ops that cannot be captured, call() leaves the input
    # alignment and NaN asserts to the partition functions, and post_compile
    # captures the partitions instead of the whole graph.
    cudagraphs_per_partition: bool = False

    def __post_init__(self) -> None:
        if self.cudagraphs_per_partition and not self.uses_graph_partition:
            raise ValueError("cudagraphs_per_partition=True requires partitioning")

    @property
    def uses_graph_partition(self) -> bool:
        """Whether codegen emits partition functions and a Runner."""
        return self.mode is not GraphPartitionMode.NONE

    @staticmethod
    def no_partition() -> GraphPartitionPlan:
        """One callable whatever config.graph_partition says: subgraph bodies
        and benchmark-only lowerings."""
        return GraphPartitionPlan()

    @staticmethod
    def from_config() -> GraphPartitionPlan:
        """The plan config.graph_partition and config.triton.cudagraphs imply."""
        if not config.graph_partition:
            return GraphPartitionPlan.no_partition()
        return GraphPartitionPlan(
            GraphPartitionMode.FROM_CONFIG,
            cudagraphs_per_partition=config.triton.cudagraphs
            or _unstable_customized_partition_wrapper.wrapper is not None,
        )


def fp8_bench(fn: Callable[[], Any], warmup: int = 25, rep: int = 100) -> float:
    """
    Returns benchmark results by examining torch profiler events.
    This could be more accurate as it doesn't count CPU side overhead.
    However, this also requires manually excluding irrelevant event, e.g.
    vectorized_elementwise_kernel which is used to fill L2 cache,
    various CUDA events, etc, so could also be fragile.
    """

    fn()
    torch.cuda.synchronize()
    cache = torch.empty(int(256e6 // 4), dtype=torch.float16, device="cuda")

    # Estimate the runtime of the function
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    for _ in range(5):
        cache.zero_()
        fn()
    end_event.record()
    torch.cuda.synchronize()
    estimate_ms = start_event.elapsed_time(end_event) / 5

    # compute number of warmup and repeat
    n_warmup = max(1, int(warmup / estimate_ms))
    n_repeat = max(1, int(rep / estimate_ms))

    # Warm-up
    for _ in range(n_warmup):
        fn()

    start_event = [torch.cuda.Event(enable_timing=True) for _ in range(n_repeat)]
    end_event = [torch.cuda.Event(enable_timing=True) for _ in range(n_repeat)]
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as p:
        torch.cuda.synchronize()
        for i in range(n_repeat):
            cache.zero_()
            start_event[i].record()
            with torch.cuda.nvtx.range("RunCudaModule"):
                fn()
            end_event[i].record()
        torch.cuda.synchronize()
        times = torch.tensor(
            [s.elapsed_time(e) for s, e in zip(start_event, end_event)]
        )

    res = torch.mean(times).item()
    log.debug("raw events")
    log.debug(p.key_averages().table(sort_by="self_device_time_total", row_limit=-1))
    filtered_events = EventList(
        [
            event
            for event in p.events()
            if (
                event.device_type == DeviceType.CUDA
                and re.match(r"fused_abs_max_\d", event.name) is not None
            )
        ]
    )
    if filtered_events:
        res -= (
            statistics.mean(event.device_time_total for event in filtered_events)
            / 1000.0
        )

    log.debug("profiling results: %s ms", res)
    return res


def do_bench_using_profiling(
    fn: Callable[[], Any],
    warmup: int = 25,
    rep: int = 100,
    is_vetted_benchmarking: bool = False,
) -> float:
    # We did't use decorator may_distort_benchmarking_result directly since that
    # requires us to import torch._inductor.runtime.benchmarking into global scope.
    # Importing torch._inductor.runtime.benchmarking will cause cuda initialization
    # (because of calling torch.cuda.available in global scope)
    # which cause failure in vllm when it create child processes. Check log:
    #   https://gist.github.com/shunting314/c194e147bf981e58df095c14874dd65a
    #
    # Another way to solve the issue is to just move do_bench_using_profiling
    # to torch._inductor.runtime.benchmarking and change all the call site.
    # But that's not trivial due to so many call sites in and out of pytorch.

    from torch._inductor.runtime.benchmarking import (
        _triton_benchmarking_context,
        gpu_benchmark_lock,
        may_distort_benchmarking_result,
    )

    locked_bench = gpu_benchmark_lock(_do_bench_using_profiling)
    with _triton_benchmarking_context()():
        return may_distort_benchmarking_result(locked_bench)(
            fn, warmup, rep, is_vetted_benchmarking
        )


def _get_do_bench_profile_result(
    kineto_events: Iterable[Any],
    profiler_events: Iterable[Any],
    n_repeat: int,
    expected_device_type: DeviceType,
) -> float:
    benchmark_event_ids: OrderedSet[int] = OrderedSet()

    def collect_cpu_event_ids(event: Any) -> None:
        if event.device_type != DeviceType.CPU:
            return

        benchmark_event_ids.add(event.id)
        for child in event.cpu_children:
            collect_cpu_event_ids(child)

    benchmark_events = [
        event
        for event in profiler_events
        if event.name == _DO_BENCH_PROFILE_EVENT_NAME
        and event.device_type == DeviceType.CPU
    ]
    if len(benchmark_events) != n_repeat:
        raise RuntimeError(
            f"Expected {n_repeat} {_DO_BENCH_PROFILE_EVENT_NAME} profiling events. "
            f"Found {len(benchmark_events)} events."
        )

    for event in benchmark_events:
        collect_cpu_event_ids(event)

    device_time_us = 0.0
    for event in kineto_events:
        linked_correlation_id = event.linked_correlation_id()
        correlation_id = event.correlation_id()
        activity_type = event.activity_type()
        if (
            event.device_type() == expected_device_type
            and activity_type != "gpu_user_annotation"
            and (
                linked_correlation_id in benchmark_event_ids
                or (
                    linked_correlation_id == 0 and correlation_id in benchmark_event_ids
                )
            )
            and event.name() != "Context Sync"
        ):
            device_time_us += (event.end_ns() - event.start_ns()) / 1000.0

    if device_time_us <= 0:
        raise RuntimeError(
            f"Failed to capture device events for {_DO_BENCH_PROFILE_EVENT_NAME}."
        )

    return device_time_us / 1000.0 / n_repeat


def _do_bench_using_profiling(
    fn: Callable[[], Any],
    warmup: int = 25,
    rep: int = 100,
    is_vetted_benchmarking: bool = False,
) -> float:
    """
    Returns benchmark results by examining torch profiler events.
    This could be more accurate as it doesn't count CPU side overhead.
    The benchmarked function is wrapped in a profiler record_function so
    cache-clearing kernels can be excluded without relying on raw CUDA event
    grouping or kernel names.
    """

    if not is_vetted_benchmarking:
        from torch._inductor.runtime.benchmarking import may_ban_benchmarking

        may_ban_benchmarking()

    device_type = get_gpu_type()
    device_type_upper = device_type.upper()
    device_interface = get_interface_for_device(device_type)
    fn()
    device_interface.synchronize()
    cache = torch.empty(int(256e6 // 4), dtype=torch.int, device=device_type)

    # Estimate the runtime of the function
    start_event = device_interface.Event(enable_timing=True)
    end_event = device_interface.Event(enable_timing=True)
    start_event.record()
    for _ in range(5):
        cache.zero_()
        fn()
    end_event.record()
    device_interface.synchronize()
    estimate_ms = start_event.elapsed_time(end_event) / 5

    # compute number of warmup and repeat
    n_warmup = max(1, int(warmup / estimate_ms))
    n_repeat = max(1, int(rep / estimate_ms))

    # Warm-up
    for _ in range(n_warmup):
        fn()

    device_interface.synchronize()
    profile_activity = getattr(torch.profiler.ProfilerActivity, device_type_upper)
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            profile_activity,
        ]
    ) as p:
        # Benchmark
        for _ in range(n_repeat):
            # we clear the L2 cache before each run
            cache.zero_()
            # record time of `fn`
            with torch.profiler.record_function(_DO_BENCH_PROFILE_EVENT_NAME):
                fn()
        # Record clocks
        device_interface.synchronize()

    log.debug("raw events")
    if log.isEnabledFor(logging.DEBUG):
        log.debug(
            p.key_averages().table(sort_by="self_device_time_total", row_limit=-1)
        )

    result = _get_do_bench_profile_result(
        p.profiler.kineto_results.events(),
        p.events(),
        n_repeat,
        getattr(DeviceType, device_type_upper),
    )

    log.debug("profiling time breakdown")
    log.debug("profiling results: %s ms", result)
    return result


@functools.cache
def has_torchvision_roi_align() -> bool:
    try:
        from torchvision.ops import roi_align

        torch._C._dispatch_has_kernel_for_dispatch_key("torchvision::nms", "Meta")
        return roi_align is not None and hasattr(
            getattr(torch.ops, "torchvision", None), "roi_align"
        )
    except ImportError:
        return False
    except RuntimeError as e:
        if "torchvision::nms does not exist" not in str(e):
            raise AssertionError(f"Unexpected RuntimeError: {e}") from e
        return False


def decode_device(device: torch.device | None | str) -> torch.device:
    if device is None:
        return torch.tensor(0.0).device  # default device
    if isinstance(device, str):
        device = torch.device(device)
    if device.type not in ("cpu", "meta") and device.index is None:
        device_interface = get_interface_for_device(device.type)
        return torch.device(device.type, index=device_interface.Worker.current_device())
    return device


def round_scalar_to_dtype(value: NumberType, dtype: torch.dtype) -> NumberType:
    """Convert a known Python scalar to a dtype, independently of the default device."""
    # When FakeTensorMode avoids device initialization, moving a CPU literal
    # to an accelerator can drop its value and leave item() with an unbacked
    # symbol. See NOTE: [torch.tensor, lift_fresh, and device movement].
    return torch.tensor(value, dtype=dtype, device="cpu").item()


def sympy_product(it: Iterable[sympy.Expr]) -> sympy.Expr:
    return functools.reduce(operator.mul, it, sympy.S.One)


def sympy_dot(seq1: Sequence[sympy.Expr], seq2: Sequence[sympy.Expr]) -> sympy.Expr:
    if not len(seq1) == len(seq2):
        raise AssertionError(
            f"Length mismatch: len(seq1)={len(seq1)}, len(seq2)={len(seq2)}"
        )
    return sympy.expand(sum(a * b for a, b in zip(seq1, seq2)))


def flatten_index(
    indices: Sequence[sympy.Expr],
    sizes: Sequence[sympy.Expr],
) -> sympy.Expr:
    """Row-major flatten: per-dimension indices -> flat index."""
    if len(indices) != len(sizes):
        raise AssertionError(
            f"indices and sizes must have equal length, got "
            f"{len(indices)} and {len(sizes)}"
        )
    flat = sympy.S.Zero
    for index, size in zip(indices, sizes):
        flat = flat * size + index
    return flat


def decompose_index(
    index: sympy.Expr,
    sizes: Sequence[sympy.Expr],
) -> list[sympy.Expr]:
    """Row-major decomposition: flat index -> per-dimension indices."""
    return [
        ModularIndexing(index, sympy_product(sizes[i + 1 :]), size)
        for i, size in enumerate(sizes)
    ]


def unique(it: Iterable[_T]) -> ValuesView[_T]:
    return {id(x): x for x in it}.values()


def ceildiv(number: int | sympy.Expr, denom: int | sympy.Expr) -> int | sympy.Expr:
    if isinstance(number, sympy.Expr) or isinstance(denom, sympy.Expr):
        return CeilDiv(sympy.sympify(number), sympy.sympify(denom))
    # TODO: There is a bug in a call to this function, to repro:
    # python benchmarks/dynamo/huggingface.py --inductor -d cuda --accuracy
    # --amp --only YituTechConvBert --dynamic-shapes
    if not (isinstance(number, int) and isinstance(denom, int)):
        raise AssertionError(f"{number}: {type(number)}, {denom}: {type(denom)}")
    return runtime_ceildiv(number, denom)


def _type_of(key: torch.dtype | None) -> str:
    # Use the function here to get rid of dependencies on the Triton during the codegen.
    # Refer to Triton implementation here:
    # https://github.com/triton-lang/triton/blob/98b5945d2aef679e00ebca8e07c35c3658ec76de/python/triton/runtime/jit.py#L238
    # `None` is nullptr.  Implicitly convert to *i8.
    if key is None:
        return "*i8"
    dtype_str = str(key).split(".")[-1]
    tys = {
        "bool": "i1",
        "float8e4nv": "fp8e4nv",
        "float8e5": "fp8e5",
        "float8e4b15": "fp8e4b15",
        "float8e4b15x4": "fp8e4b15x4",
        "float8_e4m3fn": "fp8e4nv",
        "float8_e5m2": "fp8e5",
        "float8_e4m3fnuz": "fp8e4b8",
        "float8_e5m2fnuz": "fp8e5b16",
        # TODO: remove when support is added in triton
        # https://github.com/triton-lang/triton/issues/6054
        "float8_e8m0fnu": "u8",
        "float8_e5m3fnu": "u8",
        "float4_e2m1fn_x2": "u8",
        "float16": "fp16",
        "bfloat16": "bf16",
        "float32": "fp32",
        "float64": "fp64",
        "int8": "i8",
        "int16": "i16",
        "int32": "i32",
        "int64": "i64",
        "uint8": "u8",
        "uint16": "u16",
        "uint32": "u32",
        "uint64": "u64",
    }
    # reinterpret can create triton type
    tys.update({v: v for v in list(tys.values())})
    return key if isinstance(key, str) else f"*{tys[dtype_str]}"


def convert_shape_to_inductor(
    lst: Iterable[int | torch.SymInt],
) -> list[sympy.Expr]:
    """
    Gets the shape and stride of a tensor. For non-symbolic tensors, this is
    trivial. But for symbolic tensors, we need to map from SymIntNode into
    sympy.Expr.
    """
    return [sympy.sympify(i) for i in lst]


def convert_symint_to_expr(val: int | torch.SymInt) -> int | sympy.Expr:
    """
    Convert SymInt to sympy.Expr, leave int as is.

    Unlike sympy.sympify() which converts int to sympy.Integer,
    this function preserves int as int and only converts SymInt to Expr.
    """
    if isinstance(val, torch.SymInt):
        return val.node.expr
    return val


def convert_to_symint(i: int | sympy.Expr) -> int | torch.SymInt:
    """
    Like convert_shape_to_symint, but operates on a single expression.
    """
    from .virtualized import V

    return (
        i
        if isinstance(i, int)
        else (
            int(i)
            if isinstance(i, sympy.Integer)
            else V.graph.sizevars.shape_env.create_symintnode(i, hint=None)
        )
    )


def convert_shape_to_symint(
    lst: Iterable[int | sympy.Expr],
) -> list[int | torch.SymInt]:
    """
    Takes a list of shapes from Inductor and converts them into symints (or just
    ints if all shapes are static).
    """
    return [convert_to_symint(i) for i in lst]


def is_view(op: torch._ops.OpOverload) -> bool:
    """
    Does this op overload have aliasing
    """
    return any(a.alias_info is not None for a in op._schema.arguments)


def is_pointwise_use(
    use: Node,
    is_pointwise_fn: Callable[[torch._ops.OpOverload], bool] = lambda _: False,
) -> bool:
    """
    Do all uses of this op have torch.Tag.pointwise or return True for optional `is_pointwise_fn`

    Uses in views ops will follow the views uses
    """

    if use.op != "call_function":
        return False
    if not (
        isinstance(use.target, torch._ops.OpOverload) or use.target is operator.getitem
    ):
        return False

    target = cast(torch._ops.OpOverload, use.target)
    if target is operator.getitem or is_view(target):
        return all(is_pointwise_use(u, is_pointwise_fn) for u in use.users)

    return torch.Tag.pointwise in target.tags or is_pointwise_fn(target)


def gen_gm_and_inputs(
    target: Any, args: list[Any], kwargs: dict[str, Any]
) -> tuple[GraphModule, list[torch.Tensor]]:
    g = torch.fx.Graph()
    graph_args: list[torch.Tensor] = []

    def add_tensor_arg(arg: torch.Tensor) -> Node:
        graph_args.append(arg)
        return g.placeholder(f"arg{len(graph_args)}")

    node = g.call_function(
        target, *tree_map_only(torch.Tensor, add_tensor_arg, (args, kwargs))
    )
    if (
        len(target._schema.returns) == 1
        and str(target._schema.returns[0].type) == "Tensor"
    ):
        node = (node,)  # type: ignore[assignment]
    g.output(node)

    gm = torch.fx.GraphModule({}, g)
    return gm, graph_args


def synchronize(device: str = "cuda") -> None:
    if device == "cpu":
        return
    device_interface = get_interface_for_device(device)
    if device_interface.is_available():
        device_interface.synchronize()


def timed(
    model: Callable[..., Any],
    example_inputs: Sequence[Any],
    times: int = 1,
    device: str = "cuda",
) -> float:
    synchronize(device)
    torch.manual_seed(1337)
    t0 = time.perf_counter()
    for _ in range(times):
        result = model(*example_inputs)
        synchronize(device)
    t1 = time.perf_counter()
    # GC the result after timing
    if result is None:  # type: ignore[possibly-undefined]
        raise AssertionError("Expected result to be not None after timed execution")
    return t1 - t0


def print_performance(
    model: Callable[..., Any],
    example_inputs: Sequence[Any] = (),
    times: int = 10,
    repeat: int = 10,
    baseline: float = 1.0,
    device: str = "cuda",
) -> float:
    timings = torch.tensor(
        [timed(model, example_inputs, times, device) for _ in range(repeat)]
    )
    took = torch.median(timings) / times
    print(f"{took / baseline:.6f}")
    return took.item()


def precompute_method(obj: object, method: str) -> None:
    """Replace obj.method() with a new method that returns a precomputed constant."""
    result = getattr(obj, method)()
    setattr(obj, method, lambda: result)


def precompute_methods(obj: object, methods: list[str]) -> None:
    """Replace methods with new methods that returns a precomputed constants."""
    for method in methods:
        precompute_method(obj, method)


def cmp(a: int, b: int) -> int:
    return int(a > b) - int(a < b)


def pad_listlike(x: int | Sequence[int], size: int) -> Sequence[int]:
    if isinstance(x, int):
        return [x] * size
    if len(x) == 1:
        return type(x)([x[0]]) * size  # type: ignore[call-arg, operator, return-value]
    return x


# Used to ensure that iterating over a set is deterministic
def tuple_sorted(x: tuple[_T, ...]) -> list[_T]:
    if len(x) == 0:
        return []

    def sort_func(elem: _T) -> str:
        if isinstance(elem, str):
            return elem

        from .scheduler import BaseSchedulerNode

        if not isinstance(elem, BaseSchedulerNode):
            raise AssertionError(f"Expected BaseSchedulerNode, got {type(elem)}")
        return elem.get_name()

    return sorted(x, key=sort_func)


P = ParamSpec("P")
RV = TypeVar("RV", covariant=True)
FN_TYPE = Callable[Concatenate[Any, P], RV]


class CachedMethod(Protocol, Generic[P, RV]):
    @staticmethod
    def clear_cache(cache: Any) -> None: ...

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> RV: ...


# See https://github.com/python/mypy/issues/13222#issuecomment-1193073470 to understand the type signature
def cache_on_self(fn: Callable[Concatenate[Any, P], RV]) -> CachedMethod[P, RV]:
    name = fn.__name__
    key = f"__{name}_cache"

    # wrapper is likely on the hot path, compile a specialized version of it
    ctx = {"fn": fn}
    exec(
        f"""\
        def {name}_cache_on_self(self):
            try:
                return self.{key}
            except AttributeError:
                pass
            rv = fn(self)
            object.__setattr__(self, "{key}", rv)
            return rv
        """.lstrip(),
        ctx,
    )
    wrapper = functools.wraps(fn)(ctx[f"{name}_cache_on_self"])

    def clear_cache(self: Any) -> None:
        if hasattr(self, key):
            delattr(self, key)

    wrapper.clear_cache = clear_cache  # type: ignore[attr-defined]
    return wrapper  # type: ignore[return-value]


def cache_property_on_self(
    fn: Callable[Concatenate[Any, P], RV],
) -> CachedMethod[P, RV]:
    """
    Variant of cache_on_self for properties. The only difference is the type signature.
    """

    return cache_on_self(fn)


def cache_on_self_and_args(
    class_name: str,
) -> Callable[[FN_TYPE[P, RV]], FN_TYPE[P, RV]]:
    # include both class_name and fn_name in the key to support `super().fn(self, **args, **kwargs)` calls.

    def wrapper(
        fn: FN_TYPE[P, RV],
    ) -> FN_TYPE[P, RV]:
        key = f"__{class_name}_{fn.__name__}_cache"

        # wrapper is likely on the hot path, compile a specialized version of it
        ctx = {"fn": fn}
        exec(
            f"""\
            def inner(self: Any, *args: P.args, **kwargs: P.kwargs) -> RV:
                args_kwargs = (args, tuple(sorted(kwargs.items())))

                if not hasattr(self, "{key}"):
                    object.__setattr__(self, "{key}", {{}})

                cache = self.{key}

                try:
                    return cache[args_kwargs]
                except KeyError:
                    pass

                rv = fn(self, *args, **kwargs)

                cache[args_kwargs] = rv
                return rv
            """.lstrip(),
            ctx,
        )
        inner = functools.wraps(fn)(ctx["inner"])

        def clear_cache(self: Any) -> None:
            if hasattr(self, key):
                delattr(self, key)

        inner.clear_cache = clear_cache  # type: ignore[attr-defined]
        return inner

    return wrapper


def aggregate_origins(
    node_schedule: Sequence[BaseSchedulerNode] | ExternKernel,
) -> OrderedSet[Node]:
    from . import ir

    if isinstance(node_schedule, list):
        return functools.reduce(
            operator.or_,
            [
                # pyrefly: ignore [missing-attribute]
                node.node.origins
                for node in node_schedule
                if hasattr(node, "node") and node.node
            ],
            OrderedSet(),
        )
    elif isinstance(node_schedule, ir.ExternKernel):
        return node_schedule.origins
    else:
        return OrderedSet()


def get_fused_kernel_name(
    node_schedule: Sequence[BaseSchedulerNode],
    descriptive_names: Literal[True, "torch", "original_aten", "inductor_node"],
) -> str:
    all_origins = aggregate_origins(node_schedule)
    if descriptive_names == "original_aten":

        def get_origin_meta_str(origin):
            original_aten = origin.meta["original_aten"]
            key = ""
            if isinstance(original_aten, torch._ops.OpOverload):
                key = original_aten._overloadpacket.__name__
            elif isinstance(original_aten, torch._ops.HigherOrderOperator):
                key = str(original_aten.name())
            return key

        # Bases the kernel name off of the top-level aten operator (i.e. pre-decompositions)
        sources = [
            get_origin_meta_str(origin)
            for origin in all_origins
            if origin.op == "call_function"
            and "original_aten" in origin.meta
            and origin.meta["original_aten"] is not None
        ]
        sources = sorted(OrderedSet(sources))
    elif descriptive_names == "torch":
        # Bases the kernel name off of the top-level "torch" operator (i.e. post-dynamo graph)
        sources = []
        for origin in all_origins:
            if origin.op == "call_function":
                source_fn = None
                suffix = ""
                if "source_fn_stack" in origin.meta:
                    source_fn = origin.meta["source_fn_stack"][-1]
                elif "fwd_source_fn_stack" in origin.meta:
                    # backward nodes have "fwd_source_fn_stack" instead
                    source_fn = origin.meta["fwd_source_fn_stack"][-1]
                    suffix = "backward"
                if not source_fn:
                    continue
                if isinstance(source_fn[1], str):
                    sources.append(source_fn[1] + suffix)
                else:
                    sources.append(source_fn[1].__name__ + suffix)

        sources = sorted(OrderedSet(sources))
    elif descriptive_names == "inductor_node":
        sources = [
            origin.name for origin in all_origins if origin.op == "call_function"
        ]
    else:
        raise NotImplementedError
    name = "_".join(["fused"] + sources)
    # On Windows the default MAX_PATH (260) limit means a long descriptive
    # kernel name can push the Triton cache path past the limit, making the
    # generated .ttir unopenable. Cap the name and append a hash to keep it
    # both short and unique.
    if is_windows() and len(name) > 50:
        h = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
        name = f"{name[:41].rstrip('_')}_{h}"
    return name


def get_kernel_metadata(
    node_schedule: Sequence[BaseSchedulerNode] | ExternKernel,
    wrapper: PythonWrapperCodegen,
) -> tuple[str, str]:
    """
    Retrieves metadata information for a kernel.
    Args:
        node_schedule (Union[Sequence[BaseSchedulerNode], ExternKernel]):
            Either a sequence of BaseSchedulerNode objects or an ExternKernel instance.
        wrapper (PythonWrapperCodegen):
            An instance of PythonWrapperCodegen, used to define the code comment format.
    Returns:
        tuple[str, str]:
            A tuple containing two strings:
                - The first string represents the kernel's metadata.
                - The second string represent the kernel's detailed metadata.
    """

    all_origins = aggregate_origins(node_schedule)
    inductor_nodes = [origin for origin in all_origins if origin.op == "call_function"]

    from_node_dict = collections.defaultdict(list)
    original_aten_dict = collections.defaultdict(list)

    # Attempt to sort `inductor_nodes` topologically. Note that the case
    # where `inductor_nodes` contains nodes from multiple graph instances
    # is not supported. An example of this is conditional statements.
    single_graph = None
    if inductor_nodes:
        unique_graphs = OrderedSet(n.graph for n in inductor_nodes)
        if len(unique_graphs) == 1:
            single_graph = inductor_nodes[0].graph
            # create a map of idx -> node and cache it
            if not hasattr(single_graph, "_inductor_kernel_metadata_node_to_idx_map"):
                node_to_idx_map = {n: idx for idx, n in enumerate(single_graph.nodes)}
                single_graph._inductor_kernel_metadata_node_to_idx_map = node_to_idx_map  # type: ignore[attr-defined]
            inductor_nodes.sort(
                key=lambda n: single_graph._inductor_kernel_metadata_node_to_idx_map[n]  # type: ignore[attr-defined]
            )

    for node in inductor_nodes:
        if "original_aten" in node.meta and node.meta["original_aten"] is not None:
            original_aten = node.meta["original_aten"]
            key = None
            if isinstance(original_aten, torch._ops.OpOverload):
                key = str(original_aten._overloadpacket)
            elif isinstance(original_aten, torch._ops.HigherOrderOperator):
                key = str(original_aten.name())
            if key:
                original_aten_dict[key].append(node.name)
        if "from_node" in node.meta:
            key = node.meta["from_node"][0].name
            from_node_dict[key].append(node.name)
        elif node.meta.get("partitioner_tag") == "is_backward":
            # backward nodes currently don't have a "from node"
            from_node_dict[node.name].append(node.name)
    sort_str = "Topologically Sorted" if single_graph is not None else "Unsorted"
    metadata = (
        f"{wrapper.comment} {sort_str} Source Nodes: [{', '.join(from_node_dict.keys())}], "
        f"Original ATen: [{', '.join(original_aten_dict.keys())}]"
    )

    # trace back to original node here
    detailed_metadata = [f"{wrapper.comment} Source node to ATen node mapping:"]
    for original_node, nodes in sorted(from_node_dict.items()):
        detailed_metadata.append(
            f"{wrapper.comment}   {original_node} => {', '.join(sorted(nodes))}"
        )

    # print the aot_autograd graph fragment
    if single_graph is not None:
        from . import ir

        detailed_metadata.append(f"{wrapper.comment} Graph fragment:")
        all_reads: OrderedSet[str] = OrderedSet()
        all_writes: list[str] = []
        if not isinstance(node_schedule, ir.ExternKernel):
            from .virtualized import V

            def get_buffer_info(
                buffer: ir.TensorBox | ir.Buffer | ir.TorchBindObject, rw_name: str
            ) -> tuple[str, ir.Layout | None]:
                if isinstance(buffer, ir.TensorBox) and isinstance(
                    buffer.data, ir.StorageBox
                ):
                    origin_node = buffer.data.data.origin_node
                else:
                    origin_node = buffer.origin_node
                if origin_node is None:
                    # use the read/write name if no origin node is found
                    name = rw_name
                else:
                    name = origin_node.name
                try:
                    layout = buffer.get_layout()
                except NotImplementedError:
                    layout = None
                return name, layout

            def stringify_shape(shape: Iterable[int]) -> str:
                return f"[{', '.join([str(x) for x in shape])}]"

            def stringfy_layout(layout: ir.Layout | None) -> str:
                if layout is None:
                    return ""
                shape_annotation = f"{stringify_shape(layout.size)}"
                stride_annotation = f"{stringify_shape(layout.stride_hint())}"
                # Under compile-on-one-rank, render the bare device type so this kernel
                # provenance comment is byte-identical across ranks.
                from torch.fx.experimental.proxy_tensor import _coor_enabled

                device = layout.device
                device_annotation = (
                    device.type
                    if (_coor_enabled() and device is not None)
                    else f"{device}"
                )

                return (
                    f'"{dtype_abbrs[layout.dtype]}{shape_annotation}'
                    f'{stride_annotation}{device_annotation}"'
                )

            for n in node_schedule:
                if not hasattr(n, "read_writes") or n.read_writes is None:
                    continue
                if hasattr(n.read_writes, "reads") and n.read_writes.reads is not None:
                    for r in n.read_writes.reads:
                        # Remove the duplicated inputs
                        if r.name in all_reads:
                            continue
                        all_reads.add(r.name)
                        buffer = V.graph.try_get_buffer(r.name)
                        if buffer is None:
                            continue
                        input_name, layout = get_buffer_info(buffer, r.name)
                        detailed_metadata.append(
                            f"{wrapper.comment}   %{input_name} : Tensor "
                            f"{stringfy_layout(layout)} = PlaceHolder[target={input_name}]"
                        )

                if (
                    hasattr(n.read_writes, "writes")
                    and n.read_writes.writes is not None
                ):
                    for w in n.read_writes.writes:
                        buffer = V.graph.try_get_buffer(w.name)
                        if buffer is None:
                            continue
                        output_name, _ = get_buffer_info(buffer, w.name)

                        all_writes.append("%" + output_name)

        # Every kernel's comment re-formats its origin nodes, and the same node
        # is an origin of many kernels, so on a large graph this is the same
        # handful of strings rebuilt over and over: 258k format_node calls for
        # 1266 kernels on one model. The graph is already built by the time we
        # are emitting code, so a node's formatting cannot change; cache it on
        # the graph, as the topological index map above already does.
        line_cache = single_graph.__dict__.setdefault(
            "_inductor_kernel_metadata_node_lines", {}
        )
        for node in inductor_nodes:
            lines = line_cache.get(node)
            if lines is None:
                # Asm strings can contain newlines, which propagate into
                # format_node() output.  Split so every line gets the comment
                # prefix; otherwise bare newlines break the wrapper.
                lines = str(node.format_node(include_tensor_metadata=True)).splitlines()
                line_cache[node] = lines
            detailed_metadata.extend(f"{wrapper.comment}   {line}" for line in lines)

        detailed_metadata.append(f"{wrapper.comment}   return {','.join(all_writes)}")

    return metadata, "\n".join(detailed_metadata)


def dominated_nodes(
    initial_queue: Iterable[torch.fx.Node],
    skip_filter: Callable[[Any], bool] | None = None,
) -> OrderedSet[torch.fx.Node]:
    """Returns the set of nodes whose values depend on those within initial_queue"""
    initial_queue = list(initial_queue)
    dominated_set = OrderedSet(initial_queue)

    while initial_queue:
        node = initial_queue.pop()
        for user in node.users:
            if skip_filter and skip_filter(user):
                continue
            if user not in dominated_set:
                dominated_set.add(user)
                initial_queue.append(user)

    return dominated_set


def gather_origins(
    args: Sequence[IRNode], kwargs: dict[str, IRNode]
) -> OrderedSet[torch.fx.Node]:
    from . import ir

    def is_unrealized_node(n: IRNode) -> bool:
        if isinstance(n, ir.TensorBox):
            return is_unrealized_node(n.data)
        if isinstance(n, ir.StorageBox):
            return is_unrealized_node(n.data)
        return isinstance(n, ir.IRNode) and not isinstance(
            n,
            (
                ir.ComputedBuffer,
                ir.InputsKernel,
                ir.InputBuffer,
                ir.TemplateBuffer,
            ),
        )

    # kwargs and args may include a container of node, for example torch.cat([t1, t2])
    # flatten them before search the unrealized nodes
    kwargs_flatten, _ = tree_flatten(kwargs)
    kwargs_origins = [val.origins for val in kwargs_flatten if is_unrealized_node(val)]
    args_flatten, _ = tree_flatten(args)
    args_origins = [val.origins for val in args_flatten if is_unrealized_node(val)]
    return OrderedSet(itertools.chain(*args_origins, *kwargs_origins))


def sympy_str(expr: sympy.Expr) -> str:
    """
    Normal sympy str is very slow, this is a lot faster.  The result are
    somewhat worse, as it doesn't do as much simplification.  So don't
    use this for final codegen.
    """

    def is_neg_lead(expr: sympy.Expr) -> bool:
        return (
            isinstance(expr, sympy.Mul) and len(expr.args) == 2 and expr.args[0] == -1
        )

    def sympy_str_add(expr: sympy.Expr) -> str:
        if isinstance(expr, sympy.Add):
            # Special case 'a - b'. Note that 'a - b - c' will still appear as
            # 'a + -1 * b + -1 * c'.
            if len(expr.args) == 2 and is_neg_lead(expr.args[1]):
                return f"{sympy_str_mul(expr.args[0])} - {sympy_str_mul(expr.args[1].args[1])}"
            else:
                return " + ".join(map(sympy_str_mul, expr.args))
        else:
            return sympy_str_mul(expr)

    def sympy_str_mul(expr: sympy.Expr) -> str:
        if isinstance(expr, sympy.Mul):
            if is_neg_lead(expr):
                # Special case '-a'. Note that 'a * -b' will still appear as
                # '-1 * a * b'.
                return f"-{sympy_str_atom(expr.args[1])}"
            else:
                return " * ".join(map(sympy_str_atom, expr.args))
        else:
            return sympy_str_atom(expr)

    def sympy_str_atom(expr: sympy.Expr) -> str:
        if isinstance(expr, sympy.Symbol):
            return expr.name
        elif isinstance(expr, (sympy.Add, sympy.Mul)):
            return f"({sympy_str_add(expr)})"
        elif isinstance(expr, (ModularIndexing, CleanDiv, FloorDiv, Identity)):
            return f"{expr.func.__name__}({', '.join(map(sympy_str, expr.args))})"
        else:
            return str(expr)

    return sympy_str_add(expr)


def get_bounds_index_expr(index: sympy.Expr) -> ValueRanges[Any]:
    from .virtualized import V

    # If this expression does not come from an FX node, we compute its bounds
    if (
        config.compute_all_bounds
        and (fx_node := getattr(V.interpreter, "current_node", None))
        and fx_node.target != "index_expr"
    ):
        return bound_sympy(index)
    else:
        return ValueRanges.unknown()


def prefix_is_reduction(prefix: str) -> bool:
    return is_reduction_prefix(get_axis_prefix(prefix) or "")


def prefix_is_pointwise(prefix: str) -> bool:
    axis = get_axis_prefix(prefix)
    return axis in ("x", "y") or is_z_prefix(axis or "")


def sympy_index_symbol_with_prefix(prefix: SymT, idx: int) -> sympy.Symbol:
    """
    Used to generate an integer-nonnegative symbol.
    """
    # This should never be used for creating shape/stride symbols, as those
    # should all be allocated before Inductor.
    if prefix == SymT.SIZE:
        raise AssertionError(f"prefix must not be SymT.SIZE, got {prefix}")
    # NOTE: shape symbols are positive (> 0), but index variables are only
    # non-negative (>= 0).
    return make_symbol(prefix, idx, integer=True, nonnegative=True)


def generate_assert(check: bool) -> bool:
    return (check or config.debug_index_asserts) and config.assert_indirect_indexing


def sympy_index_symbol(name: str) -> sympy.Symbol:
    """
    Used to generate an integer-nonnegative symbol.
    """
    # This should never be used for creating shape/stride symbols, as those
    # should all be allocated before Inductor.
    if name[0] == "s":
        raise AssertionError(f"Symbol name must not start with 's', got {name!r}")
    # NOTE: shape symbols are positive (> 0), but index variables are only
    # non-negative (>= 0).
    return sympy.Symbol(name, integer=True, nonnegative=True)


def sympy_subs(expr: sympy.Expr, replacements: dict[sympy.Expr, Any]) -> sympy.Expr:
    """
    When the passed replacement symbol v is a string, it is converted to a symbol with name v that
    have the same replaced expression integer and nonnegative properties.
    """
    return _sympy_subs(expr, replacements)


_SIZE_SYMBOL_TYPES = (SymT.SIZE, SymT.PRECOMPUTED_SIZE, SymT.UNBACKED_INT)


def is_affine_indexing(index: sympy.Expr) -> bool:
    """
    True if index is affine in the loop and indirect variables: coefficients
    may involve size symbols, but there is no ModularIndexing, FloorDiv, Min,
    Max, Abs or Where of a loop variable and no product of loop variables.
    """
    # not simultaneous, which would leave the inner one of nested wrappers
    index = index.replace(Identity, lambda x: x, simultaneous=False)
    loop_vars = [
        sym for sym in index.free_symbols if not symbol_is_type(sym, _SIZE_SYMBOL_TYPES)
    ]
    if not loop_vars:
        return True
    try:
        return sympy.Poly(index, *loop_vars).total_degree() <= 1
    except BasePolynomialError:
        return False


# The view kinds differ in what avoiding them costs: nothing for view_linear,
# a copy for view_copy, a kernel and a pass of its own for view_pass, and an
# intermediate that a kernel upstream stores or several users share for view.
ModularIndexingUse = Literal[
    "view",  # dim-merging view of unrealized compute whose inlined loads need it
    "view_pass",  # the same, where realizing the compute adds a pass over it
    "view_linear",  # dim-merging view whose inlined loads are affine anyway
    "view_copy",  # dim-merging view of a realized buffer or a load/cast of one
    "reduction",  # flat split of a multi-dim reduction whose loads need it
    # flat split over dims that are row-major contiguous, or of a reduction
    # over the same ranges and a common buffer as an earlier one that kept it
    "reduction_linear",
    "repeat",
    "roll",
    "slice_scatter",  # strided slice_scatter
    "index",  # %, //, abs, clamp of an index tensor folded into the address
    "reindex",  # loop reindexing and index inversion during fusion
]


def is_symbolic(a: object) -> TypeGuard[torch.SymInt | torch.Tensor]:
    return isinstance(a, torch.SymInt) or (
        isinstance(a, torch.Tensor) and a._has_symbolic_sizes_strides
    )


def any_is_symbolic(*args: object) -> bool:
    return any(is_symbolic(a) for a in args)


# Ops that are fundamentally incompatible with CUDA graph capture
# (e.g., CPU synchronization, dynamic memory allocation, etc.)
FORBIDDEN_CUDAGRAPH_OPS = frozenset(
    [
        "aten._fused_moving_avg_obs_fq_helper.default",
        "aten._fused_moving_avg_obs_fq_helper_functional.default",
        "fbgemm.dense_to_jagged.default",
        "fbgemm.jagged_to_padded_dense.default",
        "run_and_save_rng_state",
        "run_with_rng_state",
        "aten._local_scalar_dense",
        # cuSOLVER-backed linalg.eigh is not CUDA graph capturable.
        "aten._linalg_eigh.default",
        # not decomposed on Halide/Pallas; the eager fallback syncs.
        "aten.masked_scatter_backward.default",
        # Technically, it's not necessary to ban this, because an
        # assert_scalar with constant arguments can be validly run
        # with CUDA graphs, but the operator is also pointless with
        # constant arguments, so might as well ban
        "aten._assert_scalar",
    ]
    + (
        # rocm workaround: topk kernels fault under cudagraph trees
        # on the 2nd replay of a recorded graph.
        [
            "aten.topk.default",
        ]
        if torch.version.hip is not None
        else []
    )
)


def get_first_incompatible_cudagraph_node(
    gm: torch.fx.GraphModule,
) -> torch.fx.Node | None:
    from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols

    for node in gm.graph.nodes:
        if is_cudagraph_unsafe_fx_node(node):
            return node

        if (val := node.meta.get("val")) is not None and free_unbacked_symbols(val):
            return node

    return None


def output_node(gm: torch.fx.GraphModule) -> Node:
    """Get the output node from an FX graph"""
    last_node = next(iter(reversed(gm.graph.nodes)))
    if last_node.op != "output":
        raise AssertionError(
            f"Expected last node op to be 'output', got {last_node.op!r}"
        )
    return last_node


def get_all_devices(gm: torch.fx.GraphModule) -> OrderedSet[torch.device]:
    placeholder_nodes = gm.graph.find_nodes(op="placeholder")
    input_devices: OrderedSet[torch.device] = OrderedSet(
        node.meta["val"].device
        for node in placeholder_nodes
        if isinstance(node.meta.get("val"), torch.Tensor)
    )

    out_arg = output_node(gm).args[0]  # type: ignore[union-attr]
    out_args = out_arg if isinstance(out_arg, tuple) else (out_arg,)
    out_devices: OrderedSet[torch.device] = OrderedSet(
        arg.meta["val"].device
        for arg in out_args
        if isinstance(arg, torch.fx.Node)
        and isinstance(arg.meta.get("val"), torch.Tensor)
    )
    return input_devices | out_devices


_registered_caches: list[Any] = []


def clear_on_fresh_cache(obj: Any) -> Any:
    """
    Use this decorator to register any caches that should be cache_clear'd
    with fresh_cache().
    """
    if not hasattr(obj, "cache_clear") or not callable(obj.cache_clear):
        raise AttributeError(f"{obj} does not have a cache_clear method")

    _registered_caches.append(obj)
    return obj


def clear_caches() -> None:
    """
    Clear all registered caches.
    """
    for obj in _registered_caches:
        obj.cache_clear()


@contextlib.contextmanager
def _set_env(key: str, value: str) -> Iterator[None]:
    """Thread-safe env var set/restore using atomic C-level lookups.

    We avoid mock.patch.dict(os.environ, ...) because it internally calls
    os.environ.copy(), which iterates all env var keys then fetches values in
    separate steps. That approach is not atomic and can race with background threads
    (e.g. Triton async compilation) modifying the environment, causing KeyError,
    so we use os.environ.get() for individual keys which is an atomic C-level lookup.
    """
    old = os.environ.get(key)
    try:
        os.environ[key] = value
        yield
    finally:
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


@contextlib.contextmanager
def fresh_cache(
    cache_entries: dict[str, Any] | None = None,
    dir: str | None = None,
    delete: bool = True,
) -> Iterator[None]:
    """
    Contextmanager that provides a clean tmp cachedir for pt2 caches.

    Optionally, pass a dict as 'cache_entries' to get a list of filenames and sizes
    generated with this cache instance.
    """
    clear_caches()

    from torch._inductor.cpp_builder import normalize_path_separator

    inductor_cache_dir = normalize_path_separator(tempfile.mkdtemp(dir=dir))
    try:
        with _set_env("TORCHINDUCTOR_CACHE_DIR", inductor_cache_dir):
            log.debug("Using inductor cache dir %s", inductor_cache_dir)
            triton_cache_dir = normalize_path_separator(
                os.path.join(inductor_cache_dir, "triton")
            )
            with _set_env("TRITON_CACHE_DIR", triton_cache_dir):
                yield
                if isinstance(cache_entries, dict):
                    if len(cache_entries) != 0:
                        raise AssertionError("expected empty cache_entries dict")
                    if os.path.exists(triton_cache_dir):
                        files = os.listdir(triton_cache_dir)
                        cache_entries.update(
                            {
                                f: os.path.getsize(os.path.join(triton_cache_dir, f))
                                for f in files
                                if ".lock" not in f
                            }
                        )
        if delete:
            shutil.rmtree(
                inductor_cache_dir,
                # Let's not fail if we can't clean up the temp dir. Also note that for
                # Windows, we can't delete the loaded modules because the module binaries
                # are open.
                ignore_errors=is_windows(),
                onerror=lambda func, path, exc_info: log.warning(
                    "Failed to remove temporary cache dir at %s",
                    inductor_cache_dir,
                    exc_info=exc_info,
                ),
            )
    except Exception:
        log.warning("on error, temporary cache dir kept at %s", inductor_cache_dir)
        raise
    finally:
        clear_caches()


# Deprecated functions -- only keeping them for BC reasons
clear_on_fresh_inductor_cache = clear_on_fresh_cache
clear_inductor_caches = clear_caches
fresh_inductor_cache = fresh_cache


def argsort(seq: Sequence[Any], *, reverse: bool = False) -> list[int]:
    getter = seq.__getitem__
    a_r = range(len(seq))
    # preserve original order for equal strides
    # e.g. if strides are [32, 8, 8, 1]
    # argsort -> [3, 2, 1, 0], rather than
    # [3, 1, 2, 0]
    # i.e. for equal strides in ascending order (reverse=False) an
    # inner dimension should come before an outer dimension, and vice versa
    # for descending
    sort_idx = list(sorted(a_r, key=getter, reverse=True))  # noqa: C413
    if not reverse:
        return list(reversed(sort_idx))
    return sort_idx


def argsort_sym(
    shape_env: ShapeEnv,
    seq: Sequence[int | torch.SymInt | sympy.Expr],
    *,
    reverse: bool = False,
) -> list[int]:
    """
    Return a symbolic sort order for optimization-only layout heuristics.

    Data-dependent comparisons can fall back to non-guarding optimization hints,
    so callers must not use this order to make correctness decisions.
    """

    def cmp(a: tuple[int, sympy.Expr], b: tuple[int, sympy.Expr]) -> int:
        a_idx, a_val = a
        b_idx, b_val = b

        def evaluate(
            expr: bool | torch.SymInt | sympy.Expr,
            fallback: Callable[[], bool],
        ) -> bool:
            if isinstance(expr, bool):
                return expr
            try:
                return shape_env.evaluate_expr(expr)
            except GuardOnDataDependentSymNode:
                return fallback()

        def hint_lt(lhs: sympy.Expr, rhs: sympy.Expr) -> bool:
            # Stride sorting is an optimization-only ordering decision.  Keep
            # semantic reasoning symbolic first, then fall back to explicit
            # optimization hints when unbacked comparisons are data-dependent.
            return shape_env.optimization_hint(lhs) < shape_env.optimization_hint(rhs)

        if evaluate(a_val < b_val, lambda: hint_lt(a_val, b_val)):
            return -1
        if evaluate(a_val > b_val, lambda: hint_lt(b_val, a_val)):
            return 1
        # If strides are the same, prefer the original order.
        # (this matches argsort's algorithm).
        # For strides = [2048, 2048, 16, 1], this is
        # [3, 2, 1, 0].
        if a_idx < b_idx:
            return 1
        if a_idx > b_idx:
            return -1
        return 0

    # Strategy: convert all symints to sympy.Expr, then use a custom comparator
    exprs = [
        (idx, s.node.expr if isinstance(s, torch.SymInt) else s)
        for idx, s in enumerate(seq)
    ]
    exprs = sorted(exprs, key=functools.cmp_to_key(cmp), reverse=reverse)
    result = [idx for idx, _ in exprs]
    return result


@functools.lru_cache(8)
def get_dtype_size(dtype: torch.dtype) -> int:
    # TODO: Investigate why uint64 tensor creation causes overflow error:
    # Workaround for RuntimeError in memory size calculation, but underlying cause unclear
    if dtype == torch.uint64:
        return 8
    return torch.empty((), dtype=dtype).element_size()


class DualIndentedBuffer(IndentedBuffer):
    """IndentedBuffer that simultaneously accumulates JIT and AOTI output.

    The base class (self._lines) holds JIT content. self.aot holds AOTI content.
    By default, writeline/splice write to both. Use _jit/_aot variants for
    mode-specific writes.
    """

    def __init__(self, initial_indent: int = 0) -> None:
        super().__init__(initial_indent)
        self.aot = IndentedBuffer(initial_indent)

    @property
    def jit(self) -> IndentedBuffer:
        """Read-only accessor for JIT buffer (for splicing into result).

        WARNING: Do NOT use jit for writing — writes would go to both buffers
        because self.writeline is overridden. Use writeline_jit/splice_jit instead.
        """
        return self  # type: ignore[return-value]

    def writeline(self, line):  # type: ignore[override]
        IndentedBuffer.writeline(self, line)
        self.aot.writeline(line)

    def writeline_jit(self, line) -> None:
        IndentedBuffer.writeline(self, line)

    def writeline_aot(self, line) -> None:
        self.aot.writeline(line)

    def writelines(self, lines):  # type: ignore[override]
        for line in lines:
            self.writeline(line)

    def splice(self, other_code, strip: bool = False) -> None:  # type: ignore[override]
        # Splice into each buffer independently. When other_code is itself a
        # DualIndentedBuffer, each side reads from the matching side.
        IndentedBuffer.splice(self, other_code, strip=strip)
        aot_other = (
            other_code.aot if isinstance(other_code, DualIndentedBuffer) else other_code
        )
        self.aot.splice(aot_other, strip=strip)

    def splice_jit(self, other_code, strip: bool = False) -> None:
        IndentedBuffer.splice(self, other_code, strip=strip)

    def splice_aot(self, other_code, strip: bool = False) -> None:
        aot_other = (
            other_code.aot if isinstance(other_code, DualIndentedBuffer) else other_code
        )
        self.aot.splice(aot_other, strip=strip)

    def indent(self, offset: int = 1):
        @contextlib.contextmanager
        def ctx():
            self._indent += offset
            self.aot._indent += offset
            try:
                yield
            finally:
                self._indent -= offset
                self.aot._indent -= offset

        return ctx()

    def do_indent(self, offset: int = 1) -> None:
        self._indent += offset
        self.aot._indent += offset

    def do_unindent(self, offset: int = 1) -> None:
        self._indent -= offset
        self.aot._indent -= offset

    def clear(self) -> None:
        super().clear()
        self.aot.clear()


class AotOnlyBuffer(IndentedBuffer):
    """IndentedBuffer for pure-AOTI codegen.

    Mirror of the base class's pure-JIT defaults: writeline_aot/splice_aot
    write to the buffer; writeline_jit/splice_jit are no-ops. Lets call
    sites use writeline_jit/writeline_aot uniformly across pure-JIT,
    pure-AOTI, and dual-wrapper modes.
    """

    def writeline_jit(self, line) -> None:
        pass

    def writeline_aot(self, line) -> None:
        self.writeline(line)

    def splice_jit(self, other_code, strip: bool = False) -> None:
        pass

    def splice_aot(self, other_code, strip: bool = False) -> None:
        self.splice(other_code, strip=strip)


def make_codegen_buffer() -> IndentedBuffer:
    """Construct the IndentedBuffer subclass matching the current codegen mode.

    Dual-wrapper mode -> DualIndentedBuffer (JIT and AOTI both active).
    Pure AOTI -> AotOnlyBuffer (writeline_aot writes; writeline_jit drops).
    Pure JIT  -> IndentedBuffer  (writeline_jit writes; writeline_aot drops).
    """
    from .virtualized import V

    if V.graph.is_dual_wrapper_mode:
        return DualIndentedBuffer()
    if V.graph.aot_mode:
        return AotOnlyBuffer()
    return IndentedBuffer()


class FakeIndentedBuffer(IndentedBuffer):
    def __init__(self) -> None:
        super().__init__()

    def __getattribute__(self, name: str) -> Any:
        if name == "__class__":  # Allow access to the class attribute
            return object.__getattribute__(self, name)
        raise RuntimeError(
            f"Tried to call self.{name} on FakeIndentedBuffer. This buffer"
            "is currently used on TritonTemplateKernel to prevent actual"
            "writes to the body without explicitly specifying the body with"
            "`TritonTemplateKernel.set_subgraph_body(name)`"
        )


@contextlib.contextmanager
def restore_stdout_stderr() -> Iterator[None]:
    initial_stdout, initial_stderr = sys.stdout, sys.stderr
    try:
        yield
    finally:
        sys.stdout, sys.stderr = initial_stdout, initial_stderr


class DelayReplaceLine(DeferredLineBase):
    """At end of codegen call `line.replace(key, value_fn())`"""

    def __init__(self, key: str, value_fn: Callable[[], str], line: str):
        super().__init__(line)
        self.key = key
        self.value_fn = value_fn

    def __call__(self) -> str:
        return self.line.replace(self.key, self.value_fn())

    def _new_line(self, line: str) -> DelayReplaceLine:
        return DelayReplaceLine(self.key, self.value_fn, line)


def is_big_gpu(index_or_device: int | torch.device = 0) -> bool:
    if isinstance(index_or_device, torch.device):
        device = index_or_device
    else:
        device = torch.device(get_gpu_type(), index_or_device)

    if device.type == torch._C._get_privateuse1_backend_name():
        return True

    # Resolve the threshold outside of the cache so that changing
    # config.max_autotune_gemm_min_sms after the first call takes effect.
    return _is_big_gpu(device, config.max_autotune_gemm_min_sms)


@functools.cache
def _is_big_gpu(device: torch.device, min_sms_override: int | None) -> bool:
    prop = DeviceProperties.create(device)

    # SM logic is not relevant to ROCm gpus
    # Arbitrarily skipping the older models
    if torch.version.hip:
        if prop.major is None:
            raise AssertionError("DeviceProperties.major is None for ROCm GPU")
        if prop.major < 9 or prop.major == 10:
            log.warning("GPU arch does not support max_autotune_gemm mode usage")
            return False
        return True

    min_sms = min_sms_override
    if min_sms is None:
        min_sms = 16 if device.type == "xpu" else 68  # 3080
    avail_sms = prop.multi_processor_count
    if avail_sms < min_sms:
        log.warning(
            "Not enough SMs to use max_autotune_gemm mode",
            extra={"min_sms": min_sms, "avail_sms": avail_sms},
        )
        return False
    return True


@functools.lru_cache
def get_max_num_sms() -> int:
    if torch.xpu.is_available():
        return torch.xpu.get_device_properties().xe_core_count
    return torch.cuda.get_device_properties("cuda").multi_processor_count


@functools.lru_cache
def using_b200() -> bool:
    """Returns true if the device is a NVIDIA B200, otherwise returns false."""
    if not torch.cuda.is_available():
        return False
    # compute capability 10.0 or 10.0a is NVIDIA B200
    device_properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    return device_properties.major == 10


def is_nvidia_sm100_or_later() -> bool:
    """Return true for NVIDIA CUDA devices with compute capability SM100+."""
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() >= (10, 0)
    )


def get_num_sms(two_ctas: bool = False) -> int:
    """Handle experimental carveout if set otherwise return hardware SM count"""
    # TODO we need to properly guard on this global
    if torch.xpu.is_available():
        num_sms = get_max_num_sms()
    else:
        carveout = torch._C._get_sm_carveout_experimental()
        num_sms = get_max_num_sms() - (carveout if carveout is not None else 0)
    return num_sms // 2 * 2 if two_ctas else num_sms


def get_tma_workspace_arg(
    num_tma_descriptors: int,
    device: torch.device,
    num_programs: int | None = None,
) -> WorkspaceArg:
    """Builds and returns a WorkspaceArg for the device side TMA workspace buffer."""
    from .codegen.common import WorkspaceArg, WorkspaceZeroMode

    if num_programs is None:
        num_programs = get_num_sms()
    zero_mode = WorkspaceZeroMode.from_bool(False)
    size = num_programs * num_tma_descriptors * TMA_DESCRIPTOR_SIZE
    return WorkspaceArg(
        count=size,
        zero_mode=zero_mode,
        device=device,
        outer_name=WorkspaceArg.unique_name(),
    )


def kpack_supported() -> bool:
    """Whether to enable default kpack > 1 for the current ROCm arch.

    Enabled on gfx908 (CDNA1), gfx90a (CDNA2) and gfx942 (CDNA3): the archs whose
    MFMA K-extents are modeled by the dtype_size-keyed _MFMA_KDIM tables, so a
    kpack > 1 pack can be checked against block_k for underfill. gfx950 (CDNA4)
    is excluded because the Triton compiler forces kpack to 1 regardless
    (triton/backends/amd/compiler.py), so a kpack > 1 default is a no-op.
    """
    return rocm_gfx_arch() in ("gfx908", "gfx90a", "gfx942")


def mfma_supported() -> bool:
    """Whether the current ROCm arch has MFMA, so matrix_instr_nonkdim matters.

    Enabled on gfx908 (CDNA1), gfx90a (CDNA2), gfx942 (CDNA3) and gfx950 (CDNA4).
    On archs without MFMA (gfx906, and the WMMA archs gfx11/gfx12 incl. gfx1250)
    Triton builds the same kernel for nonkdim 0 and 16, so sweeping it only
    duplicates autotune candidates. A new MFMA arch must be added here to keep its
    nonkdim=16 candidates.
    """
    return rocm_gfx_arch() in ("gfx908", "gfx90a", "gfx942", "gfx950")


def get_default_kpack(block_k: int = 16) -> int:
    if not torch.version.hip:
        return 0
    if rocm_gfx_arch() == "gfx942" and block_k <= 16:
        return 1
    if kpack_supported() and block_k >= 16:
        return 2
    return 1


# K-extent (kdim) of the CDNA MFMA instruction Triton selects, keyed by
# (element_byte_width, matrix_instr_nonkdim).
_MFMA_KDIM_CDNA3 = {
    # nonkdim == 16 : 16x16x{K}
    (4, 16): 4,  # f32      -> 16x16x4
    (2, 16): 16,  # f16/bf16 -> 16x16x16
    (1, 16): 32,  # f8/i8    -> 16x16x32
    # nonkdim == 32 : 32x32x{K}
    (4, 32): 2,  # f32      -> 32x32x2
    (2, 32): 8,  # f16/bf16 -> 32x32x8
    (1, 32): 16,  # f8/i8    -> 32x32x16
}

# CDNA1 (gfx908) and CDNA2 (gfx90a) share this table: every (dtype_size, nonkdim)
# entry resolves to the same K-extent on both, so they are merged.
#   - CDNA2 is exact -- its bf16 MFMA (bf16_1k) matches f16 (16x16x16 / 32x32x8)
#     and int8 is 16x16x16 / 32x32x8.
#   - CDNA1 is exact for f16/int8/f32, but its bf16 MFMA is smaller (16x16x8 /
#     32x32x4). dtype_size=2 cannot distinguish bf16 from f16, so it is keyed to
#     the larger f16 extent: the underfill check stays conservative for CDNA1
#     bf16 (may over-prune, never under-validate -> no packing garbage).
# fp8 has no native instruction on either and is emulated with f16, landing on
# the same K-extent as int8.
_MFMA_KDIM_CDNA1_CDNA2 = {
    # nonkdim == 16 : 16x16x{K}
    (4, 16): 4,  # f32      -> 16x16x4
    (2, 16): 16,  # f16/bf16 -> 16x16x16
    (1, 16): 16,  # f8/i8    -> 16x16x16
    # nonkdim == 32 : 32x32x{K}
    (4, 32): 2,  # f32      -> 32x32x2
    (2, 32): 8,  # f16/bf16 -> 32x32x8
    (1, 32): 8,  # f8/i8    -> 32x32x8
}


def mfma_kdim(dtype_size: int, matrix_instr_nonkdim: int) -> int | None:
    """MFMA K-extent for the current CDNA arch, None for an unknown
    (dtype_size, nonkdim) pair. Only gfx908/gfx90a/gfx942 are distinguished since
    kpack > 1 (the sole consumer) is limited to those archs."""
    arch = rocm_gfx_arch()
    if arch in ("gfx908", "gfx90a"):
        return _MFMA_KDIM_CDNA1_CDNA2.get((dtype_size, matrix_instr_nonkdim))
    elif arch == "gfx942":
        return _MFMA_KDIM_CDNA3.get((dtype_size, matrix_instr_nonkdim))
    else:
        return None


def _use_template_for_gpu(
    layout: Layout, allowed_layout_dtypes: list[torch.dtype]
) -> bool:
    if layout.dtype not in allowed_layout_dtypes:
        log.debug(
            "Not using template since dtype %s is not in allowed layout dtypes %s",
            layout.dtype,
            allowed_layout_dtypes,
        )
    return (
        is_gpu(layout.device.type)
        and layout.dtype in allowed_layout_dtypes
        and is_big_gpu(layout.device)
    )


def _use_autotune_backend(backend: str) -> bool:
    return backend.upper() in [
        x.strip() for x in config.max_autotune_gemm_backends.upper().split(",")
    ]


def _is_only_autotune_backend(backend: str) -> bool:
    """Return whether ``backend`` is the only configured GEMM autotune backend."""
    return OrderedSet(
        [
            x.strip()
            for x in config.max_autotune_gemm_backends.upper().split(",")
            if x.strip()
        ]
    ) == OrderedSet([backend.upper()])


def _use_conv_autotune_backend(backend: str) -> bool:
    return backend.upper() in [
        x.strip() for x in config.max_autotune_conv_backends.upper().split(",")
    ]


def _use_conv_bwd_weight_autotune_backend(backend: str) -> bool:
    return backend.upper() in [
        x.strip()
        for x in config.max_autotune_conv_bwd_weight_backends.upper().split(",")
    ]


def _use_conv_bwd_input_autotune_backend(backend: str) -> bool:
    return backend.upper() in [
        x.strip()
        for x in config.max_autotune_conv_bwd_input_backends.upper().split(",")
    ]


def use_triton_template(
    layout: Layout,
    *,
    enable_int32: bool = False,
    enable_float8: bool = False,
    check_max_autotune: bool = True,
) -> bool:
    from .codegen.common import BackendFeature, has_backend_feature

    layout_dtypes = [torch.float16, torch.bfloat16, torch.float32]
    if enable_int32:
        layout_dtypes = [torch.float16, torch.bfloat16, torch.float32, torch.int32]
    if enable_float8:
        layout_dtypes.extend([torch.float8_e4m3fn, torch.float8_e5m2])
    # _use_template_for_gpu logs an SM-count warning.
    # Keep it last so the warning only fires when a Triton template is
    # actually in play, not on default-mode compiles or on devices without
    # Triton template support (e.g. mps).
    return (
        # some callers handle max-autotune checking externally
        (config.max_autotune or config.max_autotune_gemm or not check_max_autotune)
        and _use_autotune_backend("TRITON")
        and has_backend_feature(layout.device, BackendFeature.TRITON_TEMPLATES)
        and (
            (
                is_gpu(layout.device.type)
                and _use_template_for_gpu(layout, layout_dtypes)
            )
            or (layout.device.type == "cpu" and layout.dtype in layout_dtypes)
        )
    )


def _bytes_aligned(expr_bytes: _IntLike, alignment: int = TMA_ALIGNMENT) -> bool:
    """Statically-known multiple-of test for a byte-valued expression."""
    from .virtualized import V

    return V.graph.sizevars.statically_known_multiple_of(expr_bytes, alignment)


def tma_inner_dim(strides: Sequence[_IntLike]) -> int | None:
    """Index of the single stride-1 ("inner") dim, or None if there is not
    exactly one. TMA requires exactly one contiguous dim, so None means the
    tensor is not TMA-compatible. A symbolic stride only counts as inner when
    it is statically 1.
    """
    from .virtualized import V

    inner = [
        i
        for i, st in enumerate(strides)
        if V.graph.sizevars.statically_known_equals(st, 1)
    ]
    return inner[0] if len(inner) == 1 else None


def can_use_tma(
    *matrices: IRNode, output_layout: Layout | None = None, add_guards: bool = False
) -> bool:
    """
    Return True iff *all* supplied tensors satisfy the CUDA TMA constraints
    that Triton relies on today.
    * https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html

    A tensor is accepted when:
      * 1 ≤ rank ≤ 5 (cuTensorMapEncodeTiled)
      * dtype in _TMA_SUPPORTED_DTYPES (CUtensorMapDataType enum)
      * Base pointer 16-byte aligned
      * Exactly one contiguous ("inner") dim with stride 1
      * All "outer" dims have 16-byte aligned strides
      * Inner dim size × itemsize is a multiple of 16
      * For 1-byte dtypes (e.g. FP8), inner dim ≥ 32

    Sizes are never specialized; only these requirements are checked. With
    ``add_guards=True``, a requirement that depends on a dynamic size is decided
    from the example inputs. Requirements that held are guarded only once TMA is
    accepted. If TMA is rejected only by requirements on dynamic sizes, it is
    guarded that one of them still fails, so an input meeting all of them
    recompiles (an aligned size after an unaligned one gets TMA); a static
    failure rejects TMA for every input and guards nothing. Under AOTI, where those guards are not checked at
    runtime, a requirement must instead be statically provable. With
    ``add_guards=False``, requirements are decided from size hints and nothing
    is guarded.
    """
    from torch.utils._triton import has_triton_tma_device

    from .virtualized import V

    # Requirements decided on the hints, guarded only once the outcome is known.
    # Guarding each as it is checked would leave guards behind that don't
    # decide the result, recompiling inputs that get the same graph.
    held: list[sympy.Basic] = []
    failed: list[sympy.Basic] = []

    def _holds(requirement: sympy.Basic) -> bool:
        sizevars = V.graph.sizevars
        # AOTI does not check Inductor's guards at runtime.
        if add_guards and V.graph.aot_mode:
            return sizevars.statically_known_true(requirement)
        hints = {
            s: sizevars.replace_backed_symbols_with_hints(s)
            for s in requirement.free_symbols
        }
        if not sizevars.statically_known_true(requirement.xreplace(hints)):
            if (
                not add_guards
                or not requirement.free_symbols
                or free_unbacked_symbols(requirement)
            ):
                return False
            # Fails on the hints but depends on backed sizes: keep checking, as
            # a later static failure would reject TMA for every input anyway.
            failed.append(requirement)
            return True
        if add_guards and requirement.free_symbols:
            held.append(requirement)
        return True

    def _aligned(expr_bytes: _IntLike) -> bool:
        return _holds(sympy.Eq(Mod(expr_bytes, TMA_ALIGNMENT), 0))

    def _is_tma_compatible_layout(layout: Layout | None) -> bool:
        if layout is None:
            return True
        sizes = layout.size
        strides = layout.stride
        dtype = layout.dtype

        # Verify the output is 16-byte aligned
        if not _aligned(layout.offset):
            return False

        return _is_tma_compatible(sizes, strides, dtype)

    def _is_tma_compatible_matrix(m: IRNode) -> bool:
        sizes = m.get_size()
        strides = m.get_stride()
        dtype = m.get_dtype()

        # Base pointer 16-byte aligned
        if m.get_name() in V.graph.unaligned_buffers:
            return False

        if (m_device := m.get_device()) is not None and m_device.type == "xpu":
            return _is_tma_compatible_xpu(sizes, strides, dtype)

        return _is_tma_compatible(sizes, strides, dtype)

    def _is_tma_compatible(
        sizes: Sequence[sympy.Expr],
        strides: Sequence[_IntLike],
        dtype: torch.dtype,
    ) -> bool:
        rank = len(sizes)
        itemsize = dtype.itemsize

        if rank < 1 or rank > 5:
            return False

        if dtype not in _TMA_SUPPORTED_DTYPES:
            return False

        inner_idx = tma_inner_dim(strides)
        if inner_idx is None:
            return False

        # All "outer" dims must have 16-byte aligned strides
        for i, st in enumerate(strides):
            if i == inner_idx:
                continue
            if not _aligned(st * itemsize):
                return False

        # Inner dim byte width must be a multiple of 16 B
        inner_dim = sizes[inner_idx]
        if not _aligned(inner_dim * itemsize):
            return False

        # 1-byte dtypes (FP8 etc.) need inner dim ≥ 32 for tensor core alignment
        if itemsize == 1 and not _holds(sympy.Ge(inner_dim, 32)):
            return False

        return True

    def _is_tma_compatible_xpu(
        sizes: Sequence[sympy.Expr],
        strides: Sequence[_IntLike],
        dtype: torch.dtype,
    ) -> bool:
        # Make sure the last dimension is contiguous
        last_stride = strides[-1]
        last_stride_hint = V.graph.sizevars.replace_backed_symbols_with_hints(
            last_stride
        )
        if not V.graph.sizevars.statically_known_equals(last_stride_hint, 1):
            return False

        # Triton's type of index is uint32, so all dimensions must fit in uint32
        MAX_UINT32 = 2**32 - 1
        for size in sizes:
            size_hint = V.graph.sizevars.replace_backed_symbols_with_hints(size)
            if V.graph.sizevars.statically_known_gt(size_hint, MAX_UINT32):
                return False

        return True

    if not (
        has_triton_tma_device()
        and all(_is_tma_compatible_matrix(m) for m in matrices)
        and _is_tma_compatible_layout(output_layout)
    ):
        return False
    if failed:
        # Only dynamic requirements reject TMA: guard that one still fails, so
        # an input meeting all of them recompiles and gets TMA.
        V.graph.sizevars.guard_or_false(sympy.Or(*(sympy.Not(r) for r in failed)))
        return False
    # Guarded one by one rather than as a single And, so later static checks
    # (e.g. statically_known_multiple_of) still see each fact.
    return all(V.graph.sizevars.guard_or_false(r) for r in held)


def _descriptor_shapes_fit_in_int32(
    shapes: Sequence[Sequence[sympy.Expr]], add_guards: bool = False
) -> bool:
    """Range-check several descriptor shapes, installing at most one guard.

    Checking operands one at a time leaves a guard behind for every operand that
    passed before a later one failed, constraining the graph for a feature that
    was then rejected. Every dimension is therefore decided guard-free first --
    constants directly, backed symbols through their hints -- so no rejection
    installs anything. `guard_or_false` would otherwise append the *negated*
    bound when a hint is out of range. Only once all dimensions pass are the
    symbolic conditions combined into a single guard. Unbacked symbols have no
    hint, so they fall through to that guard, which fails closed.
    """
    from .virtualized import V

    int32_max = torch.iinfo(torch.int32).max
    conditions = []
    for sizes in shapes:
        for size in sizes:
            if isinstance(size, (int, sympy.Integer)):
                if size > int32_max:
                    return False
                continue
            if add_guards:
                hint = V.graph.sizevars.replace_backed_symbols_with_hints(size)
                if isinstance(hint, (int, sympy.Integer)) and hint > int32_max:
                    return False
            conditions.append(sympy.Le(size, int32_max))

    if not conditions:
        return True

    condition = conditions[0] if len(conditions) == 1 else sympy.And(*conditions)
    return (
        V.graph.sizevars.guard_or_false(condition)
        if add_guards
        else V.graph.sizevars.statically_known_true(condition)
    )


def _descriptor_shape_fits_in_int32(
    sizes: Sequence[sympy.Expr], add_guards: bool = False
) -> bool:
    return _descriptor_shapes_fit_in_int32([sizes], add_guards=add_guards)


def is_gfx1250_arch(arch: str) -> bool:
    """Return True for gfx1250 peer targets, including feature suffixes."""
    return arch.split(":", 1)[0] in ("gfx1250", "gfx1250-strict")


# The torch.version attributes are process-constant, so the parse happens once.
@functools.cache
def _rocm_version_tuple() -> tuple[int, int]:
    """Return the ROCm SDK ``(major, minor)``, or ``(0, 0)`` if unavailable.

    ``torch.version.rocm`` carries CMake's ``ROCM_VERSION_DEV``, which PyTorch's
    own ROCm component gates compare (see the 7.14 hipfile gate in
    ``cmake/public/LoadHIP.cmake``), so it wins. ``torch.version.hip`` carries
    ``HIP_VERSION_CLEAN`` and is consulted only when ``rocm`` is absent. A
    present-but-malformed ``rocm`` fails closed rather than falling through.
    """
    version = getattr(torch.version, "rocm", None)
    if not version:
        version = torch.version.hip
    if not version:
        return (0, 0)
    match = re.match(r"(\d+)\.(\d+)", version)
    if match is None:
        return (0, 0)
    return (int(match.group(1)), int(match.group(2)))


def _rocm_version_at_least(major: int, minor: int) -> bool:
    if not torch.version.hip:
        return False
    return _rocm_version_tuple() >= (major, minor)


_MAX_CUBLASLT_GROUPED_BATCH_COUNT = 1024


def grouped_mm_needs_offsets_on_host(
    dtype: torch.dtype,
    device: torch.device | None = None,
    num_groups: int | SymInt | sympy.Expr | None = None,
) -> bool:
    """Whether ATen's `_grouped_mm` must read `offs` on the host for this call.

    Keep in sync with `select_grouped_mm_kernel` in
    `aten/src/ATen/native/cuda/GroupedBlas.cpp` and
    `kMaxCublasGroupedBatchCount` in
    `aten/src/ATen/native/cuda/CublasGroupedArgs.h`.

    `select_grouped_mm_kernel` picks a fused kernel from arch, dtype, compiled
    CUDA version, and (for cuBLASLt) group count. Everything else lands in
    `_grouped_mm_fallback`, which does `offs.cpu()` followed by one `mm` per
    group (`GroupedMMUtils.h`), and that device-to-host copy cannot be captured
    by a CUDA graph. The 3D x 3D case is exempt: it has no `offs` and falls
    through to a plain `bmm`.
    """
    if not torch.cuda.is_available():
        return False
    if torch.version.hip:
        # ROCm is deliberately left unchanged (optimistically returning False):
        # ROCm selects between CK-Tile and CK via a per-call cost model, so it
        # can still crash under graph capture if a host-syncing fallback runs.
        return False
    if device is not None and torch.device(device).type != "cuda":
        return False
    major = torch.cuda.get_device_capability(device)[0]
    # CUTLASS grouped GEMM: bf16 only, sm90/sm100 only (no group-count cap).
    if major in (9, 10) and dtype == torch.bfloat16:
        return False
    # cuBLASLt grouped GEMM: sm90-sm110, CUDA_VERSION >= 13030 (CUDA 13.3), and
    # 1 <= num_groups <= 1024 (`kMaxCublasGroupedBatchCount` in
    # `CublasGroupedArgs.h`). fp16 always uses it when in range; bf16
    # (relevant on sm110, since sm90/sm100 matched CUTLASS above) requires
    # `prefer_cublaslt_grouped_gemm`.
    get_cuda_compiled_version = getattr(torch._C, "_cuda_getCompiledVersion", None)
    if (
        9 <= major <= 11
        and get_cuda_compiled_version is not None
        and get_cuda_compiled_version() >= 13030
    ):
        cublaslt_dtype = dtype == torch.float16 or (
            dtype == torch.bfloat16
            and torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm
        )
        if cublaslt_dtype and num_groups is not None:
            if isinstance(num_groups, sympy.Basic):
                if isinstance(num_groups, sympy.Integer):
                    if 1 <= int(num_groups) <= _MAX_CUBLASLT_GROUPED_BATCH_COUNT:
                        return False
                else:
                    from .virtualized import V

                    sizevars = getattr(V.graph, "sizevars", None)
                    if (
                        sizevars is not None
                        and sizevars.statically_known_geq(num_groups, 1)
                        and sizevars.statically_known_leq(
                            num_groups, _MAX_CUBLASLT_GROUPED_BATCH_COUNT
                        )
                    ):
                        return False
            else:
                from torch.fx.experimental.symbolic_shapes import (
                    statically_known_true,
                    sym_and,
                )

                if statically_known_true(
                    sym_and(
                        num_groups >= 1,
                        num_groups <= _MAX_CUBLASLT_GROUPED_BATCH_COUNT,
                    )
                ):
                    return False
    return True


def _gfx1250_device_prereqs(device: torch.device | None) -> bool:
    """Check the runtime and compiler prerequisites shared by TDM paths.

    Not memoized: the device-property probe can fail transiently during
    initialization, and caching that failure would disable TDM process-wide.
    """
    from torch.utils._triton import has_triton_amd_tdm_device

    # ROCm 7.14 is the first supported compiler/runtime toolchain for gfx1250.
    if not _rocm_version_at_least(7, 14):
        return False
    if device is None or device.type != "cuda":
        return False
    try:
        props = torch.cuda.get_device_properties(device)
        arch = getattr(props, "gcnArchName", "")
    except Exception:
        return False
    # The Triton probe also requires the stable make_tensor_descriptor API.
    return is_gfx1250_arch(arch) and has_triton_amd_tdm_device(arch)


def _tdm_row_major_from_strides(strides_i: Sequence[sympy.Expr | int]) -> bool | None:
    """Classify an already-resolved 2D stride pair by its unit-stride dimension.

    Split out of ``tdm_descriptor_row_major`` so callers that already resolved
    the strides do not resolve (or re-specialize) them twice.
    """
    inner_idx = tma_inner_dim(strides_i)
    if inner_idx is None:
        return None
    return inner_idx == 1


def tdm_descriptor_row_major(mat: IRNode, rank: int = 2) -> bool | None:
    """Classify a rank-`rank` operand by the single statically unit-stride
    dimension of its trailing 2D slice."""
    from .virtualized import V

    strides = mat.get_stride()
    if len(strides) != rank:
        return None
    strides_i = [
        V.graph.sizevars.replace_backed_symbols_with_hints(st) for st in strides[-2:]
    ]
    return _tdm_row_major_from_strides(strides_i)


def _tdm_operand_policy_violation(
    mat: IRNode,
    accepted_dtypes: OrderedSet[torch.dtype],
    offset: _IntLike,
    outer_strides: Sequence[_IntLike],
) -> str | None:
    """Apply the shared TDM operand policy, or return why it does not hold.

    Rank, orientation and symbol resolution differ between the dense MM and Flex
    paths, so each caller prepares those itself and passes the results in. Every
    check here is guard-free, which lets the callers keep their different guard
    policies while agreeing on the rules.
    """
    from .virtualized import V

    dtype = mat.get_dtype()
    if dtype not in accepted_dtypes:
        return f"unsupported dtype {dtype}"
    if mat.get_name() in V.graph.unaligned_buffers:
        return "buffer is marked unaligned"

    itemsize = dtype.itemsize
    aligned = _bytes_aligned

    # Operand policy (rule 2). The innermost request extent (rule 1) depends on
    # what the caller actually asks for, so it stays with the caller.
    if not aligned(offset * itemsize, _TDM_OPERAND_ALIGNMENT_BYTES):
        return f"offset is not {_TDM_OPERAND_ALIGNMENT_BYTES}-byte aligned"
    # Redundant under the 128-byte check below, kept because that one is
    # provisional while this is an independent policy on outer strides.
    if not all(
        aligned(s * itemsize, _TDM_OPERAND_ALIGNMENT_BYTES) for s in outer_strides
    ):
        return f"outer strides are not {_TDM_OPERAND_ALIGNMENT_BYTES}-byte aligned"

    # Direct-path policy (rule 3): relative only, proves nothing about the
    # absolute address.
    if not all(
        aligned(s * itemsize, _TDM_DIRECT_PATH_RELATIVE_POLICY_BYTES)
        for s in outer_strides
    ):
        return (
            "outer strides are not "
            f"{_TDM_DIRECT_PATH_RELATIVE_POLICY_BYTES}-byte aligned"
        )
    return None


def _tdm_operand_compatible(
    mat: IRNode,
    accepted_dtypes: OrderedSet[torch.dtype],
) -> bool:
    """Check descriptor semantics and the current direct-path selection policy."""
    from .virtualized import V

    sizes = mat.get_size()
    strides = mat.get_stride()
    if len(sizes) != 2 or len(strides) != 2:
        return False

    strides_i = [
        V.graph.sizevars.replace_backed_symbols_with_hints(stride) for stride in strides
    ]
    offset = V.graph.sizevars.replace_backed_symbols_with_hints(mat.get_layout().offset)

    # Reuse the strides resolved above rather than resolving their hints twice.
    row_major = _tdm_row_major_from_strides(strides_i)
    if row_major is None:
        return False
    outer_idx = 0 if row_major else 1

    violation = _tdm_operand_policy_violation(
        mat, accepted_dtypes, offset, [strides_i[outer_idx]]
    )
    if violation is not None:
        # Covers the shared dtype/alignment policy only; the rank and
        # orientation exits above return before a reason exists.
        log.debug("Dense TDM operand rejected for %s: %s", mat.get_name(), violation)
        return False
    return True


def _guard_tdm_operand_layout(mat: IRNode) -> None:
    """Specialize the values used to construct a selected TDM descriptor."""
    from .virtualized import V

    V.graph.sizevars.guard_int_seq(mat.get_size())
    V.graph.sizevars.guard_int_seq(mat.get_stride())
    V.graph.sizevars.guard_int(mat.get_layout().offset)


class TDMGuardMode(enum.Enum):
    """How much a TDM operand check is allowed to constrain the graph.

    Admission and commitment are separate phases because they happen at
    different times: a template is admitted while lowering, but its
    configuration pool is not known until the heuristic has finished filtering
    and scaling. Committing exact layout at admission specializes the graph for
    a template that may end up contributing nothing.
    """

    # Admission. May bound a dynamic descriptor dimension to int32, which does
    # not pin its value, but must not call guard_int.
    BOUNDS = "bounds"
    # Commitment. Pins size, stride and storage offset. Only legitimate once a
    # non-empty configuration set has materialized.
    EXACT = "exact"


def _tdm_operands_compatible(
    matrices: Sequence[IRNode],
    accepted_dtypes: OrderedSet[torch.dtype],
    guard_mode: TDMGuardMode,
) -> bool:
    """Check a full operand list for TDM under the given guard mode.

    Rejecting an operand must not leave the graph specialized on its shape, so
    the decision is made guard-free before anything pins a hint.
    """
    if not all(_tdm_operand_compatible(mat, accepted_dtypes) for mat in matrices):
        return False

    # Bounds only: this does not pin a dynamic dim.
    if not _descriptor_shapes_fit_in_int32(
        [mat.get_size() for mat in matrices], add_guards=True
    ):
        return False

    if guard_mode is not TDMGuardMode.EXACT:
        return True

    for mat in matrices:
        _guard_tdm_operand_layout(mat)
    return True


def use_triton_tdm_template(*matrices: IRNode) -> bool:
    """Return whether dense MM operands may be admitted to the TDM template.

    Admission only. It may bound a dynamic dimension to int32 but never pins a
    size, stride or offset -- the operands are not specialized until
    ``commit_tdm_operand_layout`` runs against a materialized config set.
    """
    if not matrices or not config.triton.enable_persistent_tma_matmul:
        return False
    if not _gfx1250_device_prereqs(matrices[0].get_device()):
        return False
    return _tdm_operands_compatible(
        matrices, _TDM_SUPPORTED_DTYPES, TDMGuardMode.BOUNDS
    )


def commit_tdm_operand_layout(*matrices: IRNode) -> None:
    """Specialize operands whose TDM configurations have actually materialized.

    The only production caller of ``TDMGuardMode.EXACT``. Revalidates rather
    than trusting admission, and raises rather than falling back: reaching here
    means a TDM choice is being built, so a failed premise is a bug in the
    admission/commit split and not an ordinary "no candidates" outcome.
    """
    if not _tdm_operands_compatible(
        matrices, _TDM_SUPPORTED_DTYPES, TDMGuardMode.EXACT
    ):
        raise AssertionError("TDM layout commit revalidation failed")


def use_gfx1250_descriptor_codegen(device: torch.device | None) -> bool:
    """Return whether generic tensor descriptor codegen may target AMD TDM."""
    return (
        config.triton.use_tensor_descriptor
        and config.assume_aligned_inputs
        and _gfx1250_device_prereqs(device)
    )


def use_flex_tdm_descriptor(
    *matrices: IRNode,
    block_shapes: Sequence[Sequence[sympy.Expr | int]],
) -> bool:
    """Return whether flex operands satisfy TDM descriptor and request constraints."""
    from .virtualized import V

    if not config.triton.enable_flex_tdm:
        return False
    if not matrices or not _gfx1250_device_prereqs(matrices[0].get_device()):
        return False

    # Checked rather than zipped loosely: zip() truncates, so a short list would
    # silently leave later operands unvalidated.
    if len(block_shapes) != len(matrices):
        raise AssertionError("Expected one block shape per flex descriptor operand")

    def _reject(mat: IRNode, reason: str) -> bool:
        log.debug("Flex TDM descriptor rejected for %s: %s", mat.get_name(), reason)
        return False

    def operand_admissible(
        mat: IRNode, block_shape: Sequence[sympy.Expr | int]
    ) -> bool:
        reject = functools.partial(_reject, mat)

        sizes = mat.get_size()
        strides = mat.get_stride()
        if len(sizes) != 4 or len(strides) != 4:
            return reject("expected four-dimensional sizes and strides")

        itemsize = mat.get_dtype().itemsize
        aligned = _bytes_aligned

        if not V.graph.sizevars.statically_known_equals(strides[-1], 1):
            return reject("innermost stride is not statically known to be one")

        # Offsets and strides stay symbolic so alignment can be proven without
        # specializing dynamic sequence lengths; unprovable alignment disables
        # TDM. The shared policy never resolves a hint, so passing the
        # unresolved expressions keeps that property.
        violation = _tdm_operand_policy_violation(
            mat, _TDM_SUPPORTED_DTYPES, mat.get_layout().offset, strides[:-1]
        )
        if violation is not None:
            return reject(violation)

        if len(block_shape) != 2:
            return reject("expected a two-dimensional block shape")

        # Rule 1, against the extent actually requested, which is the block
        # width rather than the logical dim. This is the frontend's minimum,
        # not an alignment policy.
        if not V.graph.sizevars.statically_known_geq(
            block_shape[-1] * itemsize, _TDM_MIN_INNERMOST_REQUEST_BYTES
        ):
            return reject(
                "innermost request extent is not statically known to hold at "
                f"least {_TDM_MIN_INNERMOST_REQUEST_BYTES} bytes"
            )

        if not aligned(
            block_shape[-1] * itemsize,
            _TDM_DIRECT_PATH_RELATIVE_POLICY_BYTES,
        ):
            return reject("block width is not 128-byte aligned")

        return True

    # List-wide and guard-free, as in ``_tdm_operands_compatible``: rejecting a
    # later operand must not leave guards behind for an earlier one.
    if not all(
        operand_admissible(mat, block_shape)
        for mat, block_shape in zip(matrices, block_shapes)
    ):
        return False

    # Bounds only: this does not pin a dynamic sequence length.
    if not _descriptor_shapes_fit_in_int32(
        [mat.get_size() for mat in matrices], add_guards=True
    ):
        log.debug(
            "Flex TDM descriptor rejected for %s: shapes do not fit in int32",
            [mat.get_name() for mat in matrices],
        )
        return False
    return True


def _tma_descriptor_max_offset_fits_in_int32(
    mat: IRNode, add_guards: bool = False
) -> bool:
    # Unlike _descriptor_shape_fits_in_int32, catches overflow in the
    # descriptor's max addressable offset even when every per-dim size
    # fits.
    int32_max = torch.iinfo(torch.int32).max
    max_offset = sum(
        (size - 1) * stride for size, stride in zip(mat.get_size(), mat.get_stride())
    )
    if isinstance(max_offset, (int, sympy.Integer)):
        return max_offset <= int32_max

    from .virtualized import V

    condition = sympy.Le(max_offset, int32_max)
    return (
        V.graph.sizevars.guard_or_false(condition)
        if add_guards
        else V.graph.sizevars.statically_known_true(condition)
    )


def _xpu_descriptor_operands_compatible(
    matrices: Sequence[IRNode], rank: int = 2
) -> bool:
    """Whether each operand can be loaded through a rank-2 tensor descriptor over
    its trailing 2D slice with a literal unit inner stride, in either orientation.

    For rank 3 (bmm) each batch gets its own descriptor whose base is offset by
    the batch stride, so every leading stride must be aligned like the row pitch.

    Decided guard-free on hints; only on acceptance are the facts the descriptor
    relies on (unit inner stride, 16-byte aligned leading strides and offset, int32
    sizes) installed as guards, so a rejection leaves the graph unconstrained.
    Under AOTI, where those guards are not checked at runtime, they must instead
    be statically provable.
    """
    from .virtualized import V

    sizevars = V.graph.sizevars
    aot_mode = V.graph.aot_mode
    conditions = []
    for mat in matrices:
        strides = mat.get_stride()
        if len(strides) != rank or mat.get_name() in V.graph.unaligned_buffers:
            return False
        row_major = tdm_descriptor_row_major(mat, rank)
        if row_major is None:
            return False
        inner, outer = (
            (strides[-1], strides[-2]) if row_major else (strides[-2], strides[-1])
        )
        conditions.append(sympy.Eq(inner, 1))
        itemsize = mat.get_dtype().itemsize
        if rank == 3:
            # Xe2 2D block loads need a 4-byte aligned surface width; the mm
            # template trims odd K itself (K_MAIN), the bmm template does not.
            inner_size = mat.get_size()[-1] if row_major else mat.get_size()[-2]
            inner_bytes = inner_size * itemsize
            if not _bytes_aligned(
                sizevars.replace_backed_symbols_with_hints(inner_bytes), alignment=4
            ):
                return False
            conditions.append(sympy.Eq(Mod(inner_bytes, 4), 0))
        for nbytes in (
            outer * itemsize,
            *(stride * itemsize for stride in strides[:-2]),
            mat.get_layout().offset * itemsize,
        ):
            if not _bytes_aligned(sizevars.replace_backed_symbols_with_hints(nbytes)):
                return False
            conditions.append(sympy.Eq(Mod(nbytes, TMA_ALIGNMENT), 0))

    if not _descriptor_shapes_fit_in_int32(
        [mat.get_size()[-2:] for mat in matrices], add_guards=not aot_mode
    ):
        return False
    condition = sympy.And(*conditions)
    if sizevars.statically_known_true(condition):
        return True
    return not aot_mode and sizevars.guard_or_false(condition)


def _use_xpu_descriptor_template_for_layout(layout: Layout) -> bool:
    """Config, device, dtype and arch gate shared by the XPU descriptor templates."""
    if not config.triton.enable_xpu_mm_templates:
        return False
    if layout.device.type != "xpu" or layout.dtype not in (
        torch.bfloat16,
        torch.float16,
    ):
        return False
    from torch.utils._triton import has_triton_stable_tma_api
    from torch.xpu._utils import get_xpu_arch, XPUArch

    arch = get_xpu_arch(layout.device)
    return has_triton_stable_tma_api() and arch >= XPUArch.Xe2


def use_triton_xpu_template(*matrices: IRNode, layout: Layout) -> bool:
    """Whether the XPU mm templates may take this BF16/FP16 mm.
    Gated to Xe2 or later by the device-ID table in torch.xpu._utils (currently
    BMG only, where the configs were tuned); other devices keep the default templates."""
    if not matrices or not _use_xpu_descriptor_template_for_layout(layout):
        return False
    return _xpu_descriptor_operands_compatible(matrices)


def use_triton_xpu_bmm_template(mat1: IRNode, mat2: IRNode, *, layout: Layout) -> bool:
    """Whether the XPU bmm templates may take this BF16/FP16 bmm (Xe2+)."""
    if not _use_xpu_descriptor_template_for_layout(layout):
        return False
    return _xpu_descriptor_operands_compatible((mat1, mat2), rank=3)


def xpu_descriptor_store_compatible(layout: Layout) -> bool:
    """Whether the XPU mm/bmm templates can write this output through a tensor
    descriptor (unit inner stride, 16-byte aligned outer strides and offset).

    Operand admission does not imply this: with a column-major mat2 nothing
    constrains N, so the output row pitch can be unaligned.

    Rank 3 is the batched bmm output `[B, M, N]`, which the bmm template stores
    through a rank-3 descriptor with a batch block of 1. There every non-innermost
    stride is a byte pitch the descriptor has to encode, so all of them - the
    per-row N and the per-batch M*N - must be 16-byte aligned.
    """
    from .virtualized import V

    sizevars = V.graph.sizevars
    aot_mode = V.graph.aot_mode
    strides = layout.stride
    if len(strides) not in (2, 3):
        return False
    if sizevars.replace_backed_symbols_with_hints(strides[-1]) != 1:
        return False
    itemsize = layout.dtype.itemsize
    conditions = [sympy.Eq(strides[-1], 1)]
    byte_pitches = [stride * itemsize for stride in strides[:-1]]
    for nbytes in (*byte_pitches, layout.offset * itemsize):
        if not _bytes_aligned(sizevars.replace_backed_symbols_with_hints(nbytes)):
            return False
        conditions.append(sympy.Eq(Mod(nbytes, TMA_ALIGNMENT), 0))
    if not _descriptor_shapes_fit_in_int32([layout.size], add_guards=not aot_mode):
        return False
    condition = sympy.And(*conditions)
    if sizevars.statically_known_true(condition):
        return True
    # AOTI does not check Inductor's guards at runtime.
    return not aot_mode and sizevars.guard_or_false(condition)


def use_triton_tma_template(
    *matrices: IRNode, output_layout: Layout, add_guards: bool = False
) -> bool:
    if not config.triton.enable_persistent_tma_matmul:
        return False
    if not all(len(m.get_size()) == 2 for m in matrices):
        return False
    if not all(
        _descriptor_shape_fits_in_int32(m.get_size(), add_guards=add_guards)
        for m in matrices
    ):
        return False
    if config.triton.enable_template_tma_store and not _descriptor_shape_fits_in_int32(
        output_layout.size, add_guards=add_guards
    ):
        return False
    # On AMD (HIP), TMA is not available but we still use non-TMA persistent
    # kernels, so skip the TMA compatibility checks.
    if torch.version.hip is not None:
        return True
    layout = output_layout if config.triton.enable_template_tma_store else None
    return can_use_tma(*matrices, output_layout=layout, add_guards=add_guards)


def use_triton_blackwell_tma_template(
    *matrices: IRNode, output_layout: Layout, add_guards: bool = False
) -> bool:
    if not use_triton_tma_template(
        *matrices, output_layout=output_layout, add_guards=add_guards
    ):
        return False

    from torch.utils._triton import has_triton_tensor_descriptor_host_tma

    from .codegen.cuda.cuda_env import is_datacenter_blackwell_arch

    # Blackwell template require the tensor descriptor API, not the experimental API.
    return has_triton_tensor_descriptor_host_tma() and is_datacenter_blackwell_arch()


def use_triton_scaling_template(
    scale_option_a: ScalingType,
    scale_option_b: ScalingType,
    scaling_types: list[ScalingType],
) -> bool:
    return scale_option_a in scaling_types and scale_option_b in scaling_types


@functools.lru_cache(maxsize=1)
def ensure_cute_available() -> bool:
    """Check if CuTeDSL is importable; cache the result for reuse.

    Call ensure_cute_available.cache_clear() after installing CuTeDSL
    in the same interpreter to retry the import.
    """
    try:
        return importlib.util.find_spec("cutlass") is not None
    except ImportError:
        return False


@functools.lru_cache(maxsize=1)
def ensure_nv_universal_gemm_available() -> bool:
    """Check if NVIDIA Universal GEMM (cutlass.operators) is importable; cache the result for reuse.

    Call ensure_nv_universal_gemm_available.cache_clear() after installing
    cutlass.operators in the same interpreter to retry the import.
    """
    try:
        available = importlib.util.find_spec("cutlass.operators") is not None
        if available:
            _ensure_fp4_dtype_registered()
        return available
    except (ImportError, ValueError):
        return False


def _ensure_fp4_dtype_registered():
    """Ensure cutlass.operators maps torch.float4_e2m1fn_x2 -> cutlass.Float4E2M1FN.

    cutlass.operators natively supports this dtype, so this is normally a no-op.
    We keep the patch as a safety net (and for backward compat with generated
    code that calls this) in case a future version regresses.
    """
    import cutlass.operators.utils.dtype as _dtype_utils

    try:
        _dtype_utils.cutlass_type_from_torch_type(torch.float4_e2m1fn_x2)
    except (KeyError, AttributeError):
        import cutlass

        _orig = _dtype_utils.cutlass_type_from_torch_type

        def _patched(dtype):
            if dtype == torch.float4_e2m1fn_x2:
                return cutlass.Float4E2M1FN
            return _orig(dtype)

        _dtype_utils.cutlass_type_from_torch_type = _patched


@functools.lru_cache(maxsize=1)
def ensure_nvmatmul_heuristics_available() -> bool:
    """Check if nvMatmulHeuristics is importable; cache the result for reuse.

    nvMatmulHeuristics provides performance model-based kernel selection
    for NVIDIA GEMM operations.

    Call ensure_nvmatmul_heuristics_available.cache_clear() after installing
    nvMatmulHeuristics in the same interpreter to retry the import.
    """
    try:
        return importlib.util.find_spec("nvMatmulHeuristics") is not None
    except ImportError:
        return False


def use_flydsl_gemm_template(layout: Layout) -> bool:
    if not _use_autotune_backend("FLYDSL"):
        return False
    if not torch.version.hip:
        return False
    if not (config.max_autotune or config.max_autotune_gemm):
        return False
    if not _use_template_for_gpu(layout, [torch.float16, torch.bfloat16]):
        return False

    from .codegen.flydsl import flydsl_utils

    if not flydsl_utils.runtime_available():
        return False

    from .codegen.flydsl.flydsl_scheduling import _get_flydsl_device_arch

    # The vendored FlyDSL GEMM kernel targets the gfx950 (MI350) layout; its LDS
    # capacity and MFMA assumptions do not hold on other archs, so gate strictly
    # on gfx950 to avoid emitting kernels that fail to compile or run there.
    device_index = layout.device.index if layout.device.index is not None else 0
    if _get_flydsl_device_arch(device_index) != "gfx950":
        return False
    return True


def flydsl_device_properties(device: torch.device) -> DeviceProperties:
    # An index-less device resolves to 0, as in use_flydsl_gemm_template.
    index = device.index if device.index is not None else 0
    return DeviceProperties.create(torch.device(device.type, index))


def flydsl_xcc_count(device: torch.device) -> int:
    """XCCs the FlyDSL gfx950 kernels swizzle tiles across. A compute partition
    enumerates as its own device with its own XCC count. Without a reported
    count (torch not built with ROCm 7.0+), assume gfx950's 32 CUs per XCC."""
    props = flydsl_device_properties(device)
    return props.xcc_count or max(1, props.multi_processor_count // 32)


def use_blackwell_cutedsl_grouped_mm(
    mat_a: Any,
    mat_b: Any,
    layout: Layout,
    a_is_2d: bool,
    b_is_2d: bool,
    offs: Any | None,
    bias: Any | None,
    scale_result: Any | None,
) -> bool:
    """
    Returns True if we can use the blackwell kernel for grouped mm.
    Required conditions:
        1. CuTeDSL backend is enabled
        2. CuTeDSL is available
        3. We are on a blackwell arch
        4. The dtype is bf16
        5. Max autotune or max autotune gemm is enabled
        6. A, B, and the output are 16B aligned
        7. We are not using dynamic shapes
        8. A is 2d
        9. B is 3d
        10. Offsets are provided
        11. Bias and Scale are not provided
    """
    if not ensure_cute_available():
        return False

    if not _use_autotune_backend("CUTEDSL"):
        return False

    from .codegen.cuda.cuda_env import is_datacenter_blackwell_arch

    if not is_gpu(layout.device.type):
        return False

    if not is_datacenter_blackwell_arch():
        return False

    layout_dtypes = [torch.bfloat16]
    if not _use_template_for_gpu(layout, layout_dtypes):
        return False

    if not (config.max_autotune or config.max_autotune_gemm):
        return False

    # Checks for 16B ptr and stride alignment
    if not can_use_tma(mat_a, mat_b, output_layout=layout):
        return False

    if any(is_dynamic(x) for x in [mat_a, mat_b]):
        return False

    if not a_is_2d or b_is_2d:
        return False

    if offs is None:
        return False

    if bias is not None or scale_result is not None:
        return False

    return True


def use_cutlass_template(layout: Layout, m: int, n: int, k: int) -> bool:
    from .virtualized import V

    gemm_size = V.graph.sizevars.optimization_hint(m * n * k, fallback=-1)
    if gemm_size <= 0 or gemm_size < config.cutlass.cutlass_backend_min_gemm_size:
        return False
    from .codegen.cutlass.utils import is_cutlass_arch_supported, try_import_cutlass

    # Do not use cutlass template on ROCm
    if torch.version.hip:
        return False

    # output dtype
    # FP32 not supported: https://github.com/pytorch/pytorch/issues/145952
    layout_dtypes = [torch.float16, torch.bfloat16, torch.int32]
    # Keep _use_template_for_gpu last: it calls is_big_gpu, whose SM-count
    # warning should only fire when the CUTLASS backend is actually enabled.
    res = (
        (config.max_autotune or config.max_autotune_gemm)
        and _use_autotune_backend("CUTLASS")
        and is_cutlass_arch_supported(layout.device.type)
        and _use_template_for_gpu(layout, layout_dtypes)
    )

    if res:
        if not try_import_cutlass():
            log.warning(
                "Failed to import CUTLASS lib. Please check whether "
                "_inductor.config.cutlass.cutlass_dir %s is set correctly. "
                "Skipping CUTLASS backend for now.",
                config.cutlass.cutlass_dir,
            )
            return False
    return res


def use_nv_universal_gemm_template(
    layout: Layout,
    m: _IntLike,
    n: _IntLike,
    k: _IntLike,
    mat_a: IRNode,
    mat_b: IRNode,
    offs: IRNode | None = None,
    g: _IntLike | None = None,
) -> bool:
    r"""
    Return True if we can use the NVIDIA Universal GEMM Template.

    Required conditions:
        1. NVGEMM backend is enabled
        2. cutlass.operators is available
        3. We are on a NVIDIA GPU
        4. Max autotune or max autotune gemm is enabled
        5. Not in AOT Inductor mode (requires runtime JIT compilation)
        6. Base pointers are 16-byte aligned

    Note:
        - This check installs no guards and does not check kernel-specific
          shape requirements. NVUniversalGemmCaller checks those for each
          candidate without guards, then again for the selected kernel,
          installing guards. See Note: [NVGEMM dynamic shapes] in
          codegen/nv_universal_gemm/nv_universal_gemm.py.
        - GroupedGemm currently only supports TN layout (column-major B).
          Any other layout will act as a noop and fall back to ATen.
    """
    if not ensure_cute_available():
        return False

    if not ensure_nv_universal_gemm_available():
        return False

    if not _use_autotune_backend("NVGEMM"):
        return False

    from .virtualized import V

    if V.aot_compilation:
        return False

    if layout.device.type != "cuda" or torch.version.hip:
        return False

    if not (config.max_autotune or config.max_autotune_gemm):
        return False

    # Base pointer must be 16-byte aligned. cutlass.operators can't check this at
    # compile time because it only sees FakeTensors without real data pointers.
    tensors_to_check = [mat_a, mat_b]
    if offs is not None:
        tensors_to_check.append(offs)
    if any(t.get_name() in V.graph.unaligned_buffers for t in tensors_to_check):
        return False

    return True


def _use_cutlass_for_op(op_name: str) -> bool:
    """Check if CUTLASS should be used for the given operation."""
    enabled_ops = config.cutlass.cutlass_enabled_ops.upper()
    if enabled_ops == "ALL":
        return True
    return op_name.upper() in [x.strip() for x in enabled_ops.split(",")]


_IntLike: TypeAlias = int | sympy.Expr


# Not cached: for a dynamic K this installs a guard on the current graph.
def use_decompose_k_choice(
    m: _IntLike, n: _IntLike, k: _IntLike, threshold_multiple: int = 1
) -> bool:
    from torch._inductor.virtualized import V

    decompose_k_threshold = config.triton.decompose_k_threshold * threshold_multiple
    large_k = sympy.And(
        sympy.Ge(k, decompose_k_threshold * m),
        sympy.Ge(k, decompose_k_threshold * n),
    )
    sizevars = V.graph.sizevars
    if (
        V.graph.aot_mode  # TODO: Support AOTI for decomposeK
        or V.graph.cpp_wrapper
        or config.triton.num_decompose_k_splits <= 0
        # Callers rely on False to retain the regular MM fallback.
        or not get_k_splits(m, n, k)
    ):
        return False
    if sizevars.statically_known_true(large_k):
        return True
    # An opt-in backed dynamic K is decided on the hints, like other max-autotune
    # choices: decomposeK is correct for any K, and a per-mm threshold guard
    # recompiled the graph each time K crossed one mm's threshold.
    aten_bmm = "ATEN" in (
        b.strip().upper() for b in config.triton.decompose_k_bmm_backends.split(",")
    )
    if (
        not config.triton.decompose_k_dynamic_k
        or not aten_bmm
        or threshold_multiple != 1
        or not isinstance(k, sympy.Expr)
        or k.is_number
        or has_free_unbacked_symbols(large_k)
        or has_strict_constraint((m, n, k))
    ):
        return False
    divisible = any(
        sizevars.statically_known_multiple_of(k, s) for s in get_k_splits(m, n, k)
    )
    if not divisible:
        return False
    m_hint, n_hint, k_hint = (sizevars.optimization_hint(x) for x in (m, n, k))
    return k_hint >= decompose_k_threshold * max(m_hint, n_hint)


@functools.cache
def use_contiguous(m: _IntLike, n: _IntLike, k: _IntLike) -> bool:
    """
    Check if we should use the contiguous subgraph transform.
    This transform makes the second matrix contiguous before the matmul.
    """
    contiguous_threshold = config.rocm.contiguous_threshold

    # Similar conditions to decompose_k but for contiguous transform
    from torch._inductor.virtualized import V

    return (
        bool(torch.version.hip)  # Only relevant on AMD
        and V.graph.sizevars.statically_known_true(
            sympy.And(
                sympy.Ge(k, contiguous_threshold * m),
                sympy.Ge(k, contiguous_threshold * n),
            )
        )
        and not V.graph.aot_mode
        and not V.graph.cpp_wrapper
    )


@functools.cache
def get_k_splits(m: _IntLike, n: _IntLike, k: _IntLike) -> list[int]:
    # To limit compile time
    k_splits_limit = config.triton.num_decompose_k_splits

    # Hand-tuned
    default_k_splits = [16, 32, 64, 128, 256]
    # If k is a sympy expression, we can't do any splitting
    if isinstance(k, sympy.Expr) and not k.is_number:
        return default_k_splits
    elif k_splits_limit == 0:
        return []

    if (isinstance(m, sympy.Expr) and not m.is_number) or (
        isinstance(n, sympy.Expr) and not n.is_number
    ):
        max_k_split = 256
    else:
        max_k_split = min(k // m, k // n)

    min_k_split = 2
    # Get all divisors of k, k has to be divisible by kPart
    divisors = sympy.divisors(k)

    divisors = [
        divisor
        for divisor in divisors
        if divisor <= max_k_split and divisor >= min_k_split
    ]

    pow_of_2_divisors, mul_of_32_divisors, rest_of_splits = [], [], []

    max_k_per_split = config.triton.decompose_k_max_k_per_split
    for d in divisors:
        kPart = k // d

        # Smaller than 128 might not even fit in a single tile, BLOCK_K can be 128
        if kPart < 128:
            continue

        # Long per-split chunks lose fp32 accumulation accuracy in the partial matmul
        if max_k_per_split > 0 and kPart > max_k_per_split:
            continue

        # Power of 2 divisors are best performing, conform to hardware
        if (kPart & kPart - 1) == 0 and kPart >= 128:
            pow_of_2_divisors.append(d)
        # Else check if creates a multiple of 32
        elif kPart % 32 == 0:
            mul_of_32_divisors.append(d)
        # otherwise, take the smallest values
        else:
            rest_of_splits.append(d)

    if config.max_autotune_gemm_search_space == "EXHAUSTIVE":
        return pow_of_2_divisors + mul_of_32_divisors + rest_of_splits

    best_splits = pow_of_2_divisors + mul_of_32_divisors + rest_of_splits
    # Otherwise, conform results to k_splits_limit
    return best_splits[:k_splits_limit]


@functools.cache
def _rocm_native_device_arch_name(device: str) -> str:
    return torch.cuda.get_device_properties(device).gcnArchName


@functools.lru_cache
def rocm_gfx_arch() -> str:
    """Canonical gfx target of the current device, e.g. "gfx950". Empty if not ROCm.

    Prefer this over get_device_capability() for target-specific behaviour. On
    ROCm that call reports the gfx major/minor, which does not order by
    capability and spans two product lines: gfx1250 (MI450) reports (12, 5) and
    gfx1100 (RDNA3) reports (11, 0), both greater than gfx950's (9, 5). Target
    features are stripped, so "gfx950:sramecc+:xnack-" becomes "gfx950".
    """
    if not torch.version.hip or not torch.cuda.is_available():
        return ""
    return _rocm_native_device_arch_name("cuda").split(":", 1)[0]


def using_rocm_rdna3() -> bool:
    """Returns true if the device is based on RDNA3, otherwise returns false."""
    return rocm_gfx_arch().startswith("gfx11")


@functools.cache
def try_import_ck_lib() -> tuple[
    str | None, Callable[[], list[Any]], Callable[[], list[Any]], type[Any]
]:
    try:
        import ck4inductor  # type: ignore[import]
        from ck4inductor.universal_gemm.gen_instances import (  # type: ignore[import]
            gen_ops_library,
            gen_ops_preselected,
        )
        from ck4inductor.universal_gemm.op import (  # type: ignore[import]
            CKGemmOperation,
        )

        package_dirname = os.path.dirname(ck4inductor.__file__)
    except ImportError:

        def gen_ops_library() -> list[Any]:
            return []

        def gen_ops_preselected() -> list[Any]:
            return []

        class CKGemmOperation:  # type: ignore[no-redef]
            pass

        package_dirname = None
    return package_dirname, gen_ops_library, gen_ops_preselected, CKGemmOperation


def use_ck_template(layout: Layout) -> bool:
    # config knobs check 1
    if not (config.max_autotune or config.max_autotune_gemm):
        return False
    # platform check
    if not torch.version.hip:
        return False
    # tensors must be on GPU
    if layout.device.type != "cuda":
        return False
    # hardware check
    # if config arch list is not specified, get the native arch from the device properties
    native_arch = _rocm_native_device_arch_name(layout.device)
    requested_archs = {k.split(":")[0]: k for k in config.rocm.arch} or {
        native_arch.split(":")[0]: native_arch
    }
    requested_supported_archs = [
        requested_archs[k]
        for k in requested_archs.keys() & config.rocm.ck_supported_arch
    ]
    if not requested_supported_archs:
        return False
    # supported input dtypes
    if layout.dtype not in [torch.float16, torch.bfloat16, torch.float32]:
        return False

    ck_package_dirname, _, _, _ = try_import_ck_lib()

    if not ck_package_dirname:
        log.warning("Please pip install Composable Kernel package")
        return False

    config.rocm.ck_dir = ck_package_dirname

    return True


def use_ck_gemm_template(layout: Layout, m: int, n: int, k: int) -> bool:
    from .virtualized import V

    return (
        _use_autotune_backend("CK")
        and use_ck_template(layout)
        and V.graph.sizevars.optimization_hint(m * n * k, fallback=-1) > 0
    )


def use_ck_tile_gemm_template(layout: Layout, m: int, n: int, k: int) -> bool:
    from .virtualized import V

    return (
        _use_autotune_backend("CKTILE")
        and use_ck_template(layout)
        and V.graph.sizevars.optimization_hint(m * n * k, fallback=-1) > 0
    )


def use_ck_conv_template(layout: Layout) -> bool:
    return _use_conv_autotune_backend("CK") and use_ck_template(layout)


def _use_template_for_cpu(layout: Layout) -> bool:
    return (
        config.max_autotune or config.max_autotune_gemm
    ) and layout.device.type == "cpu"


def use_cpp_bmm_template(
    layout: Layout, mat1: ReinterpretView | Buffer, mat2: IRNode
) -> bool:
    from .ir import Layout

    if not isinstance(mat1.layout, Layout):
        raise AssertionError(f"Expected Layout, got {type(mat1.layout)}")

    # In certain scenarios, such as when the first stride is 0, the entire tensor may not be contiguous.
    # But the 2D matrix within each batch can still be contiguous, allowing us to apply max autotune.
    # So here we specifically check for contiguity within the 2D matrix of each batch.
    mat1_size = mat1.layout.size
    mat1_stride = mat1.layout.stride
    mat1_each_batch_is_contiguous = (
        _use_template_for_cpu(layout)
        and mat1.get_dtype() == torch.float32
        and (len(mat1_size) == 3)
        and (len(mat1_stride) == 3)
        and (mat1_stride[1] == mat1_size[2])
        and (mat1_stride[2] == 1)
    )
    return use_cpp_gemm_template(layout, mat1, mat2, require_constant_mat2=False) and (
        mat1.layout.is_contiguous() or mat1_each_batch_is_contiguous
    )


def use_cpp_gemm_template(
    layout: Layout,
    mat1: IRNode,
    mat2: IRNode,
    mat2_transposed: bool = False,
    require_constant_mat2: bool = True,
    is_woq_int4: bool = False,
    q_group_size: int | None = None,
) -> bool:
    from . import ir
    from .codegen.cpp_micro_gemm import create_micro_gemm
    from .codegen.cpp_utils import get_gemm_template_output_and_compute_dtype
    from .kernel.mm_common import mm_args
    from .virtualized import V

    if not _use_template_for_cpu(layout) or not _use_autotune_backend("CPP"):
        return False

    if not config.cpp.weight_prepack:
        return False

    int8_gemm = mat1.get_dtype() in [torch.uint8, torch.int8]
    layout_dtypes = [torch.float32, torch.bfloat16, torch.half, torch.uint8, torch.int8]
    m, n, k, layout, mat1, mat2 = mm_args(
        mat1,
        mat2,
        out_dtype=layout.dtype if int8_gemm else None,
        mat2_transposed=mat2_transposed,
        use_4x2_dim=is_woq_int4,
    )

    # TODO(jgong5): support dynamic shapes for n or k
    if has_free_symbols((n, k)):
        return False

    if isinstance(mat2, ir.BaseView):
        mat2 = mat2.unwrap_view()

    output_dtype, _ = get_gemm_template_output_and_compute_dtype(mat1.get_dtype())
    micro_gemm = create_micro_gemm(
        "micro_gemm",
        m,
        n,
        k,
        input_dtype=mat1.get_dtype(),
        input2_dtype=mat2.get_dtype(),
        output_dtype=output_dtype,
        num_threads=parallel_num_threads(),
        use_ref=not is_woq_int4,
        q_group_size=q_group_size,
    )

    def is_last_dim_stride1(x: IRNode) -> bool:
        x.freeze_layout()
        return x.get_stride()[-1] == 1

    return (
        layout.dtype in layout_dtypes
        and micro_gemm is not None
        and is_last_dim_stride1(mat1)  # TODO(jgong5): support transposed input
        and isinstance(mat2, ir.StorageBox)
        and (mat2.is_module_buffer() or not require_constant_mat2)
        # Runtime constant folding computes these at model load; packing one
        # here would bake in its compile-time value.
        and mat2.get_name() not in V.graph.folded_constants
    )


# Note [BF16x9 precision]
# The CUDA "bfx9" mode requests cuBLAS's full nine-product BF16 emulation.
# Triton's bf16x3 and bf16x6 modes use different arithmetic, and Triton has no
# bf16x9 input_precision. FP32 CUDA matmuls must therefore remain ATen extern
# calls. Fused kernels without an ATen path warn and fall back to IEEE.
def is_bf16x9_matmul(device_type: str, dtype: torch.dtype) -> bool:
    return (
        device_type == "cuda"
        and dtype == torch.float32
        and torch.backends.cuda.matmul.fp32_precision == "bfx9"
    )


def use_aten_gemm_kernels() -> bool:
    return not (
        config.max_autotune or config.max_autotune_gemm
    ) or _use_autotune_backend("ATEN")


class DebugDirManager:
    counter = itertools.count(0)
    prev_debug_name: str

    def __init__(self) -> None:
        self.id = next(DebugDirManager.counter)

    def __enter__(self) -> None:
        self.prev_debug_name = torch._dynamo.config.debug_dir_root
        self.new_name = f"{self.prev_debug_name}_tmp_{self.id}"
        torch._dynamo.config.debug_dir_root = self.new_name

    def __exit__(self, *args: object) -> None:
        shutil.rmtree(self.new_name)
        torch._dynamo.config.debug_dir_root = self.prev_debug_name


def run_and_get_code(
    fn: Callable[P, _T],
    *args: P.args,
    **kwargs: P.kwargs,
) -> tuple[_T, list[str]]:
    from .graph import GraphLowering

    source_codes: OrderedSet[str] = OrderedSet()

    def save_output_code(code: str) -> None:
        source_codes.add(code)

    with mock.patch.object(GraphLowering, "save_output_code", save_output_code):
        torch._dynamo.reset()
        result = fn(*args, **kwargs)
    return result, list(source_codes)


def run_and_get_kernels(
    fn: Callable[P, _T], *args: P.args, **kwargs: P.kwargs
) -> tuple[_T, list[str]]:
    from .codecache import PyCodeCache

    remove_quote = kwargs.pop("remove_quote", False)
    # A module-level kernel's def is renamed and its benchmark harness cut, so take the
    # source it is compiled from, which every load of a wrapper passes, cache hits too.
    # Keyed by wrapper: one wrapper can be loaded more than once.
    module_level: dict[str, list[str]] = {}
    orig_load = PyCodeCache.load_by_key_path

    def load(key: str, *load_args: Any, **load_kwargs: Any) -> Any:
        if kernel_sources := load_kwargs.get("kernel_sources"):
            module_level[key] = [entry[1].strip() for entry in kernel_sources.values()]
        return orig_load(key, *load_args, **load_kwargs)

    with mock.patch.object(PyCodeCache, "load_by_key_path", load):
        # pyrefly: ignore [bad-argument-type]
        result, source_codes = run_and_get_code(fn, *args, **kwargs)
    kernels: list[str] = []
    for code in source_codes:
        if config.cpp_wrapper and config.triton.autotune_at_compile_time is not True:
            # With lazy Triton kernel compilation, kernel sources are embedded
            # inside C++ R"TRITON(...)TRITON" raw strings.
            kernels.extend(re.findall(r'R"TRITON\((.*?)\)TRITON"', code, re.DOTALL))
        else:
            scraped = re.findall(r"'''.*?'''", code, re.DOTALL)
            kernels.extend(k[3:-3] if remove_quote else k for k in scraped)
    for sources in module_level.values():
        kernels.extend(sources)
    return result, kernels


def run_fw_bw_and_get_code(fn: Callable[..., Any]) -> tuple[Any, list[str]]:
    def run_with_backward() -> Any:
        result = fn()
        result.sum().backward()
        return result

    return run_and_get_code(run_with_backward)


def get_code(fn: Callable[P, _T], *args: P.args, **kwargs: P.kwargs) -> list[str]:
    """Get the inductor-generated code, but skip any actual compilation or running."""
    from .graph import GraphLowering

    source_codes: list[str] = []

    def save_output_code(code: str) -> None:
        source_codes.append(code)

    def patched_compile_to_module(self: GraphLowering) -> Any:
        class DummyModule:
            """This is empty to replace the generated triton module"""

            def __init__(self) -> None:
                pass

            def call(self, *args: Any, **kwargs: Any) -> None:
                # Don't do anything when called
                pass

        wrapper_code, kernel_code = (
            self.codegen_with_cpp_wrapper() if self.cpp_wrapper else self.codegen()
        )
        # Skip all the actual compiling.
        save_output_code(wrapper_code.value)
        if kernel_code:
            save_output_code(kernel_code.value)

        return DummyModule()

    with (
        mock.patch.object(
            GraphLowering, "compile_to_module", patched_compile_to_module
        ),
        mock.patch.object(GraphLowering, "save_output_code", save_output_code),
    ):
        torch._dynamo.reset()
        # Note the return here is None
        _ = fn(*args, **kwargs)

    return source_codes


def get_triton_code(fn: Callable[P, _T], *args: P.args, **kwargs: P.kwargs) -> str:
    # pyrefly: ignore [bad-argument-type]
    source_codes = get_code(fn, *args, **kwargs)
    # Can have two outputs if backwards was eagerly compiled
    if not (1 <= len(source_codes) <= 2):
        raise AssertionError(
            f"expected one or two code outputs got {len(source_codes)}"
        )
    return source_codes[0]


def run_and_get_triton_code(
    fn: Callable[P, _T], *args: P.args, **kwargs: P.kwargs
) -> str:
    # pyrefly: ignore [bad-argument-type]
    _, source_codes = run_and_get_code(fn, *args, **kwargs)
    # Can have two outputs if backwards was eagerly compiled
    if not (1 <= len(source_codes) <= 2):
        raise AssertionError(
            f"expected one or two code outputs got {len(source_codes)}"
        )
    return source_codes[0]


def run_and_get_graph_lowering(
    fn: Callable[P, _T], *args: P.args, **kwargs: P.kwargs
) -> tuple[Any, list[GraphLowering]]:
    from torch._inductor.graph import GraphLowering
    from torch._inductor.output_code import CompiledFxGraph

    real_init = CompiledFxGraph.__init__
    graph_lowerings = []

    def fake_init(*args: Any, **kwargs: Any) -> None:
        real_init(*args, **kwargs)
        graph = args[2]
        if not isinstance(graph, GraphLowering):
            raise AssertionError(f"Expected GraphLowering, got {type(graph)}")
        graph_lowerings.append(graph)

    with mock.patch.object(CompiledFxGraph, "__init__", fake_init):
        result = fn(*args, **kwargs)

    return result, graph_lowerings


@contextlib.contextmanager
def override_lowering(
    aten_op: Callable[..., Any], override_fn: Callable[..., Any]
) -> Iterator[None]:
    """
    Override the lowering of aten_op with override_fn.
    The first argument of override_fn is the original lowering fn.
    """
    from torch._inductor import lowering

    orig_fn = lowering.lowerings[aten_op]
    try:
        lowering.lowerings[aten_op] = functools.partial(override_fn, orig_fn)
        yield
    finally:
        lowering.lowerings[aten_op] = orig_fn


def add_scheduler_init_hook(
    pre_fn: Callable[..., Any], post_fn: Callable[..., Any] | None = None
) -> Any:
    """
    Add hook functions to be called at the beginning and end of Scheduler.__init__.
    Used for unit tests.
    """
    from torch._inductor.scheduler import Scheduler

    orig_fn = Scheduler.__init__

    def wrapper(scheduler: Any, nodes: Any) -> Any:
        pre_fn(scheduler, nodes)
        out = orig_fn(scheduler, nodes)
        if post_fn:
            post_fn(scheduler, nodes)
        return out

    return unittest.mock.patch.object(Scheduler, "__init__", wrapper)


def developer_warning(msg: str) -> None:
    """
    Warnings that will be actionable for PyTorch developers, but not
    end users.  Allows us to easily disable them in stable releases but
    keep them on for nightly builds.
    """
    if config.developer_warnings:
        log.warning(msg)
    else:
        log.info(msg)


def get_benchmark_name() -> str | None:
    """
    An experimental API used only when config.benchmark_kernel is true.

    The benchmark name is only available at codegen time. So we can not
    directly call it in benchmark_all_kernels which is run after codegen.

    The function assumes the argument after --only is the benchmark name.
    It works for torchbench.py/hugginface.py/timm_models.py. But for ad-hoc
    scripts, this function may return None.

    There are 2 flavors of --only argument we need to handle:
    1. --only model_name
    2. --only=model_name
    """
    try:
        idx = sys.argv.index("--only")
        if (
            idx + 1 < len(sys.argv)
            and len(sys.argv[idx + 1]) > 0
            and sys.argv[idx + 1][0] != "-"
        ):
            return sys.argv[idx + 1]
    except ValueError:
        pass

    for arg in sys.argv:
        if arg.startswith("--only="):
            return arg[len("--only=") :]

    return None


def is_ones(items: Sequence[Any]) -> bool:
    return all(x == 1 for x in items)


def is_zeros(items: Sequence[Any]) -> bool:
    return all(x == 0 for x in items)


def is_cpu_device(inputs: Sequence[torch.Tensor]) -> bool:
    return all(
        item.device == torch.device("cpu")
        for item in inputs
        if isinstance(item, torch.Tensor)
    )


def get_sympy_Expr_dtype(val: sympy.Expr) -> torch.dtype:
    if not isinstance(val, sympy.Expr):
        raise AssertionError("only support sympy.Expr as input to get_sympy_Expr_dtype")
    if val.is_integer:  # type: ignore[attr-defined]
        return torch.int64
    else:
        return torch.float64


@contextlib.contextmanager
def maybe_profile(should_profile: bool, *args: Any, **kwargs: Any) -> Iterator[Any]:
    if should_profile:
        with torch.profiler.profile(*args, **kwargs) as p:
            yield p
    else:
        yield


def parallel_num_threads() -> int:
    threads = config.cpp.threads
    if threads < 1:
        threads = torch.get_num_threads()
    return threads


def fp32_matmul_precision_key() -> str:
    # Read per-backend fp32 precision instead of
    # torch.get_float32_matmul_precision(), which raises if the legacy and
    # per-backend APIs have been mixed.
    getter = torch._C._get_fp32_precision_getter
    return f"cuda:{getter('cuda', 'matmul')},mkldnn:{getter('mkldnn', 'matmul')}"


@functools.cache
def get_backend_num_stages() -> int:
    from .runtime.triton_helpers import get_backend_options

    options = get_backend_options()
    return options.get("num_stages", 2 if torch.version.hip else 3)


@functools.cache
def _get_device_tflops(
    dtype: torch.dtype, device: torch.device, is_tf32: bool
) -> float:
    device_info_key = _get_device_info_key(device)
    ds_tops = (
        datasheet_tops(dtype, is_tf32=is_tf32, device_name=device_info_key)
        if device_info_key is not None
        else None
    )
    if ds_tops is not None:
        return ds_tops

    if device.type != "cuda" or not torch.cuda.is_available():
        log.warning(
            "get_device_tflops: no Triton fallback available for %s. "
            "Returning 0.0; roofline estimates will use memory bandwidth only.",
            device,
        )
        return 0.0

    from triton.testing import get_max_simd_tflops, get_max_tensorcore_tflops

    device_idx = device.index
    if device_idx is None:
        log.warning("get_device_tflops requires a concrete CUDA device; returning 0.0")
        return 0.0
    try:
        SM80OrLater = torch.cuda.get_device_capability(device_idx) >= (8, 0)
    except (AssertionError, IndexError, RuntimeError, ValueError):
        log.warning(
            "Unable to query CUDA capability for %s; returning 0.0 TFLOPS",
            device,
            exc_info=True,
        )
        return 0.0

    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise AssertionError(
            f"Expected dtype to be float16, bfloat16, or float32, got {dtype}"
        )

    if inspect.signature(get_max_simd_tflops).parameters.get("clock_rate"):
        # Triton API change in https://github.com/triton-lang/triton/pull/2293
        from torch._utils_internal import max_clock_rate

        # Triton's tflops helpers are dimensioned in kHz; max_clock_rate is MHz.
        sm_clock = max_clock_rate(device_idx) * 1e3
        if dtype in (torch.float16, torch.bfloat16) and SM80OrLater:
            return get_max_tensorcore_tflops(dtype, sm_clock, device_idx)

        if is_tf32:
            return get_max_tensorcore_tflops(torch.float32, sm_clock, device_idx)
        else:
            return get_max_simd_tflops(torch.float32, sm_clock, device_idx)
    else:
        if dtype in (torch.float16, torch.bfloat16) and SM80OrLater:
            return get_max_tensorcore_tflops(dtype)

        if is_tf32:
            return get_max_tensorcore_tflops(torch.float32)
        else:
            return get_max_simd_tflops(torch.float32)


def get_device_tflops(
    dtype: torch.dtype, device: torch.device | str | None = None
) -> float:
    """
    Return peak compute throughput without assuming a CUDA device.

    Prefer registered or built-in device information. Devices exposed through
    PyTorch's ``cuda`` device type, including ROCm, retain the existing Triton
    fallback; other devices without registered information return zero.
    """
    resolved_device = (
        torch.device(device) if device is not None else _current_accelerator_device()
    )
    if resolved_device is None:
        log.warning("No accelerator available for TFLOPS estimation")
        return 0.0
    try:
        resolved_device = decode_device(resolved_device)
    except (AssertionError, IndexError, RuntimeError, ValueError):
        log.warning(
            "Unable to resolve a device index for %s; returning 0.0 TFLOPS",
            resolved_device,
            exc_info=True,
        )
        return 0.0
    # TF32 can be toggled at runtime, so it must be part of the cache key.
    is_tf32 = False
    if resolved_device.type == "cuda":
        is_tf32 = torch.backends.cuda.matmul.fp32_precision == "tf32"
    elif resolved_device.type == "xpu":
        is_tf32 = bool(torch.backends.mkldnn.allow_tf32)
    return _get_device_tflops(dtype, resolved_device, is_tf32)


def _current_accelerator_device() -> torch.device | None:
    accelerator = torch.accelerator.current_accelerator(check_available=True)
    if accelerator is None:
        return None
    return torch.device(accelerator.type, torch.accelerator.current_device_index())


def _get_device_info_key(device: torch.device) -> str | None:
    try:
        properties = get_interface_for_device(device).Worker.get_device_properties(
            device
        )
    except (AssertionError, IndexError, RuntimeError, ValueError):
        log.debug("Unable to query properties for %s", device, exc_info=True)
        return None
    if isinstance(properties, Mapping):
        name = properties.get("arch")
        if not isinstance(name, str):
            name = properties.get("name")
    else:
        name = getattr(properties, "name", None)
    return name if isinstance(name, str) else None


@functools.cache
def _get_device_dram_gbps(device: torch.device) -> float | None:
    device_info_key = _get_device_info_key(device)
    ds_bw = (
        datasheet_dram_bw_gbs(device_info_key) if device_info_key is not None else None
    )
    if ds_bw is not None:
        return ds_bw

    if device.type in ("cuda", "xpu"):
        from triton.testing import get_dram_gbps

        return get_dram_gbps(device.index)

    log.warning(
        "No DRAM bandwidth estimate available for %s (reported key: %s); "
        "returning None",
        device,
        device_info_key or "unknown",
    )
    return None


def get_device_dram_gbps(device: torch.device | str | None = None) -> float | None:
    """
    Return DRAM bandwidth in GB/s without assuming a CUDA device.

    Prefer a registered datasheet entry. CUDA and XPU retain the Triton
    fallback; other unknown accelerators return None.
    """
    resolved_device = (
        torch.device(device) if device is not None else _current_accelerator_device()
    )
    if resolved_device is None:
        log.warning("No accelerator available for DRAM bandwidth estimation")
        return None
    return _get_device_dram_gbps(resolved_device)


@functools.cache
def get_gpu_dram_gbps() -> float:
    ds_bw = datasheet_dram_bw_gbs()
    if ds_bw is not None:
        return ds_bw

    from triton.testing import get_dram_gbps

    return get_dram_gbps()


def get_gpu_shared_memory() -> int:
    from triton.runtime import driver

    return driver.active.utils.get_device_properties(0).get("max_shared_mem", 0)


def get_max_numwarps() -> int:
    if torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
        props = DeviceProperties.create(device)
        warp_size = props.warp_size_or_default
        max_threads_per_block = props.max_threads_per_block
        if max_threads_per_block is None:
            raise AssertionError("expected max_threads_per_block to be set")
        return max_threads_per_block // warp_size

    log.debug("CUDA is not available; defaulting max num warps to 32")
    return 32


def is_welford_reduction(reduction_type: str) -> bool:
    return reduction_type.startswith("welford")


def reduction_num_outputs(reduction_type: str) -> int:
    if is_welford_reduction(reduction_type):
        return 3
    elif reduction_type in (
        "argmax_with_value",
        "argmin_with_value",
        "online_softmax_reduce",
    ):
        return 2
    else:
        return 1


def is_linux() -> bool:
    return platform.system() == "Linux"


def is_windows() -> bool:
    return sys.platform == "win32"


def has_free_symbols(itr: Iterable[object]) -> bool:
    return any(isinstance(x, sympy.Expr) and not x.is_number for x in itr)


def is_dynamic(*args: object) -> bool:
    from . import ir

    for t in args:
        if isinstance(
            t, (ir.TensorBox, ir.StorageBox, ir.BaseView, ir.ComputedBuffer, ir.Buffer)
        ):
            if has_free_symbols(t.maybe_get_size() or ()) or has_free_symbols(
                t.maybe_get_stride_hint() or ()
            ):
                return True
        elif not isinstance(t, ir.IRNode):
            continue
        else:
            raise TypeError(f"unexpected type for is_dynamic {type(t)}")

    return False


# Placeholder strings used in triton codegen.
class Placeholder(enum.Enum):
    # The placeholder for the actual name of a triton kernel.
    # e.g. for "def triton_" it would be "triton_"
    KERNEL_NAME = "KERNEL_NAME"

    # The descriptive name of the triton kernel; when unique_kernel_names = False, this
    # placeholder will be replaced with a string with more information.
    DESCRIPTIVE_NAME = "DESCRIPTIVE_NAME"


def pass_execution_and_save(
    func: Callable[..., Any], gm: GraphModule, inp: Sequence[Any], msg: str
) -> None:
    from .pattern_matcher import stable_topological_sort

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
    ) as f:
        before_io = io.StringIO()
        after_io = io.StringIO()
        ShapeProp(gm=gm, fake_mode=detect_fake_mode(inp)).propagate(*inp)
        print(f"Before:\n{gm.graph}", file=f)
        print(gm.graph, file=before_io)
        start_time = datetime.now()
        with GraphTransformObserver(gm, msg):
            func(gm.graph)
        time_elapsed = datetime.now() - start_time
        # recompile graph
        stable_topological_sort(gm.graph)
        gm.graph.lint()
        gm.recompile()

        print(f"After:\n{gm.graph}", file=f)
        print(gm.graph, file=after_io)
        t = before_io.getvalue() == after_io.getvalue()
        log.info(
            "%s, save before/after graph to %s, graph before/after are the same = %s, time elapsed = %s",
            msg,
            f.name,
            t,
            time_elapsed,
        )


def is_multi_outputs_template(input_buf: Buffer | Operation | None) -> bool:
    """
    Check if input buffer is a multi-outputs template buffer
    """
    from . import ir

    return (
        isinstance(input_buf, ir.TemplateBuffer)
        and input_buf.is_multi_outputs_template()
    )


def is_output_of_multi_outputs_template(
    input_buf: Buffer | Operation | None,
) -> bool:
    """
    Check if input buffer is a output of multi-outputs template buffer
    """
    from . import ir

    return (
        isinstance(input_buf, ir.MultiOutput)
        and len(input_buf.inputs) == 1
        and is_multi_outputs_template(input_buf.inputs[0])  # type: ignore[arg-type]
    )


def get_collective_config(node: torch.fx.Node) -> dict[str, Any] | None:
    """A functional collective's per-collective configuration, if any."""
    target = node.target
    if (
        not isinstance(target, torch._ops.OpOverload)
        or target.namespace != "_c10d_functional"
    ):
        return None
    for index, arg in enumerate(target._schema.arguments):
        if arg.name == "config":
            if index < len(node.args):
                return node.args[index]  # type: ignore[return-value]
            return node.kwargs.get("config")  # type: ignore[return-value]
    return None


def _config_value_key(value: Any) -> Any:
    # Types are part of the key so 1, 1.0 and True stay distinct.
    if isinstance(value, dict):
        return (
            dict,
            tuple(sorted((k, _config_value_key(v)) for k, v in value.items())),
        )
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(_config_value_key(v) for v in value))
    return (type(value), value)


def collective_config_value_key(config: dict[str, Any] | None) -> Any:
    """A hashable form of a collective configuration."""
    return None if config is None else _config_value_key(config)


def collective_config_key(node: torch.fx.Node) -> Any:
    """A hashable form of the collective's configuration."""
    return collective_config_value_key(get_collective_config(node))


def is_collective(
    node: Node | Operation | None,
    op: torch._ops.OperatorBase | None = None,
) -> bool:
    if node is None:
        return False

    from . import ir

    return (
        isinstance(node, ir._CollectiveKernel)
        and not isinstance(node, ir._WaitKernel)
        and (op is None or node.op_overload is op)
    ) or (
        # TODO: this is a temporary solution to ensure that we can identify torchrec's
        # communication ops. But in order to allow better communication and computation
        # overlap, torchrec's communication ops should be not used.
        type(node) is ir.FallbackKernel
        and (
            # NOTE: the `hasattr()` check is to bypass errors such as the following:
            # AttributeError: '_OpNamespace' 'torchrec' object has no attribute 'all_to_all_single'
            (
                hasattr(torch.ops.torchrec, "all_to_all_single")
                and node.op_overload == torch.ops.torchrec.all_to_all_single.default
            )
            or (
                hasattr(torch.ops.torchrec, "all_gather_into_tensor")
                and node.op_overload
                == torch.ops.torchrec.all_gather_into_tensor.default
            )
            or (
                hasattr(torch.ops.torchrec, "reduce_scatter_tensor")
                and node.op_overload == torch.ops.torchrec.reduce_scatter_tensor.default
            )
        )
    )


def is_wait(node: IRNode | Operation | None) -> bool:
    from . import ir

    return type(node) is ir._WaitKernel


def contains_collective(
    snode: BaseSchedulerNode,
    filter_fn: Callable[[BaseSchedulerNode], bool] | None = None,
) -> bool:
    from torch._inductor.scheduler import GroupedSchedulerNode

    if isinstance(snode, GroupedSchedulerNode):
        return any(contains_collective(x) for x in snode.snodes)

    return is_collective(snode.node) and (filter_fn is None or filter_fn(snode))


def contains_wait(snode: BaseSchedulerNode) -> bool:
    from torch._inductor.scheduler import GroupedSchedulerNode

    if isinstance(snode, GroupedSchedulerNode):
        return any(contains_wait(x) for x in snode.snodes)
    else:
        return is_wait(snode.node)


def is_fallback_op(
    node: Operation | None,
    op: torch._ops.OpOverload | Collection[torch._ops.OpOverload],
) -> bool:
    from . import ir

    if isinstance(op, torch._ops.OpOverload):
        op = [op]
    return isinstance(node, ir.FallbackKernel) and node.op_overload in op


def buf_name_to_fused_snode(
    buf_name: str, name_to_buf: dict[str, Any], name_to_fused_node: dict[str, Any]
) -> Any:
    return name_to_fused_node[name_to_buf[buf_name].defining_op.get_name()]


def find_recursive_deps_of_node(
    snode: BaseSchedulerNode,
    collected_node_set: MutableSet[BaseSchedulerNode],
    name_to_buf: dict[str, SchedulerBuffer],
    name_to_fused_node: dict[str, BaseSchedulerNode],
    criteria_cb: Callable[[Any], bool] = lambda snode: False,
) -> None:
    if criteria_cb(snode):
        return
    collected_node_set.add(snode)
    for dep in snode.unmet_dependencies:
        defining_op_for_dep = buf_name_to_fused_snode(
            dep.name, name_to_buf, name_to_fused_node
        )
        if defining_op_for_dep in collected_node_set:
            continue
        find_recursive_deps_of_node(
            defining_op_for_dep,
            collected_node_set,
            name_to_buf,
            name_to_fused_node,
            criteria_cb=criteria_cb,
        )


def find_recursive_users_of_node(
    snode: BaseSchedulerNode,
    collected_node_set: MutableSet[BaseSchedulerNode],
    name_to_buf: dict[str, SchedulerBuffer],
    name_to_fused_node: dict[str, BaseSchedulerNode],
    criteria_cb: Callable[[Any], bool] = lambda snode: False,
) -> None:
    if criteria_cb(snode):
        return
    collected_node_set.add(snode)
    for o in snode.get_outputs():
        for user in o.users:
            if user.node is None:
                raise AssertionError("user.node is None in collect_defined_kernels")
            if user.node.get_name() == "OUTPUT":
                continue
            if user.node.get_name() not in name_to_fused_node:
                continue
            user_op = name_to_fused_node[user.node.get_name()]
            if user_op in collected_node_set:
                continue
            find_recursive_users_of_node(
                user_op,
                collected_node_set,
                name_to_buf,
                name_to_fused_node,
                criteria_cb=criteria_cb,
            )


def num_fw_fixed_arguments(dynamo_gm_num_inputs: int, aot_fw_gm_num_inputs: int) -> int:
    "Computes the number of inputs to the aot fw graph which have fixed addresses (params and buffers)"
    num_rng_seed_offset_inputs = (
        2 if torch._functorch.config.functionalize_rng_ops else 0
    )
    # AOT won't lift any parameters if we're inlining NN Modules
    # however desugaring subclasses will still add arguments
    # resulted in extra fixed inputs https://github.com/pytorch/pytorch/issues/130502
    return aot_fw_gm_num_inputs - dynamo_gm_num_inputs - num_rng_seed_offset_inputs


def count_tangents(fx_g: torch.fx.GraphModule) -> int:
    """
    Infers which inputs are static for a backwards graph
    """

    def is_saved_tensor(x: Node) -> bool:
        return (
            "tangents" not in x.name
            and "bwd_seed" not in x.name
            and "bwd_base_offset" not in x.name
            and "bwd_rng_state" not in x.name
        )

    arg_count = 0
    static_arg_idxs = []
    for n in fx_g.graph.nodes:
        if n.op == "placeholder":
            if is_saved_tensor(n):
                static_arg_idxs.append(arg_count)
            arg_count += 1

    if static_arg_idxs != list(range(len(static_arg_idxs))):
        raise AssertionError(
            f"Expected static_arg_idxs to be contiguous from 0, got {static_arg_idxs}"
        )
    return len(static_arg_idxs)


def get_static_bw_input_idxs(fx_g: torch.fx.GraphModule) -> list[int]:
    """
    Returns indices of backward graph inputs that are always at fixed
    addresses: primals (parameters/buffers/user inputs saved for backward).
    Excludes saved activations which may not be at fixed addresses when
    the forward is partitioned for CUDA graphs.
    """
    static_idxs = []
    for idx, n in enumerate(fx_g.graph.nodes):
        if n.op != "placeholder":
            break
        if n.name.startswith("primals_"):
            static_idxs.append(idx)
    return static_idxs


@dataclasses.dataclass
class BoxedBool:
    value: bool

    def __bool__(self) -> bool:
        return self.value

    @staticmethod
    def disable(obj: Any) -> BoxedBool | bool:
        if isinstance(obj, BoxedBool):
            obj.value = False
            return obj
        return False


@contextlib.contextmanager
def collect_defined_kernels(kernel_list: list[str]) -> Iterator[None]:
    from .codegen.wrapper import PythonWrapperCodegen

    orig_define_kernel = PythonWrapperCodegen.define_kernel

    def define_kernel(
        self: PythonWrapperCodegen,
        kernel_name: str,
        kernel_code: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        kernel_list.append(kernel_code)
        return orig_define_kernel(self, kernel_name, kernel_code, *args, **kwargs)

    with mock.patch.object(PythonWrapperCodegen, "define_kernel", define_kernel):
        yield


def get_cloned_parameter_buffer_name(name: str) -> str:
    return name + "__original__"


def is_gpu(device: str | None) -> bool:
    return device in GPU_TYPES


def is_rocm() -> bool:
    """Check if we're running on ROCm/HIP platform."""
    return torch.version.hip is not None


@functools.lru_cache(None)
def _triton_supported_fp8_dtypes(
    backend_name: str, arch: int | str, warp_size: int
) -> tuple[str, ...] | None:
    if not has_triton_package():
        return None

    try:
        from triton.backends.compiler import GPUTarget
        from triton.compiler.compiler import make_backend

        # This is the same option Triton checks when lowering tl.float8* types.
        target = GPUTarget(backend_name, arch, warp_size)
        options = make_backend(target).parse_options({})
    except (AttributeError, ImportError, KeyError, TypeError):
        return None

    supported_fp8_dtypes = getattr(options, "supported_fp8_dtypes", None)
    if supported_fp8_dtypes is None:
        return None
    return tuple(supported_fp8_dtypes)


def is_triton_fp8_dtype_supported(
    dtype: torch.dtype,
    device: torch.device | str | None = None,
    *,
    triton_backend: str | None = None,
    triton_arch: int | str | None = None,
    warp_size: int | None = None,
) -> bool:
    if dtype not in TRITON_FLOAT8_DTYPES:
        return True

    triton_dtype = _type_of(dtype).removeprefix("*")

    if triton_backend is None:
        if device is None:
            return True
        device = torch.device(device)
        if device.type != "cuda":
            return True
        if not torch.cuda.is_available():
            return True

        device_index = device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(device_index)
        if is_rocm():
            triton_backend = "hip"
            triton_arch = properties.gcnArchName.split(":")[0]
        else:
            triton_backend = "cuda"
            triton_arch = properties.major * 10 + properties.minor
        warp_size = getattr(properties, "warp_size", None)

    if triton_arch is None:
        raise ValueError("triton_arch must be provided with triton_backend")
    if warp_size is None:
        warp_size = 64 if triton_backend == "hip" else 32

    supported_fp8_dtypes = _triton_supported_fp8_dtypes(
        triton_backend, triton_arch, warp_size
    )
    if supported_fp8_dtypes is None:
        return True
    return triton_dtype in supported_fp8_dtypes


def device_need_guard(device: str) -> bool:
    if not is_gpu(device):
        return False
    # A GPU-class device still only needs stream guards if it exposes streams;
    # e.g. MPS is a GPU but does not, so it must be excluded here.
    return get_interface_for_device(device).exposes_streams()


def needs_fallback_due_to_atomic_add_limitations(dtype: torch.dtype) -> bool:
    if dtype == torch.bfloat16 and torch.version.hip:
        return True
    elif dtype == torch.bfloat16 and torch.cuda.is_available():
        return torch.cuda.get_device_capability() < (9, 0)
    elif dtype == torch.bfloat16 and torch.xpu.is_available():
        return True
    else:
        return dtype in (torch.int64, torch.bool)


def use_scatter_fallback(
    op_overload: torch._ops.OpOverload,
    reduction_type: str | None,
    self_dtype: torch.dtype,
    src_dtype: torch.dtype,
    src_device_type: str,
    src_is_tensor: bool,
) -> bool:
    if (
        op_overload.overloadpacket
        in (torch.ops.aten.scatter_reduce_, torch.ops.aten.scatter_reduce)
        and reduction_type is None
    ):
        return False

    reduce_ty = (
        "add" if op_overload.overloadpacket == torch.ops.aten.scatter_ else "sum"
    )

    return (
        reduction_type not in (None, reduce_ty)
        or (
            src_is_tensor
            and is_gpu(src_device_type)
            and needs_fallback_due_to_atomic_add_limitations(src_dtype)
        )
        or (
            op_overload.overloadpacket == torch.ops.aten.scatter_reduce_
            and reduction_type == "sum"
            and src_is_tensor
            and src_device_type == "cpu"
            and config.cpp.fallback_scatter_reduce_sum
            and (config.cpp.dynamic_threads or parallel_num_threads() != 1)
        )
        or (reduction_type == reduce_ty and self_dtype in (torch.bool, torch.int64))
        or torch.are_deterministic_algorithms_enabled()
    )


def dump_node_schedule(node_schedule: Sequence[BaseSchedulerNode]) -> None:
    """
    An API that can be used in pdb to dump a node_schedule.
    Right mainly dump the read/write dependencies but can add more as needed.
    """
    from torch._inductor.codegen.simd import DisableReduction, EnableReduction
    from torch._inductor.scheduler import SchedulerNode

    print(f"Node schedule with {len(node_schedule)} nodes")
    for idx, node in enumerate(node_schedule):
        print(f" {idx:3}:")
        # pyrefly: ignore [unnecessary-comparison]
        if node is EnableReduction:
            print("enable reduction")
        # pyrefly: ignore [unnecessary-comparison]
        elif node is DisableReduction:
            print("disable reduction")
        elif isinstance(node, SchedulerNode):
            is_red = node.is_reduction()
            print(f"{'red' if is_red else 'pw'} scheduler node")
            if is_red:
                if node.node is None:
                    raise AssertionError(
                        "SchedulerNode.node is None for reduction node"
                    )
                print(f"original reduction hint {node.node.data.reduction_hint}")  # type: ignore[attr-defined]
            print("ReadDep:")
            for dep in node.read_writes.reads:
                print(dep)
            print("WriteDep:")
            for dep in node.read_writes.writes:
                print(dep)
        else:
            raise RuntimeError(f"Unrecognized node type: {type(node)}")


def tensor_is_aligned(tensor: torch.Tensor) -> bool:
    # See Note: [Input Alignment handling in Inductor]
    # Right now, we don't try to guard on the alignment of the storage offset.
    # When this comment was written, non-symbolic storage_offsets are not guarded on
    # but symbolic storage_offsets are. For consistency, we suppress guard creation
    # upon performing this check: that ensures that we don't add recompiles when we
    # add this logic.
    from torch.fx.experimental.symbolic_shapes import statically_known_true

    return statically_known_true(
        (tensor.storage_offset() * get_dtype_size(tensor.dtype)) % GPU_ALIGN_BYTES == 0
    )


def should_assume_input_aligned(example_input: torch.Tensor) -> bool:
    # See Note: [Input Alignment handling in Inductor]

    # right now, we only care about alignment for cuda tensors.
    if not is_gpu(example_input.device.type):
        return False
    return config.assume_aligned_inputs or tensor_is_aligned(example_input)


def maybe_get_suppress_shape_guards_ctx() -> contextlib.AbstractContextManager[None]:
    # Try to get TracingContext.try_get().fake_mode.shape_env.suppress_guards()
    # If it's not available, return a nullcontext.

    # If we're dealing with cudagraphs, we might not have a tracing_context
    tracing_context = torch._guards.TracingContext.try_get()
    if not tracing_context:
        return contextlib.nullcontext()

    # In standalone inductor compile mode, we might not have a shape_env attached to the fake mode
    if not tracing_context.fake_mode or not tracing_context.fake_mode.shape_env:
        return contextlib.nullcontext()
    shape_env = tracing_context.fake_mode.shape_env
    return shape_env.suppress_guards()


def run_and_get_cpp_code(
    fn: Callable[P, _T], *args: P.args, **kwargs: P.kwargs
) -> tuple[_T, str]:
    # We use the patch context manager instead of using it as a decorator.
    # In this way, we can ensure that the attribute is patched and unpatched correctly
    # even if this run_and_get_cpp_code function is called multiple times.
    with unittest.mock.patch.object(config, "debug", True):
        torch._dynamo.reset()
        import io
        import logging

        log_capture_string = io.StringIO()
        ch = logging.StreamHandler(log_capture_string)
        from torch._inductor.codecache import output_code_log

        output_code_log.addHandler(ch)
        prev_level = output_code_log.level
        output_code_log.setLevel(logging.DEBUG)
        result = fn(*args, **kwargs)
        s = log_capture_string.getvalue()
        output_code_log.setLevel(prev_level)
        output_code_log.removeHandler(ch)
    return result, s


def strict_constraint_symbols(shape_env: ShapeEnv) -> OrderedSet[sympy.Symbol]:
    """Symbols of input dims under a strict user min/max (``mark_dynamic(min=, max=)``).

    The shape env doesn't record which ranges came from the user (a min-only
    ``min=2`` range equals the default), so read the constraints Dynamo kept in
    the tracing context; produce_guards raises if a guard narrows them.
    warn_only constraints (``maybe_mark_dynamic``) only log, so they're skipped.
    """
    from torch._dynamo.source import TensorProperty, TensorPropertySource
    from torch._guards import TracingContext
    from torch.fx.experimental.symbolic_shapes import (
        StatefulSymbolicContext,
        StrictMinMaxConstraint,
    )

    syms: OrderedSet[sympy.Symbol] = OrderedSet()
    tracing_context = TracingContext.try_get()
    if tracing_context is None:
        return syms
    for ctx in tracing_context.tensor_to_context.values():
        if not isinstance(ctx, StatefulSymbolicContext):
            continue
        for idx, constraint in enumerate(ctx.constraint_sizes or ()):
            if (
                not isinstance(constraint, StrictMinMaxConstraint)
                or constraint.warn_only
            ):
                continue
            name = TensorPropertySource(
                ctx.tensor_source, TensorProperty.SIZE, idx
            ).name
            if (sym := shape_env.source_to_var.get(name)) is not None:
                syms.update(shape_env.replace(sym).free_symbols)
    return syms


def has_strict_constraint(dims: Sequence[Any]) -> bool:
    """Whether any of dims depends on an input dim under a user min/max."""
    from torch._inductor.virtualized import V

    shape_env = V.graph.sizevars.shape_env
    free = OrderedSet(
        s for d in dims for s in shape_env.replace(sympy.sympify(d)).free_symbols
    )
    return bool(free) and any(s in free for s in strict_constraint_symbols(shape_env))


def shape_env_from_inputs(inputs: Sequence[InputType]) -> ShapeEnv | None:
    fake_mode = detect_fake_mode(inputs)

    # TODO(voz): It would be nice to enable this assert, but there are lots of tests that
    # pass in real inputs for now.
    # if len(inputs) > 0:
    # assert fake_mode is not None, breakpoint()

    if fake_mode is not None:
        return fake_mode.shape_env

    # When there are no tensor inputs, get shape_env from the first SymInt.
    for input in inputs:
        if isinstance(input, torch.SymInt):
            return input.node.shape_env

        # Check tensor sizes and strides for SymInt values
        if isinstance(input, torch.Tensor):
            for size in input.size():
                if isinstance(size, torch.SymInt):
                    return size.node.shape_env
            for stride in input.stride():
                if isinstance(stride, torch.SymInt):
                    return stride.node.shape_env

    # TODO(voz): Should we always have one anyway?
    return None


def align_inputs_from_check_idxs(
    model: Callable[[list[InputType]], _T],
    inputs_to_check: Sequence[int],
    mutated_input_idxs: OrderedSet[int],
) -> Callable[[list[InputType]], _T]:
    if len(inputs_to_check) == 0:
        return model

    def run(new_inputs: list[InputType]) -> Any:
        old_tensors, new_tensors = copy_misaligned_inputs(
            new_inputs, inputs_to_check, mutated_input_idxs
        )
        out = model(new_inputs)

        # If a mutated tensor was cloned to be aligned, we need to reflect back the mutation to the
        # original tensor.
        if len(old_tensors):
            torch._foreach_copy_(old_tensors, new_tensors)

        return out

    return run


def clone_preserve_strides(x: torch.Tensor) -> torch.Tensor:
    if 0 in x.size():
        # Short-circuits if the shape has no elements
        needed_size = 0
    else:
        needed_size = (
            sum((shape - 1) * stride for shape, stride in zip(x.size(), x.stride())) + 1
        )
    buffer = torch.as_strided(x, (needed_size,), (1,)).clone()
    return torch.as_strided(buffer, x.size(), x.stride())


def copy_misaligned_inputs(
    new_inputs: list[InputType],
    check_inputs_idxs: Sequence[int],
    return_pair_idxs: OrderedSet[int] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """
    Clones misaligned tensors which we inferred were aligned. Returns a tuple of [old_tensors], [new_tensors] for every
    cloned tensor which is in `return_pair_idxs`.
    """

    old_tensors: list[torch.Tensor] = []
    new_tensors: list[torch.Tensor] = []

    # hoist above loop because this is on the hot path
    ret_pair_defined = return_pair_idxs is not None
    for i in check_inputs_idxs:
        _inp = new_inputs[i]
        if not isinstance(_inp, torch.Tensor):
            raise AssertionError(f"Expected tensors only, but got: {type(_inp)}")
        if _inp.data_ptr() % ALIGNMENT:
            new_inputs[i] = clone_preserve_strides(_inp)

            if ret_pair_defined and i in return_pair_idxs:  # type: ignore[operator]
                old_tensors.append(_inp)
                new_tensors.append(new_inputs[i])  # type: ignore[arg-type]

    return old_tensors, new_tensors


def remove_unaligned_input_idxs(
    inputs: Sequence[InputType],
    static_input_idxs: Sequence[int],
) -> Sequence[int]:
    """
    We require all inputs to be aligned, so introduce a copy for any
    that aren't.
    """
    aligned_static_input_idxs = []
    for idx in static_input_idxs:
        input = inputs[idx]
        if isinstance(input, torch.Tensor) and (input.data_ptr() % ALIGNMENT) == 0:
            aligned_static_input_idxs.append(idx)
    if len(aligned_static_input_idxs) != len(static_input_idxs):
        return aligned_static_input_idxs
    return static_input_idxs


def expr_fits_within_32bit(e: sympy.Expr) -> bool:
    """Check if an expression fits within 32-bit integer range.

    NOTE: This function intentionally does not install guards. Callers are
    responsible for guarding (e.g. via check_leq) when they decide to use
    32-bit indexing based on this result.
    """
    from .virtualized import V

    int_max = torch.iinfo(torch.int32).max
    guarding_hint_or_throw = V.graph.sizevars.guarding_hint_or_throw
    has_guarding_hint = V.graph.sizevars.shape_env.has_guarding_hint

    if config.assume_32bit_indexing:
        V.graph.sizevars.check_leq(e, int_max)  # type: ignore[arg-type]
        return True

    # Allow for unhinted e as long as we can still statically prove
    # (e.g., via ValueRanges) that it is still in bounds
    if V.graph.sizevars.statically_known_true(e <= int_max):
        return True

    if config.avoid_32bit_indexing_guards:
        return False

    # AOTI doesn't guard on < 2**32, so checking hints isn't a viable option,
    # in case the hinted value is < 2**32, but the allowed range is larger.
    # However, to prevent possible perf regressions on pre-existing AOTI models
    # which don't set an upper bound on the valid range, we'll skip the check.
    # To recap:
    # - If using AOTI:
    #   - If allowed range has no upper bound, then check the hint to determine
    #       whether this fits in int32
    #   - If allowed range does have an upper bound, then obey the upper bound
    #       (check whether upper bound < int32_max) without checking the hint.

    if V.aot_compilation:
        # check whether value has an upper bound (1e20 is > INT64_MAX, assume
        # there is no upper bound if it can be larger than 1e20)
        if V.graph.sizevars.statically_known_true(e < 1e20):
            # if so, then assume int_max < upper bound < inf
            # so this could potentially have int64 values
            return False

    # Otherwise, the hint MUST exist and be in range
    return has_guarding_hint(e) and guarding_hint_or_throw(e) <= int_max


def set_tracing_context_output_strides(
    example_inputs: Sequence[Any], compiled_graph: CompiledFxGraph
) -> None:
    # Return the output strides to the caller via TracingContext
    context = torch._guards.TracingContext.try_get()
    if context is not None and context.output_strides is not None:
        if len(context.output_strides) != 0:
            raise AssertionError(
                f"Expected empty output_strides, got length {len(context.output_strides)}"
            )
        shape_env = shape_env_from_inputs(example_inputs)
        if compiled_graph.output_strides is None:
            raise AssertionError("compiled_graph.output_strides is None")
        for exprs in compiled_graph.output_strides:
            if exprs is None:
                context.output_strides.append(None)
            else:

                def map_expr(e: Any) -> float | int | SymInt | SymFloat | SymBool:
                    if shape_env is None:
                        return int(e)
                    # Keep the stride symbolic. Collapsing it to the current
                    # hint would freeze that hint into the backward graph's
                    # saved-activation placeholder.
                    return shape_env.deserialize_symexpr(e)

                context.output_strides.append(
                    tuple(map_expr(e) for e in exprs)  # type: ignore[misc]
                )


def should_use_remote_fx_graph_cache() -> bool:
    if config.fx_graph_remote_cache is not None:
        return config.fx_graph_remote_cache
    if not config.is_fbcode():
        return False

    if torch._utils_internal.is_fb_unit_test():
        return False

    try:
        from torch._inductor.fb.remote_cache import REMOTE_CACHE_VERSION
    except ModuleNotFoundError:
        return False

    return REMOTE_CACHE_VERSION >= torch._utils_internal.justknobs_getval_int(
        "pytorch/remote_cache:fx_graph_memcache_version"
    )


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", name)


# correct cases where Triton types names don't match PyTorch
_triton_type_mapping = {
    "tl.bool": "tl.int1",
    "tl.float8_e4m3fn": "tl.float8e4nv",
    "tl.float8_e5m2": "tl.float8e5",
    "tl.float8_e4m3fnuz": "tl.float8e4b8",
    "tl.float8_e5m2fnuz": "tl.float8e5b16",
    # TODO: remove when support is added in triton
    # https://github.com/triton-lang/triton/issues/6054
    "tl.float8_e8m0fnu": "tl.uint8",
    "tl.float8_e5m3fnu": "tl.uint8",
    "tl.float4_e2m1fn_x2": "tl.uint8",
}
_torch_triton_mapping = {v: k for k, v in _triton_type_mapping.items()}


_triton_type_re = re.compile(r"^.*[.]")


def triton_type(dtype: torch.dtype) -> str:
    """Convert torch.dtype to triton type"""
    triton_type_name = _triton_type_re.sub("tl.", str(dtype))
    return _triton_type_mapping.get(triton_type_name, triton_type_name)


def triton_type_to_torch(dtype: str) -> torch.dtype:
    adjusted_type = _torch_triton_mapping.get(dtype, dtype)
    type_name = adjusted_type.replace("tl.", "")
    out_dtype = getattr(torch, type_name)
    if not isinstance(out_dtype, torch.dtype):
        raise AssertionError(f"Expected torch.dtype, got {type(out_dtype)}")
    return out_dtype


def is_same_tensor(data: torch.Tensor, value: torch.Tensor) -> bool:
    return (
        not data.is_mkldnn  # type: ignore[bad-return]
        and data.size() == value.size()
        and data.stride() == value.stride()
        and data.dtype == value.dtype
        and data.device == value.device
        and data.untyped_storage().data_ptr() == value.untyped_storage().data_ptr()
        and data.storage_offset() == value.storage_offset()
    )


def is_same_mkldnn_tensor(data: torch.Tensor, value: torch.Tensor) -> bool:
    return (
        data.is_mkldnn
        and data.size() == value.size()
        and data.dtype == value.dtype
        and data.device == value.device
        and torch.ops.mkldnn.data_ptr(data) == torch.ops.mkldnn.data_ptr(value)
    )


@functools.cache
def boolean_ops() -> tuple[str, ...]:
    return (
        "isinf",
        "isnan",
        "logical_not",
        "logical_and",
        "signbit",
        "and_",
        "le",
        "lt",
        "ge",
        "gt",
        "eq",
        "ne",
        "or_",  # TODO should remove this op
        "xor",
    )


@dataclasses.dataclass
class OpDtypeRule:
    type_promotion_kind: ELEMENTWISE_TYPE_PROMOTION_KIND
    override_return_dtype: torch.dtype | None


op_dtype_propagation_rules: dict[str, OpDtypeRule] = {}


def register_op_dtype_propagation_rules(
    name: str,
    type_promotion_kind: ELEMENTWISE_TYPE_PROMOTION_KIND,
    override_return_dtype: torch.dtype | None,
) -> None:
    op_dtype_propagation_rules[name] = OpDtypeRule(
        type_promotion_kind, override_return_dtype
    )


op_requires_libdevice_fp64: OrderedSet[str] = OrderedSet()


def register_op_requires_libdevice_fp64(name: str) -> None:
    op_requires_libdevice_fp64.add(name)


def get_current_backend(device_type: str | None = None) -> str:
    from torch._inductor.virtualized import V

    if not device_type:
        device_type = V.graph.get_current_device_or_throw().type
    if device_type == "cpu":
        return config.cpu_backend
    elif device_type == "mps":
        return "mps"
    elif device_type == "xpu":
        return config.xpu_backend
    elif device_type == "tpu":
        return config.tpu_backend
    else:
        return config.cuda_backend


def device_supports_fp64(device: torch.device | None) -> bool:
    """Check if the given device supports float64."""
    if device is not None and device.type == "xpu":
        return torch.xpu.get_device_properties(device).has_fp64
    return True


def upcast_compute_type(dtype: torch.dtype) -> torch.dtype:
    """Maybe upcast [b]float16 to float32"""
    if (
        dtype in (torch.float16, torch.bfloat16)
        and config.triton.codegen_upcast_to_fp32
    ):
        if get_current_backend() == "triton":
            return torch.float32
        from .codegen.common import BackendFeature
        from .virtualized import V

        device = V.graph.get_current_device_or_throw()
        if V.graph.has_feature(device, BackendFeature.UPCAST_TO_FP32):
            return torch.float32
    return dtype


KeyType = TypeVar("KeyType")
ValType = TypeVar("ValType")


class ScopedDict(MutableMapping[KeyType, ValType]):
    """
    A dictionary-like object that allows for scoped updates. It maintains
    an original dictionary and a set of new items that can override
    the original items within the scope.  The original dictionary is
    unmodified.
    """

    def __init__(self, original_dict: Mapping[KeyType, ValType]):
        self.original_dict = original_dict
        self.new_items: dict[KeyType, ValType] = {}

    def __getitem__(self, key: KeyType) -> ValType:
        if key in self.new_items:
            return self.new_items[key]
        return self.original_dict[key]

    def __setitem__(self, key: KeyType, value: ValType) -> None:
        self.new_items[key] = value

    def __contains__(self, key: object) -> bool:
        return key in self.new_items or key in self.original_dict

    def get(self, key: KeyType, default: ValType | None = None) -> ValType | None:  # type: ignore[override]
        if key in self.new_items:
            return self.new_items[key]
        return self.original_dict.get(key, default)

    def __len__(self) -> int:
        n = len(self.original_dict)
        for k in self.new_items:
            if k not in self.original_dict:
                n += 1
        return n

    def __iter__(self) -> Iterator[KeyType]:
        yield from self.original_dict
        for k in self.new_items:
            if k not in self.original_dict:
                yield k

    def __bool__(self) -> bool:
        return bool(self.original_dict or self.new_items)

    def __delitem__(self, key: KeyType) -> None:
        raise NotImplementedError


@dataclass_transform(frozen_default=True)
def ir_dataclass(cls: type[Any] | None = None, /, *, frozen: bool = True) -> Any:
    def wrap(cls: _T) -> _T:
        return dataclasses.dataclass(cls, kw_only=True, frozen=frozen)  # type: ignore[call-overload]

    if cls is None:
        return wrap
    return wrap(cls)


def get_donated_idxs() -> list[int] | None:
    tracing_context = torch._guards.TracingContext.try_get()
    if tracing_context is not None and tracing_context.fw_metadata:
        return tracing_context.fw_metadata.bw_donated_idxs
    return None


class TritonAttrsDescriptorVersion(enum.Enum):
    V0_NO_TRITON = 0
    V1_COMPILER = 1  # triton.compiler.compiler.AttrsDescriptor
    V2_BACKENDS = 2  # triton.backends.compiler.AttrsDescriptor
    V3_BACKENDS_TUPLE = (
        3  # triton.backends.compiler.AttrsDescriptor, but with tuple support
    )
    V4_DICT = 4  # a raw dict


@functools.cache
def get_triton_attrs_descriptor_version() -> TritonAttrsDescriptorVersion:
    if importlib.util.find_spec("triton") is None:
        return TritonAttrsDescriptorVersion.V0_NO_TRITON

    import triton.backends.compiler
    import triton.compiler.compiler

    if hasattr(triton.backends.compiler, "AttrsDescriptor"):
        # Triton 3.2.0
        # AttrsDescriptor was moved from triton.compiler.compiler to triton.backends.compiler.
        # AttrsDescriptor and its serialization format were also changed.

        # TODO: implement V3_BACKENDS_TUPLE
        # On Dec 9, 2024, tuple support (triton #5220) was implemented and breaks handling.
        # We don't have a way to detect this (and haven't implemented this version)
        return TritonAttrsDescriptorVersion.V2_BACKENDS
    elif hasattr(triton.compiler.compiler, "AttrsDescriptor"):
        # Triton 3.0.0
        return TritonAttrsDescriptorVersion.V1_COMPILER
    else:
        # After Jan 1, 2025
        # AttrsDescriptor was removed and replaced with a raw dict.
        return TritonAttrsDescriptorVersion.V4_DICT


def triton_version_uses_attrs_dict() -> bool:
    return get_triton_attrs_descriptor_version() == TritonAttrsDescriptorVersion.V4_DICT


def get_op_names(op: torch._ops.OperatorBase) -> tuple[str, str]:
    op_overload_packet_name: str = op.name()
    op_overload_name = (
        f"{op_overload_packet_name}.{op._overloadname}"
        if isinstance(op, torch._ops.OpOverload)
        else op_overload_packet_name
    )
    return op_overload_packet_name, op_overload_name


def _fx_node_is_input_dependent_cudagraph_unsafe(fx_node: torch.fx.Node) -> bool:
    """
    Check if an FX node is cudagraph-unsafe based on its input arguments.

    Some ops are only cudagraph-unsafe depending on their inputs (e.g., index_put
    with boolean indices triggers .nonzero() during capture, but integer indices
    are safe).
    """
    from torch.fx.operator_schemas import normalize_function

    target = fx_node.target
    if not isinstance(target, torch._ops.OpOverload):
        return False

    # index_put with boolean indices triggers .nonzero() during capture
    if target in (
        torch.ops.aten.index_put.default,
        torch.ops.aten.index_put_.default,
        torch.ops.aten._unsafe_index_put.default,
    ):
        normalized = normalize_function(
            target, fx_node.args, fx_node.kwargs, normalize_to_only_use_kwargs=True
        )
        if normalized is not None:
            _, kwargs = normalized
            indices = kwargs["indices"]
            for idx in indices:
                if idx is not None and idx.meta["val"].dtype in (
                    torch.bool,
                    torch.uint8,
                ):
                    return True

    return False


def is_cudagraph_unsafe_fx_node(fx_node: torch.fx.Node) -> bool:
    """
    Check if an FX node is cudagraph-unsafe.

    This includes:
    - Ops in FORBIDDEN_CUDAGRAPH_OPS (CPU sync, dynamic alloc, etc.)
    - Ops with the cudagraph_unsafe tag
    - Input-dependent unsafe ops (e.g., index_put with boolean indices)
    - Ops with sparse tensor outputs
    """
    target = fx_node.target

    # Check against the forbidden ops set
    if str(target) in FORBIDDEN_CUDAGRAPH_OPS:
        return True

    # Check for cudagraph_unsafe tag
    if (
        isinstance(target, torch._ops.OpOverload)
        and torch._C.Tag.cudagraph_unsafe in target.tags  # type: ignore[attr-defined]
    ):
        return True

    # Check for input-dependent unsafety
    if _fx_node_is_input_dependent_cudagraph_unsafe(fx_node):
        return True

    # Check for sparse tensor outputs
    if (val := fx_node.meta.get("val")) is not None:
        vals = [val] if not isinstance(val, (list, tuple)) else val
        for v in vals:
            if isinstance(v, torch.Tensor) and v.is_sparse:
                return True

    return False


def fx_node_crosses_devices(fx_node: torch.fx.Node) -> bool:
    """
    Check if an FX node reads or produces tensors on more than one device.

    A CUDA graph cannot record such an op: whatever it touches on the other
    device lives outside the graph's memory pool. Meta tensors have no storage
    and are ignored.
    """
    devices: OrderedSet[torch.device] = OrderedSet()
    for node in (*fx_node.all_input_nodes, fx_node):
        for val in pytree.tree_leaves(node.meta.get("val")):
            if isinstance(val, torch.Tensor) and val.device.type != "meta":
                devices.add(val.device)
    return len(devices) > 1


def _extern_grouped_mm_needs_offsets_on_host(node: ExternKernel) -> bool:
    """Whether a lowered ATen `_grouped_mm` extern node will copy `offs` to host.

    Checked post-lowering on extern/fallback kernels only, so template lowerings
    (e.g. `triton_grouped_mm_template`) remain cudagraphable.
    """
    from torch.fx.operator_schemas import normalize_function

    from . import ir

    grouped_mm_ops = tuple(
        op
        for op in (
            torch.ops.aten._grouped_mm.default,
            getattr(torch.ops.aten._grouped_mm, "out", None),
        )
        if op is not None
    )
    op_overload = getattr(node, "op_overload", None)
    if op_overload not in grouped_mm_ops:
        return False

    fx_node = getattr(node, "fx_node", None)
    if fx_node is not None and fx_node.target in grouped_mm_ops:
        normalized = normalize_function(
            fx_node.target,
            fx_node.args,
            fx_node.kwargs,
            normalize_to_only_use_kwargs=True,
        )
        if normalized is not None:
            _, kwargs = normalized
            offs = kwargs.get("offs")
            if offs is None:
                return False
            input_node = kwargs.get("input", kwargs.get("self"))
            if input_node is None:
                return True
            input_val = input_node.meta["val"]
            offs_val = offs.meta["val"]
            num_groups = offs_val.shape[0] if offs_val.ndim >= 1 else None
            return grouped_mm_needs_offsets_on_host(
                input_val.dtype,
                device=input_val.device,
                num_groups=num_groups,
            )

    if isinstance(node, ir.FallbackKernel):
        args, kwargs = node.unflatten_args(node.inputs, node.constant_args)
        normalized = normalize_function(
            op_overload,
            tuple(args),
            kwargs,
            normalize_to_only_use_kwargs=True,
        )
        if normalized is None:
            return True
        _, norm_kwargs = normalized
        offs = norm_kwargs.get("offs")
        if offs is None:
            return False
        mat_a = norm_kwargs.get("input", norm_kwargs.get("self"))
        if mat_a is None:
            return True
    else:
        # When fx_node is absent (e.g. deferred MultiTemplateBuffer
        # finalization), `aten__grouped_mm` binds inputs as [mat_a, mat_b] or
        # [mat_a, mat_b, offs].
        if len(node.inputs) < 3:
            return False
        mat_a, offs = node.inputs[0], node.inputs[2]

    offs_size = offs.get_size()
    num_groups = offs_size[0] if len(offs_size) >= 1 else None
    return grouped_mm_needs_offsets_on_host(
        mat_a.get_dtype(),
        device=mat_a.get_device(),
        num_groups=num_groups,
    )


def is_cudagraph_unsafe_op(node: Operation) -> bool:
    """
    Returns True if the node is an op that is not cudagraphable.
    This includes:
    - Ops in FORBIDDEN_CUDAGRAPH_OPS (CPU sync, dynamic alloc, etc.)
    - Ops with the cudagraph_unsafe tag
    - index_put_ with boolean indices (triggers .nonzero() during capture)
    - ATen _grouped_mm extern calls that copy offs to host
    - Control flow nodes (Switch, WhileLoop)
    - Ops with sparse tensor outputs
    """
    from . import ir

    # Control flow nodes are cudagraph-unsafe
    if isinstance(node, (ir.Switch, ir.WhileLoop)):
        return True

    if not isinstance(node, (ir.FallbackKernel, ir.ExternKernel)):
        return False

    fx_node = getattr(node, "fx_node", None)
    if fx_node is not None and is_cudagraph_unsafe_fx_node(fx_node):
        return True

    if _extern_grouped_mm_needs_offsets_on_host(node):
        return True

    return False


def get_ld_library_path() -> str:
    path = os.environ.get("LD_LIBRARY_PATH", "")
    if config.is_fbcode():
        from libfb.py.parutil import get_runtime_path

        runtime_path = get_runtime_path()
        if runtime_path:
            lib_path = os.path.join(runtime_path, "runtime", "lib")
            path = os.pathsep.join([lib_path, path]) if path else lib_path

    return path


def is_codegen_graph_partition_subgraph(wrapper: PythonWrapperCodegen) -> bool:
    from torch._inductor.codegen.wrapper import SubgraphPythonWrapperCodegen

    return (
        isinstance(wrapper, SubgraphPythonWrapperCodegen)
        and wrapper.partition_signatures is not None
    )


def dtype_from_size(size: int) -> torch.dtype:
    from .virtualized import V

    if V.graph.sizevars.statically_known_lt(
        size, 2**31
    ) and V.graph.sizevars.statically_known_geq(size, -(2**31)):
        return torch.int32
    else:
        return torch.int64


SUPPORTED_MKLDNN_DEVICES = ("cpu", "xpu")


def is_mkldnn_bf16_supported(device_type: str) -> bool:
    """
    Returns True if the device supports MKL-DNN BF16.
    """
    if device_type == "cpu":
        return torch.ops.mkldnn._is_mkldnn_bf16_supported()
    elif "xpu" in device_type:
        # match "xpu", "xpu:0", "xpu:1", etc.
        return True
    return False


def is_mkldnn_fp16_supported(device_type: str) -> bool:
    """
    Returns True if the device supports MKL-DNN FP16.
    """
    if device_type == "cpu":
        return torch.ops.mkldnn._is_mkldnn_fp16_supported()
    elif "xpu" in device_type:
        # match "xpu", "xpu:0", "xpu:1", etc.
        return True
    return False


def tabulate_2d(elements: Sequence[Sequence[T]], headers: Sequence[T]) -> str:
    widths = [len(str(e)) for e in headers]
    for row in elements:
        if len(row) != len(headers):
            raise AssertionError(
                f"Row length {len(row)} != header length {len(headers)}"
            )
        for i, e in enumerate(row):
            widths[i] = max(widths[i], len(str(e)))
    lines = []
    lines.append("|".join(f" {h:{w}} " for h, w in zip(headers, widths)))
    #              widths          whitespace      horizontal separators
    total_width = sum(widths) + (len(widths) * 2) + (len(widths) - 1)
    lines.append("-" * total_width)
    for row in elements:
        lines.append("|".join(f" {e:{w}} " for e, w in zip(row, widths)))
    return "\n".join(lines)


def zip_dicts(
    dict1: Mapping[KeyType, ValType],
    dict2: Mapping[KeyType, ValType],
    d1_default: ValType | None = None,
    d2_default: ValType | None = None,
) -> Generator[tuple[KeyType, ValType | None, ValType | None], None, None]:
    """
    Zip two dictionaries together, replacing missing keys with default values.

    Args:
        dict1 (dict): The first dictionary.
        dict2 (dict): The second dictionary.
        d1_default (Any): the default value for the first dictionary
        d2_default (Any): the default value for the second dictionary

    Yields:
        tuple: A tuple containing the key, the value from dict1 (or d1_default if missing),
               and the value from dict2 (or d2_default if missing).
    """
    # Find the union of all keys
    all_keys = OrderedSet(dict1.keys()) | OrderedSet(dict2.keys())

    # Iterate over all keys
    for key in all_keys:
        # Get the values from both dictionaries, or default if missing
        value1 = dict1.get(key)
        value2 = dict2.get(key)

        yield (
            key,
            value1 if value1 is not None else d1_default,
            value2 if value2 is not None else d2_default,
        )


def maybe_aoti_standalone_config(config_patches: dict[str, Any]) -> dict[str, Any]:
    """
    Ensures the configuration is internally consistent for standalone AOTInductor.

    If `aot_inductor_mode.compile_standalone` is set to True in the provided
    `config_patches` (or falls back to the global config), this function ensures
    that the following configs are also enabled:
        - `aot_inductor.package_cpp_only`

    Args:
        config_patches (dict[str, Any]): A dictionary of user-provided config
            overrides for AOTInductor compilation.

    Returns:
        dict[str, Any]: The possibly-updated `config_patches` dictionary.
    """

    def patch_config(
        config_patches: dict[str, Any], config_name: str, config_value: Any
    ) -> None:
        value = config_patches.get(config_name, getattr(config, config_name))
        if value is None:
            config_patches[config_name] = config_value
        elif not value and value != config_value:
            raise RuntimeError(
                f"Invalid config: {config_name}={config_value} when aot_inductor_mode.compile_standalone is True."
            )

    def force_patch_config(
        config_patches: dict[str, Any], config_name: str, config_value: Any
    ) -> None:
        value = config_patches.get(config_name, getattr(config, config_name))
        if value != config_value:
            log.warning(
                "Overriding: %s=%s when aot_inductor_mode.compile_standalone is True.",
                config_name,
                config_value,
            )
        config_patches[config_name] = config_value

    compile_standalone = config_patches.get(
        "aot_inductor_mode.compile_standalone",
        config.aot_inductor_mode.compile_standalone,
    )
    # Make a copy of the config_patches to avoid modifying the original dictionary, needed for testing
    config_patches = config_patches.copy()
    if compile_standalone:
        # Standlaone AOTInductor means only generate cpp project for building a standalone binary
        patch_config(config_patches, "aot_inductor.package_cpp_only", True)
        # Standlaone AOTInductor needs to embed the kernel code in the binary
        patch_config(config_patches, "aot_inductor.embed_kernel_binary", True)
        # Default to use multi-arch kernel codegen for non-rocm GPU
        patch_config(
            config_patches, "aot_inductor.emit_multi_arch_kernel", not torch.version.hip
        )
        patch_config(
            config_patches, "aot_inductor.model_name_for_generated_files", "aoti_model"
        )
        # TODO: change these two configs to default to None and use patch_config
        force_patch_config(
            config_patches,
            "aot_inductor.link_libtorch",
            config.test_configs.use_libtorch,
        )
        force_patch_config(config_patches, "aot_inductor.dynamic_linkage", False)

    cross_target_platform = config_patches.get(
        "aot_inductor.cross_target_platform",
        config.aot_inductor.cross_target_platform,
    )

    package_constants_in_so = config_patches.get(
        "aot_inductor.package_constants_in_so",
        config.aot_inductor.package_constants_in_so,
    )

    if cross_target_platform == "windows" and package_constants_in_so:
        raise RuntimeError(
            "config.aot_inductor.package_constants_in_so is not supported for windows cross-compilation. "
            "Please use config.aot_inductor.package_constants_on_disk_format = binary_blob."
        )

    return config_patches


def determine_aoti_mmap_flags(consts_size: int) -> tuple[bool, bool]:
    """
    Decide whether we should mmap weights, and whether to store the weights with .so.

    If force_mmap_weights or package_constants_on_disk_format == "binary_blob" configs are set, respect the config.

    Returns tuple (use_external_weights, use_mmap_weights).
    """

    if (
        config.aot_inductor.force_mmap_weights
        and config.aot_inductor.package_constants_on_disk_format == "binary_blob"
    ):
        raise RuntimeError(
            "config.aot_inductor.package_constants_on_disk_format = binary_blob and "
            "config.aot_inductor.force_mmap_weights cannot both be True."
        )

    if config.aot_inductor.force_mmap_weights:
        if config.aot_inductor.cross_target_platform == "windows":
            raise RuntimeError(
                "when cross_target_platform is windows, use_mmap_weights should not be true."
            )
        use_mmap_weights = True
        use_external_weights = False
        return use_external_weights, use_mmap_weights

    if config.aot_inductor.package_constants_on_disk_format == "binary_blob":
        use_external_weights = True
        use_mmap_weights = False
        return use_external_weights, use_mmap_weights

    if consts_size <= 2_000_000_000:
        return False, False

    use_external_weights = False
    use_mmap_weights = not config.is_fbcode()

    return use_external_weights, use_mmap_weights


def is_valid_aoti_model_name() -> bool:
    """
    Validates if a model name is suitable for use in code generation.

    """
    from torch._inductor import config

    model_name = config.aot_inductor.model_name_for_generated_files

    if model_name is None:
        return True

    if not isinstance(model_name, str):
        raise ValueError("Invalid AOTI model name: Model name must be a string")

    if model_name == "":
        return True

    # Can only contain alphanumeric characters and underscores
    if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", model_name):
        raise ValueError(
            "Invalid AOTI model name: Model name can only contain letters, numbers, and underscores"
        )

    return True


def get_free_symbols(x: IterateExprs, unbacked_only: bool) -> OrderedSet[sympy.Symbol]:
    if unbacked_only:
        return free_unbacked_symbols(x)
    else:
        return free_symbols(x)


def python_subprocess_env() -> dict[str, str]:
    """
    Get a base environment for running Python subprocesses.
    """

    torch_package_root = os.path.dirname(
        os.path.dirname(os.path.abspath(torch.__file__))
    )
    env = {
        # Inherit the environment of the current process.
        **os.environ,
        # Set the PYTHONPATH so the subprocess can find torch.
        "PYTHONPATH": os.environ.get(
            "TORCH_CUSTOM_PYTHONPATH",
            os.pathsep.join((torch_package_root, *sys.path)),
        ),
    }

    # Set PYTHONHOME for internal builds, to account for builds that bundle the
    # runtime.  Otherwise they will use the libraries and headers from the
    # platform runtime instead.
    #
    # This can't be done for external builds.  The process can be run from a
    # venv and that won't include Python headers.  The process needs to be able
    # to search for and find the platform runtime.
    if config.is_fbcode():
        env["PYTHONHOME"] = sysconfig.get_path("data")

    return env


def apply_subprocess_env(extra_env: Mapping[str, str | None] | None) -> None:
    """
    Apply environment updates sent from a parent process to a persistent worker.
    A None value means the variable is absent in the parent and should be
    removed from the worker, rather than leaving a stale value behind.
    """
    if extra_env is None:
        return

    for key, value in extra_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@contextlib.contextmanager
def patch_subprocess_env(
    extra_env: Mapping[str, str | None] | None,
) -> Iterator[None]:
    """
    Temporarily apply parent process environment updates in a persistent worker.
    """
    if extra_env is None:
        yield
        return

    old_env = dict(os.environ)
    apply_subprocess_env(extra_env)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(old_env)


@dataclasses.dataclass(frozen=True)
class CUDAGraphWrapperMetadata:
    """
    Metadata for Customized CUDAGraphWrapper.

    Currently assumes there is 1 dynamo graph and will extend to
    multiple graphs in the future.
    """

    # The number of partitions that are cudagraphable.
    num_partitions: int

    # Index of the current partition.
    partition_index: int


PartitionFnType = Callable[..., Any]
CUDAGraphWrapperType = Callable[
    [PartitionFnType, CUDAGraphWrapperMetadata], PartitionFnType
]


# only incremented by user call of mark_step_begin
class CUDAGraphWrapper:
    wrapper: CUDAGraphWrapperType | None = None


# A customized partition wrappers from users. Interface should be:
#
# def wrapper(fn: PartitionFnType, metadata: CUDAGraphWrapperMetadata) -> PartitionFnType
#
# Inductor generates N wrapper functions for N partition functions, and mechanically wrap
# each partition fn with the generated wrapper function. Users need to handle all details
# such as static inputs, dynamic shapes, etc.
# Users could customize the wrapper based on the metadata. One example is to have special
# handle for the first and last wrapper function.
#
# Warning: This API is unstable and may change in the future.
_unstable_customized_partition_wrapper = CUDAGraphWrapper()


def set_customized_partition_wrappers(wrapper: CUDAGraphWrapperType) -> None:
    _unstable_customized_partition_wrapper.wrapper = wrapper


def snode_args_kwargs(snode: BaseSchedulerNode) -> tuple[list[Any], dict[str, Any]]:
    node = cast("ExternKernel", snode.node)
    if isinstance(node, torch._inductor.ir.FallbackKernel):
        args, kwargs = node.unflatten_args(node.inputs, node.constant_args)
    else:
        args = [*node.inputs, *node.constant_args]
        kwargs = node.kwargs

    args = node.fill_non_provided_args(args, kwargs)
    kwargs = dict(kwargs)
    op_overload = getattr(node, "op_overload", None)
    if isinstance(op_overload, torch._ops.OpOverload):
        positional_arg_names = [
            arg.name for arg in op_overload._schema.arguments if not arg.kwarg_only
        ]
        for arg_name in positional_arg_names[: len(args)]:
            kwargs.pop(arg_name, None)
    flat_args, flat_args_pytree_spec = pytree.tree_flatten((args, kwargs))

    def _is_tensor_ir(x) -> bool:  # type: ignore[no-untyped-def]
        return isinstance(x, torch._inductor.ir.IRNode) and not isinstance(
            x,
            (torch._inductor.ir.GeneratorState, torch._inductor.ir.OpaqueObjectState),
        )

    flat_args = [
        torch._inductor.ir.ir_node_to_tensor(a, replace_symbols_with_hints=True)
        if _is_tensor_ir(a)
        else a
        for a in flat_args
    ]

    def _tensor(size, dtype, device) -> torch.Tensor:  # type: ignore[no-untyped-def]
        return torch.empty(size, dtype=dtype, device=device)

    def to_real_tensor(e: Any) -> Any:
        if not isinstance(e, torch.Tensor):
            return e
        out = _tensor(e.size(), e.dtype, e.device)
        return out

    flat_args = [to_real_tensor(a) for a in flat_args]
    args, kwargs = pytree.tree_unflatten(flat_args, flat_args_pytree_spec)
    return args, kwargs


def is_nonfreeable_buffers(dep: Dep) -> bool:
    from .virtualized import V

    dep_name = dep.name
    # Subgraphs have a prefix for the name, cleanup the prefix
    # before checking for known strings.
    if V.graph.name:
        dep_name = dep_name.removeprefix(V.graph.name + "_")
    return dep_name.startswith(
        ("primals_", "arg", "fwd_rng_state", "bwd_rng_state", "tangents")
    )


# Make sure to also include your jinja templates within torch_package_data in setup.py, or this function won't be able to find them
def load_template(name: str, template_dir: Path) -> str:
    """Load a template file and return its content."""
    path = template_dir / f"{name}.py.jinja"
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError as e:
        # Name the offending file: a bare UnicodeDecodeError hides which
        # template is malformed, which is easy to misdiagnose when it surfaces
        # deep inside kernel lowering.
        raise ValueError(f"Template {path} is not valid UTF-8: {e}") from e


def get_cpp_wrapper_header_device(device: str) -> str:
    """PrivateUse1 backends register an arbitrary device name, but the runtime
    headers are shipped under the generic privateuse1 name."""
    privateuse1 = torch._C._get_privateuse1_backend_name()
    return "privateuse1" if device == privateuse1 else device


def should_fallback_by_default(node: torch.fx.Node) -> bool:
    """Decide whether fallback for a node. This is only used in inductor lite mode."""
    target = node.target

    if not isinstance(target, (torch._ops.OpOverload, torch._ops.HigherOrderOperator)):
        raise AssertionError(
            f"Expected OpOverload or HigherOrderOperator, but found {type(target)}"
        )

    if not config.fallback_by_default:
        return False

    # some ops need special handle due to dynamic shapes. we can avoid
    # fallback if they do not impact numerics.
    skip_fallback_due_to_dynamic_shape = OrderedSet(
        [
            torch.ops.aten._assert_scalar.default,
            torch.ops.aten.lift_fresh_copy.default,
            # `x.size(dim)` returns a SymInt, which cannot be serialized as a generic
            # fallback kernel; route it to its symbolic (no-kernel) handling.
            torch.ops.aten.sym_size.int,
            # `.item()` returns a Scalar, which cannot be serialized as a generic
            # fallback kernel; route it to its dedicated DynamicScalar lowering.
            torch.ops.aten._local_scalar_dense.default,
            # `x.stride(dim)` returns a SymInt too; same symbolic handling as sym_size.
            torch.ops.aten.sym_stride.int,
        ]
    )

    if target in skip_fallback_due_to_dynamic_shape:
        return False

    # HigherOrderOperators cannot be serialized by the AOT ProxyExecutor, which only
    # supports OpOverload targets -- e.g. triton_kernel_wrapper_functional (a user-defined
    # Triton kernel already present in the model) fails ExternKernelNode serialization with
    # "expected OpOverload or registered extension type". Do not force HOPs to fall back;
    # let them use their normal inductor codegen so any Triton already in the model is
    # compiled into the AOT artifact rather than routed through the (unsupported) proxy
    # executor. (triton_kernel_wrapper_functional has no lowering of its own; it is
    # decomposed to its mutation form -- see the lite-mode decomposition in
    # compile_fx._recursive_post_grad_passes -- which lowers to a UserDefinedTritonKernel.)
    if isinstance(target, torch._ops.HigherOrderOperator):
        return False

    return not _needs_inductor_compile(node)


# Collective operation names for specialized benchmarking
COLLECTIVE_OPS = OrderedSet(
    [
        "torch.ops._c10d_functional.all_reduce.default",
        "torch.ops._c10d_functional.all_reduce_.default",
        "torch.ops._c10d_functional.all_gather_into_tensor.default",
        "torch.ops._c10d_functional.reduce_scatter_tensor.default",
        "torch.ops._c10d_functional.all_to_all_single.default",
        "torch.ops._c10d_functional_autograd.all_reduce.default",
        "torch.ops._c10d_functional_autograd.all_gather_into_tensor.default",
        "torch.ops._c10d_functional_autograd.reduce_scatter_tensor.default",
        "torch.ops._c10d_functional_autograd.all_to_all_single.default",
        "torch.ops._c10d_functional.isend.default",
        "torch.ops._c10d_functional.irecv.default",
        "torch.ops._c10d_functional.batch_p2p_ops.default",
    ]
)


def is_collective_op(op_name: str) -> bool:
    """Check if an operation is a collective operation."""
    return op_name in COLLECTIVE_OPS


@lru_cache
def _tlx_registry() -> Any:
    try:
        # Succeeds only when fbtriton (a Triton fork) is installed
        from triton.language.extra.tlx.inductor import registry

        return registry
    except ImportError:
        return None


def _tlx_registry_options(name: str) -> list[str]:
    from torch._inductor import config
    from torch._inductor.compile_worker.utils import in_toplevel_process

    # Importing the registry replaces config.inductor_choices_class, which keys
    # the FX graph cache, so the parent must not import it while TLX is off.
    # Compile workers do not inherit config.patch'd tlx_mode, so they stay
    # ungated to avoid dropping enabled TLX options.
    if config.triton.tlx_mode is None and in_toplevel_process():
        return []
    registry = _tlx_registry()
    return [] if registry is None else getattr(registry, name, [])


def tlx_only_cuda_options() -> list[str]:
    return _tlx_registry_options("tlx_only_cuda_options")


def forwarded_cuda_compile_options() -> list[str]:
    """CUDA Triton compile options forwarded from kernel configs.

    ``ctas_per_cga`` is also set by Meta autoWS 2CTA templates, so it must be
    forwarded even when TLX is off. ``maxnreg`` lets template kernel_options
    cap registers, as a user triton.Config can. Templates forward these keys on
    every device; backends without the option drop it in ``parse_options``.
    """
    return list(dict.fromkeys(["ctas_per_cga", "maxnreg", *tlx_only_cuda_options()]))


def tlx_only_hip_options() -> list[str]:
    return _tlx_registry_options("tlx_only_hip_options")


def forwarded_hip_compile_options() -> list[str]:
    """HIP compiler options forwarded to Triton."""
    options = ["matrix_instr_nonkdim", "waves_per_eu", "kpack", *tlx_only_hip_options()]
    return list(dict.fromkeys(options))


def _round_up(x: int, y: int) -> int:
    """Round x up to the nearest multiple of y."""
    return ((x + y - 1) // y) * y


@functools.lru_cache
def _prefers_swizzle_32_8_cached(mat_dtype: torch.dtype, rocm_version: str) -> bool:
    try:
        version = tuple(int(x) for x in rocm_version.split("-")[0].split("."))
    except ValueError:
        # Preview builds can carry a non-numeric component; assume the layout
        # every other arch uses rather than raising from shape inference.
        return False
    min_version = (7, 13) if mat_dtype == torch.float4_e2m1fn_x2 else (7, 14)
    if version < min_version:
        return False
    return _rocm_native_device_arch_name("cuda").startswith("gfx950")


def _prefers_swizzle_32_8(mat_dtype: torch.dtype) -> bool:
    """
    gfx950 takes SWIZZLE_32_8 as the 32x8 tile: MX FP4 from ROCm 7.13 and MX
    FP8 from 7.14. gfx1250 requests SWIZZLE_128; its count is handled by
    `_gfx1250_scale_swizzle`.
    """
    # is_available() is not stable across a process lifetime, so it must stay
    # outside the cache -- a False from before device init would otherwise be
    # remembered and pick the wrong scale layout for the rest of the run.
    if not torch.version.hip or not torch.cuda.is_available():
        return False
    # torch.version.rocm is the SDK release that the kernel's ROCM_VERSION gate
    # was compiled against; torch.version.hip only tracks it on shipped ROCm.
    return _prefers_swizzle_32_8_cached(
        mat_dtype, getattr(torch.version, "rocm", None) or torch.version.hip
    )


@functools.lru_cache
def _gfx1250_scale_swizzle_cached(rocm_version: str) -> tuple[bool, bool]:
    """(mx, nvfp4) for gfx1250. nvfp4 implies mx, since ROCm 10 is past 7.14."""
    try:
        version = tuple(int(x) for x in rocm_version.split("-")[0].split("."))
    except ValueError:
        return False, False
    if not is_gfx1250_arch(_rocm_native_device_arch_name("cuda")):
        return False, False
    return version >= (7, 14), version >= (10, 0)


def _gfx1250_scale_swizzle() -> tuple[bool, bool]:
    """Whether gfx1250 accepts SWIZZLE_128 for MX and for NVFP4.

    The MX count is rows * round_up(K/32, 4). It equals the unswizzled count
    on some legal shapes, so the caller must test it before NO_SWIZZLE. The
    NVFP4 count is rows * round_up(K/16, 8).
    """
    if not torch.version.hip or not torch.cuda.is_available():
        return False, False
    return _gfx1250_scale_swizzle_cached(
        getattr(torch.version, "rocm", None) or torch.version.hip
    )


def _infer_scale_swizzle_impl(
    mat_size: tuple[Any, Any],
    scale_size: tuple[Any, ...],
    scale_numel: Any,
    mat_dtype: torch.dtype,
    scale_dtype: torch.dtype,
    eq_fn: Callable[[Any, Any], bool],
) -> tuple[Any | None, Any | None]:
    """
    Core implementation for scale/swizzle inference.
    """
    from torch.nn.functional import ScalingType, SwizzleType

    # Tensor-wise: single scale for entire tensor
    if eq_fn(scale_numel, 1):
        return ScalingType.TensorWise, SwizzleType.NO_SWIZZLE

    # Row-wise: one scale per row or column
    if len(scale_size) >= 2:
        if (eq_fn(scale_size[0], mat_size[0]) and eq_fn(scale_size[1], 1)) or (
            eq_fn(scale_size[0], 1) and eq_fn(scale_size[1], mat_size[1])
        ):
            return ScalingType.RowWise, SwizzleType.NO_SWIZZLE

        # Block-wise 1x128 / 128x1 (DeepGemm style)
        if (
            eq_fn(scale_size[0], mat_size[0])
            and eq_fn(scale_size[1], ceildiv(mat_size[1], 128))
        ) or (
            eq_fn(scale_size[1], mat_size[1])
            and eq_fn(scale_size[0], ceildiv(mat_size[0], 128))
        ):
            return ScalingType.BlockWise1x128, SwizzleType.NO_SWIZZLE

        # Block-wise 128x128
        if eq_fn(scale_size[0], ceildiv(mat_size[0], 128)) and eq_fn(
            scale_size[1], ceildiv(mat_size[1], 128)
        ):
            return ScalingType.BlockWise128x128, SwizzleType.NO_SWIZZLE

    # Adjust for packed FP4 data (2 values per element)
    K_multiplier = 2 if mat_dtype == torch.float4_e2m1fn_x2 else 1

    # NVFP4: BlockWise1x16 with float8_e4m3fn scales
    if mat_dtype == torch.float4_e2m1fn_x2 and scale_dtype == torch.float8_e4m3fn:
        if torch.xpu._is_compiled():
            # XPU: no swizzle
            expected_numel_a = ceildiv(mat_size[0], 16) * K_multiplier * mat_size[1]
            expected_numel_b = ceildiv(K_multiplier * mat_size[1], 16) * mat_size[0]
            if eq_fn(scale_numel, expected_numel_a) or eq_fn(
                scale_numel, expected_numel_b
            ):
                return ScalingType.BlockWise1x16, SwizzleType.NO_SWIZZLE
        elif _gfx1250_scale_swizzle()[1]:
            # gfx1250: rows * round_up(K/16, 8).
            expected_numel_a = mat_size[0] * _round_up(
                ceildiv(K_multiplier * mat_size[1], 16), 8
            )
            expected_numel_b = mat_size[1] * _round_up(
                ceildiv(K_multiplier * mat_size[0], 16), 8
            )
            if eq_fn(scale_numel, expected_numel_a) or eq_fn(
                scale_numel, expected_numel_b
            ):
                return ScalingType.BlockWise1x16, SwizzleType.SWIZZLE_128
        else:
            # NVIDIA: uses swizzled 32x4x4 layout
            expected_numel_a = _round_up(mat_size[0], 128) * _round_up(
                ceildiv(K_multiplier * mat_size[1], 16), 4
            )
            expected_numel_b = _round_up(mat_size[1], 128) * _round_up(
                ceildiv(K_multiplier * mat_size[0], 16), 4
            )
            if eq_fn(scale_numel, expected_numel_a) or eq_fn(
                scale_numel, expected_numel_b
            ):
                return ScalingType.BlockWise1x16, SwizzleType.SWIZZLE_32_4_4

    # MXFP8: BlockWise1x32 with float8_e8m0fnu scales
    if scale_dtype == torch.float8_e8m0fnu:
        if not torch.version.hip and not torch.xpu._is_compiled():
            # NVIDIA: uses swizzled 32x4x4 layout
            expected_numel_a = _round_up(mat_size[0], 128) * _round_up(
                ceildiv(K_multiplier * mat_size[1], 32), 4
            )
            expected_numel_b = _round_up(mat_size[1], 128) * _round_up(
                ceildiv(K_multiplier * mat_size[0], 32), 4
            )
            if eq_fn(scale_numel, expected_numel_a) or eq_fn(
                scale_numel, expected_numel_b
            ):
                return ScalingType.BlockWise1x32, SwizzleType.SWIZZLE_32_4_4
        else:
            # gfx1250 MX is rows * round_up(K/32, 4). On legal shapes that
            # equals the unswizzled count below, and NO_SWIZZLE is rejected,
            # so this match has to win the tie.
            if _gfx1250_scale_swizzle()[0]:
                expected_numel_a = mat_size[0] * _round_up(
                    ceildiv(K_multiplier * mat_size[1], 32), 4
                )
                expected_numel_b = mat_size[1] * _round_up(
                    ceildiv(K_multiplier * mat_size[0], 32), 4
                )
                if eq_fn(scale_numel, expected_numel_a) or eq_fn(
                    scale_numel, expected_numel_b
                ):
                    return ScalingType.BlockWise1x32, SwizzleType.SWIZZLE_128
            # AMD/XPU: no swizzle. Checked before the gfx950 32x8 layout below
            # because the two counts are equal whenever the paddings coincide
            # (M % 32 == 0 and K % 256 == 0), and a tie has to resolve to the
            # layout existing callers already pass. Getting the 32x8 layout
            # requires passing the swizzle explicitly.
            expected_numel_a = ceildiv(mat_size[0], 32) * K_multiplier * mat_size[1]
            expected_numel_b = ceildiv(K_multiplier * mat_size[1], 32) * mat_size[0]
            if eq_fn(scale_numel, expected_numel_a) or eq_fn(
                scale_numel, expected_numel_b
            ):
                return ScalingType.BlockWise1x32, SwizzleType.NO_SWIZZLE
            if _prefers_swizzle_32_8(mat_dtype):
                # AMD gfx950: 32x8-tiled scales
                expected_numel_a = _round_up(mat_size[0], 32) * _round_up(
                    ceildiv(K_multiplier * mat_size[1], 32), 8
                )
                expected_numel_b = _round_up(mat_size[1], 32) * _round_up(
                    ceildiv(K_multiplier * mat_size[0], 32), 8
                )
                if eq_fn(scale_numel, expected_numel_a) or eq_fn(
                    scale_numel, expected_numel_b
                ):
                    return ScalingType.BlockWise1x32, SwizzleType.SWIZZLE_32_8

    return None, None


def infer_scale_swizzle(
    mat: torch.Tensor, scale: torch.Tensor
) -> tuple[Any | None, Any | None]:
    """
    Infer the scaling type and swizzle mode from matrix and scale tensor shapes/dtypes.

    This function determines how scale factors are laid out relative to the matrix:
    - TensorWise: Single scale for entire tensor
    - RowWise: One scale per row
    - BlockWise1x128/128x128: Block-scaled with float32 scales
    - BlockWise1x32: MXFP8 with float8_e8m0fnu scales (swizzled on NVIDIA)
    - BlockWise1x16: NVFP4 with float8_e4m3fn scales (swizzled)

    Args:
        mat: The matrix tensor (FP8 or FP4)
        scale: The scale factor tensor

    Returns:
        Tuple of (ScalingType, SwizzleType) or (None, None) if unrecognized
    """
    return _infer_scale_swizzle_impl(
        mat_size=(mat.shape[0], mat.shape[1]),
        scale_size=tuple(scale.shape),
        scale_numel=scale.numel(),
        mat_dtype=mat.dtype,
        scale_dtype=scale.dtype,
        eq_fn=lambda a, b: a == b,
    )


def infer_scale_swizzle_ir(
    mat: Buffer,
    scale: Buffer,
    transpose: bool = False,
) -> tuple[Any | None, Any | None]:
    """
    Infer the scaling type and swizzle mode for IR nodes (used during graph lowering).

    This is the IR-compatible version of infer_scale_swizzle, using symbolic
    size comparisons via V.graph.sizevars.statically_known_equals.
    """
    from torch._inductor.virtualized import V

    mat_size = mat.get_size()
    scale_size = scale.get_size()

    # Handle transposed matrix
    if transpose:
        mat_size = (mat_size[1], mat_size[0])

    # Compute scale numel symbolically
    scale_numel = functools.reduce(operator.mul, scale_size, 1) if scale_size else 1

    def symbolic_eq(a: Any, b: Any) -> bool:
        """Compare values using symbolic equality when possible."""
        return V.graph.sizevars.statically_known_equals(a, b)

    return _infer_scale_swizzle_impl(
        mat_size=(mat_size[0], mat_size[1]) if len(mat_size) >= 2 else (mat_size[0], 1),
        scale_size=tuple(scale_size),
        scale_numel=scale_numel,
        mat_dtype=mat.dtype,
        scale_dtype=scale.dtype,
        eq_fn=symbolic_eq,
    )
