# pylint: disable=useless-parent-delegation
from __future__ import annotations

import ctypes
import gc
import logging
import os
import sys
import threading
import typing
import warnings
import weakref
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any, overload, Self, TYPE_CHECKING, TypeAlias, TypeGuard, Union
from typing_extensions import ParamSpec, TypeVar

import torch
from torch import Tensor
from torch.cuda._utils import _check_cuda_bindings


log = logging.getLogger(__name__)


try:
    from cuda.bindings import (  # pyrefly: ignore[missing-import]
        driver as _cuda_driver,
        runtime as _cuda_runtime,
    )
except ImportError:
    _cuda_driver = None  # type: ignore[assignment]
    _cuda_runtime = None  # type: ignore[assignment]


if TYPE_CHECKING:
    # importing _POOL_HANDLE at runtime toplevel causes an import cycle
    from torch.cuda import _POOL_HANDLE, HostMemPool, MemPool
    from torch.utils._cuda_debug import _CUDAGraphInputLivenessTracker
    from torch.utils.hooks import RemovableHandle

    _GraphPool: TypeAlias = _POOL_HANDLE | MemPool
else:
    _GraphPool: TypeAlias = typing.Any

from .._utils import _dummy_type


__all__ = [
    "is_current_stream_capturing",
    "graph_pool_handle",
    "CUDAGraph",
    "graph",
    "make_graphed_callables",
    "export_dot",
    "export_graph_data",
    "rewrite_small_memsets",
    "rewrite_d2d_memcpys",
    "register_graph_capture_start_hook",
    "register_graph_capture_end_hook",
    "register_graph_instantiate_hook",
    "register_graph_replay_start_hook",
    "register_graph_replay_end_hook",
    "register_graph_destroy_hook",
]


_R = TypeVar("_R")
_P = ParamSpec("_P")


def _is_mem_pool(pool: object) -> TypeGuard[MemPool]:
    mempool_cls = getattr(torch.cuda, "MemPool", None)
    return mempool_cls is not None and isinstance(pool, mempool_cls)


def _get_pool_id(pool: _GraphPool | None) -> _POOL_HANDLE | None:
    if pool is None:
        return None
    if _is_mem_pool(pool):
        return typing.cast("_POOL_HANDLE", pool.id)
    if isinstance(pool, torch.cuda.HostMemPool):
        raise TypeError("A HostMemPool cannot be used as a graph capture pool")
    return typing.cast("_POOL_HANDLE", pool)


if not hasattr(torch._C, "_CudaStreamBase"):
    # Define dummy base classes
    torch._C.__dict__["_CUDAGraph"] = _dummy_type("_CUDAGraph")
    torch._C.__dict__["_graph_pool_handle"] = _dummy_type("_graph_pool_handle")
    torch._C.__dict__["_cuda_isCurrentStreamCapturing"] = _dummy_type(
        "_cuda_isCurrentStreamCapturing"
    )

from torch._C import _cuda_isCurrentStreamCapturing, _CUDAGraph, _graph_pool_handle


def is_current_stream_capturing() -> bool:
    r"""Return True if CUDA graph capture is underway on the current CUDA stream, False otherwise.

    If a CUDA context does not exist on the current device, returns False without initializing the context.
    """
    return _cuda_isCurrentStreamCapturing()


# Python shim helps Sphinx process docstrings more reliably.
def graph_pool_handle() -> _POOL_HANDLE:
    r"""Return an opaque token representing the id of a graph memory pool.

    See :ref:`Graph memory management<graph-memory-management>`.

    .. warning::
        This API is in beta and may change in future releases.
    """
    return torch.cuda._POOL_HANDLE(_graph_pool_handle())


def _require_cuda_bindings() -> None:
    """Raise a uniform error if the cuda-bindings package is unavailable.

    ``_cuda_runtime`` and ``_cuda_driver`` are imported together, so checking one
    suffices.
    """
    if _cuda_runtime is None:
        raise RuntimeError(
            "This CUDAGraph API requires the cuda-bindings package; "
            "install it with `pip install cuda-bindings`."
        )


# ---------------------------------------------------------------------------
# Opt-in capture-end hook (rewrite_small_memsets): replace small memset nodes
# in a captured cudaGraph_t with graph_fill_16B_kernel from
# ATen/cuda/CUDAGraph.cu, resolved once per device via cudaGetFuncBySymbol.
# ---------------------------------------------------------------------------
_graph_fill_kernel_cache: dict[int, int] = {}
_graph_fill_kernel_lock = threading.Lock()
# device -> (small_1b, small_4b, small_16b, aligned_128b, misaligned_128b) CUfunction ints
_graph_memcpy_kernels_cache: dict[int, tuple[int, int, int, int, int]] = {}
_graph_memcpy_kernels_lock = threading.Lock()
_dma_buf_supported_cache: dict[int, bool] = {}

# Workaround for cuda-bindings <= 13.4.2 bugs (fixed in 13.4.3; see
# https://github.com/NVIDIA/cuda-python/issues/2928):
# drv.cuPointerGetAttribute returns 0 for DEVICE_ORDINAL on non-zero GPUs and
# raises TypeError on MAPPING_BASE_ADDR/MAPPING_SIZE, and
# drv.cuMemPoolGetAttribute raises TypeError on LOCATION_TYPE/LOCATION_ID.
# TODO: remove once the minimum supported cuda-bindings version is >= 13.4.3.
_driver_raw_fns_lock = threading.Lock()
_raw_driver_attr_fns: tuple[Any, Any] | None = None


def _get_graph_fill_kernel(device: int) -> int:
    """Return cached CUfunction handle for graph_fill_16B_kernel on ``device``."""
    with _graph_fill_kernel_lock:
        func = _graph_fill_kernel_cache.get(device)
        if func is None:
            func = torch._C._cuda_get_graph_fill_kernel(device)
            _graph_fill_kernel_cache[device] = func
        return func


def _get_graph_memcpy_kernels(device: int) -> tuple[int, int, int, int, int]:
    """Return cached (small_1b, small_4b, small_16b, aligned_128b, misaligned_128b)
    CUfunction handles for ``device``."""
    with _graph_memcpy_kernels_lock:
        kernels = _graph_memcpy_kernels_cache.get(device)
        if kernels is None:
            kernels = torch._C._cuda_get_graph_memcpy_kernels(device)
            _graph_memcpy_kernels_cache[device] = kernels
        return kernels


def _get_raw_driver_attr_fns() -> tuple[Any, Any]:
    global _raw_driver_attr_fns
    fns = _raw_driver_attr_fns
    if fns is not None:
        return fns
    with _driver_raw_fns_lock:
        if _raw_driver_attr_fns is None:
            drv: Any = _cuda_driver
            flags = drv.CUdriverProcAddress_flags.CU_GET_PROC_ADDRESS_DEFAULT
            cu_ok = drv.CUresult.CUDA_SUCCESS
            err_p, fn_p, _ = drv.cuGetProcAddress(
                b"cuPointerGetAttribute", 13000, flags
            )
            ptr_fn: Any = (
                ctypes.CFUNCTYPE(
                    ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64
                )(int(fn_p))
                if err_p == cu_ok and fn_p
                else False
            )
            err_m, fn_m, _ = drv.cuGetProcAddress(
                b"cuMemPoolGetAttribute", 13000, flags
            )
            mp_fn: Any = (
                ctypes.CFUNCTYPE(
                    ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p
                )(int(fn_m))
                if err_m == cu_ok and fn_m
                else False
            )
            _raw_driver_attr_fns = (ptr_fn, mp_fn)
        return _raw_driver_attr_fns


def _query_ptr_attr(raw_ptr_fn: Any, attr: Any, ptr: int, ctype: Any) -> int | None:
    out = ctype(0)
    if raw_ptr_fn(ctypes.byref(out), int(attr), ptr) != 0:
        return None
    return int(out.value or 0)


_KernelSpec = tuple[int, int, int, int, list[ctypes._SimpleCData]]


def _replace_node_with_kernels(
    raw: Any,
    node: Any,
    kernel_specs: list[_KernelSpec],
    carry_annotations: bool,
    *,
    keep_old: bool = False,
) -> list[Any]:
    """Add one or more chained 1-D kernel nodes to ``raw`` with ``node``'s
    incoming dependencies/edge data on the first node, outgoing dependencies/edge
    data after completion of all added nodes, and ``mark_kernels`` annotations
    on every kernel node.

    When multiple kernels are added on Hopper/Blackwell (``sm_90+``) on a single
    device, adjacent kernels are linked with
    ``CU_GRAPH_KERNEL_NODE_PORT_LAUNCH_ORDER`` so small copies overlap on the same
    stream without an ``EMPTY`` join node:

    - With 0 or 1 outgoing dependent, kernel-to-kernel edges use
      ``CU_GRAPH_DEPENDENCY_TYPE_DEFAULT`` (avoiding the driver's programmatic
      instruction-prefetch null QMD) and every kernel connects directly to the
      single dependent (``N`` edges).
    - With 2 or more outgoing dependents, kernel-to-kernel edges use
      ``CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC`` (carrying transitive completion
      of all preceding kernels to downstream nodes) and only the final kernel
      connects to ``outs`` (``O`` edges), avoiding the pushbuffer marker penalty
      of a surviving ``EMPTY`` join node.

    When ``keep_old`` is False, ``node`` is destroyed after the new nodes are wired.
    When ``keep_old`` is True (e.g. a mixed ``MEMCPY_BATCH`` node shrunk in place),
    ``node`` is kept in parallel with the chain and annotations are copied rather
    than moved. Returns the added kernel nodes.
    """
    from torch.cuda._graph_annotations import (
        _get_dependent_nodes,
        transfer_node_annotations,
    )

    drv: Any = _cuda_driver
    rt: Any = _cuda_runtime
    _, _, nd = _check_cuda_bindings(drv.cuGraphNodeGetDependencies(node, 0))
    deps, dep_edges, _ = _check_cuda_bindings(drv.cuGraphNodeGetDependencies(node, nd))
    outs, out_edges = _get_dependent_nodes(node)
    no = len(outs)
    old_tools_id = (
        _check_cuda_bindings(rt.cudaGraphNodeGetToolsId(node))
        if carry_annotations
        else None
    )

    devices = {dev for dev, *_ in kernel_specs}
    use_launch_order = (
        len(kernel_specs) > 1
        and len(devices) == 1
        and torch.cuda.get_device_capability(next(iter(devices)))[0] >= 9
    )
    lo_edge: Any = None
    if use_launch_order:
        lo_edge = drv.CUgraphEdgeData()
        lo_edge.from_port = drv.CU_GRAPH_KERNEL_NODE_PORT_LAUNCH_ORDER
        lo_edge.type = (
            drv.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
            if no > 1
            else drv.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_DEFAULT
        )

    added: list[Any] = []
    try:
        for i, (_dev, func, grid_x, block_x, arg_bufs) in enumerate(kernel_specs):
            arg_ptrs = (ctypes.c_void_p * len(arg_bufs))(
                *[ctypes.addressof(b) for b in arg_bufs]
            )
            params = drv.CUgraphNodeParams()
            params.type = drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
            k = params.kernel
            k.func = drv.CUfunction(func)
            k.gridDimX, k.gridDimY, k.gridDimZ = grid_x, 1, 1
            k.blockDimX, k.blockDimY, k.blockDimZ = block_x, 1, 1
            k.sharedMemBytes = 0
            k.kernelParams = ctypes.addressof(arg_ptrs)
            k.extra = 0
            if i == 0:
                in_deps, in_edges = deps, (dep_edges if deps else None)
            elif use_launch_order:
                in_deps, in_edges = [added[-1]], [lo_edge]
            else:
                in_deps, in_edges = [added[-1]], None
            kernel_node = _check_cuda_bindings(
                drv.cuGraphAddNode(raw, in_deps, in_edges, len(in_deps), params)
            )
            added.append(kernel_node)
        if no == 1 and use_launch_order:
            n_added = len(added)
            _check_cuda_bindings(
                drv.cuGraphAddDependencies(
                    raw, added, [outs[0]] * n_added, [out_edges[0]] * n_added, n_added
                )
            )
        elif no:
            _check_cuda_bindings(
                drv.cuGraphAddDependencies(raw, [added[-1]] * no, outs, out_edges, no)
            )
        if not keep_old:
            _check_cuda_bindings(drv.cuGraphDestroyNode(node))
    except Exception:
        for kn in added:
            drv.cuGraphDestroyNode(kn)
        raise

    if old_tools_id is not None:
        new_tools_ids = [
            _check_cuda_bindings(rt.cudaGraphNodeGetToolsId(kn)) for kn in added
        ]
        transfer_node_annotations(old_tools_id, new_tools_ids, keep_old=keep_old)
    return added


def _replace_node_with_kernel(
    raw: Any,
    node: Any,
    device: int,
    func: int,
    grid_x: int,
    block_x: int,
    arg_bufs: list[ctypes._SimpleCData],
    carry_annotations: bool,
) -> Any:
    """Replace ``node`` in ``raw`` with a 1-D kernel node, preserving incoming
    and outgoing dependencies, edge data, and ``mark_kernels`` annotations."""
    return _replace_node_with_kernels(
        raw, node, [(device, func, grid_x, block_x, arg_bufs)], carry_annotations
    )[0]


def _get_rewritable_graph_nodes(raw: Any, target_types: Any) -> list[tuple[Any, Any]]:
    """Return ``(node, node_type)`` pairs matching ``target_types`` in ``raw``,
    raising before any mutation if the graph contains memory allocation/free
    nodes (which forbid node destruction)."""
    from torch.cuda._graph_annotations import _get_graph_nodes, _get_node_type

    drv: Any = _cuda_driver
    targets = target_types if isinstance(target_types, tuple) else (target_types,)
    mem_types = (
        drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEM_ALLOC,
        drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEM_FREE,
    )
    matches: list[tuple[Any, Any]] = []
    has_mem_node = False
    for node in _get_graph_nodes(raw):
        # Driver node-type query: the runtime one fails on batch-mem-op nodes.
        ntype = _get_node_type(node)
        if ntype in targets:
            matches.append((node, ntype))
        elif ntype in mem_types:
            has_mem_node = True
    if matches and has_mem_node:
        raise RuntimeError(
            "cannot rewrite nodes in a graph containing memory allocation or free nodes"
        )
    return matches


def _rewrite_small_memset_nodes(graph: CUDAGraph, max_bytes: int) -> int:
    """Replace the memset nodes of at most ``max_bytes`` bytes in ``graph``'s captured
    ``cudaGraph_t`` with fill-kernel nodes; returns the number of nodes rewritten. See
    :func:`rewrite_small_memsets`."""
    from torch.cuda import _graph_annotations
    from torch.cuda._graph_annotations import _is_tools_id_unavailable

    drv: Any = _cuda_driver
    rt: Any = _cuda_runtime
    raw = graph.raw_cuda_graph()
    carry_annotations = (
        _graph_annotations._annotations_enabled and not _is_tools_id_unavailable()
    )
    rewritten = 0
    for node, _ in _get_rewritable_graph_nodes(
        raw, drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMSET
    ):
        p = _check_cuda_bindings(rt.cudaGraphMemsetNodeGetParams(node))
        if int(p.height) != 1 or int(p.elementSize) != 1:
            continue
        nbytes = int(p.width)
        if nbytes == 0 or nbytes > max_bytes:
            continue
        dst, value = int(p.dst), int(p.value) & 0xFF
        device = int(_check_cuda_bindings(rt.cudaPointerGetAttributes(dst)).device)
        fill_func = _get_graph_fill_kernel(device)
        block_x = torch._C._cuda_graph_fill_block_size
        prefix = (16 - (dst & 15)) & 15
        nvec = max(0, nbytes - prefix) >> 4
        grid_x = max(1, min((nvec + block_x - 1) // block_x, 0x7FFFFFFF))
        arg_bufs: list[ctypes._SimpleCData] = [
            ctypes.c_uint64(dst),
            ctypes.c_uint8(value),
            ctypes.c_uint64(nbytes),
        ]
        _replace_node_with_kernel(
            raw, node, device, fill_func, grid_x, block_x, arg_bufs, carry_annotations
        )
        rewritten += 1
    return rewritten


def rewrite_small_memsets(*, max_bytes: int = 8192) -> Callable[[CUDAGraph], None]:
    r"""Return a capture-end hook that replaces the memset nodes of at most
    ``max_bytes`` bytes in the captured graph (what ``zero_()`` on a small dense tensor
    records) with fill-kernel nodes, keeping their dependencies, edge data and
    ``mark_kernels`` annotations. The memory a replay writes is unchanged. What graph
    inspection reports is not: node types, counts and handles from
    :meth:`CUDAGraph.raw_cuda_graph`, the output of ``get_graph_data`` and
    :func:`export_dot`, and profiler traces, where those ``Memset`` events become fill
    kernels.

    Nothing registers this hook by default. Register it on the graphs that should be
    rewritten with :meth:`CUDAGraph.register_capture_end_hook`, or for every graph of
    the process with :func:`register_graph_capture_end_hook`::

        g = torch.cuda.CUDAGraph()
        g.register_capture_end_hook(torch.cuda.graphs.rewrite_small_memsets())

    Whether it helps depends on the graph: a small memset node replays slower than a
    kernel node and interrupts the launch pipelining of the kernels around it, but
    whether the replacement kernel is scheduled together with its neighbours depends on
    conditions that are not a stable interface. Measure replay time before enabling it.

    Only what ``cudaMemsetAsync`` records (1-D, byte-sized elements) is rewritten; nodes
    inside child or conditional graphs are left alone. A node that cannot be rewritten
    raises: with a per-graph registration the error propagates out of the capture, while
    global hooks have their errors swallowed like those of any other global hook. In
    particular, a graph that contains memory allocation or free nodes does not allow
    nodes to be destroyed, so the hook raises on it.

    Annotations are carried over only when the hook runs at the end of a capture made
    with ``torch.cuda.graph(..., enable_annotations=True)``. Two cases are neither
    detected nor supported: a memset captured on a green-context stream, and a memset
    whose destination belongs to another device than the stream it was captured on.

    Requires the cuda-bindings package (13.2 or newer) and a CUDA 13.2 or newer driver;
    raises :class:`RuntimeError` otherwise.

    .. warning::
        This API is in beta and may change in future releases.
    """
    if torch.version.cuda is None or torch.version.hip is not None:
        raise RuntimeError("rewrite_small_memsets is only supported on Nvidia CUDA")
    _require_cuda_bindings()
    from torch.cuda._utils import _ensure_cuda_version

    _ensure_cuda_version(
        13020,
        "rewrite_small_memsets requires a CUDA 13.2+ driver and cuda-bindings 13.2+",
    )
    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be positive, got {max_bytes}")

    def _hook(cuda_graph: CUDAGraph) -> None:
        _rewrite_small_memset_nodes(cuda_graph, max_bytes)

    return _hook


def _is_local_gpu_segment(
    cur: int, device: int, page_size: int, cache: dict[tuple[int, int], bool]
) -> tuple[bool, int]:
    """Return ``(is_local, segment_end)`` for the backing mapping at ``cur`` on
    ``device`` (includes self-imported FABRIC VMM/mempool handles; rejects peer
    GPUs, cross-host MNNVL GPU-0 imports, and multicast mappings)."""
    raw_ptr_fn, raw_mp_fn = _get_raw_driver_attr_fns()
    if not raw_ptr_fn:
        return False, 0

    drv: Any = _cuda_driver
    cu_ok = drv.CUresult.CUDA_SUCCESS
    pa = drv.CUpointer_attribute
    loc_dev = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE

    if _query_ptr_attr(
        raw_ptr_fn, pa.CU_POINTER_ATTRIBUTE_MEMORY_TYPE, cur, ctypes.c_uint32
    ) != int(drv.CUmemorytype.CU_MEMORYTYPE_DEVICE):
        return False, 0
    if (
        _query_ptr_attr(
            raw_ptr_fn, pa.CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, cur, ctypes.c_int
        )
        != device
    ):
        return False, 0

    # Resolve the individual backing mapping segment so mixed-device VMM
    # reservations and expandable segments are checked per segment.
    mbase = _query_ptr_attr(
        raw_ptr_fn, pa.CU_POINTER_ATTRIBUTE_MAPPING_BASE_ADDR, cur, ctypes.c_uint64
    )
    msize = _query_ptr_attr(
        raw_ptr_fn, pa.CU_POINTER_ATTRIBUTE_MAPPING_SIZE, cur, ctypes.c_uint64
    )
    if mbase is None or not msize:
        return False, 0
    seg_base, seg_end = mbase, mbase + msize
    if seg_end <= cur:
        return False, 0

    cache_key = (device, seg_base)
    if cache_key in cache:
        return cache[cache_key], seg_end

    # Verify VMM allocation location (DEVICE_ORDINAL can report the reservation's
    # device for a same-host peer chunk mapped into the same reservation).
    hrc, hdl = drv.cuMemRetainAllocationHandle(cur)
    if hrc == cu_ok:
        try:
            prc, prop = drv.cuMemGetAllocationPropertiesFromHandle(hdl)
            if (
                prc != cu_ok
                or prop.location.type != loc_dev
                or int(prop.location.id) != device
            ):
                cache[cache_key] = False
                return False, seg_end
        finally:
            drv.cuMemRelease(hdl)

    # Mempool allocations (cudaMallocAsync, local/self-imported vs remote pools).
    mp = _query_ptr_attr(
        raw_ptr_fn, pa.CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE, cur, ctypes.c_void_p
    )
    if mp:
        is_local = False
        if raw_mp_fn:
            ma = drv.CUmemPool_attribute
            lt, li = ctypes.c_int(-1), ctypes.c_int(-1)
            r_lt = raw_mp_fn(
                mp, int(ma.CU_MEMPOOL_ATTR_LOCATION_TYPE), ctypes.byref(lt)
            )
            r_li = raw_mp_fn(mp, int(ma.CU_MEMPOOL_ATTR_LOCATION_ID), ctypes.byref(li))
            is_local = (
                r_lt == 0
                and r_li == 0
                and lt.value == int(loc_dev)
                and li.value == device
            )
        cache[cache_key] = is_local
        return is_local, seg_end

    # All non-mempool allocations (cudaMalloc, expandable segments, local/self-
    # imported VMM, creator-side or imported multicast, cross-host MNNVL peer
    # imports): 1-page DMA_BUF_FD succeeds only for local physical pages on this
    # host and rejects cross-host fabric imports and multicast mappings (even
    # creator-side exportable multicast objects that report nonzero
    # ALLOWED_HANDLE_TYPES and DEVICE/0).
    _ensure_dma_buf_supported(device)
    err, fd = drv.cuMemGetHandleForAddressRange(
        cur & ~(page_size - 1),
        page_size,
        drv.CUmemRangeHandleType.CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
        0,
    )
    if err == cu_ok:
        if int(fd) >= 0:
            os.close(int(fd))
        cache[cache_key] = True
        return True, seg_end
    cache[cache_key] = False
    return False, seg_end


def _is_local_gpu_range(
    ptr: int,
    nbytes: int,
    device: int,
    page_size: int,
    cache: dict[tuple[int, int], bool],
) -> bool:
    cur, end = ptr, ptr + nbytes
    while cur < end:
        ok, seg_end = _is_local_gpu_segment(cur, device, page_size, cache)
        if not ok or seg_end <= cur:
            return False
        cur = seg_end
    return True


def _ensure_dma_buf_supported(device: int) -> None:
    if _dma_buf_supported_cache.get(device):
        return
    drv: Any = _cuda_driver
    err, supported = drv.cuDeviceGetAttribute(
        drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, device
    )
    if err != drv.CUresult.CUDA_SUCCESS or not supported:
        raise RuntimeError(
            f"rewrite_d2d_memcpys requires DMA-BUF support on device {device} "
            f"(CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED returned {err}, value={supported})"
        )
    _dma_buf_supported_cache[device] = True


def _prepare_d2d_copy_kernel(
    dst: int,
    src: int,
    nbytes: int,
    raw_ptr_fn: Any,
    page_size: int,
    seg_cache: dict[tuple[int, int], bool],
) -> _KernelSpec | None:
    """Validate that ``(dst, src, nbytes)`` is an eligible non-overlapping
    intra-device local GPU copy and return
    ``(device, func, grid_x, block_x, arg_bufs)`` or ``None`` if ineligible."""
    if nbytes == 0 or src == 0 or dst == 0:
        return None
    # Leave overlapping ranges (including src == dst) on the original node.
    if src < dst + nbytes and dst < src + nbytes:
        return None

    drv: Any = _cuda_driver
    pa = drv.CUpointer_attribute
    dev_mem = int(drv.CUmemorytype.CU_MEMORYTYPE_DEVICE)
    if (
        _query_ptr_attr(
            raw_ptr_fn, pa.CU_POINTER_ATTRIBUTE_MEMORY_TYPE, dst, ctypes.c_uint
        )
        != dev_mem
        or _query_ptr_attr(
            raw_ptr_fn, pa.CU_POINTER_ATTRIBUTE_MEMORY_TYPE, src, ctypes.c_uint
        )
        != dev_mem
    ):
        return None
    device = _query_ptr_attr(
        raw_ptr_fn, pa.CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, dst, ctypes.c_int
    )
    if device is None:
        return None
    if (
        _query_ptr_attr(
            raw_ptr_fn, pa.CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, src, ctypes.c_int
        )
        != device
    ):
        return None

    with torch.cuda.device(device):
        if not _is_local_gpu_range(dst, nbytes, device, page_size, seg_cache):
            return None
        if not _is_local_gpu_range(src, nbytes, device, page_size, seg_cache):
            return None

    (
        small_1b_func,
        small_4b_func,
        small_16b_func,
        aligned_func,
        misaligned_func,
    ) = _get_graph_memcpy_kernels(device)
    block_x = torch._C._cuda_graph_memcpy_block_size
    bulk_shift = torch._C._cuda_graph_memcpy_bulk_shift
    bulk_mask = (1 << bulk_shift) - 1
    edge_bytes = block_x * 16
    arg_bufs: list[ctypes._SimpleCData]
    if nbytes <= (2 << 20):
        if nbytes >= (256 << 10) and ((dst - src) & 15) == 0:
            vs, func = 4, small_16b_func
        elif ((dst - src) & 3) == 0:
            vs, func = 2, small_4b_func
        else:
            vs, func = 0, small_1b_func
        block_bytes = block_x << vs
        grid_x = (nbytes + block_bytes - 1) // block_bytes
        arg_bufs = [
            ctypes.c_uint64(dst),
            ctypes.c_uint64(src),
            ctypes.c_uint64(nbytes),
        ]
    elif ((dst - src) & 15) == 0:
        prefix = (32 - (dst & 31)) & 31
        body = nbytes - prefix
        full_blocks = body >> bulk_shift
        tail = body - (full_blocks << bulk_shift)
        edge_blocks = (
            max(1, (tail + edge_bytes - 1) // edge_bytes) if (prefix or tail) else 0
        )
        grid_x, func = full_blocks + edge_blocks, aligned_func
        arg_bufs = [
            ctypes.c_uint64(dst),
            ctypes.c_uint64(src),
            ctypes.c_uint64(nbytes),
            ctypes.c_uint64(full_blocks),
            ctypes.c_uint32(edge_blocks),
        ]
    else:
        prefix = (16 - (dst & 15)) & 15
        body = nbytes - prefix
        full_blocks = body >> bulk_shift
        if (body & bulk_mask) < 16 and full_blocks > 0:
            full_blocks -= 1
        tail = body - (full_blocks << bulk_shift)
        edge_blocks = max(1, (tail + edge_bytes - 1) // edge_bytes)
        grid_x, func = full_blocks + edge_blocks, misaligned_func
        arg_bufs = [
            ctypes.c_uint64(dst),
            ctypes.c_uint64(src),
            ctypes.c_uint64(nbytes),
            ctypes.c_uint64(full_blocks),
            ctypes.c_uint32(edge_blocks),
        ]

    if grid_x > 0x7FFFFFFF:
        return None
    return device, func, grid_x, block_x, arg_bufs


def _rewrite_d2d_memcpy_batch_node(
    raw: Any,
    node: Any,
    raw_ptr_fn: Any,
    page_size: int,
    seg_cache: dict[tuple[int, int], bool],
    carry_annotations: bool,
) -> int:
    """Rewrite eligible ``flags == 0`` local D2D entries of a ``MEMCPY_BATCH``
    node (from ``cudaMemcpyWithAttributesAsync`` / ``cudaMemcpyBatchAsync``)
    into a chain of single-kernel copy nodes.

    Requires ``cuda-bindings >= 13.5`` (which exposes
    ``CU_GRAPH_NODE_TYPE_MEMCPY_BATCH`` and ``CUgraphNodeParams.memcpyBatch``).
    If every active entry is rewritten, the batch node is destroyed; if some
    entries remain ineligible (e.g. ``PreferOverlapWithCompute`` or remote/host
    copies), the batch node is shrunk in place via ``cuGraphNodeSetParams`` to
    hold only those remaining entries.
    """
    drv: Any = _cuda_driver
    rt: Any = _cuda_runtime
    batch_type = drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMCPY_BATCH
    node_params = _check_cuda_bindings(drv.cuGraphNodeGetParams(node))
    if node_params.type != batch_type:
        return 0
    mb = node_params.memcpyBatch
    count, num_attrs = int(mb.count), int(mb.numAttrs)
    if (
        count == 0
        or num_attrs == 0
        or not mb.dsts
        or not mb.srcs
        or not mb.sizes
        or not mb.attrs
        or not mb.attrsIdxs
    ):
        return 0

    # Copy all driver-owned parameter arrays into Python before any mutation.
    sizes = list((ctypes.c_size_t * count).from_address(int(mb.sizes)))
    attr_idxs = list((ctypes.c_size_t * num_attrs).from_address(int(mb.attrsIdxs)))
    if (
        attr_idxs[0] != 0
        or any(attr_idxs[k] >= attr_idxs[k + 1] for k in range(num_attrs - 1))
        or attr_idxs[-1] >= count
    ):
        return 0
    dsts = list(mb.dsts)
    srcs = list(mb.srcs)
    attrs = list(mb.attrs)
    ctx_val = mb.ctx

    rewritable: list[_KernelSpec] = []
    kept: list[tuple[Any, Any, int, int]] = []
    attr_k = 0
    for i in range(count):
        if attr_k + 1 < num_attrs and i == attr_idxs[attr_k + 1]:
            attr_k += 1
        sz = sizes[i]
        if sz == 0:
            continue
        dst, src = dsts[i], srcs[i]
        if int(attrs[attr_k].flags) == 0:
            spec = _prepare_d2d_copy_kernel(
                int(dst), int(src), sz, raw_ptr_fn, page_size, seg_cache
            )
            if spec is not None:
                rewritable.append(spec)
                continue
        kept.append((dst, src, sz, attr_k))

    if not rewritable:
        return 0

    if not kept:
        _replace_node_with_kernels(
            raw, node, rewritable, carry_annotations, keep_old=False
        )
        return len(rewritable)

    # Mixed batch: add replacement kernels first (without transferring
    # annotations yet), shrink the batch node in place, and roll back the added
    # kernels if cuGraphNodeSetParams fails.
    from torch.cuda._graph_annotations import transfer_node_annotations

    old_tools_id = (
        _check_cuda_bindings(rt.cudaGraphNodeGetToolsId(node))
        if carry_annotations
        else None
    )
    added = _replace_node_with_kernels(
        raw, node, rewritable, carry_annotations=False, keep_old=True
    )
    kept_n = len(kept)
    sz_arr = (ctypes.c_size_t * kept_n)(*(e[2] for e in kept))
    packed_attrs: list[Any] = []
    packed_idxs: list[int] = []
    prev_attr_k: int | None = None
    for idx, (_, _, _, k) in enumerate(kept):
        if k != prev_attr_k:
            packed_attrs.append(attrs[k])
            packed_idxs.append(idx)
            prev_attr_k = k
    idx_arr = (ctypes.c_size_t * len(packed_idxs))(*packed_idxs)
    shrunk = drv.CUgraphNodeParams()
    shrunk.type = batch_type
    smb = shrunk.memcpyBatch
    smb.set_dsts_srcs([e[0] for e in kept], [e[1] for e in kept])
    smb.sizes = ctypes.addressof(sz_arr)
    smb.attrs = packed_attrs
    smb.attrsIdxs = ctypes.addressof(idx_arr)
    smb.numAttrs = len(packed_attrs)
    smb.ctx = ctx_val
    try:
        _check_cuda_bindings(drv.cuGraphNodeSetParams(node, shrunk))
    except Exception:
        for kn in added:
            drv.cuGraphDestroyNode(kn)
        raise

    if old_tools_id is not None:
        new_tools_ids = [
            _check_cuda_bindings(rt.cudaGraphNodeGetToolsId(kn)) for kn in added
        ]
        transfer_node_annotations(old_tools_id, new_tools_ids, keep_old=True)
    return len(rewritable)


def _rewrite_d2d_memcpy_nodes(graph: CUDAGraph) -> int:
    """Replace intra-device 1-D D2D memcpy nodes (and, with ``cuda-bindings >= 13.5``,
    ``flags == 0`` local D2D entries of ``MEMCPY_BATCH`` nodes) in ``graph``'s
    captured ``cudaGraph_t`` with single-kernel copy nodes; returns the count of
    copies rewritten."""
    from torch.cuda import _graph_annotations
    from torch.cuda._graph_annotations import _is_tools_id_unavailable

    drv: Any = _cuda_driver
    rt: Any = _cuda_runtime
    raw_ptr_fn, _ = _get_raw_driver_attr_fns()
    if not raw_ptr_fn:
        return 0
    raw = graph.raw_cuda_graph()
    memcpy_type = drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMCPY
    batch_type = getattr(drv.CUgraphNodeType, "CU_GRAPH_NODE_TYPE_MEMCPY_BATCH", None)
    target_types = (
        (memcpy_type, batch_type) if batch_type is not None else (memcpy_type,)
    )
    carry_annotations = (
        _graph_annotations._annotations_enabled and not _is_tools_id_unavailable()
    )
    page_size = os.sysconf("SC_PAGESIZE")
    seg_cache: dict[tuple[int, int], bool] = {}

    rewritten = 0
    for node, ntype in _get_rewritable_graph_nodes(raw, target_types):
        if batch_type is not None and ntype == batch_type:
            rewritten += _rewrite_d2d_memcpy_batch_node(
                raw,
                node,
                raw_ptr_fn,
                page_size,
                seg_cache,
                carry_annotations,
            )
            continue

        p = _check_cuda_bindings(rt.cudaGraphMemcpyNodeGetParams(node))
        # Do not filter on p.kind: CUDA lowers copies between local device
        # pointers to two compute kernels even when recorded as H2D or D2H.
        if int(p.srcArray) != 0 or int(p.dstArray) != 0:
            continue
        if int(p.extent.height) != 1 or int(p.extent.depth) != 1:
            continue
        if any(
            int(v) != 0
            for v in (
                p.srcPos.x,
                p.srcPos.y,
                p.srcPos.z,
                p.dstPos.x,
                p.dstPos.y,
                p.dstPos.z,
            )
        ):
            continue
        spec = _prepare_d2d_copy_kernel(
            int(p.dstPtr.ptr),
            int(p.srcPtr.ptr),
            int(p.extent.width),
            raw_ptr_fn,
            page_size,
            seg_cache,
        )
        if spec is None:
            continue
        _replace_node_with_kernel(raw, node, *spec, carry_annotations)
        rewritten += 1
    return rewritten


def rewrite_d2d_memcpys() -> Callable[[CUDAGraph], None]:
    r"""Return a capture-end hook that replaces intra-device 1-D device-to-device
    memcpy nodes in the captured graph with single-kernel copy nodes, keeping their
    dependencies, edge data and ``mark_kernels`` annotations.

    CUDA graph instantiation normally lowers each intra-device D2D memcpy node (and
    each ``flags == 0`` local D2D entry of a ``CU_GRAPH_NODE_TYPE_MEMCPY_BATCH`` node
    from ``cudaMemcpyWithAttributesAsync`` / ``cudaMemcpyBatchAsync``) to two
    executable compute-kernel nodes (marking the second inactive when unused, which
    still adds launch overhead and breaks 1-to-1 CUPTI attribution). Replacing local
    D2D copies with a single copy kernel avoids the 2-node expansion while leaving
    host transfers, peer-to-peer transfers (including cross-host MNNVL peer GPU-0
    imports), multicast mappings, ``PreferOverlapWithCompute`` copies (``flags != 0``),
    overlapping ranges, and 2-D/3-D copies on the original memcpy nodes. A multi-entry
    ``MEMCPY_BATCH`` node is replaced by a per-entry chain of copy kernels (linked with
    ``CU_GRAPH_KERNEL_NODE_PORT_LAUNCH_ORDER`` on ``sm_90+``). When a ``MEMCPY_BATCH``
    node mixes eligible local ``flags == 0`` entries with ineligible ones, the eligible
    entries are split out as a kernel chain in parallel with the batch node, which is
    shrunk in place to retain the rest.

    Nothing registers this hook by default. Register it on the graphs that should be
    rewritten with :meth:`CUDAGraph.register_capture_end_hook`, or for every graph of
    the process with :func:`register_graph_capture_end_hook`::

        g = torch.cuda.CUDAGraph()
        g.register_capture_end_hook(torch.cuda.graphs.rewrite_d2d_memcpys())

    Nodes inside child or conditional graphs are left alone. Eligibility is determined
    from pointer attributes (not ``cudaMemcpyKind``). Graphs containing both memcpy
    (or ``MEMCPY_BATCH``) nodes and memory allocation or free nodes raise
    :class:`RuntimeError` before mutating the graph; other driver errors during node
    replacement roll back the current node and raise :class:`RuntimeError`. Annotations
    are carried over when captured with ``enable_annotations=True``. Memcpy nodes
    captured on a green-context stream are neither detected nor supported.

    Requires Linux with DMA-BUF support (``CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED``),
    the cuda-bindings package (13.2 or newer; 13.5 or newer to rewrite
    ``MEMCPY_BATCH`` nodes), and a CUDA 13.2 or newer driver (13.5 or newer for
    ``MEMCPY_BATCH``); raises :class:`RuntimeError` otherwise.

    .. warning::
        This API is in beta and may change in future releases.
    """
    if torch.version.cuda is None or torch.version.hip is not None:
        raise RuntimeError("rewrite_d2d_memcpys is only supported on Nvidia CUDA")
    if sys.platform == "win32":
        raise RuntimeError("rewrite_d2d_memcpys is not supported on Windows")
    _require_cuda_bindings()
    from torch.cuda._utils import _ensure_cuda_version

    _ensure_cuda_version(
        13020,
        "rewrite_d2d_memcpys requires a CUDA 13.2+ driver and cuda-bindings 13.2+",
    )
    # Check DMA-BUF support eagerly only if CUDA is already initialized so
    # creating the hook never initializes the driver behind torch.cuda._lazy_init.
    if torch.cuda.is_initialized():
        _ensure_dma_buf_supported(torch.cuda.current_device())

    def _hook(cuda_graph: CUDAGraph) -> None:
        _rewrite_d2d_memcpy_nodes(cuda_graph)

    return _hook


class _RetainedCallbacks:
    r"""Holds destroy callbacks and retained objects for a single capture cycle
    of a :class:`CUDAGraph`.

    A :class:`CUDAGraph` owns one of these and arms a :func:`weakref.finalize`
    bound to :meth:`fire`. The holder deliberately does NOT reference the graph,
    so the finalizer cannot keep the graph alive; :meth:`fire` can still sync the
    replay streams because they are mirrored onto the holder, not read off the
    graph. Callbacks and objects live in ``OrderedDict``s keyed by
    ``RemovableHandle`` id so registrations can be individually removed.
    """

    def __init__(self) -> None:
        self.callbacks: OrderedDict[int, Callable[[], None]] = OrderedDict()
        self.objects: OrderedDict[int, object] = OrderedDict()
        # Streams the graph was replayed on; drained before firing. A set (not a
        # single stream) because concurrent replays on multiple streams leave
        # work in flight on all of them and we cannot know which finishes last.
        # Stream hashes/compares by value, so same-stream replays dedup to one
        # entry -- the common case. Only populated when a caller requested sync.
        self.replay_streams: set[torch.cuda.Stream] = set()
        self.sync_before_fire: bool = False
        self._fired: bool = False

    def fire(self) -> None:
        # Fired at most once (guards the reset()-then-destroy double trigger).
        if self._fired:
            return
        self._fired = True
        if self.sync_before_fire:
            # Drain in-flight replays before releasing anything the graph may
            # reference. Guarded so a sync failure does not skip the callbacks.
            for stream in self.replay_streams:
                try:
                    stream.synchronize()
                except Exception:
                    pass
        for cb in list(self.callbacks.values()):
            try:
                cb()
            except Exception:
                pass  # match finalizer semantics: swallow, don't abort the rest
        self.callbacks.clear()
        self.objects.clear()


# Global CUDA-graph lifecycle hooks (the module-level counterpart of the per-graph
# _capture_start_hooks / _capture_end_hooks / _post_instantiate_hooks / _replay_*_hooks). A
# consumer (e.g. a profiler observer) registers a hook that fires for every graph, so the graph
# code stays free of consumer knowledge and a consumer sees captures of graphs it did not build
# (an inductor or NCCL capture); registering a hook is the opt-in. Keyed by RemovableHandle id.
# The fan-out (_run_global_hooks) swallows per-hook errors so one consumer cannot break a graph
# lifecycle step for another -- unlike the per-graph hooks, whose errors propagate to the owner
# (unless suppressed while unwinding an exception in torch.cuda.graph.__exit__).
_global_capture_start_hooks: OrderedDict[int, Callable[[CUDAGraph], None]] = (
    OrderedDict()
)
_global_capture_end_hooks: OrderedDict[int, Callable[[CUDAGraph], None]] = OrderedDict()
_global_instantiate_hooks: OrderedDict[int, Callable[[CUDAGraph], None]] = OrderedDict()
_global_replay_start_hooks: OrderedDict[int, Callable[[CUDAGraph], None]] = (
    OrderedDict()
)
_global_replay_end_hooks: OrderedDict[int, Callable[[CUDAGraph], None]] = OrderedDict()


def _register_global_hook(
    registry: OrderedDict[int, Callable[[CUDAGraph], None]],
    fn: Callable[[CUDAGraph], None],
) -> RemovableHandle:
    from torch.utils.hooks import RemovableHandle

    handle = RemovableHandle(registry)
    registry[handle.id] = fn
    return handle


def _run_global_hooks(
    registry: OrderedDict[int, Callable[[CUDAGraph], None]],
    torch_cuda_graph: CUDAGraph,
) -> None:
    for fn in list(registry.values()):
        try:
            fn(torch_cuda_graph)
        except Exception:
            pass


def register_graph_capture_start_hook(
    fn: Callable[[CUDAGraph], None],
) -> RemovableHandle:
    """Register a hook run with each CUDA graph as its capture begins. Returns a
    RemovableHandle; call ``.remove()`` to unregister.

    .. warning::
        The hook runs with capture already live on the current stream, so it must not issue
        CUDA work: anything it launches is captured into the graph, and under the default
        ``"global"`` capture error mode an unsafe call (e.g. an allocation) raises. Querying
        capture state is fine. Do preparation that needs CUDA before the capture instead.
    """
    return _register_global_hook(_global_capture_start_hooks, fn)


def register_graph_capture_end_hook(
    fn: Callable[[CUDAGraph], None],
) -> RemovableHandle:
    """Register a hook run with each CUDA graph when its capture ends, while the captured
    ``cudaGraph_t`` is still live (see :meth:`CUDAGraph.register_capture_end_hook`). Returns a
    RemovableHandle; call ``.remove()`` to unregister."""
    return _register_global_hook(_global_capture_end_hooks, fn)


def register_graph_instantiate_hook(
    fn: Callable[[CUDAGraph], None],
) -> RemovableHandle:
    """Register a hook run with each CUDA graph right after it is instantiated. Returns a
    RemovableHandle; call ``.remove()`` to unregister."""
    return _register_global_hook(_global_instantiate_hooks, fn)


def register_graph_replay_start_hook(
    fn: Callable[[CUDAGraph], None],
) -> RemovableHandle:
    """Register a hook run with each CUDA graph at the start of every replay, just before it
    is launched. Returns a RemovableHandle; call ``.remove()`` to unregister.

    .. note::
        Replay is the hot path and this fires for EVERY graph on EVERY replay -- keep it
        cheap. With nothing registered the cost is a single dict emptiness check.
    """
    return _register_global_hook(_global_replay_start_hooks, fn)


def register_graph_replay_end_hook(
    fn: Callable[[CUDAGraph], None],
) -> RemovableHandle:
    """Register a hook run with each CUDA graph at the end of every replay, once the replay is
    *enqueued* (the launch is asynchronous, so the GPU work has not completed). Fires even if
    the launch raised, so a start hook is always balanced by an end. Returns a RemovableHandle;
    call ``.remove()`` to unregister. See the hot-path note on
    :func:`register_graph_replay_start_hook`."""
    return _register_global_hook(_global_replay_end_hooks, fn)


# Graph-destroy hooks receive all graph ids owned by the destroyed capture, after
# its annotation entries have been removed.
_global_destroy_hooks: OrderedDict[int, Callable[[set[int]], None]] = OrderedDict()


def register_graph_destroy_hook(fn: Callable[[set[int]], None]) -> RemovableHandle:
    """Register ``fn(graph_ids)`` to run when a CUDA graph is destroyed. Returns a handle whose
    ``remove()`` unregisters it."""
    from torch.utils.hooks import RemovableHandle

    handle = RemovableHandle(_global_destroy_hooks)
    _global_destroy_hooks[handle.id] = fn
    return handle


def _run_graph_destroy_hooks(graph_ids: set[int]) -> None:
    """Invoke every registered hook with the destroyed graph ids, swallowing per-hook
    errors so one failure does not abort the rest (matching the destroy-callback fire
    semantics). The single entry point a graph's destroy callback calls."""
    for fn in list(_global_destroy_hooks.values()):
        try:
            fn(graph_ids)
        except Exception:
            pass


# Python shim helps Sphinx process docstrings more reliably.
class CUDAGraph(_CUDAGraph):
    r"""Wrapper around a CUDA graph.

    Arguments:
        keep_graph (bool, optional): If ``keep_graph=False``, the
            cudaGraphExec_t will be instantiated on GPU at the end of
            ``capture_end`` and the underlying cudaGraph_t will be
            destroyed. Users who want to query or otherwise modify the
            underlying cudaGraph_t before instantiation can set
            ``keep_graph=True`` and access it via ``raw_cuda_graph`` after
            ``capture_end``. Note that the cudaGraphExec_t will not be
            instantiated at the end of ``capture_end`` in this
            case. Instead, it will be instantiated via an explicit call
            to ``instantiate`` or automatically on the first call to
            ``replay`` if ``instantiate`` was not already called. Calling
            ``instantiate`` manually before ``replay`` is recommended to
            prevent increased latency on the first call to ``replay``. It
            is allowed to modify the raw cudaGraph_t after first calling
            ``instantiate``, but the user must call ``instantiate`` again
            manually to make sure the instantiated graph has these
            changes. Pytorch has no means of tracking these changes.
        num_rng_states (int, optional): Number of RNG seed/offset pairs to
            allocate before capture. Each distinct generator state first used
            during capture takes one pair; repeated use shares that pair.
            Exceeding this count raises an error. Unused pairs are released
            after capture. Default: ``8``. Set to ``0`` for non-RNG graphs.

    .. warning::
        This API is in beta and may change in future releases.

    """

    _tracker: _CUDAGraphInputLivenessTracker | None
    # Read-only property exposed from the C++ _CUDAGraph base via pybind;
    # annotated (not assigned) so the type checker sees it without shadowing it.
    _has_graph_exec: bool
    # Stays None unless maybe_stamp_capture_root stamps it at capture_begin
    # (requires annotations enabled and cudaGraphNodeGetToolsId available).
    _capture_graph_id: int | None
    # Exec graph id the recorded annotations are currently keyed to, or None
    # before the first remap. Lets a re-instantiate (which produces a fresh exec
    # id) rekey annotations from the previous exec id to the new one.
    _remapped_exec_id: int | None
    # Key space the recorded annotations stay in: "exec" rekeys them to each exec
    # graph, "source" leaves them on the capture graph for consumers reading CUPTI's
    # sourceGraphNodeId. Stamped from annotation_config at capture_begin.
    _annotation_key_by: str
    # Executable, capture, and body graph ids whose registry entries and consumer
    # state must be removed when this capture is reset or destroyed.
    _recorded_exec_ids: set[int]
    _keep_graph: bool
    _capture_device: int | None
    # User hooks fired by capture_begin / capture_end / instantiate (see register_*_hook).
    _capture_start_hooks: dict[int, Callable[[CUDAGraph], None]]
    _capture_end_hooks: dict[int, Callable[[CUDAGraph], None]]
    _post_instantiate_hooks: dict[int, Callable[[CUDAGraph], None]]
    # Transient get_graph_data() cache shared across a single instantiate()'s
    # post-instantiate hooks, so multiple consumers (dependency recording, an
    # export_graph_data dump) query the topology once instead of once each.
    # Only populated while _caching_graph_data is set; dropped right after the
    # hooks run so the topology is not retained for the graph's lifetime.
    _caching_graph_data: bool
    _instantiate_graph_data: dict | None
    # Replay lifecycle hooks, fired around each replay (hot path -- only iterated
    # when non-empty). See register_replay_start_hook / register_replay_end_hook.
    _replay_start_hooks: dict[int, Callable[[CUDAGraph], None]]
    _replay_end_hooks: dict[int, Callable[[CUDAGraph], None]]
    # Destroy callbacks / retained objects for the current capture cycle, plus
    # the weakref.finalize armed on this graph that fires the holder on
    # collection. reset() fires the current holder and re-arms a fresh pair.
    _retained: _RetainedCallbacks
    _retained_finalizer: weakref.finalize | None

    def __new__(cls, keep_graph: bool = False, num_rng_states: int = 8) -> Self:
        instance = super().__new__(cls, keep_graph, num_rng_states)
        instance._tracker = None
        instance._capture_graph_id = None
        instance._remapped_exec_id = None
        instance._annotation_key_by = "exec"
        instance._recorded_exec_ids = set()
        instance._keep_graph = keep_graph
        instance._capture_device = None
        # OrderedDict (not dict): RemovableHandle weak-references the mapping.
        instance._capture_start_hooks = OrderedDict()
        instance._capture_end_hooks = OrderedDict()
        instance._post_instantiate_hooks = OrderedDict()
        instance._caching_graph_data = False
        instance._instantiate_graph_data = None
        instance._replay_start_hooks = OrderedDict()
        instance._replay_end_hooks = OrderedDict()
        instance._retained_finalizer = None
        instance._arm_retained()
        return instance

    def _arm_retained(self) -> None:
        # Install a fresh destroy-callback holder and finalizer. The finalizer is
        # bound to the holder, NOT to `self`: a finalizer arg referencing the
        # graph would keep it alive forever and never fire. The holder does not
        # point back at the graph, so fire() can still sync the last replay
        # stream off it without pinning the graph.
        self._retained = _RetainedCallbacks()
        self._retained_finalizer = weakref.finalize(self, self._retained.fire)
        # Capture the mutable id set, never self: the finalizer must not retain the
        # graph. Arm even before any consumers register, including for deferred graphs.
        graph_ids = self._recorded_exec_ids

        def cleanup() -> None:
            if graph_ids:
                from torch.cuda._graph_annotations import remove_kernel_annotations

                remove_kernel_annotations(graph_ids)
            _run_graph_destroy_hooks(graph_ids)

        self.register_destroy_callback(cleanup)

    def register_capture_start_hook(
        self, hook: Callable[[CUDAGraph], None]
    ) -> RemovableHandle:
        r"""Register ``hook(graph)`` to run when capture begins on this graph, right
        after capture is under way on the current stream. Hooks fire in registration
        order. Returns a handle whose ``remove()`` deregisters the hook.

        .. warning::
            The hook runs inside the capture: any CUDA work it issues is captured into
            the graph, and under the default ``"global"`` capture error mode an unsafe
            call raises. See :func:`torch.cuda.graphs.register_graph_capture_start_hook`.
        """
        from torch.utils.hooks import RemovableHandle

        handle = RemovableHandle(self._capture_start_hooks)
        self._capture_start_hooks[handle.id] = hook
        return handle

    def register_capture_end_hook(
        self, hook: Callable[[CUDAGraph], None]
    ) -> RemovableHandle:
        r"""Register ``hook(graph)`` to run when capture ends, after capture
        completes but before the graph is finalized. The captured ``cudaGraph_t``
        is live (via :meth:`raw_cuda_graph`) for both ``keep_graph`` modes. Hooks
        fire in registration order. Returns a handle whose ``remove()``
        deregisters the hook.

        These hooks are best-effort: they do not run if ending the capture itself
        fails (a mid-capture error typically leaves a forked stream unjoined, so
        ``cudaStreamEndCapture`` raises), and a hook that raises prevents the ones
        registered after it from running. Anything that must happen exactly once
        per capture -- disarming a callback, releasing a subscription -- needs its
        own cleanup on the capture's error path rather than relying on this hook.
        """
        from torch.utils.hooks import RemovableHandle

        handle = RemovableHandle(self._capture_end_hooks)
        self._capture_end_hooks[handle.id] = hook
        return handle

    def register_post_instantiate_hook(
        self, hook: Callable[[CUDAGraph], None]
    ) -> RemovableHandle:
        r"""Register ``hook(graph)`` to run after each instantiation (including
        re-instantiation, which produces a fresh exec graph). The instantiated
        graph is available via :meth:`raw_cuda_graph_exec`. Hooks fire in
        registration order. Returns a handle whose ``remove()`` deregisters the
        hook.
        """
        from torch.utils.hooks import RemovableHandle

        handle = RemovableHandle(self._post_instantiate_hooks)
        self._post_instantiate_hooks[handle.id] = hook
        return handle

    def register_replay_start_hook(
        self, hook: Callable[[CUDAGraph], None]
    ) -> RemovableHandle:
        r"""Register ``hook(graph)`` to run at the start of every :meth:`replay`,
        just before the graph is launched (after any on-demand instantiation, so
        :meth:`raw_cuda_graph_exec` is valid). Hooks fire in registration order.
        Returns a handle whose ``remove()`` deregisters the hook.

        .. note::
            Replay is the hot path and a registered hook runs on every replay --
            keep it cheap. With no hook registered the cost is a single dict
            emptiness check.
        """
        from torch.utils.hooks import RemovableHandle

        handle = RemovableHandle(self._replay_start_hooks)
        self._replay_start_hooks[handle.id] = hook
        return handle

    def register_replay_end_hook(
        self, hook: Callable[[CUDAGraph], None]
    ) -> RemovableHandle:
        r"""Register ``hook(graph)`` to run at the end of every :meth:`replay`,
        just after the graph is launched. The launch is asynchronous, so the hook
        runs once the replay is *enqueued*, not once the GPU work completes. Hooks
        fire in registration order. Returns a handle whose ``remove()``
        deregisters the hook. See the hot-path note on
        :meth:`register_replay_start_hook`.

        End hooks fire even if the launch raises -- so a start hook is always
        balanced by an end -- and the launch error then propagates. (Start hooks
        that raise abort the replay before launch, and no end hook fires.)
        """
        from torch.utils.hooks import RemovableHandle

        handle = RemovableHandle(self._replay_end_hooks)
        self._replay_end_hooks[handle.id] = hook
        return handle

    def register_destroy_callback(
        self,
        cb: Callable[[], None],
        *,
        synchronize_before_release: bool = False,
    ) -> RemovableHandle:
        r"""Register ``cb()`` to run when this graph is destroyed (finalized) or
        explicitly :meth:`reset`, just before its CUDA resources are freed.
        Callbacks fire once per capture cycle, in registration order; exceptions
        are swallowed so one failure does not abort the rest. ``cb`` must NOT
        reference this graph: the finalizer that fires it is held by a global
        registry, so a callback reachable to the graph keeps the graph alive
        until interpreter exit (it is never collected, hence never fired).
        Returns a handle whose ``remove()`` deregisters the callback.

        Teardown may synchronize CUDA to release retained RNG buffers, but
        callbacks must not rely on this. ``cudaGraphExecDestroy`` frees an
        in-flight graph only asynchronously, so a callback that frees device
        memory the graph reads/writes is a use-after-free if a replay is still
        in flight. Pass ``synchronize_before_release=True`` to synchronize every
        stream this graph was replayed on before firing. Otherwise callbacks
        must not free anything the graph references.
        """
        from torch.utils.hooks import RemovableHandle

        if synchronize_before_release:
            self._retained.sync_before_fire = True
        handle = RemovableHandle(self._retained.callbacks)
        self._retained.callbacks[handle.id] = cb
        return handle

    def retain_object(
        self,
        obj: object,
        *,
        synchronize_before_release: bool = False,
    ) -> RemovableHandle:
        r"""Keep ``obj`` alive for this graph's current capture cycle and release
        it when the graph is destroyed (finalized) or explicitly :meth:`reset`.
        No callback runs; normal refcounting drops ``obj`` when the retained
        reference is released. Returns a handle whose ``remove()`` drops the
        retained reference early. As with :meth:`register_destroy_callback`,
        ``obj`` must NOT reference this graph, or the graph is kept alive until
        interpreter exit and ``obj`` is never released.

        ``synchronize_before_release`` has the same meaning and caveats as in
        :meth:`register_destroy_callback`: set it if releasing ``obj`` frees device
        memory the graph reads/writes (e.g. ``obj`` is the last reference to a
        tensor the graph uses) and replays may still be in flight.
        """
        from torch.utils.hooks import RemovableHandle

        if synchronize_before_release:
            self._retained.sync_before_fire = True
        handle = RemovableHandle(self._retained.objects)
        self._retained.objects[handle.id] = obj
        return handle

    def _maybe_remap_annotations(self) -> None:
        # Remap recorded kernel annotations to the current exec graph id. No-op
        # unless a capture id was stamped (annotations enabled). Called from
        # instantiate() -- which replay() routes through for keep_graph=True --
        # so every fresh exec graph (each instantiate() produces a new exec id)
        # rekeys the annotations; remap_to_exec_graph self-skips when the exec id
        # is unchanged.
        if self._capture_graph_id is None:
            return
        if self._annotation_key_by == "source":
            # Annotations stay keyed to the capture graph: the consumer reads CUPTI's
            # sourceGraphNodeId, which reports the node each exec node came from.
            # Nodes that can emit activities without a source ID also get an exec key
            # (see alias_sourceless_to_exec_graph). The destroy hooks receive the capture
            # ID and any alias exec IDs so they can purge the entries when the graph dies.
            from torch.cuda._graph_annotations import alias_sourceless_to_exec_graph

            aliased_exec_id = alias_sourceless_to_exec_graph(self)
            if aliased_exec_id is not None:
                self._recorded_exec_ids.add(aliased_exec_id)
            return
        from torch.cuda._graph_annotations import remap_to_exec_graph

        remap_to_exec_graph(self)
        # Consumers may still have state under earlier executable graph ids.
        if self._remapped_exec_id is not None:
            self._recorded_exec_ids.add(self._remapped_exec_id)

    def _release_python_resources(self) -> None:
        # Single source of truth for GC-critical Python resources released by
        # both reset() and __del__. Destroy callbacks are NOT fired here: on the
        # destruction path the armed weakref.finalize fires them (after __del__,
        # before the C++ resources are freed), so user code stays out of
        # __del__; reset() fires + re-arms the holder itself (see reset()).
        tracker, self._tracker = self._tracker, None
        if tracker is not None:
            tracker.stop()

    def __del__(self) -> None:
        try:
            self._release_python_resources()
        except Exception:
            pass  # don't raise under GC

    def capture_begin(
        self,
        pool: _GraphPool | None = None,
        capture_error_mode: str = "global",
        check_input_liveness: bool = False,
    ) -> None:
        r"""Begin capturing CUDA work on the current stream.

        Typically, you shouldn't call ``capture_begin`` yourself.
        Use :class:`~torch.cuda.graph` or :func:`~torch.cuda.make_graphed_callables`,
        which call ``capture_begin`` internally.

        Arguments:
            pool (optional): Token (returned by :func:`~torch.cuda.graph_pool_handle` or
                :meth:`other_Graph_instance.pool()<torch.cuda.CUDAGraph.pool>`) or
                :class:`~torch.cuda.MemPool` that hints this graph may share memory
                with the indicated pool.  See :ref:`Graph memory management<graph-memory-management>`.
            capture_error_mode (str, optional): specifies the cudaStreamCaptureMode for the graph capture stream.
                Can be "global", "thread_local" or "relaxed". During cuda graph capture, some actions, such as cudaMalloc,
                may be unsafe. "global" will error on actions in other threads, "thread_local" will only error for
                actions in the current thread, and "relaxed" will not error on these actions. Do NOT change this setting
                unless you're familiar with `cudaStreamCaptureMode <https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html#group__CUDART__STREAM_1g9d0535d93a214cbf126835257b16ba85>`_
            check_input_liveness (bool, optional):
                If ``True``, tracks external tensor inputs during graph capture and
                raises an error if any are deallocated before replay. This helps debug "use after free" errors
                where input tensors are garbage collected between capture and replay. Default: ``False``.

                .. note::
                    Custom CUDA kernels added outside PyTorch (e.g., via cuLaunchKernel or DLPack) are not
                    tracked by this mechanism.
        """
        if self._tracker is not None:
            self._tracker.stop()
            self._tracker = None
        if _is_mem_pool(pool):
            torch.cuda.memory._check_mem_pool_device(pool, torch.cuda.current_device())
        super().capture_begin(
            pool=_get_pool_id(pool), capture_error_mode=capture_error_mode
        )
        self._capture_device = torch.cuda.current_device()
        if check_input_liveness:
            from torch.utils._cuda_debug import _CUDAGraphInputLivenessTracker

            self._tracker = _CUDAGraphInputLivenessTracker()
            self._tracker.start()
        # Capture is live from here, so a hook must not issue CUDA work (see
        # register_capture_start_hook). Global hooks run before the per-graph ones,
        # matching instantiate().
        if _global_capture_start_hooks:
            _run_global_hooks(_global_capture_start_hooks, self)
        for hook in list(self._capture_start_hooks.values()):
            hook(self)

    def capture_end_pre(self) -> None:
        r"""End capture but do not finalize: leaves the captured ``cudaGraph_t``
        live (for both ``keep_graph`` modes) so it can be inspected before
        :meth:`capture_end_post` instantiates and/or destroys it."""
        super().capture_end_pre()
        buffers = self._get_rng_state_buffers()
        if buffers:
            self.retain_object(buffers, synchronize_before_release=True)

    def capture_end_post(self) -> None:
        r"""Finalize a capture started by :meth:`capture_end_pre`: destroy the
        template when ``keep_graph=False`` (the graph must already be
        instantiated; :meth:`capture_end` and the context manager do so)."""
        super().capture_end_post()
        if self._tracker is not None:
            self._tracker.stop()

    def capture_end(self) -> None:
        r"""End CUDA graph capture on the current stream.

        After ``capture_end``, ``replay`` may be called on this instance.

        Typically, you shouldn't call ``capture_end`` yourself.
        Use :class:`~torch.cuda.graph` or :func:`~torch.cuda.make_graphed_callables`,
        which call ``capture_end`` internally.
        """
        self.capture_end_pre()
        # Run the capture-end hooks while the template is live (both keep_graph modes). The
        # capture graph id is NOT read here: maybe_stamp_capture_root already stamped it at
        # capture_begin, and the template keeps that id for its whole life. Errors are user
        # bugs and propagate -- we deliberately don't wrap them in a finally that calls
        # capture_end_post(), since a failing finalize would mask the real error.
        if _global_capture_end_hooks:
            _run_global_hooks(_global_capture_end_hooks, self)
        for hook in list(self._capture_end_hooks.values()):
            hook(self)
        if not self._keep_graph:
            # Route keep_graph=False instantiation through Python so the remap
            # and post-instantiate hooks fire from instantiate().
            self.instantiate()
        self.capture_end_post()

    def instantiate(self) -> None:
        r"""Instantiate the CUDA graph. Will be called by
        ``capture_end`` if ``keep_graph=False``, or by ``replay`` if
        ``keep_graph=True`` and ``instantiate`` has not already been
        explicitly called. Does not destroy the cudaGraph_t returned
        by ``raw_cuda_graph``.
        """
        super().instantiate()
        self._post_instantiate()

    def set_raw_cuda_graph_exec(self, graph_exec: int) -> None:
        r"""Adopt an externally instantiated executable for this CUDA graph.

        Requires ``keep_graph=True`` and a completed capture. ``graph_exec`` must
        be a live executable created from this instance's ``raw_cuda_graph()``.
        To match PyTorch's CUDA instantiation, create it with
        ``cudaGraphInstantiateFlagAutoFreeOnLaunch`` and
        ``cudaGraphInstantiateFlagUseNodePriority``.
        This object owns the installed executable and destroys it on reset or
        collection. The replaced executable is not destroyed: save its handle
        before this call and manage its lifetime in caller code. Finish outstanding
        work and destroy detached executables before resetting or collecting this
        object, since they still reference its captured resources.

        Passing ``0`` clears the installed executable without destroying it;
        a subsequent ``replay()`` uses the usual on-demand instantiation.
        Nonzero handles run annotation remapping and instantiate hooks.
        Ownership transfers before hooks run, even if a hook raises.
        """
        super().set_raw_cuda_graph_exec(graph_exec)
        if graph_exec:
            self._post_instantiate()

    def _post_instantiate(self) -> None:
        self._maybe_remap_annotations()
        # Fire registered instantiate hooks (e.g. a profiler observer inspecting the freshly
        # instantiated graph). Registering a hook is the opt-in; no consumer -> a no-op.
        # get_graph_data() is cached for the duration of the hooks so several consumers share
        # one query; the cache is dropped afterwards so nothing is retained for the graph.
        self._caching_graph_data = True
        try:
            if _global_instantiate_hooks:
                _run_global_hooks(_global_instantiate_hooks, self)
            for hook in list(self._post_instantiate_hooks.values()):
                hook(self)
        finally:
            self._caching_graph_data = False
            self._instantiate_graph_data = None

    def replay(self) -> None:
        r"""Replay the CUDA work captured by this graph.

        When replaying on a different stream, first make that stream wait for
        any work queued on the capture stream before capture began.
        """
        if self._tracker is not None:
            self._tracker.check_alive(self.pools())
        # With keep_graph=True the exec graph is instantiated on demand here on
        # the first replay; the C++ replay() requires it to already exist. The
        # annotation remap rides on instantiate(), so it is handled by that call.
        if not self._has_graph_exec:
            self.instantiate()
        if _global_replay_start_hooks:
            _run_global_hooks(_global_replay_start_hooks, self)
        if self._replay_start_hooks:
            for hook in list(self._replay_start_hooks.values()):
                hook(self)
        if self._retained.sync_before_fire:
            self._retained.replay_streams.add(
                torch.cuda.current_stream(self._capture_device)
            )
        try:
            super().replay()
        finally:
            if _global_replay_end_hooks:
                _run_global_hooks(_global_replay_end_hooks, self)
            if self._replay_end_hooks:
                for hook in list(self._replay_end_hooks.values()):
                    hook(self)

    def reset(self) -> None:
        r"""Delete the graph currently held by this instance."""
        self._release_python_resources()
        # also-fire-on-reset: reset() destroys this capture's CUDA resources and
        # the graph may be re-captured, so fire the current destroy callbacks and
        # re-arm a fresh holder + finalizer for the next capture cycle (the old
        # finalizer is bound to the now-spent holder). detach() cancels it and
        # drops its reference to the spent holder promptly.
        self._retained.fire()
        if self._retained_finalizer is not None:
            self._retained_finalizer.detach()
        # Start a fresh id set BEFORE re-arming: _arm_retained captures it into the
        # next cycle's destroy callback. The just-fired holder dropped the old one.
        self._recorded_exec_ids = set()
        self._arm_retained()
        # Reset-only state: scrubbed here because the object is reused after
        # reset(); on death it dies with the object.
        self._capture_graph_id = None
        self._remapped_exec_id = None
        self._capture_device = None
        super().reset()

    def pool(self) -> _POOL_HANDLE:
        r"""Return an opaque token representing the id of this graph's memory pool.

        This id can optionally be passed to another graph's ``capture_begin``,
        which hints the other graph may share the same memory pool.
        """
        return torch.cuda._POOL_HANDLE(super().pool())

    def pools(self) -> list[_POOL_HANDLE]:
        r"""Return opaque tokens for all memory pools retained by this graph."""
        return [torch.cuda._POOL_HANDLE(pool) for pool in super().pools()]

    def _retain_pool(self, pool: _GraphPool | HostMemPool) -> None:
        # A HostMemPool cannot be a graph's pool, but a graph that routes to it
        # during capture keeps it.
        if isinstance(pool, torch.cuda.HostMemPool):
            return super()._retain_pool(typing.cast("_POOL_HANDLE", pool.id))
        pool_id = _get_pool_id(pool)
        if pool_id is None:
            raise RuntimeError("CUDAGraph._retain_pool expected a memory pool")
        return super()._retain_pool(pool_id)

    def enable_debug_mode(self) -> None:
        r"""Retain the captured graph (equivalent to ``keep_graph=True``) so it
        can be inspected, e.g. via :meth:`debug_dump`. Kept for backward
        compatibility."""
        super().enable_debug_mode()
        # Keep the Python-side flag in sync with the C++ keep_graph_ it now sets.
        self._keep_graph = True

    def debug_dump(self, debug_path: str, *, verbose: bool = True) -> None:
        r"""Dump the captured graph to ``debug_path`` in Graphviz DOT format.

        The graph's template must be live: ``keep_graph=True`` (or
        :meth:`enable_debug_mode`), or called from a capture-end hook. Requires
        the ``cuda.bindings`` package.

        Arguments:
            debug_path (required): Path to dump the graph to.
            verbose: If ``True`` (default), use the most verbose DOT output.
        """
        _dump_graph_dot(self, debug_path, verbose=verbose)

    def raw_cuda_graph(self) -> int:
        r"""Returns the underlying cudaGraph_t. The template must be live: this
        requires ``keep_graph=True`` (it persists after ``capture_end``), or
        access from within a capture-end hook (before the template is destroyed
        for ``keep_graph=False``).

        See the following for APIs for how to manipulate this object: `Graph Management <https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH.html>`_ and `cuda-python Graph Management bindings <https://nvidia.github.io/cuda-python/cuda-bindings/latest/module/runtime.html#graph-management>`_
        """
        return super().raw_cuda_graph()

    def raw_cuda_graph_exec(self) -> int:
        r"""Return the currently installed cudaGraphExec_t.

        An executable must have been instantiated or installed through
        :meth:`set_raw_cuda_graph_exec`. Calling ``instantiate()`` afterwards
        destroys the previously returned executable; do not use it after
        destruction.

        See the following for APIs for how to manipulate this object: `Graph Execution <https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH__EXEC.html>`_ and `cuda-python Graph Execution bindings <https://nvidia.github.io/cuda-python/cuda-bindings/latest/module/runtime.html#graph-execution>`_
        """
        return super().raw_cuda_graph_exec()

    def get_graph_data(self) -> dict:
        r"""Return a dictionary describing the graph's topology and node metadata.

        ``keep_graph`` must be True. An executable must be available through
        :meth:`instantiate` or :meth:`set_raw_cuda_graph_exec` before this call.
        Requires the ``cuda.bindings`` package.

        Returns a dictionary with structure::

            {
                "exec_graph_id": int,
                "nodes": [
                    {
                        "index": int,
                        "node_type": str,
                        "tools_id": int,
                        "graph_id": int,
                        "node_id": int,
                        "kernel_name": str or None,
                        "grid_dim": tuple(int, int, int) or None,
                        "block_dim": tuple(int, int, int) or None,
                        "shared_mem_bytes": int or None,
                        "event_ptr": int,
                        "host_fn_addr": int,
                        "host_fn_name": str or None,
                        "dependencies": [int, ...],
                        "dependents": [int, ...],
                    },
                    ...,
                ],
                "edges": [
                    {
                        "from": int,
                        "to": int,
                        "from_port": int,
                        "to_port": int,
                        "type": int,
                    },
                    ...,
                ],
            }

        ``event_ptr`` is the ``cudaEvent_t`` handle (as an int) an event-record
        or event-wait node records / waits on -- these nodes produce no timed
        CUPTI record, so matching a wait to the record that signals it is the
        only way to reason about the cross-stream sync it encodes. It is ``0``
        for other node types.

        ``host_fn_addr`` / ``host_fn_name`` are populated for host nodes (a CPU
        callback run as a graph node): the callback address and a best-effort
        demangled symbol name for it (``None`` when it resolves to no exported
        symbol). They are ``0`` / ``None`` for other node types.

        ``grid_dim`` / ``block_dim`` are the kernel launch dimensions
        ``(x, y, z)`` read from the kernel node's params, populated for kernel
        nodes (``None`` when the params query fails). ``shared_mem_bytes`` is
        that launch's *dynamic* shared memory, read from the same params. All
        three are ``None`` for other node types.

        Each node's ``graph_id`` is remapped to the exec graph id so that
        ``tools_id`` values match those reported by CUPTI-based profilers.
        ``dependencies`` and ``dependents`` are lists of node indices within
        the ``nodes`` list.

        ``edges`` lists every dependency once, with ``from`` / ``to`` naming
        node indices into ``nodes`` (the same relation ``dependencies`` /
        ``dependents`` encode per node) plus the raw ``cudaGraphEdgeData``
        annotation: ``from_port`` / ``to_port`` / ``type`` as ints. All zero
        is an ordinary full-serialization edge. A nonzero ``from_port`` or a
        ``type`` of 1 (``cudaGraphDependencyTypeProgrammatic``) marks a
        non-default ordering edge (for example, the
        ``CU_GRAPH_KERNEL_NODE_PORT_LAUNCH_ORDER`` edges created by
        :func:`rewrite_d2d_memcpys`) whose semantics reachability alone cannot
        express, so graph rewrite passes must preserve or account for such edge
        data rather than replacing it with plain completion edges.

        This structure is useful for inspecting a profiler trace and
        establishing whether a particular dependency observed in the profile
        is a true dependency (encoded in the graph) or a fake dependency
        caused by mapping of independent streams to the same hardware
        channel.

        Child-graph and conditional nodes are reported as nodes in their own
        right, but this walk does not descend into their bodies (those are
        separate ``cudaGraph_t`` objects), so the work inside them is absent
        from ``nodes`` and a warning is issued. The ids that *are* reported
        stay valid: the exec graph preserves top-level node ids.
        """
        # Serve the shared cache when instantiate() has it live (see _caching_graph_data).
        if self._instantiate_graph_data is not None:
            return self._instantiate_graph_data
        from torch.cuda._graph_annotations import (
            _get_dependent_nodes,
            _get_graph_nodes,
            _get_node_type,
            _is_tools_id_unavailable,
        )

        _require_cuda_bindings()
        # Narrow for the type checker (cuda bindings are present past the check).
        if _cuda_runtime is None or _cuda_driver is None:
            raise AssertionError(
                "expected _cuda_runtime and _cuda_driver to be not None"
            )

        if _is_tools_id_unavailable():
            raise RuntimeError(
                "get_graph_data requires cudaGraphNodeGetToolsId which needs "
                "cuda.bindings >= 13.1 and CUDA driver >= 13.1 "
                "(or cuda-compat >= 13.1 in LD_LIBRARY_PATH)"
            )

        node_types = _cuda_driver.CUgraphNodeType
        node_type_names = {
            node_types.CU_GRAPH_NODE_TYPE_KERNEL: "kernel",
            node_types.CU_GRAPH_NODE_TYPE_MEMCPY: "memcpy",
            node_types.CU_GRAPH_NODE_TYPE_MEMSET: "memset",
            node_types.CU_GRAPH_NODE_TYPE_HOST: "host",
            node_types.CU_GRAPH_NODE_TYPE_GRAPH: "child_graph",
            node_types.CU_GRAPH_NODE_TYPE_EMPTY: "empty",
            node_types.CU_GRAPH_NODE_TYPE_WAIT_EVENT: "wait_event",
            node_types.CU_GRAPH_NODE_TYPE_EVENT_RECORD: "event_record",
            node_types.CU_GRAPH_NODE_TYPE_MEM_ALLOC: "mem_alloc",
            node_types.CU_GRAPH_NODE_TYPE_MEM_FREE: "mem_free",
            node_types.CU_GRAPH_NODE_TYPE_BATCH_MEM_OP: "batch_mem_op",
            node_types.CU_GRAPH_NODE_TYPE_CONDITIONAL: "conditional",
        }
        # Node types whose work lives in a separate cudaGraph_t (see the warning below).
        nested_graph_types = {
            node_types.CU_GRAPH_NODE_TYPE_GRAPH,
            node_types.CU_GRAPH_NODE_TYPE_CONDITIONAL,
        }
        nested_node_types: set[str] = set()

        raw = self.raw_cuda_graph()

        nodes = _get_graph_nodes(raw)
        num = len(nodes)

        handle_to_idx: dict[int, int] = {}
        node_infos: list[dict] = []

        for i in range(num):
            node = nodes[i]
            handle_to_idx[int(node)] = i

            ntype = _get_node_type(node)
            if ntype in nested_graph_types:
                nested_node_types.add(node_type_names.get(ntype, ntype))
            tools_id = _check_cuda_bindings(_cuda_runtime.cudaGraphNodeGetToolsId(node))
            graph_id = tools_id >> 32
            node_id = tools_id & 0xFFFFFFFF

            kernel_name = None
            grid_dim = None
            block_dim = None
            shared_mem_bytes = None
            if ntype == node_types.CU_GRAPH_NODE_TYPE_KERNEL:
                err, params = _cuda_driver.cuGraphKernelNodeGetParams(node)
                if err == _cuda_driver.CUresult.CUDA_SUCCESS:
                    grid_dim = (
                        int(params.gridDimX),
                        int(params.gridDimY),
                        int(params.gridDimZ),
                    )
                    block_dim = (
                        int(params.blockDimX),
                        int(params.blockDimY),
                        int(params.blockDimZ),
                    )
                    shared_mem_bytes = int(params.sharedMemBytes)
                    if params.func:
                        err, name = _cuda_driver.cuFuncGetName(params.func)
                        if err == _cuda_driver.CUresult.CUDA_SUCCESS:
                            kernel_name = (
                                name.decode() if isinstance(name, bytes) else name
                            )

            # Event record/wait nodes carry a cudaEvent_t but emit no timed CUPTI record;
            # capture the handle so a wait node can be matched to the record that signals it.
            # Not best-effort like the kernel-name lookup above (a name can legitimately be
            # unavailable): the node type is already established here, so these calls are
            # expected to succeed. Swallowing a failure would leave event_ptr 0 and make the
            # record/wait match quietly wrong rather than loud.
            event_ptr = 0
            if ntype == node_types.CU_GRAPH_NODE_TYPE_EVENT_RECORD:
                event_ptr = int(
                    _check_cuda_bindings(
                        _cuda_runtime.cudaGraphEventRecordNodeGetEvent(node)
                    )
                )
            elif ntype == node_types.CU_GRAPH_NODE_TYPE_WAIT_EVENT:
                event_ptr = int(
                    _check_cuda_bindings(
                        _cuda_runtime.cudaGraphEventWaitNodeGetEvent(node)
                    )
                )

            # Host nodes carry no name in the CUPTI record; recover the callback address
            # from the node params and resolve a best-effort symbol name (see
            # _resolve_host_fn_name). Both are None/0 for other node types.
            host_fn_addr = 0
            host_fn_name = None
            if ntype == node_types.CU_GRAPH_NODE_TYPE_HOST:
                err, params = _cuda_runtime.cudaGraphHostNodeGetParams(node)
                if err == _cuda_runtime.cudaError_t.cudaSuccess:
                    host_fn_addr = int(params.fn)
                    host_fn_name = _resolve_host_fn_name(host_fn_addr)

            node_infos.append(
                {
                    "index": i,
                    "node_type": node_type_names.get(ntype, str(ntype)),
                    "tools_id": tools_id,
                    "graph_id": graph_id,
                    "node_id": node_id,
                    "kernel_name": kernel_name,
                    "grid_dim": grid_dim,
                    "block_dim": block_dim,
                    "shared_mem_bytes": shared_mem_bytes,
                    "event_ptr": event_ptr,
                    "host_fn_addr": host_fn_addr,
                    "host_fn_name": host_fn_name,
                    "dependencies": [],
                    "dependents": [],
                }
            )

        # Query outgoing edges per node rather than calling cudaGraphGetEdges:
        # cuGraphGetEdges_v2 scales O(N^2) inside libcuda.so on large graphs.
        edge_infos: list[dict] = []
        for src, node in enumerate(nodes):
            dependents, edge_data = _get_dependent_nodes(node)
            for dep, annotation in zip(dependents, edge_data):
                dst = handle_to_idx.get(int(dep))
                if dst is not None:
                    node_infos[src]["dependents"].append(dst)
                    node_infos[dst]["dependencies"].append(src)
                    edge_infos.append(
                        {
                            "from": src,
                            "to": dst,
                            "from_port": int(annotation.from_port),
                            "to_port": int(annotation.to_port),
                            "type": int(annotation.type),
                        }
                    )

        exec_graph_id = _check_cuda_bindings(
            _cuda_runtime.cudaGraphExecGetId(self.raw_cuda_graph_exec())
        )
        for info in node_infos:
            info["tools_id"] = (exec_graph_id << 32) | info["node_id"]
            info["graph_id"] = exec_graph_id

        if nested_node_types:
            # What is returned stays correct: the exec graph preserves top-level node
            # ids and numbers the nested ones after them. Those nested nodes do execute
            # and do show up in a profiler trace (under this exec graph id, with the
            # appended node ids), they are just missing from the topology below.
            warnings.warn(
                f"get_graph_data: this graph contains {sorted(nested_node_types)} "
                "nodes; the work inside them is in a separate cudaGraph_t that this "
                "walk does not descend into, so it is absent from the returned nodes",
                stacklevel=2,
            )

        data = {
            "exec_graph_id": exec_graph_id,
            "nodes": node_infos,
            "edges": edge_infos,
        }
        if self._caching_graph_data:
            self._instantiate_graph_data = data
        return data


class _DlInfo(ctypes.Structure):
    _fields_ = [
        ("dli_fname", ctypes.c_char_p),
        ("dli_fbase", ctypes.c_void_p),
        ("dli_sname", ctypes.c_char_p),
        ("dli_saddr", ctypes.c_void_p),
    ]


def _resolve_host_fn_name(addr: int) -> str | None:
    """Best-effort symbol name for a host-node callback address via dladdr + demangle.
    Returns None when the address resolves to no exported symbol (e.g. an anonymous
    trampoline). Host nodes carry no name in the CUPTI record, so this is the only source."""
    if not addr:
        return None
    info = _DlInfo()
    if not ctypes.CDLL(None).dladdr(ctypes.c_void_p(addr), ctypes.byref(info)):
        return None
    if not info.dli_sname:
        return None
    return torch._C._demangle(info.dli_sname.decode())


def _dump_graph_dot(cuda_graph: CUDAGraph, path: str, *, verbose: bool = True) -> None:
    """Write ``cuda_graph``'s template to ``path`` in Graphviz DOT format."""
    _require_cuda_bindings()
    flags = (
        _cuda_runtime.cudaGraphDebugDotFlags.cudaGraphDebugDotFlagsVerbose  # pyrefly: ignore[missing-attribute]
        if verbose
        else 0
    )
    _check_cuda_bindings(
        _cuda_runtime.cudaGraphDebugDotPrint(  # pyrefly: ignore[missing-attribute]
            cuda_graph.raw_cuda_graph(), path.encode(), flags
        )
    )


def export_dot(path: str, *, verbose: bool = True) -> Callable[[CUDAGraph], None]:
    r"""Return a capture-end hook that dumps the captured graph to ``path`` in
    Graphviz DOT format. Register it with
    :meth:`CUDAGraph.register_capture_end_hook`; works for both ``keep_graph``
    modes since it runs while the template is still live."""

    def _hook(cuda_graph: CUDAGraph) -> None:
        _dump_graph_dot(cuda_graph, path, verbose=verbose)

    return _hook


def export_graph_data(path: str) -> Callable[[CUDAGraph], None]:
    r"""Return a post-instantiate hook that pickles :meth:`CUDAGraph.get_graph_data`
    to ``path``. Register it with :meth:`CUDAGraph.register_post_instantiate_hook`:
    ``get_graph_data`` needs the graph instantiated (it remaps node ids to the
    exec graph id), and at post-instantiate time the template is still live, so
    this works for both ``keep_graph`` modes."""

    def _hook(cuda_graph: CUDAGraph) -> None:
        import pickle

        with open(path, "wb") as f:
            pickle.dump(cuda_graph.get_graph_data(), f)

    return _hook


# Defaults and allowed scalar values; directory lists are validated separately.
_ANNOTATION_CONFIG_KEYS: dict[str, tuple[typing.Any, tuple[typing.Any, ...] | None]] = {
    "backend": ("auto", ("auto", "cupti", "edge_walk")),
    "key_by": ("exec", ("exec", "source", "auto")),
    "record_py_stacks": (False, (False, True)),
    "py_stack_filter_paths": (None, None),
}


def _parse_annotation_config(
    config: dict[str, typing.Any] | None,
) -> dict[str, typing.Any]:
    """Validate ``graph(annotation_config=...)`` and resolve it against the defaults, so an
    unrecognized key or value raises instead of silently doing nothing."""
    resolved = {key: default for key, (default, _) in _ANNOTATION_CONFIG_KEYS.items()}
    if config is None:
        return resolved
    unknown = set(config) - set(_ANNOTATION_CONFIG_KEYS)
    if unknown:
        raise ValueError(
            f"unrecognized annotation_config key(s) {sorted(unknown)}; "
            f"supported: {sorted(_ANNOTATION_CONFIG_KEYS)}"
        )
    for key, value in config.items():
        allowed = _ANNOTATION_CONFIG_KEYS[key][1]
        if allowed is None:
            if value is not None:
                if not isinstance(value, (list, tuple)) or not all(
                    isinstance(path, str) and path for path in value
                ):
                    raise ValueError(
                        f"annotation_config[{key!r}] must be None or a list/tuple of nonempty path strings"
                    )
                value = tuple(value)
        elif value not in allowed:
            raise ValueError(
                f"annotation_config[{key!r}] must be one of {list(allowed)}, got {value!r}"
            )
        resolved[key] = value
    if resolved["record_py_stacks"] and resolved["backend"] == "edge_walk":
        raise ValueError("record_py_stacks=True requires the CUPTI annotation backend")
    return resolved


class graph:
    r"""Context-manager that captures CUDA work into a :class:`torch.cuda.CUDAGraph` object for later replay.

    See :ref:`CUDA Graphs <cuda-graph-semantics>` for a general introduction,
    detailed use, and constraints.

    If an exception is raised inside the ``with`` block and ``capture_end()``
    fails during cleanup, ``capture_end_pre()`` is retried on the capture stream
    (``stream`` if given, otherwise the internal side stream) followed by
    ``reset()`` if the block switched streams and the capture stream is still
    capturing. Any secondary ``Exception`` from ``capture_end()`` (or from the
    ``capture_end_pre()`` retry) is logged on the ``torch.cuda.graphs`` logger
    (at ``WARNING`` if the capture stream is still capturing -- in which case
    the capture remains active and the graph and capture stream are unusable --
    or if its state cannot be queried -- in which case the graph and capture
    stream may be unusable -- otherwise ``DEBUG``) and the block's exception
    propagates.

    Arguments:
        cuda_graph (torch.cuda.CUDAGraph): Graph object used for capture.
        pool (optional): Opaque token (returned by a call to :func:`~torch.cuda.graph_pool_handle()` or
            :meth:`other_Graph_instance.pool()<torch.cuda.CUDAGraph.pool>`) or
            :class:`~torch.cuda.MemPool` hinting this graph's capture may share memory
            from the specified pool. See :ref:`Graph memory management<graph-memory-management>`.
        stream (torch.cuda.Stream, optional): If supplied, will be set as the current stream in the context.
            If not supplied, ``graph`` sets its own internal side stream as the current stream in the context.
        capture_error_mode (str, optional): specifies the cudaStreamCaptureMode for the graph capture stream.
            Can be "global", "thread_local" or "relaxed". During cuda graph capture, some actions, such as cudaMalloc,
            may be unsafe. "global" will error on actions in other threads, "thread_local" will only error for
            actions in the current thread, and "relaxed" will not error on actions. Do NOT change this setting
            unless you're familiar with `cudaStreamCaptureMode <https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html#group__CUDART__STREAM_1g9d0535d93a214cbf126835257b16ba85>`_
        enable_annotations (bool, optional): If ``True``, enables kernel annotation
            recording on entry and automatically calls
            :func:`~torch.cuda._graph_annotations.resolve_pending_annotations` before
            the capture ends.  Annotations are **not** cleared on exit so that multiple
            graphs in the same workload can accumulate annotations. The kernels of
            captured c10d collectives are tagged with the fields ``record_param_comms``
            gives them in eager mode (``"Collective name"``, ``"Process Group Name"``,
            ``"Seq"``, ...).
            Requires ``cuda.bindings`` package and cuda-compat >= 13.1 or CUDA driver >= 13.1.
            Requires single-threaded autograd; wrap the capture in
            ``torch.autograd.grad_mode.set_multithreading_enabled(False)``.
        annotation_config (dict, optional): Options for annotation recording, used when
            ``enable_annotations=True``. An unrecognized key or value raises. Currently
            supports ``"backend"``, which selects how ``mark_kernels`` scopes discover their
            nodes: ``"auto"`` (default) uses CUPTI node-creation callbacks when Cuspy
            already holds a subscription and otherwise walks the capture graph's
            dependent edges; ``"cupti"`` requires the CUPTI path, bringing Cuspy up if
            needed -- which prevents kineto from initializing, so a later
            :class:`torch.profiler.profile` records no GPU activity; ``"edge_walk"`` forces
            the walk, which cannot see nodes created while the current stream was not yet
            capturing.
            Also supports ``"key_by"``, which selects the graph the annotations stay keyed
            to: ``"exec"`` (default) rekeys them to the executable graph at each
            ``instantiate()``, matching the graph node id CUPTI reports for replayed work;
            ``"source"`` leaves them on the capture graph, for a consumer that reads CUPTI's
            ``sourceGraphNodeId`` instead (needs CUPTI >= 13.4 and a CUDA driver >= 13.4,
            else the capture raises); ``"auto"`` is ``"source"`` where the stack supports it
            and ``"exec"`` where it does not, so it never raises. ``"exec"`` remains the
            default because kineto reports only the exec node id, so a trace exported
            through it cannot resolve capture-keyed annotations.
            ``"record_py_stacks"`` (bool, default ``False``) records user Python launch
            frames for kernel, memcpy, memset, batch-memory, event, and host nodes.
            It requires CUPTI and single-threaded autograd: ``backend="auto"``
            acquires a CUPTI subscription as with ``"cupti"``, and ``"edge_walk"`` is
            rejected. By default, framework and generated Inductor frames are omitted. Conditional
            and child-graph bodies require ``key_by="source"``. Use ``"exec"`` keys for
            exported traces or ``"source"`` keys for CUPTI's ``sourceGraphNodeId``. Save stacks
            separately with :func:`~torch.cuda.graph_annotations.dump_kernel_py_stacks`
            or read them with :func:`~torch.cuda.graph_annotations.get_kernel_py_stacks`.
            ``"py_stack_filter_paths"`` (list or tuple of str, default ``None``) replaces
            the default stack filters with directories whose frames should be omitted.
            Paths are matched on directory boundaries; relative paths are resolved when
            capture begins. ``None`` uses the defaults; an empty list disables filtering.
            Used only with ``record_py_stacks=True``.
        check_input_liveness (bool, optional): If ``True``, tracks external tensor inputs during graph capture and
            raises an error if any are deallocated before replay. This helps debug "use after free" errors
            where input tensors are garbage collected between capture and replay. Default: ``False``.

            .. note::
                Custom CUDA kernels added outside PyTorch (e.g., via cuLaunchKernel or DLPack) are not
                tracked by this mechanism.

        hipblaslt_streams (sequence of torch.cuda.Stream, optional): On ROCm, prepare
            hipBLASLt handles for these non-default side streams on the capture device.
            The capture stream is included automatically. Duplicate streams count once.
            The shared pool also gets one spare per distinct stream for a backward
            worker. The caller must still fork and join the streams during capture.

    .. note::
        For effective memory sharing, if you pass a ``pool`` used by a previous capture and the previous capture
        used an explicit ``stream`` argument, you should pass the same ``stream`` argument to this capture.

    .. warning::
        This API is in beta and may change in future releases.

    .. _cudaStreamCaptureMode:
        https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html#group__CUDART__STREAM_1g9d0535d93a214cbf126835257b16ba85
    """

    # Used for captures on its own device; other devices get a stream of their own.
    default_capture_stream: torch.cuda.Stream | None = None
    _device_capture_streams: dict[int, torch.cuda.Stream] = {}

    def __init__(
        self,
        cuda_graph: CUDAGraph,
        pool: _GraphPool | None = None,
        stream: torch.cuda.Stream | None = None,
        capture_error_mode: str = "global",
        enable_annotations: bool = False,
        annotation_config: dict[str, typing.Any] | None = None,
        check_input_liveness: bool = False,
        *,
        hipblaslt_streams: Sequence[torch.cuda.Stream] = (),
    ):
        self._annotation_config = _parse_annotation_config(annotation_config)

        # Keep a MemPool object so that capture_begin can check its device.
        if not _is_mem_pool(pool):
            pool = _get_pool_id(pool)
        self.pool: tuple[()] | tuple[_GraphPool] = () if pool is None else (pool,)
        if stream is not None:
            self.capture_stream = stream
        else:
            # Lazy-init of default_capture_stream helps avoid circular-import errors.
            # Not thread safe, but graphs already have the general (explicitly documented)
            # restriction that only one capture may be underway at a time in the process.
            default_stream = self.__class__.default_capture_stream
            if default_stream is None:
                default_stream = torch.cuda.Stream()
                self.__class__.default_capture_stream = default_stream
                self.capture_stream = default_stream
            else:
                device = torch.cuda.current_device()
                if default_stream.device_index == device:
                    self.capture_stream = default_stream
                else:
                    # Entering a stream of another device would switch to that device.
                    device_streams = self.__class__._device_capture_streams
                    if device not in device_streams:
                        device_streams[device] = torch.cuda.Stream()
                    self.capture_stream = device_streams[device]
        self.stream_ctx = torch.cuda.stream(self.capture_stream)
        self.cuda_graph = cuda_graph
        self.capture_error_mode = capture_error_mode
        self._enable_annotations = enable_annotations
        self.check_input_liveness = check_input_liveness
        self.hipblaslt_streams = tuple(hipblaslt_streams)
        if self.hipblaslt_streams and torch.version.hip is None:
            raise ValueError("hipblaslt_streams is only supported on ROCm")

    def __enter__(self) -> None:
        # Free as much memory as we can for the graph
        torch.cuda.synchronize()

        if torch.compiler.config.force_cudagraph_gc:
            # Originally we unconditionally garbage collected here. On one hand
            # that's nice because we have a chance to collect more memory, but
            # on the other hand it is REALLY expensive, especially for doing
            # multiple cudagraph captures in a row. In theory it will only help
            # when a dead python cycle is holding onto CUDA memory.
            gc.collect()

        torch.cuda.empty_cache()
        # pyrefly: ignore [missing-attribute]
        torch._C._host_emptyCache()

        if self.hipblaslt_streams:
            with torch.cuda.stream(self.capture_stream):
                torch._C._cuda_prepareCublasLtHandlesForCapture(self.hipblaslt_streams)

        # Pick the annotation backend before capture_begin, so that failing to obtain CUPTI
        # raises without a capture already underway.
        from torch.cuda import _graph_node_callbacks
        from torch.cuda._graph_annotations import (
            _set_annotation_backend,
            _set_annotation_key_by,
            _set_annotations_enabled,
            maybe_stamp_capture_root,
        )

        # Which key space this graph's annotations stay in (see
        # CUDAGraph._maybe_remap_annotations). Rejected before anything is registered or
        # captured, so an unsupported driver surfaces before any annotation is recorded
        # against a key nothing will ever look up -- and leaves nothing armed behind, so
        # retrying the capture with key_by="exec" works.
        key_by = self._annotation_config["key_by"]
        if self._enable_annotations and key_by in ("source", "auto"):
            from torch.cuda._graph_annotations import source_node_ids_available

            supported = source_node_ids_available()
            # "auto" takes what the stack can report; only an explicit "source" insists.
            if key_by == "auto":
                key_by = "source" if supported else "exec"
            elif not supported:
                raise RuntimeError(
                    "annotation_config={'key_by': 'source'} keeps annotations keyed to the "
                    "capture graph, which needs a consumer reading CUPTI's sourceGraphNodeId "
                    "(CUPTI >= 13.4) and a CUDA driver >= 13.4 or an equivalent cuda-compat. "
                    "Use 'auto' to fall back to the exec graph instead."
                )
        # "auto" is only resolved above, where annotations are on: a capture that records
        # nothing should not pay for the probe, and nothing reads the stamp in that case.
        key_by = "exec" if key_by == "auto" else key_by
        self.cuda_graph._annotation_key_by = key_by
        _set_annotation_key_by(key_by)

        backend = "edge_walk"
        requested = self._annotation_config["backend"]
        record_py_stacks = (
            self._enable_annotations and self._annotation_config["record_py_stacks"]
        )
        if self._enable_annotations and requested != "edge_walk":
            force = requested == "cupti" or record_py_stacks
            # The CUPTI backend attributes each node to the mark_kernels scope open on the
            # thread that created it, so multithreaded autograd would mis-attribute the nodes
            # its engine worker threads create -- their scope state is not the capturing
            # thread's. (capture_error_mode is NOT the gate: it scopes capture's safety
            # checks, not which threads contribute nodes.) The edge walk reads no ambient
            # scope, so it is unaffected and remains the fallback.
            if torch._C._is_multithreading_enabled():
                if force:
                    raise RuntimeError(
                        "The CUPTI annotation backend requires single-threaded "
                        "autograd, so that graph nodes are created on the capturing thread and "
                        "attributed to the right mark_kernels scope. Wrap the capture in "
                        "torch.autograd.grad_mode.set_multithreading_enabled(False)."
                    )
            elif _graph_node_callbacks.register(
                force=force,
                record_py_stacks=record_py_stacks,
                py_stack_filter_paths=self._annotation_config["py_stack_filter_paths"],
            ):
                backend = "cupti"
            elif force:
                reason = (
                    "record_py_stacks=True" if record_py_stacks else "backend='cupti'"
                )
                fallback = (
                    "Disable record_py_stacks and use backend='auto' to capture without stacks."
                    if record_py_stacks
                    else "Use backend='auto' to fall back to the dependent-edge walk."
                )
                raise RuntimeError(
                    f"{reason} could not register CUPTI node-creation callbacks. "
                    "This requires cupti-python, CUDA >= 13.5, CUPTI >= 13.5, and a CUPTI "
                    "subscription not already held by another profiler (e.g. Kineto or Nsight "
                    "Systems). " + fallback
                )

        # Scope annotation recording to this capture: the capture-root stamp and
        # mark_kernels both gate on this flag, and __exit__ always clears it. It has to be
        # set before capture_begin so maybe_stamp_capture_root below is not a no-op.
        _set_annotations_enabled(self._enable_annotations)

        # Stackoverflow seems comfortable with this pattern
        # https://stackoverflow.com/questions/26635684/calling-enter-and-exit-manually#39172487
        self.stream_ctx.__enter__()

        self.cuda_graph.capture_begin(
            # type: ignore[misc]
            *self.pool,
            # pyrefly: ignore [bad-keyword-argument]
            capture_error_mode=self.capture_error_mode,
            # pyrefly: ignore [bad-keyword-argument]
            check_input_liveness=self.check_input_liveness,
        )
        # The capture stream is now capturing into the top-level graph, and this is the only
        # point where its id is readable (the cudaGraph_t itself does not exist until
        # capture_end). One read serves everything downstream: mark_kernels telling a
        # conditional-node body apart from this graph, the CUPTI backend's body-node filter,
        # and the stamp remap_to_exec_graph later rekeys from.
        # Everything from here on runs with the stream already capturing, so a failure
        # would return from __enter__ without __exit__ ever running and leave it that way
        # -- after which every CUDA call in the process fails with "operation not
        # permitted when stream is capturing". End the capture before propagating.
        try:
            maybe_stamp_capture_root(self.cuda_graph)

            # Arming needs the capture live. If it does not work out, settle on the edge
            # walk before any mark_kernels scope runs rather than recording keys that
            # would match nothing -- which is why the backend is published only now.
            if backend == "cupti" and not _graph_node_callbacks.arm():
                _graph_node_callbacks.disarm()
                if record_py_stacks:
                    raise RuntimeError(
                        "record_py_stacks=True could not arm CUPTI node-creation callbacks"
                    )
                backend = "edge_walk"
            _set_annotation_backend(backend)
            if self._enable_annotations and torch.distributed.is_available():
                from torch.distributed._hooks.collective_annotations import (
                    register_graph_capture_annotation_hooks,
                )

                register_graph_capture_annotation_hooks(self)
        except BaseException:
            if self._enable_annotations and torch.distributed.is_available():
                from torch.distributed._hooks.collective_annotations import (
                    unregister_collective_annotation_hooks,
                )

                unregister_collective_annotation_hooks(self)
            _graph_node_callbacks.disarm()
            _set_annotations_enabled(False)
            try:
                self.cuda_graph.capture_end_pre()
            except Exception:
                # Already unusable; the original error is the one worth reporting.
                pass
            self.stream_ctx.__exit__(None, None, None)
            raise

    def __exit__(self, *args: object) -> None:
        from torch.cuda import _graph_node_callbacks
        from torch.cuda._graph_annotations import (
            _set_annotations_enabled,
            discard_capture_annotations,
            resolve_pending_annotations,
            take_body_graph_ids,
        )

        try:
            # Stop recording before capture_end: the CUPTI backend has already attributed
            # every node as it was created, and leaving the callback enabled would also pick
            # up nodes created while instantiating.
            _graph_node_callbacks.disarm()
            if self._enable_annotations:
                resolve_pending_annotations()
                self.cuda_graph._recorded_exec_ids |= take_body_graph_ids()

            # For keep_graph=False capture_end instantiates, which remaps annotations
            # from the capture id (stamped back at capture_begin) to the exec id. For
            # keep_graph=True the remap is owned by the later instantiate()/replay().
            try:
                self.cuda_graph.capture_end()
            except BaseException as exc:
                # Discard the failed capture's annotations immediately.
                if self._enable_annotations:
                    discard_capture_annotations(self.cuda_graph)
                # Preserve an exception raised inside the with-block rather than
                # masking it with a secondary capture_end() Exception.
                if isinstance(exc, Exception) and args and args[0] is not None:
                    cleanup_exc: Exception | None = exc
                    try:
                        cleanup_msg = "CUDA graph capture_end() failed while unwinding an earlier exception"
                        still_capturing = True
                        capture_state_known = False
                        try:
                            with torch.cuda.stream(self.capture_stream):
                                still_capturing = (
                                    torch.cuda.is_current_stream_capturing()
                                )
                                capture_state_known = True
                        except Exception:
                            pass
                        if (
                            capture_state_known
                            and still_capturing
                            and torch.cuda.current_stream() != self.capture_stream
                        ):
                            # Retry capture_end_pre() only while self.capture_stream
                            # is still capturing (not if a hook switched streams after
                            # capture already ended), then reset() so the partial graph
                            # cannot be lazily instantiated and replayed.
                            try:
                                with torch.cuda.stream(self.capture_stream):
                                    self.cuda_graph.capture_end_pre()
                                    self.cuda_graph.reset()
                                cleanup_exc = None
                                cleanup_msg = (
                                    "CUDA graph capture_end() failed on switched stream; "
                                    "aborted capture on capture stream"
                                )
                            except Exception as retry_exc:
                                cleanup_exc = retry_exc
                            try:
                                with torch.cuda.stream(self.capture_stream):
                                    still_capturing = (
                                        torch.cuda.is_current_stream_capturing()
                                    )
                                    capture_state_known = True
                            except Exception:
                                capture_state_known = False
                        if not capture_state_known:
                            log.warning(
                                "%s; capture state could not be determined; the graph and capture stream may be unusable",
                                cleanup_msg,
                                exc_info=cleanup_exc
                                if cleanup_exc is not None
                                else exc,
                            )
                        elif still_capturing:
                            log.warning(
                                "%s; capture remains active and the graph and capture stream are unusable",
                                cleanup_msg,
                                exc_info=cleanup_exc
                                if cleanup_exc is not None
                                else exc,
                            )
                        else:
                            log.debug(
                                cleanup_msg,
                                exc_info=cleanup_exc
                                if cleanup_exc is not None
                                else exc,
                            )
                    finally:
                        cleanup_exc = None
                else:
                    raise
        finally:
            # Unwind unconditionally. The stream context has to outlive capture_end, which
            # checks the current stream is still the one capture began on, but it must not
            # outlive a capture_end that raised: that would return from __exit__ leaving
            # the graph's private stream current for the caller.
            self.stream_ctx.__exit__(*args)
            # Annotation recording is capture-scoped; clear it unconditionally. disarm() is
            # idempotent, so repeating it here just covers a capture that raised before the
            # call above (it must not stay armed past this context either way).
            if self._enable_annotations and torch.distributed.is_available():
                from torch.distributed._hooks.collective_annotations import (
                    unregister_collective_annotation_hooks,
                )

                unregister_collective_annotation_hooks(self)
            _graph_node_callbacks.disarm()
            _set_annotations_enabled(False)
        # returning None propagates the block's exception when capture_end() raises an Exception;
        # non-Exception BaseExceptions from capture_end() and errors in finally still propagate.


_ModuleOrCallable: TypeAlias = Union["torch.nn.Module", Callable[..., object]]


@overload
def make_graphed_callables(
    callables: _ModuleOrCallable,
    sample_args: tuple[Tensor, ...],
    num_warmup_iters: int = 3,
    allow_unused_input: bool = False,
    pool: _GraphPool | None = None,
    capture_error_mode: str = "global",
    enable_annotations: bool = False,
    num_rng_states: int = 8,
) -> _ModuleOrCallable: ...


@overload
def make_graphed_callables(
    callables: tuple[_ModuleOrCallable, ...],
    sample_args: tuple[tuple[Tensor, ...], ...],
    num_warmup_iters: int = 3,
    allow_unused_input: bool = False,
    pool: _GraphPool | None = None,
    capture_error_mode: str = "global",
    enable_annotations: bool = False,
    num_rng_states: int = 8,
) -> tuple[_ModuleOrCallable, ...]: ...


def make_graphed_callables(
    callables: _ModuleOrCallable | tuple[_ModuleOrCallable, ...],
    sample_args: tuple[Tensor, ...] | tuple[tuple[Tensor, ...], ...],
    num_warmup_iters: int = 3,
    allow_unused_input: bool = False,
    pool: _GraphPool | None = None,
    capture_error_mode: str = "global",
    enable_annotations: bool = False,
    num_rng_states: int = 8,
) -> _ModuleOrCallable | tuple[_ModuleOrCallable, ...]:
    r"""Accept callables (functions or :class:`nn.Module<torch.nn.Module>`\ s) and returns graphed versions.

    Each graphed callable's forward pass runs its source callable's
    forward CUDA work as a CUDA graph inside a single autograd node.

    The graphed callable's forward pass also appends
    a backward node to the autograd graph. During backward, this node runs the
    callable's backward work as a CUDA graph.

    Therefore, each graphed callable should be a drop-in replacement for its source callable
    in an autograd-enabled training loop.

    See :ref:`Partial-network capture<partial-network-capture>` for detailed use and constraints.

    If you pass a tuple of several callables, their captures will use the same memory pool.
    See :ref:`Graph memory management<graph-memory-management>` for when this is appropriate.

    Arguments:
        callables (torch.nn.Module or Python function, or tuple of these): Callable or callables to graph.
            See :ref:`Graph memory management<graph-memory-management>` for when passing a tuple of callables
            is appropriate.  If you pass a tuple of callables, their order in the tuple must be the same order
            they'll run in the live workload.
        sample_args (tuple of Tensors, or tuple of tuples of Tensors): Samples args for each callable.
            If a single callable was passed, ``sample_args`` must be a single tuple of argument Tensors.
            If a tuple of callables was passed, ``sample_args`` must be tuple of tuples of argument Tensors.
        num_warmup_iters (int): The number of warmup iterations. Currently, ``DataDistributedParallel`` needs
            11 iterations for warm up. Default: ``3``.
        allow_unused_input (bool): If False, specifying inputs that were not used when computing outputs
            (and therefore their grad is always zero) is an error. Defaults to False.
        pool (optional): Token (returned by :func:`~torch.cuda.graph_pool_handle` or
            :meth:`other_Graph_instance.pool()<torch.cuda.CUDAGraph.pool>`) or
            :class:`~torch.cuda.MemPool` that hints this graph may share memory
            with the indicated pool.  See :ref:`Graph memory management<graph-memory-management>`.
        enable_annotations (bool, optional): If ``True``, the forward and backward
            captures record kernel annotations from
            :func:`torch.cuda.graph_annotations.mark_kernels` scopes inside the
            callables (backward kernels are tagged via the scopes' autograd node
            hooks). See :mod:`torch.cuda.graph_annotations`. Default: ``False``.
        num_rng_states (int, optional): Maximum number of distinct generator states
            used by each forward or backward graph. Default: ``8``.

    .. note::
        The ``requires_grad`` state of each Tensor in ``sample_args`` must match the state
        that's expected for the corresponding real input in the training loop.

    .. warning::
        This API is in beta and may change in future releases.

    .. warning::
        ``sample_args`` for each callable must contain only Tensors. Other types are not allowed.

    .. warning::
        Returned callables do not support higher order differentiation (e.g., double backward).

    .. warning::
        In any :class:`~torch.nn.Module` passed to :func:`~make_graphed_callables`, only parameters
        may be trainable. Buffers must have ``requires_grad=False``.

    .. warning::
        After you pass a :class:`torch.nn.Module` through :func:`~make_graphed_callables`,
        you may not add or remove any of that Module's parameters or buffers.

    .. warning::
        :class:`torch.nn.Module`\s passed to :func:`~torch.cuda.make_graphed_callables` must not have module hooks
        registered on them at the time they are passed. However, registering hooks on modules *after* passing them
        through :func:`~torch.cuda.make_graphed_callables` is allowed.

    .. warning::
        When running a graphed callable, you must pass its arguments in the same order and format
        they appeared in that callable's ``sample_args``.

    .. warning::
        The automatic mixed precision is supported in :func:`~torch.cuda.make_graphed_callables` only with disabled
        caching. The context manager `torch.cuda.amp.autocast()` must have `cache_enabled=False`.
    """
    if torch.is_autocast_enabled() and torch.is_autocast_cache_enabled():
        raise RuntimeError(
            "make_graphed_callables does not support the autocast caching. Please set `cache_enabled=False`."
        )

    just_one_callable = False

    _sample_args: tuple[tuple[Tensor, ...], ...]
    if not isinstance(callables, tuple):
        just_one_callable = True
        callables = (callables,)
        _sample_args = (typing.cast(tuple[Tensor, ...], sample_args),)
    else:
        _sample_args = typing.cast(tuple[tuple[Tensor, ...], ...], sample_args)

    flatten_sample_args = []

    for c, args in zip(callables, _sample_args):
        if isinstance(c, torch.nn.Module):
            if not (
                len(c._backward_hooks) == 0
                and len(c._forward_hooks) == 0
                and len(c._forward_pre_hooks) == 0
            ):
                raise AssertionError(
                    "Modules must not have hooks registered at the time they are passed. However, registering hooks "
                    + "on modules after passing them through make_graphed_callables is allowed."
                )
            if not all(b.requires_grad is False for b in c.buffers()):
                raise AssertionError(
                    "In any :class:`~torch.nn.Module` passed to "
                    + ":func:`~make_graphed_callables`, only parameters may be trainable. All buffers must have "
                    + "``requires_grad=False``."
                )
        flatten_arg = torch.utils._pytree.arg_tree_leaves(*args)
        flatten_sample_args.append(tuple(flatten_arg))
        if not all(isinstance(arg, torch.Tensor) for arg in flatten_arg):
            raise AssertionError(
                "In the beta API, sample_args "
                + "for each callable must contain only Tensors. Other types are not allowed."
            )

    # If a callable is an nn.Module, its graph's full input surface is the args the user explicitly
    # passes to forward (ie, its sample_args) AND the module's parameter attributes.
    per_callable_len_user_args = [len(args) for args in flatten_sample_args]
    per_callable_module_params = [
        tuple(c.parameters()) if isinstance(c, torch.nn.Module) else ()
        for c in callables
    ]
    per_callable_static_input_surfaces = [
        flatten_sample_args[i] + per_callable_module_params[i]
        for i in range(len(callables))
    ]

    fwd_graphs = [
        torch.cuda.CUDAGraph(num_rng_states=num_rng_states)
        for _ in range(len(callables))
    ]
    bwd_graphs = [
        torch.cuda.CUDAGraph(num_rng_states=num_rng_states)
        for _ in range(len(callables))
    ]

    mempool = graph_pool_handle() if pool is None else pool

    # Warmup
    # Hopefully prevents cudnn benchmarking and other lazy-initialization cuda work
    # from ending up in any captures.
    torch.cuda.synchronize()
    # hipBLASLt handles are per-(device, stream) on ROCm and lazily created.
    # Need to use the same stream for warmup and capture to avoid capture errors.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for func, args, static_input_surface in zip(
            callables, _sample_args, per_callable_static_input_surfaces
        ):
            grad_inputs, outputs, outputs_grad = None, None, None
            for _ in range(num_warmup_iters):
                outputs = torch.utils._pytree.tree_leaves(func(*args))
                outputs_grad = tuple(o for o in outputs if o.requires_grad)
                if len(outputs_grad) > 0:
                    grad_inputs = torch.autograd.grad(
                        outputs=outputs_grad,
                        inputs=tuple(
                            i for i in static_input_surface if i.requires_grad
                        ),
                        grad_outputs=tuple(
                            torch.empty_like(o) for o in outputs if o.requires_grad
                        ),
                        only_inputs=True,
                        allow_unused=allow_unused_input,
                    )
            for v in [outputs, outputs_grad, grad_inputs]:
                del v

    torch.cuda.synchronize()

    # All captures here share a mempool. To avoid replays corrupting each other's memory,
    # the safest approach is to capture all passes in the same order they'll run:
    # fwd 1, fwd 2, ... fwd N, then bwd N, bwd N-1, ... bwd 1.

    # Capture forward graphs
    per_callable_static_outputs = []
    per_callable_output_unflatten_spec = []
    for func, args, fwd_graph in zip(callables, _sample_args, fwd_graphs):
        with torch.cuda.graph(
            fwd_graph,
            stream=stream,
            pool=mempool,
            capture_error_mode=capture_error_mode,
            enable_annotations=enable_annotations,
        ):
            func_outputs = func(*args)

        flatten_outputs, spec = torch.utils._pytree.tree_flatten(func_outputs)
        per_callable_static_outputs.append(tuple(flatten_outputs))
        per_callable_output_unflatten_spec.append(spec)

    # Capture backward graphs in reverse order
    per_callable_static_grad_outputs = []
    per_callable_static_grad_inputs = []
    for static_input_surface, static_outputs, bwd_graph in zip(
        reversed(per_callable_static_input_surfaces),
        reversed(per_callable_static_outputs),
        reversed(bwd_graphs),
    ):
        # For now, assumes all static_outputs require grad
        # assert all(o.requires_grad for o in static_outputs), "Outputs of graphed callables must require grad."
        static_grad_outputs = tuple(
            torch.empty_like(o) if o.requires_grad else None for o in static_outputs
        )

        outputs_grad = tuple(o for o in static_outputs if o.requires_grad)
        grad_inputs = None
        if len(outputs_grad) > 0:
            with torch.cuda.graph(
                bwd_graph,
                stream=stream,
                pool=mempool,
                capture_error_mode=capture_error_mode,
                enable_annotations=enable_annotations,
            ):
                grad_inputs = torch.autograd.grad(
                    outputs=outputs_grad,
                    inputs=tuple(i for i in static_input_surface if i.requires_grad),
                    grad_outputs=tuple(o for o in static_grad_outputs if o is not None),
                    only_inputs=True,
                    allow_unused=allow_unused_input,
                )

        # Constructs a tuple suitable for returning from Graphed.backward:
        # Pads out the actually-needed grads with Nones in gradient slots for inputs that don't require grad.
        # I couldn't think of a slick one-liner for this pattern.
        static_grad_inputs = []
        grad_idx = 0
        for arg in static_input_surface:
            if arg.requires_grad and grad_inputs is not None:
                static_grad_inputs.append(grad_inputs[grad_idx])
                grad_idx += 1
            else:
                static_grad_inputs.append(None)  # type: ignore[arg-type]
        static_grad_inputs = tuple(static_grad_inputs)  # type: ignore[assignment]

        per_callable_static_grad_outputs.append(static_grad_outputs)
        per_callable_static_grad_inputs.append(static_grad_inputs)

    # Reverses the most recent two lists
    per_callable_static_grad_outputs.reverse()
    per_callable_static_grad_inputs.reverse()
    # Now for every per_callable list, per_callable_*[i] holds the stuff for the ith callable.

    def make_graphed_autograd_function(
        fwd_graph: CUDAGraph,
        bwd_graph: CUDAGraph,
        module_params: tuple[torch.nn.Parameter, ...],
        len_user_args: int,
        output_unflatten_spec: torch.utils._pytree.TreeSpec,
        static_input_surface: tuple[Tensor, ...],
        static_outputs: tuple[Tensor, ...],
        static_grad_outputs: tuple[Tensor | None, ...],
        static_grad_inputs: tuple[Tensor, ...],
    ) -> Callable[..., object]:
        # Handed to Graphed.apply per call rather than closed over. A class and its
        # methods' closure cells form a reference cycle, so anything the methods close
        # over is freed by the cyclic collector rather than by refcount -- and freeing a
        # CUDAGraph runs cudaGraphDestroy/releasePool, which are illegal while some
        # unrelated stream is capturing. Passing them in keeps the graphs off the class,
        # so dropping the graphed callable releases them immediately, while ctx still
        # holds bwd_graph for as long as a backward can be run.
        graphs = (fwd_graph, bwd_graph)

        class Graphed(torch.autograd.Function):
            @staticmethod
            # pyrefly: ignore [bad-override]
            def forward(
                ctx: Any, graphs: tuple[CUDAGraph, CUDAGraph], *inputs: Tensor
            ) -> tuple[Tensor, ...]:
                fwd_graph, bwd_graph = graphs
                ctx.bwd_graph = bwd_graph
                # At this stage, only the user args may (potentially) be new tensors.
                for i in range(len_user_args):
                    if static_input_surface[i].data_ptr() != inputs[i].data_ptr():
                        static_input_surface[i].copy_(inputs[i])
                fwd_graph.replay()
                if not isinstance(static_outputs, tuple):
                    raise AssertionError(
                        f"static_outputs must be tuple, got {type(static_outputs)}"
                    )
                return tuple(o.detach() for o in static_outputs)

            @staticmethod
            @torch.autograd.function.once_differentiable
            # pyrefly: ignore [bad-override]
            def backward(ctx: Any, *grads: Tensor) -> tuple[Tensor | None, ...]:
                if len(grads) != len(static_grad_outputs):
                    raise AssertionError(
                        f"len(grads)={len(grads)} != len(static_grad_outputs)={len(static_grad_outputs)}"
                    )
                for g, grad in zip(static_grad_outputs, grads):
                    if g is not None:
                        # don't copy if autograd gods have been kind and the
                        # incoming grad is already in the right place
                        if g.data_ptr() != grad.data_ptr():
                            g.copy_(grad)
                ctx.bwd_graph.replay()

                # Input args that didn't require grad expect a None gradient.
                if not isinstance(static_grad_inputs, tuple):
                    raise AssertionError(
                        f"static_grad_inputs must be tuple, got {type(static_grad_inputs)}"
                    )
                # Leading None is the gradient for the graphs argument of forward.
                return (None,) + tuple(
                    # pyrefly: ignore [bad-argument-type]
                    b.detach() if b is not None else b
                    for b in static_grad_inputs
                )

        def functionalized(*user_args: object) -> object:
            # Runs the autograd function with inputs == all inputs to the graph that might require grad
            # (explicit user args + module parameters)
            # Assumes module params didn't change since capture.
            flatten_user_args = torch.utils._pytree.arg_tree_leaves(*user_args)
            out = Graphed.apply(graphs, *(tuple(flatten_user_args) + module_params))
            return torch.utils._pytree.tree_unflatten(out, output_unflatten_spec)

        return functionalized

    # Put together the final graphed callables
    ret: list[_ModuleOrCallable] = []
    for i, func in enumerate(callables):
        graphed = make_graphed_autograd_function(
            fwd_graphs[i],
            bwd_graphs[i],
            per_callable_module_params[i],
            per_callable_len_user_args[i],
            per_callable_output_unflatten_spec[i],
            per_callable_static_input_surfaces[i],
            per_callable_static_outputs[i],
            per_callable_static_grad_outputs[i],
            per_callable_static_grad_inputs[i],
        )

        if isinstance(func, torch.nn.Module):

            def make_graphed_forward(
                func: torch.nn.Module,
                graph_training_state: bool,
                graphed: Callable[_P, _R],
                orig_fwd: Callable[_P, _R],
            ) -> Callable[_P, _R]:
                # This closure is installed as func.forward, so closing over func (or over
                # orig_fwd, which is bound to it) would make the module a reference cycle
                # and everything it reaches -- including the CUDAGraphs graphed owns --
                # collectable only by the cyclic GC. That matters because freeing a
                # CUDAGraph runs cudaGraphDestroy/releasePool, which are illegal while an
                # unrelated stream is capturing, and the collector picks its own moment.
                # Hold the module weakly and rebind its original forward per call instead.
                func_ref = weakref.ref(func)
                # Exactly one of these ends up in new_fwd's closure. orig_fwd is bound to
                # func, so keeping it would reinstate the very cycle func_ref avoids;
                # unbind it and rebind per call. If forward was already an instance
                # attribute rather than a bound method there is nothing to unbind, and
                # that (rare) case keeps holding the module.
                orig_bound_to_func = getattr(orig_fwd, "__self__", None) is func
                orig_call: Callable[..., _R] = (
                    orig_fwd.__func__  # type: ignore[attr-defined]
                    if orig_bound_to_func
                    else orig_fwd
                )

                def new_fwd(*user_args: _P.args, **user_kwargs: _P.kwargs) -> _R:
                    module = func_ref()
                    if module is None:
                        raise RuntimeError(
                            "the graphed module has been freed; its forward cannot be "
                            "called on its own"
                        )
                    # If the module's training-or-eval state matches what we graphed,
                    # run the graph, otherwise run the original forward method
                    if module.training == graph_training_state:
                        return graphed(*user_args, **user_kwargs)
                    elif orig_bound_to_func:
                        return orig_call(module, *user_args, **user_kwargs)
                    else:
                        return orig_call(*user_args, **user_kwargs)

                return new_fwd

            func.forward = make_graphed_forward(
                func, func.training, graphed, func.forward
            )
            ret.append(func)
        else:
            ret.append(graphed)

    if just_one_callable:
        return ret[0]

    return tuple(ret)
