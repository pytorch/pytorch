# mypy: allow-untyped-defs
r"""This package adds support for device memory management implemented in CUDA."""

import bisect
import collections
import contextlib
import ctypes
import json
import logging
import pickle
import sys
import threading
import warnings
from collections.abc import Callable
from inspect import signature
from typing import Any, Literal, TYPE_CHECKING
from typing_extensions import deprecated, Self

import torch
from torch import _C
from torch._utils import _augment_memory_snapshot_stack_traces, _dummy_type

from . import (
    _get_amdsmi_device_index,
    _get_device_index,
    _get_nvml_device_index,
    _lazy_init,
    is_initialized,
)
from ._memory_viz import memory as _memory, segments as _segments
from ._utils import _check_cuda_bindings, _cuda_bindings_driver as _drv
from .green_contexts import get_num_locality_domains, is_localization_supported


if TYPE_CHECKING:
    from torch.types import Device


__all__ = [
    "caching_allocator_alloc",
    "caching_allocator_delete",
    "caching_allocator_disabled",
    "caching_allocator_enable",
    "get_per_process_memory_fraction",
    "set_per_process_memory_fraction",
    "empty_cache",
    "memory_stats",
    "memory_stats_as_nested_dict",
    "reset_accumulated_memory_stats",
    "reset_peak_memory_stats",
    "reset_max_memory_allocated",
    "reset_max_memory_cached",
    "host_memory_stats",
    "host_memory_stats_as_nested_dict",
    "reset_accumulated_host_memory_stats",
    "reset_peak_host_memory_stats",
    "memory_allocated",
    "max_memory_allocated",
    "memory_reserved",
    "max_memory_reserved",
    "memory_cached",
    "max_memory_cached",
    "memory_snapshot",
    "memory_summary",
    "list_gpu_processes",
    "mem_get_info",
    "get_allocator_backend",
    "CUDAPluggableAllocator",
    "LocalityInterleavedAllocator",
    "change_current_allocator",
    "MemPool",
    "LocalizedAllocator",
    "use_mem_pool",
    "HostMemPool",
]


if not hasattr(torch._C, "_cuda_CUDAAllocator"):
    # Define dummy base classes
    torch._C.__dict__["_cuda_CUDAAllocator"] = _dummy_type("_cuda_CUDAAllocator")


if not hasattr(torch._C, "_MemPool"):
    # Define dummy base classes
    torch._C.__dict__["_MemPool"] = _dummy_type("_MemPool")
    torch._C.__dict__["_cuda_beginAllocateToPool"] = _dummy_type(
        "_cuda_beginAllocateToPool"
    )
    torch._C.__dict__["_cuda_beginAllocateCurrentThreadToPool"] = _dummy_type(
        "_cuda_beginAllocateCurrentThreadToPool"
    )
    torch._C.__dict__["_cuda_endAllocateToPool"] = _dummy_type(
        "_cuda_endAllocateToPool"
    )
    torch._C.__dict__["_cuda_releasePool"] = _dummy_type("_cuda_releasePool")

if not hasattr(torch._C, "_HostMemPool"):
    # Define dummy base classes
    torch._C.__dict__["_HostMemPool"] = _dummy_type("_HostMemPool")
    torch._C.__dict__["_host_beginAllocateCurrentThreadToPool"] = _dummy_type(
        "_host_beginAllocateCurrentThreadToPool"
    )
    torch._C.__dict__["_host_endAllocateCurrentThreadToPool"] = _dummy_type(
        "_host_endAllocateCurrentThreadToPool"
    )

from torch._C import (  # noqa: F401
    _cuda_beginAllocateCurrentThreadToPool,
    _cuda_beginAllocateToPool,
    _cuda_CUDAAllocator,
    _cuda_endAllocateToPool,
    _cuda_releasePool,
    _host_beginAllocateCurrentThreadToPool,
    _host_endAllocateCurrentThreadToPool,
    _HostMemPool,
    _MemPool,
)


def _host_allocator():
    _lazy_init()
    return torch._C._cuda_cudaHostAllocator()


def caching_allocator_alloc(size, device: "Device" = None, stream=None):
    r"""Perform a memory allocation using the CUDA memory allocator.

    Memory is allocated for a given device and a stream, this
    function is intended to be used for interoperability with other
    frameworks. Allocated memory is released through
    :func:`~torch.cuda.caching_allocator_delete`.

    Args:
        size (int): number of bytes to be allocated.
        device (torch.device or int, optional): selected device. If it is
            ``None`` the default CUDA device is used.
        stream (torch.cuda.Stream or int, optional): selected stream. If is ``None`` then
            the default stream for the selected device is used.

    .. note::
        See :ref:`cuda-memory-management` for more details about GPU memory
        management.
    """
    if device is None:
        device = torch.cuda.current_device()
    device = _get_device_index(device)
    if stream is None:
        stream = torch.cuda.current_stream(device)
    if isinstance(stream, torch.cuda.streams.Stream):
        stream = stream.cuda_stream
    if not isinstance(stream, int):
        raise TypeError(
            "Invalid type for stream argument, must be "
            "`torch.cuda.Stream` or `int` representing a pointer "
            "to an existing stream"
        )
    with torch.cuda.device(device):
        return torch._C._cuda_cudaCachingAllocator_raw_alloc(size, stream)


def caching_allocator_delete(mem_ptr):
    r"""Delete memory allocated using the CUDA memory allocator.

    Memory allocated with :func:`~torch.cuda.caching_allocator_alloc`.
    is freed here. The associated device and stream are tracked inside
    the allocator.

    Args:
        mem_ptr (int): memory address to be freed by the allocator.

    .. note::
        See :ref:`cuda-memory-management` for more details about GPU memory
        management.
    """
    torch._C._cuda_cudaCachingAllocator_raw_delete(mem_ptr)


def caching_allocator_enable(value: bool = True) -> None:
    r"""Enable or disable the CUDA memory allocator. On by default."""
    if is_initialized():
        torch._C._cuda_cudaCachingAllocator_enable(value)


@contextlib.contextmanager
def caching_allocator_disabled():
    r"""Context manager that temporarily disables the CUDA caching allocator."""
    # pyrefly: ignore [missing-attribute]
    prev = torch._C._cuda_cudaCachingAllocator_is_enabled()
    caching_allocator_enable(False)
    try:
        yield
    finally:
        caching_allocator_enable(prev)


def set_per_process_memory_fraction(fraction, device: "Device" = None) -> None:
    r"""Set memory fraction for a process.

    The fraction is used to limit an caching allocator to allocated memory on a CUDA device.
    The allowed value equals the total visible memory multiplied fraction.
    If trying to allocate more than the allowed value in a process, will raise an out of
    memory error in allocator.

    Args:
        fraction(float): Range: 0~1. Allowed memory equals total_memory * fraction.
        device (torch.device or int, optional): selected device. If it is
            ``None`` the default CUDA device is used.
    .. note::
        In general, the total available free memory is less than the total capacity.
    """
    _lazy_init()
    if device is None:
        device = torch.cuda.current_device()
    device = _get_device_index(device)
    if not isinstance(fraction, float):
        raise TypeError("Invalid type for fraction argument, must be `float`")
    if fraction < 0 or fraction > 1:
        raise ValueError(f"Invalid fraction value: {fraction}. Allowed range: 0~1")

    torch._C._cuda_setMemoryFraction(fraction, device)


def get_per_process_memory_fraction(device: "Device" = None) -> float:
    r"""Get memory fraction for a process.

    Args:
        device (torch.device or int, optional): selected device. If it is
            ``None`` the default CUDA device is used.
    Returns:
        memory fraction, in range 0~1. Allowed memory equals total_memory * fraction.
    """
    _lazy_init()
    if device is None:
        device = torch.cuda.current_device()
    device = _get_device_index(device)
    return torch._C._cuda_getMemoryFraction(device)


def empty_cache() -> None:
    r"""Release all unoccupied cached memory currently held by the caching
    allocator so that those can be used in other GPU application and visible in
    `nvidia-smi`.

    .. note::
        :func:`~torch.cuda.empty_cache` doesn't increase the amount of GPU
        memory available for PyTorch. However, it may help reduce fragmentation
        of GPU memory in certain cases. See :ref:`cuda-memory-management` for
        more details about GPU memory management.
    """
    if is_initialized():
        torch._C._cuda_emptyCache()


def _recurse_add_to_result(result, prefix, obj, format_key):
    if isinstance(obj, dict):
        if prefix:
            prefix += "."
        for key, value in obj.items():
            _recurse_add_to_result(result, prefix + format_key(key), value, format_key)
    else:
        result.append((prefix, obj))


def memory_stats(device: "Device" = None) -> dict[str, Any]:
    r"""Return a dictionary of CUDA memory allocator statistics for a given device.

    The return value of this function is a dictionary of statistics, each of
    which is a non-negative integer.

    Core statistics:

    - ``"allocated.{all,large_pool,small_pool}.{current,peak,allocated,freed}"``:
      number of allocation requests received by the memory allocator.
    - ``"allocated_bytes.{all,large_pool,small_pool}.{current,peak,allocated,freed}"``:
      amount of allocated memory.
    - ``"segment.{all,large_pool,small_pool}.{current,peak,allocated,freed}"``:
      number of reserved segments from ``cudaMalloc()``.
    - ``"reserved_bytes.{all,large_pool,small_pool}.{current,peak,allocated,freed}"``:
      amount of reserved memory.
    - ``"active.{all,large_pool,small_pool}.{current,peak,allocated,freed}"``:
      number of active memory blocks.
    - ``"active_bytes.{all,large_pool,small_pool}.{current,peak,allocated,freed}"``:
      amount of active memory.
    - ``"inactive_split.{all,large_pool,small_pool}.{current,peak,allocated,freed}"``:
      number of inactive, non-releasable memory blocks.
    - ``"inactive_split_bytes.{all,large_pool,small_pool}.{current,peak,allocated,freed}"``:
      amount of inactive, non-releasable memory.

    For these core statistics, values are broken down as follows.

    Pool type:

    - ``all``: combined statistics across all memory pools.
    - ``large_pool``: statistics for the large allocation pool
      (as of June 2025, for size >= 1MB allocations).
    - ``small_pool``: statistics for the small allocation pool
      (as of June 2025, for size < 1MB allocations).

    Metric type:

    - ``current``: current value of this metric.
    - ``peak``: maximum value of this metric.
    - ``allocated``: historical total increase in this metric.
    - ``freed``: historical total decrease in this metric.

    In addition to the core statistics, we also provide some simple event
    counters:

    - ``"num_alloc_retries"``: number of failed ``cudaMalloc`` calls that
      result in a cache flush and retry.
    - ``"num_ooms"``: number of out-of-memory errors thrown.
    - ``"num_sync_all_streams"``: number of ``synchronize_and_free_events`` calls.
    - ``"num_device_alloc"``: number of CUDA allocation calls. This includes both
      cuMemMap and cudaMalloc.
    - ``"num_device_free"``: number of CUDA free calls. This includes both cuMemUnmap
      and cudaFree.
    - ``"num_oom_rejections"``: number of allocations preemptively rejected by the
        throw_on_cudamalloc_oom + per_process_memory_fraction policy.

    The caching allocator can be configured via ENV to not split blocks larger than a
    defined size (see Memory Management section of the Cuda Semantics documentation).
    This helps avoid memory fragmentation but may have a performance
    penalty. Additional outputs to assist with tuning and evaluating impact:

    - ``"max_split_size"``: blocks above this size will not be split.
    - ``"oversize_allocations.{current,peak,allocated,freed}"``:
      number of over-size allocation requests received by the memory allocator.
    - ``"oversize_segments.{current,peak,allocated,freed}"``:
      number of over-size reserved segments from ``cudaMalloc()``.

    The caching allocator can be configured via ENV to round memory allocations in order
    to reduce fragmentation. Sometimes the overhead from rounding can be higher than
    the fragmentation it helps reduce. The following stat can be used to check if
    rounding adds too much overhead:

    - ``"requested_bytes.{all,large_pool,small_pool}.{current,peak,allocated,freed}"``:
      memory requested by client code, compare this with allocated_bytes to check if
      allocation rounding adds too much overhead.
    - ``"reserved_bytes_by_private_pools"``: nested dictionary keyed by
      ``torch.cuda.MemPool.id`` tuples. Each value has the same
      ``{all,large_pool,small_pool}.{current,peak,allocated,freed}`` structure
      as ``reserved_bytes``, but scoped to a single private pool. In
      :func:`~torch.cuda.memory_stats`, tuple keys are flattened by joining
      their stringified elements with ``"_"``, so ``(0, 1)`` becomes ``"0_1"``.

    Args:
        device (torch.device or int, optional): selected device. Returns
            statistics for the current device, given by :func:`~torch.cuda.current_device`,
            if :attr:`device` is ``None`` (default).

    .. note::
        See :ref:`cuda-memory-management` for more details about GPU memory
        management.

    .. note::
        With :ref:`backend:cudaMallocAsync<cuda-memory-envvars>`, some stats are not
        meaningful, and are always reported as zero.
    """
    result = []

    def _format_key(key):
        if isinstance(key, str):
            return key
        if isinstance(key, tuple):
            return "_".join(str(part) for part in key)
        return str(key)

    stats = memory_stats_as_nested_dict(device=device)
    _recurse_add_to_result(result, "", stats, _format_key)
    result.sort()

    return collections.OrderedDict(result)


def memory_stats_as_nested_dict(device: "Device" = None) -> dict[str, Any]:
    r"""Return the result of :func:`~torch.cuda.memory_stats` as a nested dictionary."""
    if not is_initialized():
        return {}
    device = _get_device_index(device, optional=True)
    return torch._C._cuda_memoryStats(device)


def reset_accumulated_memory_stats(device: "Device" = None) -> None:
    r"""Reset the "accumulated" (historical) stats tracked by the CUDA memory allocator.

    See :func:`~torch.cuda.memory_stats` for details. Accumulated stats correspond to
    the `"allocated"` and `"freed"` keys in each individual stat dict, as well as
    `"num_alloc_retries"` and `"num_ooms"`.

    Args:
        device (torch.device or int, optional): selected device. Returns
            statistic for the current device, given by :func:`~torch.cuda.current_device`,
            if :attr:`device` is ``None`` (default).

    .. note::
        See :ref:`cuda-memory-management` for more details about GPU memory
        management.
    """
    device = _get_device_index(device, optional=True)
    return torch._C._cuda_resetAccumulatedMemoryStats(device)


def reset_peak_memory_stats(device: "Device" = None) -> None:
    r"""Reset the "peak" stats tracked by the CUDA memory allocator.

    See :func:`~torch.cuda.memory_stats` for details. Peak stats correspond to the
    `"peak"` key in each individual stat dict.

    Args:
        device (torch.device or int, optional): selected device. Returns
            statistic for the current device, given by :func:`~torch.cuda.current_device`,
            if :attr:`device` is ``None`` (default).

    .. note::
        See :ref:`cuda-memory-management` for more details about GPU memory
        management.
    """
    device = _get_device_index(device, optional=True)
    return torch._C._cuda_resetPeakMemoryStats(device)


def host_memory_stats() -> dict[str, Any]:
    r"""Return a dictionary of pinned (host) allocator statistics.

    Core statistics (host pinned allocator):

    - ``"allocations.{current,peak,allocated,freed}"``:
      pinned blocks owned by the allocator (active + cached). Grows when a new
      block is created via CUDA and shrinks when cached blocks are returned.
    - ``"allocated_bytes.{current,peak,allocated,freed}"``:
      bytes of pinned blocks owned by the allocator (active + cached), using
      the rounded block size requested from CUDA.
    - ``"active_requests.{current,peak,allocated,freed}"``:
      blocks currently checked out to callers (increments on handout, decrements
      when the block becomes reusable after stream deps finish).
    - ``"active_bytes.{current,peak,allocated,freed}"``:
      bytes corresponding to active blocks.

    Metric type:

    - ``current``: current value.
    - ``peak``: maximum value.
    - ``allocated``: historical total increase.
    - ``freed``: historical total decrease.

    Event/timing counters:

    - ``"num_host_alloc"`` / ``"num_host_free"``: blocks created to grow the
      pool / cached blocks returned to CUDA (matches allocations allocated/freed).
    - ``"host_alloc_time.{total,max,min,count,avg}"``: time in CUDA alloc calls
      when growing the pool (microseconds).
    - ``"host_free_time.{total,max,min,count,avg}"``: time in CUDA free calls
      when cached blocks are returned (microseconds).

    Block sizes are rounded up to the next power of two before calling CUDA, so
    byte stats reflect the rounded size. Peak values are aggregated per bucket
    and are a best-effort approximation of the true peak.
    """
    result = []

    stats = host_memory_stats_as_nested_dict()
    _recurse_add_to_result(result, "", stats, str)
    result.sort()

    return collections.OrderedDict(result)


def host_memory_stats_as_nested_dict() -> dict[str, Any]:
    r"""Return the result of :func:`~torch.cuda.host_memory_stats` as a nested dictionary."""
    if not is_initialized():
        return {}
    return torch._C._cuda_hostMemoryStats()


def reset_accumulated_host_memory_stats() -> None:
    r"""Reset the "accumulated" (historical) stats tracked by the host memory allocator.

    See :func:`~torch.cuda.host_memory_stats` for details. Accumulated stats correspond to
    the `"allocated"` and `"freed"` keys in each individual stat dict.
    """
    return torch._C._cuda_resetAccumulatedHostMemoryStats()


def reset_peak_host_memory_stats() -> None:
    r"""Reset the "peak" stats tracked by the host memory allocator.

    See :func:`~torch.cuda.host_memory_stats` for details. Peak stats correspond to the
    `"peak"` key in each individual stat dict.
    """
    return torch._C._cuda_resetPeakHostMemoryStats()


def reset_max_memory_allocated(device: "Device" = None) -> None:
    r"""Reset the starting point in tracking maximum GPU memory occupied by tensors for a given device.

    See :func:`~torch.cuda.max_memory_allocated` for details.

    Args:
        device (torch.device or int, optional): selected device. Returns
            statistic for the current device, given by :func:`~torch.cuda.current_device`,
            if :attr:`device` is ``None`` (default).

    .. warning::
        This function now calls :func:`~torch.cuda.reset_peak_memory_stats`, which resets
        /all/ peak memory stats.

    .. note::
        See :ref:`cuda-memory-management` for more details about GPU memory
        management.
    """
    warnings.warn(
        "torch.cuda.reset_max_memory_allocated now calls torch.cuda.reset_peak_memory_stats, "
        "which resets /all/ peak memory stats.",
        FutureWarning,
        stacklevel=2,
    )
    return reset_peak_memory_stats(device=device)


def reset_max_memory_cached(device: "Device" = None) -> None:
    r"""Reset the starting point in tracking maximum GPU memory managed by the caching allocator for a given device.

    See :func:`~torch.cuda.max_memory_cached` for details.

    Args:
        device (torch.device or int, optional): selected device. Returns
            statistic for the current device, given by :func:`~torch.cuda.current_device`,
            if :attr:`device` is ``None`` (default).

    .. warning::
        This function now calls :func:`~torch.cuda.reset_peak_memory_stats`, which resets
        /all/ peak memory stats.

    .. note::
        See :ref:`cuda-memory-management` for more details about GPU memory
        management.
    """
    warnings.warn(
        "torch.cuda.reset_max_memory_cached now calls torch.cuda.reset_peak_memory_stats, "
        "which resets /all/ peak memory stats.",
        FutureWarning,
        stacklevel=2,
    )
    return reset_peak_memory_stats(device=device)


def memory_allocated(device: "Device" = None) -> int:
    r"""Return the current GPU memory occupied by tensors in bytes for a given device.

    Args:
        device (torch.device or int, optional): selected device. Returns
            statistic for the current device, given by :func:`~torch.cuda.current_device`,
            if :attr:`device` is ``None`` (default).

    .. note::
        This is likely less than the amount shown in `nvidia-smi` since some
        unused memory can be held by the caching allocator and some context
        needs to be created on GPU. See :ref:`cuda-memory-management` for more
        details about GPU memory management.
    """
    return memory_stats(device=device).get("allocated_bytes.all.current", 0)


def max_memory_allocated(device: "Device" = None) -> int:
    r"""Return the maximum GPU memory occupied by tensors in bytes for a given device.

    By default, this returns the peak allocated memory since the beginning of
    this program. :func:`~torch.cuda.reset_peak_memory_stats` can be used to
    reset the starting point in tracking this metric. For example, these two
    functions can measure the peak allocated memory usage of each iteration in a
    training loop.

    Args:
        device (torch.device or int, optional): selected device. Returns
            statistic for the current device, given by :func:`~torch.cuda.current_device`,
            if :attr:`device` is ``None`` (default).

    .. note::
        See :ref:`cuda-memory-management` for more details about GPU memory
        management.
    """
    return memory_stats(device=device).get("allocated_bytes.all.peak", 0)


def memory_reserved(device: "Device" = None) -> int:
    r"""Return the current GPU memory managed by the caching allocator in bytes for a given device.

    Args:
        device (torch.device or int, optional): selected device. Returns
            statistic for the current device, given by :func:`~torch.cuda.current_device`,
            if :attr:`device` is ``None`` (default).

    .. note::
        See :ref:`cuda-memory-management` for more details about GPU memory
        management.
    """
    return memory_stats(device=device).get("reserved_bytes.all.current", 0)


def max_memory_reserved(device: "Device" = None) -> int:
    r"""Return the maximum GPU memory managed by the caching allocator in bytes for a given device.

    By default, this returns the peak cached memory since the beginning of this
    program. :func:`~torch.cuda.reset_peak_memory_stats` can be used to reset
    the starting point in tracking this metric. For example, these two functions
    can measure the peak cached memory amount of each iteration in a training
    loop.

    Args:
        device (torch.device or int, optional): selected device. Returns
            statistic for the current device, given by :func:`~torch.cuda.current_device`,
            if :attr:`device` is ``None`` (default).

    .. note::
        See :ref:`cuda-memory-management` for more details about GPU memory
        management.

    .. note::
        Under ``PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync``, the peak is
        computed by summing the high-water marks of the default mempool and the
        device graph-memory pool (CUDA graph captures reserve backing in the
        latter). Because those two high-water marks need not occur at the same
        instant, the reported peak is a conservative *upper bound* on the true
        simultaneous peak. The current value
        (:func:`~torch.cuda.memory_reserved`) is exact.
    """
    return memory_stats(device=device).get("reserved_bytes.all.peak", 0)


@deprecated(
    "`torch.cuda.memory_cached` has been renamed to `torch.cuda.memory_reserved`",
    category=FutureWarning,
)
def memory_cached(device: "Device" = None) -> int:
    r"""Deprecated; see :func:`~torch.cuda.memory_reserved`."""
    return memory_reserved(device=device)


@deprecated(
    "`torch.cuda.max_memory_cached` has been renamed to `torch.cuda.max_memory_reserved`",
    category=FutureWarning,
)
def max_memory_cached(device: "Device" = None) -> int:
    r"""Deprecated; see :func:`~torch.cuda.max_memory_reserved`."""
    return max_memory_reserved(device=device)


def memory_snapshot(mempool_id=None, include_traces=True):
    r"""Return a snapshot of the CUDA memory allocator state across all devices.

    Interpreting the output of this function requires familiarity with the
    memory allocator internals.

    Args:
        mempool_id: Optional memory pool ID to get snapshot for a specific pool
        include_traces: Whether to include trace entries in the snapshot.
            If True (default), all trace entries are included.
            If False, no trace entries are included (lightweight/fast snapshot).

    .. note::
        See :ref:`cuda-memory-management` for more details about GPU memory
        management.
    """
    if mempool_id is None:
        # pyrefly: ignore [bad-argument-type]
        return torch._C._cuda_memorySnapshot((0, 0, include_traces))["segments"]
    else:
        return torch._C._cuda_memorySnapshot(
            # pyrefly: ignore [bad-argument-type]
            (mempool_id[0], mempool_id[1], include_traces)
        )["segments"]


def _restore_expandable_segments(
    segments: list[dict[str, Any]],
    mempool_id: tuple[int, int],
    device: "Device" = None,
) -> None:
    r"""Re-create expandable segments at the virtual addresses they had in a
    previous process, and map back the ranges they had mapped.

    ``segments`` are entries from :func:`memory_snapshot` taken in the earlier
    process, all on ``device``. Each reservation is recreated at its saved
    address with its saved reservation size and segment size (mapping
    granularity), regardless of this process's ``expandable_segments_reserve``
    and ``large_segment_size_mb``. Restored memory gets this process's IPC handle
    type like any other allocation, but memory saved shareable (and, for fabric
    handles, fabric-capable) must be so here too.
    See Note [Expandable Segment Reserved Address].

    The restored ranges become free blocks in the pool ``mempool_id``, so
    ``UntypedStorage._resize_with_addr_`` can then place a tensor back at its
    original address. A private pool must already exist, and its owner (e.g. the
    :class:`MemPool` whose ``.id`` is passed) must outlive the restored
    addresses; ``(0, 0)`` is the default pool.

    Earlier allocations in this process are allowed, but restoring raises if one
    of them overlaps a saved reservation (holes included) or leaves too little
    memory to map the saved ranges back; call this as early as possible. A
    segment that fails to restore leaves nothing behind, but segments restored
    before it stay in the pool, so to retry the whole list, first drop the pool
    and call :func:`empty_cache`, or use a fresh process.

    .. warning::
        Internal API, subject to change. Requires
        ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True``.
    """
    device_index = _get_device_index(device, optional=True)
    # memory_snapshot reports each mapped run of a segment as its own entry;
    # regroup the runs by segment base.
    layouts: dict[tuple[str, int], dict[str, int]] = {}
    runs: dict[tuple[str, int], list[tuple[int, int]]] = {}
    for seg in segments:
        addr, base = seg["address"], seg["expandable_segment_base"]
        if not seg["is_expandable"]:
            raise ValueError(
                f"segment at {addr:#x} is not an expandable segment, so its address "
                "cannot be reproduced; set expandable_segments:True before making "
                "the allocations to be saved"
            )
        if seg["segment_type"] not in ("small", "large"):
            raise ValueError(
                f"segment at {addr:#x} has unknown segment_type {seg['segment_type']!r}"
            )
        if seg.get("device", device_index) != device_index:
            raise ValueError(
                f"segment at {addr:#x} is on device {seg['device']}, not device {device_index}"
            )
        key = (seg["segment_type"], base)
        layout = {
            "reserve_size": seg["expandable_reservation_size"],
            "segment_size": seg["expandable_segment_size"],
            "handle_type": seg["expandable_segment_handle_type"],
        }
        if layouts.setdefault(key, layout) != layout:
            raise ValueError(
                f"segments in the reservation at {base:#x} disagree on its layout: "
                f"{layouts[key]} vs {layout}"
            )
        runs.setdefault(key, []).append((addr - base, seg["total_size"]))

    for (segment_type, base), ranges in runs.items():
        torch._C._cuda_restoreExpandableSegment(
            device=device_index,
            mempool_id=mempool_id,
            is_small=segment_type == "small",
            address=base,
            mapped_ranges=sorted(ranges),
            **layouts[(segment_type, base)],
        )


def memory_summary(device: "Device" = None, abbreviated: bool = False) -> str:
    r"""Return a human-readable printout of the current memory allocator statistics for a given device.

    This can be useful to display periodically during training, or when
    handling out-of-memory exceptions.

    Args:
        device (torch.device or int, optional): selected device. Returns
            printout for the current device, given by :func:`~torch.cuda.current_device`,
            if :attr:`device` is ``None`` (default).
        abbreviated (bool, optional): whether to return an abbreviated summary
            (default: False).

    .. note::
        See :ref:`cuda-memory-management` for more details about GPU memory
        management.
    """
    device = _get_device_index(device, optional=True)
    stats = memory_stats(device=device)

    def _format_size(sz, pref_sz):
        prefixes = ["B  ", "KiB", "MiB", "GiB", "TiB", "PiB"]
        prefix = prefixes[0]
        for new_prefix in prefixes[1:]:
            if pref_sz < 768 * 1024:
                break
            prefix = new_prefix
            sz //= 1024
            pref_sz /= 1024
        return f"{sz:6d} {prefix}"

    def _format_count(cnt, pref_cnt):
        prefixes = [" ", "K", "M"]
        prefix = prefixes[0]
        for new_prefix in prefixes[1:]:
            if pref_cnt < 750 * 1000:
                break
            prefix = new_prefix
            cnt //= 1000
            pref_cnt /= 1000
        return f"{cnt:7d} {prefix} "

    metrics_to_display = [
        ("allocated_bytes", "Allocated memory", _format_size),
        ("active_bytes", "Active memory", _format_size),
        ("requested_bytes", "Requested memory", _format_size),
        ("reserved_bytes", "GPU reserved memory", _format_size),
        ("inactive_split_bytes", "Non-releasable memory", _format_size),
        ("allocation", "Allocations", _format_count),
        ("active", "Active allocs", _format_count),
        ("segment", "GPU reserved segments", _format_count),
        ("inactive_split", "Non-releasable allocs", _format_count),
    ]

    lines = []
    lines.append("=" * 75)
    lines.append(" {_:16} PyTorch CUDA memory summary, device ID {device:<17d} ")
    lines.append("-" * 75)
    lines.append(
        "  {_:9} CUDA OOMs: {num_ooms:<12d} | {_:6} cudaMalloc retries: {num_alloc_retries:<8d}  "
    )
    lines.append("=" * 75)
    lines.append(
        "        Metric         | Cur Usage  | Peak Usage | Tot Alloc  | Tot Freed  "
    )

    for metric_key, metric_name, formatter in metrics_to_display:
        lines.append("-" * 75)
        submetrics = [("all", metric_name)]
        if not abbreviated:
            submetrics.append(("large_pool", "      from large pool"))
            submetrics.append(("small_pool", "      from small pool"))

        current_prefval, peak_prefval, allocated_prefval, freed_prefval = (
            None,
            None,
            None,
            None,
        )

        for submetric_key, submetric_name in submetrics:
            prefix = metric_key + "." + submetric_key + "."

            current = stats[prefix + "current"]
            peak = stats[prefix + "peak"]
            allocated = stats[prefix + "allocated"]
            freed = stats[prefix + "freed"]

            if current_prefval is None:
                current_prefval = current
                peak_prefval = peak
                allocated_prefval = allocated
                freed_prefval = freed

            lines.append(
                # pyrefly: ignore [bad-argument-type]
                f" {submetric_name:<21} | {formatter(current, current_prefval)} | {formatter(peak, peak_prefval)} | "
                f"{formatter(allocated, allocated_prefval)} | {formatter(freed, freed_prefval)} ",
            )

    metrics_to_display = [
        ("oversize_allocations", "Oversize allocations", _format_count),
        ("oversize_segments", "Oversize GPU segments", _format_count),
    ]

    for metric_key, metric_name, formatter in metrics_to_display:
        lines.append("-" * 75)

        prefix = metric_key + "."

        current = stats[prefix + "current"]
        peak = stats[prefix + "peak"]
        allocated = stats[prefix + "allocated"]
        freed = stats[prefix + "freed"]

        lines.append(
            # pyrefly: ignore [bad-argument-type]
            f" {metric_name:<21} | {formatter(current, current)} | {formatter(peak, peak)} | "
            f"{formatter(allocated, allocated)} | {formatter(freed, freed)} ",
        )

    lines.append("=" * 75)

    fmt_dict = {"_": "", "device": device}
    for k, v in stats.items():
        fmt_dict[k.replace(".", "-")] = v
    return "|" + "|\n|".join(lines).format(**fmt_dict) + "|\n"


def list_gpu_processes(device: "Device" = None) -> str:
    r"""Return a human-readable printout of the running processes and their GPU memory use for a given device.

    This can be useful to display periodically during training, or when
    handling out-of-memory exceptions.

    Args:
        device (torch.device or int, optional): selected device. Returns
            printout for the current device, given by :func:`~torch.cuda.current_device`,
            if :attr:`device` is ``None`` (default).
    """
    if not torch.version.hip:
        try:
            import pynvml  # type: ignore[import]
        except ModuleNotFoundError:
            return "pynvml module not found, please install nvidia-ml-py"
        # pyrefly: ignore [import-error, missing-import, missing-module-attribute]
        from pynvml import NVMLError_DriverNotLoaded

        try:
            pynvml.nvmlInit()
        except NVMLError_DriverNotLoaded:
            return "cuda driver can't be loaded, is cuda enabled?"

        device = _get_nvml_device_index(device)
        handle = pynvml.nvmlDeviceGetHandleByIndex(device)
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
    else:
        try:
            import amdsmi  # type: ignore[import]
        except ModuleNotFoundError:
            return "amdsmi module not found, please install amdsmi"
        try:
            amdsmi.amdsmi_init()  # type: ignore[attr-defined]
        except amdsmi.AmdSmiException:  # type: ignore[attr-defined]
            return "amdsmi driver can't be loaded, is ROCm installed?"

        device = _get_amdsmi_device_index(device)

        try:
            handle = amdsmi.amdsmi_get_processor_handles()[device]  # type: ignore[attr-defined]
            procs = amdsmi.amdsmi_get_gpu_process_list(handle)  # type: ignore[attr-defined]
        except amdsmi.AmdSmiException:  # type: ignore[attr-defined]
            return "amdsmi cannot list processes from other users"

    lines = []
    lines.append(f"GPU:{device}")
    if len(procs) == 0:
        lines.append("no processes are running")
    for p in procs:
        if not torch.version.hip:
            mem = p.usedGpuMemory / (1024 * 1024)
            pid = p.pid
        else:
            try:
                proc_info = amdsmi.amdsmi_get_gpu_process_info(handle, p)  # type: ignore[possibly-undefined]
            except AttributeError:
                # https://github.com/ROCm/amdsmi/commit/c551c3caedbd903ba828e7fdffa5b56d475a15e7
                # is a BC-breaking change that removes amdsmi_get_gpu_process_info API from amdsmi
                proc_info = p
            mem = proc_info["memory_usage"]["vram_mem"] / (1024 * 1024)
            pid = proc_info["pid"]
        lines.append(f"process {pid:>10d} uses {mem:>12.3f} MB GPU memory")
    return "\n".join(lines)


def mem_get_info(device: "Device" = None) -> tuple[int, int]:
    r"""Return the global free and total GPU memory for a given device using cudaMemGetInfo.

    Args:
        device (torch.device or int or str, optional): selected device. Returns
            statistic for the current device, given by :func:`~torch.cuda.current_device`,
            if :attr:`device` is ``None`` (default) or if the device index is not specified.

    .. note::
        See :ref:`cuda-memory-management` for more
        details about GPU memory management.
    """
    if device is None:
        device = torch.cuda.current_device()
    # optional=True allows `device = torch.device('cuda')` for which device.index is None
    device = _get_device_index(device, optional=True)
    return torch.cuda.cudart().cudaMemGetInfo(device)


def _record_memory_history_legacy(
    enabled: bool,
    record_context=True,
    trace_alloc_max_entries=1,
    trace_alloc_record_context=False,
    device: "Device" = None,
    record_context_cpp=False,
    clear_history=False,
    compile_context=False,
    global_record_annotations=False,
    skip_actions=None,
    record_pinned_host_memory=False,
    record_cuda=True,
):
    _C._cuda_record_memory_history_legacy(  # type: ignore[call-arg]
        enabled,
        record_context,
        # pyrefly: ignore [bad-argument-type]
        trace_alloc_max_entries,
        trace_alloc_record_context,
        record_context_cpp,
        clear_history,
        compile_context,
        global_record_annotations,
        # pyrefly: ignore [bad-argument-count]
        skip_actions if skip_actions is not None else [],
        record_pinned_host_memory,
        record_cuda,
    )


def _record_memory_history(
    enabled: Literal["state", "all"] | None = "all", *args, **kwargs
) -> None:
    """Enable recording of stack traces associated with memory
    allocations, so you can tell what allocated any piece of memory in
    :func:`torch.cuda.memory._snapshot()`.

    In addition to keeping stack traces with each current allocation and free,
    this will also enable recording of a history of all alloc/free events.

    Use :func:`torch.cuda.memory._snapshot()` to retrieve this information,
    and the tools in `_memory_viz.py` to visualize snapshots.

    Buffer behavior
    ---------------

    This will store up to `max_entries` instances of `TraceEntry` when enabled.
    Python trace collection defaults to `sys.maxsize`, meaning long-running
    or indefinitely running jobs should set a reasonable limit to avoid excessive
    memory use. Expect each entry to be several KB.

    Longer running workflows or those with smaller `max_entries` values will only
    store the last accumulated `max_entries` entries, meaning new entries overwrite
    older entries.

    C++ implementation for reference to ring buffer implementation:

    .. code-block:: cpp

        if (record_history) {
          if (alloc_trace->size() < alloc_trace_max_entries_) {
            alloc_trace->emplace_back(te);
          } else {
            (*alloc_trace)[alloc_trace_next++] = te;
            if (alloc_trace_next == alloc_trace_max_entries_) {
              alloc_trace_next = 0;
            }
          }
        }

    Latency impact
    --------------

    The Python trace collection is fast (2us per trace), so you may consider
    enabling this on production jobs if you anticipate ever having to debug
    memory issues.

    C++ trace collection is also fast (~50ns/frame), which for many typical programs
    works out to ~2us per trace, but can vary depending on stack depth.

    Args:
        enabled (Literal[None, "state", "all"], optional):
            `None`, disable recording memory history.
            `"state"`, keep information for currently allocated memory.
            `"all"`, additionally keep a history of all alloc/free calls.
            Defaults to "all".
        context (Literal[None, "state", "alloc", "all"], optional):
            `None`, Do not record any tracebacks.
            `"state"`, Record tracebacks for currently allocated memory.
            `"alloc"`, additionally keep tracebacks for alloc calls.
            `"all"`, additionally keep tracebacks for free calls.
            Defaults to "all".
        stacks (Literal["python", "all"], optional):
            `"python"`, include Python, TorchScript, and inductor frames in tracebacks
            `"all"`, additionally include C++ frames
            Defaults to "all".
        max_entries (int, optional): Keep a maximum of `max_entries`
            alloc/free events in the recorded history recorded.
        clear_history (bool, optional): Clear history when enabling, defaults to False.
        skip_actions (list[str], optional): List of action types to skip when recording
            memory history. This can be used to reduce memory overhead by excluding
            certain types of events from being recorded. Valid action types are:

            - `"alloc"`: Memory allocation events
            - `"free_requested"`: Free requests (memory marked for freeing)
            - `"free_completed"`: Completed free operations (memory actually freed)
            - `"segment_alloc"`: Segment allocation from cudaMalloc
            - `"segment_free"`: Segment freed back to CUDA via cudaFree
            - `"oom"`: Out-of-memory exceptions
            - `"snapshot"`: Memory snapshot generation events

            For example, to skip recording free_requested events:
            `skip_actions=["free_requested"]`

            Defaults to None (record all actions).
        record_pinned_host_memory (bool, optional): If True, also record memory history for
            the CPU pinned memory (host) allocator. Host allocator traces will
            appear in the ``host_segments`` and ``host_traces`` keys of the
            snapshot returned by :func:`_snapshot`. Defaults to False.
        record_cuda (bool, optional): If True, record memory history for the
            CUDA device allocator. Set to False (together with
            ``record_pinned_host_memory=True``) to record only host pinned memory.
            Defaults to True.

    """
    if isinstance(enabled, bool):
        return _record_memory_history_legacy(enabled, *args, **kwargs)
    else:
        return _record_memory_history_impl(enabled, *args, **kwargs)


def _record_memory_history_impl(
    enabled: str | None = "all",
    context: str | None = "all",
    stacks: str = "all",
    max_entries: int = sys.maxsize,
    device: "Device" = None,
    clear_history: bool = False,
    compile_context: bool = False,
    global_record_annotations: bool = False,
    skip_actions: list[str] | None = None,
    record_pinned_host_memory: bool = False,
    record_cuda: bool = True,
):
    _C._cuda_record_memory_history(  # type: ignore[call-arg]
        enabled,
        context,
        stacks,
        max_entries,
        clear_history,
        compile_context,
        global_record_annotations,
        # pyrefly: ignore [bad-argument-count]
        skip_actions if skip_actions is not None else [],
        record_pinned_host_memory,
        record_cuda,
    )


_record_memory_history.__signature__ = signature(_record_memory_history_impl)  # type: ignore[attr-defined]


def _allocation_traceback(data_ptr: int) -> list[dict[str, Any]] | None:
    r"""Return the allocation traceback for a currently-allocated CUDA pointer,
    or ``None`` if the pointer is not found or recording was not enabled.

    ``data_ptr`` must be the base address of a recorded allocation, e.g. the
    result of ``tensor.untyped_storage().data_ptr()``. Passing the result of
    ``tensor.data_ptr()`` for a view with a nonzero ``storage_offset`` may
    return ``None`` even if the underlying allocation is still live.

    Requires :func:`_record_memory_history` to have been called with
    ``context != None`` beforehand.
    """
    return torch._C._cuda_allocationTraceback(data_ptr)


def _snapshot(device: "Device" = None, augment_with_fx_traces=False):
    """Save a snapshot of CUDA memory state at the time it was called.

    The state is represented as a dictionary with the following structure.

    .. code-block:: python

        class Snapshot(TypedDict):
            segments: List[Segment]
            device_traces: List[List[TraceEntry]]


        class Segment(TypedDict):
            # Segments are memory returned from a cudaMalloc call.
            # The size of reserved memory is the sum of all Segments.
            # Segments are cached and reused for future allocations.
            # If the reuse is smaller than the segment, the segment
            # is split into more than one Block.
            # empty_cache() frees Segments that are entirely inactive.
            address: int
            total_size: int  #  cudaMalloc'd size of segment
            stream: int
            segment_type: Literal["small", "large"]  # 'large' (>1MB)
            segment_pool_id: Tuple[
                int, int
            ]  # id of the memory pool owning this segment
            allocated_size: int  # size of memory in use
            active_size: int  # size of memory in use or in active_awaiting_free state
            blocks: List[Block]


        class Block(TypedDict):
            # A piece of memory returned from the allocator, or
            # current cached but inactive.
            size: int
            requested_size: int  # size requested during malloc, may be smaller than
            # size due to rounding
            address: int
            state: Literal[
                "active_allocated",  # used by a tensor
                "active_awaiting_free",  # waiting for another stream to finish using
                # this, then it will become free
                "inactive",
            ]  # free for reuse
            frames: List[Frame]  # stack trace from where the allocation occurred


        class Frame(TypedDict):
            filename: str
            line: int
            name: str
            # Optional FX debug fields (present when augment_with_fx_traces=True
            # and the frame corresponds to FX-generated code)
            fx_node_op: str  # FX node operation type (e.g., 'call_function', 'output')
            fx_node_name: str  # FX node name (e.g., 'linear', 'relu_1')
            fx_original_trace: str  # Original model source code stack trace


        class TraceEntry(TypedDict):
            # When `torch.cuda.memory._record_memory_history()` is enabled,
            # the snapshot will contain TraceEntry objects that record each
            # action the allocator took.
            action: Literal[
                "alloc"  # memory allocated
                "free_requested",  # the allocated received a call to free memory
                "free_completed",  # the memory that was requested to be freed is now
                # able to be used in future allocation calls
                "segment_alloc",  # the caching allocator ask cudaMalloc for more memory
                # and added it as a segment in its cache
                "segment_free",  # the caching allocator called cudaFree to return memory
                # to cuda possibly trying free up memory to
                # allocate more segments or because empty_caches was called
                "oom",  # the allocator threw an OOM exception. 'size' is
                # the requested number of bytes that did not succeed
                "snapshot",  # the allocator generated a memory snapshot
                # useful to correlate a previously taken
                # snapshot with this trace
                "annotate",  # metadata was attached to a live allocation
                # via _annotate_tensor. 'addr' is the allocation's base
                # address and 'user_metadata' holds the annotation
            ]
            addr: int  # not present for OOM
            frames: List[Frame]
            size: int
            stream: int
            user_metadata: str  # the calling thread's metadata at the time of
            # the event, as set via _set_memory_metadata (dicts appear as
            # their JSON serialization)
            internal_metadata: str  # only present when allocator internals
            # tagged the event (e.g. "mallocWithAddress" on the synthetic
            # prefix-block malloc/free pair)
            device_free: int  # only present for OOM, the amount of
            # memory cuda still reports to be free
            pool_id: Tuple[int, int]  # id of the memory pool for this entry

    Args:
        device: Device to capture snapshot for. If None, captures for current device.
        augment_with_fx_traces: If True, augment stack trace frames with FX debug information
                                that maps generated FX code back to original model source code.
                                This adds fx_node_op, fx_node_name, fx_original_trace, and
                                fx_node_info fields to Frame objects. Default: False.

    Returns:
        The Snapshot dictionary object
    """
    s = _C._cuda_memorySnapshot(None)
    if augment_with_fx_traces:
        s = _augment_memory_snapshot_stack_traces(s)  # type: ignore[assignment, arg-type]
    return s


def _dump_snapshot(filename="dump_snapshot.pickle", augment_with_fx_traces=False):
    """
    Save a pickled version of the `torch.memory._snapshot()` dictionary to a file.

    This file can be opened by the interactive snapshot viewer at pytorch.org/memory_viz

    Snapshot file sizes scale with `max_entries` and stack trace depth per entry,
    with several KB per entry. These can easily be in the GB range for longer running
    workflows with large `max_entries`.

    Args:
        filename (str, optional): Name of the file to create. Defaults to "dump_snapshot.pickle".
        augment_with_fx_traces (bool, optional): If True, augment the snapshot with FX debug information
                                                  before dumping. This maps generated FX code stack traces
                                                  back to original model source code. Defaults to False.
    """
    s = _snapshot(augment_with_fx_traces=augment_with_fx_traces)

    with open(filename, "wb") as f:
        pickle.dump(s, f)


def _memory_metadata_supported() -> bool:
    """
    Return whether the active CUDA allocator backend records memory metadata.

    Only the native caching allocator supports :func:`_set_memory_metadata`.
    With other backends (e.g. ``cudaMallocAsync`` or a pluggable allocator),
    :func:`_set_memory_metadata` is a no-op and :func:`_get_memory_metadata`
    always returns the empty string. Callers doing best-effort labeling can
    check this before setting metadata to avoid the one-time warning emitted on
    unsupported backends.
    """
    # pyrefly: ignore [missing-attribute]
    return torch._C._cuda_memoryMetadataSupported()


def _set_memory_metadata(metadata: str | dict[str, Any]):
    """
    Set custom metadata to be recorded on memory history trace entries.

    While memory history recording is enabled (see :func:`_record_memory_history`),
    every allocator trace event generated by the calling thread carries the
    current metadata string; it appears as the ``user_metadata`` key of trace
    entries in the snapshot returned by :func:`_snapshot` and is displayed by
    the pytorch.org/memory_viz visualizer. If memory history recording is not
    enabled, this setting has no observable effect. The metadata does not
    appear in the snapshot's segments/blocks view, in :func:`memory_stats`, or
    on pinned host-memory allocations.

    The metadata is thread-local: allocations made by other threads (including
    autograd's backward threads) are not affected. It applies to allocations
    on all devices used by the calling thread.

    This is only supported by the native caching allocator; with other
    backends (e.g. ``cudaMallocAsync`` or a pluggable allocator) it is
    silently ignored.

    A dict is accepted as a convenience and is serialized to a compact JSON
    string; trace entries always carry the string form (the allocator stores a
    single string, which is what :func:`_snapshot` and the visualizer show).
    Consequently :func:`_get_memory_metadata` returns the JSON string, not the
    original dict, and serialization errors (e.g. non-JSON-serializable
    values) raise at call time.

    Args:
        metadata (str or dict): Custom metadata to record on trace entries.
                               Pass an empty string to clear the metadata.
    """
    if isinstance(metadata, dict):
        metadata = json.dumps(metadata, separators=(",", ":"))
    # pyrefly: ignore [missing-attribute]
    torch._C._cuda_setMemoryMetadata(metadata)


def _get_memory_metadata() -> str:
    """
    Get the calling thread's current memory history metadata.

    See :func:`_set_memory_metadata`. Note that with allocator backends that
    do not support metadata this always returns the empty string, which is
    indistinguishable from no metadata being set. Metadata set as a dict is
    returned as its JSON serialization; passing the returned string back to
    :func:`_set_memory_metadata` restores the same metadata, which makes
    save/set/restore patterns work without special-casing.

    Returns:
        str: The current metadata string, or empty string if no metadata is set.
    """
    # pyrefly: ignore [missing-attribute]
    return torch._C._cuda_getMemoryMetadata()


def _annotate_tensor(tensor: torch.Tensor, metadata: str):
    """
    Attach metadata to the allocation backing ``tensor``, post facto.

    Unlike :func:`_set_memory_metadata`, which stamps metadata onto trace
    events as they are generated, this records a dedicated ``annotate`` trace
    event for an allocation that already exists. This is useful when the
    information only becomes available after the allocation happened, e.g.
    noting that a tensor was packed into the autograd graph. Metadata recorded
    at allocation time is not modified; annotations accumulate as separate
    trace entries keyed to the allocation's address, each carrying the
    annotation string as its ``user_metadata`` and a stack trace of the
    annotation site (subject to the ``context`` setting of
    :func:`_record_memory_history`). The pytorch.org/memory_viz visualizer
    shows annotations alongside the allocation's own metadata.

    The annotation is keyed to the base address of the tensor's untyped
    storage, so it works for views and tensors with a nonzero
    ``storage_offset``.

    If memory history recording is not enabled (see
    :func:`_record_memory_history`), this has no observable effect. It is only
    supported by the native caching allocator; with other backends (e.g.
    ``cudaMallocAsync`` or a pluggable allocator) it is silently ignored.

    Args:
        tensor (torch.Tensor): CUDA tensor whose backing allocation to
                               annotate.
        metadata (str): Annotation string to record.
    """
    if not tensor.is_cuda:
        raise ValueError(f"expected a CUDA tensor, got device {tensor.device}")
    # pyrefly: ignore [missing-attribute]
    torch._C._cuda_annotateMemory(tensor.untyped_storage().data_ptr(), metadata)


def _save_segment_usage(filename="output.svg", snapshot=None):
    if snapshot is None:
        snapshot = _snapshot()
    with open(filename, "w") as f:
        f.write(_segments(snapshot))


def _save_memory_usage(filename="output.svg", snapshot=None):
    if snapshot is None:
        snapshot = _snapshot()
    with open(filename, "w") as f:
        f.write(_memory(snapshot))


@deprecated(
    "torch.cuda._set_allocator_settings is deprecated. Use torch._C._accelerator_setAllocatorSettings instead.",
    category=FutureWarning,
)
def _set_allocator_settings(env: str):
    # pyrefly: ignore [missing-attribute]
    return torch._C._accelerator_setAllocatorSettings(env)


def get_allocator_backend() -> str:
    r"""Return a string describing the active allocator backend as set by
    ``PYTORCH_ALLOC_CONF``. Currently available backends are
    ``native`` (PyTorch's native caching allocator) and `cudaMallocAsync``
    (CUDA's built-in asynchronous allocator).

    .. note::
        See :ref:`cuda-memory-management` for details on choosing the allocator backend.
    """
    return torch._C._cuda_getAllocatorBackend()


def _make_locality_allocation_prop(
    driver: Any, device_id: int, locality_domain_id: int
) -> Any:
    prop = driver.CUmemAllocationProp()
    prop.type = driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = (
        driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
    )
    prop.location.localized.deviceId = device_id
    prop.location.localized.localityDomainId = locality_domain_id
    return prop


def _make_device_access_desc(driver: Any, device_id: int) -> Any:
    desc = driver.CUmemAccessDesc()
    desc.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    desc.location.id = device_id
    desc.flags = driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    return desc


class _LocalizedSegmentAllocator:
    """Allocates and frees the localized segments a ``LocalizedAllocator`` pool requests.

    This object and its native allocator reference each other, so both live for the
    process. It must not reference a ``LocalizedAllocator``, which would then too.
    """

    def __init__(self, locality_domain_id: int, device_id: int) -> None:
        self.device_id = device_id
        if not is_localization_supported(self.device_id):
            raise RuntimeError(
                "Green Context localization must be supported on this device "
                "for localized allocation"
            )
        num_domains = get_num_locality_domains(self.device_id)
        if locality_domain_id < 0 or locality_domain_id >= num_domains:
            raise ValueError(
                "Invalid locality_domain_id: "
                f"{locality_domain_id} (device has {num_domains})"
            )
        self.locality_domain_id = locality_domain_id
        self._records: dict[int, tuple[int, Any]] = {}
        self._is_finalizing = sys.is_finalizing
        self._driver = _drv
        self._check_result = _check_cuda_bindings
        self._make_allocation_prop = _make_locality_allocation_prop
        self._make_access_desc = _make_device_access_desc
        self._log_error = logging.getLogger(__name__).error
        self._context = self._check_result(
            # pyrefly: ignore [missing-attribute]
            self._driver.cuDevicePrimaryCtxRetain(device_id)
        )
        # Pools share this native allocator and never drop its last reference: the
        # caching allocator destroys pools under its mutex, and destroying the
        # callbacks takes the GIL, which a thread waiting for the mutex can hold.
        self.cuda_allocator = torch._C._cuda_createPythonAllocator(
            self._alloc_callback, self._free_callback
        )

    def _alloc_callback(self, size: int, device: int, stream: int | None) -> int:
        if self._is_finalizing():
            return 0
        return self.allocate(size, device, stream)

    def _free_callback(
        self, ptr: int | None, size: int, device: int, stream: int | None
    ) -> None:
        try:
            self.free(ptr or 0, stream)
        except BaseException as error:
            self._report_errors([("free", error)])

    def _report_errors(self, errors: list[tuple[str, BaseException]]) -> None:
        try:
            if self._is_finalizing():
                return
            for operation, error in errors:
                # Interrupts and other control-flow exceptions are not CUDA errors.
                if isinstance(error, Exception):
                    self._log_error(
                        "Localized CUDA %s failed",
                        operation,
                        exc_info=(type(error), error, error.__traceback__),
                    )
        except BaseException:
            # No exception, including one from logging, may cross the C callback.
            pass

    def _try_cleanup(
        self,
        operation: Callable[..., Any],
        errors: list[tuple[str, BaseException]],
        *args: Any,
    ) -> bool:
        try:
            self._check_result(operation(*args))
            return True
        except BaseException as error:
            errors.append((operation.__name__, error))
            return False

    def allocate(self, size: int, device_id: int, stream: int | None) -> int:
        if size == 0:
            return 0
        if device_id != self.device_id:
            raise RuntimeError(
                f"Device mismatch. Allocator device: {device_id}, "
                f"locality device: {self.device_id}"
            )

        drv = self._driver
        check = self._check_result
        prop = self._make_allocation_prop(drv, device_id, self.locality_domain_id)
        granularity = check(
            # pyrefly: ignore [missing-attribute]
            drv.cuMemGetAllocationGranularity(
                prop,
                # pyrefly: ignore [missing-attribute]
                drv.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        )
        padded_size = ((size + granularity - 1) // granularity) * granularity
        handle = None
        ptr = 0
        mapped = False
        try:
            # pyrefly: ignore [missing-attribute]
            err, created = drv.cuMemCreate(padded_size, prop, 0)
            # As in the caching allocator, only out-of-memory is a failed allocation
            # (it frees cached blocks and retries); other CUDA errors raise.
            # pyrefly: ignore [missing-attribute]
            if err == drv.CUresult.CUDA_ERROR_OUT_OF_MEMORY:
                return 0
            check((err,))
            handle = created
            ptr = int(
                check(
                    # pyrefly: ignore [missing-attribute]
                    drv.cuMemAddressReserve(padded_size, granularity, 0, 0)
                )
            )
            # pyrefly: ignore [missing-attribute]
            check(drv.cuMemMap(ptr, padded_size, 0, handle, 0))
            mapped = True
            desc = self._make_access_desc(drv, device_id)
            # pyrefly: ignore [missing-attribute]
            check(drv.cuMemSetAccess(ptr, padded_size, [desc], 1))
            self._records[ptr] = (padded_size, handle)
            return ptr
        except BaseException:
            errors: list[tuple[str, BaseException]] = []
            unmapped = True
            if mapped:
                # pyrefly: ignore [missing-attribute]
                unmapped = self._try_cleanup(drv.cuMemUnmap, errors, ptr, padded_size)
            if ptr and unmapped:
                # pyrefly: ignore [missing-attribute]
                self._try_cleanup(drv.cuMemAddressFree, errors, ptr, padded_size)
            if handle is not None:
                # pyrefly: ignore [missing-attribute]
                self._try_cleanup(drv.cuMemRelease, errors, handle)
            self._report_errors(errors)
            raise

    def free(self, ptr: int, stream: int | None) -> None:
        errors: list[tuple[str, BaseException]] = []
        try:
            # Native allocator bookkeeping is already gone; this cannot be retried.
            record = self._records.pop(ptr, None)
            if record is None or self._is_finalizing():
                # Avoid cleared module globals at shutdown; the driver reclaims memory.
                return
            padded_size, handle = record
            drv = self._driver
            # pyrefly: ignore [missing-attribute]
            if not self._try_cleanup(drv.cuCtxPushCurrent, errors, self._context):
                return
            try:
                # Unlike cudaFree, unmapping does not wait for queued stream work.
                # If waiting fails, leak rather than free memory still in use.
                # pyrefly: ignore [missing-attribute]
                if not self._try_cleanup(drv.cuStreamSynchronize, errors, stream or 0):
                    return
                # pyrefly: ignore [missing-attribute]
                if self._try_cleanup(drv.cuMemUnmap, errors, ptr, padded_size):
                    # pyrefly: ignore [missing-attribute]
                    self._try_cleanup(drv.cuMemAddressFree, errors, ptr, padded_size)
                # Releasing the handle is safe even if a mapping remains.
                # pyrefly: ignore [missing-attribute]
                self._try_cleanup(drv.cuMemRelease, errors, handle)
            finally:
                # pyrefly: ignore [missing-attribute]
                self._try_cleanup(drv.cuCtxPopCurrent, errors)
        except BaseException as error:
            errors.append(("free", error))
        finally:
            self._report_errors(errors)


class _CUDAAllocator:
    r"""Wrapper over internal CUDA memory allocators."""

    def __init__(self, allocator: torch._C._cuda_CUDAAllocator):
        self._allocator = allocator

    def allocator(self):
        return self._allocator


# VA per device; physical pages are mapped as the arena grows.
_LOCALITY_ARENA_BYTES = 64 << 30
_LOCALITY_PAGE_BYTES = 2 << 20  # one locality-domain page
# Block alignment: a side-0 page followed by a side-1 page.
_LOCALITY_BLOCK_BYTES = 4 << 20


class LocalityInterleavedAllocator:
    r"""Allocator for GPUs with two memory sides (locality domains).

    Allocations come from one arena per device whose 2 MiB page at ``addr`` is
    backed by locality domain ``(addr >> 21) & 1``, so
    ``side(addr) = (addr >> 21) & 1``; segments start 4 MiB aligned and the pool may split
    them as usual (the side-aware schedule handles tensors that start anywhere). Large contiguous
    elementwise kernels whose operands all come from the arena use a side-aware
    schedule (toggle with ``torch._C._cuda_set_side_aware``), with
    bitwise-identical results. Requires CUDA driver and cuda.bindings 13.4+.

    Constructing it again for the same device returns the same allocator: the
    arena's pages are never unmapped and its range stays registered.

    Args:
        device (torch.device or int, optional): Owning CUDA device. Defaults to
            the current device.

    Example::

        >>> pool = LocalityInterleavedAllocator().pool()
        >>> with torch.cuda.use_mem_pool(pool):
        ...     x = torch.randn(1 << 28, device="cuda")

    .. warning::
        Prototype: blocks are rounded up to 4 MiB, pages are never unmapped,
        and IPC and peer access are not supported.
    """

    _instances: dict[int, Self] = {}
    _instances_lock = threading.Lock()

    def __new__(cls, device: "Device" = None) -> Self:
        _lazy_init()
        device_id = _get_device_index(device, optional=True)
        with cls._instances_lock:
            self = cls._instances.get(device_id)
            if self is None:
                self = super().__new__(cls)
                self._setup(device_id)
                cls._instances[device_id] = self
        return self

    def _setup(self, device: int) -> None:
        domains = get_num_locality_domains(device)
        if domains != 2:
            raise RuntimeError(
                "LocalityInterleavedAllocator needs a device with 2 locality domains "
                f"and CUDA driver and cuda.bindings 13.4+; device {device} reports {domains}"
            )
        self.device = device
        self._props = [
            _make_locality_allocation_prop(_drv, device, domain) for domain in range(2)
        ]
        granularity = _check_cuda_bindings(
            # pyrefly: ignore [missing-attribute]
            _drv.cuMemGetAllocationGranularity(
                self._props[0],
                # pyrefly: ignore [missing-attribute]
                _drv.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        )
        if _LOCALITY_PAGE_BYTES % granularity != 0:
            raise RuntimeError(
                f"locality-domain allocation granularity {granularity} does not divide 2 MiB"
            )
        self._access = _make_device_access_desc(_drv, device)
        self._lock = threading.Lock()
        self._base = 0
        self._top = 0  # bytes handed out by the bump pointer; pages below are mapped
        self._free: list[tuple[int, int]] = []  # sorted (size, base)

    def pool(self, *, use_on_oom: bool = False, no_split: bool = False) -> "MemPool":
        r"""Returns a new :class:`MemPool` backed by this allocator.

        ``use_on_oom`` and ``no_split`` are passed to
        :meth:`MemPool.from_py_allocator`.
        """
        return MemPool.from_py_allocator(
            self.alloc, self.free, use_on_oom=use_on_oom, no_split=no_split
        )

    def _map_pages(self, begin: int, end: int) -> Any:
        """Maps offsets [begin, end), page P on domain P & 1; on failure unmaps them and returns the error."""
        drv = _drv
        # pyrefly: ignore [missing-attribute]
        ok = drv.CUresult.CUDA_SUCCESS
        offset = begin
        err = ok
        while offset < end:
            addr = self._base + offset
            # pyrefly: ignore [missing-attribute]
            err, handle = drv.cuMemCreate(
                _LOCALITY_PAGE_BYTES, self._props[(addr >> 21) & 1], 0
            )
            if err != ok:
                break
            # pyrefly: ignore [missing-attribute]
            (err,) = drv.cuMemMap(addr, _LOCALITY_PAGE_BYTES, 0, handle, 0)
            # The mapping, if any, keeps the memory alive.
            # pyrefly: ignore [missing-attribute]
            _check_cuda_bindings(drv.cuMemRelease(handle))
            if err != ok:
                break
            offset += _LOCALITY_PAGE_BYTES
        if err == ok:
            # pyrefly: ignore [missing-attribute]
            (err,) = drv.cuMemSetAccess(
                self._base + begin, end - begin, [self._access], 1
            )
        if err != ok and offset > begin:
            # pyrefly: ignore [missing-attribute]
            _check_cuda_bindings(drv.cuMemUnmap(self._base + begin, offset - begin))
        return err

    def _reserve(self) -> None:
        # The first 4 MiB (one page per side) are mapped here and never handed
        # out: the side-aware schedule uses them to probe which side each SM is on.
        base = int(
            _check_cuda_bindings(
                # pyrefly: ignore [missing-attribute]
                _drv.cuMemAddressReserve(
                    _LOCALITY_ARENA_BYTES, _LOCALITY_BLOCK_BYTES, 0, 0
                )
            )
        )
        self._base = base
        err = self._map_pages(0, _LOCALITY_BLOCK_BYTES)
        # pyrefly: ignore [missing-attribute]
        if err != _drv.CUresult.CUDA_SUCCESS:
            self._base = 0
            # pyrefly: ignore [missing-attribute]
            _check_cuda_bindings(_drv.cuMemAddressFree(base, _LOCALITY_ARENA_BYTES))
            _check_cuda_bindings((err,))
        self._top = _LOCALITY_BLOCK_BYTES
        torch._C._cuda_side_aware_register_range(
            self.device, base, _LOCALITY_ARENA_BYTES
        )

    def alloc(self, size: int, device: int, stream: int) -> int | None:
        r"""``alloc_fn`` for :meth:`MemPool.from_py_allocator`."""
        if device != self.device:
            raise RuntimeError(
                f"LocalityInterleavedAllocator for device {self.device} called for device {device}"
            )
        nbytes = -(-size // _LOCALITY_BLOCK_BYTES) * _LOCALITY_BLOCK_BYTES
        with self._lock:
            i = bisect.bisect_left(self._free, (nbytes, 0))
            # Best fit, no coalescing; the 4 MiB-aligned remainder stays free.
            if i < len(self._free):
                free_bytes, block = self._free.pop(i)
                if free_bytes > nbytes:
                    bisect.insort(self._free, (free_bytes - nbytes, block + nbytes))
                return block
            with torch.cuda.device(device):
                if self._base == 0:
                    self._reserve()
                if nbytes > _LOCALITY_ARENA_BYTES - self._top:
                    return None
                err = self._map_pages(self._top, self._top + nbytes)
            # pyrefly: ignore [missing-attribute]
            if err == _drv.CUresult.CUDA_ERROR_OUT_OF_MEMORY:
                return None
            _check_cuda_bindings((err,))
            block = self._base + self._top
            self._top += nbytes
            return block

    def free(self, ptr: int, size: int, device: int, stream: int) -> None:
        r"""``free_fn`` for :meth:`MemPool.from_py_allocator`."""
        # The block stays mapped, so queued work on its stream cannot fault, but
        # the next owner may use it on another stream: wait for this one first,
        # as cudaFree would. Freeing a segment is rare (empty_cache, pool teardown).
        with torch.cuda.device(device):
            # pyrefly: ignore [missing-attribute]
            _check_cuda_bindings(_drv.cuStreamSynchronize(stream))
        nbytes = -(-size // _LOCALITY_BLOCK_BYTES) * _LOCALITY_BLOCK_BYTES
        with self._lock:
            bisect.insort(self._free, (nbytes, ptr))


class CUDAPluggableAllocator(_CUDAAllocator):
    r"""CUDA memory allocator loaded from a so file."""

    def __init__(self, path_to_so_file: str, alloc_fn_name: str, free_fn_name: str):
        r"""Memory allocators are compiled in .so files and loaded dynamically using ctypes.

        To change the active allocator use the :func:`torch.memory.cuda.change_current_allocator` function.

        Args:
            path_to_so_file(str): Path in the filesystem to the `.so` file containing
                the allocator functions
            alloc_fn_name(str): Name of the function to perform the memory allocation
                in the so file. The signature must be:
                void* alloc_fn_name(ssize_t size, int device, cudaStream_t stream);
            free_fn_name(str): Name of the function to perform the memory release
                in the so file. The signature must be:
                void free_fn_name(void* ptr, size_t size, cudaStream_t stream);

        .. warning::
            This is currently supported only in unix OSs

        .. note::
            See :ref:`cuda-memory-management` for details on creating and using a custom allocator
        """
        allocator = ctypes.CDLL(path_to_so_file)
        alloc_fn = ctypes.cast(getattr(allocator, alloc_fn_name), ctypes.c_void_p).value
        free_fn = ctypes.cast(getattr(allocator, free_fn_name), ctypes.c_void_p).value
        if alloc_fn is None:
            raise AssertionError(f"alloc_fn '{alloc_fn_name}' is None")
        if free_fn is None:
            raise AssertionError(f"free_fn '{free_fn_name}' is None")
        self._allocator = torch._C._cuda_customAllocator(alloc_fn, free_fn)


def change_current_allocator(allocator: _CUDAAllocator) -> None:
    r"""Change the currently used memory allocator to be the one provided.

    If the current allocator has already been used/initialized, this function will error.


    Args:
        allocator (torch.cuda.memory._CUDAAllocator): allocator to be set as the active one.
    .. note::
        See :ref:`cuda-memory-management` for details on creating and using a custom allocator
    """
    torch._C._cuda_changeCurrentAllocator(allocator.allocator())


def _get_current_allocator() -> _CUDAAllocator:
    r"""Return the allocator being currently used.

    .. note::
        See :ref:`cuda-memory-management` for details on creating and using a custom allocator
    """
    return _CUDAAllocator(torch._C._cuda_getAllocator())


class MemPool(_MemPool):
    r"""MemPool represents a pool of memory in a caching allocator. Currently,
    it's just the ID of the pool object maintained in the CUDACachingAllocator.

    The pool belongs to the device that is current when the pool is created. A
    pool with an :attr:`allocator` can route allocations only on that device,
    given by :attr:`allocator_device`.

    Args:
        allocator(torch._C._cuda_CUDAAllocator, optional): a
            torch._C._cuda_CUDAAllocator object that can be used to
            define how memory gets allocated in the pool. If :attr:`allocator`
            is ``None`` (default), memory allocation follows the default/
            current configuration of the CUDACachingAllocator.
        use_on_oom(bool): a bool that indicates if this pool can be used
            as a last resort if a memory allocation outside of the pool fails due
            to Out Of Memory. This is False by default.
        no_split(bool): a bool that indicates if this pool should not split a segment.
            This is False by default.
    """

    def __init__(
        self,
        allocator: _cuda_CUDAAllocator | None = None,
        use_on_oom: bool = False,
        no_split: bool = False,
    ):
        # pyrefly: ignore [bad-argument-count]
        super().__init__(allocator, True, use_on_oom, no_split)

    @classmethod
    def from_py_allocator(
        cls,
        alloc_fn: Callable[[int, int, int], int | None],
        free_fn: Callable[[int, int, int, int], None],
        *,
        use_on_oom: bool = False,
        no_split: bool = False,
    ) -> "MemPool":
        r"""Create a MemPool backed by Python allocation callbacks.

        ``alloc_fn(size, device, stream)`` allocates a backing segment and
        returns its device address as an integer. Return ``None`` or zero if the
        allocation cannot be satisfied. ``free_fn(ptr, size, device, stream)``
        releases a segment, where ``size`` is the backing segment's size and
        ``stream`` is the raw address of its allocation stream. The callbacks
        are responsible for establishing any required CUDA device or stream
        context.

        Args:
            alloc_fn: Callable that allocates a segment and receives its size,
                device, and allocation stream.
            free_fn: Callable that frees a segment and receives its device
                address, backing segment size, device, and allocation stream.
            use_on_oom: Whether allocations outside this pool may borrow its
                cached blocks as a last resort. Defaults to ``False``.
            no_split: Whether the caching allocator should avoid splitting this
                pool's segments. Defaults to ``False``.

        See :ref:`cuda-memory-python-allocators` for callback requirements and
        examples.
        """
        allocator = torch._C._cuda_createPythonAllocator(alloc_fn, free_fn)
        return cls(allocator, use_on_oom=use_on_oom, no_split=no_split)

    @property
    def id(self) -> tuple[int, int]:
        r"""Returns the ID of this pool as a tuple of two ints."""
        return super().id

    @property
    def allocator_device(self) -> int | None:
        r"""Returns the device of the custom allocator of this pool, or ``None``
        if the pool has no custom allocator."""
        return super().allocator_device

    def use_count(self) -> int:  # pylint: disable=useless-parent-delegation
        r"""Returns the reference count of this pool."""
        return super().use_count()

    def snapshot(self, include_traces=True):
        r"""Return a snapshot of the CUDA memory allocator pool state across all
        devices.

        Interpreting the output of this function requires familiarity with the
        memory allocator internals.

        Args:
            include_traces: Whether to include trace entries in the snapshot.
                If True (default), all trace entries are included.
                If False, no trace entries are included (lightweight/fast snapshot).

        .. note::
            See :ref:`cuda-memory-management` for more details about GPU memory
            management.
        """
        snapshot = torch.cuda.memory_snapshot(self.id, include_traces=include_traces)
        return snapshot


# Reuse one segment allocator per device/domain.
_LOCALITY_ALLOCATORS: dict[tuple[int, int], _LocalizedSegmentAllocator] = {}


class LocalizedAllocator(_CUDAAllocator):
    r"""Allocate physical CUDA memory on one locality domain.

    Use ``MemPool(allocator=allocator.allocator())`` to cache and suballocate
    this memory. Requires CUDA driver and cuda.bindings 13.4+ and a multi-domain
    GPU. Construction initializes CUDA to validate the actual device topology.
    Kernel execution is not localized by this allocator.

    Args:
        locality_domain_id (int): Locality domain to allocate from, excluding bool.
        device (torch.device or int, optional): Owning CUDA device.
            Defaults to the current device.

    .. note::
        Use this allocator only on its owning device; access from other devices
        is not supported. Callback owners are retained for the process lifetime,
        so tensors may outlive the Python allocator and pool objects.
        One owner and primary-context reference per device/domain are deliberately
        retained, including during interpreter shutdown.
        Releasing physical memory waits for its allocation stream.
        Running out of device memory fails the allocation, so the caching
        allocator can free cached memory and retry; other CUDA errors raise.
        Freeing is best-effort: failures are logged, not raised. Memory that
        cannot safely be unmapped is left for the driver to reclaim at exit.
    """

    def __init__(self, locality_domain_id: int, *, device: "Device" = None) -> None:
        if isinstance(locality_domain_id, bool) or not isinstance(
            locality_domain_id, int
        ):
            raise ValueError("locality_domain_id must be an integer")
        # Initialize CUDA before resolving the device and checking its topology.
        _lazy_init()
        device_id = _get_device_index(device, optional=True)
        key = (device_id, locality_domain_id)
        if key not in _LOCALITY_ALLOCATORS:
            _LOCALITY_ALLOCATORS[key] = _LocalizedSegmentAllocator(
                locality_domain_id, device_id
            )
        self._localized_allocator = _LOCALITY_ALLOCATORS[key]
        super().__init__(self._localized_allocator.cuda_allocator)

    @property
    def locality_domain_id(self) -> int:
        r"""Return the locality domain ID associated with this allocator."""
        return self._localized_allocator.locality_domain_id

    @property
    def device_id(self) -> int:
        r"""Return the CUDA device index associated with this allocator."""
        return self._localized_allocator.device_id


class HostMemPool(_HostMemPool):
    r"""HostMemPool represents a pool of pinned (page-locked) host memory in the
    CUDA host caching allocator, with no device memory.

    Pinned allocations of a thread inside ``use_mem_pool(host_pool)`` come from
    this pool, and blocks freed by any thread return to it. The pool keeps its
    cached blocks apart from other pools; it does not choose where memory is
    placed, unless :meth:`from_py_allocator` created it. A typical use is one
    pool per NUMA node, entered by the loader threads bound to that node; see
    :ref:`cuda-pinned-host-memory-pools`.

    Creating a pool allocates no memory. A HostMemPool cannot be a CUDA graph's
    ``pool``, but a graph keeps the pool until it is reset if the pool's
    context is entered while the current stream is capturing into the graph.
    Deleting the pool frees its cached blocks, or, if a graph keeps the pool,
    the reset of the last such graph does; what remains is freed by a later
    :func:`torch.accelerator.empty_host_cache`.
    """

    def __init__(self) -> None:
        super().__init__()

    @classmethod
    def from_py_allocator(
        cls,
        alloc_fn: Callable[[int], int | None],
        free_fn: Callable[[int, int], None],
    ) -> "HostMemPool":
        r"""Create a HostMemPool whose blocks Python callbacks allocate and free.

        ``alloc_fn(size)`` allocates ``size`` bytes of pinned host memory, such
        as memory from ``cudaHostAlloc``, memory registered with
        ``cudaHostRegister``, or memory from a CUDA memory pool on a host NUMA
        node. It returns the address as an integer, or ``None`` or zero on
        failure. ``free_fn(ptr, size)`` frees the memory, possibly later and on
        another thread.

        Memory that is not pinned host memory is given back to ``free_fn``, and
        the allocation raises an error. The pool's blocks never come from the
        pinned reserve segment, and ``pinned_use_cuda_host_register`` does not
        apply to them. During a CUDA graph capture the callbacks run in relaxed
        capture mode.

        See :ref:`cuda-host-mem-pool-allocators` for an example.
        """
        pool = cls.__new__(cls)
        _HostMemPool.__init__(pool, alloc_fn, free_fn)
        return pool

    @property
    def id(self) -> tuple[int, int]:
        r"""Returns the ID of this pool as a tuple of two ints."""
        return super().id

    def use_count(self) -> int:  # pylint: disable=useless-parent-delegation
        r"""Returns the reference count of this pool: 1 for the pool object, plus
        one for each open ``use_mem_pool`` context and each graph that keeps it."""
        return super().use_count()


class _PinnedRoutes(threading.local):
    def __init__(self) -> None:
        # The open use_mem_pool contexts that route pinned memory on this
        # thread, innermost last.
        self.stack: list[use_mem_pool] = []


_pinned_routes = _PinnedRoutes()


def _check_mem_pool_device(pool: _MemPool, device: int) -> None:
    allocator_device = pool.allocator_device
    if allocator_device is not None and allocator_device != device:
        raise RuntimeError(
            f"This memory pool has a custom allocator on device {allocator_device} and "
            f"cannot route allocations on device {device}. Create the pool while "
            f"device {device} is the current device."
        )


class use_mem_pool(contextlib.ContextDecorator):
    r"""A context manager that routes allocations to a given pool.

    Args:
        pool (torch.cuda.MemPool or torch.cuda.HostMemPool): the pool that the
            current thread's allocations route to. A :class:`MemPool` takes
            device allocations; a :class:`HostMemPool` takes pinned host
            allocations, such as ``torch.empty(n, pin_memory=True)``.
        device (torch.device or int, optional): selected device. Uses MemPool on
            the current device, given by :func:`~torch.cuda.current_device`,
            if :attr:`device` is ``None`` (default). Must be ``None`` for a
            HostMemPool.
        no_grow (bool, optional): if ``True``, an allocation that finds no
            free block in the pool falls back to the enclosing allocation
            scope. Not supported during :class:`~torch.cuda.CUDAGraph` capture,
            for a HostMemPool, or for a pool with a custom allocator.
            Default: ``False``.

    .. note::
        This context manager makes only current thread's allocations route to
        the given pool. If a new thread is spawned inside the context manager
        (e.g. by calling backward) the allocations in that thread will not
        route to the given pool.

    .. note::
        When used during :class:`~torch.cuda.CUDAGraph` capture, the graph
        retains the pool until the graph is reset or destroyed. The newest of
        the capture and the context wins: allocations on the capturing stream
        go to the pool when the context is entered inside the capture, and to
        the graph's pool when the capture is begun inside the context.

    .. note::
        Contexts that route pinned memory must be exited in reverse order, on
        the thread that entered them; otherwise exiting raises an error and
        changes nothing.
    """

    def __init__(
        self,
        pool: "MemPool | HostMemPool",
        device: "Device" = None,
        *,
        no_grow: bool = False,
    ) -> None:
        if isinstance(pool, HostMemPool) and device is not None:
            raise ValueError("device does not apply to a HostMemPool")
        if no_grow:
            if isinstance(pool, HostMemPool):
                raise ValueError("no_grow does not apply to a HostMemPool")
            if pool.allocator_device is not None:
                raise ValueError(
                    "no_grow does not apply to a MemPool with a custom allocator"
                )
        self._args = (pool, device)
        self._no_grow = no_grow
        self._pool = pool
        # The device of each open entry, for a MemPool: the same context can be
        # re-entered on another device.
        self._device_indices: list[int] = []

    def _recreate_cm(self) -> "use_mem_pool":
        return type(self)(*self._args, no_grow=self._no_grow)

    def __enter__(self) -> None:
        if isinstance(self._pool, HostMemPool):
            _host_beginAllocateCurrentThreadToPool(self._pool.id)
            _pinned_routes.stack.append(self)
        else:
            # The current device on entry, not at construction, as it was when
            # use_mem_pool was a generator.
            device = self._args[1]
            if device is None:
                device = torch.cuda.current_device()
            device_index = _get_device_index(device)
            _check_mem_pool_device(self._pool, device_index)
            _cuda_beginAllocateCurrentThreadToPool(
                device_index, self._pool.id, no_grow=self._no_grow
            )
            self._device_indices.append(device_index)
        if torch.cuda.is_current_stream_capturing():
            try:
                graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
                graph._retain_pool(self._pool)
            except BaseException:
                self.__exit__()
                raise

    def __exit__(self, *args: object) -> None:
        if isinstance(self._pool, HostMemPool):
            # The native end checks the pool id only, so it cannot tell this
            # context from another one of the same pool on this thread.
            stack = _pinned_routes.stack
            if not stack or stack[-1] is not self:
                raise RuntimeError(
                    "use_mem_pool contexts that route pinned memory must be exited "
                    "in reverse order of entry, on the thread that entered them"
                )
            _host_endAllocateCurrentThreadToPool(self._pool.id)
            stack.pop()
        else:
            device_index = self._device_indices.pop()
            _cuda_endAllocateToPool(device_index, self._pool.id)
            _cuda_releasePool(device_index, self._pool.id)


def _make_uvm_pool():
    r"""Build a Python-callback MemPool backed by CUDA managed memory."""
    try:
        from cuda.bindings import runtime as _rt  # pyrefly: ignore[missing-import]
    except ImportError:
        raise ImportError(
            "torch.cuda._use_uvm() requires the 'cuda-python' package "
            "(cuda.bindings.runtime) for cudaMallocManaged, cudaMemAdvise, "
            "and cudaFree."
        ) from None

    _advise_uses_struct = hasattr(_rt, "cudaMemLocation")

    def _mem_advise(ptr, size, advice, device_id, _runtime=_rt):
        """Call cudaMemAdvise, handling struct-vs-int API difference.

        cuda-bindings 13.x requires a cudaMemLocation struct;
        cuda-bindings 12.x expects a plain int device ordinal.
        We try struct first and latch to int on TypeError.
        """
        nonlocal _advise_uses_struct
        if _advise_uses_struct:
            try:
                loc = _runtime.cudaMemLocation()
                loc.type = _runtime.cudaMemLocationType.cudaMemLocationTypeDevice
                loc.id = device_id
                return _runtime.cudaMemAdvise(ptr, size, advice, loc)
            except TypeError:
                _advise_uses_struct = False
        return _runtime.cudaMemAdvise(ptr, size, advice, device_id)

    _uvm_advise_supported_cache: dict[tuple[int, int], bool] = {}

    def _device_supports_uvm_advise(device_id, _runtime=_rt):
        cache_key = (device_id, id(_runtime))
        if cache_key in _uvm_advise_supported_cache:
            return _uvm_advise_supported_cache[cache_key]
        attr = getattr(
            _runtime.cudaDeviceAttr, "cudaDevAttrConcurrentManagedAccess", None
        )
        if attr is None:
            supported = False
        else:
            result = _runtime.cudaDeviceGetAttribute(attr, device_id)
            err = result if not isinstance(result, tuple) else result[0]
            if err != _runtime.cudaError_t.cudaSuccess:
                supported = False
            else:
                supported = bool(result[1])
        _uvm_advise_supported_cache[cache_key] = supported
        return supported

    def _uvm_alloc(size, device, _stream, _runtime=_rt):
        with torch.cuda.device(device):
            result = _runtime.cudaMallocManaged(size, _runtime.cudaMemAttachGlobal)
            if result[0] == _runtime.cudaError_t.cudaErrorMemoryAllocation:
                return 0
            ptr = int(
                _check_cuda_bindings(
                    result, msg=f"CUDA error in cudaMallocManaged({size})"
                )
            )
            try:
                if _device_supports_uvm_advise(device, _runtime):
                    _check_cuda_bindings(
                        _mem_advise(
                            ptr,
                            size,
                            _runtime.cudaMemoryAdvise.cudaMemAdviseSetPreferredLocation,
                            device,
                        ),
                        msg="CUDA error in cudaMemAdvise(SetPreferredLocation)",
                    )
                    _check_cuda_bindings(
                        _mem_advise(
                            ptr,
                            size,
                            _runtime.cudaMemoryAdvise.cudaMemAdviseSetAccessedBy,
                            device,
                        ),
                        msg="CUDA error in cudaMemAdvise(SetAccessedBy)",
                    )
            except Exception:
                _check_cuda_bindings(
                    _runtime.cudaFree(ptr),
                    msg="CUDA error in cudaFree while cleaning up after cudaMemAdvise failure",
                )
                raise
            return ptr

    def _uvm_free(ptr, size, device, _stream, _runtime=_rt):
        if ptr:
            with torch.cuda.device(device):
                _check_cuda_bindings(
                    _runtime.cudaFree(ptr),
                    msg="CUDA error in cudaFree while releasing a UVM allocation",
                )

    return MemPool.from_py_allocator(_uvm_alloc, _uvm_free)


@contextlib.contextmanager
def _use_uvm(device: "Device" = None):
    r"""A context manager that routes CUDA allocations through ``cudaMallocManaged`` (UVM).

    All tensors allocated inside this context use CUDA Unified Virtual Memory,
    which allows oversubscribing GPU device memory by transparently paging to
    system RAM on demand. Numerics are identical to regular device allocations;
    only performance is affected due to page migration overhead.

    Args:
        device (torch.device or int, optional): selected device. Uses the
            current device, given by :func:`~torch.cuda.current_device`,
            if :attr:`device` is ``None`` (default).

    Example::

        >>> # xdoctest: +SKIP(reason="requires CUDA and cuda-python")
        >>> with torch.cuda._use_uvm():
        ...     x = torch.randn(1024, 1024, device="cuda")
        ...     y = x @ x.T  # computed on GPU, pages in/out as needed

    .. note::
        Only the current thread's allocations are routed to managed memory.
        Allocations in threads spawned inside this context (e.g. by backward)
        will use the default allocator. Use
        ``torch.autograd.set_multithreading_enabled(False)`` to force backward
        onto the calling thread so that backward allocations also use UVM.

    .. note::
        Requires the ``cuda-python`` package (``cuda.bindings``).
    """
    with torch.cuda.device(device):
        pool = _make_uvm_pool()
    with use_mem_pool(pool, device=device):
        yield pool
