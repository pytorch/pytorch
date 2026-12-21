from collections import OrderedDict
from typing import Any

import torch
from torch.types import Device

from ._utils import _get_device_index


__all__ = [
    "empty_cache",
    "empty_host_cache",
    "get_allocator_settings",
    "get_memory_info",
    "ipc_collect",
    "max_memory_allocated",
    "max_memory_reserved",
    "memory_allocated",
    "memory_reserved",
    "memory_stats",
    "reset_accumulated_memory_stats",
    "reset_peak_memory_stats",
    "set_allocator_settings",
]


def get_allocator_settings() -> dict[str, Any]:
    r"""Return the caching allocator options in effect, including defaults.

    Keys are the option names of ``PYTORCH_ALLOC_CONF`` (see
    :ref:`cuda-memory-envvars`), and sizes with an ``_mb`` suffix are in MiB,
    as there. ``None`` is an unlimited size or an unset
    ``expandable_segments_reserve``. ``roundup_power2_divisions`` maps
    power-of-2 sizes in MiB to division counts. The options of the CUDA (also
    ROCm) or MPS allocator are included in builds with that allocator, whether
    or not a device is available; other builds return only the shared options.
    ``backend`` is not included, as it cannot change at runtime.

    The result can be passed to :func:`set_allocator_settings` to restore the
    options. Neither function initializes the accelerator.

    Example::

        >>> saved = torch.accelerator.get_allocator_settings()
        >>> torch.accelerator.set_allocator_settings({"max_split_size_mb": 128})
        >>> torch.accelerator.set_allocator_settings(saved)
    """
    return torch._C._accelerator_getAllocatorSettingsDict()


def set_allocator_settings(settings: dict[str, Any], /) -> None:
    r"""Set the given caching allocator options and leave the others unchanged.

    Every value is checked before any option changes. Unlike
    ``PYTORCH_ALLOC_CONF`` strings, values are typed: a bool, an int, a float,
    a str, ``None``, or a dict of those. As in a config string, a larger
    ``large_segment_size_mb`` also raises ``max_non_split_rounding_mb`` unless
    it is given. The options apply to the whole process, and an allocation in
    another thread during the call can see some options changed and others not
    yet. Memory snapshots keep reporting the last config string.

    Args:
        settings (dict): options with the names and value types that
            :func:`get_allocator_settings` returns.
            ``roundup_power2_divisions`` also takes one int for every size. Its
            dict replaces the whole table: the sizes up to the smallest key get
            that key's count, and the sizes between or above the keys get 0 (no
            rounding) unless a ``">"`` key gives the count above the largest
            one. Reserves are fractions of device memory or strings such as
            ``"40G"`` for GiB.

    Raises:
        TypeError: if a value has the wrong type, such as a float for a size.
        ValueError: if an option is unknown or a value is out of range, such
            as a negative size.

    .. note::
        Existing memory is not reallocated. An allocator reads
        ``per_process_memory_fraction`` as each device's memory limit when it
        is initialized; after that, only a CUDA allocator with
        ``throw_on_cudamalloc_oom`` checks the new value, when it needs a new
        segment. To change the limit of a device in use, call the backend's
        ``set_per_process_memory_fraction``, such as
        :func:`torch.cuda.memory.set_per_process_memory_fraction`.
    """
    if not isinstance(settings, dict):
        raise TypeError(f"settings must be a dict, got {type(settings).__name__}")
    torch._C._accelerator_setAllocatorSettingsDict(settings)


def empty_cache() -> None:
    r"""Release all unoccupied cached memory currently held by the caching
    allocator so that those can be used in other applications.

    .. note:: This function is a no-op if the memory allocator for the current
        :ref:`accelerator <accelerators>` has not been initialized.
    """
    if not torch._C._accelerator_isAllocatorInitialized():
        return
    torch._C._accelerator_emptyCache()


def empty_host_cache() -> None:
    r"""Release all unoccupied cached host (pinned) memory currently held by the host caching
    allocator so that it can be used by other applications.

    .. note:: This function is a no-op if the memory allocator for the current
        :ref:`accelerator <accelerators>` has not been initialized.

    .. note:: Memory cached by a private pool that is still alive, such as a
        :class:`torch.cuda.HostMemPool` or the pool of a captured graph, is kept.
    """
    torch._C._accelerator_emptyHostCache()


def _flatten_stats(result: list[tuple[str, Any]], prefix: str, value: Any) -> None:
    if isinstance(value, dict):
        for key, nested_value in value.items():
            nested_prefix = f"{prefix}.{key}" if prefix else key
            _flatten_stats(result, nested_prefix, nested_value)
    else:
        result.append((prefix, value))


def memory_stats(device_index: Device = None, /) -> OrderedDict[str, Any]:
    r"""Return a dictionary of accelerator device memory allocator statistics for a given device index.

    The return value of this function is a dictionary of statistics, each of
    which is a non-negative integer.

    Core statistics:

    - ``"allocated.{all,large_pool,small_pool}.{current,peak,allocated,freed}"``:
      number of allocation requests received by the memory allocator.
    - ``"allocated_bytes.{all,large_pool,small_pool}.{current,peak,allocated,freed}"``:
      amount of allocated memory.
    - ``"segment.{all,large_pool,small_pool}.{current,peak,allocated,freed}"``:
      number of reserved segments from device memory allocation.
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

    - ``"num_alloc_retries"``: number of failed device memory allocation calls that
      result in a cache flush and retry.
    - ``"num_ooms"``: number of out-of-memory errors thrown.
    - ``"num_sync_all_streams"``: number of ``synchronize_and_free_events`` calls.
    - ``"num_device_alloc"``: number of device memory allocation calls.
    - ``"num_device_free"``: number of device memory free calls.

    Args:
        device_index (:class:`torch.device`, str, int, optional): the index of the device to target.
            If not given, use :func:`torch.accelerator.current_device_index` by default.
            If a :class:`torch.device` or str is provided, its type must match the current
            :ref:`accelerator<accelerators>` device type.

    Returns:
        OrderedDict[str, Any]: an ordered dictionary mapping statistic names to their values.
    """
    if not torch._C._accelerator_isAllocatorInitialized():
        return OrderedDict()
    device_index = _get_device_index(device_index, optional=True)
    stats = torch._C._accelerator_getDeviceStats(device_index)
    flat_stats = []

    _flatten_stats(flat_stats, "", stats)
    flat_stats.sort()
    # pyrefly: ignore [no-matching-overload]
    return OrderedDict(flat_stats)


def memory_allocated(device_index: Device = None, /) -> int:
    r"""Return the current :ref:`accelerator<accelerators>` device memory occupied by tensors
    in bytes for a given device index.

    Args:
        device_index (:class:`torch.device`, str, int, optional): the index of the device to target.
            If not given, use :func:`torch.accelerator.current_device_index` by default.
            If a :class:`torch.device` or str is provided, its type must match the current
            :ref:`accelerator<accelerators>` device type.

    Returns:
        int: the current memory occupied by live tensors (in bytes) within the current process.
    """
    return memory_stats(device_index).get("allocated_bytes.all.current", 0)


def max_memory_allocated(device_index: Device = None, /) -> int:
    r"""Return the current :ref:`accelerator<accelerators>` maximum device memory occupied by tensors
    in bytes for a given device index.

    By default, this returns the peak allocated memory since the beginning of
    this program. :func:`~torch.accelerator.reset_peak_memory_stats` can be used to
    reset the starting point in tracking this metric.

    Args:
        device_index (:class:`torch.device`, str, int, optional): the index of the device to target.
            If not given, use :func:`torch.accelerator.current_device_index` by default.
            If a :class:`torch.device` or str is provided, its type must match the current
            :ref:`accelerator<accelerators>` device type.

    Returns:
        int: the peak memory occupied by live tensors (in bytes) within the current process.
    """
    return memory_stats(device_index).get("allocated_bytes.all.peak", 0)


def memory_reserved(device_index: Device = None, /) -> int:
    r"""Return the current :ref:`accelerator<accelerators>` device memory managed by the caching allocator
    in bytes for a given device index.

    Args:
        device_index (:class:`torch.device`, str, int, optional): the index of the device to target.
            If not given, use :func:`torch.accelerator.current_device_index` by default.
            If a :class:`torch.device` or str is provided, its type must match the current
            :ref:`accelerator<accelerators>` device type.

    Returns:
        int: the current memory reserved by PyTorch (in bytes) within the current process.
    """
    return memory_stats(device_index).get("reserved_bytes.all.current", 0)


def max_memory_reserved(device_index: Device = None, /) -> int:
    r"""Return the current :ref:`accelerator<accelerators>` maximum device memory managed by the caching allocator
    in bytes for a given device index.

    By default, this returns the peak cached memory since the beginning of this
    program. :func:`~torch.accelerator.reset_peak_memory_stats` can be used to reset
    the starting point in tracking this metric.

    Args:
        device_index (:class:`torch.device`, str, int, optional): the index of the device to target.
            If not given, use :func:`torch.accelerator.current_device_index` by default.
            If a :class:`torch.device` or str is provided, its type must match the current
            :ref:`accelerator<accelerators>` device type.

    Returns:
        int: the peak memory reserved by PyTorch (in bytes) within the current process.
    """
    return memory_stats(device_index).get("reserved_bytes.all.peak", 0)


def reset_accumulated_memory_stats(device_index: Device = None, /) -> None:
    r"""Reset the "accumulated" (historical) stats tracked by the current :ref:`accelerator<accelerators>`
    memory allocator for a given device index.

    Args:
        device_index (:class:`torch.device`, str, int, optional): the index of the device to target.
            If not given, use :func:`torch.accelerator.current_device_index` by default.
            If a :class:`torch.device` or str is provided, its type must match the current
            :ref:`accelerator<accelerators>` device type.

    .. note:: This function is a no-op if the memory allocator for the current
        :ref:`accelerator <accelerators>` has not been initialized.
    """
    if not torch._C._accelerator_isAllocatorInitialized():
        return
    device_index = _get_device_index(device_index, optional=True)
    return torch._C._accelerator_resetAccumulatedStats(device_index)


def reset_peak_memory_stats(device_index: Device = None, /) -> None:
    r"""Reset the "peak" stats tracked by the current :ref:`accelerator<accelerators>`
    memory allocator for a given device index.

    Args:
        device_index (:class:`torch.device`, str, int, optional): the index of the device to target.
            If not given, use :func:`torch.accelerator.current_device_index` by default.
            If a :class:`torch.device` or str is provided, its type must match the current
            :ref:`accelerator<accelerators>` device type.

    .. note:: This function is a no-op if the memory allocator for the current
        :ref:`accelerator <accelerators>` has not been initialized.
    """
    if not torch._C._accelerator_isAllocatorInitialized():
        return
    device_index = _get_device_index(device_index, optional=True)
    return torch._C._accelerator_resetPeakStats(device_index)


def get_memory_info(device_index: Device = None, /) -> tuple[int, int]:
    r"""Return the current device memory information for a given device index.

    Args:
        device_index (:class:`torch.device`, str, int, optional): the index of the device to target.
            If not given, use :func:`torch.accelerator.current_device_index` by default.
            If a :class:`torch.device` or str is provided, its type must match the current
            :ref:`accelerator<accelerators>` device type.

    Returns:
        tuple[int, int]: a tuple of two integers (free_memory, total_memory) in bytes.
            The first value is the free memory on the device (available across all processes and applications),
            The second value is the device's total hardware memory capacity.
    """
    device_index = _get_device_index(device_index, optional=True)
    # pyrefly: ignore [missing-attribute]
    return torch._C._accelerator_getMemoryInfo(device_index)


def _snapshot(device=None, augment_with_fx_traces: bool = False):
    r"""Return a snapshot of the current :ref:`accelerator<accelerators>` memory allocator state.

    Requires :func:`_record_memory_history` on the appropriate device module
    (e.g., :func:`torch.cuda.memory._record_memory_history`) to have been called.

    Args:
        device: the device to snapshot. If not given, uses the current device.
        augment_with_fx_traces (bool, optional): if True, augment stack traces
            with FX graph information. Default: ``False``.

    Returns:
        dict: a dictionary containing memory allocator state information.
    """
    acc = torch.accelerator.current_accelerator()
    if acc is not None and acc.type == "xpu":
        return torch.xpu.memory._snapshot(
            device, augment_with_fx_traces=augment_with_fx_traces
        )
    return torch.cuda.memory._snapshot(
        device, augment_with_fx_traces=augment_with_fx_traces
    )


def ipc_collect() -> None:
    r"""Force collect :ref:`accelerator<accelerators>` device memory released by IPC (Inter Process Communication).

    Frees device memory of tensors previously shared with other processes once all consumers have released them,
    and closes the shared memory file used for reference counting if it has no active counters. This is useful
    when the producer process has stopped sending tensors and wants to release unused memory.

    .. note:: This function is a no-op on the current :ref:`accelerator <accelerators>` that do not support IPC.
    """
    torch._C._accelerator_ipcCollect()
