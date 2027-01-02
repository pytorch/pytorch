# mypy: allow-untyped-defs
r"""
This package enables an interface for accessing MPS (Metal Performance Shaders) backend in Python.
Metal is Apple's API for programming metal GPU (graphics processor unit). Using MPS means that increased
performance can be achieved, by running work on the metal GPU(s).
See https://developer.apple.com/documentation/metalperformanceshaders for more details.
"""

import contextlib

import torch
from torch import Tensor


# MPS has no lazy initialization step. Avoid probing Metal at import time.
_initialized = torch._C._has_mps
_is_in_bad_fork = getattr(torch._C, "_mps_is_in_bad_fork", lambda: False)
_default_mps_generator: torch._C.Generator = None  # type: ignore[assignment]


# local helper function (not public or exported)
def _get_default_mps_generator() -> torch._C.Generator:
    global _default_mps_generator
    if _default_mps_generator is None:
        _default_mps_generator = torch._C._mps_get_default_generator()
    return _default_mps_generator


def is_initialized() -> bool:
    r"""Return whether the MPS backend is initialized in this process.

    MPS is initialized on import when built. Use :func:`is_available` to check
    whether an MPS device is available.
    """
    return _initialized and not _is_in_bad_fork()


class device(contextlib.nullcontext[None]):
    r"""Context manager that selects the MPS device.

    MPS supports only device 0, so this validates the device without switching it.
    A negative integer or ``None`` is a no-op.
    """

    idx = 0

    def __init__(self, device: torch.types.Device):
        super().__init__()
        # Currently all Apple M-series machines have only one GPU. So if
        # `device` is given, just check it for errors but don't actually use it.
        if device is not None:
            if isinstance(device, int):
                if device > 0:
                    raise ValueError(f"mps device index is invalid: {device}")
            else:
                device = torch.device(device)
                if device.type != "mps":
                    raise ValueError(f"Expected an mps device, but got: {device.type}")
                if device.index is not None and device.index != 0:
                    raise ValueError(f"mps device index is invalid: {device.index}")


def device_count() -> int:
    r"""Returns the number of available MPS devices."""
    return int(torch._C._has_mps and torch._C._mps_is_available())


def synchronize() -> None:
    r"""Waits for all kernels in all streams on a MPS device to complete."""
    return torch._C._mps_deviceSynchronize()


def get_rng_state(device: int | str | torch.device = "mps") -> Tensor:
    r"""Returns the random number generator state as a ByteTensor.

    Args:
        device (torch.device or int, optional): The device to return the RNG state of.
            Default: ``'mps'`` (i.e., ``torch.device('mps')``, the current MPS device).
    """
    return _get_default_mps_generator().get_state()


def set_rng_state(new_state: Tensor, device: int | str | torch.device = "mps") -> None:
    r"""Sets the random number generator state.

    Args:
        new_state (torch.ByteTensor): The desired state
        device (torch.device or int, optional): The device to set the RNG state.
            Default: ``'mps'`` (i.e., ``torch.device('mps')``, the current MPS device).
    """
    new_state_copy = new_state.clone(memory_format=torch.contiguous_format)
    _get_default_mps_generator().set_state(new_state_copy)


def manual_seed(seed: int) -> None:
    r"""Sets the seed for generating random numbers.

    Args:
        seed (int): The desired seed.
    """
    # the torch.mps.manual_seed() can be called from the global
    # torch.manual_seed() in torch/random.py. So we need to make
    # sure mps is available (otherwise we just return without
    # erroring out)
    if not torch._C._has_mps:
        return
    seed = int(seed)
    _get_default_mps_generator().manual_seed(seed)


def seed() -> None:
    r"""Sets the seed for generating random numbers to a random number."""
    _get_default_mps_generator().seed()


def empty_cache() -> None:
    r"""Releases all unoccupied cached memory currently held by the caching
    allocator so that those can be used in other GPU applications.
    """
    torch._C._mps_emptyCache()


def set_per_process_memory_fraction(fraction) -> None:
    r"""Set memory fraction for limiting process's memory allocation on MPS device.
    The allowed value equals the fraction multiplied by recommended maximum device memory
    (obtained from Metal API device.recommendedMaxWorkingSetSize).
    If trying to allocate more than the allowed value in a process, it will raise an out of
    memory error in allocator.

    Args:
        fraction(float): Range: 0~2. Allowed memory equals total_memory * fraction.

    .. note::
       Passing 0 to fraction means unlimited allocations
       (may cause system failure if out of memory).
       Passing fraction greater than 1.0 allows limits beyond the value
       returned from device.recommendedMaxWorkingSetSize.
    """

    if not isinstance(fraction, float):
        raise TypeError("Invalid type for fraction argument, must be `float`")
    if fraction < 0 or fraction > 2:
        raise ValueError(f"Invalid fraction value: {fraction}. Allowed range: 0~2")

    torch._C._mps_setMemoryFraction(fraction)


def current_allocated_memory() -> int:
    r"""Returns the current GPU memory occupied by tensors in bytes.

    .. note::
       The returned size does not include cached allocations in
       memory pools of MPSAllocator.
    """
    return torch._C._mps_currentAllocatedMemory()


def driver_allocated_memory() -> int:
    r"""Returns total GPU memory allocated by Metal driver for the process in bytes.

    .. note::
       The returned size includes cached allocations in MPSAllocator pools
       as well as allocations from MPS/MPSGraph frameworks.
    """
    return torch._C._mps_driverAllocatedMemory()


def recommended_max_memory() -> int:
    r"""Returns recommended max Working set size for GPU memory in bytes.

    .. note::
       Recommended max working set size for Metal.
       returned from device.recommendedMaxWorkingSetSize.
    """
    return torch._C._mps_recommendedMaxMemory()


def set_memory_budget(budget: int) -> None:
    r"""Set total GPU memory budget for the MPS allocator in bytes.

    Sets the hard limit (high watermark) to ``budget`` bytes and scales the
    soft limit (low watermark) proportionally, preserving the current
    low/high watermark ratio, or the default one (1.4/1.7) when either limit
    is disabled.

    Args:
        budget (int): Memory budget in bytes. Passing 0 disables both the
            hard and the soft limit (may cause system failure if system-wide
            OOM occurs). A budget above the
            allocator's upper limit is clamped to that limit, and
            :func:`get_memory_budget` returns the clamped value.

    Example::

        >>> # xdoctest: +REQUIRES(env:TORCH_DOCTEST_MPS)
        >>> torch.mps.set_memory_budget(2 * 1024 ** 3)  # 2 GB
        >>> torch.mps.get_memory_budget()
        2147483648
    """
    if not isinstance(budget, int):
        raise TypeError(
            f"Invalid type for budget argument, must be `int`, got {type(budget)}"
        )
    if budget < 0:
        raise ValueError(f"Invalid budget value: {budget}. Must be >= 0")
    torch._C._mps_setMemoryBudget(budget)


def get_memory_budget() -> int:
    r"""Return the current GPU memory budget for the MPS allocator in bytes.

    This is the allocator's hard limit: by default
    ``PYTORCH_MPS_HIGH_WATERMARK_RATIO`` (1.7) times
    :func:`recommended_max_memory`, and 0 when the limit is disabled.

    Example::

        >>> # xdoctest: +REQUIRES(env:TORCH_DOCTEST_MPS)
        >>> torch.mps.set_memory_budget(1 * 1024 ** 3)  # 1 GB
        >>> torch.mps.get_memory_budget()
        1073741824
    """
    return torch._C._mps_getMemoryBudget()


def compile_shader(source: str):
    r"""Compiles compute shader from source and allows one to invoke kernels
    defined there from the comfort of Python runtime
    Example::

        >>> # xdoctest: +REQUIRES(env:TORCH_DOCTEST_MPS)
        >>> lib = torch.mps.compile_shader(
        ... "kernel void full(device float* out, constant float& val, uint idx [[thread_position_in_grid]]) { out[idx] = val; }"
        ...  )
        >>> x = torch.zeros(16, device="mps")
        >>> lib.full(x, 3.14)
    """
    from pathlib import Path

    from torch._utils_internal import get_file_path
    from torch.utils._cpp_embed_headers import _embed_headers

    if not hasattr(torch._C, "_mps_compileShader"):
        raise RuntimeError("MPS is not available")
    # Resolve the header directory the same way cpp_extension does. Deriving it
    # from `__file__` breaks under an editable install, where the package is
    # redirected to the source checkout while the headers are staged next to
    # the installed distribution.
    source = _embed_headers(
        [l + "\n" for l in source.split("\n")],
        [Path(get_file_path("torch")) / "include"],
        set(),
    )
    return torch._C._mps_compileShader(source)


def load_metallib(source):
    r"""Loads a precompiled Metal library (.metallib) and returns a shader
    library object that allows invoking kernels defined in it.

    Args:
        source: Either raw metallib bytes (``bytes``/``bytearray``) or a
            filesystem path (``str``/``os.PathLike``) to a ``.metallib`` file.

    This is useful for loading Metal libraries compiled ahead of time or
    generated by external tools (e.g. Triton, MetalASM).

    Example::

        >>> # xdoctest: +SKIP("requires external .metallib file")
        >>> lib = torch.mps.load_metallib("kernels.metallib")
        >>> x = torch.ones(16, device="mps")
        >>> lib.square(x)
    """
    import os

    if isinstance(source, (bytes, bytearray)):
        if not hasattr(torch._C, "_mps_loadMetalllib"):
            raise RuntimeError("MPS is not available")
        return torch._C._mps_loadMetalllib(bytes(source))
    elif isinstance(source, (str, os.PathLike)):
        if not hasattr(torch._C, "_mps_loadMetallibFromPath"):
            raise RuntimeError("MPS is not available")
        return torch._C._mps_loadMetallibFromPath(str(source))
    else:
        raise TypeError(f"expected bytes or path, got {type(source).__name__}")


def is_available() -> bool:
    return device_count() > 0


def _sleep(cycles: int) -> None:
    r"""Spin the current MPS device for the given number of loop iterations.

    The kernel is enqueued on the current stream and returns immediately on the
    host; the device-side spin runs asynchronously.

    Metal has no device clock, so ``cycles`` counts loop iterations rather than
    clock cycles. Use
    :func:`torch.testing._internal.common_utils.get_cycles_per_ms` to convert a
    duration into iterations.

    Args:
        cycles (int): number of device loop iterations.
    """
    torch._C._mps_sleep(cycles)


def _host_alias_storage(storage: "torch.UntypedStorage") -> "torch.UntypedStorage":
    r"""Returns a CPU :class:`torch.UntypedStorage` that aliases the
    host-visible contents of the MTLBuffer backing ``storage``.

    The returned storage shares memory with ``storage``: writes through the
    CPU alias land directly in the MPS-allocated MTLBuffer, avoiding a
    CPU->MPS staging copy. This is intended for advanced interop with bulk
    loaders (e.g. safetensors) that already know how to write into CPU
    memory.

    The alias storage retains a reference to the source MPS storage, so the
    host pointer remains valid for the alias's lifetime even if the original
    tensor is freed.

    Raises an exception if ``storage`` is not backed by a shared-storage
    ``id<MTLBuffer>`` allocated by the MPS allocator.

    .. warning::
        Use with caution. This bypasses the cache-coherence guarantees that
        the higher-level PyTorch APIs (:meth:`torch.Tensor.cpu`,
        :meth:`torch.Tensor.to`, ``copy_``) provide for you, and makes the
        caller responsible for ordering CPU and GPU accesses to the same
        memory. You should **always** call :func:`torch.mps.synchronize`
        both **before** issuing host reads/writes through the alias (to
        drain any in-flight GPU work that may still be touching the
        buffer) and **after** (before launching GPU work that depends on
        the host writes). Failure to do so can produce stale reads,
        torn writes, or data corruption.
    """
    return torch._C._mps_host_alias_storage(storage)


from . import profiler
from .event import Event
from .streams import current_stream, default_stream, set_stream, Stream, stream


__all__ = [
    "compile_shader",
    "load_metallib",
    "device",
    "device_count",
    "get_rng_state",
    "manual_seed",
    "seed",
    "set_rng_state",
    "synchronize",
    "empty_cache",
    "set_per_process_memory_fraction",
    "current_allocated_memory",
    "driver_allocated_memory",
    "Event",
    "Stream",
    "stream",
    "current_stream",
    "set_stream",
    "default_stream",
    "profiler",
    "recommended_max_memory",
    "set_memory_budget",
    "get_memory_budget",
    "is_available",
    "is_initialized",
]
