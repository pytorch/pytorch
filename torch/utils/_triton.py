import functools
import hashlib
import importlib.util
import logging
import os
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    import torch
    from torch._dynamo.device_interface import DeviceInterface


log = logging.getLogger(__name__)


_FAILED_TO_MAP_SEGMENT_FROM_SHARED_OBJECT = "failed to map segment from shared object"


def _triton_cache_dir_for_error_message() -> str | None:
    if triton_cache_dir := os.environ.get("TRITON_CACHE_DIR"):
        return triton_cache_dir

    try:
        from triton.runtime.cache import knobs

        return knobs.cache.dir
    except (AttributeError, ImportError):
        return None


def _raise_triton_cache_load_error(exc: BaseException) -> None:
    cache_dir = _triton_cache_dir_for_error_message()
    if "TRITON_CACHE_DIR" in os.environ:
        cache_dir_msg = f" (TRITON_CACHE_DIR={cache_dir})"
    else:
        cache_dir_msg = f" ({cache_dir})" if cache_dir else ""
    raise ImportError(
        f"{exc}. This usually means Triton's cache directory{cache_dir_msg} is on "
        "a filesystem mounted with noexec, so the dynamic loader cannot map "
        "generated shared objects. Set TRITON_CACHE_DIR to a directory on an "
        "executable filesystem."
    ) from exc


@functools.cache
def has_triton_package() -> bool:
    try:
        import triton  # noqa: F401

        return True
    except ImportError:
        return False


@functools.cache
def get_triton_constexpr_function_type() -> type | None:
    """Check if Triton is installed and has constexpr_function, introduced in v3.5."""
    if not has_triton_package():
        return None
    import triton

    return getattr(triton.runtime.jit, "ConstexprFunction", None)


@functools.cache
def has_triton_block_ptr() -> bool:
    """Whether the installed Triton still provides the block-pointer frontend API.

    triton-lang/triton#10833 removed block pointers but kept ``tl.make_block_ptr``
    as a raising stub while dropping ``tl.advance``, so ``advance`` is the
    load-bearing check -- probing ``make_block_ptr`` alone would be fooled by the
    stub. Inductor's codegen emits both builtins, so require both.
    """
    if not has_triton_package():
        return False
    import triton.language as tl

    return hasattr(tl, "make_block_ptr") and hasattr(tl, "advance")


@functools.cache
def get_triton_version(fallback: tuple[int, int] = (0, 0)) -> tuple[int, int]:
    try:
        import triton

        major, minor = tuple(int(v) for v in triton.__version__.split(".")[:2])
        return (major, minor)
    except ImportError:
        return fallback


@functools.cache
def _device_supports_tensor_descriptor() -> bool:
    import torch

    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() >= (9, 0)
        and not torch.version.hip
    ) or has_triton_cpu_backend()


@functools.cache
def has_triton_cpu_backend() -> bool:
    if has_triton_package():
        import triton

        return "cpu" in triton.backends.backends

    return False


@functools.cache
def has_triton_experimental_host_tma() -> bool:
    if has_triton_package():
        if _device_supports_tensor_descriptor():
            try:
                from triton.tools.experimental_descriptor import (  # noqa: F401
                    create_1d_tma_descriptor,
                    create_2d_tma_descriptor,
                )

                try:
                    from triton.tools.experimental_descriptor import enable_in_pytorch

                    return enable_in_pytorch()
                except ImportError:
                    return True
            except ImportError:
                pass

    return False


@functools.cache
def has_triton_tensor_descriptor_host_tma() -> bool:
    if has_triton_package():
        if _device_supports_tensor_descriptor():
            try:
                from triton.tools.tensor_descriptor import (  # noqa: F401
                    TensorDescriptor,
                )

                return True
            except ImportError:
                pass

    return False


@functools.cache
def has_triton_tma() -> bool:
    return has_triton_tensor_descriptor_host_tma() or has_triton_experimental_host_tma()


@functools.cache
def has_triton_tma_device() -> bool:
    if has_triton_package():
        import torch

        if (
            (
                torch.cuda.is_available()
                and torch.cuda.get_device_capability() >= (9, 0)
                and not torch.version.hip
            )
            or torch.xpu.is_available()
            or has_triton_cpu_backend()
        ):
            # old API
            try:
                from triton.language.extra.cuda import (  # noqa: F401
                    experimental_device_tensormap_create1d,
                    experimental_device_tensormap_create2d,
                )

                return True
            except ImportError:
                pass

            # new API
            try:
                from triton.language import make_tensor_descriptor  # noqa: F401

                return True
            except ImportError:
                pass

    return False


def has_triton_amd_tdm_device(arch: str) -> bool:
    """Return whether Triton exposes AMD TDM lowering for the given GCN arch."""
    return _has_triton_amd_tdm_device(arch.split(":", 1)[0])


@functools.cache
def _has_triton_amd_tdm_device(arch: str) -> bool:
    if not has_triton_package():
        return False

    try:
        from triton.language import make_tensor_descriptor  # noqa: F401
    except ImportError:
        return False

    try:
        from triton._C.libtriton import amd

        return bool(amd.supports_tdm(arch))
    except Exception:
        log.debug(
            "Failed to query Triton AMD TDM support for %s",
            arch,
            exc_info=True,
        )
    return False


@functools.cache
def has_triton_cuda_tma_device() -> bool:
    """Whether the current CUDA device supports Triton device-side TMA."""
    if not has_triton_package():
        return False

    import torch

    return (
        torch.cuda.is_available()
        and not torch.version.hip
        and torch.cuda.get_device_capability() >= (9, 0)
        and has_triton_tma_device()
    )


@functools.cache
def has_datacenter_blackwell_tma_device() -> bool:
    import torch

    if (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() >= (10, 0)
        and torch.cuda.get_device_capability() < (11, 0)
        and not torch.version.hip
    ):
        return has_triton_tma_device() and has_triton_tensor_descriptor_host_tma()

    return False


@functools.lru_cache(None)
def has_triton_stable_tma_api() -> bool:
    if has_triton_package():
        import torch

        if (
            (
                torch.cuda.is_available()
                and torch.cuda.get_device_capability() >= (9, 0)
                and not torch.version.hip
            )
            or torch.xpu.is_available()
            or has_triton_cpu_backend()
        ):
            try:
                from triton.language import make_tensor_descriptor  # noqa: F401

                return True
            except ImportError:
                pass
    return False


@functools.cache
def has_triton_reduction_ordering() -> bool:
    """Whether the available Triton exposes inner-tree reduction ordering."""
    if has_triton_package():
        try:
            from triton.language import ReductionOrdering

            return hasattr(ReductionOrdering, "INNER_TREE")
        except ImportError:
            pass
    return False


def _interface_has_triton(
    device_interface: type["DeviceInterface"],
    device: "torch.types.Device" = None,
) -> bool:
    """Whether one device interface can compile and run Triton kernels.

    Order: available, then Triton-capable for ``device``, then the backend
    probe. Gating capability first keeps GPUTooOldForTriton out of the probe;
    only TritonUnavailableError is caught, so unexpected probe errors rise.
    ``is_available()`` takes no device; probes take none process-wide and the
    device positionally, so contract-breaking overrides fail loudly. Nothing
    here is cached: _devices_supporting_triton.cache_clear() re-probes every interface.
    """
    if not device_interface.is_available():
        return False

    # No device: the zero-arg call. A concrete device: passed positionally.
    probe_args = () if device is None else (device,)

    if not device_interface.is_triton_capable(*probe_args):
        return False

    from torch._dynamo.exc import TritonUnavailableError

    try:
        device_interface.raise_if_triton_unavailable(*probe_args)
    except TritonUnavailableError:
        return False
    return True


@functools.cache
def has_triton_compile_iq() -> bool:
    """Whether the available Triton is fbtriton with the compile_iq (magnon) hooks."""
    if not has_triton_package():
        return False
    return importlib.util.find_spec("triton.magnon") is not None


def triton_compile_iq_collect_enabled() -> bool:
    """Whether fbtriton's compile_iq collection is on, parsed the same way Triton parses it."""
    return _triton_compile_iq_flag("TRITON_COMPILE_IQ_COLLECT", "collect_enabled")


def triton_compile_iq_apply_enabled() -> bool:
    """Whether fbtriton's compile_iq apply is on, parsed the same way Triton parses it."""
    return _triton_compile_iq_flag("TRITON_COMPILE_IQ_APPLY", "apply_enabled")


def triton_compile_iq_enabled() -> bool:
    """Whether fbtriton's compile_iq collection or apply is on."""
    return triton_compile_iq_collect_enabled() or triton_compile_iq_apply_enabled()


def _triton_compile_iq_flag(env_var: str, flag: str) -> bool:
    # The env var is read first so the probe, which imports Triton, only runs once compile_iq
    # is requested.
    if not os.environ.get(env_var) or not has_triton_compile_iq():
        return False
    try:
        from triton.magnon import flags
    except ImportError:
        flags = None
    enabled = getattr(flags, flag, None)
    # fbtriton builds without this parser treat any non-empty value as on.
    return True if enabled is None else enabled()


@functools.cache
def _devices_supporting_triton(
    *, include_cpu: bool = False, disable_device_detection: bool = False
) -> list[str]:
    """Body of functionality for ``devices_supporting_triton``.

    Split the function like this so that we can still cache the result per-value
    of ``torch._inductor.config.triton_disable_device_detection``.
    """
    if not has_triton_package():
        return []

    if disable_device_detection:
        return []

    from torch._dynamo.device_interface import get_registered_device_interfaces

    res: list[str] = []
    # A device supports Triton if it is available, reports Triton capability, and
    # its Triton backend is actually built. Capability is gated first so that
    # raise_if_triton_unavailable() only surfaces missing-backend errors (and
    # not, e.g., CUDA's GPUTooOldForTriton for sub-capable devices). We catch the
    # specific TritonUnavailableError rather than RuntimeError so unexpected
    # errors are not silently swallowed.
    for name, device_interface in get_registered_device_interfaces():
        if ":" in name or (name == "cpu" and not include_cpu):
            continue
        if _interface_has_triton(device_interface):
            res.append(name)
    return res


def devices_supporting_triton(*, include_cpu: bool = False) -> list[str]:
    """Get the devices that support generating Triton code as a backend.

    Note that returned devices may not be currently set to generate Triton, even
    if they support it.
    """
    from torch._inductor.config import triton_disable_device_detection

    return _devices_supporting_triton(
        include_cpu=include_cpu,
        disable_device_detection=triton_disable_device_detection,
    )


def has_triton(*, include_cpu: bool = False) -> bool:
    """Return whether a usable Triton backend is available.

    By default, this helper only considers accelerator devices; callers must
    explicitly include CPU.
    """
    return len(devices_supporting_triton(include_cpu=include_cpu)) > 0


has_triton.cache_clear = _devices_supporting_triton.cache_clear  # type: ignore[attr-defined]


@functools.cache
def _has_triton_for_interface_on_device(
    device_interface: type["DeviceInterface"], device: "torch.device"
) -> bool:
    # Per-(interface, device) memo of the single rule; staleness is documented
    # on has_triton_for_device().
    return _interface_has_triton(device_interface, device)


def has_triton_for_device(
    device: "str | torch.device", *, include_cpu: bool = False
) -> bool:
    """Whether Triton can compile+run kernels for *this* device.

    The conjunction from has_triton(), scoped to one device, index included:
    a cuda:1 operand is answered about cuda:1. A concrete index is checked
    against device_count() before any probe, so a device this host lacks
    answers False while other probe errors propagate.

    False for cpu (if ``include_cpu`` is ``False``), for
    names ``torch.device`` cannot parse, and for unregistered types.

    Memoized
    per (interface, device) until cleared; package/config gates re-run live.
    """
    import torch

    try:
        device = torch.device(device)
    except (TypeError, RuntimeError):
        # torch.device only knows the built-in type names; anything else cannot
        # back a Triton compile, so report False rather than raising.
        return False

    if device.type == "cpu" and not include_cpu:
        return False
    if not has_triton_package():
        return False

    from torch._inductor.config import triton_disable_device_detection

    if triton_disable_device_detection:
        return False

    from torch._dynamo.device_interface import get_interface_for_device

    try:
        device_interface = get_interface_for_device(device.type)
    except NotImplementedError:
        return False

    if device.index is not None:
        # Resolve the operand's index against the count before any probe:
        # an exported/fake graph naming cuda:3 on a two-GPU host is answered
        # here, not by an IndexError escaping through can_pad
        # mid-compilation.
        try:
            count = device_interface.device_count()
        except NotImplementedError:
            # Base DeviceInterface raises this when a backend declares no
            # count: nothing to check the index against, so the probes answer.
            count = None
        if count is not None and not 0 <= device.index < count:
            return False

    return _has_triton_for_interface_on_device(device_interface, device)


@functools.cache
def triton_backend() -> Any:
    from triton.compiler.compiler import make_backend
    from triton.runtime.driver import driver

    try:
        target = driver.active.get_current_target()
        return make_backend(target)
    except (ImportError, OSError) as e:
        if _FAILED_TO_MAP_SEGMENT_FROM_SHARED_OBJECT in str(e):
            _raise_triton_cache_load_error(e)
        raise


def _extern_libs_key(backend: Any) -> str:
    """Return a cache key fragment for extern libs (e.g. libdevice.10.bc).

    These files affect codegen but are not covered by triton_key() (Python
    sources only) or backend.hash() (ptxas version and arch only).
    """
    opts = backend.parse_options({})
    extern_libs = getattr(opts, "extern_libs", None)
    if not extern_libs:
        return ""
    parts = []
    for name, path in sorted(extern_libs):
        if os.path.isfile(path):
            with open(path, "rb") as f:
                parts.append(f"{name}-{hashlib.sha256(f.read()).hexdigest()}")
    return "-".join(parts)


@functools.cache
def triton_hash_with_backend() -> str:
    from torch._inductor.runtime.triton_compat import triton_key

    backend = triton_backend()
    key = f"{triton_key()}-{backend.hash()}"

    # Hash is upper case so that it can't contain any Python keywords.
    return hashlib.sha256(key.encode("utf-8")).hexdigest().upper()
