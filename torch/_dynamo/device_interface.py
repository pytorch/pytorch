"""
Device abstraction layer for TorchDynamo and Inductor backends.

This module provides a unified interface for different hardware backends (CUDA, XPU,
CPU, MPS, MTIA) through a common device interface. Key components include:

- DeviceInterface: Base class defining the common API for all device types
- Device-specific implementations: CudaInterface, XpuInterface, CpuInterface, MpsInterface, MtiaInterface
- Device registration system for managing available backends
- Worker APIs for multi-processing scenarios
- Stream and event management across different devices
- Device property caching for worker processes

The abstraction layer enables device-agnostic code in TorchDynamo while allowing
specialized implementations for each hardware backend's unique features.
"""

import inspect
import time
from collections import namedtuple
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch.utils._pallas import has_torch_tpu


get_cuda_stream: Callable[[int], int] | None
if torch.cuda._is_compiled():
    from torch._C import _cuda_getCurrentRawStream as get_cuda_stream
else:
    get_cuda_stream = None

# Recording the device properties in the main process but used in worker process.
caching_worker_device_properties: dict[str, Any] = {}
caching_worker_current_devices: dict[str, int] = {}


class DeviceInterface:
    """
    This is a simple device runtime interface for Inductor. It enables custom
    backends to be integrated with Inductor in a device-agnostic semantic.
    """

    @staticmethod
    def supports_pad_mm(device: torch.types.Device = None) -> bool:
        """Whether Inductor's pad_mm pass may benchmark shapes for this device.

        Opt in once the pass is benchmarked on that hardware; its Triton
        probes must answer for the operand device. device_count and Worker
        properties are optional -- without them the probes fall through and
        the pad cache scopes by device type alone. Autoheuristic plans read
        process-wide CUDA state: capability (0, 0) where no CUDA is visible.
        """
        return False

    @staticmethod
    def supports_decompose_mm(device: torch.types.Device = None) -> bool:
        """Whether the decompose_mm_pass should apply its GPU thresholds to
        mm/bmm on this device.

        Receives the operand torch.device (same convention as
        supports_pad_mm). Returning True routes mm/bmm through the GPU
        thresholds (the exact shape rules differ between mm and bmm -- see
        torch/_inductor/fx_passes/decompose_mem_bound_mm.py); these
        thresholds are shared with cuda/xpu and read once at import from
        config.post_grad_fusion_options, so an opting-in backend cannot tune
        them separately. Returning False, the default, keeps mm/bmm out of
        the GPU decomposition branch; CPU decomposition is gated separately
        and does not consult this hook.
        """
        return False

    @staticmethod
    def get_cpp_device_options(
        aot_mode: bool, compile_only: bool
    ) -> (
        tuple[
            list[str],
            list[str],
            list[str],
            list[str],
            list[str],
            list[str],
            list[str],
        ]
        | None
    ):
        """Return device-specific C++ build options, if the backend provides them.

        Out-of-tree backends may override this to return
        ``(definitions, include_dirs, cflags, ldflags, library_dirs,
        libraries, passthrough_args)`` for Inductor C++ compilation.
        """
        return None

    class device:
        """Device guard contract: a backend that can switch the current device
        overrides this slot with a context manager accepting the target device
        as a ``torch.device`` of the interface's type, an int index, or ``None``
        (matching the ``torch.types.Device`` stub below; in-tree callers pass
        both objects and plain indices), entering it sets that device, exiting
        restores the previous one, like ``torch.cuda.device``. Consumers enter
        this guard only for backends that declare the opt-in by overriding
        ``exposes_device_guard()`` to return True."""

        def __new__(cls, device: torch.types.Device) -> Any:
            raise NotImplementedError

    class Event:
        def __new__(cls, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError(
                "Event should be inherited from torch.Event, otherwise, it couldn't be captured by dynamo."
            )

    class Stream:
        def __new__(cls, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError(
                "Stream should be inherited from torch.Stream, otherwise, it couldn't be captured by dynamo."
            )

    class Worker:
        """
        Worker API to query device properties that will work in multi processing
        workers that cannot use the GPU APIs (due to processing fork() and
        initialization time issues). Properties are recorded in the main process
        before we fork the workers.
        """

        @staticmethod
        def set_device(device: int) -> None:
            raise NotImplementedError

        @staticmethod
        def current_device() -> int:
            raise NotImplementedError

        @staticmethod
        def get_device_properties(device: torch.types.Device = None) -> Any:
            raise NotImplementedError

    @staticmethod
    def current_device() -> int:
        raise NotImplementedError

    @staticmethod
    def set_device(device: torch.types.Device) -> None:
        raise NotImplementedError

    @staticmethod
    def maybe_exchange_device(device: int) -> int:
        raise NotImplementedError

    @staticmethod
    def exchange_device(device: int) -> int:
        raise NotImplementedError

    @staticmethod
    def device_count() -> int:
        raise NotImplementedError

    @staticmethod
    def is_available() -> bool:
        raise NotImplementedError

    @staticmethod
    def stream(stream: torch.Stream) -> Any:
        raise NotImplementedError

    @staticmethod
    def current_stream() -> torch.Stream:
        raise NotImplementedError

    @staticmethod
    def set_stream(stream: torch.Stream) -> None:
        raise NotImplementedError

    @staticmethod
    def _set_stream_by_id(stream_id: int, device_index: int, device_type: int) -> None:
        raise NotImplementedError

    @staticmethod
    def get_raw_stream(device_idx: int) -> int:
        raise NotImplementedError

    @staticmethod
    def synchronize(device: torch.types.Device = None) -> None:
        raise NotImplementedError

    @classmethod
    def get_device_properties(cls, device: torch.types.Device = None) -> Any:
        return cls.Worker.get_device_properties(device)

    @classmethod
    def get_cache_system_info(cls) -> dict[str, object] | None:
        """Return stable, JSON-serializable metadata for the code cache key.

        Returning None opts out. An empty dict still contributes metadata.
        Implementations should return only metadata that invalidates generated
        or autotuned code when changed, without unnecessarily initializing hardware.
        Only called when is_available() returns True. This hook is sampled through
        the cached CacheBase.get_system() path, so interfaces must be registered
        and available before its first use.
        """
        return None

    @staticmethod
    def get_compute_capability(device: torch.types.Device = None) -> Any:
        raise NotImplementedError

    @staticmethod
    def is_bf16_supported(including_emulation: bool = False) -> bool:
        raise NotImplementedError

    @classmethod
    def is_dtype_supported(
        cls, dtype: torch.dtype, including_emulation: bool = False
    ) -> bool:
        return dtype != torch.bfloat16 or cls.is_bf16_supported(including_emulation)

    @staticmethod
    def memory_allocated(device: torch.types.Device = None) -> int:
        raise NotImplementedError

    @staticmethod
    def get_mempool_type() -> type:
        """Return the MemPool class this device manages (e.g. ``torch.cuda.MemPool``)."""
        raise NotImplementedError

    @classmethod
    def supports_mempool(cls) -> bool:
        """
        True when a subclass implements the mempool routing contract: the
        ``get_mempool_type`` slot plus the begin/end/release ops.

        Derived from the overrides (as with exposes_streams) instead of a
        hand-set flag, so a backend missing one of the ops fails the gate
        before ``begin`` takes a pool reference it could never release.
        """
        return all(
            getattr(cls, name) is not getattr(DeviceInterface, name)
            for name in (
                "get_mempool_type",
                "begin_allocate_current_thread_to_pool",
                "end_allocate_current_thread_to_pool",
                "release_pool",
            )
        )

    @staticmethod
    def check_mem_pool_device(mempool: Any, device_index: int) -> None:
        """Validate that ``mempool`` belongs to ``device_index`` before routing.

        Default: no-op, because most backends have device-local pools that need
        no cross-device check. Backends whose pools can carry a custom allocator
        pinned to another device (e.g. CUDA) should override this to reject the
        mismatch, as torch.cuda.memory._check_mem_pool_device does.
        """
        return None

    @staticmethod
    def begin_allocate_current_thread_to_pool(
        device_index: int, mempool_id: tuple[int, int]
    ) -> None:
        """Route the current thread's allocations into pool ``mempool_id`` (a ``MemPool.id`` tuple).

        Takes one reference on the pool; release it with ``release_pool``.
        """
        raise NotImplementedError

    @staticmethod
    def end_allocate_current_thread_to_pool(
        device_index: int, mempool_id: tuple[int, int]
    ) -> None:
        """Stop routing the current thread's allocations.

        Must be called once per ``begin_allocate_current_thread_to_pool``, and
        before ``release_pool``: stop routing first, then drop the reference.
        """
        raise NotImplementedError

    @staticmethod
    def release_pool(device_index: int, mempool_id: tuple[int, int]) -> None:
        """Release the pool reference taken by ``begin_allocate_current_thread_to_pool``."""
        raise NotImplementedError

    @staticmethod
    def is_triton_capable(device: torch.types.Device = None) -> bool:
        """
        Returns True if the device has Triton support, False otherwise, even if
        the appropriate Triton backend is not available.
        """
        return False

    @staticmethod
    def is_gpu() -> bool:
        """
        Returns True if Inductor should treat this device as a GPU-class
        accelerator (device guards, GPU codegen/fusion, cudagraph eligibility).
        Defaults to False so unknown backends stay conservative until they opt in.
        """
        return False

    @classmethod
    def exposes_streams(cls) -> bool:
        """
        True when a subclass provides its own Stream. The base Stream is a
        raising sentinel, so compare against it rather than None.

        Overriding the Stream slot is the contract for stream support: it is
        what opts a GPU-class device into stream guards (device_need_guard),
        so stream-capable backends must override it. The override must be a
        real, instantiable torch.Stream subclass: a placeholder that raises on
        construction is still reported as stream-capable here and fails later,
        at guard time.
        """
        return cls.Stream is not DeviceInterface.Stream

    @staticmethod
    def allow_tf32() -> bool:
        """Whether the backend permits Triton GEMM templates to use TF32.

        Read through ``mm_allow_tf32`` by the mm, bmm, decompose_k and B2B GEMM
        templates; CUDA applies an additional shape threshold there. The
        ``tl.dot`` precision of generated pointwise/reduction kernels and
        FlexAttention, and device TFLOPS, do not use this method.
        """
        return False

    @staticmethod
    def conv_allow_tf32() -> bool:
        """Whether the backend permits conv templates to set ALLOW_TF32."""
        return torch.backends.cudnn.fp32_precision == "tf32"

    @classmethod
    def exposes_device_guard(cls) -> bool:
        """
        True only when the backend explicitly declares it: ``device`` is a
        real current-device guard - a context manager switching the current
        device on entry and restoring on exit, like ``torch.cuda.device``.

        The declaration is the contract; the framework never infers it from
        the shape of the slot. Backends must opt in by overriding this to
        return True alongside a working guard class. Note ``torch.device``
        is not a device guard: its context-manager protocol enters a
        default-device TorchFunctionMode, so backends using it as the slot
        must stay on the default False. Consumers such as the compile-time
        device context in Inductor's compile_fx enter ``device`` only for
        declaring backends.
        """
        return False

    @classmethod
    def get_multi_processor_count(cls, device: torch.types.Device = None) -> int:
        """Return the number of compute units, used for occupancy /
        reduction heuristics / max-autotune heuristics.  Defaults to
        reading the standard field ``multi_processor_count`` from device
        properties; backends with a different property representation or
        backend-specific fallback behavior must override."""
        props = cls.get_device_properties(device)
        mp_count = getattr(props, "multi_processor_count", None)
        if mp_count is None:
            raise AttributeError(
                f"{cls.__name__} must override get_multi_processor_count "
                f"because its device properties do not expose the standard "
                f"field 'multi_processor_count'"
            )
        return mp_count

    @classmethod
    def raise_if_triton_unavailable(cls, device: torch.types.Device = None) -> None:
        """
        Raises a `TritonUnavailableError` with human-readable instructions if
        the Triton backend for the given device (or the default device if
        `device` is `None`) is not built. Implementations may raise a
        different, more specific error when the device itself is not
        Triton-capable (e.g. CUDA raises `GPUTooOldForTriton`), so callers
        that only want an availability answer should check
        `is_triton_capable()` first.

        The caller should ensure the presence of the 'triton' package before
        calling this method.
        """
        from torch._dynamo.exc import TritonUnavailableError

        if not cls.is_triton_capable():
            raise TritonUnavailableError(
                "This device is not capable of supporting Triton"
            )

    @staticmethod
    def get_fp32_attention_precision() -> str:
        """Device-specific fp32 attention precision policy.

        Returns "none" by default, meaning no device-specific policy applies
        and the caller should use its generic fallback. Backends with a real
        policy (e.g. CUDA, MTIA) override this to return "ieee", "tf32",
        or "bfx9".
        """
        return "none"

    @staticmethod
    def is_fp32_attention_fusion_safe(dtype: torch.dtype) -> bool:
        """Queried by inductor's SDPA pattern matcher (_sfdp_params_check) to
        decide whether fusing an fp32 attention pattern is safe. True fuses;
        False keeps the unfused code. Base default allows fusion everywhere;
        CudaInterface gates it on the tf32 precision knob."""
        return True

    @staticmethod
    def should_warn_tf32_disabled() -> bool:
        """Queried right after is_fp32_attention_fusion_safe returns False, to
        decide whether to emit the tf32-disabled perf hint. True emits the
        warning. Base default never warns; CudaInterface warns on CUDA SM >=
        8.0 unless the bfx9 precision mode is selected."""
        return False

    @staticmethod
    def is_fp32_softmax_attention_fusion_safe() -> bool:
        """Queried by _sfdp_extra_check for the fp32-upcast-softmax SDPA
        patterns (25-27): whether fusing them is numerically safe on this
        device. True fuses; False keeps the unfused code. Base default allows
        it; CudaInterface rejects CUDA (and ROCm, which shares CudaInterface)
        because the fused kernel's numerics fail the tight checks those
        patterns require."""
        return True

    @staticmethod
    def keep_attention_on_math_path() -> bool:
        """Queried by _sfdp_replacement_16 (and, via _sfdp_extra_check's
        math_path_only flag, by pattern 16's match gate) to keep Bert-style
        patterns on the explicit matmul/div/add/softmax/dropout math path
        instead of fused SDPA, whose scaling/dropout numerics fail tight
        checks for some patterns. True stays on the math path (and rejects the
        pattern-16 fusion match); False uses fused SDPA. Base default uses
        fused SDPA; CudaInterface stays on the math path on CUDA only."""
        return False

    @staticmethod
    def needs_contiguous_attn_mask() -> bool:
        """Queried by _sfdp_replacement_25/26 before passing attn_mask to fused
        SDPA: whether the device's SDPA kernel requires a contiguous attn_mask.
        True makes attn_mask contiguous first; False passes it through as-is.
        Base default passes it through; XpuInterface forces contiguity because
        the XPU fused SDPA kernel does not accept a non-contiguous mask."""
        return False


class DeviceGuard:
    """
    This class provides a context manager for device switching. This is a stripped
    down version of torch.{device_name}.device.

    The context manager changes the current device to the given device index
    on entering the context and restores the original device on exiting.
    The device is switched using the provided device interface.
    """

    def __init__(
        self, device_interface: type[DeviceInterface], index: int | None
    ) -> None:
        self.device_interface = device_interface
        self.idx = index
        self.prev_idx = -1

    def __enter__(self) -> None:
        if self.idx is not None:
            self.prev_idx = self.device_interface.exchange_device(self.idx)

    def __exit__(self, type: Any, value: Any, traceback: Any) -> Literal[False]:
        if self.idx is not None:
            self.idx = self.device_interface.maybe_exchange_device(self.prev_idx)
        return False


class CudaInterface(DeviceInterface):
    @classmethod
    def exposes_device_guard(cls) -> bool:
        return True  # ``device`` is a real current-device guard

    device = torch.cuda.device  # type: ignore[assignment]

    # register Event and Stream class into the backend interface
    # make sure Event and Stream are implemented and inherited from the torch.Event and torch.Stream
    Event = torch.cuda.Event  # type: ignore[assignment]
    Stream = torch.cuda.Stream  # type: ignore[assignment]

    @staticmethod
    def supports_pad_mm(device: torch.types.Device = None) -> bool:
        return True

    @staticmethod
    def supports_decompose_mm(device: torch.types.Device = None) -> bool:
        return True

    @staticmethod
    def is_gpu() -> bool:
        return True

    # pyrefly: ignore [bad-override]
    class Worker:
        @staticmethod
        def set_device(device: int) -> None:
            caching_worker_current_devices["cuda"] = device

        @staticmethod
        def current_device() -> int:
            if "cuda" in caching_worker_current_devices:
                return caching_worker_current_devices["cuda"]
            return torch.cuda.current_device()

        @staticmethod
        def get_device_properties(device: torch.types.Device = None) -> Any:
            if device is not None:
                if isinstance(device, str):
                    device = torch.device(device)
                    if device.type != "cuda":
                        raise AssertionError(
                            f"Expected device type 'cuda', got '{device.type}'"
                        )
                if isinstance(device, torch.device):
                    device = device.index
            if device is None:
                device = CudaInterface.Worker.current_device()

            if "cuda" not in caching_worker_device_properties:
                device_prop = [
                    torch.cuda.get_device_properties(i)
                    for i in range(torch.cuda.device_count())
                ]
                caching_worker_device_properties["cuda"] = device_prop

            return caching_worker_device_properties["cuda"][device]

    current_device = staticmethod(torch.cuda.current_device)
    set_device = staticmethod(torch.cuda.set_device)
    device_count = staticmethod(torch.cuda.device_count)
    stream = staticmethod(torch.cuda.stream)  # type: ignore[assignment]
    current_stream = staticmethod(torch.cuda.current_stream)
    set_stream = staticmethod(torch.cuda.set_stream)  # type: ignore[assignment]
    _set_stream_by_id = staticmethod(torch.cuda._set_stream_by_id)  # type: ignore[assignment]
    synchronize = staticmethod(torch.cuda.synchronize)
    get_device_properties = staticmethod(torch.cuda.get_device_properties)  # type: ignore[assignment]
    get_raw_stream = staticmethod(get_cuda_stream)  # type: ignore[assignment, arg-type]
    exchange_device = staticmethod(torch.cuda._exchange_device)  # type: ignore[arg-type, has-type]
    maybe_exchange_device = staticmethod(torch.cuda._maybe_exchange_device)  # type: ignore[arg-type, has-type]
    memory_allocated = staticmethod(torch.cuda.memory_allocated)
    is_bf16_supported = staticmethod(torch.cuda.is_bf16_supported)  # type: ignore[arg-type]

    # Can be mock patched by @patch decorator.
    @staticmethod
    def is_available() -> bool:
        return torch.cuda.is_available()

    @staticmethod
    def get_compute_capability(device: torch.types.Device = None) -> int | str:
        if torch.version.hip is None:
            major, min = torch.cuda.get_device_capability(device)
            return major * 10 + min
        else:
            return torch.cuda.get_device_properties(device).gcnArchName.split(":", 1)[0]

    @staticmethod
    def is_triton_capable(device: torch.types.Device = None) -> bool:
        # Use the Worker API (device properties cached in the main process
        # before fork) instead of torch.cuda.get_device_properties directly, so
        # the capability check stays safe when called from spawn-based compile
        # workers.
        return (
            torch.version.hip is not None
            or CudaInterface.Worker.get_device_properties(device).major >= 7
        )

    @staticmethod
    def allow_tf32() -> bool:
        return torch.backends.cuda.matmul.fp32_precision == "tf32"

    @staticmethod
    def conv_allow_tf32() -> bool:
        # ROCm keeps the cuDNN-wide precision; MIOpen reads neither precision.
        if torch.version.hip is not None:
            return DeviceInterface.conv_allow_tf32()
        # Eager cuDNN convolutions read the conv precision. Without cuDNN they
        # ignore it, so full precision is the conservative choice.
        return (
            torch.backends.cudnn.enabled
            and torch.backends.cudnn.is_available()
            and torch.backends.cudnn.conv.fp32_precision == "tf32"  # type: ignore[attr-defined]
        )

    @staticmethod
    def raise_if_triton_unavailable(device: torch.types.Device = None) -> None:
        from torch._dynamo.exc import TritonUnavailableError
        from torch._inductor.exc import GPUTooOldForTriton

        if not CudaInterface.is_triton_capable(device):
            device_props = torch.cuda.get_device_properties(device)
            raise GPUTooOldForTriton(device_props, inspect.currentframe())

        import triton.backends

        if torch.version.hip is not None:
            if "amd" not in triton.backends.backends:
                raise TritonUnavailableError("triton not built with the 'amd' backend")
        elif "nvidia" not in triton.backends.backends:
            raise TritonUnavailableError("triton not built with the 'nvidia' backend")

    @staticmethod
    def get_fp32_attention_precision() -> str:
        return torch.backends.cuda.matmul.fp32_precision

    @staticmethod
    def is_fp32_attention_fusion_safe(dtype: torch.dtype) -> bool:
        return (
            dtype != torch.float32
            or CudaInterface.get_fp32_attention_precision() == "tf32"
        )

    @staticmethod
    def should_warn_tf32_disabled() -> bool:
        if CudaInterface.get_fp32_attention_precision() == "bfx9":
            return False
        return torch.cuda.is_available() and torch.cuda.is_tf32_supported()

    @staticmethod
    def is_fp32_softmax_attention_fusion_safe() -> bool:
        return False

    @staticmethod
    def keep_attention_on_math_path() -> bool:
        # Keep Bert-style patterns on their original math path; generic SDPA can
        # pick fused backends whose scaling/dropout numerics fail tight checks.
        return torch.version.hip is None

    @staticmethod
    def get_mempool_type() -> type:
        return torch.cuda.MemPool

    @staticmethod
    def check_mem_pool_device(mempool: Any, device_index: int) -> None:
        torch.cuda.memory._check_mem_pool_device(mempool, device_index)

    @staticmethod
    def begin_allocate_current_thread_to_pool(
        device_index: int, mempool_id: tuple[int, int]
    ) -> None:
        torch.cuda.memory._cuda_beginAllocateCurrentThreadToPool(
            device_index, mempool_id
        )

    @staticmethod
    def end_allocate_current_thread_to_pool(
        device_index: int, mempool_id: tuple[int, int]
    ) -> None:
        torch.cuda.memory._cuda_endAllocateToPool(device_index, mempool_id)

    @staticmethod
    def release_pool(device_index: int, mempool_id: tuple[int, int]) -> None:
        torch.cuda.memory._cuda_releasePool(device_index, mempool_id)


get_mtia_stream: Callable[[int], int] | None
if torch.mtia._is_compiled():
    from torch._C import _mtia_getCurrentRawStream as get_mtia_stream
else:
    get_mtia_stream = None


class MtiaInterface(DeviceInterface):
    device = torch.mtia.device  # type: ignore[assignment]
    Event = torch.mtia.Event  # type: ignore[assignment]
    Stream = torch.mtia.Stream  # type: ignore[assignment]

    @staticmethod
    def is_gpu() -> bool:
        return True

    # pyrefly: ignore [bad-override]
    class Worker:
        @staticmethod
        def set_device(device: int) -> None:
            caching_worker_current_devices["mtia"] = device

        @staticmethod
        def current_device() -> int:
            if "mtia" in caching_worker_current_devices:
                return caching_worker_current_devices["mtia"]
            return torch.mtia.current_device()

        @staticmethod
        def get_device_properties(device: torch.types.Device = None) -> Any:
            if device is not None:
                if isinstance(device, str):
                    device = torch.device(device)
                    if device.type != "mtia":
                        raise AssertionError(
                            f"Expected device type 'mtia', got '{device.type}'"
                        )
                if isinstance(device, torch.device):
                    device = device.index
            if device is None:
                device = MtiaInterface.Worker.current_device()

            if "mtia" not in caching_worker_device_properties:
                device_prop = [
                    torch.mtia.get_device_properties(i)
                    for i in range(torch.mtia.device_count())
                ]
                caching_worker_device_properties["mtia"] = device_prop

            return caching_worker_device_properties["mtia"][device]

    current_device = staticmethod(torch.mtia.current_device)
    set_device = staticmethod(torch.mtia.set_device)  # type: ignore[assignment]

    # Unlike torch.cuda/torch.xpu, torch.mtia.device_count() has no
    # _is_compiled() guard: it goes straight to at::detail::getMTIAHooks(),
    # which latches a process-lifetime static on first call and would
    # permanently shadow an MTIAHooks impl that registers later (e.g. a
    # JIT-built extension loaded in a test's setUpClass). Report 0 until the
    # registry has one, so no registry-driven consumer can latch the fallback.
    @staticmethod
    def device_count() -> int:
        if not torch.mtia._is_compiled():
            return 0
        return torch.mtia.device_count()

    stream = staticmethod(torch.mtia.stream)  # type: ignore[assignment]
    current_stream = staticmethod(torch.mtia.current_stream)
    set_stream = staticmethod(torch.mtia.set_stream)  # type: ignore[assignment]
    _set_stream_by_id = staticmethod(torch.mtia._set_stream_by_id)  # type: ignore[assignment]
    synchronize = staticmethod(torch.mtia.synchronize)
    get_device_properties = staticmethod(torch.mtia.get_device_properties)  # type: ignore[assignment]
    get_raw_stream = staticmethod(get_mtia_stream)  # type: ignore[assignment, arg-type]
    exchange_device = staticmethod(torch.mtia._exchange_device)  # type: ignore[arg-type, has-type]
    maybe_exchange_device = staticmethod(torch.mtia._maybe_exchange_device)  # type: ignore[arg-type, has-type]
    memory_allocated = staticmethod(torch.mtia.memory_allocated)  # type: ignore[assignment]
    is_bf16_supported = staticmethod(torch.mtia.is_bf16_supported)  # type: ignore[arg-type]

    # Can be mock patched by @patch decorator.
    @staticmethod
    def is_available() -> bool:
        ret = torch.mtia.is_available()
        return ret

    @classmethod
    def get_multi_processor_count(cls, device: torch.types.Device = None) -> int:
        return getattr(
            cls.get_device_properties(device),
            "multi_processor_count",
            64,
        )

    @staticmethod
    def get_compute_capability(device: torch.types.Device = None) -> Any:
        cc = torch.mtia.get_device_capability(device)
        return cc

    @staticmethod
    def is_triton_capable(device: torch.types.Device = None) -> bool:
        return True

    @staticmethod
    def raise_if_triton_unavailable(device: torch.types.Device = None) -> None:
        import triton.backends

        from torch._dynamo.exc import TritonUnavailableError

        if "mtia" not in triton.backends.backends:
            raise TritonUnavailableError("triton not built with the 'mtia' backend")


get_xpu_stream: Callable[[int], int] | None
if torch.xpu._is_compiled():
    from torch._C import _xpu_getCurrentRawStream as get_xpu_stream
else:
    get_xpu_stream = None


class XpuInterface(DeviceInterface):
    @classmethod
    def exposes_device_guard(cls) -> bool:
        return True  # ``device`` is a real current-device guard

    device = torch.xpu.device  # type: ignore[assignment]
    Event = torch.xpu.Event  # type: ignore[assignment]
    Stream = torch.xpu.Stream  # type: ignore[assignment]

    @staticmethod
    def supports_pad_mm(device: torch.types.Device = None) -> bool:
        return True

    @staticmethod
    def supports_decompose_mm(device: torch.types.Device = None) -> bool:
        return True

    @staticmethod
    def is_gpu() -> bool:
        return True

    @staticmethod
    def needs_contiguous_attn_mask() -> bool:
        return True

    # pyrefly: ignore [bad-override]
    class Worker:
        @staticmethod
        def set_device(device: int) -> None:
            caching_worker_current_devices["xpu"] = device

        @staticmethod
        def current_device() -> int:
            if "xpu" in caching_worker_current_devices:
                return caching_worker_current_devices["xpu"]
            return torch.xpu.current_device()

        @staticmethod
        def get_device_properties(device: torch.types.Device = None) -> Any:
            if device is not None:
                if isinstance(device, str):
                    device = torch.device(device)
                    if device.type != "xpu":
                        raise AssertionError(
                            f"Expected device type 'xpu', got '{device.type}'"
                        )
                if isinstance(device, torch.device):
                    device = device.index
            if device is None:
                device = XpuInterface.Worker.current_device()

            if "xpu" not in caching_worker_device_properties:
                device_prop = [
                    torch.xpu.get_device_properties(i)
                    for i in range(torch.xpu.device_count())
                ]
                caching_worker_device_properties["xpu"] = device_prop

            return caching_worker_device_properties["xpu"][device]

    current_device = staticmethod(torch.xpu.current_device)
    set_device = staticmethod(torch.xpu.set_device)
    device_count = staticmethod(torch.xpu.device_count)  # type: ignore[has-type]
    stream = staticmethod(torch.xpu.stream)  # type: ignore[assignment]
    current_stream = staticmethod(torch.xpu.current_stream)
    set_stream = staticmethod(torch.xpu.set_stream)  # type: ignore[assignment]
    _set_stream_by_id = staticmethod(torch.xpu._set_stream_by_id)  # type: ignore[assignment]
    synchronize = staticmethod(torch.xpu.synchronize)
    get_device_properties = staticmethod(torch.xpu.get_device_properties)  # type: ignore[assignment]
    get_raw_stream = staticmethod(get_xpu_stream)  # type: ignore[assignment, arg-type]
    exchange_device = staticmethod(torch.xpu._exchange_device)  # type: ignore[arg-type, has-type]
    maybe_exchange_device = staticmethod(torch.xpu._maybe_exchange_device)  # type: ignore[arg-type, has-type]
    memory_allocated = staticmethod(torch.xpu.memory_allocated)

    # Can be mock patched by @patch decorator.
    @staticmethod
    def is_available() -> bool:
        return torch.xpu.is_available()

    @classmethod
    def get_multi_processor_count(cls, device: torch.types.Device = None) -> int:
        props = cls.get_device_properties(device)
        return getattr(props, "multi_processor_count", None) or props.xe_core_count

    @staticmethod
    def get_compute_capability(device: torch.types.Device = None) -> Any:
        cc = torch.xpu.get_device_capability(device)
        return cc

    @staticmethod
    def is_bf16_supported(including_emulation: bool = False) -> bool:
        return torch.xpu.is_bf16_supported()

    @staticmethod
    def is_triton_capable(device: torch.types.Device = None) -> bool:
        return True

    @staticmethod
    def allow_tf32() -> bool:
        return bool(torch.backends.mkldnn.allow_tf32)

    @staticmethod
    def raise_if_triton_unavailable(device: torch.types.Device = None) -> None:
        import triton.backends

        from torch._dynamo.exc import TritonUnavailableError

        if "intel" not in triton.backends.backends:
            raise TritonUnavailableError("triton not built with the 'intel' backend")

    @staticmethod
    def get_mempool_type() -> type:
        return torch.xpu.MemPool

    @staticmethod
    def begin_allocate_current_thread_to_pool(
        device_index: int, mempool_id: tuple[int, int]
    ) -> None:
        torch._C._xpu_beginAllocateCurrentThreadToPool(device_index, mempool_id)

    @staticmethod
    def end_allocate_current_thread_to_pool(
        device_index: int, mempool_id: tuple[int, int]
    ) -> None:
        torch._C._xpu_endAllocateToPool(device_index, mempool_id)

    @staticmethod
    def release_pool(device_index: int, mempool_id: tuple[int, int]) -> None:
        torch._C._xpu_releasePool(device_index, mempool_id)


@dataclass
class CpuDeviceProperties:
    multi_processor_count: int


class CpuInterface(DeviceInterface):
    # pyrefly: ignore [bad-override]
    class Event(torch.Event):
        def __init__(self, enable_timing: bool = True) -> None:
            self.time = 0.0

        def elapsed_time(self, other: Any) -> float:
            return (other.time - self.time) * 1000

        def record(self, stream: Any = None) -> None:
            self.time = time.perf_counter()

    # pyrefly: ignore [bad-override]
    class Worker:
        @staticmethod
        def get_device_properties(
            device: torch.types.Device = None,
        ) -> CpuDeviceProperties:
            import multiprocessing

            cpu_count = multiprocessing.cpu_count()
            return CpuDeviceProperties(cpu_count)

    @staticmethod
    def is_available() -> bool:
        return True

    @staticmethod
    def is_bf16_supported(including_emulation: bool = False) -> bool:
        return True

    @staticmethod
    def get_compute_capability(device: torch.types.Device = None) -> str:
        return ""

    @staticmethod
    def get_raw_stream(device_idx: Any) -> int:
        return 0

    @staticmethod
    def current_device() -> int:
        return 0

    @staticmethod
    def synchronize(device: torch.types.Device = None) -> None:
        pass

    @staticmethod
    def is_triton_capable(device: torch.types.Device = None) -> bool:
        return True

    @staticmethod
    def raise_if_triton_unavailable(device: torch.types.Device = None) -> None:
        import triton.backends

        from torch._dynamo.exc import TritonUnavailableError

        if "cpu" not in triton.backends.backends:
            raise TritonUnavailableError("triton not built with the 'cpu' backend")


class MpsInterface(DeviceInterface):
    @staticmethod
    def is_gpu() -> bool:
        return True

    @staticmethod
    def is_bf16_supported(including_emulation: bool = False) -> bool:
        return True

    @classmethod
    def is_dtype_supported(
        cls, dtype: torch.dtype, including_emulation: bool = False
    ) -> bool:
        if dtype in [torch.float64, torch.complex128]:
            return False
        return True

    @staticmethod
    def is_available() -> bool:
        return torch.backends.mps.is_available()

    @staticmethod
    def current_device() -> int:
        return 0

    @staticmethod
    def get_compute_capability(device: torch.types.Device = None) -> str:
        return ""

    @staticmethod
    def synchronize(device: torch.types.Device = None) -> None:
        torch.mps.synchronize()

    # pyrefly: ignore [bad-override]
    class Worker:
        @staticmethod
        def get_device_properties(device: torch.types.Device = None) -> Any:
            return namedtuple("MPSProperties", ["multi_processor_count"])(
                torch.backends.mps.get_core_count()  # type: ignore[arg-type]
            )

        @staticmethod
        def current_device() -> int:
            return 0


class TpuInterface(DeviceInterface):
    @staticmethod
    def is_bf16_supported(including_emulation: bool = False) -> bool:
        return True

    @classmethod
    def is_dtype_supported(
        cls, dtype: torch.dtype, including_emulation: bool = False
    ) -> bool:
        return dtype not in (
            torch.float64,
            torch.complex32,
            torch.complex64,
            torch.complex128,
            torch.half,
        )

    @staticmethod
    def is_available() -> bool:
        return has_torch_tpu()

    @staticmethod
    def current_device() -> int:
        return 0

    @staticmethod
    def get_compute_capability(device: torch.types.Device = None) -> str:
        return ""

    # pyrefly: ignore [bad-override]
    class Worker:
        @staticmethod
        def get_device_properties(device: torch.types.Device = None) -> Any:
            return namedtuple("TPUProperties", ["multi_processor_count"])(
                1  # type: ignore[arg-type]
            )

        @staticmethod
        def current_device() -> int:
            return 0


device_interfaces: dict[str, type[DeviceInterface]] = {}
_device_initialized = False


def register_interface_for_device(
    device: str | torch.device, device_interface: type[DeviceInterface]
) -> None:
    """Register a DeviceInterface for a device type.

    Registration must happen before ``torch._inductor.utils`` is imported:
    the registry-derived GPU classification (GPU_TYPES / is_gpu() /
    get_gpu_type()) is scanned exactly once, at that import. In-tree backends
    satisfy this by construction (init_device_reg() runs inside the scan
    itself). Out-of-tree backends register at package import, either
    autoloaded during ``import torch`` (TORCH_DEVICE_BACKEND_AUTOLOAD) or via
    an explicit ``import torch_npu``-style import, both of which precede any
    import of inductor. Registering later is not supported and will not be
    reflected in the snapshot.
    """
    if isinstance(device, torch.device):
        device = device.type
    device_interfaces[device] = device_interface
    from .variables.user_defined import UserDefinedClassVariable

    UserDefinedClassVariable._in_graph_classes.cache_clear()


def get_interface_for_device(device: str | torch.device) -> type[DeviceInterface]:
    if isinstance(device, torch.device):
        device = device.type
    if not _device_initialized:
        init_device_reg()
    if device in device_interfaces:
        return device_interfaces[device]
    raise NotImplementedError(f"No interface for device {device}")


def get_registered_device_interfaces() -> Iterable[tuple[str, type[DeviceInterface]]]:
    if not _device_initialized:
        init_device_reg()
    return device_interfaces.items()


def get_device_type_for_current_stream(current_stream_fn: Any) -> str | None:
    """Reverse lookup in the interface registry: the device type that a
    current_stream function belongs to (None for torch.accelerator's).
    Backends may register one interface under several keys (torch_npu uses
    "npu" plus "npu:<i>" per device), so strip anything after the first
    ":" (tests also key fake backends as "<type>:fake")."""
    for device, interface in device_interfaces.items():
        if getattr(interface, "current_stream", None) is current_stream_fn:
            return device.split(":")[0]
    return None


def init_device_reg() -> None:
    global _device_initialized
    register_interface_for_device("cuda", CudaInterface)
    register_interface_for_device("xpu", XpuInterface)
    register_interface_for_device("mtia", MtiaInterface)
    register_interface_for_device("cpu", CpuInterface)
    register_interface_for_device("mps", MpsInterface)
    register_interface_for_device("tpu", TpuInterface)

    _device_initialized = True
