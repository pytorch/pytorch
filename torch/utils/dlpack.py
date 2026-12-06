from typing import Any

import torch
import enum

from torch._C import _to_dlpack as to_dlpack
from torch.types import Device as _Device

__all__ = [
    "DLDeviceType",
    "from_dlpack",
    "ReadOnlyTensorWrapper",
]

class DLDeviceType(enum.IntEnum):
    # Enums as in DLPack specification (aten/src/ATen/dlpack.h)
    kDLCPU = 1,
    kDLCUDA = 2,
    kDLCUDAHost = 3,
    kDLOpenCL = 4,
    kDLVulkan = 7,
    kDLMetal = 8,
    kDLVPI = 9,
    kDLROCM = 10,
    kDLROCMHost = 11,
    kDLExtDev = 12,
    kDLCUDAManaged = 13,
    kDLOneAPI = 14,
    kDLWebGPU = 15,
    kDLHexagon = 16,
    kDLMAIA = 17,
    kDLTrn = 18,


class ReadOnlyTensorWrapper(torch.Tensor):
    r"""A zero-copy, read-only view of a tensor for DLPack interop only.

    Wrapping a tensor with ``ReadOnlyTensorWrapper`` declares the intent that
    consumers must not mutate its data. It changes only the DLPack export
    behavior; the wrapper shares storage with the source tensor and does not
    copy.

    Both DLPack export paths are routed to read-only variants:

    * the fast ``__dlpack_c_exchange_api__`` C exchange protocol (used by
      tvm-ffi / CuteDSL) points at the const exchange API, which exports
      through ``const_data_ptr()`` and sets
      ``DLPACK_FLAG_BITMASK_READ_ONLY``;
    * the ``__dlpack__()`` capsule protocol forces ``read_only=True``.

    Because the export uses ``const_data_ptr()``, exporting a copy-on-write
    tensor does not materialize it.

    The wrapper is export-only: every torch operation other than the DLPack
    protocol methods raises ``RuntimeError``. Unwrap it (e.g. via the original
    tensor) to operate on the data.

    Example::

        x = torch.randn(8)
        ro = ReadOnlyTensorWrapper(x)
        cute.runtime.from_dlpack(ro, enable_tvm_ffi=True)  # read-only export
    """

    # Consumers discover the C exchange API on the type. Pointing it at the
    # const variant makes the fast path export read-only.
    # pyrefly: ignore [missing-attribute]
    __dlpack_c_exchange_api__: object = torch._C._const_dlpack_exchange_api()

    # The only torch functions the wrapper participates in. Everything else is
    # rejected so the wrapper cannot be used as a normal tensor.
    _DLPACK_ALLOWED = frozenset(
        {torch.Tensor.__dlpack__, torch.Tensor.__dlpack_device__}
    )

    @staticmethod
    def __new__(cls, tensor: torch.Tensor) -> "ReadOnlyTensorWrapper":
        return tensor.as_subclass(cls)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func in cls._DLPACK_ALLOWED:
            # Run as a plain tensor so the export internals (property accesses,
            # is_conj(), etc.) are not re-intercepted and re-blocked.
            with torch._C.DisableTorchFunctionSubclass():
                return func(*args, **(kwargs or {}))
        raise RuntimeError(
            f"{cls.__name__} only supports DLPack export; "
            f"'{getattr(func, '__name__', func)}' is not allowed. "
            "Unwrap the tensor to operate on its data."
        )

    def __dlpack__(self, *, max_version=None, **kwargs):  # type: ignore[override]
        # The capsule path can only carry read-only on the versioned protocol.
        if max_version is None:
            max_version = (1, 0)
        return super().__dlpack__(max_version=max_version, read_only=True, **kwargs)


torch._C._add_docstr(to_dlpack, r"""to_dlpack(tensor) -> PyCapsule

Returns an opaque object (a "DLPack capsule") representing the tensor.

.. note::
  ``to_dlpack`` is a legacy DLPack interface. The capsule it returns
  cannot be used for anything in Python other than use it as input to
  ``from_dlpack``. The more idiomatic use of DLPack is to call
  ``from_dlpack`` directly on the tensor object - this works when that
  object has a ``__dlpack__`` method, which PyTorch and most other
  libraries indeed have now.

.. warning::
  Only call ``from_dlpack`` once per capsule produced with ``to_dlpack``.
  Behavior when a capsule is consumed multiple times is undefined.

Args:
    tensor: a tensor to be exported

The DLPack capsule shares the tensor's memory.
""")


def _consumer_stream(dl_device_type: int, device_index: int) -> int | None:
    """Return the current stream to pass to a ``__dlpack__`` producer, or None.

    Like ``CurrentWorkStream`` in torch/csrc/Module.cpp, a stream is passed
    only to a producer on this build's accelerator, but unlike it only for
    CUDA, ROCm and OneAPI producers, the only ones ``Tensor.__dlpack__``
    synchronizes with. For CUDA and ROCm it is the integer the array API
    specifies. For XPU it is the address of the current ``sycl::queue``
    (``torch.Stream.native_handle``), which is what ``Tensor.__dlpack__``
    accepts on XPU.
    """
    stream_types = (DLDeviceType.kDLCUDA, DLDeviceType.kDLROCM, DLDeviceType.kDLOneAPI)
    if dl_device_type not in stream_types:
        return None
    # A registered PrivateUse1 backend is returned even on CUDA/XPU builds.
    acc = torch.accelerator.current_accelerator()
    if acc is None:
        return None
    try:
        acc_dl_device_type = torch._C._torchDeviceToDLDevice(acc)[0]
    except BufferError:
        # The accelerator has no DLPack device type, e.g. HPU.
        return None
    if acc_dl_device_type != dl_device_type:
        return None
    handle = torch.accelerator.current_stream(device_index).native_handle
    # The CUDA legacy default stream has handle 0, but the array API spells it
    # 1. PyTorch does not use per-thread default streams by default.
    # https://data-apis.org/array-api/latest/API_specification/array_object.html?dlpack-self-stream-none#dlpack-self-stream-none
    if dl_device_type == DLDeviceType.kDLCUDA and handle == 0:
        return 1
    return handle


# TODO: add a typing.Protocol to be able to tell Mypy that only objects with
# __dlpack__ and __dlpack_device__ methods are accepted.
def from_dlpack(
    ext_tensor: Any,
    *,
    device: _Device | None = None,
    copy: bool | None = None
) -> 'torch.Tensor':
    """from_dlpack(ext_tensor) -> Tensor

    Converts a tensor from an external library into a ``torch.Tensor``.

    The returned PyTorch tensor will share the memory with the input tensor
    (which may have come from another library). Note that in-place operations
    will therefore also affect the data of the input tensor. This may lead to
    unexpected issues (e.g., other libraries may have read-only flags or
    immutable data structures), so the user should only do this if they know
    for sure that this is fine.

    On XPU, stream synchronization is best effort: a producer that raises
    ``TypeError`` for the ``stream`` argument is called again without it.

    Args:
        ext_tensor (object with ``__dlpack__`` attribute, or a DLPack capsule):
            The tensor or DLPack capsule to convert.

            If ``ext_tensor`` is a tensor (or ndarray) object, it must support
            the ``__dlpack__`` protocol (i.e., have a ``ext_tensor.__dlpack__``
            method). Otherwise ``ext_tensor`` may be a DLPack capsule, which is
            an opaque ``PyCapsule`` instance, typically produced by a
            ``to_dlpack`` function or method.

        device (torch.device or str or None): An optional PyTorch device
            specifying where to place the new tensor. If None (default), the
            new tensor will be on the same device as ``ext_tensor``.

        copy (bool or None): An optional boolean indicating whether or not to copy
            ``self``. If None, PyTorch will copy only if necessary.

    Examples::

        >>> import torch.utils.dlpack
        >>> t = torch.arange(4)

        # Convert a tensor directly (supported in PyTorch >= 1.10)
        >>> t2 = torch.from_dlpack(t)
        >>> t2[:2] = -1  # show that memory is shared
        >>> t2
        tensor([-1, -1,  2,  3])
        >>> t
        tensor([-1, -1,  2,  3])

        # The old-style DLPack usage, with an intermediate capsule object
        >>> capsule = torch.utils.dlpack.to_dlpack(t)
        >>> capsule
        <capsule object "dltensor" at ...>
        >>> t3 = torch.from_dlpack(capsule)
        >>> t3
        tensor([-1, -1,  2,  3])
        >>> t3[0] = -9  # now we're sharing memory between 3 tensors
        >>> t3
        tensor([-9, -1,  2,  3])
        >>> t2
        tensor([-9, -1,  2,  3])
        >>> t
        tensor([-9, -1,  2,  3])

    """

    if hasattr(ext_tensor, '__dlpack__'):
        # Only populate kwargs if any of the optional arguments are, in fact, not None. Otherwise,
        # leave them out, since we might end up falling back to no-extra-kwargs __dlpack__ call.
        kwargs: dict[str, Any] = {}
        kwargs["max_version"] = (1, 0)

        # Track copy request for potential manual handling
        requested_copy = copy
        producer_handled_copy = True
        cross_device_transfer = False  # Will be set to True if device transfer is needed

        if copy is not None:
            kwargs["copy"] = copy

        # Parse the device parameter.
        # At this moment, it can either be a torch.device or a str representing
        # a torch.device, e.g. "cpu", "cuda", etc.
        # Get source device first (we need it to detect cross-device transfers)
        ext_device = ext_tensor.__dlpack_device__()

        if device is not None:
            if isinstance(device, str):
                device = torch.device(device)
            if not isinstance(device, torch.device):
                raise AssertionError(f"from_dlpack: unsupported device type: {type(device)}")

            # Convert target device to DLPack format
            target_dl_device = torch._C._torchDeviceToDLDevice(device)

            # Detect cross-device transfer by comparing source and target devices
            # E.g. CPU->CUDA, cuda:0->cuda:1, etc.
            cross_device_transfer = (ext_device != target_dl_device)

            # Only pass dl_device to producer if NOT cross-device transfer
            if not cross_device_transfer:
                kwargs["dl_device"] = target_dl_device

            # Cross-device transfer always requires a copy
            if cross_device_transfer and copy is False:
                raise ValueError(
                    f"cannot move DLPack tensor from device {ext_device} to {target_dl_device} "
                    "without copying. Set copy=None or copy=True."
                )

        stream = _consumer_stream(*ext_device)
        if stream is not None:
            kwargs["stream"] = stream

        # The array API defines integer streams only for CUDA and ROCm, so an XPU
        # producer that raises TypeError for the stream is retried without it.
        optional_stream = stream is not None and ext_device[0] == DLDeviceType.kDLOneAPI

        def call_dlpack():
            try:
                return ext_tensor.__dlpack__(**kwargs)
            except TypeError:
                if not optional_stream:
                    raise
            return ext_tensor.__dlpack__(**{k: v for k, v in kwargs.items() if k != "stream"})

        # Try different parameter combinations until one works
        dlpack = None

        # Attempt 1: Try with all the parameters
        try:
            dlpack = call_dlpack()
        except TypeError:
            pass

        # Attempt 2: Remove max_version
        if dlpack is None:
            kwargs.pop("max_version", None)
            try:
                dlpack = call_dlpack()
            except TypeError:
                pass

        # Attempt 3: Remove copy
        if dlpack is None:
            kwargs.pop("copy", None)
            producer_handled_copy = False
            try:
                dlpack = call_dlpack()
            except TypeError:
                pass

        # Attempt 4: Remove dl_device
        if dlpack is None:
            kwargs.pop("dl_device", None)
            dlpack = call_dlpack()

        tensor = torch._C._from_dlpack(dlpack)

        # Manual copy if producer didn't handle it (cross-device already copies via .to())
        if requested_copy is True and not producer_handled_copy and not cross_device_transfer:
            tensor = tensor.clone()

        # Handle cross-device transfer by moving tensor to target device
        if cross_device_transfer:
            tensor = tensor.to(device)

        return tensor

    else:
        if device is not None or copy is not None:
            raise AssertionError(
                "device and copy kwargs not supported when ext_tensor is already a DLPack capsule."
            )
        # Old versions just call the converter
        dlpack = ext_tensor
        return torch._C._from_dlpack(dlpack)
