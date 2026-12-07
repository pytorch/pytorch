from __future__ import annotations

from collections.abc import Callable
from threading import Lock

import torch


DeviceAddressFn = Callable[[torch.Tensor], int]

_device_address_fns: dict[str, DeviceAddressFn] = {}
_lock = Lock()


def register_device_address(
    device_type: str, fn: DeviceAddressFn, *, replace: bool = False
) -> None:
    """Register how transports find the device address of a tensor's first byte.

    Transports register and transfer memory by address. By default that address
    is ``tensor.data_ptr()``, which is correct for CPU and CUDA. Some
    accelerators (for example AWS Neuron through torch-neuronx) return a value
    from ``data_ptr()`` that is not the address their DMA engines and network
    providers use. Such a backend registers ``fn`` for its device type; ``fn``
    receives a contiguous tensor and returns the address of its first byte
    (including the tensor's storage offset) as the device runtime sees it.

    Tensors of a device type with a registered ``fn`` are registered with the
    transport as an explicit ``(address, length, device index)`` range instead
    of as a tensor.
    """
    if not device_type:
        raise ValueError("device_type cannot be empty")
    if not callable(fn):
        raise TypeError("fn must be callable")
    with _lock:
        if device_type in _device_address_fns and not replace:
            raise ValueError(
                f"a device address function is already registered for {device_type!r}"
            )
        _device_address_fns[device_type] = fn


def _device_address_fn(device: torch.device) -> DeviceAddressFn | None:
    return _device_address_fns.get(device.type)


def _device_address(tensor: torch.Tensor) -> int:
    fn = _device_address_fn(tensor.device)
    return tensor.data_ptr() if fn is None else int(fn(tensor))
