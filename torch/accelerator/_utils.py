from collections.abc import Callable

import torch
from torch.types import Device


def _get_optional_device_index(device: Device = None, /) -> int | None:
    r"""Parse a device into an optional index without initializing the runtime.

    Integers (including ``bool``) are returned as-is. Strings are converted via
    :class:`torch.device`, and :class:`torch.device` values are validated against
    :func:`torch.accelerator.current_accelerator` without triggering lazy
    initialization, raising :exc:`RuntimeError` if no accelerator is built or
    registered or :exc:`ValueError` if the device type does not match. Returns
    ``None`` for unindexed devices, ``None``, and unrecognized non-``Device``
    values (which :func:`_get_device_index` rejects with :exc:`ValueError` when
    ``optional=False``).
    """
    if isinstance(device, int):
        return device
    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, torch.device):
        acc = torch.accelerator.current_accelerator()
        if acc is None:
            raise RuntimeError("Accelerator expected")
        if acc.type != device.type:
            raise ValueError(
                f"{device.type} doesn't match the current accelerator {acc}."
            )
        return device.index
    return None


def _get_device_index(device: Device, optional: bool = False) -> int:
    device_index = _get_optional_device_index(device)
    if device_index is None:
        if not optional:
            raise ValueError(
                f"Expected a torch.device with a specified index or an integer, but got:{device}"
            )
        return torch.accelerator.current_device_index()
    return device_index


def _lazy_call(callable: Callable[[], None], **kwargs) -> None:
    r"""Defer a callable until the :ref:`accelerator<accelerators>` runtime is initialized.

    If the runtime is already initialized or the backend does not support lazy
    initialization, the callable runs immediately. If no accelerator is
    available, the callable is silently dropped.

    Args:
        callable (Callable[[], None]): The function to be called.
        **kwargs: Additional keyword arguments forwarded to the backend's ``_lazy_call``
            (e.g., ``seed=True``, ``seed_all=True``).
    """
    acc = torch.accelerator.current_accelerator()
    if acc is None:
        return
    device_module = torch.get_device_module(acc)
    if hasattr(device_module, "_lazy_call"):
        device_module._lazy_call(callable, **kwargs)
    else:
        # Backend does not support lazy initialization; run immediately.
        callable()
