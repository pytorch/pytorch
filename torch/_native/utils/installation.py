"""Readiness and device-support policies for deferred native overrides."""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

import torch

from ..registry import _OpCondFn, DeferredInstallation
from . import capability as cap


def _tensors(value: object) -> Iterator[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _tensors(item)


def deferred_installation(
    backend: str = "cuda", *, supports_device: Callable[[int], bool] | None = None
) -> DeferredInstallation:
    """Wait for a Torch backend; optionally restrict device support after readiness."""
    runtime = getattr(torch, backend)
    if supports_device is None:
        return DeferredInstallation(schedule=runtime._lazy_call)

    support: Callable[[int], bool] = supports_device

    def resolve() -> tuple[bool, _OpCondFn | None]:
        supported = tuple(support(i) for i in range(runtime.device_count()))

        def guard(*args: object, **kwargs: object) -> bool:
            for tensor in _tensors((args, kwargs)):
                device = tensor.device
                if device.type == backend:
                    if cap.is_traced(tensor, device=device):
                        return True
                    index = device.index
                    return (
                        index is not None
                        and 0 <= index < len(supported)
                        and supported[index]
                    )
            return True

        return any(supported), guard if any(supported) and not all(supported) else None

    return DeferredInstallation(schedule=runtime._lazy_call, resolve=resolve)
