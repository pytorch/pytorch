# Cheap, non-raising per-tensor capability gates run on every eager dispatch. Op families
# add their own dtype and geometry checks.

from __future__ import annotations

import functools

import torch
import torch._subclasses.fake_tensor


def is_traced(t: torch.Tensor) -> bool:
    # Fake and meta tensors have no launchable storage. The exact-type check is faster than
    # is_fake() (0.52 vs 1.01us), but C++ dispatch-key wrappers can also be exact tensors.
    if type(t) is torch.Tensor:
        return (
            t.device.type == "meta"
            or torch._is_functional_tensor(t)
            or torch._C._is_fake_tensor(t)
        )
    return torch._subclasses.fake_tensor.is_fake(t) or t.device.type == "meta"


@functools.cache
def _arch_ok(
    idx: int,
    majors: tuple[int, ...],
    capabilities: tuple[tuple[int, int], ...] | None = None,
) -> bool:
    # Device capability is immutable; memoize it with the caller's accepted set in the key.
    try:
        capability = torch.cuda.get_device_capability(idx)
    except RuntimeError:
        # Fake CUDA tensors can reach here on CPU-only systems, where the query raises.
        # Capability conditions must decline rather than propagate the error.
        return False
    return capability[0] in majors and (
        capabilities is None or capability in capabilities
    )


def device_ok(
    x: torch.Tensor,
    majors: tuple[int, ...],
    *,
    capabilities: tuple[tuple[int, int], ...] | None = None,
) -> bool:
    r"""Check CUDA against the caller's tested majors and optional exact capabilities."""
    if x.device.type != "cuda" or torch.version.hip is not None:
        return False
    return _arch_ok(
        x.device.index,
        tuple(majors),
        None if capabilities is None else tuple(capabilities),
    )


def on_current_device(x: torch.Tensor) -> bool:
    # Kernel and stream caches bind to the current device; cross-device launches can raise
    # cudaErrorInvalidResourceHandle. Check non-CUDA first and guard current_device(), which
    # raises for fake CUDA tensors on CPU-only systems.
    if x.device.type != "cuda":
        return False
    try:
        return x.device.index == torch.cuda.current_device()
    except RuntimeError:
        return False
