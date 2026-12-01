import functools
import logging

import torch

from ... import triton_utils as tu
from ...triton.ptx_cvt import plan, PTX_ROUNDINGS, triton_version_is_sufficient


log = logging.getLogger(__name__)


@functools.cache
def _ccs(device_index: int) -> tuple[int]:
    major, minor = torch.cuda.get_device_capability(device_index)
    return (major * 10 + minor,)


def _cond(self, dtype, round, *, memory_format=None, out) -> bool:
    # Only what the ATen kernel would also accept, without its broadcasting,
    # resizing and overlap checks: the rest, errors included, stays there, as
    # do the conversions without instructions on this GPU (see plan).
    return (
        self.device.type == "cuda"
        and out.device == self.device
        and out.dtype == dtype
        and dtype != self.dtype
        and round in PTX_ROUNDINGS
        and out.shape == self.shape
        and self.numel() > 0
        # The kernel converts the elements in memory order: contiguous (also
        # with different strides in size-1 dims, and without dispatching the
        # check below), or dense with the same strides (e.g. transposed or
        # channels_last).
        and (
            (self.is_contiguous() and out.is_contiguous())
            or (
                out.stride() == self.stride()
                and torch.ops.aten.is_non_overlapping_and_dense.default(self)
            )
        )
        and not torch._C._overlaps(out, self)
        and plan(self.dtype, dtype, round, _ccs(self.get_device())) is not None
    )


def _impl(self, dtype, round, *, memory_format=None, out):
    from .triton_kernels import to_dtype_rounded

    device_index = self.get_device()
    with torch.accelerator.device_index(device_index):
        to_dtype_rounded(self, out, round, _ccs(device_index))
    return out


def register_to_dispatch() -> None:
    # The override wraps the ATen CUDA kernel, which other builds (e.g. XPU's)
    # lack, and plan only knows CUDA's compute capabilities: ROCm has no PTX,
    # but plan would take its architecture versions for them.
    if not torch.backends.cuda.is_built() or torch.version.hip is not None:
        return
    if not triton_version_is_sufficient():
        found = tu.runtime_version() or "none"
        log.info("not registered: needs Triton 3.8 or later, found %s", found)
        return
    tu.register_op_override(
        "aten", "_to_dtype_rounded.out", "CUDA", cond=_cond, impl=_impl
    )
