"""FlyDSL overrides for ATen's internal fused RMSNorm forward and backward operators."""

# mypy: allow-untyped-defs

from __future__ import annotations

import torch

from ... import flydsl_utils as fu
from .flydsl_rmsnorm_utils import normalized_shape_1d, SUPPORTED_DTYPES


_SUPPORTED_ARCHES = ("gfx950",)


def _common_supported(
    input: torch.Tensor,
    n: int,
    weight: torch.Tensor | None,
) -> bool:
    """Cheap dispatcher predicate for inputs both directions support.

    Size and dtype checks come before device/arch: most declines are size
    misses, and arch is already memoized in ``_is_supported_arch``.
    """
    if n <= 0:
        return False
    if input.dtype not in SUPPORTED_DTYPES:
        return False
    if input.ndim < 1 or input.shape[-1] != n or input.numel() == 0:
        return False
    if not input.is_contiguous():
        return False
    if weight is None:
        return False
    if not (
        weight.shape == (n,) and weight.dtype == input.dtype and weight.is_contiguous()
    ):
        return False
    # Prefer is_cuda / get_device over building torch.device objects.
    if not input.is_cuda:
        return False
    device_index = input.get_device()
    if weight.get_device() != device_index:
        return False
    if not fu._is_supported_arch(device_index, _SUPPORTED_ARCHES):
        return False
    return True


def _fused_rms_norm_fwd_perf_wins(rows_m: int, n: int, itemsize: int) -> bool:
    if n < 4096:
        # Tuned on gfx950 (MI355X) for eager calls. A FlyDSL launch occupies
        # the host for about 14 us, twice an ATen one, so short calls stay on
        # ATen. These bounds admit shapes that gain 1.15x or more.
        if n <= 512:
            return rows_m >= 24576
        # float32 is left to ATen: for n a multiple of 4 it gains at most
        # 1.45x here and 1.1x in a training step.
        return itemsize == 2 and rows_m >= (8192 if n >= 2048 else 16384)
    # Tuned on gfx950 (MI355) at rows_m=2048. 114688 is the last N where all
    # three dtypes still beat aten (1.15x-1.19x)
    return (
        (4096 <= n < 8192 and rows_m >= 8192)
        or (8192 <= n < 16384 and rows_m >= 4096)
        or (16384 <= n <= 114688 and rows_m >= 2048)
    )


def _fused_rms_norm_cond(
    input: torch.Tensor,
    normalized_shape,
    weight: torch.Tensor | None,
    eps: float | None,
) -> bool:
    n = normalized_shape_1d(normalized_shape)
    if n is None or n <= 0:
        return False
    if eps is not None and not eps >= 0.0:
        return False
    # Reject on size before the rest of _common_supported: most declined calls
    # fail the perf gate. Guard n > 0 above so numel() // n never raises;
    # the eager router does not swallow cond exceptions.
    rows_m = input.numel() // n
    if not _fused_rms_norm_fwd_perf_wins(rows_m, n, input.element_size()):
        return False
    if not _common_supported(input, n, weight):
        return False
    if not fu._fits_int32_buffer_span(rows_m, n, input.element_size()):
        return False
    return True


def _fused_rms_norm_impl(
    input: torch.Tensor,
    normalized_shape,
    weight: torch.Tensor | None,
    eps: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # The predicate guarantees weight is present. Keeping the check here makes
    # failures clear if the implementation is ever called directly.
    if weight is None:
        raise RuntimeError("FlyDSL RMSNorm requires an explicit weight")
    if eps is None:
        # Match aten/src/ATen/native/cuda/layer_norm_kernel.cu
        eps = torch.finfo(torch.float32).eps

    # Imported on first dispatch, not at module scope: the kernel module pulls
    # in flydsl, which must stay out of `import torch`.
    from .flydsl_rmsnorm_fwd import rmsnorm_fwd

    return rmsnorm_fwd(input, normalized_shape, weight, float(eps))


def _fused_rms_norm_bwd_perf_wins(rows_m: int, n: int) -> bool:
    # Tuned on gfx950 (MI355X) for eager calls. A FlyDSL launch costs the host
    # more than an ATen one, so below 2**23 elements the two are about even.
    # Rows narrower than 1024 gain too little. Rows wider than 16384 stay on
    # ATen: they are measured at only a few sizes, and float32 is about even
    # by 32768.
    return 1024 <= n <= 16384 and rows_m * n >= (1 << 23)


def _fused_rms_norm_backward_cond(
    grad_out: torch.Tensor,
    input: torch.Tensor,
    normalized_shape,
    rstd: torch.Tensor,
    weight: torch.Tensor | None,
    output_mask,
) -> bool:
    n = normalized_shape_1d(normalized_shape)
    if n is None or n <= 0:
        return False
    # Size first, as in the forward: most declined calls fail the perf gate.
    rows_m = input.numel() // n
    if not _fused_rms_norm_bwd_perf_wins(rows_m, n):
        return False
    # The kernels always produce both gradients.
    if not (output_mask[0] and output_mask[1]):
        return False
    if not _common_supported(input, n, weight):
        return False
    # grad_out may be strided or expanded; the impl makes it contiguous, as
    # ATen does. rstd is read as M raw floats, so it must already be laid out
    # that way.
    device_index = input.get_device()
    if not (
        grad_out.shape == input.shape
        and grad_out.dtype == input.dtype
        and grad_out.get_device() == device_index
    ):
        return False
    if not (
        rstd.dtype == torch.float32
        and rstd.numel() == rows_m
        and rstd.is_contiguous()
        and rstd.get_device() == device_index
    ):
        return False
    if not fu._fits_int32_buffer_span(rows_m, n, input.element_size()):
        return False
    return True


def _fused_rms_norm_backward_impl(
    grad_out: torch.Tensor,
    input: torch.Tensor,
    normalized_shape,
    rstd: torch.Tensor,
    weight: torch.Tensor | None,
    output_mask,
) -> tuple[torch.Tensor, torch.Tensor]:
    if weight is None:
        raise RuntimeError("FlyDSL RMSNorm requires an explicit weight")

    # Imported on first dispatch, as in the forward.
    from .flydsl_rmsnorm_bwd import rmsnorm_bwd

    # contiguous() is a no-op unless grad_out is strided or expanded, which it
    # is after output.sum().backward().
    return rmsnorm_bwd(grad_out.contiguous(), input, normalized_shape, rstd, weight)


def register_flydsl_rmsnorm_overrides() -> None:
    fu.register_op_override(
        "aten",
        "_fused_rms_norm",
        "CUDA",
        cond=_fused_rms_norm_cond,
        impl=_fused_rms_norm_impl,
    )
    fu.register_op_override(
        "aten",
        "_fused_rms_norm_backward",
        "CUDA",
        cond=_fused_rms_norm_backward_cond,
        impl=_fused_rms_norm_backward_impl,
    )
