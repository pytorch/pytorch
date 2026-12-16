"""FlyDSL override for ATen's LayerNorm forward operator."""

# mypy: allow-untyped-defs

from __future__ import annotations

from typing import TYPE_CHECKING

from ... import flydsl_utils as fu
from .flydsl_rmsnorm_impl import _common_supported
from .flydsl_rmsnorm_utils import normalized_shape_1d


if TYPE_CHECKING:
    import torch


def _native_layer_norm_perf_wins(rows_m: int, n: int) -> bool:
    # Tuned on gfx950 (MI355X) for eager calls. A FlyDSL launch occupies the
    # host for about 17 us, twice an ATen one, so short calls stay on ATen.
    # These bounds admit shapes that gain 1.15x or more in float32, float16
    # and bfloat16. One measured shape inside them gains less: 16384 rows of
    # 1024 float32 elements, 1.09x.
    if n < 384:
        return rows_m >= 24576
    if n < 1536:
        return rows_m >= 16384
    if n < 4096:
        return rows_m >= 8192
    if n < 16384:
        return rows_m >= 4096
    if n < 24576:
        return rows_m >= 1024
    # 512 is the smallest row count measured and 65536 the widest row the
    # override takes. At 114688 the two are even from 2048 rows.
    return n <= 65536 and rows_m >= 512


def _native_layer_norm_cond(
    input: torch.Tensor,
    normalized_shape,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
) -> bool:
    n = normalized_shape_1d(normalized_shape)
    if n is None or n <= 0:
        return False
    # Reject on size before anything else: most declined calls fail the perf
    # gate. Guard n > 0 above so numel() // n never raises; the eager router
    # does not swallow cond exceptions.
    rows_m = input.numel() // n
    if not _native_layer_norm_perf_wins(rows_m, n):
        return False
    if not eps >= 0.0:
        return False
    if not _common_supported(input, n, weight):
        return False
    if bias is None:
        return False
    if not (
        bias.shape == (n,)
        and bias.dtype == input.dtype
        and bias.is_contiguous()
        and bias.get_device() == input.get_device()
    ):
        return False
    if not fu._fits_int32_buffer_span(rows_m, n, input.element_size()):
        return False
    return True


def _native_layer_norm_impl(
    input: torch.Tensor,
    normalized_shape,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # The predicate guarantees both are present. Keeping the check here makes
    # failures clear if the implementation is ever called directly.
    if weight is None or bias is None:
        raise RuntimeError("FlyDSL LayerNorm requires an explicit weight and bias")

    # Imported on first dispatch, not at module scope: the kernel module pulls
    # in flydsl, which must stay out of `import torch`.
    from .flydsl_layernorm_fwd import layernorm_fwd

    return layernorm_fwd(input, normalized_shape, weight, bias, float(eps))


def register_flydsl_layernorm_overrides() -> None:
    fu.register_op_override(
        "aten",
        "native_layer_norm",
        "CUDA",
        cond=_native_layer_norm_cond,
        impl=_native_layer_norm_impl,
    )
