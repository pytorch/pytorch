import functools
from collections.abc import Sequence

import torch
from torch._vendor.packaging.version import Version
from torch.nn.functional import ScalingType, SwizzleType

from ... import cutedsl_utils as cu


_MIN_CUTEDSL_VERSION = Version("4.8.1")  # SM12x warp MMA atoms


@functools.cache
def _is_sm121(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device) == (12, 1)


@functools.cache
def _has_native_sm121() -> bool:
    # Match AT_CUDA_BUILD_SM121A; querying arch flags at import affects fork.
    return "sm_121a" in torch.cuda.get_arch_list()


def _eligible(
    self: torch.Tensor,
    mat2: torch.Tensor,
    scale_a: list[torch.Tensor],
    recipe_a: list[int],
    swizzle_a: list[int],
    scale_b: list[torch.Tensor],
    recipe_b: list[int],
    swizzle_b: list[int],
    offs: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    contraction_dim: Sequence[int] = (),
    use_fast_accum: bool = False,
) -> bool:
    if (
        not self.is_cuda
        or self.ndim != 2
        or mat2.ndim != 3
        or self.dtype != mat2.dtype
        or offs is None
        or bias is not None
        or use_fast_accum
        or out_dtype not in (None, torch.float32, torch.bfloat16)
        or (contraction_dim and tuple(contraction_dim) != (-1, -2))
        or len(scale_a) != 1
        or len(scale_b) != 1
    ):
        return False

    if self.dtype == torch.float4_e2m1fn_x2:
        recipe = ScalingType.BlockWise1x16.value
        scale_dtype = torch.float8_e4m3fn
        bytes_per_scale = 8
        k_alignment = 16
    elif self.dtype == torch.float8_e4m3fn:
        recipe = ScalingType.BlockWise1x32.value
        scale_dtype = torch.float8_e8m0fnu
        bytes_per_scale = k_alignment = 32
    else:
        return False

    sa, sb = scale_a[0], scale_b[0]
    # Check addresses only on real tensors, including Parameter weight scales.
    if any(
        type(t) not in (torch.Tensor, torch.nn.Parameter)
        or t.device != self.device
        or t.layout != torch.strided
        or t.is_neg()
        or torch._C._is_cow_tensor(t)
        for t in (self, mat2, sa, sb, offs)
    ):
        return False
    if _has_native_sm121():
        return False

    rows, packed_k = self.shape
    groups, b_k, cols = mat2.shape
    if (
        not (0 < rows <= 2**31 - 1 and 0 < groups <= 65535)
        or not (0 < cols <= 2**31 - 32)
        or cols % 16
        or b_k != packed_k
        or not (0 < packed_k <= 2**31 - 32)
        or packed_k % k_alignment
        or self.stride(1) != 1
        or self.stride(0) < packed_k
        or self.stride(0) % 16
        or mat2.stride(1) != 1
        or mat2.stride(2) < packed_k
        or mat2.stride(2) % 16
        or mat2.stride(0) % 16
        or self.storage_offset() % 4
        or mat2.storage_offset() % 4
        or offs.dtype != torch.int32
        or offs.shape != (groups,)
        or offs.stride(0) != 1
    ):
        return False

    scale_k = packed_k // bytes_per_scale
    unswizzled = ([], [SwizzleType.NO_SWIZZLE.value])
    if (
        not (recipe_a == recipe_b == [recipe])
        or swizzle_a not in unswizzled
        or swizzle_b not in unswizzled
        or sa.dtype != scale_dtype
        or sb.dtype != scale_dtype
        or sa.shape != (rows, scale_k)
        or sb.shape != (groups, cols, scale_k)
        or not (sa.is_contiguous() and sb.is_contiguous())
        or sa.stride(-1) != 1
        or sb.stride(-1) != 1
    ):
        return False

    # Dtype views require divisible storage offsets, but imported bases may still
    # be misaligned.
    return (
        _is_sm121(self.device)
        and self.const_data_ptr() % 16 == 0
        and mat2.const_data_ptr() % 16 == 0
        and offs.const_data_ptr() % 4 == 0
    )


def _impl(
    self: torch.Tensor,
    mat2: torch.Tensor,
    scale_a: list[torch.Tensor],
    recipe_a: list[int],
    swizzle_a: list[int],
    scale_b: list[torch.Tensor],
    recipe_b: list[int],
    swizzle_b: list[int],
    offs: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    contraction_dim: Sequence[int] = (),
    use_fast_accum: bool = False,
) -> torch.Tensor:
    from .cutedsl_kernel import launch

    if offs is None:
        raise AssertionError("ragged grouped GEMM requires offsets")
    with torch.cuda.device(self.device):
        out = torch.empty(
            (self.size(0), mat2.size(2)),
            dtype=out_dtype or torch.bfloat16,
            device=self.device,
        )
        launch(
            self,
            mat2,
            scale_a[0],
            scale_b[0],
            offs,
            out,
            nvfp4=self.dtype == torch.float4_e2m1fn_x2,
        )
    return out


def register_to_dispatch() -> None:
    # ATen handles .out resizing, overlap checks and padded output views.
    version = cu.runtime_version()
    if version is not None and version >= _MIN_CUTEDSL_VERSION:
        cu.register_op_override("aten", "_scaled_grouped_mm_v2", "CUDA", _eligible, _impl)
