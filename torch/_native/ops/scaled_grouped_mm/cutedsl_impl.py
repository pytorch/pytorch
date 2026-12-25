"""CuTeDSL override for SM90 DeepSeek FP8 grouped mm."""

import torch

from ... import cutedsl_utils as cu
from .group_meta import allocate_output, expected_out_size_stride
from .hopper_deepseek_kernel import run_deepseek_grouped_gemm
from .scaled_grouped_mm_deepseek import _should_use_cutedsl_scaled_grouped_mm_deepseek


def _cond(
    self,
    mat2,
    scale_a,
    recipe_a,
    swizzle_a,
    scale_b,
    recipe_b,
    swizzle_b,
    offs=None,
    bias=None,
    out_dtype=None,
    contraction_dim=(),
    use_fast_accum=False,
) -> bool:
    return _should_use_cutedsl_scaled_grouped_mm_deepseek(
        self,
        mat2,
        scale_a,
        recipe_a,
        swizzle_a,
        scale_b,
        recipe_b,
        swizzle_b,
        offs,
        bias,
        out_dtype,
        contraction_dim,
        use_fast_accum,
    )


def _out_cond(
    self,
    mat2,
    scale_a,
    recipe_a,
    swizzle_a,
    scale_b,
    recipe_b,
    swizzle_b,
    offs=None,
    bias=None,
    out_dtype=None,
    contraction_dim=(),
    use_fast_accum=False,
    *,
    out,
) -> bool:
    if not _cond(
        self,
        mat2,
        scale_a,
        recipe_a,
        swizzle_a,
        scale_b,
        recipe_b,
        swizzle_b,
        offs,
        bias,
        out_dtype,
        contraction_dim,
        use_fast_accum,
    ):
        return False
    if out.device != self.device or out.data_ptr() % 16 != 0:
        return False
    if out.dtype != torch.bfloat16:
        return False
    group_count = offs.size(0) if offs is not None and mat2.dim() == 2 else None
    size, stride = expected_out_size_stride(self, mat2, torch.bfloat16, group_count)
    return out.shape == size and out.stride() == stride


def _run(
    self,
    mat2,
    scale_a,
    scale_b,
    recipe_a: int,
    recipe_b: int,
    offs,
    out=None,
) -> torch.Tensor:
    if out is None:
        group_count = offs.size(0) if mat2.dim() == 2 else None
        out = allocate_output(self, mat2, torch.bfloat16, group_count)
    return run_deepseek_grouped_gemm(
        self, mat2, scale_a, scale_b, recipe_a, recipe_b, offs, out
    )


def _impl(
    self,
    mat2,
    scale_a,
    recipe_a,
    swizzle_a,
    scale_b,
    recipe_b,
    swizzle_b,
    offs=None,
    bias=None,
    out_dtype=None,
    contraction_dim=(),
    use_fast_accum=False,
) -> torch.Tensor:
    return _run(
        self,
        mat2,
        scale_a[0],
        scale_b[0],
        recipe_a[0],
        recipe_b[0],
        offs,
    )


def _out_impl(
    self,
    mat2,
    scale_a,
    recipe_a,
    swizzle_a,
    scale_b,
    recipe_b,
    swizzle_b,
    offs=None,
    bias=None,
    out_dtype=None,
    contraction_dim=(),
    use_fast_accum=False,
    *,
    out,
) -> torch.Tensor:
    return _run(
        self,
        mat2,
        scale_a[0],
        scale_b[0],
        recipe_a[0],
        recipe_b[0],
        offs,
        out=out,
    )


def register_to_dispatch() -> None:
    # From CUDA 13.4 on, ATen runs these recipes through cuBLASLt.
    cuda_version = torch.version.cuda
    if cuda_version and tuple(map(int, cuda_version.split(".")[:2])) >= (13, 4):
        return
    for op_symbol, cond, impl in (
        ("_scaled_grouped_mm_v2", _cond, _impl),
        ("_scaled_grouped_mm_v2.out", _out_cond, _out_impl),
    ):
        cu.register_op_override(
            "aten",
            op_symbol,
            "CUDA",
            cond=cond,
            impl=impl,
            allow_multiple_override=True,
        )
