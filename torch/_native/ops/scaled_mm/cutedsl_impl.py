"""CuTeDSL MXFP6 override of ``aten::_scaled_mm_v2`` on CUDA.

It handles calls whose operands are ``torch.float6_e2m3fn_x4`` (MXFP6), which
aten has no kernel for, so it is unconditional: the native-op filters leave it
installed. It declares that dtype to the registry, so every other
``_scaled_mm_v2`` call stays in C++ and never reaches the Python router.
"""

import torch

from ... import cutedsl_utils as cu


_FP6 = torch.float6_e2m3fn_x4


def _cond(mat_a: torch.Tensor, mat_b: torch.Tensor, *args, **kwargs) -> bool:
    return mat_a.dtype == _FP6 or mat_b.dtype == _FP6


def _impl(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scale_a: list[torch.Tensor],
    recipe_a: list[int],
    swizzle_a: list[int],
    scale_b: list[torch.Tensor],
    recipe_b: list[int],
    swizzle_b: list[int],
    bias: torch.Tensor | None,
    out_dtype: torch.dtype | None,
    contraction_dim: list[int] = (),  # type: ignore[assignment]
    use_fast_accum: bool = False,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    # The structured C++ kernel this replaces ran _scaled_mm_v2's meta, so
    # check what the MXFP6 kernel's own validation does not.
    from torch.nn.functional import ScalingType, SwizzleType

    # Imported on the first MXFP6 call, so registration never loads CuTeDSL.
    from .mxfp6_kernel import mxfp6_scaled_mm

    if list(contraction_dim) not in ([], [1, 0], [-1, 0], [1, -2], [-1, -2]):
        raise ValueError("torch._scaled_mm_v2 only supports contraction_dim=(1, 0)")
    blockwise = [ScalingType.BlockWise1x32.value]
    swizzled = [SwizzleType.SWIZZLE_32_4_4.value]
    if not (
        len(scale_a) == 1
        and len(scale_b) == 1
        and list(recipe_a) == list(recipe_b) == blockwise
        and list(swizzle_a) == list(swizzle_b) == swizzled
    ):
        raise ValueError(
            "MXFP6 scaled_mm requires one BlockWise1x32 SWIZZLE_32_4_4 scale per operand"
        )
    if bias is not None:
        raise NotImplementedError("MXFP6 scaled_mm does not support bias")
    return mxfp6_scaled_mm(
        mat_a,
        mat_b,
        scale_a[0],
        scale_b[0],
        out_dtype if out_dtype is not None else mat_a.dtype,
        out=out,
    )


def register_to_dispatch() -> None:
    for op_symbol in ("_scaled_mm_v2", "_scaled_mm_v2.out"):
        cu.register_op_override(
            "aten",
            op_symbol,
            "CUDA",
            cond=_cond,
            impl=_impl,
            unconditional_override=True,
            dtypes=(_FP6,),
        )
