"""Input checks for the MXFP6 ``_scaled_mm_v2`` override.

Kept apart from the kernel module so a rejected call does not import QuACK or
CuTeDSL. They run on real tensors, when a call reaches the CUDA kernel; the
override replaces the structured kernel whose C++ meta would otherwise check
them in eager. The Python meta used under tracing checks only out_dtype and
bias for MXFP6, so a compiled graph raises these when it runs, as for fp8.
"""

import torch


def _scale_blocks(
    name: str, scale: torch.Tensor, rows: int, k: int, device: torch.device
) -> tuple[int, ...]:
    """QuACK's (ceil(rows/128), K/128, 32, 4, 4) blocks for a flat SWIZZLE_32_4_4 scale."""
    if scale.dtype != torch.float8_e8m0fnu or scale.device != device:
        raise ValueError(
            f"MXFP6 scaled_mm expected a float8_e8m0fnu {name} on {device}, "
            f"got {scale.dtype} on {scale.device}"
        )
    blocks = ((rows + 127) // 128, k // 128, 32, 4, 4)
    expected = blocks[0] * blocks[1] * 512
    if scale.numel() != expected:
        raise ValueError(
            f"MXFP6 scaled_mm expected {name} to have {expected} elements, "
            f"got {scale.numel()}"
        )
    if not scale.is_contiguous():
        raise ValueError(
            f"MXFP6 scaled_mm expected a contiguous {name}, got strides {scale.stride()}"
        )
    return blocks


def validate_mxfp6_scaled_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Check [M, K/4] x [K/4, N] float6_e2m3fn_x4 operands, their scales and ``out``.

    Returns each scale's QuACK block shape. Checks that need the device itself
    (architecture, pointer alignment) stay with the kernel.
    """
    if mat_a.dtype != torch.float6_e2m3fn_x4 or mat_b.dtype != mat_a.dtype:
        raise ValueError(
            "MXFP6 scaled_mm requires float6_e2m3fn_x4 operands, got "
            f"{mat_a.dtype} and {mat_b.dtype}"
        )
    if mat_a.dim() != 2 or mat_b.dim() != 2:
        raise ValueError(
            f"MXFP6 scaled_mm requires 2-D operands, got {mat_a.dim()}-D and "
            f"{mat_b.dim()}-D"
        )
    if mat_a.shape[1] != mat_b.shape[0]:
        raise ValueError(
            "MXFP6 scaled_mm requires [M, K/4] x [K/4, N] operands, got "
            f"{tuple(mat_a.shape)} and {tuple(mat_b.shape)}"
        )
    # An empty operand's strides are arbitrary.
    for operand, k_dim in ((mat_a, 1), (mat_b, 0)):
        if operand.numel() != 0 and operand.stride(k_dim) != 1:
            raise ValueError("MXFP6 scaled_mm requires operands contiguous along K")
    m, n, k = mat_a.shape[0], mat_b.shape[1], 4 * mat_a.shape[1]
    if k % 128 != 0:
        raise ValueError(f"MXFP6 scaled_mm requires K to be a multiple of 128, got {k}")
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"MXFP6 scaled_mm requires out_dtype bfloat16 or float32, got {out_dtype}"
        )
    device = mat_a.device
    if mat_b.device != device:
        raise ValueError(
            f"MXFP6 scaled_mm expected mat_b on {device}, got {mat_b.device}"
        )
    blocks = (
        _scale_blocks("scale_a", scale_a, m, k, device),
        _scale_blocks("scale_b", scale_b, n, k, device),
    )
    if out is not None and (out.dtype != out_dtype or out.device != device):
        raise ValueError(
            f"MXFP6 scaled_mm expected out to be {out_dtype} on {device}, "
            f"got {out.dtype} on {out.device}"
        )
    return blocks
