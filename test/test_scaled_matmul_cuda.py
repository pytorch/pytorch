# Owner(s): ["module: linear algebra"]

import contextlib
import importlib
import inspect
import json
import math
import re
import itertools
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

import torch


from torch.nn.functional import (
    grouped_mm,
    pad,
    scaled_addmm,
    scaled_addmm_,
    scaled_mm,
    scaled_grouped_mm,
    ScalingType,
    SwizzleType,
)
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.testing._internal.common_cuda import (
    IS_SM12X,
    IS_SM10X,
    IS_SM89,
    IS_SM90,
    _get_torch_cuda_version,
    _get_torch_rocm_version,
    evaluate_gfx_arch_within,
    mx_scale_swizzle,
    rocm_mx_swizzle,
    PLATFORM_SUPPORTS_CUBLASLT_FP8_GROUPED_GEMM,
    PLATFORM_SUPPORTS_CUBLASLT_FP32_BLOCK_GROUPED_GEMM,
    PLATFORM_SUPPORTS_CUBLASLT_MNK4,
    PLATFORM_SUPPORTS_FP8,
    PLATFORM_SUPPORTS_FP8_GROUPED_GEMM,
    PLATFORM_SUPPORTS_MX_GEMM,
    PLATFORM_SUPPORTS_MXFP8_GROUPED_GEMM,
    SM100OrLater,
    with_tf32_off,
)
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyAccelerator,
    onlyMPS,
    e4m3_type,
    e5m2_type,
    E4M3_MAX_POS,
    E5M2_MAX_POS,
    expectedFailureCUDA,
    skipCUDAIf,
    skipMPS,
    skipXPU,
    skipCUDAIfNotRocm,
)

from torch.testing._internal.common_xpu import Xe2_Or_Later
from torch.testing._internal.common_utils import (
    decorateIf,
    IS_WINDOWS,
    isRocmArchAnyOf,
    MI350_ARCH,
    MI450_ARCH,
    NAVI4_ARCH,
    NAVI_ARCH,
    parametrize,
    instantiate_parametrized_tests,
    subtest,
    random_matrix_with_scaled_reduction_dim,
    run_tests,
    runOnRocmArch,
    skipIfRocm,
    skipIfTorchDynamo,
    TEST_CUDA,
    HardwareClassification,
    TestCase,
    xfailIfNoAcceleratorTriton,
)
from torch.testing._internal.common_quantized import (
    _float32_to_float4_e2m1fn_x2,
    _floatx_unpacked_to_f32,
    ceil_div, to_blocked,
    to_mx_swizzled_gfx1250,
    to_mxfp,
    compute_error,
    data_to_nvfp4_scale,
    data_to_nvfp4_with_global_scale,
    from_blocked_format,
    generate_jagged_offs,
    pack_uint4,
    to_mnk4,
)
from torch._inductor.utils import infer_scale_swizzle


_IS_CUDA_SM8X = False

if TEST_CUDA:
    _IS_CUDA_SM8X = torch.cuda.get_device_capability(0)[0] == 8

f8_msg = "FP8 is only supported on H100+, SM 8.9 and MI300+, XPU and CPU devices"
f8_grouped_msg = "FP8 grouped is only supported on SM90 and MI300/MI350 devices"
mx_skip_msg = "MX gemm is only supported on CUDA capability 10.0+"
mxfp8_grouped_mm_skip_msg = "MXFP8 grouped GEMM is only supported when PyTorch is built with USE_MSLK=1 on SM100+"
HAS_CUTEDSL_SCALED_GROUPED_MM = bool(
    IS_SM10X and "_scaled_grouped_mm_v2" in torch.backends.python_native.get_dsl_operations("cutedsl")
)
skipIfNoCuteDSLScaledGroupedMM = unittest.skipIf(
    not HAS_CUTEDSL_SCALED_GROUPED_MM, "the CuTeDSL scaled grouped GEMM override is not active"
)
cublaslt_fp32_block_skip_msg = "cuBLASLt grouped FP32 block scaling requires SM90 and CUDA 13.4+"
cublaslt_grouped_mm_skip_msg = "cuBLASLt scaled grouped GEMM requires SM9.x/SM10.x/SM11.x with CUDA 13.4+"
cublaslt_mnk4_skip_msg = "cuBLASLt MNxK4 requires SM10.x/SM11.x with CUDA 13.4+ and cuBLASLt 13.8.1+"


def xfailIfNoFP8(fn):
    return expectedFailureCUDA(fn) if not PLATFORM_SUPPORTS_FP8 else fn


# avoid division by zero when calculating scale
EPS = 1e-12


def amax_to_scale(
    amax: torch.Tensor, float8_dtype: torch.dtype, orig_dtype: torch.dtype
):
    """ Converts the amax value of a tensor to the fp8 scale.
    Args:
        amax: The amax value of the tensor.
        float8_dtype: the float8 dtype.
        orig_dtype: The original dtype of the tensor.
    """
    scale = torch.empty_like(amax, dtype=torch.float32)
    if float8_dtype == e4m3_type:
        res = E4M3_MAX_POS / torch.clamp(amax, min=EPS)
    elif float8_dtype == e5m2_type:
        res = E5M2_MAX_POS / torch.clamp(amax, min=EPS)
    else:
        raise ValueError(f"Unsupported float8_dtype: {float8_dtype}")

    # Ensure the scale is representable in float16,
    # this helps when amax is small. We are assuming that we don't need
    # to care about this for float32/bfloat16
    if orig_dtype is torch.float16:
        res = torch.clamp(res, max=torch.finfo(torch.float16).max)

    scale.copy_(res)
    return scale

def tensor_to_scale(x: torch.Tensor, float8_dtype: torch.dtype, dim=None):
    if dim is None:
        amax = torch.max(torch.abs(x))
    else:
        amax = torch.max(torch.abs(x), dim=dim, keepdim=True).values

    return amax_to_scale(amax, float8_dtype, x.dtype)

def tensor_to_scale_block(
    x: torch.Tensor,
    float8_dtype: torch.dtype,
    block_outer: int,
    block_inner: int,
    scale_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.unflatten(1, (-1, block_inner)).unflatten(0, (-1, block_outer))
    amax = x.abs().amax(dim=[1, 3], keepdim=True).float()
    fp8_max = torch.finfo(float8_dtype).max
    scale = amax / fp8_max

    if scale_dtype == torch.float32:
        # Zero blocks: amax==0 => scale==0.  Set to 1 so x/scale = 0/1 = 0
        scale[amax == 0] = 1.
        x = (x / scale).to(float8_dtype)
    elif scale_dtype == torch.float8_e8m0fnu:
        # Reuse data_to_mx_scale()'s scale derivation.
        outer_blocks, inner_blocks = x.shape[0], x.shape[2]
        block_size = block_outer * block_inner
        x_for_scale = x.permute(0, 2, 1, 3).reshape(-1, block_size)
        scale = data_to_mx_scale(x_for_scale, block_size, "fp8")
        scale = scale.reshape(outer_blocks, inner_blocks, 1, 1).permute(0, 2, 1, 3)
        x = (x / scale.float()).clamp(min=-fp8_max, max=fp8_max).to(float8_dtype)
    else:
        raise ValueError(f"Unsupported scale_dtype: {scale_dtype}")

    x = x.flatten(2, 3).flatten(0, 1)
    scale = scale.flatten(2, 3).flatten(0, 1)
    return x, scale

def hp_from_128x128(x_lp, x_scale):
    orig_shape = x_lp.shape
    M, K = orig_shape
    x_lp = x_lp.view(M // 128, 128, K // 128, 128)
    x_scale_fp = x_scale.to(torch.float).unsqueeze(1).unsqueeze(-1)
    x_hp = x_lp.to(torch.float32) * x_scale_fp
    return x_hp.reshape(orig_shape).to(torch.bfloat16)

def hp_to_128x128(x, x_scale):
    orig_shape = x.shape
    M, K = orig_shape
    x = x.view(M // 128, 128, K // 128, 128)
    x_scale_fp = x_scale.to(torch.float).unsqueeze(1).unsqueeze(-1)
    x_lp = x / x_scale_fp

    return x_lp.reshape(orig_shape).to(torch.float8_e4m3fn)

def hp_from_1x128(x_lp, x_scale):
    orig_shape = x_lp.shape
    x_lp = x_lp.reshape(x_lp.shape[0], x_lp.shape[-1] // 128, 128)
    x_hp = x_lp.to(torch.float32)
    x_hp = x_hp * x_scale.to(torch.float).unsqueeze(-1)
    return x_hp.reshape(orig_shape).to(torch.bfloat16)

def hp_to_1x128(x, x_scale):
    orig_shape = x.shape
    x = x.reshape(x.shape[0], x.shape[-1] // 128, 128)
    x_lp = x / x_scale.to(torch.float).unsqueeze(-1)
    return x_lp.reshape(orig_shape).to(torch.float8_e4m3fn)


# cublas requires specific padding for 128x128 scales, see:
# https://docs.nvidia.com/cuda/cublas/#element-1d-and-128x128-2d-block-scaling-for-fp8-data-types
# Notably L  = ceil_div(K, 128),
#         L4 = round_up(L, 4),
# and then for A/B the shape must be
# scale: [L4, ceil_div({M,N}, 128) and K/L/L4-major in memory.
#
# This routine pads L -> L4
def _pad_128x128_scales(scale: torch.Tensor) -> (torch.Tensor, int):
    # scale is either [L4, ceil_div(M, 128)] or [L4, ceil_div(N, 128)], stride: [1, L4]
    # However, we get passed it as [ceil_div(M, 128), L] or [ceil_div(N, 128), L]
    # so check inner dim % 4, and pad if necessary
    pad_amount = scale.shape[-1] % 4

    if pad_amount == 0:
        return scale, 0
    else:
        pad_amount = 4 - pad_amount
        return pad(scale, (0, pad_amount), "constant", 0), pad_amount


def round_up(x: int, y: int) -> int:
    return ((x + y - 1) // y) * y


def is_gfx1250_family() -> bool:
    return evaluate_gfx_arch_within(["gfx1250", "gfx1250-strict"])


def rocm_nvfp4_supported() -> bool:
    if not torch.version.hip:
        return False
    return is_gfx1250_family() and _get_torch_rocm_version() >= (10, 0)


def mx_swizzle_for(device, mat_dtype) -> SwizzleType:
    """Swizzle request for block scales of `mat_dtype` on this device.

    gfx950 takes either ROCm layout, so tests have to name the one they built
    instead of relying on `infer_scale_swizzle`, whose element counts do not
    distinguish the two where their paddings coincide.
    """
    if not torch.version.hip and "xpu" not in device and "mps" not in device:
        return SwizzleType.SWIZZLE_32_4_4
    if torch.version.hip and is_gfx1250_family() and rocm_mx_swizzle(mat_dtype):
        return SwizzleType.SWIZZLE_128
    return SwizzleType.SWIZZLE_32_8 if rocm_mx_swizzle(mat_dtype) else SwizzleType.NO_SWIZZLE


wrap: bool = True

def scaled_mm_wrap(
    a,
    b,
    scale_a,
    scale_b,
    scale_recipe_a=None,
    scale_recipe_b=None,
    swizzle_a=SwizzleType.NO_SWIZZLE,
    swizzle_b=SwizzleType.NO_SWIZZLE,
    scale_result=None,
    out_dtype=torch.bfloat16,
    use_fast_accum=False,
    bias=None,
    wrap_v2=wrap,
):
    if not wrap_v2:
        return torch._scaled_mm(
            a,
            b,
            scale_a,
            scale_b,
            scale_result=scale_result,
            out_dtype=out_dtype,
            bias=bias,
            use_fast_accum=use_fast_accum,
        )
    else:
        # infer scalingtype and swizzle from scales
        if scale_recipe_a is None:
            scale_recipe_a, swizzle_a = infer_scale_swizzle(a, scale_a)
        if scale_recipe_b is None:
            scale_recipe_b, swizzle_b = infer_scale_swizzle(b, scale_b)

        out = scaled_mm(
            a,
            b,
            scale_a,
            scale_recipe_a,
            scale_b,
            scale_recipe_b,
            swizzle_a=swizzle_a,
            swizzle_b=swizzle_b,
            bias=bias,
            output_dtype=out_dtype,
            use_fast_accum=use_fast_accum,
        )
        return out


def _as_int_list(v):
    # Mirror functional._enum_list_as_int_list: flatten scalar-or-list of enums
    # into the int list the raw aten op expects.
    if v is None:
        return []
    if not isinstance(v, list):
        v = [v]
    return [vi.value for vi in v]


def scaled_grouped_mm_wrap(
    a,
    b,
    scale_a,
    scale_b,
    scale_recipe_a,
    scale_recipe_b,
    swizzle_a=SwizzleType.NO_SWIZZLE,
    swizzle_b=SwizzleType.NO_SWIZZLE,
    scale_result=None,
    out_dtype=torch.bfloat16,
    use_fast_accum=False,
    offs=None,
    bias=None,
    wrap_v2=True,
    out=None,
):
    if not wrap_v2:
        return torch._scaled_grouped_mm(
            a,
            b,
            scale_a,
            scale_b,
            out_dtype=out_dtype,
            bias=bias,
            offs=offs,
            use_fast_accum=use_fast_accum)
    elif out is not None:
        # Exercise the structured `.out` overload directly: the Python functional
        # frontend doesn't expose out=, so call the raw aten op with int recipes.
        scale_a = scale_a if isinstance(scale_a, list) else [scale_a]
        scale_b = scale_b if isinstance(scale_b, list) else [scale_b]
        return torch.ops.aten._scaled_grouped_mm_v2(
            a,
            b,
            scale_a,
            _as_int_list(scale_recipe_a),
            _as_int_list(swizzle_a),
            scale_b,
            _as_int_list(scale_recipe_b),
            _as_int_list(swizzle_b),
            offs=offs,
            bias=bias,
            out_dtype=out_dtype,
            use_fast_accum=use_fast_accum,
            out=out)
    else:
        return scaled_grouped_mm(
            a,
            b,
            scale_a,
            scale_recipe_a,
            scale_b,
            scale_recipe_b,
            swizzle_a=swizzle_a,
            swizzle_b=swizzle_b,
            offs=offs,
            bias=bias,
            output_dtype=out_dtype,
            use_fast_accum=use_fast_accum)


def mm_float8_emulated(x, x_scale, y, y_scale, out_dtype, bias: torch.Tensor | None = None) -> torch.Tensor:
    # naive implementation: dq -> op -> q
    x_fp32 = x.to(torch.float) / x_scale
    y_fp32 = y.to(torch.float) / y_scale
    out_fp32 = torch.mm(x_fp32, y_fp32)
    if bias is not None:
        out_fp32 += bias.to(torch.float)

    return out_fp32.to(out_dtype)

def mm_float8_emulated_block(x, x_scale, y, y_scale, out_dtype) -> torch.Tensor:
    x = x.unflatten(1, (x_scale.shape[1], -1)).unflatten(0, (x_scale.shape[0], -1))
    y = y.unflatten(1, (y_scale.shape[1], -1)).unflatten(0, (y_scale.shape[0], -1))
    x_fp32 = x.to(torch.float) * x_scale.to(torch.float)[:, None, :, None]
    y_fp32 = y.to(torch.float) * y_scale.to(torch.float)[:, None, :, None]
    x_fp32 = x_fp32.flatten(2, 3).flatten(0, 1)
    y_fp32 = y_fp32.flatten(2, 3).flatten(0, 1)
    out_fp32 = torch.mm(x_fp32, y_fp32)

    return out_fp32.to(out_dtype)

def addmm_float8_unwrapped(
    a_data: torch.Tensor,
    a_scale: torch.Tensor,
    b_data: torch.Tensor,
    b_scale: torch.tensor,
    output_dtype: torch.dtype,
    output_scale: torch.Tensor | None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    a_inverse_scale = a_scale.reciprocal()
    b_inverse_scale = b_scale.reciprocal()
    if output_dtype == torch.float32 and bias is not None:
        # Bias is not supported by _scaled_mm when output is fp32
        output = scaled_mm_wrap(
            a_data,
            b_data,
            scale_a=a_inverse_scale,
            scale_b=b_inverse_scale,
            scale_result=output_scale,
            out_dtype=output_dtype,
        )
        output += bias
        return output
    output = scaled_mm_wrap(
        a_data,
        b_data,
        bias=bias,
        scale_a=a_inverse_scale,
        scale_b=b_inverse_scale,
        scale_result=output_scale,
        out_dtype=output_dtype,
    )
    return output

def to_fp8_saturated(
    x: torch.Tensor,
    fp8_dtype: torch.dtype
):
    if fp8_dtype == e4m3_type:
        x = x.clamp(min=-1 * E4M3_MAX_POS, max=E4M3_MAX_POS)
    elif fp8_dtype == e5m2_type:
        x = x.clamp(min=-1 * E5M2_MAX_POS, max=E5M2_MAX_POS)
    else:
        raise ValueError(f"to_fp8_saturated(): Unsupported fp8_dtype: {fp8_dtype}")

    return x.to(fp8_dtype)


def tensorwise_scaled_mm_args(
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    ScalingType,
    torch.Tensor,
    ScalingType,
]:
    """Pack operands for the tensorwise scaled-matmul APIs."""
    return (
        mat1,
        mat2,
        scale_a,
        ScalingType.TensorWise,
        scale_b,
        ScalingType.TensorWise,
    )


def make_tensorwise_scaled_addmm_inputs(
    m: int,
    n: int,
    k: int,
    device: str,
    output_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create scaled-addmm operands and their tensorwise decoding scales."""
    input = torch.randn(m, n, device=device, dtype=output_dtype)
    mat1_hp = torch.randn(m, k, device=device, dtype=torch.float32)
    mat2_hp = torch.randn(n, k, device=device, dtype=torch.float32)
    quant_scale_a = tensor_to_scale(mat1_hp, e4m3_type).float()
    quant_scale_b = tensor_to_scale(mat2_hp, e4m3_type).float()
    mat1 = to_fp8_saturated(mat1_hp * quant_scale_a, e4m3_type)
    mat2 = to_fp8_saturated(mat2_hp * quant_scale_b, e4m3_type).t()
    return (
        input,
        mat1,
        mat2,
        quant_scale_a.reciprocal(),
        quant_scale_b.reciprocal(),
    )


def make_cublas_block_scale(
    recipe: ScalingType, outer: int, k: int, device: str
) -> torch.Tensor:
    """Create an all-ones scale with the layout required by a cuBLAS block recipe."""
    shape = (
        (k // 128, outer)
        if recipe == ScalingType.BlockWise1x128
        else (outer // 128, round_up(k // 128, 4))
    )
    return torch.ones(shape, device=device).t()


# largest power of 2 representable in `torch.float8_e4m3fn`
F8E4M3_LARGEST_POW2 = 8
# largest power of 2 representable in `torch.float4_e2m1fn_x2`
FP4E2M1FN_LARGEST_POW2 = 2.0
# max value of `torch.float8_e4m3fn` (448)
F8E4M3_MAX_VAL = torch.finfo(torch.float8_e4m3fn).max
# exponent bias of `torch.float8_e8m0fnu`
F8E8M0_EXP_BIAS = 127
# exponent and mantissa bits of `torch.float4_e2m1fn_x2`
FP4_EBITS, FP4_MBITS = 2, 1
FP4_MAX_VAL = 6.0

def data_to_mx_scale(x, block_size, recipe):
    # simple implementation of https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
    # section 6.3, not all edge cases (such as NaN) are handled/tested
    if recipe in ("mxfp8", "fp8"):
        largest_pow2 = F8E4M3_LARGEST_POW2
    elif recipe == "mxfp4":
        largest_pow2 = FP4E2M1FN_LARGEST_POW2
    else:
        raise ValueError(f"data_to_mx_scale(): Unsupported mx recipe: {recipe}")
    orig_shape = x.shape
    x = x.reshape(-1, block_size)
    max_abs = torch.amax(torch.abs(x), 1)
    largest_p2_lt_max_abs = torch.floor(torch.log2(max_abs))
    scale_e8m0_unbiased = largest_p2_lt_max_abs - largest_pow2
    scale_e8m0_unbiased = torch.clamp(scale_e8m0_unbiased, -1 * F8E8M0_EXP_BIAS, F8E8M0_EXP_BIAS)
    scale_e8m0_biased = scale_e8m0_unbiased + F8E8M0_EXP_BIAS
    scale_e8m0_biased = scale_e8m0_biased.to(torch.uint8)
    scale_e8m0_biased = scale_e8m0_biased.view(torch.float8_e8m0fnu)
    return scale_e8m0_biased.reshape(orig_shape[0], -1)


def _convert_to_nvfp4_with_hp_ref(t):
    # Convert a tensor to nvfp4, returning:
    #   t_hp : reconstructed bf16 version of t_lp
    #   t_lp : nvfp4 tensor (2x elements packed into uint8)
    #   t_scale: e4m3 block-wise scaling factors (non-swizzled)
    #   t_global_scale: fp32 tensor-wise global scaling factor
    t_lp, t_scale, t_global_scale = data_to_nvfp4_with_global_scale(
        t,
        16,
    )
    t_hp = from_blocked_format(t_lp, t_scale, blocksize=16) * t_global_scale

    return t_hp, t_lp, t_scale, t_global_scale

def _convert_to_mxfp4_with_hp_ref(t):
    # Convert a tensor to mxfp4, returning:
    #   t_hp : reconstructed bf16 version of t_lp
    #   t_lp : fp4 tensor (2x elements packed into uint8)
    #   t_scale: fp8_e8m0 block-wise scaling factors (non-swizzled)
    t_scale, t_lp = to_mxfp(t, format="mxfp4")
    t_hp = from_blocked_format(t_lp, t_scale, blocksize=32)

    return t_hp, t_lp, t_scale

def _convert_to_mxfp8_with_hp_ref(t):
    # Convert a tensor to mxfp8, returning:
    #   t_hp : reconstructed bf16 version of t_lp
    #   t_lp : fp8_e4m3 tensor
    #   t_scale: fp8_e8m0 block-wise scaling factors (non-swizzled)
    t_scale, t_lp = to_mxfp(t, format="mxfp8")
    t_hp = from_blocked_format(t_lp, t_scale, blocksize=32)

    return t_hp, t_lp, t_scale

def _2d_grouped_tensor_to_blocked_scaled(t, MN, G, offs, format='mxfp8'):
    # Convert scales to blocked format. either mxfp8 or nvfp4
    th_list = []
    t_list = []
    t_blocked_scale_list = []
    t_global_scale_list = []

    def round_up(x: int, y: int) -> int:
        return ((x + y - 1) // y) * y

    for group_idx in range(G):
        # to_mxfp8 per group
        prev_group_end_offset = (
            0 if group_idx == 0 else offs[group_idx - 1]
        )
        curr_group_end_offset = offs[group_idx]
        group_size = curr_group_end_offset - prev_group_end_offset
        if group_size > 0:
            t_slice = t[
                :, prev_group_end_offset:curr_group_end_offset
            ].contiguous()  # (M, K_group)
            if format == 'mxfp8':
                th_slice, tq_slice, t_scale_slice = _convert_to_mxfp8_with_hp_ref(t_slice)
            elif format == 'nvfp4':
                th_slice, tq_slice, t_scale_slice, tq_global = _convert_to_nvfp4_with_hp_ref(
                    t_slice,
                )
                t_global_scale_list.append(tq_global)
            elif format == 'mxfp4':
                th_slice, tq_slice, t_scale_slice = _convert_to_mxfp4_with_hp_ref(t_slice)
            else:
                raise ValueError(f'format must be mxfp8|nvfp4, got "{format}"')
            t_list.append(tq_slice)
            th_list.append(th_slice)

            # Convert scales to blocked format.
            if torch.version.cuda:
                t_scale_slice = to_blocked(
                    t_scale_slice
                )  # (round_up(M, 128), round_up(K_group//32, 4))
            t_blocked_scale_list.append(t_scale_slice)
        elif format == 'nvfp4':
            t_global_scale_list.append(torch.ones((), dtype=torch.float32, device=t.device))

    # Assemble the full XQ and WQ
    tq = torch.cat(t_list, dim=1).contiguous()
    th = torch.cat(th_list, dim=1).contiguous()

    # Combine all XQ groups blocked scales into one tensor.
    if torch.version.cuda:
        t_blocked_scales = torch.cat(t_blocked_scale_list, dim=0)
        MN_rounded = round_up(MN, 128)
        t_blocked_scales = t_blocked_scales.reshape(MN_rounded, -1)
    else:
        # Unswizzled (MN, total_K // block) scales, each group's blocks following the previous group's
        t_blocked_scales = torch.cat(t_blocked_scale_list, dim=1).contiguous()

    # Global scales only exist for nvfp4
    t_global_scales = None
    if len(t_global_scale_list) > 0:
        t_global_scales = torch.stack(t_global_scale_list)

    return th, tq, t_blocked_scales, t_global_scales

def _copy_to_end_of_device_mapping(t):
    # Places a copy of `t` so that it ends exactly where a VMM mapping ends, with
    # the following page reserved but unmapped, so any read past `t` faults.
    from torch.cuda._utils import _check_cuda_bindings_driver as check, _HAS_CUDA_BINDINGS

    if not _HAS_CUDA_BINDINGS:
        raise unittest.SkipTest("cuda.bindings is required")
    from cuda.bindings import driver

    nbytes = t.numel() * t.element_size()
    prop = driver.CUmemAllocationProp()
    prop.type = driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = t.device.index
    granularity = check(driver.cuMemGetAllocationGranularity(
        prop, driver.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
    ))
    mapped = -(-nbytes // granularity) * granularity
    with contextlib.ExitStack() as cleanup:
        base = int(check(driver.cuMemAddressReserve(mapped + granularity, granularity, 0, 0)))
        cleanup.callback(lambda: check(driver.cuMemAddressFree(base, mapped + granularity)))
        handle = check(driver.cuMemCreate(mapped, prop, 0))
        cleanup.callback(lambda: check(driver.cuMemRelease(handle)))
        check(driver.cuMemMap(base, mapped, 0, handle, 0))
        cleanup.callback(lambda: check(driver.cuMemUnmap(base, mapped)))
        access = driver.CUmemAccessDesc()
        access.location = prop.location
        access.flags = driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        check(driver.cuMemSetAccess(base, mapped, [access], 1))

        class _CudaArray:
            __cuda_array_interface__ = {
                "shape": (nbytes,), "typestr": "|u1", "data": (base + mapped - nbytes, False), "version": 3,
            }

        guarded = torch.as_tensor(_CudaArray(), device=t.device)
        cleanup.callback(torch.cuda.synchronize, t.device)
        guarded.copy_(t.contiguous().view(-1).view(torch.uint8))
        release = cleanup.pop_all().close

    return guarded.view(t.dtype).view(t.shape), release


def _zero_mxfp8_2d_3d_inputs(G, M, N, K, device):
    # Correctly shaped mxfp8 2d-3d inputs with zero data, for validation tests.
    offs = torch.arange(1, G + 1, dtype=torch.int32, device=device) * (M // G)
    scale_a_rows = G * ((M // G + 127) // 128 * 128)
    scale_cols = (K // 32 + 3) // 4 * 4
    # ATen wants 16-byte row strides even for K=0.
    xq = torch.zeros((M, max(K, 16)), dtype=torch.float8_e4m3fn, device=device)[:, :K]
    wq = torch.zeros((G, N, max(K, 16)), dtype=torch.float8_e4m3fn, device=device)[..., :K]
    xs = torch.zeros((scale_a_rows, scale_cols), dtype=torch.float8_e8m0fnu, device=device)
    ws = torch.zeros((G, scale_cols * ((N + 127) // 128 * 128)), dtype=torch.float8_e8m0fnu, device=device)
    return xq, wq, xs, ws, offs


def _zero_mxfp8_2d_2d_inputs(G, M, N, K, device):
    offs = torch.arange(1, G + 1, dtype=torch.int32, device=device) * (K // G)
    scale_cols = G * ((K // G // 32 + 3) // 4 * 4)
    # ATen wants 16-byte row strides even for K=0.
    xq = torch.zeros((M, max(K, 16)), dtype=torch.float8_e4m3fn, device=device)[:, :K]
    wq = torch.zeros((N, max(K, 16)), dtype=torch.float8_e4m3fn, device=device)[..., :K]
    xs = torch.zeros(((M + 127) // 128 * 128, scale_cols), dtype=torch.float8_e8m0fnu, device=device)
    ws = torch.zeros(((N + 127) // 128 * 128, scale_cols), dtype=torch.float8_e8m0fnu, device=device)
    return xq, wq, xs, ws, offs


def _mxfp8_scaled_grouped_mm(xq, wq, xs, ws, offs):
    recipe = [ScalingType.BlockWise1x32]
    swizzle = [SwizzleType.SWIZZLE_32_4_4]
    return scaled_grouped_mm(
        xq, wq.transpose(-2, -1), [xs], recipe, [ws], recipe,
        swizzle_a=swizzle, swizzle_b=swizzle, offs=offs, output_dtype=torch.bfloat16,
    )


def _build_scaled_grouped_mm_kwargs(scale_a, scale_b, offs, format):
    # Build some standard args that are wordy
    swizzle = SwizzleType.NO_SWIZZLE
    if torch.version.cuda:
        swizzle = SwizzleType.SWIZZLE_32_4_4

    kwargs = {
        'mxfp8': {
            'scale_a': scale_a,
            'scale_b': scale_b,
            'scale_recipe_a': ScalingType.BlockWise1x32,
            'scale_recipe_b': ScalingType.BlockWise1x32,
            'swizzle_a': swizzle,
            'swizzle_b': swizzle,
            'offs': offs,  # (G,)
            'out_dtype': torch.bfloat16,
            'wrap_v2': True,
        },
        'nvfp4': {
            'scale_a': scale_a,
            'scale_b': scale_b,
            'scale_recipe_a': [ScalingType.BlockWise1x16, ScalingType.TensorWise],
            'scale_recipe_b': [ScalingType.BlockWise1x16, ScalingType.TensorWise],
            'swizzle_a': swizzle,
            'swizzle_b': swizzle,
            'offs': offs,  # (G,)
            'out_dtype': torch.bfloat16,
            'wrap_v2': True,
        },
    }
    # MXFP4 is exactly the same setup as mxfp8
    kwargs['mxfp4'] = kwargs['mxfp8']
    return kwargs[format]


def combine_grouped_gemm_values(values, cat_dim):
    dtype = values[0].dtype
    if dtype == torch.float8_e8m0fnu:
        values = [value.view(torch.uint8) for value in values]
    result = torch.stack(values) if cat_dim is None else torch.cat(values, dim=cat_dim)
    return result.view(dtype)


def make_grouped_gemm_inputs(
    op, group_m, group_n, group_k, make_a, make_b, device, *, padded=False
):
    layouts = {
        "2d/2d": (1, 1, None, group_k),
        "2d/3d": (0, None, 0, group_m),
        "3d/2d": (None, 0, 1, group_n),
        "3d/3d": (None, None, None, None),
    }
    if op not in layouts:
        raise ValueError(f"unsupported grouped GEMM layout: {op}")
    a_cat, b_cat, out_cat, offset_sizes = layouts[op]

    def make_operand(make, outer_sizes, cat_dim):
        groups = [make(group, outer, k) for group, (outer, k) in enumerate(zip(outer_sizes, group_k))]
        # The first callback result is the operand; the rest are scale buffers.
        aux_cat = None if cat_dim is None else 0
        combined = tuple(
            combine_grouped_gemm_values(list(items), cat_dim if index == 0 else aux_cat)
            for index, items in enumerate(zip(*groups))
        )
        if padded:
            value = combined[0]
            shape = list(value.shape)
            shape[-1] *= 2
            if value.dim() == 3:
                shape[0] *= 2
            storage = torch.empty(shape, device=value.device, dtype=value.dtype)
            view = storage[..., :value.size(-1)]
            if value.dim() == 3:
                view = view[::2]
            view.copy_(value)
            combined = (view, *combined[1:])
        return combined, groups

    a, a_groups = make_operand(make_a, group_m, a_cat)
    b_t, b_groups = make_operand(make_b, group_n, b_cat)
    offs = None
    if offset_sizes is not None:
        offs = torch.tensor(offset_sizes, device=device, dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
    return a, b_t, offs, out_cat, a_groups, b_groups


class _TestFP8MatmulMixin:

    def assert_scaled_addmm_inplace(self, input, expected, args, **kwargs):
        """Check the identity, storage, version, and value contract."""
        data_ptr = input.data_ptr()
        version = input._version
        returned = scaled_addmm_(input, *args, **kwargs)
        self.assertIs(returned, input)
        self.assertEqual(input.data_ptr(), data_ptr)
        self.assertEqual(input._version, version + 1)
        self.assertEqual(input, expected, atol=5e-2, rtol=5e-2)

    def assert_scaled_addmm_cudagraph(self, input, expected, args, **kwargs):
        """Check in-place scaled-addmm capture and replay."""
        device = input.device
        device_mod = torch.get_device_module(device)
        for _ in range(3):
            scaled_addmm_(input.clone(), *args, **kwargs)
        device_mod.synchronize(device)

        captured_input = input.clone()
        data_ptr = captured_input.data_ptr()
        if device.type == "xpu":
            stream = torch.Stream(device=device)
            graph = torch.accelerator.Graph()
            with stream, graph:
                captured_output = scaled_addmm_(captured_input, *args, **kwargs)
            torch.accelerator.current_stream(device).wait_stream(stream)
        else:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured_output = scaled_addmm_(captured_input, *args, **kwargs)
        captured_input.copy_(input)
        graph.replay()
        device_mod.synchronize(device)

        self.assertIs(captured_output, captured_input)
        self.assertEqual(captured_input.data_ptr(), data_ptr)
        self.assertEqual(captured_input, expected, atol=5e-2, rtol=5e-2)

    @contextlib.contextmanager
    def _assert_runs_cutedsl(self):
        # Registration alone does not prove it: the override can decline and fall back to ATen.
        module = importlib.import_module("torch._native.ops.scaled_grouped_mm.scaled_grouped_mm_blockscaled")
        impl = module.scaled_grouped_mm_blockscaled
        with unittest.mock.patch.object(module, "scaled_grouped_mm_blockscaled", wraps=impl) as spy:
            yield
        spy.assert_called()

    def _assert_device_assert_fires(self, code, expected, device):
        # A failed device assert ends the process, so run in a new one.
        code = "\n".join([
            "import torch",
            "from torch.nn.functional import scaled_grouped_mm, ScalingType, SwizzleType",
            code.replace("DEVICE", repr(device)),
            "torch.cuda.synchronize()",
            "raise SystemExit('device assert did not fire')",
        ])
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
        self.assertNotEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertNotIn("device assert did not fire", proc.stderr)
        self.assertIn(expected, proc.stdout + proc.stderr)

    def _run_scaled_grouped_mm_2d_2d(self, G, M, N, K, format, use_out, device, input_group_end_offsets, compare_cpp):
        torch.manual_seed(42)

        total_K = K  # Alias for clarity, communicating this consists of several groups along this dim
        X = torch.randn((M, total_K), dtype=torch.bfloat16, device=device) * 0.1
        W = torch.randn((N, total_K), dtype=torch.bfloat16, device=device) * 0.01

        xh, xq, x_blocked_scales, x_global_scales = _2d_grouped_tensor_to_blocked_scaled(
            X, M, G, input_group_end_offsets, format=format
        )
        wh, wq, w_blocked_scales, w_global_scales = _2d_grouped_tensor_to_blocked_scaled(
            W, N, G, input_group_end_offsets, format=format
        )

        if format in ["mxfp4", "mxfp8"]:
            kwargs = _build_scaled_grouped_mm_kwargs(
                x_blocked_scales,
                w_blocked_scales,
                input_group_end_offsets,
                format,
            )
        elif format == "nvfp4":
            kwargs = _build_scaled_grouped_mm_kwargs(
                [x_blocked_scales, x_global_scales],
                [w_blocked_scales, w_global_scales],
                input_group_end_offsets,
                format,
            )
        else:
            raise ValueError(f'format must be mxfp8|nvfp4|mxfp4, got "{format}"')

        if format == 'nvfp4':
            if x_global_scales.numel() != w_global_scales.numel():
                raise AssertionError(f"scale numel mismatch: {x_global_scales.numel()} != {w_global_scales.numel()}")
            if x_global_scales.numel() != G:
                raise AssertionError(f"scale numel should be {G}, got {x_global_scales.numel()}")

        # When requested, route through the structured `.out` overload so the
        # correctness assertion below also covers the out= path.
        if use_out:
            kwargs["out"] = torch.empty(
                (G, M, N), dtype=torch.bfloat16, device=device
            )

        # Compute mxfp8 grouped mm output
        y_lp = scaled_grouped_mm_wrap(
            xq,
            wq.transpose(-2, -1),
            **kwargs,
        )
        compare_cpp = compare_cpp and HAS_CUTEDSL_SCALED_GROUPED_MM
        if compare_cpp:
            cpp_kwargs = {**kwargs, "out": torch.empty_like(kwargs["out"])} if use_out else kwargs
            with torch.backends.python_native.operations_disabled("_scaled_grouped_mm_v2", "_scaled_grouped_mm_v2.out"):
                y_cpp = scaled_grouped_mm_wrap(xq, wq.transpose(-2, -1), **cpp_kwargs)

        if use_out:
            self.assertEqual(y_lp.data_ptr(), kwargs["out"].data_ptr())

        # bf16 reference output
        y_bf16 = grouped_mm(
            # Note: Reference result should be on reconstructed, not original values.
            #       as-in float(fp4(t)) not t itself.
            xh, wh.t(), offs=input_group_end_offsets, out_dtype=torch.bfloat16
        )

        # Assert no NaNs
        if y_lp.isnan().any():
            raise AssertionError("low-precision output contains NaN")

        # Assert outputs are close
        torch.testing.assert_close(y_lp, y_bf16, atol=8.0e-2, rtol=8.0e-2)
        if compare_cpp:
            torch.testing.assert_close(y_cpp, y_bf16, atol=8.0e-2, rtol=8.0e-2)
        return y_lp

    def _run_scaled_grouped_mm_2d_3d(
        self, G, M, N, K, format, use_out, device, compare_cpp,
        input_group_end_offsets=None, guard_input_end=False,
    ):
        torch.manual_seed(42)

        # Simulate 2d-3d grouped gemm `out = input @ weight.t()`
        # 2D inputs with groups along M, 3D weights.
        block_size = 16 if format == "nvfp4" else 32
        total_M = M  # Alias for clarity that M dim contains groups.
        X = torch.randn((total_M, K), dtype=torch.bfloat16, device=device) * 0.1
        W = torch.randn((G, N, K), dtype=torch.bfloat16, device=device) * 0.01
        if input_group_end_offsets is None:
            input_group_end_offsets = generate_jagged_offs(
                G, total_M, multiple_of=32 if total_M >= 32 else 1, device=device
            )

        # For each constituent 2d subtensor in the 3d weights, quantize and convert scale to blocked format separately,
        # as they each used for independent gemm in the grouped gemm.
        def _3d_to_blocked_scaled(W, G, format):
            wh_list = []
            wq_list = []
            w_scale_list = []
            w_global_scale_list = []
            for i in range(G):
                if format == "mxfp8":
                    wh, wq, w_scale = _convert_to_mxfp8_with_hp_ref(W[i])
                elif format == "nvfp4":
                    wh, wq, w_scale, w_global_scale = _convert_to_nvfp4_with_hp_ref(W[i])
                    w_global_scale_list.append(w_global_scale)
                elif format == "mxfp4":
                    wh, wq, w_scale = _convert_to_mxfp4_with_hp_ref(W[i])
                else:
                    raise ValueError(f'format must be mxfp8|nvfp4|mxfp4, got "{format}"')

                # Swizzle scaled
                if torch.version.cuda:
                    w_scale = to_blocked(w_scale)

                wh_list.append(wh)
                wq_list.append(wq)
                w_scale_list.append(w_scale)
            wh = torch.stack(wh_list, dim=0).contiguous()
            wq = torch.stack(wq_list, dim=0).contiguous()
            w_scale = torch.stack(w_scale_list, dim=0).contiguous()
            # Global scales only exist for nvfp4
            if len(w_global_scale_list) > 0:
                w_global_scales = torch.stack(w_global_scale_list)
            else:
                w_global_scales = None
            return wh, wq, w_scale, w_global_scales

        wh, wq, w_blocked_scales, w_global_scales = _3d_to_blocked_scaled(W, G, format)

        # For each group along `total_M` in the 2D tensor, quantize and convert scale to blocked format separately,
        # as they each used for independent gemm in the grouped gemm.
        def _2d_to_blocked_scaled(X, K, G, offs, format):
            xh_list = []
            xq_list = []
            x_scale_list = []
            x_global_scale_list = []
            for i in range(G):
                prev_group_end = 0 if i == 0 else input_group_end_offsets[i - 1]
                curr_group_end = input_group_end_offsets[i]
                group_size = curr_group_end - prev_group_end
                if group_size > 0:
                    x_slice = X[prev_group_end:curr_group_end, :]
                    if format == "mxfp8":
                        xh, xq, x_scale = _convert_to_mxfp8_with_hp_ref(x_slice)
                    elif format == "nvfp4":
                        xh, xq, x_scale, x_global_scale = _convert_to_nvfp4_with_hp_ref(x_slice)
                        x_global_scale_list.append(x_global_scale)
                    elif format == "mxfp4":
                        xh, xq, x_scale = _convert_to_mxfp4_with_hp_ref(x_slice)
                    else:
                        raise ValueError(f'format must be mxfp8|nvfp4|mxfp4, got "{format}"')

                    if torch.version.cuda:
                        x_scale = to_blocked(x_scale)
                    xh_list.append(xh)
                    xq_list.append(xq)
                    x_scale_list.append(x_scale)
            xh = torch.cat(xh_list, dim=0).contiguous()
            xq = torch.cat(xq_list, dim=0).contiguous()
            x_scale = torch.cat(x_scale_list, dim=0).contiguous()
            x_scale = x_scale.reshape(-1, K // block_size)
            xq = xq.view(-1, xq.shape[-1])
            xh = xh.view(-1, xh.shape[-1])

            x_global_scales = None
            if len(x_global_scale_list) > 0:
                x_global_scales = torch.stack(x_global_scale_list)

            return xh, xq, x_scale, x_global_scales

        xh, xq, x_blocked_scales, x_global_scales = _2d_to_blocked_scaled(X, K, G, input_group_end_offsets, format)
        if guard_input_end:
            xq, release = _copy_to_end_of_device_mapping(xq)
            self.addCleanup(release)

        if torch.device(device).type == "xpu":
            # XPU OneDNN GroupedMM expects weight scales in [G, K/blocks, N] layout;
            # the helper above returns them as [G, N, K/blocks], so transpose them here.
            w_blocked_scales = w_blocked_scales.transpose(-2, -1)

        if format in ["mxfp8", "mxfp4"]:
            kwargs = _build_scaled_grouped_mm_kwargs(
                x_blocked_scales,
                w_blocked_scales,
                input_group_end_offsets,
                format,
            )
        elif format == "nvfp4":
            kwargs = _build_scaled_grouped_mm_kwargs(
                [x_blocked_scales, x_global_scales],
                [w_blocked_scales, w_global_scales],
                input_group_end_offsets,
                format,
            )
        else:
            raise ValueError(f'format must be mxfp8|nvfp4, got "{format}"')

        if format == 'nvfp4':
            if x_global_scales.numel() != w_global_scales.numel():
                raise AssertionError(f"scale numel mismatch: {x_global_scales.numel()} != {w_global_scales.numel()}")
            if x_global_scales.numel() != G:
                raise AssertionError(f"scale numel should be {G}, got {x_global_scales.numel()}")

        # When requested, route through the structured `.out` overload so the
        # correctness assertion below also covers the out= path. The 2d-3d case
        # produces a 2D [total_M, N] output.
        if use_out:
            kwargs["out"] = torch.empty(
                (total_M, N), dtype=torch.bfloat16, device=device
            )

        # Compute low-precision grouped gemm.
        y_lp = scaled_grouped_mm_wrap(
            xq,
            wq.transpose(-2, -1),
            **kwargs
        )
        compare_cpp = compare_cpp and HAS_CUTEDSL_SCALED_GROUPED_MM
        if compare_cpp:
            cpp_kwargs = {**kwargs, "out": torch.empty_like(kwargs["out"])} if use_out else kwargs
            with torch.backends.python_native.operations_disabled("_scaled_grouped_mm_v2", "_scaled_grouped_mm_v2.out"):
                y_cpp = scaled_grouped_mm_wrap(xq, wq.transpose(-2, -1), **cpp_kwargs)

        if use_out:
            self.assertEqual(y_lp.data_ptr(), kwargs["out"].data_ptr())

        # Compute reference bf16 grouped gemm.
        # Note: Reference result should be on reconstructed, not original values.
        #       as-in float(fp4(t)) not t itself.
        y_bf16 = grouped_mm(
            xh,
            wh.transpose(-2, -1),
            offs=input_group_end_offsets,
            out_dtype=torch.bfloat16,
        )

        # Assert outputs are close.
        torch.testing.assert_close(y_lp, y_bf16, atol=8.0e-2, rtol=8.0e-2)
        if compare_cpp:
            torch.testing.assert_close(y_cpp, y_bf16, atol=8.0e-2, rtol=8.0e-2)


@instantiate_parametrized_tests
class TestFP8MatmulGeneric(TestCase):

    hw_classification = HardwareClassification.GENERIC

    def test_pack_uint4(self):
        """
        Verify that given a tensor with high precision values [val0, val1],
        the x2 packed representation is val1:val0 (from MSB to LSB), and
        not val0:val1.

        Note that the packing function is private to this file, but it's still
        good to test that we are packing in the expected way.
        """
        hp_data = torch.tensor([0b00000010, 0b00001011], dtype=torch.uint8)
        lp_data_actual = pack_uint4(hp_data)
        lp_data_expected = torch.tensor([0b10110010], dtype=torch.uint8)
        torch.testing.assert_close(lp_data_actual, lp_data_expected, atol=0, rtol=0)


    @parametrize("recipe", [ScalingType.BlockWise1x32, ScalingType.BlockWise1x128])
    @parametrize("case", ["dtype", "numel", "noncontiguous", "mismatched_swizzle", "extra_swizzle", "trailing_swizzle", "recipe",
                         "input_dtype"])
    def test_scaled_mm_mnk4_validation(self, recipe, case):
        a = torch.ones((16, 512), device="cpu", dtype=torch.float8_e4m3fn)
        b = torch.ones_like(a).t()
        elems = 256 if recipe == ScalingType.BlockWise1x32 else 64
        scale_a = torch.empty(elems, device="cpu", dtype=torch.float8_e8m0fnu)
        scale_b = torch.empty_like(scale_a)
        swizzle_a = swizzle_b = SwizzleType.SWIZZLE_MN_K4
        recipe_b = recipe
        if case == "input_dtype":
            a, b = a.to(torch.float8_e5m2), b.to(torch.float8_e5m2)
            message = "at least one float8_e4m3fn input"
        elif case == "dtype":
            scale_a = scale_a.view(torch.uint8)
            message = f"got {elems} elements, dtype Byte, contiguous=true"
        elif case == "numel":
            scale_a = scale_a[:-1]
            message = f"got {elems - 1} elements, dtype Float8_e8m0fnu, contiguous=true"
        elif case == "noncontiguous":
            scale_a = torch.empty(elems * 2, device="cpu", dtype=scale_a.dtype)[::2]
            message = f"got {elems} elements, dtype Float8_e8m0fnu, contiguous=false"
        elif case == "mismatched_swizzle":
            swizzle_b = SwizzleType.SWIZZLE_32_4_4
            message = "must each be SWIZZLE_MN_K4"
        elif case == "extra_swizzle":
            swizzle_a = swizzle_b = [swizzle_a, swizzle_a]
            message = "must each be SWIZZLE_MN_K4"
        elif case == "trailing_swizzle":
            swizzle_a = swizzle_b = [SwizzleType.NO_SWIZZLE, SwizzleType.SWIZZLE_MN_K4]
            message = "must each be SWIZZLE_MN_K4"
        else:
            recipe_b = ScalingType.TensorWise
            message = "matching BlockWise1x32 or BlockWise1x128 recipes"
        with self.assertRaisesRegex(ValueError, message):
            scaled_mm(a, b, scale_a, recipe, scale_b, recipe_b, swizzle_a=swizzle_a, swizzle_b=swizzle_b)


    @parametrize("recipe", [ScalingType.BlockWise1x32, ScalingType.BlockWise1x128])
    @parametrize("out_dtype", [torch.float16, torch.float32])
    def test_mnk4_output_dtype_fake(self, recipe, out_dtype):
        with FakeTensorMode():
            a = torch.ones(2, 16, 128, device="cpu", dtype=torch.float8_e4m3fn)
            scale = torch.ones(2, 64, device="cpu", dtype=torch.float8_e8m0fnu)
            result = scaled_grouped_mm(
                a, a.transpose(-2, -1), scale, recipe, scale, recipe,
                swizzle_a=SwizzleType.SWIZZLE_MN_K4, swizzle_b=SwizzleType.SWIZZLE_MN_K4,
                output_dtype=out_dtype,
            )
            self.assertEqual(result.shape, (2, 16, 16))
            self.assertEqual(result.dtype, out_dtype)


    @parametrize("case", ["block_block", "tensor_row", "mixed_block", "one_swizzle", "extra_swizzle",
                          "e5m2_mnk4", "fp4_mnk4"])
    @parametrize("out_dtype", [torch.float16, torch.float32])
    def test_scaled_grouped_mm_invalid_recipe_fake(self, case, out_dtype):
        with FakeTensorMode():
            a = torch.empty(2, 16, 128, device="cpu", dtype=torch.float8_e4m3fn)
            scale = torch.empty(2, 64, device="cpu", dtype=torch.float8_e8m0fnu)
            recipe_a = recipe_b = ScalingType.BlockWise1x32
            swizzle_a = swizzle_b = SwizzleType.SWIZZLE_MN_K4
            message = "packed MNxK4 requires"
            if case == "block_block":
                recipe_a = recipe_b = ScalingType.BlockWise128x128
                swizzle_a = swizzle_b = None
                message = "Grouped scaling configuration requires BFloat16 output"
            elif case == "tensor_row":
                recipe_a, recipe_b = ScalingType.TensorWise, ScalingType.RowWise
                swizzle_a = swizzle_b = None
                message = "Grouped scaling configuration requires BFloat16 output"
            elif case == "mixed_block":
                recipe_b = ScalingType.BlockWise1x128
                swizzle_a = swizzle_b = None
                message = "Grouped scaling configuration requires BFloat16 output"
            elif case == "one_swizzle":
                swizzle_b = None
            elif case == "extra_swizzle":
                swizzle_b = [SwizzleType.NO_SWIZZLE, SwizzleType.SWIZZLE_MN_K4]
            elif case == "e5m2_mnk4":
                a = a.to(torch.float8_e5m2)
            elif case == "fp4_mnk4":
                a = torch.empty(2, 16, 64, device="cpu", dtype=torch.float4_e2m1fn_x2)
            with self.assertRaisesRegex(ValueError, message):
                scaled_grouped_mm(
                    a, a.transpose(-2, -1), scale, recipe_a, scale, recipe_b,
                    swizzle_a=swizzle_a, swizzle_b=swizzle_b, output_dtype=out_dtype,
                )


    @parametrize("wrap_v2", [False, True])
    @parametrize("groups", [1, 2])
    def test_scaled_grouped_mm_offsets_fake(self, wrap_v2, groups):
        with FakeTensorMode():
            a = torch.ones(16, 64, dtype=e4m3_type)
            scale = torch.ones(16 * groups)
            offs = torch.tensor([64, 0] if groups == 1 else [32, 0, 64, 0], dtype=torch.int32)[::2]
            self.assertEqual(offs.stride(), (2,))
            self.assertEqual(offs.is_contiguous(), groups == 1)
            context = contextlib.nullcontext() if groups == 1 else self.assertRaisesRegex(
                (ValueError, RuntimeError), "Offsets have to be contiguous"
            )
            with context:
                result = scaled_grouped_mm_wrap(
                    a, a.t(), scale, scale, ScalingType.RowWise, ScalingType.RowWise,
                    offs=offs, wrap_v2=wrap_v2,
                )
            if groups == 1:
                self.assertEqual(result.shape, (1, 16, 16))



class TestFP8MatmulDevice(TestCase, _TestFP8MatmulMixin):

    hw_classification = HardwareClassification.ACCELERATOR

    def _test_tautological_mm(self, device: str,
                              x_dtype: torch.dtype = e4m3_type,
                              y_dtype: torch.dtype = e4m3_type,
                              out_dtype: torch.dtype | None = None,
                              x_cm: bool = True,
                              y_cm: bool = False,
                              size: int = 16) -> None:
        if not PLATFORM_SUPPORTS_FP8:
            raise unittest.SkipTest(f8_msg)
        if "mps" in device and e5m2_type in (x_dtype, y_dtype):
            raise unittest.SkipTest("MPS has no float8_e5m2")
        x_fp8 = torch.rand(size, size, device=device).to(x_dtype)
        y_fp8 = torch.eye(size, device=device, dtype=y_dtype)
        if not x_cm:
            x_fp8 = x_fp8.t()
        if not y_cm:
            y_fp8 = y_fp8.t()
        out_fp32 = torch.mm(x_fp8.to(torch.float), y_fp8.to(torch.float))
        scale_a = torch.tensor(1.0, device=device)
        scale_b = torch.tensor(1.0, device=device)
        out_fp8 = scaled_mm_wrap(x_fp8, y_fp8, scale_a, scale_b, out_dtype=out_dtype)
        if out_dtype is not None:
            self.assertEqual(out_dtype, out_fp8.dtype)
        self.assertEqual(out_fp32, out_fp8.to(torch.float))

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize(
        "test_case",
        [
            # test_case tuple schema:
            # (case_name, x_dtype, y_dtype, out_dtype, size)
            # "default" in case_name means out_dtype=None (backend default output dtype path).
            ("e4m3_e4m3_default", e4m3_type, e4m3_type, None, 16),
            ("e5m2_e5m2_default", e5m2_type, e5m2_type, None, 16),
            ("e5m2_e5m2_f32", e5m2_type, e5m2_type, torch.float32, 16),
            ("e4m3_e5m2_default", e4m3_type, e5m2_type, None, 32),
            ("e5m2_e4m3_default", e5m2_type, e4m3_type, None, 48),
            ("e4m3_e4m3_f16", e4m3_type, e4m3_type, torch.float16, 64),
            ("e4m3_e4m3_f32", e4m3_type, e4m3_type, torch.float32, 96),
            ("e4m3_e4m3_bf16", e4m3_type, e4m3_type, torch.bfloat16, 80),
        ],
        name_fn=lambda test_case: test_case[0],
    )
    @decorateIf(unittest.skip("MPS has no float8_e5m2"),
                lambda p: "mps" in p["device"] and e5m2_type in p["test_case"][1:3])
    def test_float8_basics(self, device, test_case) -> None:
        _, x_dtype, y_dtype, out_dtype, size = test_case
        expect_e5m2_cuda_error = x_dtype == e5m2_type and y_dtype == e5m2_type
        # According to https://docs.nvidia.com/cuda/cublas/#id99 8F_E5M2 MM is unsupported
        # supported on ROCm but fails on CUDA
        ctx = (
            self.assertRaises(ValueError)
            if expect_e5m2_cuda_error and torch.version.hip is None and "cuda" in device
            else contextlib.nullcontext()
        )
        with ctx:
            self._test_tautological_mm(
                device,
                x_dtype=x_dtype,
                y_dtype=y_dtype,
                out_dtype=out_dtype,
                size=size,
            )

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    def test_float8_basics_layout_permutations(self, device) -> None:
        if "cuda" in device:
            for (x_cm, y_cm) in itertools.product([True, False], repeat=2):
                # hipBLASLt supports all permutations for tensorwise scaling
                # SM 8.9 and 9 only support TN
                # SM 10 and 11 support all permutations
                # SM 12 support depends on CUDA version
                major, minor = torch.cuda.get_device_capability(0)
                cuda_version = _get_torch_cuda_version()
                if torch.version.hip:
                    layouts_supported = True
                elif major in (10, 11) or (major == 12 and cuda_version >= (13, 4)):
                    layouts_supported = True
                elif major == 12 and (minor == 1 or cuda_version >= (13, 1)):
                    layouts_supported = x_cm
                else:
                    layouts_supported = (x_cm, y_cm) == (True, False)
                with contextlib.nullcontext() if layouts_supported else self.assertRaises(RuntimeError):
                    self._test_tautological_mm(device, size=64, out_dtype=torch.bfloat16, x_cm=x_cm, y_cm=y_cm)
        else:
            # Non-CUDA: test basic TN layout as sanity check
            self._test_tautological_mm(device, size=64, out_dtype=torch.bfloat16, x_cm=True, y_cm=False)



    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    def test_float8_basics_invalid_out_dtype(self, device) -> None:
        with self.assertRaises(
            TypeError if "mps" in device
            else AssertionError if (torch.version.hip or "xpu" in device or "cpu" in device)
            else RuntimeError
        ):
            self._test_tautological_mm(device, out_dtype=e5m2_type)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    def test_float8_scale(self, device) -> None:
        size = (16, 16)
        x = torch.full(size, .5, device=device, dtype=e4m3_type)
        # hipblaslt does not yet support mixed e4m3_type input; MPS has no e5m2
        y_type = e4m3_type if torch.version.hip or "mps" in device else e5m2_type
        y = torch.full(size, .5, device=device, dtype=y_type).t()
        scale_one = torch.tensor(1.0, device=device)
        scale_a = torch.tensor(1.5, device=device)
        scale_b = torch.tensor(0.66, device=device)
        out_fp8 = scaled_mm_wrap(x, y, scale_a=scale_one, scale_b=scale_one)
        self.assertEqual(out_fp8.to(torch.float), torch.full(size, 4., device=device))
        out_fp8_s = scaled_mm_wrap(x, y, scale_a=scale_a, scale_b=scale_b)
        self.assertEqual(out_fp8, out_fp8_s)

    @onlyAccelerator
    @skipMPS
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("out_dtype", [e4m3_type, e5m2_type])
    @decorateIf(
        unittest.skip("hipblaslt has no e4m3 x e5m2 -> e5m2 solution on some ROCm archs"),
        lambda p: torch.version.hip and p["out_dtype"] == e5m2_type,
    )
    def test_float8_scale_result(self, device, out_dtype) -> None:
        torch.manual_seed(0)
        a = torch.randint(-1, 2, (32, 16), device=device).float().to(e4m3_type)
        # cuBLASLt has no e4m3 x e4m3 -> e5m2 kernel, so b takes the output dtype.
        b = torch.randint(-1, 2, (16, 32), device=device).float().t().contiguous().t().to(out_dtype)
        scale = torch.ones((), device=device)
        scale_result = torch.full((), 0.5, device=device)

        actual = torch._scaled_mm(
            a,
            b,
            scale_a=scale,
            scale_b=scale,
            scale_result=scale_result,
            out_dtype=out_dtype,
        )
        expected = (a.float() @ b.float()).mul(scale_result).to(out_dtype)

        self.assertEqual(actual, expected)

    @onlyAccelerator
    @skipMPS
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("out_dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_float8_scale_result_ignored_for_non_float8_out(self, device, out_dtype) -> None:
        torch.manual_seed(0)
        a = torch.randint(-1, 2, (32, 16), device=device).float().to(e4m3_type)
        b = torch.randint(-1, 2, (16, 32), device=device).float().t().contiguous().t().to(e4m3_type)
        scale = torch.ones((), device=device)
        scale_result = torch.full((), 0.5, device=device)

        scaled = torch._scaled_mm(
            a,
            b,
            scale_a=scale,
            scale_b=scale,
            scale_result=scale_result,
            out_dtype=out_dtype,
        )
        unscaled = torch._scaled_mm(
            a,
            b,
            scale_a=scale,
            scale_b=scale,
            out_dtype=out_dtype,
        )

        self.assertEqual(scaled, unscaled)

    @onlyAccelerator
    @skipXPU  # XPU scaled grouped mm does not support 2d x 2d yet
    @unittest.skipIf(not PLATFORM_SUPPORTS_MXFP8_GROUPED_GEMM, mxfp8_grouped_mm_skip_msg)
    @parametrize("G", [1, 4, 16])
    @parametrize("M", [2048, 2049])
    # Smaller on MPS: each threadgroup loops over all of K, and long-running threadgroups get the command buffer
    # aborted by the macOS GPU watchdog on shared CI runners
    @parametrize("N", [1024 if torch.backends.mps.is_available() else 8192])
    @parametrize("K", [2080 if torch.backends.mps.is_available() else 16640])
    @parametrize("format", ["mxfp8"] + (["nvfp4", "mxfp4"] if torch.version.cuda else ["nvfp4"] if torch.backends.mps.is_available() else []))
    @parametrize("use_out", [False, True])
    def test_mxfp8_nvfp4_scaled_grouped_mm_2d_2d(self, G, M, N, K, format, use_out, device):
        # On MPS, NVFP4 groups of K may start at any block, half of them 8 bytes past a 16-byte boundary
        multiple_of = 16 if format == "nvfp4" and torch.device(device).type == "mps" else 32
        offs = generate_jagged_offs(G, K, multiple_of=multiple_of, device=device)
        self._run_scaled_grouped_mm_2d_2d(G, M, N, K, format, use_out, device, offs, compare_cpp=True)

    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_MXFP8_GROUPED_GEMM, mxfp8_grouped_mm_skip_msg)
    @parametrize("G", [1, 4, 16])
    # The decode-sized M, with no more rows than groups, takes the MPS few rows kernels
    @parametrize("M", [2080 if torch.backends.mps.is_available() else 16640, subtest(16, decorators=[onlyMPS])])
    # Smaller on MPS to stay clear of the macOS GPU watchdog, see test_mxfp8_nvfp4_scaled_grouped_mm_2d_2d
    @parametrize("N", [1024 if torch.backends.mps.is_available() else 8192])
    @parametrize("K", [1024 if torch.backends.mps.is_available() else 4096])
    @parametrize("format", ["mxfp8"] + (["nvfp4", "mxfp4"] if torch.version.cuda or torch.version.xpu else ["nvfp4"] if torch.backends.mps.is_available() else []))
    @parametrize("use_out", [False, True])
    def test_mxfp8_scaled_grouped_mm_2d_3d(self, G, M, N, K, format, use_out, device):
        self._run_scaled_grouped_mm_2d_3d(G, M, N, K, format, use_out, device, compare_cpp=True)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("base_dtype", [torch.float16, torch.bfloat16, torch.float32])
    @parametrize("x_cm", [True, False])
    @parametrize("y_cm", [True, False])
    @decorateIf(
        unittest.skip('Unsupported layout on the architecture'),
        lambda p: 'cuda' in p['device'] and (not torch.version.hip) and ((p['x_cm'], p['y_cm']) != (True, False)) and (torch.cuda.get_device_properties(0).major != 10),
    )
    def test_scaled_mm_vs_emulated(self, base_dtype, x_cm, y_cm, device):
        # Blackwell (SM_10) supports all possible layout permutations, while Hopper only TN.
        # hipBLASLt takes every permutation for the tensorwise scaling used here.
        non_tn = (x_cm, y_cm) != (True, False)
        if "cuda" in device and not torch.version.hip and non_tn and torch.cuda.get_device_properties(0).major != 10:
            raise unittest.SkipTest("Unsupported layout on the architecture")
        torch.manual_seed(42)
        input_dtype = e4m3_type
        output_dtype = base_dtype
        compare_type = torch.float32

        M, N, K = 16, 32, 16
        x = torch.randn(M, K, device=device, dtype=base_dtype) if x_cm else torch.randn(K, M, device=device, dtype=base_dtype).t()
        y = torch.randn(K, N, device=device, dtype=base_dtype) if y_cm else torch.randn(N, K, device=device, dtype=base_dtype).t()

        x_scale = tensor_to_scale(x, input_dtype).float()
        y_scale = tensor_to_scale(y, input_dtype).float()


        x_fp8 = to_fp8_saturated(x * x_scale, input_dtype)
        y_fp8 = to_fp8_saturated(y * y_scale, input_dtype)

        # Calculate actual F8 mm
        out_scaled_mm = scaled_mm_wrap(
            x_fp8,
            y_fp8,
            scale_a=x_scale.reciprocal(),
            scale_b=y_scale.reciprocal(),
            out_dtype=output_dtype
        )

        # Calculate emulated F8 mm
        out_emulated = mm_float8_emulated(
            x_fp8,
            x_scale,
            y_fp8,
            y_scale,
            output_dtype
        )

        if output_dtype != base_dtype:
            out_scaled_mm = out_scaled_mm.to(compare_type)
            out_scaled_mm = out_scaled_mm / tensor_to_scale(out_scaled_mm, input_dtype)

            out_emulated = out_emulated.to(compare_type)
            out_emulated = out_emulated / tensor_to_scale(out_emulated, input_dtype)

        if base_dtype in {torch.bfloat16, torch.float16}:
            atol, rtol = 7e-2, 7e-2
        else:
            atol, rtol = 3e-3, 3e-3

        torch.testing.assert_close(out_scaled_mm, out_emulated, atol=atol, rtol=rtol)

    @onlyAccelerator
    @skipMPS
    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("output_dtype", [torch.bfloat16, torch.float16, torch.float32])
    @parametrize("m", [1, 64])
    def test_scaled_addmm_tensorwise(self, device, output_dtype, m):
        torch.manual_seed(42)
        alpha, beta = 1.25, -0.5
        input, mat1, mat2, scale_a, scale_b = make_tensorwise_scaled_addmm_inputs(
            m, 48, 32, device, output_dtype
        )
        input_before = input.clone()
        reference = (
            beta * input.float()
            + alpha * ((mat1.float() * scale_a) @ (mat2.float() * scale_b))
        ).to(output_dtype)

        args = tensorwise_scaled_mm_args(mat1, mat2, scale_a, scale_b)
        kwargs = {"beta": beta, "alpha": alpha}
        actual = scaled_addmm(input, *args, **kwargs)
        self.assertEqual(input, input_before)
        self.assertEqual(actual, reference, atol=5e-2, rtol=5e-2)

        self.assert_scaled_addmm_inplace(input.clone(), actual, args, **kwargs)

    @onlyAccelerator
    @skipMPS
    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    def test_scaled_addmm_wgrad_accumulation(self, device):
        torch.manual_seed(42)
        _, mat1_a, mat2_a, scale_a_a, scale_b_a = make_tensorwise_scaled_addmm_inputs(
            64, 48, 32, device, torch.bfloat16
        )
        _, mat1_b, mat2_b, scale_a_b, scale_b_b = make_tensorwise_scaled_addmm_inputs(
            64, 48, 32, device, torch.bfloat16
        )
        args_a = tensorwise_scaled_mm_args(mat1_a, mat2_a, scale_a_a, scale_b_a)
        args_b = tensorwise_scaled_mm_args(mat1_b, mat2_b, scale_a_b, scale_b_b)
        grad = scaled_mm(*args_a, output_dtype=torch.bfloat16)
        reference = (
            grad.float()
            + (mat1_b.float() * scale_a_b) @ (mat2_b.float() * scale_b_b)
        )
        self.assert_scaled_addmm_inplace(grad, reference.to(grad.dtype), args_b)

    @onlyAccelerator
    @skipMPS
    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("inplace", [False, True])
    def test_scaled_addmm_scalar_semantics(self, device, inplace):
        op = scaled_addmm_ if inplace else scaled_addmm
        m = n = k = 32
        scale_a = torch.ones(1, device=device)
        scale_b = torch.ones(1, device=device)
        input = torch.randn(m, n, device=device, dtype=torch.bfloat16)
        mat1 = torch.full((m, k), float("nan"), device=device, dtype=e4m3_type)
        mat2 = torch.full((n, k), float("nan"), device=device, dtype=e4m3_type).t()
        args = tensorwise_scaled_mm_args(mat1, mat2, scale_a, scale_b)

        self.assertEqual(
            op(input.clone(), *args, alpha=0, beta=0.5),
            input * 0.5,
        )

        mat1.fill_(1)
        mat2.fill_(1)
        self.assertEqual(
            op(torch.full_like(input, float("nan")), *args, beta=0),
            (mat1.float() @ mat2.float()).to(input.dtype),
        )

    @onlyAccelerator
    @skipMPS
    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("inplace", [False, True])
    @parametrize("m,n,k", [(0, 32, 16), (32, 0, 16), (32, 32, 0)])
    def test_scaled_addmm_empty(self, device, inplace, m, n, k):
        op = scaled_addmm_ if inplace else scaled_addmm
        input = torch.randn(m, n, device=device, dtype=torch.bfloat16)
        mat1 = torch.empty(m, k, device=device, dtype=e4m3_type)
        mat2 = torch.empty(n, k, device=device, dtype=e4m3_type).t()
        scale_a = torch.ones(1, device=device)
        scale_b = torch.ones(1, device=device)
        args = tensorwise_scaled_mm_args(mat1, mat2, scale_a, scale_b)

        self.assertEqual(op(input.clone(), *args, beta=2), input * 2)

    @onlyAccelerator
    @skipMPS
    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("fake", [False, True])
    @parametrize("inplace", [False, True])
    @parametrize(
        "contraction_dim,supported",
        [((1, 0), True), ((-1, -2), True), ((0, 0), False), ((1, 1), False)],
    )
    def test_scaled_addmm_contraction_dim(
        self, device, fake, inplace, contraction_dim, supported
    ):
        """Check the supported contraction axes in eager and FakeTensor dispatch."""
        with FakeTensorMode() if fake else contextlib.nullcontext():
            # Square operands let unsupported axes pass the old size checks.
            input, mat1, mat2, scale_a, scale_b = make_tensorwise_scaled_addmm_inputs(
                32, 32, 32, device, torch.bfloat16
            )
            args = tensorwise_scaled_mm_args(mat1, mat2, scale_a, scale_b)
            op = scaled_addmm_ if inplace else scaled_addmm
            if not supported:
                with self.assertRaisesRegex(
                    (ValueError, RuntimeError), "only supports contraction_dim"
                ):
                    op(input, *args, contraction_dim=contraction_dim)
            else:
                result = op(input.clone(), *args, contraction_dim=contraction_dim)
                self.assertEqual(result.shape, input.shape)
                self.assertEqual(result.dtype, input.dtype)
                if not fake:
                    self.assertEqual(
                        result, scaled_addmm(input, *args), atol=5e-2, rtol=5e-2
                    )

    @skipMPS
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("fake", [False, True])
    @parametrize("use_out", [False, True])
    @parametrize("contraction_dim,supported", [
        ((), True), ((1, 0), True), ((-1, -2), True),
        ((1, -2), True), ((-1, 0), True),
        ((0, 0), False), ((1, 1), False), ((0, 1), False), ((0,), False),
    ])
    def test_scaled_mm_v2_contraction_dim(self, device, fake, use_out, contraction_dim, supported):
        with FakeTensorMode() if fake else contextlib.nullcontext():
            a = torch.randn(32, 32, device=device).to(e4m3_type)
            b = torch.randn(32, 32, device=device).to(e4m3_type).t()
            scale = torch.ones((), device=device)
            args = (a, b, [scale], [0], [0], [scale], [0], [0], None, torch.bfloat16)
            op = torch.ops.aten._scaled_mm_v2.out if use_out else torch.ops.aten._scaled_mm_v2.default
            kwargs = {"out": torch.empty(32, 32, device=device, dtype=torch.bfloat16)} if use_out else {}
            if not supported:
                with self.assertRaisesRegex((ValueError, RuntimeError), "only supports contraction_dim"):
                    op(*args, contraction_dim=contraction_dim, **kwargs)
            else:
                result = op(*args, contraction_dim=contraction_dim, **kwargs)
                self.assertEqual(result.shape, (32, 32))
                self.assertEqual(result.dtype, torch.bfloat16)
                if use_out:
                    self.assertIs(result, kwargs["out"])
                if not fake:
                    self.assertEqual(result, torch.ops.aten._scaled_mm_v2.default(*args))

    @onlyAccelerator
    @skipMPS
    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    def test_scaled_addmm_validation(self, device):
        input, mat1, mat2, scale_a, scale_b = make_tensorwise_scaled_addmm_inputs(
            32, 32, 32, device, torch.bfloat16
        )
        args = tensorwise_scaled_mm_args(mat1, mat2, scale_a, scale_b)

        with self.assertRaisesRegex(ValueError, "input must have shape"):
            scaled_addmm(input[:1], *args)
        with self.assertRaisesRegex(ValueError, "canonical contiguous"):
            scaled_addmm(input.t(), *args)
        with self.assertRaisesRegex(ValueError, "real alpha and beta"):
            scaled_addmm(input, *args, alpha=1j)

        if torch.device(device).type == "cuda":
            padded_out = input.new_empty_strided(input.shape, (48, 1))
            with self.assertRaisesRegex(RuntimeError, "same dtype and leading dimension"):
                torch.ops.aten._scaled_addmm.out(
                    input,
                    mat1,
                    mat2,
                    [scale_a],
                    [ScalingType.TensorWise.value],
                    [],
                    [scale_b],
                    [ScalingType.TensorWise.value],
                    [],
                    out=padded_out,
                )

        expected = scaled_addmm(input, *args)
        if torch.device(device).type in ("cuda", "xpu"):
            misaligned = input.new_empty(input.numel() + 1)[1:].view_as(input)
            with self.assertRaisesRegex(ValueError, "16-byte aligned"):
                scaled_addmm_(misaligned, *args)

        alignment_offset = 16 // input.element_size()
        aligned_16 = input.new_empty(input.numel() + alignment_offset)[
            alignment_offset:
        ].view_as(input)
        if torch.device(device).type in ("cuda", "xpu"):
            self.assertEqual(aligned_16.data_ptr() % 32, 16)
        aligned_16.copy_(input)
        self.assertIs(scaled_addmm_(aligned_16, *args), aligned_16)
        self.assertEqual(aligned_16, expected, atol=5e-2, rtol=5e-2)

        aligned_16.fill_(float("nan"))
        self.assert_scaled_addmm_inplace(
            aligned_16,
            scaled_mm(*args, output_dtype=input.dtype),
            args,
            beta=0,
        )

        invalid_ld = input.new_empty_strided((1, 32), (1, 1))
        with self.assertRaisesRegex(ValueError, "canonical contiguous"):
            scaled_addmm_(invalid_ld, mat1[:1], *args[1:])

        if torch.device(device).type == "cuda" and not (IS_SM90 and _get_torch_cuda_version() >= (12, 9)):
            row_scale_a = torch.ones(32, 1, device=device)
            row_scale_b = torch.ones(1, 32, device=device)
            with self.assertRaisesRegex(
                NotImplementedError, "row-wise CUTLASS fallback"
            ):
                scaled_addmm(
                    input,
                    mat1,
                    mat2,
                    row_scale_a,
                    ScalingType.RowWise,
                    row_scale_b,
                    ScalingType.RowWise,
                )

    @onlyAccelerator
    @skipMPS
    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_MX_GEMM, mx_skip_msg)
    @parametrize("output_dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_scaled_addmm_mxfp8(self, device, output_dtype):
        m = n = k = 128
        input = torch.randn(m, n, device=device, dtype=output_dtype)
        mat1_ref = torch.eye(m, k, device=device, dtype=torch.bfloat16)
        mat2_ref = torch.eye(n, k, device=device, dtype=torch.bfloat16)
        mat1 = mat1_ref.to(e4m3_type)
        mat2 = mat2_ref.to(e4m3_type).t()
        swizzle = mx_swizzle_for(device, mat1.dtype)
        scale_a = torch.ones(m, k // 32, device=device, dtype=torch.float8_e8m0fnu)
        scale_b = torch.ones(n, k // 32, device=device, dtype=torch.float8_e8m0fnu)
        if swizzle == SwizzleType.SWIZZLE_32_4_4:
            scale_a, scale_b = to_blocked(scale_a), to_blocked(scale_b)

        args = (
            mat1,
            mat2,
            scale_a,
            ScalingType.BlockWise1x32,
            scale_b,
            ScalingType.BlockWise1x32,
        )
        kwargs = {
            "swizzle_a": swizzle,
            "swizzle_b": swizzle,
        }
        actual = scaled_addmm(input, *args, **kwargs)
        reference = (
            input.float() + mat1_ref.float() @ mat2_ref.float().t()
        ).to(output_dtype)
        self.assertEqual(actual, reference)

        self.assert_scaled_addmm_inplace(input.clone(), actual, args, **kwargs)

    @onlyAccelerator
    @skipMPS
    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_MX_GEMM, mx_skip_msg)
    @parametrize("two_level", [False, True])
    @parametrize("output_dtype", [torch.bfloat16, torch.float16, torch.float32])
    @decorateIf(
        xfailIfNoAcceleratorTriton,
        lambda p: p['two_level'] and p['output_dtype'] == torch.bfloat16 and 'mps' not in p['device'],
    )
    def test_scaled_addmm_nvfp4(self, device, two_level, output_dtype):
        m = n = k = 128
        alpha, beta = 4.0, -0.5
        input = torch.randn(m, n, device=device, dtype=output_dtype)
        input_before = input.clone()
        mat1_ref = torch.eye(m, k, device=device, dtype=torch.bfloat16)
        mat2_ref = torch.eye(n, k, device=device, dtype=torch.bfloat16)
        mat1 = _float32_to_float4_e2m1fn_x2(mat1_ref.float())
        mat2 = _float32_to_float4_e2m1fn_x2(mat2_ref.float()).t()
        swizzle = mx_swizzle_for(device, mat1.dtype)
        scale_a = torch.ones(m, k // 16, device=device, dtype=torch.float8_e4m3fn)
        scale_b = torch.ones(n, k // 16, device=device, dtype=torch.float8_e4m3fn)
        if swizzle == SwizzleType.SWIZZLE_32_4_4:
            scale_a, scale_b = to_blocked(scale_a), to_blocked(scale_b)
        gemm_scale = 1.0
        if two_level:
            global_scale_a = torch.full((1,), 0.5, device=device)
            global_scale_b = torch.full((1,), 0.25, device=device)
            gemm_scale = 0.125
            scale_a = [scale_a, global_scale_a]
            scale_b = [scale_b, global_scale_b]
            recipe = [ScalingType.BlockWise1x16, ScalingType.TensorWise]
            swizzle = [swizzle, SwizzleType.NO_SWIZZLE]
        else:
            recipe = ScalingType.BlockWise1x16

        args = (mat1, mat2, scale_a, recipe, scale_b, recipe)
        kwargs = {"swizzle_a": swizzle, "swizzle_b": swizzle}
        product = mat1_ref.float() @ mat2_ref.float().t()
        expected = (beta * input.float() + alpha * gemm_scale * product).to(
            output_dtype
        )
        actual = scaled_addmm(input, *args, beta=beta, alpha=alpha, **kwargs)
        self.assertEqual(input, input_before)
        self.assertEqual(actual, expected, atol=5e-2, rtol=5e-2)
        self.assert_scaled_addmm_inplace(
            input.clone(), actual, args, beta=beta, alpha=alpha, **kwargs
        )

        if two_level and output_dtype == torch.bfloat16:
            ignored_input = torch.full_like(input, float("nan"))
            ignored = scaled_addmm(ignored_input, *args, beta=0, **kwargs)
            expected_ignored = (gemm_scale * product).to(output_dtype)
            self.assertEqual(ignored, expected_ignored, atol=5e-2, rtol=5e-2)
            self.assert_scaled_addmm_cudagraph(
                input, actual, args, beta=beta, alpha=alpha, **kwargs
            )

            def fn(input):
                return scaled_addmm_(
                    input, *args, beta=beta, alpha=alpha, **kwargs
                )

            compiled_input = input.clone()
            compiled = torch.compile(fn, fullgraph=True)(compiled_input)
            self.assertIs(compiled, compiled_input)
            self.assertEqual(compiled, actual, atol=5e-2, rtol=5e-2)

    @onlyAccelerator
    @skipMPS
    @skipIfRocm
    def test_scaled_addmm_fake_tensor(self, device):
        with FakeTensorMode():
            input = torch.empty(16, 32, device=device, dtype=torch.bfloat16)
            mat1 = torch.empty(16, 16, device=device, dtype=e4m3_type)
            mat2 = torch.empty(16, 32, device=device, dtype=e4m3_type)
            scale_a = torch.ones(1, device=device)
            scale_b = torch.ones(1, device=device)
            args = tensorwise_scaled_mm_args(mat1, mat2, scale_a, scale_b)

            result = scaled_addmm(input, *args)
            self.assertEqual(result.shape, input.shape)
            self.assertEqual(result.dtype, input.dtype)

            self.assertIs(scaled_addmm_(input, *args), input)

    @onlyAccelerator
    @skipMPS
    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @xfailIfNoAcceleratorTriton
    def test_scaled_addmm_fullgraph(self, device):
        from torch._inductor.utils import run_and_get_code

        input, mat1, mat2, scale_a, scale_b = make_tensorwise_scaled_addmm_inputs(
            32, 32, 32, device, torch.bfloat16
        )

        def fn(input, mat1, mat2, scale_a, scale_b):
            return scaled_addmm(
                input, *tensorwise_scaled_mm_args(mat1, mat2, scale_a, scale_b)
            )

        operands = (mat1, mat2, scale_a, scale_b)
        expected = fn(input, *operands)
        actual = torch.compile(fn, fullgraph=True)(input, *operands)
        self.assertEqual(actual, expected)

        def fn_(input, mat1, mat2, scale_a, scale_b):
            return scaled_addmm_(
                input, *tensorwise_scaled_mm_args(mat1, mat2, scale_a, scale_b)
            )

        expected_inplace = fn_(input.clone(), *operands)
        functionalized_input = input.clone()
        functionalized = torch.func.functionalize(fn_)(functionalized_input, *operands)
        self.assertEqual(functionalized, expected_inplace, atol=5e-2, rtol=5e-2)
        self.assertEqual(
            functionalized_input, expected_inplace, atol=5e-2, rtol=5e-2
        )

        inplace = input.clone()
        actual_inplace, source_codes = run_and_get_code(
            torch.compile(fn_, fullgraph=True), inplace, *operands
        )
        self.assertIs(actual_inplace, inplace)
        self.assertEqual(actual_inplace, expected_inplace, atol=5e-2, rtol=5e-2)
        source = "\n".join(source_codes)
        self.assertIn("_scaled_addmm_", source)
        self.assertNotIn("triton_poi_fused_copy", source)

    @onlyAccelerator
    @skipMPS
    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    def test_scaled_addmm_cudagraph(self, device):
        input, mat1, mat2, scale_a, scale_b = make_tensorwise_scaled_addmm_inputs(
            32, 32, 32, device, torch.bfloat16
        )
        args = tensorwise_scaled_mm_args(mat1, mat2, scale_a, scale_b)
        self.assert_scaled_addmm_cudagraph(input, scaled_addmm(input, *args), args)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("base_dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_scaled_mm_change_stride(self, base_dtype, device):
        torch.manual_seed(42)
        input_dtype = e4m3_type
        output_dtype = base_dtype
        compare_type = torch.float32

        x = torch.empty_strided((16, 16), (16, 1), device=device, dtype=base_dtype)
        y = torch.empty_strided((16, 32), (1, 64), device=device, dtype=base_dtype)

        x.normal_()
        y.normal_()

        x_scale = tensor_to_scale(x, input_dtype).float()
        y_scale = tensor_to_scale(y, input_dtype).float()

        x_fp8 = to_fp8_saturated(x * x_scale, input_dtype)
        y_fp8 = to_fp8_saturated(y * y_scale, input_dtype)

        # Calculate actual F8 mm
        out_scaled_mm = scaled_mm_wrap(
            x_fp8,
            y_fp8,
            scale_a=x_scale.reciprocal(),
            scale_b=y_scale.reciprocal(),
            out_dtype=output_dtype
        )

        # Calculate emulated F8 mm
        out_emulated = mm_float8_emulated(
            x_fp8,
            x_scale,
            y_fp8,
            y_scale,
            output_dtype
        )

        if output_dtype != base_dtype:
            out_scaled_mm = out_scaled_mm.to(compare_type)
            out_scaled_mm = out_scaled_mm / tensor_to_scale(out_scaled_mm, input_dtype)

            out_emulated = out_emulated.to(compare_type)
            out_emulated = out_emulated / tensor_to_scale(out_emulated, input_dtype)

        if base_dtype in {torch.bfloat16, torch.float16}:
            atol, rtol = 7e-2, 7e-2
        else:
            atol, rtol = 3e-3, 3e-3

        torch.testing.assert_close(out_scaled_mm, out_emulated, atol=atol, rtol=rtol)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    def test_float8_bias(self, device) -> None:
        (k, l, m) = (16, 48, 32)
        x = torch.ones((k, l), device=device).to(e4m3_type)
        y = torch.full((m, l), .25, device=device, dtype=e4m3_type).t()
        bias = torch.full((m,), 4.0, device=device, dtype=torch.bfloat16)
        scale_a = torch.tensor(1.0, device=device)
        scale_b = torch.tensor(1.0, device=device)
        out_fp8 = scaled_mm_wrap(x, y, scale_a=scale_a, scale_b=scale_b)
        outb_fp8 = scaled_mm_wrap(x, y, scale_a=scale_a, scale_b=scale_b, bias=bias)
        # this fails on ROCm currently because hipblaslt doesn't have amax op
        out_fp32 = out_fp8.to(torch.float32)
        outb_fp32 = outb_fp8.to(torch.float32)
        difference = torch.abs(out_fp32 - outb_fp32)
        self.assertEqual(difference, torch.tensor(4.0, device=device).expand_as(out_fp32))

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("bias", [True, False])
    def test_non_divisible_leading_dim(self, device, bias: bool) -> None:
        x = torch.rand((17, 16), device=device).to(e4m3_type)
        y = torch.rand((16, 16), device=device).to(e4m3_type).t()
        scale_a = torch.tensor(1.0, device=device)
        scale_b = torch.tensor(1.0, device=device)
        input_bias = None
        if bias:
            input_bias = torch.rand((16,), device=device).to(torch.bfloat16)
        _ = scaled_mm_wrap(x, y, scale_a, scale_b, bias=input_bias)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    def test_float8_bias_relu_edgecase(self, device) -> None:
        (k, l, m) = (16, 48, 32)
        x = torch.full((k, l), 0.0, device=device).to(e4m3_type)
        y = torch.full((m, l), 1.0, device=device, dtype=e4m3_type).t()
        bias = torch.full((m,), -3.0, device=device, dtype=torch.bfloat16)
        scale_a = torch.tensor(1.0, device=device)
        scale_b = torch.tensor(1.0, device=device)
        outb_fp8 = scaled_mm_wrap(x, y, scale_a, scale_b, bias=bias)
        outb_fp32 = outb_fp8.to(torch.float32)
        self.assertEqual(outb_fp32, torch.tensor(-3.0, device=device).expand_as(outb_fp32))

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    def test_float32_output_errors_with_bias(self, device) -> None:
        (k, l, m) = (16, 48, 32)
        x = torch.rand((k, l), device=device).to(e4m3_type)
        y = torch.full((m, l), .25, device=device, dtype=e4m3_type).t()
        scale_a = torch.tensor(1.0, device=device)
        scale_b = torch.tensor(1.0, device=device)
        bias = torch.full((m,), 4.0, device=device, dtype=torch.bfloat16)
        # XPU and CPU supports the case when out_dtype is fp32 + bias. So we just test it with normal run.
        if "xpu" not in device and "cpu" not in device:
            self.assertRaisesRegex(
                ValueError if torch.cuda.is_available() or "mps" in device else RuntimeError,
                "Bias is not supported when out_dtype is set to Float32",
                lambda: scaled_mm_wrap(x, y, scale_a, scale_b, bias=bias, out_dtype=torch.float32),
            )

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @skipCUDAIf(SM100OrLater, "fast_accum is SM90-only")
    def test_float8_scale_fast_accum(self, device) -> None:
        size = (16, 16)
        x = torch.full(size, .5, device=device, dtype=e4m3_type)
        # hipblaslt does not yet support mixed e4m3_type input; MPS has no e5m2
        y_type = e4m3_type if torch.version.hip or "mps" in device else e5m2_type
        y = torch.full(size, .5, device=device, dtype=y_type).t()
        scale_a = torch.tensor(1.5, device=device)
        scale_b = torch.tensor(0.66, device=device)
        out_fp8 = scaled_mm_wrap(x, y, scale_a, scale_b, out_dtype=e4m3_type, use_fast_accum=True)
        self.assertEqual(out_fp8.to(torch.float), torch.full(size, 4., device=device))
        out_fp8_s = scaled_mm_wrap(x, y, scale_a=scale_a, scale_b=scale_b, out_dtype=e4m3_type, use_fast_accum=True)
        self.assertEqual(out_fp8, out_fp8_s)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8 or (IS_WINDOWS and not torch.version.hip), f8_msg)
    @parametrize("use_fast_accum", [True, False])
    def test_float8_rowwise_scaling_sanity(self, device, use_fast_accum: bool) -> None:

        M, K, N = (1024, 512, 2048)
        fill_value = 0.5
        x = torch.full((M, K), fill_value, device=device)
        y = torch.full((N, K), fill_value, device=device)

        x_scales = torch.ones((x.shape[0], 1), device=device, dtype=torch.float32)
        y_scales = torch.ones((1, y.shape[0]), device=device, dtype=torch.float32)

        x_fp8 = x.to(e4m3_type)
        y_fp8 = y.to(e4m3_type).t()

        out_fp8 = scaled_mm_wrap(
            x_fp8,
            y_fp8,
            scale_a=x_scales,
            scale_b=y_scales,
            out_dtype=torch.bfloat16,
            use_fast_accum=use_fast_accum,
        )
        self.assertEqual(
            out_fp8.to(torch.float32), torch.full((M, N), K * (fill_value**2), device=device)
        )

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8 or (IS_WINDOWS and not torch.version.hip), f8_msg)
    @skipIfTorchDynamo("error message checks rely on eager exception types")
    def test_float8_error_messages(self, device) -> None:
        M, K, N = (1024, 512, 2048)
        fill_value = 0.5
        x = torch.full((M, K), fill_value, device=device)
        y = torch.full((N, K), fill_value, device=device)

        x_fp8 = x.to(e4m3_type)
        y_fp8 = y.to(e4m3_type).t()

        with self.assertRaisesRegex(
            ValueError, re.escape("scale_b must have 1 Float element")
        ):
            scaled_mm_wrap(
                x_fp8,
                y_fp8,
                scale_a=torch.ones((1, 1), device=device),
                scale_b=torch.ones((1, 2), device=device),
                scale_recipe_a=ScalingType.TensorWise,
                scale_recipe_b=ScalingType.TensorWise,
                out_dtype=torch.bfloat16,
            )

        with self.assertRaisesRegex(
            ValueError, re.escape(f"scale_b must have {N} Float elements, got {N + 1}"),
        ):
            scaled_mm_wrap(
                x_fp8,
                y_fp8,
                scale_a=torch.ones((M, 1), device=device),
                scale_b=torch.ones((1, N + 1), device=device),
                scale_recipe_a=ScalingType.RowWise,
                scale_recipe_b=ScalingType.RowWise,
                out_dtype=torch.bfloat16,
            )
        with self.assertRaisesRegex(
            IndexError, re.escape("Dimension out of range")
        ):
            scaled_mm_wrap(
                x_fp8,
                y_fp8,
                scale_a=torch.ones((M), device=device),
                scale_b=torch.ones((N, 1), device=device),
                scale_recipe_a=ScalingType.RowWise,
                scale_recipe_b=ScalingType.RowWise,
                out_dtype=torch.bfloat16,
            )

        with self.assertRaisesRegex(
            ValueError, re.escape("expected scale_b.stride(1) to be 1, but got 2"),
        ):
            scaled_mm_wrap(
                x_fp8,
                y_fp8,
                scale_a=torch.ones((M, 1), device=device),
                scale_b=torch.ones((1, N * 2), device=device)[:, ::2],
                scale_recipe_a=ScalingType.RowWise,
                scale_recipe_b=ScalingType.RowWise,
                out_dtype=torch.bfloat16,
            )

        if "mps" in device:
            scale = torch.ones((), device=device)
            with self.assertRaisesRegex(ValueError, "K and N to be divisible by 16"):
                scaled_mm_wrap(x_fp8[:, 8:], y_fp8[8:], scale, scale)
            with self.assertRaisesRegex(ValueError, "mat_a storage offset and leading stride"):
                scaled_mm_wrap(x_fp8[:, 8:K - 8], y_fp8[:K - 16], scale, scale)
            with self.assertRaisesRegex(ValueError, "mat_b storage offset and leading stride"):
                scaled_mm_wrap(x_fp8[:, :K - 16], y_fp8[8:K - 8], scale, scale)

        def e5m2():
            out = scaled_mm_wrap(
                x_fp8,
                y_fp8.to(e5m2_type),
                scale_a=torch.ones((M, 1), device=device),
                scale_b=torch.ones((1, N), device=device),
                out_dtype=torch.bfloat16,
            )
            return out

        is_cuda_device = "cuda" in device
        is_xpu_device = "xpu" in device

        if "mps" in device:
            # MPS has no float8_e5m2 dtype
            with self.assertRaisesRegex(RuntimeError, "Undefined type Float8_e5m2"):
                e5m2()
        elif is_xpu_device or not is_cuda_device:
            out = e5m2()
            self.assertEqual(out, torch.ones_like(out) * 128.)
        elif (torch.cuda.get_device_capability() == (9, 0) and
              torch.version.cuda and torch.version.cuda >= "12.9"):
            out = e5m2()
            self.assertEqual(out, torch.ones_like(out) * 128.)
        elif torch.version.hip:
            with self.assertRaisesRegex(
                ValueError,
                r"expected mat_b\.dtype\(\) to be at::kFloat8_e4m3fn(uz)?, but got c10::Float8_e5m2(fnuz)?"
            ):
                e5m2()
        else:
            with self.assertRaisesRegex(
                RuntimeError,
                r"Expected b\.dtype\(\) == at::kFloat8_e4m3fn to be true, but got false\.",
            ):
                e5m2()

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8 or (IS_WINDOWS and not torch.version.hip), f8_msg)
    @parametrize("base_dtype", [torch.bfloat16, torch.float16, torch.float32])
    @parametrize("shapes", [
        (128, 512, 256),
    ])
    @with_tf32_off
    @decorateIf(
        unittest.skip('hipblaslt rowwise _scaled_mm only supports BFloat16'),
        lambda p: p['base_dtype'] is torch.float32 and torch.version.hip,
    )
    @decorateIf(
        unittest.skip('hipblaslt rowwise _scaled_mm only supports BFloat16'),
        lambda p: p['base_dtype'] is torch.float16 and torch.version.hip,
    )
    @decorateIf(
        unittest.skip('Need sm90+ for row-wise fp8 w/ cuBLAS'),
        lambda p: p['base_dtype'] is torch.float16 and torch.cuda.is_available() and (torch.cuda.get_device_capability() < (9, 0)),
    )
    def test_scaled_mm_vs_emulated_row_wise(self, base_dtype, shapes, device):
        M, K, N = shapes
        # Fp32 out_dtype works on the cuBLAS row-wise path when available; otherwise
        # the CUTLASS row-wise fallback now covers the no-bias case.
        if base_dtype is torch.float32:
            if torch.version.hip:
                raise unittest.SkipTest("hipblaslt rowwise _scaled_mm only supports BFloat16")

        if base_dtype is torch.float16:
            if torch.version.hip:
                raise unittest.SkipTest("hipblaslt rowwise _scaled_mm only supports BFloat16")
            if torch.cuda.is_available() and torch.cuda.get_device_capability() < (9, 0):
                raise unittest.SkipTest("Need sm90+ for row-wise fp8 w/ cuBLAS")

        torch.manual_seed(42)
        input_dtype = e4m3_type
        output_dtype = base_dtype

        x = random_matrix_with_scaled_reduction_dim(M, K, dtype=base_dtype, device=device, reduction_dim=-1)
        y = random_matrix_with_scaled_reduction_dim(N, K, dtype=base_dtype, device=device, reduction_dim=-1).t()
        bias = None
        if base_dtype in {torch.bfloat16, torch.float16}:
            bias = torch.randn((N,), device=device, dtype=base_dtype)

        x_scales = tensor_to_scale(x, input_dtype, dim=1).float()
        y_scales = tensor_to_scale(y, input_dtype, dim=0).float()

        x_fp8 = to_fp8_saturated(x * x_scales, e4m3_type)
        y_fp8 = to_fp8_saturated(y * y_scales, e4m3_type)

        def test():
            # Calculate actual F8 mm
            out_scaled_mm = scaled_mm_wrap(
                x_fp8,
                y_fp8,
                scale_a=x_scales.reciprocal(),
                scale_b=y_scales.reciprocal(),
                out_dtype=output_dtype,
                bias=bias
            )

            # Calculate emulated F8 mm
            out_emulated = mm_float8_emulated(
                x_fp8, x_scales, y_fp8, y_scales, output_dtype, bias
            )

            if base_dtype in {torch.bfloat16, torch.float16}:
                atol, rtol = 7e-2, 7e-2
            elif base_dtype is torch.float32:
                # Backend routing may choose cuBLAS or the CUTLASS fallback; use a
                # conservative element-wise tolerance for CUDA fp32 row-wise while
                # keeping cosine strict.
                atol, rtol = 5e-3, 5e-3
            else:
                atol, rtol = 2e-3, 2e-3

            self.assertEqual(out_scaled_mm, out_emulated, atol=atol, rtol=rtol)

            cosine_sim = torch.nn.functional.cosine_similarity(
                out_emulated.flatten().float(), out_scaled_mm.flatten().float(), dim=0
            )
            self.assertGreaterEqual(float(cosine_sim), 0.999)

        # fp32 output is now supported on both the cuBLAS and CUTLASS row-wise paths.
        test()

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8 or (IS_WINDOWS and not torch.version.hip), f8_msg)
    @parametrize("output_dtype", [torch.bfloat16, torch.float16, torch.float32])
    @parametrize("wrap_v2", [True, False])
    @with_tf32_off
    @decorateIf(
        unittest.skip('hipblaslt rowwise _scaled_mm only supports BFloat16'),
        lambda p: torch.version.hip and p['output_dtype'] is not torch.bfloat16,
    )
    @decorateIf(
        unittest.skip('MPS only implements _scaled_mm_v2'),
        lambda p: 'mps' in p['device'] and (not p['wrap_v2']),
    )
    def test_scaled_mm_row_wise_no_bias_output_dtypes(self, output_dtype, wrap_v2, device):
        # No-bias row-wise binds the output dtype directly; this covers bf16/fp16/fp32
        # through both public entry points. Backend routing may still choose cuBLAS or
        # the CUTLASS fallback depending on CUDA version / arch.
        if torch.version.hip and output_dtype is not torch.bfloat16:
            raise unittest.SkipTest("hipblaslt rowwise _scaled_mm only supports BFloat16")
        if "mps" in device and not wrap_v2:
            raise unittest.SkipTest("MPS only implements _scaled_mm_v2")

        M, K, N = 256, 512, 768
        torch.manual_seed(42)
        input_dtype = e4m3_type
        x = random_matrix_with_scaled_reduction_dim(M, K, dtype=torch.float32, device=device, reduction_dim=-1)
        y = random_matrix_with_scaled_reduction_dim(N, K, dtype=torch.float32, device=device, reduction_dim=-1).t()
        x_scales = tensor_to_scale(x, input_dtype, dim=1).float()
        y_scales = tensor_to_scale(y, input_dtype, dim=0).float()
        x_fp8 = to_fp8_saturated(x * x_scales, e4m3_type)
        y_fp8 = to_fp8_saturated(y * y_scales, e4m3_type)

        out = scaled_mm_wrap(
            x_fp8,
            y_fp8,
            scale_a=x_scales.reciprocal(),
            scale_b=y_scales.reciprocal(),
            out_dtype=output_dtype,
            bias=None,
            wrap_v2=wrap_v2,
        )
        out_emulated = mm_float8_emulated(x_fp8, x_scales, y_fp8, y_scales, output_dtype, None)

        self.assertEqual(out.dtype, output_dtype)
        # fp32 differs from the emulated reference only in accumulation order, so compare
        # by cosine similarity (robust to kernel differences) rather than element-wise.
        if output_dtype is torch.float32:
            cosine_sim = torch.nn.functional.cosine_similarity(
                out.flatten().float(), out_emulated.flatten().float(), dim=0
            )
            self.assertGreaterEqual(float(cosine_sim), 0.999)
        else:
            self.assertEqual(out, out_emulated, atol=7e-2, rtol=7e-2)

    @onlyAccelerator
    @skipMPS
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8 or IS_WINDOWS, f8_msg)
    @skipCUDAIf(not IS_SM90, "DeepSeek style (1x128, 128x128) blockwise scaling requires SM90 (Hopper)")
    @skipCUDAIf(
        _get_torch_cuda_version() < (12, 9),
        "cuBLAS blockwise scaling added in CUDA 12.9",
    )
    @parametrize("output_dtype", [torch.bfloat16, torch.float32])
    @parametrize("lhs_block,rhs_block", [(1, 1), (128, 1), (1, 128)])
    @parametrize("M,N,K", [
        # Nice size
        (256, 768, 512),
        # Requires padding for 128x128 scale
        (384, 128, 1280),
        # M=N=K for eyes test
        (512, 512, 512),
    ])
    @parametrize("test_case", [
        "x_eye_b_eye",
        "x_ones_y_ones_calc_scales",
        "x_ones_y_ones_set_scales",
        "x_ones_y_ones_modify_scales",
        "data_random_scales_one",
        "data_random_calc_scales",
    ])
    @parametrize("scale_dtype", [torch.float32, torch.float8_e8m0fnu])
    @decorateIf(
        unittest.skip('e8m0fnu blockwise scales only supported on XPU'),
        lambda p: p['scale_dtype'] == torch.float8_e8m0fnu and 'xpu' not in str(p['device']),
    )
    def test_scaled_mm_block_wise_numerics(self, output_dtype, lhs_block, rhs_block, M, N, K, test_case, scale_dtype, device):
        """
        subsume test_scaled_mm_vs_emulated_block_wise for random inputs, random scales,
        do some other functional tests as well.

        # Inputs (as generated are):
        #   A: [M, K]
        #   B: [N, K]
        #
        # then scales are, for the 3 combinations:
        # Scale shapes are the same for CUDA and XPU (only strides differ).
        # For CUDA, scales use column-major strides;
        # XPU accepts any stride, but prefers row-major. XPU doesn't do L4 padding
        #   1x128 x 1x128:
        #     As: [M, K // 128], stride: [1, M] -> scale.t().contiguous().t()
        #     Bs: [N, K // 128], stride: [1, N] -> scale.t().contiguous().t()
        #   1x128 x 128x128
        #     L4 = round_up(K // 128, 4)
        #     As: [M, K // 128], stride: [1, M]   -> scale.t().contiguous().t()
        #     Bs: [L4, N // 128], stride: [1, L4] -> scale.t()
        #   128x128 x 1x128
        #     L4 = round_up(K // 128, 4)
        #     As: [L4, M // 128], stride: [1, L4]
        #     Bs: [N, K // 128], stride: [1, N]
        """
        torch.manual_seed(42)

        is_xpu = "xpu" in str(device)
        if scale_dtype == torch.float8_e8m0fnu and not is_xpu:
            self.skipTest("e8m0fnu blockwise scales only supported on XPU")

        def _adjust_lhs_scale(x_fp8, x_scales, lhs_block):
            M, K = x_fp8.shape
            x_scales_original = x_scales.clone()
            # 1x128 blocks need scales to be outer-dim-major
            if lhs_block == 1:
                lhs_recipe = ScalingType.BlockWise1x128
                x_hp = hp_from_1x128(x_fp8, x_scales_original)
                # Shape [M, K//128] for both CUDA and XPU.
                # cuBLAS requires column-major stride (1, M); XPU also accepts this.
                x_scales = x_scales.t().contiguous().t()
                if not (x_scales.shape[0] == M and x_scales.shape[1] == K // 128):
                    raise AssertionError(f"{x_scales.shape=}")
                if not (x_scales.stride(0) == 1 and x_scales.stride(1) in [1, M]):
                    raise AssertionError(f"{x_scales.stride=}")
            else:
                lhs_recipe = ScalingType.BlockWise128x128
                x_hp = hp_from_128x128(x_fp8, x_scales_original)
                if is_xpu:
                    # XPU: same shape as CUDA v2 without L4: [K//128, M//128]
                    x_scales = x_scales_original.t()
                else:
                    # cuBLAS: shape [L4, M//128] where L4=round_up(K//128, 4)
                    x_scales, pad_amount = _pad_128x128_scales(x_scales)
                    # scales in [M // 128, L4] -> [L4, M // 128]
                    x_scales = x_scales.t()

            return x_hp, lhs_recipe, x_scales, x_scales_original

        def _adjust_rhs_scale(y_fp8, y_scales, rhs_block):
            N, K = y_fp8.shape
            y_scales_original = y_scales.clone()

            if rhs_block == 1:
                rhs_recipe = ScalingType.BlockWise1x128
                y_hp = hp_from_1x128(y_fp8, y_scales_original)
                # Shape [N, K//128] for both CUDA and XPU.
                # cuBLAS requires column-major stride (1, N); XPU C++ internally
                # transposes to [K//128, N] row-major for oneDNN.
                y_scales = y_scales.t().contiguous().t()
                if not (y_scales.shape[0] == N and y_scales.shape[1] == K // 128):
                    raise AssertionError(f"{y_scales.shape=}")
                if not (y_scales.stride(0) == 1 and y_scales.stride(1) in [1, N]):
                    raise AssertionError(f"{y_scales.stride=}")
            else:
                rhs_recipe = ScalingType.BlockWise128x128
                y_hp = hp_from_128x128(y_fp8, y_scales_original)
                if is_xpu:
                    # XPU: same shape as CUDA v2 without L4: [K//128, N//128]
                    y_scales = y_scales_original.t()
                else:
                    # cuBLAS: shape [L4, N//128] where L4=round_up(K//128, 4)
                    y_scales, pad_amount = _pad_128x128_scales(y_scales)
                    # Scale in [N // 128, L4] -> [L4, N // 128]
                    y_scales = y_scales.t()


            return y_hp, rhs_recipe, y_scales, y_scales_original

        def _build_lhs(x, lhs_block):
            M, K = x.shape

            x_fp8, x_scales = tensor_to_scale_block(x, e4m3_type, lhs_block, 128, scale_dtype=scale_dtype)
            x_scales_original = x_scales

            x_hp, x_recipe, x_scales, x_scales_original = _adjust_lhs_scale(x_fp8, x_scales, lhs_block)

            return x_hp, x_recipe, x_fp8, x_scales, x_scales_original

        def _build_rhs(y, rhs_block):
            N, K = y.shape

            y_fp8, y_scales = tensor_to_scale_block(y, e4m3_type, rhs_block, 128, scale_dtype=scale_dtype)
            y_hp, y_recipe, y_scales, y_scales_original = _adjust_rhs_scale(y_fp8, y_scales, rhs_block)

            return y_hp, y_recipe, y_fp8, y_scales, y_scales_original

        def _run_test(x_hp, x_recipe, x_fp8, x_scales, x_scales_original,
                      y_hp, y_recipe, y_fp8, y_scales, y_scales_original):

            # Calculate actual F8 mm
            out_scaled_mm = scaled_mm_wrap(
                x_fp8,
                y_fp8.t(),
                scale_a=x_scales,
                scale_recipe_a=x_recipe,
                scale_b=y_scales,
                scale_recipe_b=y_recipe,
                out_dtype=output_dtype,
            )

            # Calculate emulated F8 mm
            out_emulated = mm_float8_emulated_block(
                x_fp8,
                x_scales_original,
                y_fp8.t(),
                y_scales_original.t(),
                output_dtype
            )

            cosine_sim = torch.nn.functional.cosine_similarity(
                out_emulated.flatten().float(), (x @ y.t()).flatten().float(), dim=0
            )
            self.assertGreaterEqual(float(cosine_sim), 0.999)

            cosine_sim = torch.nn.functional.cosine_similarity(
                out_scaled_mm.flatten().float(), out_emulated.flatten().float(), dim=0
            )
            self.assertGreaterEqual(float(cosine_sim), 0.999)

            if output_dtype in {torch.bfloat16, torch.float16}:
                atol, rtol = 6e-1, 7e-2
            else:
                atol, rtol = 7e-1, 2e-3

            self.assertEqual(out_scaled_mm, out_emulated.to(output_dtype), atol=atol, rtol=rtol)

            # One last check against the full-precision reference, to ensure we
            # didn't mess up the scaling itself and made the test trivial.
            cosine_sim = torch.nn.functional.cosine_similarity(
                out_scaled_mm.flatten().float(), (x @ y.t()).flatten().float(), dim=0
            )
            self.assertGreaterEqual(float(cosine_sim), 0.999)

        def _build_constant_scale(t, block, val):
            M, K = t.shape

            if block == 1:
                scale_shape = M, K // 128
            else:
                scale_shape = M // 128, K // 128

            scale = torch.full(scale_shape, val, device=device, dtype=scale_dtype)

            return scale

        def hp_to_scaled(t, scale, block):
            if block == 1:
                return hp_to_1x128(t, scale)
            else:
                return hp_to_128x128(t, scale)

        e4m3_type = torch.float8_e4m3fn

        if test_case == "x_eye_b_eye":
            if M != K or M != N:
                return unittest.skip("a_eye_b_eye only defined for M = N = K")
            x = torch.eye(M, device=device)
            y = torch.eye(M, device=device)

            x_hp, x_recipe, x_fp8, x_scales, x_scales_original = _build_lhs(x, lhs_block)
            y_hp, y_recipe, y_fp8, y_scales, y_scales_original = _build_rhs(y, rhs_block)
        elif test_case == "x_ones_y_ones_calc_scales":
            x = torch.full((M, K), 1.0, device=device)
            y = torch.full((N, K), 1.0, device=device)

            x_hp, x_recipe, x_fp8, x_scales, x_scales_original = _build_lhs(x, lhs_block)
            y_hp, y_recipe, y_fp8, y_scales, y_scales_original = _build_rhs(y, rhs_block)
        elif test_case in ["x_ones_y_ones_set_scales", "x_ones_y_ones_modify_scales"]:
            x = torch.full((M, K), 1.0, device=device)
            y = torch.full((N, K), 1.0, device=device)

            x_scales = _build_constant_scale(x, lhs_block, 1.)
            y_scales = _build_constant_scale(y, rhs_block, 1.)

            if "modify" in test_case:
                x_scales[0, 0] = 4.
                y_scales[-1, -1] = 4.

            x_fp8 = hp_to_scaled(x, x_scales, lhs_block)
            y_fp8 = hp_to_scaled(y, y_scales, rhs_block)

            x_hp, x_recipe, x_scales, x_scales_original = _adjust_lhs_scale(x_fp8, x_scales, lhs_block)
            y_hp, y_recipe, y_scales, y_scales_original = _adjust_rhs_scale(y_fp8, y_scales, rhs_block)
        elif test_case == "data_random_scales_one":
            x = torch.randint(0, 255, (M, K), device=device, dtype=torch.uint8).to(torch.bfloat16)
            y = torch.randint(0, 255, (N, K), device=device, dtype=torch.uint8).to(torch.bfloat16)

            x_scales = _build_constant_scale(x, lhs_block, 1.)
            y_scales = _build_constant_scale(y, rhs_block, 1.)

            x_fp8 = hp_to_scaled(x, x_scales, lhs_block)
            y_fp8 = hp_to_scaled(y, y_scales, rhs_block)

            x_hp, x_recipe, x_scales, x_scales_original = _adjust_lhs_scale(x_fp8, x_scales, lhs_block)
            y_hp, y_recipe, y_scales, y_scales_original = _adjust_rhs_scale(y_fp8, y_scales, rhs_block)
        elif test_case == "data_random_calc_scales":
            # Note: Old test_scaled_mm_vs_emulated_block_wise test case
            x = torch.randn(M, K, device=device, dtype=output_dtype)
            y = torch.randn(N, K, device=device, dtype=output_dtype) * 1e-3

            x_hp, x_recipe, x_fp8, x_scales, x_scales_original = _build_lhs(x, lhs_block)
            y_hp, y_recipe, y_fp8, y_scales, y_scales_original = _build_rhs(y, rhs_block)
        else:
            raise ValueError("Unknown test-case passed")

        _run_test(x_hp, x_recipe, x_fp8, x_scales, x_scales_original,
                  y_hp, y_recipe, y_fp8, y_scales, y_scales_original)


    @onlyAccelerator
    @skipMPS
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8 or IS_WINDOWS, f8_msg)
    @skipCUDAIf(not IS_SM90, "DeepSeek style (1x128, 128x128) blockwise scaling requires SM90 (Hopper)")
    @skipCUDAIf(
        _get_torch_cuda_version() < (12, 9),
        "cuBLAS blockwise scaling added in CUDA 12.9",
    )
    @parametrize("output_dtype", [torch.bfloat16, torch.float32])
    @parametrize("lhs_block,rhs_block", [(1, 1), (128, 1), (1, 128)])
    @parametrize("M,N,K", [(256, 128, 256), (256, 256, 128)])
    @parametrize("scale_dtype", [torch.float32, torch.float8_e8m0fnu])
    @decorateIf(
        unittest.skip('e8m0fnu blockwise scales only supported on XPU'),
        lambda p: p['scale_dtype'] == torch.float8_e8m0fnu and 'xpu' not in str(p['device']),
    )
    def test_scaled_mm_vs_emulated_block_wise_verify_small_shapes(
        self, output_dtype, lhs_block, rhs_block, M, N, K, scale_dtype, device
    ):
        is_xpu = "xpu" in str(device)
        if scale_dtype == torch.float8_e8m0fnu and not is_xpu:
            self.skipTest("e8m0fnu blockwise scales only supported on XPU")

        torch.manual_seed(42)

        x = torch.randn(M, K, device=device, dtype=output_dtype).pow(3)
        y = torch.randn(N, K, device=device, dtype=output_dtype).pow(3)

        x_fp8, x_scales = tensor_to_scale_block(x, e4m3_type, lhs_block, 128, scale_dtype=scale_dtype)
        y_fp8, y_scales = tensor_to_scale_block(y, e4m3_type, rhs_block, 128, scale_dtype=scale_dtype)

        x_scales_original = x_scales
        y_scales_original = y_scales
        # 1x128 blocks need scales to be outer-dim-major

        if lhs_block == 1:
            lhs_recipe = ScalingType.BlockWise1x128
            # shape [M, K//128].
            x_scales = x_scales.t().contiguous().t()
            if not (x_scales.shape[0] == M and x_scales.shape[1] == K // 128):
                raise AssertionError(f"{x_scales.shape=}")
            if not (x_scales.stride(0) == 1 and x_scales.stride(1) in [1, M]):
                raise AssertionError(f"{x_scales.stride=}")
        else:
            lhs_recipe = ScalingType.BlockWise128x128
            if is_xpu:
                # XPU: same shape as CUDA v2 without L4: [K//128, M//128]
                x_scales = x_scales_original.t()
            else:
                # cuBLAS: shape [L4, M//128] where L4=round_up(K//128, 4)
                x_scales, pad_amount = _pad_128x128_scales(x_scales)
                # scales in [M // 128, L4] -> [L4, M // 128]
                x_scales = x_scales.t()

        if rhs_block == 1:
            rhs_recipe = ScalingType.BlockWise1x128
            # shape [N, K//128].
            y_scales = y_scales.t().contiguous().t()
            if not (y_scales.shape[0] == N and y_scales.shape[1] == K // 128):
                raise AssertionError(f"{y_scales.shape=}")
            if not (y_scales.stride(0) == 1 and y_scales.stride(1) in [1, N]):
                raise AssertionError(f"{y_scales.stride=}")
        else:
            rhs_recipe = ScalingType.BlockWise128x128
            if is_xpu:
                # XPU: same shape as CUDA v2 without L4: [K//128, N//128]
                y_scales = y_scales_original.t()
            else:
                # cuBLAS: shape [L4, N//128] where L4=round_up(K//128, 4)
                y_scales, pad_amount = _pad_128x128_scales(y_scales)
                # Scale in [N // 128, L4] -> [L4, N // 128]
                y_scales = y_scales.t()

        # Verify that actual F8 mm doesn't error
        scaled_mm_wrap(
            x_fp8,
            y_fp8.t(),
            scale_a=x_scales,
            scale_recipe_a=lhs_recipe,
            # Note: No more .t() on scale_b, not necessary.
            scale_b=y_scales,
            scale_recipe_b=rhs_recipe,
            out_dtype=output_dtype,
        )

        # Verify that emulated F8 mm doesn't error
        mm_float8_emulated_block(
            x_fp8,
            x_scales_original,
            y_fp8.t(),
            y_scales_original.t(),
            output_dtype
        )

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("which_dim_zero", [0, 1, 2])
    @parametrize("use_torch_compile", [False, True])
    @decorateIf(xfailIfNoAcceleratorTriton, lambda p: p['use_torch_compile'] and 'mps' not in p['device'])
    def test_zero_dim_tensorwise(self, which_dim_zero, use_torch_compile, device) -> None:
        x_dtype, y_dtype = e4m3_type, e4m3_type
        out_dtype = torch.bfloat16
        M, K, N = 32, 32, 32
        if which_dim_zero == 0:
            M = 0
        elif which_dim_zero == 1:
            K = 0
        elif which_dim_zero == 2:
            N = 0

        x_fp8 = torch.zeros(M, K, device=device).to(x_dtype)
        y_fp8 = torch.zeros(N, K, device=device, dtype=y_dtype).t()
        out_fp32 = torch.mm(x_fp8.to(torch.float), y_fp8.to(torch.float))
        scale_a = torch.tensor(float('-inf'), device=device)
        scale_b = torch.tensor(float('-inf'), device=device)
        f = scaled_mm_wrap
        if use_torch_compile:
            f = torch.compile(scaled_mm_wrap)
        out_fp8 = f(x_fp8, y_fp8, scale_a, scale_b, out_dtype=out_dtype)
        self.assertEqual(out_dtype, out_fp8.dtype)
        self.assertEqual(out_fp32, out_fp8.to(torch.float))

    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_MX_GEMM, mx_skip_msg)
    @parametrize("mkn", [
        # Nice shapes
        (128, 128, 128),
        (256, 256, 256),
        (128, 256, 512),
        (256, 512, 128),
        (512, 128, 256),

        # Very unbalanced
        (1023, 64, 48),
        (31, 1024, 64),
        (45, 96, 1024),

        # Mixed large and small
        (2, 1024, 128),
        (127, 96, 1024),
        (1025, 128, 96)
    ], name_fn=lambda mkn: f"{mkn[0]}_{mkn[1]}_{mkn[2]}")
    @decorateIf(
        unittest.skip('NVFP4 numerics require Xe2+ on XPU'),
        lambda p: 'xpu' in p['device'] and (not Xe2_Or_Later),
    )
    def test_blockwise_nvfp4_with_global_scale(self, mkn, device) -> None:
        if "xpu" in device and not Xe2_Or_Later:
            raise unittest.SkipTest("NVFP4 numerics require Xe2+ on XPU")
        if torch.version.hip and not rocm_nvfp4_supported():
            raise unittest.SkipTest("nvfp4 on ROCm requires gfx1250 and ROCm 10.0, skipping")
        M, K, N = mkn
        if torch.version.hip and not (M % 2 == 0 and N % 2 == 0 and K % 16 == 0):
            raise unittest.SkipTest("gfx1250 NVFP4 requires even M and N and K a multiple of 16, skipping")
        BLOCK_SIZE = 16
        # Note: SQNR target from `test_blockwise_mxfp8_nvfp4_mxfp4_numerics` test
        approx_match_sqnr_target = 15.8

        A_ref = torch.randn((M, K), device=device, dtype=torch.bfloat16) * 1000
        B_ref = torch.randn((N, K), device=device, dtype=torch.bfloat16) * 1000

        A, A_scale, A_global_scale = data_to_nvfp4_with_global_scale(A_ref, BLOCK_SIZE)
        B, B_scale, B_global_scale = data_to_nvfp4_with_global_scale(B_ref, BLOCK_SIZE)

        if torch.version.cuda:
            A_scale = to_blocked(A_scale)
            B_scale = to_blocked(B_scale)
            swizzle = [SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE]
        elif torch.version.hip:
            A_scale = to_mx_swizzled_gfx1250(A_scale, BLOCK_SIZE)
            B_scale = to_mx_swizzled_gfx1250(B_scale, BLOCK_SIZE)
            swizzle = [SwizzleType.SWIZZLE_128, SwizzleType.NO_SWIZZLE]
        else:
            swizzle = [SwizzleType.NO_SWIZZLE, SwizzleType.NO_SWIZZLE]

        C_ref = A_ref @ B_ref.t()

        C = scaled_mm(
            A,
            B.t(),
            scale_a=[A_scale, A_global_scale],
            scale_recipe_a=[ScalingType.BlockWise1x16, ScalingType.TensorWise],
            scale_b=[B_scale, B_global_scale],
            scale_recipe_b=[ScalingType.BlockWise1x16, ScalingType.TensorWise],
            swizzle_a=swizzle,
            swizzle_b=swizzle,
            output_dtype=torch.bfloat16,
        )

        sqnr = compute_error(C_ref, C)
        if sqnr.item() <= approx_match_sqnr_target:
            raise AssertionError(f"sqnr {sqnr.item()} should be > {approx_match_sqnr_target}")

    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_MX_GEMM, mx_skip_msg)
    @parametrize("test_case_name", [
        "a_eye_b_eye",
        "a_ones_b_ones",
        "a_ones_modified_b_ones",
        "a_ones_b_ones_modified",
        "a_scale_modified_b_ones",
        "a_ones_b_scale_modified",
        "data_random_scales_one",
        "data_random_scales_from_data",
    ])
    @parametrize("fast_accum", [False, True])
    @parametrize("mkn", [
        # Nice shapes
        (128, 128, 128),
        (256, 256, 256),
        (128, 256, 512),
        (256, 512, 128),
        (512, 128, 256),

        # Non block multiples
        (65, 96, 112),
        (197, 224, 272),
        # K not multiple of 32 (skipped for fp4)
        (197, 240, 272),

        # Very unbalanced
        (1023, 64, 48),
        (31, 1024, 64),
        (45, 96, 1024),

        # Mixed large and small
        (2, 1024, 128),
        (127, 96, 1024),
        (1025, 128, 96)
    ], name_fn=lambda mkn: f"{mkn[0]}_{mkn[1]}_{mkn[2]}")
    @parametrize("recipe", ["mxfp8", "mxfp4", "nvfp4"])
    @decorateIf(
        unittest.skip('nvfp4 on ROCm requires gfx1250 and ROCm 10.0, skipping'),
        lambda p: torch.version.hip and p['recipe'] == 'nvfp4' and not rocm_nvfp4_supported(),
    )
    @decorateIf(
        unittest.skip('fast_accum not supported in nvfp4/mxfp4 cublas gemm, skipping'),
        lambda p: (p['recipe'] == 'nvfp4' or p['recipe'] == 'mxfp4') and p['fast_accum'],
    )
    @decorateIf(
        unittest.skip('MXFP4 on CUDA only supported on B200/B300'),
        lambda p: p['recipe'] == 'mxfp4' and IS_SM12X,
    )
    @decorateIf(
        unittest.skip('fast_accum not supported on XPU, skipping'),
        lambda p: 'xpu' in p['device'] and p['fast_accum'],
    )
    @decorateIf(
        unittest.skip('NVFP4 numerics require Xe2+ on XPU'),
        lambda p: 'xpu' in p['device'] and p['recipe'] == 'nvfp4' and (not Xe2_Or_Later),
    )
    @decorateIf(
        unittest.skip('MXFP4 is not supported on MPS'),
        lambda p: 'mps' in p['device'] and p['recipe'] == 'mxfp4',
    )
    @decorateIf(
        unittest.skip('K must be divisible by 32 for nvfp4 cublas gemm, skipping'),
        lambda p: p['recipe'] == 'nvfp4' and p['mkn'][1] % 32 != 0,
    )
    @decorateIf(
        unittest.skip('M and N must be multiples of 16 and K must be a multiple of 128 for NO_SWIZZLE on ROCm, skipping'),
        lambda p: torch.version.hip and p['recipe'] in ('mxfp8', 'mxfp4') and (not rocm_mx_swizzle(torch.float4_e2m1fn_x2 if p['recipe'] == 'mxfp4' else torch.float8_e4m3fn)) and (not (p['mkn'][0] % 16 == 0 and p['mkn'][1] % 128 == 0 and (p['mkn'][2] % 16 == 0))),
    )
    @decorateIf(
        unittest.skip('K must be divisible by the scale block size'),
        lambda p: p['mkn'][1] % (16 if p['recipe'] == 'nvfp4' else 32) != 0,
    )
    @decorateIf(
        unittest.skip('this test is only defined for M == K == N, skipping'),
        lambda p: p['test_case_name'] == 'a_eye_b_eye' and (not p['mkn'][0] == p['mkn'][1] == p['mkn'][2]),
    )
    def test_blockwise_mxfp8_nvfp4_mxfp4_numerics(self, test_case_name, fast_accum, mkn, recipe, device) -> None:
        if torch.version.hip and recipe == "nvfp4" and not rocm_nvfp4_supported():
            raise unittest.SkipTest("nvfp4 on ROCm requires gfx1250 and ROCm 10.0, skipping")
        if (recipe == "nvfp4" or recipe == "mxfp4") and fast_accum:
            raise unittest.SkipTest("fast_accum not supported in nvfp4/mxfp4 cublas gemm, skipping")
        if recipe == "mxfp4" and IS_SM12X:
            raise unittest.SkipTest("MXFP4 on CUDA only supported on SM10x/SM11x")
        if "xpu" in device:
            if fast_accum:
                raise unittest.SkipTest("fast_accum not supported on XPU, skipping")
            if recipe == "nvfp4" and not Xe2_Or_Later:
                raise unittest.SkipTest("NVFP4 numerics require Xe2+ on XPU")
        if "mps" in device and recipe == "mxfp4":
            raise unittest.SkipTest("MXFP4 is not supported on MPS")
        M, K, N = mkn
        if recipe == "nvfp4" and K % 32 != 0:
            raise unittest.SkipTest("K must be divisible by 32 for nvfp4 cublas gemm, skipping")

        if torch.version.hip and recipe in ("mxfp8", "mxfp4"):
            mat_dtype = torch.float4_e2m1fn_x2 if recipe == "mxfp4" else torch.float8_e4m3fn
            # SWIZZLE_32_8 only requires K % 32, checked via BLOCK_SIZE below,
            # except gfx1250 MX FP4, which also needs even M and N.
            # NO_SWIZZLE requires M and N multiples of 16 and K a multiple of 128.
            if not rocm_mx_swizzle(mat_dtype) and not (M % 16 == 0 and K % 128 == 0 and N % 16 == 0):
                raise unittest.SkipTest("M and N must be multiples of 16 and K must be a multiple of 128 for NO_SWIZZLE on ROCm, skipping")
            if recipe == "mxfp4" and is_gfx1250_family() and (M % 2 != 0 or N % 2 != 0 or K % 32 != 0):
                raise unittest.SkipTest("gfx1250 MX FP4 requires even M and N and K a multiple of 32, skipping")

        if torch.version.hip and recipe == "nvfp4" and rocm_nvfp4_supported() and (M % 2 != 0 or N % 2 != 0 or K % 16 != 0):
            raise unittest.SkipTest("gfx1250 NVFP4 requires even M and N and K a multiple of 16, skipping")

        fp4_scaling_dtype = torch.float8_e8m0fnu if recipe == "mxfp4" else torch.float8_e4m3fn
        BLOCK_SIZE = 16 if recipe == "nvfp4" else 32

        if K % BLOCK_SIZE != 0:
            raise unittest.SkipTest(f"K ({K}) must be divisible by BLOCK_SIZE ({BLOCK_SIZE}), skipping")

        require_exact_match = True
        approx_match_sqnr_target = 22.0

        if test_case_name == "a_eye_b_eye":
            if not ((M == K) and (M == N)):
                raise unittest.SkipTest("this test is only defined for M == K == N, skipping")
            A_ref = torch.eye(M, device=device, dtype=torch.bfloat16)
            B_ref = torch.eye(M, device=device, dtype=torch.bfloat16)

            if recipe == "mxfp8":
                A = A_ref.to(torch.float8_e4m3fn)
                B = B_ref.to(torch.float8_e4m3fn)
                A_scale = torch.full((M, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu)
                B_scale = torch.full((N, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu)
            else:  # nvfp4 # mxfp4
                A = _float32_to_float4_e2m1fn_x2(A_ref.float())
                B = _float32_to_float4_e2m1fn_x2(B_ref.float())
                A_scale = torch.full((M, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=fp4_scaling_dtype)
                B_scale = torch.full((N, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=fp4_scaling_dtype)

        elif test_case_name == "a_ones_b_ones":
            A_ref = torch.ones(M, K, device=device, dtype=torch.bfloat16)
            B_ref = torch.ones(N, K, device=device, dtype=torch.bfloat16)

            if recipe == "mxfp8":
                A = A_ref.to(torch.float8_e4m3fn)
                B = B_ref.to(torch.float8_e4m3fn)
                A_scale = torch.full((M, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu)
                B_scale = torch.full((N, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu)
            else:  # nvfp4 # mxfp4
                A = _float32_to_float4_e2m1fn_x2(A_ref.float())
                B = _float32_to_float4_e2m1fn_x2(B_ref.float())
                A_scale = torch.full((M, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=fp4_scaling_dtype)
                B_scale = torch.full((N, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=fp4_scaling_dtype)

        elif test_case_name == "a_ones_modified_b_ones":
            A_ref = torch.ones(M, K, device=device, dtype=torch.bfloat16)
            B_ref = torch.ones(N, K, device=device, dtype=torch.bfloat16)
            A_ref[1][0:BLOCK_SIZE] = 2

            if recipe == "mxfp8":
                A = A_ref.to(torch.float8_e4m3fn)
                B = B_ref.to(torch.float8_e4m3fn)
                A_scale = torch.full((M, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu)
                B_scale = torch.full((N, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu)
            else:  # nvfp4 # mxfp4
                A = _float32_to_float4_e2m1fn_x2(A_ref.float())
                B = _float32_to_float4_e2m1fn_x2(B_ref.float())
                A_scale = torch.full((M, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=fp4_scaling_dtype)
                B_scale = torch.full((N, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=fp4_scaling_dtype)

        elif test_case_name == "a_ones_b_ones_modified":
            A_ref = torch.ones(M, K, device=device, dtype=torch.bfloat16)
            B_ref = torch.ones(N, K, device=device, dtype=torch.bfloat16)
            B_ref[1][0:BLOCK_SIZE] = 2

            if recipe == "mxfp8":
                A = A_ref.to(torch.float8_e4m3fn)
                B = B_ref.to(torch.float8_e4m3fn)
                A_scale = torch.full((M, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu)
                B_scale = torch.full((N, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu)
            else:  # nvfp4 # mxfp4
                A = _float32_to_float4_e2m1fn_x2(A_ref.float())
                B = _float32_to_float4_e2m1fn_x2(B_ref.float())
                A_scale = torch.full((M, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=fp4_scaling_dtype)
                B_scale = torch.full((N, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=fp4_scaling_dtype)

        elif test_case_name == "a_scale_modified_b_ones":
            A_ref = torch.ones(M, K, device=device, dtype=torch.bfloat16)
            B_ref = torch.ones(N, K, device=device, dtype=torch.bfloat16)

            if recipe == "mxfp8":
                A = A_ref.to(torch.float8_e4m3fn)
                B = B_ref.to(torch.float8_e4m3fn)
                A_scale = torch.full((M, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu)
                B_scale = torch.full((N, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu)
                A_ref[1][0:BLOCK_SIZE] = 4
                A[1][0:BLOCK_SIZE] = 2
                A_scale[1][0] = 2
            else:  # nvfp4 # mxfp4
                A = _float32_to_float4_e2m1fn_x2(A_ref.float())
                B = _float32_to_float4_e2m1fn_x2(B_ref.float())
                A_scale = torch.full((M, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=fp4_scaling_dtype)
                B_scale = torch.full((N, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=fp4_scaling_dtype)
                A_ref[1][0:BLOCK_SIZE] = 4
                A.view(torch.uint8)[1][0:(BLOCK_SIZE // 2)] = 0b01000100
                A_scale[1][0] = 2

        elif test_case_name == "a_ones_b_scale_modified":
            A_ref = torch.ones(M, K, device=device, dtype=torch.bfloat16)
            B_ref = torch.ones(N, K, device=device, dtype=torch.bfloat16)

            if recipe == "mxfp8":
                A = A_ref.to(torch.float8_e4m3fn)
                B = B_ref.to(torch.float8_e4m3fn)
                A_scale = torch.full((M, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu)
                B_scale = torch.full((N, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu)
                B_ref[1][0:BLOCK_SIZE] = 4
                B[1][0:BLOCK_SIZE] = 2
                B_scale[1][0] = 2
            else:  # nvfp4 # mxfp4
                A = _float32_to_float4_e2m1fn_x2(A_ref.float())
                B = _float32_to_float4_e2m1fn_x2(B_ref.float())
                A_scale = torch.full((M, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=fp4_scaling_dtype)
                B_scale = torch.full((N, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=fp4_scaling_dtype)
                B_ref[1][0:BLOCK_SIZE] = 4
                B.view(torch.uint8)[1][0:(BLOCK_SIZE // 2)] = 0b01000100
                B_scale[1][0] = 2

        elif test_case_name == "data_random_scales_one":
            require_exact_match = False

            if recipe == "mxfp8":
                # scales all-ones, element data random while being exactly representable in float8_e4m3fn
                # generate integers in [0, 255] and interpret as float8_e4m3fn
                A_ref = torch.randint(0, 255, (M, K), device=device, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.bfloat16)
                B_ref = torch.randint(0, 255, (N, K), device=device, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.bfloat16)
                # modification: don't allow NaN values
                A_ref[torch.isnan(A_ref)] = 0
                B_ref[torch.isnan(B_ref)] = 0
                A = A_ref.to(torch.float8_e4m3fn)
                B = B_ref.to(torch.float8_e4m3fn)
                A_scale = torch.full((M, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu)
                B_scale = torch.full((N, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu)
            else:  # nvfp4 # mxfp4
                # scales all-ones, element data random while being exactly representable in float4_e2m1fn_x2
                # generate integers in [0, 16] and cast to bfloat16
                A_ref = _floatx_unpacked_to_f32(
                    torch.randint(0, 16, (M, K), device=device, dtype=torch.uint8),
                    FP4_EBITS,
                    FP4_MBITS
                ).bfloat16()
                B_ref = _floatx_unpacked_to_f32(
                    torch.randint(0, 16, (N, K), device=device, dtype=torch.uint8),
                    FP4_EBITS,
                    FP4_MBITS
                ).bfloat16()
                A = _float32_to_float4_e2m1fn_x2(A_ref.float())
                B = _float32_to_float4_e2m1fn_x2(B_ref.float())
                A_scale = torch.full((M, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=fp4_scaling_dtype)
                B_scale = torch.full((N, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=fp4_scaling_dtype)

        elif test_case_name == "data_random_scales_from_data":
            if not K % BLOCK_SIZE == 0:
                raise unittest.SkipTest(f"this test is only defined for K a multiple of {BLOCK_SIZE}, skipping")
            require_exact_match = False
            # random data, scales from data
            A_ref = torch.randn((M, K), device=device, dtype=torch.bfloat16) * 1000
            B_ref = torch.randn((N, K), device=device, dtype=torch.bfloat16) * 1000

            if recipe == "mxfp8":
                # Calculate scales based on the inputs
                A_scale = data_to_mx_scale(A_ref, BLOCK_SIZE, recipe)
                B_scale = data_to_mx_scale(B_ref, BLOCK_SIZE, recipe)
                max_val = F8E4M3_MAX_VAL
                min_val = -1 * max_val
                A = (A_ref.reshape(-1, BLOCK_SIZE) / A_scale.reshape(M * ceil_div(K, BLOCK_SIZE), 1).float()).reshape(M, K)
                A = A.clamp(min=min_val, max=max_val).to(torch.float8_e4m3fn)
                B = (B_ref.reshape(-1, BLOCK_SIZE) / B_scale.reshape(N * ceil_div(K, BLOCK_SIZE), 1).float()).reshape(N, K)
                B = B.clamp(min=min_val, max=max_val).to(torch.float8_e4m3fn)
            else:  # nvfp4 # mxfp4
                if recipe == "mxfp4":
                    A_scale = data_to_mx_scale(A_ref, BLOCK_SIZE, recipe)
                    B_scale = data_to_mx_scale(B_ref, BLOCK_SIZE, recipe)
                else:
                    A_scale = data_to_nvfp4_scale(A_ref, BLOCK_SIZE)
                    B_scale = data_to_nvfp4_scale(B_ref, BLOCK_SIZE)
                max_val = FP4_MAX_VAL
                min_val = -1 * max_val

                A = (A_ref.reshape(-1, BLOCK_SIZE) / A_scale.reshape(M * ceil_div(K, BLOCK_SIZE), 1).float()).reshape(M, K)
                A = A.clamp(min=min_val, max=max_val)
                A = _float32_to_float4_e2m1fn_x2(A)
                B = (B_ref.reshape(-1, BLOCK_SIZE) / B_scale.reshape(N * ceil_div(K, BLOCK_SIZE), 1).float()).reshape(N, K)
                B = B.clamp(min=min_val, max=max_val)
                B = _float32_to_float4_e2m1fn_x2(B)

                approx_match_sqnr_target = 15 if recipe == "mxfp4" else 15.8

        C_ref = A_ref @ B_ref.t()

        # convert to swizzled format
        if rocm_mx_swizzle(A.dtype) or (not torch.version.hip and "xpu" not in device and "mps" not in device):
            A_scale = mx_scale_swizzle(A_scale, A.dtype, BLOCK_SIZE)
            B_scale = mx_scale_swizzle(B_scale, B.dtype, BLOCK_SIZE)

        block_recipe = ScalingType.BlockWise1x16 if recipe == "nvfp4" else ScalingType.BlockWise1x32
        swizzle = mx_swizzle_for(device, A.dtype)

        C = scaled_mm_wrap(
            A,
            B.t(),
            A_scale,
            B_scale,
            scale_recipe_a=block_recipe,
            scale_recipe_b=block_recipe,
            swizzle_a=swizzle,
            swizzle_b=swizzle,
            out_dtype=torch.bfloat16,
            use_fast_accum=fast_accum,
        )

        if require_exact_match:
            torch.testing.assert_close(C, C_ref, atol=0, rtol=0)
        else:
            sqnr = compute_error(C_ref, C)
            if sqnr.item() <= approx_match_sqnr_target:
                raise AssertionError(f"sqnr {sqnr.item()} should be > {approx_match_sqnr_target}")

    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_MX_GEMM, mx_skip_msg)
    @parametrize("M", [2, 31, 128])
    def test_blockwise_mxfp8_special_scales(self, M, device) -> None:
        # e8m0 scales of 2^120 and 2^-120 multiply to 1 without overflowing their product, and the NaN
        # code 0xff makes its row of A or column of B NaN
        K, N = 128, 128
        a = torch.ones(M, K, device=device).to(torch.float8_e4m3fn)
        b = torch.ones(N, K, device=device).to(torch.float8_e4m3fn)
        sa = torch.full((M, K // 32), 127 + 120, dtype=torch.uint8, device=device)
        sb = torch.full((N, K // 32), 127 - 120, dtype=torch.uint8, device=device)
        sa[0, 1] = sb[1, 2] = 0xFF
        swizzle = mx_swizzle_for(device, a.dtype)

        def scales(s):
            s = s.view(torch.float8_e8m0fnu)
            return s if swizzle == SwizzleType.NO_SWIZZLE else mx_scale_swizzle(s, a.dtype)

        out = scaled_mm_wrap(
            a, b.t(), scales(sa), scales(sb),
            scale_recipe_a=ScalingType.BlockWise1x32, scale_recipe_b=ScalingType.BlockWise1x32,
            swizzle_a=swizzle, swizzle_b=swizzle, out_dtype=torch.bfloat16,
        )
        expected = torch.full_like(out, K)
        expected[0, :] = expected[:, 1] = float("nan")
        self.assertEqual(out, expected, equal_nan=True)

    @unittest.skipIf(not PLATFORM_SUPPORTS_MX_GEMM or IS_WINDOWS, mx_skip_msg)
    @parametrize("recipe", ["mxfp8", "mxfp4", "nvfp4"])
    @decorateIf(
        unittest.skip('Error messages test not supported on XPU, skipping'),
        lambda p: 'xpu' in p['device'],
    )
    @decorateIf(
        unittest.skip('nvfp4 on ROCm requires gfx1250 and ROCm 10.0, skipping'),
        lambda p: p['recipe'] == 'nvfp4' and torch.version.hip and not rocm_nvfp4_supported(),
    )
    @decorateIf(
        unittest.skip('MXFP4 on CUDA only supported on B200/B300'),
        lambda p: p['recipe'] == 'mxfp4' and IS_SM12X,
    )
    def test_blockwise_mxfp8_nvfp4_mxfp4_error_messages(self, device, recipe) -> None:
        if "xpu" in device:
            raise unittest.SkipTest("Error messages test not supported on XPU, skipping")
        if recipe == "nvfp4" and torch.version.hip and not rocm_nvfp4_supported():
            raise unittest.SkipTest("nvfp4 on ROCm requires gfx1250 and ROCm 10.0, skipping")
        if recipe == "mxfp4" and IS_SM12X:
            raise unittest.SkipTest("MXFP4 on CUDA only supported on SM10x/SM11x")
        M, K, N = (1024, 512, 2048)
        BLOCK_SIZE_K = 16 if recipe == "nvfp4" else 32
        BLOCK_SIZE_MN = 128
        fill_value = 0.5
        scale_dtype = torch.float8_e4m3fn if recipe == "nvfp4" else torch.float8_e8m0fnu

        x = torch.full((M, K), fill_value, device=device)
        y = torch.full((N, K), fill_value, device=device)

        if recipe == "mxfp8":
            x_lowp = x.to(e4m3_type)
            y_lowp = y.to(e4m3_type).t()
        else:  # nvfp4 #mxfp4
            x_lowp = _float32_to_float4_e2m1fn_x2(x)
            y_lowp = _float32_to_float4_e2m1fn_x2(y).t()

        block = (
            ScalingType.BlockWise1x16
            if recipe == "nvfp4"
            else ScalingType.BlockWise1x32
        )
        if not torch.version.hip:
            swizzle = SwizzleType.SWIZZLE_32_4_4
        elif is_gfx1250_family() and rocm_mx_swizzle(x_lowp.dtype):
            swizzle = SwizzleType.SWIZZLE_128
        elif rocm_mx_swizzle(x_lowp.dtype):
            swizzle = SwizzleType.SWIZZLE_32_8
        else:
            swizzle = SwizzleType.NO_SWIZZLE

        num_k_blocks = ceil_div(K, BLOCK_SIZE_K)
        if swizzle == SwizzleType.SWIZZLE_128:
            # gfx1250 groups 128/block K-scales (4 for MX, 8 for NVFP4).
            group = 128 // BLOCK_SIZE_K
            padded_num_k_blocks = ceil_div(num_k_blocks, group) * group
            expected_a_size = M * padded_num_k_blocks
            expected_b_size = N * padded_num_k_blocks
        elif swizzle == SwizzleType.SWIZZLE_32_8:
            padded_num_k_blocks = ceil_div(num_k_blocks, 8) * 8
            expected_a_size = 32 * ceil_div(M, 32) * padded_num_k_blocks
            expected_b_size = 32 * ceil_div(N, 32) * padded_num_k_blocks
        else:
            padded_num_k_blocks = ceil_div(num_k_blocks, 4) * 4
            expected_a_size = BLOCK_SIZE_MN * ceil_div(M, BLOCK_SIZE_MN) * padded_num_k_blocks
            expected_b_size = BLOCK_SIZE_MN * ceil_div(N, BLOCK_SIZE_MN) * padded_num_k_blocks

        # Test wrong scale tensor size for scale_a with correct dtype
        with self.assertRaisesRegex(
            ValueError,
            f".*For Block[W,w]ise.*scaling.*scale_a should have {expected_a_size} "
            f"elements.*"
            ,
        ):
            incorrect_size_a = torch.ones(expected_a_size - 1, device=device, dtype=scale_dtype)
            correct_size_b = torch.ones(expected_b_size, device=device, dtype=scale_dtype)

            scaled_mm_wrap(
                x_lowp,
                y_lowp,
                scale_a=incorrect_size_a,
                scale_recipe_a=block,
                scale_b=correct_size_b,
                scale_recipe_b=block,
                swizzle_a=swizzle,
                swizzle_b=swizzle,
                out_dtype=torch.bfloat16,
            )

        # Test wrong scale tensor size for scale_b with correct dtype
        with self.assertRaisesRegex(
            ValueError,
            f"For Block[W,w]ise.*scaling.*scale_b should have {expected_b_size} "
            f"elements.*"
            ,
        ):
            correct_size_a = torch.ones(expected_a_size, device=device, dtype=scale_dtype)
            incorrect_size_b = torch.ones(expected_b_size + 1, device=device, dtype=scale_dtype)
            scaled_mm_wrap(
                x_lowp,
                y_lowp,
                scale_a=correct_size_a,
                scale_recipe_a=block,
                scale_b=incorrect_size_b,
                scale_recipe_b=block,
                swizzle_a=swizzle,
                swizzle_b=swizzle,
                out_dtype=torch.bfloat16,
            )

        # Test non-contiguous scale tensors with correct dtype
        with self.assertRaisesRegex(
            ValueError,
            "For Block[W,w]ise.*scaling.*both scales should be contiguous"
            ,
        ):
            non_contiguous_a = torch.ones(expected_a_size * 2, device=device, dtype=scale_dtype)[::2]
            contiguous_b = torch.ones(expected_b_size, device=device, dtype=scale_dtype)
            scaled_mm_wrap(
                x_lowp,
                y_lowp,
                scale_a=non_contiguous_a,
                scale_b=contiguous_b,
                out_dtype=torch.bfloat16,
            )

    def scaled_grouped_mm_helper(self, alist, blist, ascalelist, bscalelist, outlist, use_fast_accum):
        for a, b, ascale, bscale, out in zip(alist, blist, ascalelist, bscalelist, outlist):
            # Explicit recipes, since a single row's (1, 1) scale would be inferred as TensorWise
            out_ref = scaled_mm_wrap(a, b.t(), ascale.view(-1, 1), bscale.view(1, -1),
                                     scale_recipe_a=ScalingType.RowWise, scale_recipe_b=ScalingType.RowWise,
                                     out_dtype=torch.bfloat16, use_fast_accum=use_fast_accum)
            self.assertEqual(out, out_ref, atol=5e-2, rtol=5e-4)

    # Testing only _scaled_grouped_mm() with multiple shapes, as
    # _scaled_mm() already has more combinations of parameters than
    # _scaled_grouped_mm(), for supporting more than one inputs layout
    # combinations.
    @onlyAccelerator
    @skipXPU  # XPU scaled grouped mm does not support 2d x 2d yet
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8_GROUPED_GEMM, f8_grouped_msg)
    @parametrize("fast_accum", [False, True])
    # AMD does not support non-contiguous inputs yet
    @parametrize("strided", [False] + ([True] if torch.version.cuda or torch.backends.mps.is_available() else []))
    # AMD does not support NVFP4
    # v1 _scaled_grouped_mm has no MPS kernel
    @parametrize("wrap_v2", [True, subtest(False, decorators=[skipMPS])])
    # A group with no K writes zeros, which the MPS Metal 4.1 kernel does separately
    @parametrize("empty_group", [False, subtest(True, decorators=[onlyMPS])])
    def test_scaled_grouped_gemm_2d_2d(self, fast_accum, strided, wrap_v2, empty_group, device):

        fp8_dtype = e4m3_type
        m, n, k, n_groups = 16, 32, 64, 4
        a = torch.randn(m, k * n_groups + k * int(strided), device=device).to(fp8_dtype)[:, :k * n_groups]
        b = torch.randn(n, k * n_groups + k * int(strided), device=device).to(fp8_dtype)[:, :k * n_groups]
        scale_a = torch.rand(m * n_groups, device=device, dtype=torch.float32)
        scale_b = torch.rand(n * n_groups, device=device, dtype=torch.float32)
        offs = torch.arange(k, n_groups * k + 1, k, device=device, dtype=torch.int32)
        if empty_group:
            offs[0] = 0
        f = scaled_grouped_mm_wrap
        out = f(a, b.t(),
                scale_a,
                scale_b,
                scale_recipe_a=ScalingType.RowWise,
                scale_recipe_b=ScalingType.RowWise,
                offs=offs,
                out_dtype=torch.bfloat16,
                use_fast_accum=fast_accum,
                wrap_v2=wrap_v2)
        offs_cpu = offs.cpu()
        alist, blist, ascalelist, bscalelist = [], [], [], []
        start = 0
        for i in range(n_groups):
            alist.append(a[:, start:offs_cpu[i]])
            blist.append(b[:, start:offs_cpu[i]])
            ascalelist.append(scale_a[i * m : (i + 1) * m])
            bscalelist.append(scale_b[i * n : (i + 1) * n])
            start = offs_cpu[i]
        self.scaled_grouped_mm_helper(alist, blist, ascalelist, bscalelist, out, fast_accum)


    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8_GROUPED_GEMM, f8_grouped_msg)
    @parametrize("fast_accum", [False, True])
    # AMD does not support non-contiguous inputs yet
    @parametrize("strided", [False] + ([True] if torch.version.cuda or torch.backends.mps.is_available() else []))
    @parametrize(
        "wrap_v2",
        [
            True,
            subtest(False, decorators=[skipXPU, skipMPS]),  # v1 _scaled_grouped_mm has no XPU or MPS kernel
        ],
    )
    # One row per group takes the MPS few rows kernel
    @parametrize("m", [16, subtest(1, decorators=[onlyMPS])])
    def test_scaled_grouped_gemm_2d_3d(self, fast_accum, strided, wrap_v2, m, device):

        fp8_dtype = e4m3_type
        n, k, n_groups = 32, 64, 4
        s_int = int(strided)
        a = torch.randn(m * n_groups, k * (1 + s_int), device=device).to(fp8_dtype)[:, :k]
        b = torch.randn(n_groups * (1 + s_int), n, k * (1 + s_int), device=device).to(fp8_dtype)[::(1 + s_int), :, :k]
        self.assertTrue(a.is_contiguous() is not strided)
        self.assertTrue(b.is_contiguous() is not strided)
        for check_zero_size in (True, False):
            if check_zero_size and n_groups <= 1:
                continue

            offs = torch.arange(m, n_groups * m + 1, m, device=device, dtype=torch.int32)
            if check_zero_size:
                offs[0] = offs[1]
            scale_a = torch.rand(n_groups * m, device=device, dtype=torch.float32)
            scale_b = torch.rand(n_groups * n, device=device, dtype=torch.float32).view(n_groups, n)
            f = scaled_grouped_mm_wrap
            out = f(a, b.transpose(-2, -1),
                    scale_a,
                    scale_b,
                    scale_recipe_a=ScalingType.RowWise,
                    scale_recipe_b=ScalingType.RowWise,
                    offs=offs,
                    out_dtype=torch.bfloat16,
                    use_fast_accum=fast_accum,
                    wrap_v2=wrap_v2)

            offs_cpu = offs.cpu()
            alist, ascalelist, outlist = [], [], []
            start = 0
            for i in range(n_groups):
                alist.append(a[start:offs_cpu[i]])
                ascalelist.append(scale_a[start:offs_cpu[i]])
                outlist.append(out[start:offs_cpu[i]])
                start = offs_cpu[i]
                self.scaled_grouped_mm_helper(alist, b, ascalelist, scale_b, outlist, fast_accum)


    @onlyAccelerator
    @skipXPU  # XPU scaled grouped mm does not support 3d x 3d yet
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8_GROUPED_GEMM, f8_grouped_msg)
    @parametrize("fast_accum", [False, True])
    # AMD does not support non-contiguous inputs yet
    @parametrize("strided", [False] + ([True] if torch.version.cuda or torch.backends.mps.is_available() else []))
    # v1 _scaled_grouped_mm has no MPS kernel
    @parametrize("wrap_v2", [True, subtest(False, decorators=[skipMPS])])
    def test_scaled_grouped_gemm_3d_3d(self, fast_accum, strided, wrap_v2, device):

        fp8_dtype = e4m3_type
        m, n, k, n_groups = 16, 32, 64, 4
        s_int = int(strided)
        a = torch.randn(n_groups * (1 + s_int), m, k * (1 + s_int), device=device).to(fp8_dtype)[::(1 + s_int), :, :k]
        b = torch.randn(n_groups * (1 + s_int), n, k * (1 + s_int), device=device).to(fp8_dtype)[::(1 + s_int), :, :k]
        self.assertTrue(a.is_contiguous() is not strided)
        self.assertTrue(b.is_contiguous() is not strided)
        scale_a = torch.rand(n_groups * m, device=device, dtype=torch.float32).view(n_groups, m)
        scale_b = torch.rand(n_groups * n, device=device, dtype=torch.float32).view(n_groups, n)

        f = scaled_grouped_mm_wrap
        out = f(a, b.transpose(-2, -1), scale_a, scale_b,
                scale_recipe_a=ScalingType.RowWise, scale_recipe_b=ScalingType.RowWise,
                out_dtype=torch.bfloat16, use_fast_accum=fast_accum, wrap_v2=wrap_v2)

        self.scaled_grouped_mm_helper(a, b, scale_a, scale_b, out, fast_accum)


    @onlyAccelerator
    @skipXPU  # XPU scaled grouped mm does not support 3d x 2d yet
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8_GROUPED_GEMM, f8_grouped_msg)
    @parametrize("fast_accum", [False, True])
    # AMD does not support non-contiguous inputs yet
    @parametrize("strided", [False] + ([True] if torch.version.cuda or torch.backends.mps.is_available() else []))
    # v1 _scaled_grouped_mm has no MPS kernel
    @parametrize("wrap_v2", [True, subtest(False, decorators=[skipMPS])])
    def test_scaled_grouped_gemm_3d_2d(self, fast_accum, strided, wrap_v2, device):

        fp8_dtype = e4m3_type
        m, n, k, n_groups = 16, 32, 64, 4
        s_int = int(strided)
        a = torch.randn(n_groups * (1 + s_int), m, k * (1 + s_int), device=device).to(fp8_dtype)[::(1 + s_int), :, :k]
        b = torch.randn(n * n_groups, k * (1 + s_int), device=device).to(fp8_dtype)[:, :k]
        self.assertTrue(a.is_contiguous() is not strided)
        self.assertTrue(b.is_contiguous() is not strided)
        scale_a = torch.rand(n_groups * m, device=device, dtype=torch.float32).view(n_groups, m)
        scale_b = torch.rand(n_groups * n, device=device, dtype=torch.float32)
        for check_zero_size in (True, False):
            if check_zero_size and n_groups <= 1:
                continue

            offs = torch.arange(n, n_groups * n + 1, n, device=device, dtype=torch.int32)
            if check_zero_size:
                offs[0] = offs[1]

            f = scaled_grouped_mm_wrap
            out = f(a, b.transpose(-2, -1), scale_a, scale_b, offs=offs,
                    scale_recipe_a=ScalingType.RowWise, scale_recipe_b=ScalingType.RowWise,
                    out_dtype=torch.bfloat16, use_fast_accum=fast_accum, wrap_v2=wrap_v2)
            offs_cpu = offs.cpu()
            blist, bscalelist, outlist = [], [], []
            start = 0
            for i in range(n_groups):
                blist.append(b[start:offs_cpu[i]])
                bscalelist.append(scale_b[start:offs_cpu[i]])
                outlist.append(out[:, start:offs_cpu[i]])
                start = offs_cpu[i]
                self.scaled_grouped_mm_helper(a, blist, scale_a, bscalelist, outlist, fast_accum)


    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_MX_GEMM, mx_skip_msg)
    @decorateIf(xfailIfNoAcceleratorTriton, lambda p: 'mps' not in p['device'])
    def test_blockwise_mxfp8_compile(self, device) -> None:

        M, K, N = 128, 128, 128
        BLOCK_SIZE = 32

        A_ref = torch.eye(M, device=device, dtype=torch.bfloat16)
        B_ref = torch.eye(M, device=device, dtype=torch.bfloat16)

        A = A_ref.to(torch.float8_e4m3fn)
        B = B_ref.to(torch.float8_e4m3fn)

        A_scale = torch.full((M, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu)
        B_scale = torch.full((N, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu)
        if rocm_mx_swizzle(A.dtype):
            A_scale = mx_scale_swizzle(A_scale, A.dtype)
            B_scale = mx_scale_swizzle(B_scale, B.dtype)

        C_ref = A_ref @ B_ref.t()

        swizzle = mx_swizzle_for(device, A.dtype)

        compiled_scaled_mm = torch.compile(scaled_mm_wrap, backend="inductor")
        C = compiled_scaled_mm(
            A,
            B.t(),
            A_scale,
            B_scale,
            scale_recipe_a=ScalingType.BlockWise1x32,
            scale_recipe_b=ScalingType.BlockWise1x32,
            swizzle_a=swizzle,
            swizzle_b=swizzle,
            out_dtype=torch.bfloat16,
            use_fast_accum=False,
        )
        torch.testing.assert_close(C, C_ref, atol=0, rtol=0)


    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_MX_GEMM, mx_skip_msg)
    @parametrize("recipe", ["nvfp4", "mxfp4"])
    @decorateIf(
        unittest.skip('nvfp4 on ROCm requires gfx1250 and ROCm 10.0, skipping'),
        lambda p: p['recipe'] == 'nvfp4' and torch.version.hip and not rocm_nvfp4_supported(),
    )
    @decorateIf(
        unittest.skip('MXFP4 on CUDA only supported on B200/B300'),
        lambda p: p['recipe'] == 'mxfp4' and IS_SM12X,
    )
    @decorateIf(
        unittest.skip('MXFP4 is not supported on MPS'),
        lambda p: 'mps' in p['device'] and p['recipe'] == 'mxfp4',
    )
    @decorateIf(xfailIfNoAcceleratorTriton, lambda p: 'mps' not in p['device'])
    def test_blockwise_nvfp4_mxfp4_compile(self, device, recipe) -> None:
        if recipe == "nvfp4" and torch.version.hip and not rocm_nvfp4_supported():
            raise unittest.SkipTest("nvfp4 on ROCm requires gfx1250 and ROCm 10.0, skipping")
        if recipe == "mxfp4" and IS_SM12X:
            raise unittest.SkipTest("MXFP4 on CUDA only supported on SM10x/SM11x")
        if "mps" in device and recipe == "mxfp4":
            raise unittest.SkipTest("MXFP4 is not supported on MPS")

        M, K, N = 128, 128, 128
        BLOCK_SIZE = 16 if recipe == "nvfp4" else 32
        fp4_scaling_dtype = torch.float8_e4m3fn if recipe == "nvfp4" else torch.float8_e8m0fnu

        A_ref = torch.eye(M, device=device, dtype=torch.bfloat16)
        B_ref = torch.eye(M, device=device, dtype=torch.bfloat16)

        A = _float32_to_float4_e2m1fn_x2(A_ref.float())
        B = _float32_to_float4_e2m1fn_x2(B_ref.float())

        A_scale = torch.full((M, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=fp4_scaling_dtype)
        B_scale = torch.full((N, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=fp4_scaling_dtype)
        if rocm_mx_swizzle(A.dtype):
            A_scale = mx_scale_swizzle(A_scale, A.dtype, BLOCK_SIZE)
            B_scale = mx_scale_swizzle(B_scale, B.dtype, BLOCK_SIZE)

        C_ref = A_ref @ B_ref.t()

        block_recipe = ScalingType.BlockWise1x16 if recipe == "nvfp4" else ScalingType.BlockWise1x32
        swizzle = mx_swizzle_for(device, A.dtype)

        # Quantizing A in the graph makes Inductor generate the kernels that pack it
        @torch.compile(backend="inductor")
        def quantize_and_scaled_mm(a):
            return scaled_mm_wrap(
                _float32_to_float4_e2m1fn_x2(a.float()),
                B.t(),
                A_scale,
                B_scale,
                scale_recipe_a=block_recipe,
                scale_recipe_b=block_recipe,
                swizzle_a=swizzle,
                swizzle_b=swizzle,
                out_dtype=torch.bfloat16,
                use_fast_accum=False,
            )

        C = quantize_and_scaled_mm(A_ref)
        torch.testing.assert_close(C, C_ref, atol=0, rtol=0)


    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_MX_GEMM, mx_skip_msg)
    @unittest.skipIf(not torch.version.hip, "MX alignment checks are ROCm-only")
    @parametrize("recipe", ["mxfp8", "mxfp4"])
    def test_rocm_mx_alignment(self, device, recipe) -> None:
        # Scales are all ones, so only the element count has to match the kernel.
        fp4 = recipe == "mxfp4"
        mat_dtype = torch.float4_e2m1fn_x2 if fp4 else torch.float8_e4m3fn

        def scale_numel(rows, k, swizzle):
            if swizzle == SwizzleType.SWIZZLE_128:
                return rows * round_up(ceil_div(k, 32), 4)
            if swizzle == SwizzleType.SWIZZLE_32_8:
                return round_up(rows, 32) * round_up(ceil_div(k, 32), 8)
            stored_k = k // 2 if fp4 else k
            rows_eff = rows * 2 if fp4 else rows
            return ceil_div(rows_eff, 32) * stored_k

        def ones_mm(m, k, n, swizzle):
            a_ref = torch.ones(m, k, device=device, dtype=torch.bfloat16)
            b_ref = torch.ones(n, k, device=device, dtype=torch.bfloat16)
            if fp4:
                a = _float32_to_float4_e2m1fn_x2(a_ref.float())
                b = _float32_to_float4_e2m1fn_x2(b_ref.float())
            else:
                a = a_ref.to(mat_dtype)
                b = b_ref.to(mat_dtype)
            scale_a = torch.ones(scale_numel(m, k, swizzle), device=device, dtype=torch.float8_e8m0fnu)
            scale_b = torch.ones(scale_numel(n, k, swizzle), device=device, dtype=torch.float8_e8m0fnu)
            return scaled_mm_wrap(
                a, b.t(), scale_a, scale_b,
                scale_recipe_a=ScalingType.BlockWise1x32,
                scale_recipe_b=ScalingType.BlockWise1x32,
                swizzle_a=swizzle, swizzle_b=swizzle,
                out_dtype=torch.bfloat16, use_fast_accum=False,
            )

        if is_gfx1250_family():
            # Rejected in check_mx_swizzle, before the K alignment check.
            with self.subTest(swizzle="NO_SWIZZLE", mkn=(16, 128, 16)):
                with self.assertRaisesRegex(
                    NotImplementedError,
                    "gfx1250/gfx1250-strict MX block scaling requires SWIZZLE_128",
                ):
                    ones_mm(16, 128, 16, SwizzleType.NO_SWIZZLE)
        else:
            with self.subTest(swizzle="NO_SWIZZLE", mkn=(32, 64, 32)):
                with self.assertRaisesRegex(ValueError, "K must be a multiple of 128 for NO_SWIZZLE"):
                    ones_mm(32, 64, 32, SwizzleType.NO_SWIZZLE)
            with self.subTest(swizzle="NO_SWIZZLE", mkn=(16, 128, 16)):
                got = ones_mm(16, 128, 16, SwizzleType.NO_SWIZZLE)
                self.assertEqual(got, torch.full((16, 16), 128, device=device, dtype=torch.bfloat16))

        if not rocm_mx_swizzle(mat_dtype):
            return
        swizzle = SwizzleType.SWIZZLE_128 if is_gfx1250_family() else SwizzleType.SWIZZLE_32_8
        swizzle_name = "SWIZZLE_128" if swizzle == SwizzleType.SWIZZLE_128 else "SWIZZLE_32_8"
        with self.subTest(swizzle=swizzle_name, mkn=(32, 16, 32)):
            with self.assertRaisesRegex(ValueError, f"K must be a multiple of 32 for (gfx1250 MX FP4 )?{swizzle_name}"):
                ones_mm(32, 16, 32, swizzle)
        with self.subTest(swizzle=swizzle_name, mkn=(8, 32, 16)):
            # N stays a multiple of 16: _scaled_mm_v2 requires that of mat2
            # regardless of swizzle. M is not.
            got = ones_mm(8, 32, 16, swizzle)
            self.assertEqual(got, torch.full((8, 16), 32, device=device, dtype=torch.bfloat16))
        if is_gfx1250_family() and fp4:
            with self.subTest(swizzle="SWIZZLE_128", mkn=(3, 32, 16)):
                with self.assertRaisesRegex(ValueError, "gfx1250 MX FP4 SWIZZLE_128"):
                    ones_mm(3, 32, 16, SwizzleType.SWIZZLE_128)


    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_MX_GEMM, mx_skip_msg)
    @unittest.skipIf(not torch.version.hip, "The MX scale layout is fixed by arch and ROCm version only on ROCm")
    @runOnRocmArch(MI350_ARCH)
    @parametrize("recipe", ["mxfp8", "mxfp4"])
    def test_rocm_mx_swizzle(self, device, recipe) -> None:
        # K is picked so that both layouts have the same number of scales,
        # otherwise a wrong swizzle is caught as a scale-size mismatch first.
        M, K, N = 128, 256, 128
        BLOCK_SIZE = 32
        # The scales have to vary per block: with a constant scale any
        # permutation of the buffer is bit-identical to the right one, so a
        # wrong layout could not fail.
        A_ref = torch.randn((M, K), device=device, dtype=torch.bfloat16) * 1000
        B_ref = torch.randn((N, K), device=device, dtype=torch.bfloat16) * 1000
        A_scale = data_to_mx_scale(A_ref, BLOCK_SIZE, recipe)
        B_scale = data_to_mx_scale(B_ref, BLOCK_SIZE, recipe)

        def quantize(ref, scale, rows):
            blocks = scale.reshape(rows * ceil_div(K, BLOCK_SIZE), 1)
            if recipe == "mxfp8":
                q = (ref.reshape(-1, BLOCK_SIZE) / blocks.float()).reshape(rows, K)
                return q.clamp(-F8E4M3_MAX_VAL, F8E4M3_MAX_VAL).to(torch.float8_e4m3fn)
            q = (ref.reshape(-1, BLOCK_SIZE) / blocks.float()).reshape(rows, K)
            return _float32_to_float4_e2m1fn_x2(q.clamp(-FP4_MAX_VAL, FP4_MAX_VAL))

        A, B = quantize(A_ref, A_scale, M), quantize(B_ref, B_scale, N)
        C_ref = A_ref @ B_ref.t()
        sqnr_target = 15.0 if recipe == "mxfp4" else 15.8

        # gfx950 takes either layout; every other arch takes only the default.
        needs_32_8 = rocm_mx_swizzle(A.dtype)
        swizzles = [SwizzleType.NO_SWIZZLE]
        if needs_32_8:
            swizzles.append(SwizzleType.SWIZZLE_32_8)

        for swizzle in swizzles:
            is_32_8 = swizzle == SwizzleType.SWIZZLE_32_8
            C = scaled_mm(
                A, B.t(),
                to_blocked(A_scale, swizzle_32_8=True) if is_32_8 else A_scale, ScalingType.BlockWise1x32,
                to_blocked(B_scale, swizzle_32_8=True) if is_32_8 else B_scale, ScalingType.BlockWise1x32,
                swizzle_a=swizzle, swizzle_b=swizzle,
                output_dtype=torch.bfloat16,
            )
            sqnr = compute_error(C_ref, C).item()
            self.assertGreater(sqnr, sqnr_target, f"{swizzle} gave sqnr {sqnr}")

        if not needs_32_8:
            with self.assertRaisesRegex(NotImplementedError, "SWIZZLE_32_8 block scales require gfx950"):
                scaled_mm(
                    A, B.t(),
                    A_scale, ScalingType.BlockWise1x32,
                    B_scale, ScalingType.BlockWise1x32,
                    swizzle_a=SwizzleType.SWIZZLE_32_8, swizzle_b=SwizzleType.SWIZZLE_32_8,
                    output_dtype=torch.bfloat16,
                )

        # SWIZZLE_32_4_4 has no ROCm scale mode, so it must be rejected rather
        # than silently handed to hipBLASLt as unswizzled.
        with self.assertRaisesRegex(ValueError, "must both be NO_SWIZZLE, SWIZZLE_32_8, or SWIZZLE_128"):
            scaled_mm(
                A, B.t(),
                A_scale, ScalingType.BlockWise1x32,
                B_scale, ScalingType.BlockWise1x32,
                swizzle_a=SwizzleType.SWIZZLE_32_4_4, swizzle_b=SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16,
            )

    @onlyAccelerator
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_MX_GEMM and not isRocmArchAnyOf(NAVI_ARCH), mx_skip_msg
    )
    @unittest.skipIf(not torch.version.hip, "The MX scale layout is fixed by arch and ROCm version only on ROCm")
    def test_rocm_mx_swizzle_size_error_names_arch(self, device) -> None:
        # This size check runs before the kernel's arch gate, so on an arch
        # without SWIZZLE_32_8 it is the first thing a caller hits and has to
        # name the requirement itself. An arch that has SWIZZLE_32_8 reaches it
        # only by mis-sizing the scales, as here: default-layout scales with
        # SWIZZLE_32_8 requested. The check is arch-independent either way.
        M, K, N = 128, 128, 128
        BLOCK_SIZE = 32
        A = (torch.randn((M, K), device=device, dtype=torch.bfloat16)).to(torch.float8_e4m3fn)
        B = (torch.randn((N, K), device=device, dtype=torch.bfloat16)).to(torch.float8_e4m3fn)
        A_scale = torch.full((M, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu)
        B_scale = torch.full((N, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu)

        if is_gfx1250_family():
            # At K=128 the gfx1250 order is the identity, so a linear buffer
            # has the right count. A 32x8-padded buffer is the wrong size.
            expected = M * round_up(ceil_div(K, BLOCK_SIZE), 4)
            wrong_a = to_blocked(A_scale, swizzle_32_8=True)
            with self.assertRaisesRegex(
                ValueError,
                f"SWIZZLE_128 scale_a should have {expected} elements",
            ):
                scaled_mm(
                    A, B.t(),
                    wrong_a, ScalingType.BlockWise1x32,
                    to_mx_swizzled_gfx1250(B_scale), ScalingType.BlockWise1x32,
                    swizzle_a=SwizzleType.SWIZZLE_128, swizzle_b=SwizzleType.SWIZZLE_128,
                    output_dtype=torch.bfloat16,
                )
            return

        expected = round_up(M, 32) * round_up(ceil_div(K, BLOCK_SIZE), 8)
        with self.assertRaisesRegex(
            ValueError,
            f"SWIZZLE_32_8 scale_a should have {expected} elements.*"
            r"require gfx950 with ROCm 7\.13 \(MX FP4\) or ROCm 7\.14 \(MX FP8\)",
        ):
            scaled_mm(
                A, B.t(),
                A_scale, ScalingType.BlockWise1x32,
                B_scale, ScalingType.BlockWise1x32,
                swizzle_a=SwizzleType.SWIZZLE_32_8, swizzle_b=SwizzleType.SWIZZLE_32_8,
                output_dtype=torch.bfloat16,
            )

    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_MX_GEMM, mx_skip_msg)
    @unittest.skipIf(not torch.version.hip, "The MX scale layout is fixed by arch and ROCm version only on ROCm")
    @parametrize("recipe", ["mxfp8", "mxfp4"])
    def test_rocm_v1_mx_takes_unswizzled_scales(self, device, recipe) -> None:
        # v1 `_scaled_mm` has no swizzle argument, so it takes the default
        # scale layout. gfx950 can read that layout. gfx1250 cannot, and v1
        # must reject the call instead of guessing a byte order. Deriving the
        # layout from the arch instead would misread these scales, silently so
        # at the shapes where both layouts have the same scale count (e.g.
        # K=256). K=128 keeps the two counts apart (512 vs 1024) so the
        # swizzled buffer below is rejected on size; at a colliding shape v1
        # cannot tell the layouts apart at all, which is why 32x8 callers
        # must use v2.
        M, K, N = 128, 128, 128
        BLOCK_SIZE = 32
        A_ref = torch.randn((M, K), device=device, dtype=torch.bfloat16) * 1000
        B_ref = torch.randn((N, K), device=device, dtype=torch.bfloat16) * 1000
        A_scale = data_to_mx_scale(A_ref, BLOCK_SIZE, recipe)
        B_scale = data_to_mx_scale(B_ref, BLOCK_SIZE, recipe)

        def quantize(ref, scale, rows):
            blocks = scale.reshape(rows * ceil_div(K, BLOCK_SIZE), 1)
            if recipe == "mxfp8":
                q = (ref.reshape(-1, BLOCK_SIZE) / blocks.float()).reshape(rows, K)
                return q.clamp(-F8E4M3_MAX_VAL, F8E4M3_MAX_VAL).to(torch.float8_e4m3fn)
            q = (ref.reshape(-1, BLOCK_SIZE) / blocks.float()).reshape(rows, K)
            return _float32_to_float4_e2m1fn_x2(q.clamp(-FP4_MAX_VAL, FP4_MAX_VAL))

        A, B = quantize(A_ref, A_scale, M), quantize(B_ref, B_scale, N)
        C_ref = A_ref @ B_ref.t()
        sqnr_target = 15.0 if recipe == "mxfp4" else 15.8

        if is_gfx1250_family():
            # v1 hard-wires NO_SWIZZLE. gfx1250 cannot read that order.
            with self.assertRaisesRegex(
                NotImplementedError,
                "gfx1250/gfx1250-strict MX block scaling requires SWIZZLE_128",
            ):
                scaled_mm_wrap(A, B.t(), A_scale.flatten(), B_scale.flatten(),
                               out_dtype=torch.bfloat16, wrap_v2=False)
            return

        C = scaled_mm_wrap(A, B.t(), A_scale.flatten(), B_scale.flatten(),
                           out_dtype=torch.bfloat16, wrap_v2=False)
        sqnr = compute_error(C_ref, C).item()
        self.assertGreater(sqnr, sqnr_target, f"v1 gave sqnr {sqnr}")

        # 32x8-swizzled scales have a different count at this shape, so v1
        # rejects them instead of misreading them. Pass them through v2.
        with self.assertRaisesRegex(RuntimeError, "Invalid scaling configuration"):
            scaled_mm_wrap(A, B.t(), to_blocked(A_scale, swizzle_32_8=True), to_blocked(B_scale, swizzle_32_8=True),
                           out_dtype=torch.bfloat16, wrap_v2=False)

    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @decorateIf(xfailIfNoAcceleratorTriton, lambda p: 'mps' not in p['device'])
    def test_scaled_mm_v2_fullgraph(self, device) -> None:
        m, n, k = 15, 32, 16
        a = torch.randn(m, k, device=device, dtype=torch.bfloat16).to(e4m3_type)
        b = torch.randn(k, n, device=device, dtype=torch.bfloat16).to(e4m3_type).t().contiguous().t()
        scale_a = torch.ones(1, device=device)
        scale_b = torch.ones(1, device=device)

        def fn(a, b, scale_a, scale_b):
            return scaled_mm(
                a, b,
                scale_a=scale_a,
                scale_recipe_a=ScalingType.TensorWise,
                swizzle_a=SwizzleType.NO_SWIZZLE,
                scale_b=scale_b,
                scale_recipe_b=ScalingType.TensorWise,
                swizzle_b=SwizzleType.NO_SWIZZLE,
                output_dtype=torch.bfloat16,
            )

        expected = fn(a, b, scale_a, scale_b)
        actual = torch.compile(fn, fullgraph=True)(a, b, scale_a, scale_b)
        self.assertEqual(actual, expected)


    @onlyAccelerator
    @skipXPU  # XPU scaled grouped mm does not support 2d x 2d yet
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8_GROUPED_GEMM, f8_grouped_msg)
    def test_scaled_grouped_mm_v2_fullgraph(self, device) -> None:
        fp8_dtype = e4m3_type
        m, n, k, n_groups = 16, 32, 64, 4
        a = torch.randn(m, k * n_groups, device=device).to(fp8_dtype)
        b = torch.randn(n, k * n_groups, device=device).to(fp8_dtype)
        scale_a = torch.rand(m * n_groups, device=device, dtype=torch.float32)
        scale_b = torch.rand(n * n_groups, device=device, dtype=torch.float32)
        offs = torch.arange(k, n_groups * k + 1, k, device=device, dtype=torch.int32)

        def fn(a, b, scale_a, scale_b, offs):
            return scaled_grouped_mm(
                a, b.t(),
                scale_a,
                ScalingType.RowWise,
                scale_b,
                ScalingType.RowWise,
                offs=offs,
                output_dtype=torch.bfloat16,
            )

        expected = fn(a, b, scale_a, scale_b, offs)
        actual = torch.compile(fn, fullgraph=True)(a, b, scale_a, scale_b, offs)
        self.assertEqual(actual, expected)

    @xfailIfNoFP8
    @parametrize("rows", [1, 2, 3, 4])
    @parametrize("out_dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_scaled_mm_few_rows(self, device, rows, out_dtype):
        k, n = 1040, 48
        x = torch.randn(rows, k, device=device).to(e4m3_type)
        y = torch.randn(n, k, device=device).to(e4m3_type).t()
        x_scale = torch.tensor(2.0, device=device)
        y_scale = torch.tensor(4.0, device=device)
        bias = None if out_dtype == torch.float32 else torch.randn(n, device=device, dtype=out_dtype)
        out = scaled_mm_wrap(x, y, x_scale.reciprocal(), y_scale.reciprocal(), out_dtype=out_dtype, bias=bias)
        out_emulated = mm_float8_emulated(x, x_scale, y, y_scale, out_dtype, bias)
        accum_tol = k * torch.finfo(torch.float32).eps
        atol, rtol = accum_tol, max(accum_tol, torch.finfo(out_dtype).eps)
        if "cuda" in device and not torch.version.hip:
            # Allow for cuBLAS FP8 accumulation error near cancellation.
            atol = 3e-3
        self.assertEqual(out, out_emulated, atol=atol, rtol=rtol)

    @xfailIfNoFP8
    def test_scaled_mm_few_rows_fp8_values(self, device):
        values = torch.arange(256, dtype=torch.uint8).view(e4m3_type)
        x = torch.tensor([-1, 1, 2**-9, float("nan")], dtype=e4m3_type).view(4, 1).repeat(1, 16)
        y = values[:, None].repeat(1, 16).t()
        scale = torch.ones((), device=device)
        out = scaled_mm_wrap(x.to(device), y.to(device), scale, scale, out_dtype=torch.float32)
        expected = x[:, :1].float() * values.float() * 16
        self.assertEqual(out.cpu(), expected, atol=0, rtol=0, equal_nan=True)



class TestFP8MatmulCudaOnly(TestCase, _TestFP8MatmulMixin):

    hw_classification = HardwareClassification.CUDA

    @skipIfRocm
    # The row-wise CUTLASS kernels are compiled out on Windows; only SM90 with cuBLAS >= 12.9 uses cuBLASLt instead.
    # Keep above @parametrize: expectedFailure marks the function in place, so below it leaks into other variants.
    @decorateIf(
        unittest.expectedFailure,
        lambda p: IS_WINDOWS and p['recipe'] == ScalingType.RowWise
        and (p['grouped'] or not (IS_SM90 and _get_torch_cuda_version() >= (12, 9))),
    )
    @parametrize("recipe", [ScalingType.TensorWise, ScalingType.RowWise])
    @parametrize("swizzle", [None, SwizzleType.NO_SWIZZLE, SwizzleType.SWIZZLE_MN_K4,
                            [SwizzleType.NO_SWIZZLE, SwizzleType.SWIZZLE_MN_K4]])
    @parametrize("grouped", [False, True])
    def test_nonblock_swizzle(self, device, recipe, swizzle, grouped):
        if grouped:
            supported = (PLATFORM_SUPPORTS_CUBLASLT_FP8_GROUPED_GEMM if recipe == ScalingType.TensorWise
                         else PLATFORM_SUPPORTS_FP8_GROUPED_GEMM)
            if not supported:
                self.skipTest("requires grouped support for this scaling recipe")
        elif not PLATFORM_SUPPORTS_FP8:
            self.skipTest(f8_msg)
        shape = (2, 16, 32) if grouped else (16, 32)
        a = torch.ones(shape, device=device, dtype=torch.float8_e4m3fn)
        if recipe == ScalingType.TensorWise:
            sa = sb = torch.ones(1, device=device)
        elif grouped:
            sa = sb = torch.ones(2, 16, device=device)
        else:
            sa = torch.ones(16, 1, device=device)
            sb = sa.t()
        op = scaled_grouped_mm if grouped else scaled_mm
        result = op(a, a.transpose(-2, -1), sa, recipe, sb, recipe, swizzle_a=swizzle, swizzle_b=swizzle)
        self.assertEqual(result, torch.full_like(result, 32))


    @parametrize("case,fake", [
        (case, False) for case in (
            "empty_scales", "empty_recipes", "extra_recipes", "scale_dtype",
            "sliced_out", "transposed_out", "unaligned_base_out", "unaligned_batch_out",
            "unaligned_leading_out", "overlapping_batch_out", "broadcast_batch_out",
        )
    ] + [(case, fake) for case in ("tensorwise_out_dtype", "rowwise_out_dtype") for fake in (False, True)])
    def test_scaled_grouped_mm_validation(self, device, case, fake):
        with FakeTensorMode() if fake else contextlib.nullcontext():
            a = torch.ones(2, 16, 32, device=device, dtype=torch.float8_e4m3fn)
            b = a.transpose(-2, -1)
            sa = sb = torch.ones(1, device=device)
            recipe_a = recipe_b = ScalingType.TensorWise
            offs = out = None
            out_dtype = torch.bfloat16
            message = "Invalid scaling configuration for grouped GEMM"
            if case == "empty_scales":
                sa = []
            elif case == "empty_recipes":
                recipe_a = []
            elif case == "extra_recipes":
                recipe_a = [recipe_a, recipe_a]
            elif case == "scale_dtype":
                sa = sa.double()
            elif case.endswith("_out_dtype"):
                if case == "tensorwise_out_dtype":
                    out_dtype = torch.float64
                    message = "Only bf16, fp16, and fp32"
                else:
                    recipe_a = recipe_b = ScalingType.RowWise
                    out_dtype = torch.float16
                    message = "Rowwise grouped GEMM requires BFloat16 output"
            else:
                message = "Expected out to be row-major"
                if case == "sliced_out":
                    out = torch.empty(2, 16, 32, device=device, dtype=out_dtype)[..., ::2]
                elif case == "transposed_out":
                    out = torch.empty(2, 16, 16, device=device, dtype=out_dtype).transpose(-2, -1)
                elif case == "unaligned_base_out":
                    out = torch.empty(513, device=device, dtype=out_dtype)[1:].view(2, 16, 16)
                else:
                    strides = {
                        "unaligned_batch_out": (257, 16, 1),
                        "unaligned_leading_out": (272, 17, 1),
                        "overlapping_batch_out": (128, 16, 1),
                        "broadcast_batch_out": (0, 16, 1),
                    }[case]
                    out = torch.empty_strided((2, 16, 16), strides, device=device, dtype=out_dtype)
            with self.assertRaisesRegex(ValueError, message):
                scaled_grouped_mm_wrap(
                    a, b, sa, sb, recipe_a, recipe_b, offs=offs, out_dtype=out_dtype, out=out,
                )

    def scaled_grouped_gemm_cublaslt_helper(self, op, a_dtype, b_dtype, scale_mode, device, padded=False):
        ngroups = 5
        regular = [16] * ngroups
        zero_size_k = [0, 16, 16, 0, 32]
        zero_size_mn = [0, 16, 16, 0, 48]
        group_m = zero_size_mn if op == "2d/3d" else regular
        group_n = zero_size_mn if op == "3d/2d" else regular
        group_k = zero_size_k if op == "2d/2d" else [32] * ngroups

        def make(dtype):
            return lambda _group, outer, k: (torch.randn(outer, k, device=device).to(dtype),)

        (A,), (B_T,), offs, out_cat, a_groups, b_groups = (
            make_grouped_gemm_inputs(
                op,
                group_m,
                group_n,
                group_k,
                make(a_dtype),
                make(b_dtype),
                device,
                padded=padded,
            )
        )
        scale_shape = (1,) if scale_mode == "tensorwise" else (ngroups,)
        scale_a = torch.rand(scale_shape, device=device, dtype=torch.float32) + 0.5
        scale_b = torch.rand(scale_shape, device=device, dtype=torch.float32) + 0.5
        a_groups = [group[0] for group in a_groups]
        b_groups = [group[0] for group in b_groups]
        return A, B_T, scale_a, scale_b, offs, a_groups, b_groups, out_cat

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_CUBLASLT_FP8_GROUPED_GEMM,
        cublaslt_grouped_mm_skip_msg
    )
    @parametrize("op", ["2d/2d", "2d/3d", "3d/2d", "3d/3d"])
    @parametrize("dtypes,out_dtype,fast_accum,padded", [
        (pair, torch.bfloat16, fast_accum, False)
        for pair in (
            (torch.float8_e4m3fn, torch.float8_e4m3fn),
            (torch.float8_e4m3fn, torch.float8_e5m2),
            (torch.float8_e5m2, torch.float8_e4m3fn),
        )
        for fast_accum in (False, True)
    ] + [
        ((torch.float8_e4m3fn, torch.float8_e4m3fn), out_dtype, False, True)
        for out_dtype in (torch.bfloat16, torch.float16, torch.float32)
    ])
    @parametrize("scale_mode", ["tensorwise", "groupwise"])
    def test_scaled_grouped_gemm_cublaslt(self, op, dtypes, out_dtype, scale_mode, fast_accum, padded, device):
        a_dtype, b_dtype = dtypes
        A, B_T, scale_a, scale_b, offs, a_groups, b_groups, out_cat = (
            self.scaled_grouped_gemm_cublaslt_helper(
                op, a_dtype, b_dtype, scale_mode, device, padded=padded
            )
        )
        ref_groups = []
        for group, (a, b_t) in enumerate(zip(a_groups, b_groups)):
            sa = scale_a if scale_a.numel() == 1 else scale_a[group:group + 1]
            sb = scale_b if scale_b.numel() == 1 else scale_b[group:group + 1]
            ref_groups.append(
                torch._scaled_mm(
                    a, b_t.t(), scale_a=sa, scale_b=sb,
                    out_dtype=out_dtype, use_fast_accum=fast_accum,
                )
            )
        C_ref = combine_grouped_gemm_values(ref_groups, out_cat)
        out = None
        if padded:
            self.assertFalse(A.is_contiguous())
            self.assertFalse(B_T.is_contiguous())
            shape = list(C_ref.shape)
            shape[-1] *= 2
            if C_ref.dim() == 3:
                shape[0] *= 2
            storage = torch.empty(shape, device=device, dtype=out_dtype)
            out = storage[..., :C_ref.size(-1)]
            if C_ref.dim() == 3:
                out = out[::2]
            self.assertFalse(out.is_contiguous())

        recipe = ScalingType.TensorWise
        C = scaled_grouped_mm_wrap(
            A, B_T.transpose(-2, -1), scale_a, scale_b, recipe, recipe,
            offs=offs, use_fast_accum=fast_accum, out_dtype=out_dtype, out=out,
        )
        if padded:
            self.assertIs(C, out)
        self.assertEqual(C, C_ref, atol=5e-2, rtol=5e-4)


    @unittest.skipIf(
        not PLATFORM_SUPPORTS_CUBLASLT_FP8_GROUPED_GEMM,
        cublaslt_grouped_mm_skip_msg,
    )
    @parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_scaled_grouped_gemm_cublaslt_v2_out_dtype(self, device, out_dtype):
        a = torch.ones(2, 16, 32, device=device, dtype=torch.float8_e4m3fn)
        b = torch.ones_like(a).transpose(-2, -1)
        scale = torch.ones(1, device=device)
        recipe = ScalingType.TensorWise
        out = torch.empty(2, 16, 16, device=device, dtype=out_dtype)
        result = scaled_grouped_mm_wrap(a, b, scale, scale, recipe, recipe, out_dtype=out_dtype, out=out)
        self.assertIs(result, out)
        self.assertEqual(result, torch.full_like(out, 32))
        compiled = torch.compile(scaled_grouped_mm, fullgraph=True)
        compiled_result = compiled(a, b, scale, recipe, scale, recipe, output_dtype=out_dtype)
        self.assertEqual(compiled_result, result)
        with FakeTensorMode() as mode:
            fake_a, fake_b, fake_scale = [mode.from_tensor(t) for t in (a, b, scale)]
            fake_result = scaled_grouped_mm_wrap(
                fake_a, fake_b, fake_scale, fake_scale, recipe, recipe, out_dtype=out_dtype
            )
        self.assertEqual(fake_result.dtype, out_dtype)
        self.assertEqual(fake_result.shape, out.shape)



    @unittest.skipIf(PLATFORM_SUPPORTS_CUBLASLT_FP8_GROUPED_GEMM, "cuBLASLt FP8 grouped GEMM is supported")
    def test_scaled_grouped_mm_cublaslt_unsupported_platform(self, device):
        a = torch.empty(2, 16, 32, device=device, dtype=torch.float8_e4m3fn)
        scale = torch.ones(1, device=device)
        error = ValueError if _get_torch_cuda_version() >= (13, 4) else NotImplementedError
        with self.assertRaisesRegex(error, "cuBLASLt"):
            scaled_grouped_mm_wrap(
                a, a.transpose(-2, -1), scale, scale, ScalingType.TensorWise, ScalingType.TensorWise,
            )

    @skipIfNoCuteDSLScaledGroupedMM
    @parametrize("format", ["mxfp8", "nvfp4", "mxfp4"])
    def test_scaled_grouped_mm_2d_2d_empty_groups(self, format, device):
        # Groups with no K rows must produce zeros, also when the CTA ran a
        # non-empty tile before, so there are more tiles than SMs. The C++
        # path leaves such groups unwritten, so this targets CuTeDSL only.
        # K is large enough for the non-empty groups' outputs to exceed the tolerance.
        offs = torch.tensor([1, 1, 2, 2, 3, 3, 4, 4], dtype=torch.int32, device=device) * 2048
        with self._assert_runs_cutedsl():
            y = self._run_scaled_grouped_mm_2d_2d(8, 2048, 2048, 8192, format, False, device, offs, compare_cpp=False)
        self.assertEqual(y[1::2], torch.zeros_like(y[1::2]), atol=0, rtol=0)

    @skipIfNoCuteDSLScaledGroupedMM
    @parametrize("format", ["mxfp8", "nvfp4", "mxfp4"])
    def test_scaled_grouped_mm_2d_3d_n64_tiles(self, format, device):
        # Jagged groups averaging 64 rows select a 64-wide N tile, with some
        # groups spanning several N tiles.
        with self._assert_runs_cutedsl():
            self._run_scaled_grouped_mm_2d_3d(16, 1024, 8192, 4096, format, False, device, compare_cpp=False)

    @skipIfNoCuteDSLScaledGroupedMM
    @parametrize("format", ["mxfp8", "nvfp4", "mxfp4"])
    def test_scaled_grouped_mm_2d_3d_phantom_clusters(self, format, device):
        # Many small groups make about a third of the launched clusters
        # padding, which retiring clusters cancel; no real tile may be cancelled.
        for _ in range(3):
            with self._assert_runs_cutedsl():
                self._run_scaled_grouped_mm_2d_3d(128, 4096, 2048, 512, format, False, device, compare_cpp=False)

    @skipIfNoCuteDSLScaledGroupedMM
    @parametrize("format", ["mxfp8", "nvfp4", "mxfp4"])
    def test_scaled_grouped_mm_2d_3d_input_at_mapping_end(self, format, device):
        # Groups smaller than the N tile leave TMA boxes past the last group's
        # rows; with the input ending at unmapped memory those must not fault.
        offs = torch.tensor([32, 64, 96, 128], dtype=torch.int32, device=device)
        with self._assert_runs_cutedsl():
            self._run_scaled_grouped_mm_2d_3d(
                4, 128, 4096, 2048, format, False, device, compare_cpp=False,
                input_group_end_offsets=offs, guard_input_end=True,
            )

    @skipIfNoCuteDSLScaledGroupedMM
    @parametrize("layout", ["2d_2d", "2d_3d"])
    def test_scaled_grouped_mm_empty_contraction(self, layout, device):
        G, M, N = 4, 256, 512
        make_inputs = _zero_mxfp8_2d_2d_inputs if layout == "2d_2d" else _zero_mxfp8_2d_3d_inputs
        with self._assert_runs_cutedsl():
            out = _mxfp8_scaled_grouped_mm(*make_inputs(G, M, N, 0, device))
        self.assertEqual(out.shape, (G, M, N) if layout == "2d_2d" else (M, N))
        self.assertEqual(out, torch.zeros_like(out))

    @skipIfNoCuteDSLScaledGroupedMM
    @parametrize("case", ["scale_a_rows", "scale_b_size", "scale_b_3d", "offs_count", "offs_dtype", "mat_a_transposed"])
    def test_scaled_grouped_mm_2d_3d_invalid_inputs(self, case, device):
        # Inputs ATen rejects must raise here too, not compute on garbage.
        G, M, N, K = 4, 512, 256, 256
        xq, wq, xs, ws, offs = _zero_mxfp8_2d_3d_inputs(G, M, N, K, device)
        if case == "scale_a_rows":
            xs = xs[: M // 2]
        elif case == "scale_b_size":
            ws = ws[:, : ws.shape[1] // 2].contiguous()
        elif case == "scale_b_3d":
            ws = ws.view(G, -1, 4)
        elif case == "offs_count":
            offs = offs[:-1]
        elif case == "offs_dtype":
            offs = offs.to(torch.int64)
        else:
            xq = xq.t().contiguous().t()
        # The override declines these, so ATen reports them.
        msg = {
            "scale_a_rows": "must have scale.shape.0. >= 512",
            "scale_b_size": "must have scale shape",
            "scale_b_3d": "must have a 2d scale",
            "offs_count": "matrix batch sizes have to match",
            "offs_dtype": "Offsets have to be int32",
            "mat_a_transposed": "Expected mat1 to not be transposed",
        }[case]
        with self.assertRaisesRegex((ValueError, RuntimeError), f"{msg}|MSLK MXFP8 grouped GEMM requires"):
            _mxfp8_scaled_grouped_mm(xq, wq, xs, ws, offs)

    @skipIfNoCuteDSLScaledGroupedMM
    @parametrize("case", ["offs_past_m", "offs_decreasing", "scale_a_rows_unpadded", "scale_a_too_narrow"])
    def test_scaled_grouped_mm_2d_3d_device_asserts(self, case, device):
        # Offsets live on the device, so like ATen's kernels the CuTeDSL kernel
        # checks them there; a failed device assert ends the process.
        expected = {
            "offs_past_m": "group offsets must not exceed mat_a.size(0)",
            "offs_decreasing": "group offsets must be nondecreasing",
            "scale_a_rows_unpadded": "scale_a must hold every group's rows padded to 128",
            "scale_a_too_narrow": "scale_a must hold every group's rows padded to 128",
        }[case]
        code = "\n".join([
            inspect.getsource(_zero_mxfp8_2d_3d_inputs),
            inspect.getsource(_mxfp8_scaled_grouped_mm),
            "xq, wq, xs, ws, offs = _zero_mxfp8_2d_3d_inputs(4, 256, 256, 256, DEVICE)",
            "if CASE == 'offs_past_m':",
            "    offs[-1] = 512",
            "elif CASE == 'offs_decreasing':",
            "    offs[1] = 32",
            "elif CASE == 'scale_a_too_narrow':",
            "    xs = xs[:, :4].contiguous()",
            "else:",
            "    xs = xs[:256]",
            "_mxfp8_scaled_grouped_mm(xq, wq, xs, ws, offs)",
        ]).replace("CASE", repr(case))
        self._assert_device_assert_fires(code, expected, device)

    @skipIfNoCuteDSLScaledGroupedMM
    def test_scaled_grouped_mm_nvfp4_2d_2d_misaligned_group(self, device):
        # 16 FP4 values are 8 bytes, but TMA needs 16-byte aligned addresses.
        code = """
x = torch.zeros((256, 64), dtype=torch.uint8, device=DEVICE).view(torch.float4_e2m1fn_x2)
scales = [torch.zeros((256, 12), dtype=torch.float8_e4m3fn, device=DEVICE), torch.ones(2, device=DEVICE)]
recipe = [ScalingType.BlockWise1x16, ScalingType.TensorWise]
swizzle = [SwizzleType.SWIZZLE_32_4_4]
offs = torch.tensor([16, 128], dtype=torch.int32, device=DEVICE)
scaled_grouped_mm(
    x, x.t(), scales, recipe, scales, recipe,
    swizzle_a=swizzle, swizzle_b=swizzle, offs=offs, output_dtype=torch.bfloat16,
)
"""
        self._assert_device_assert_fires(code, "groups along K must start at 16-byte aligned addresses", device)

    @unittest.skipIf(not PLATFORM_SUPPORTS_MXFP8_GROUPED_GEMM, mxfp8_grouped_mm_skip_msg)
    @parametrize("padded", ["mat_a", "mat_b", "scale_a", "scale_b"])
    @parametrize("format", ["mxfp8", "mxfp4"])
    def test_scaled_grouped_mm_mx_rejects_padded_rows(self, padded, format, device):
        *inputs, offs = _zero_mxfp8_2d_2d_inputs(4, 128, 128, 512, device)
        if format == "mxfp4":
            inputs[:2] = [torch.empty(128, 256, dtype=torch.float4_e2m1fn_x2, device=device) for _ in range(2)]
        idx = ["mat_a", "mat_b", "scale_a", "scale_b"].index(padded)
        rows, cols = inputs[idx].shape
        inputs[idx] = torch.empty(rows, cols + 16, dtype=inputs[idx].dtype, device=device)[:, :cols]
        with self.assertRaisesRegex(RuntimeError, "must be (contiguous|row major|column major)"):
            _mxfp8_scaled_grouped_mm(*inputs, offs)

    @skipIfNoCuteDSLScaledGroupedMM
    @parametrize("layout", ["2d_2d", "2d_3d"])
    @parametrize("M,N", [(0, 256), (256, 0)])
    @parametrize("G", [1, 4])
    def test_scaled_grouped_mm_mx_empty_output(self, layout, M, N, G, device):
        make_inputs = _zero_mxfp8_2d_2d_inputs if layout == "2d_2d" else _zero_mxfp8_2d_3d_inputs
        with self._assert_runs_cutedsl():
            out = _mxfp8_scaled_grouped_mm(*make_inputs(G, M, N, 512, device))
        self.assertEqual(out.shape, (G, M, N) if layout == "2d_2d" else (M, N))
        # ATen's strides, which treat empty dimensions as 1.
        strides = (max(M, 1) * max(N, 1), max(N, 1), 1)
        self.assertEqual(out.stride(), strides if layout == "2d_2d" else strides[1:])

    @skipIfNoCuteDSLScaledGroupedMM
    @parametrize("empty", ["M", "N", "K"])
    @parametrize("invalid", ["offs_dtype", "offs_count", "contraction"])
    def test_scaled_grouped_mm_mx_empty_invalid_inputs(self, empty, invalid, device):
        shape = {"M": 256, "N": 256, "K": 256, empty: 0}
        xq, wq, xs, ws, offs = _zero_mxfp8_2d_3d_inputs(4, shape["M"], shape["N"], shape["K"], device)
        if invalid == "offs_dtype":
            offs = offs.to(torch.int64)
        elif invalid == "offs_count":
            offs = offs[:-1]
        else:
            wq = torch.zeros((*wq.shape[:-1], 512), dtype=wq.dtype, device=device)
        msg = {
            "offs_dtype": "Offsets have to be int32",
            "offs_count": "matrix batch sizes have to match",
            "contraction": "contraction dimension of mat_a and mat_b must match",
        }[invalid]
        with self.assertRaisesRegex((ValueError, RuntimeError), msg):
            _mxfp8_scaled_grouped_mm(xq, wq, xs, ws, offs)

    @skipIfNoCuteDSLScaledGroupedMM
    @parametrize("invalid", ["pointer", "row_stride", "inner_stride", "batch_stride"])
    def test_scaled_grouped_mm_mx_empty_invalid_layout(self, invalid, device):
        M, N, K = (256, 256, 0) if invalid in ("row_stride", "inner_stride") else (256, 0, 128)
        xq, wq, xs, ws, offs = _zero_mxfp8_2d_3d_inputs(4, M, N, K, device)
        if invalid == "pointer":
            xq = torch.zeros(M * K + 1, dtype=xq.dtype, device=device)[1:].view(M, K)
            msg = "expected data_ptr to be aligned to 16 bytes"
        elif invalid == "row_stride":
            xq = torch.zeros((M, K), dtype=xq.dtype, device=device)
            msg = "strides should be multiple of 16 bytes"
        elif invalid == "inner_stride":
            xq = torch.empty_strided((M, K), (16, 2), dtype=xq.dtype, device=device)
            msg = "Invalid strides/sizes"
        else:
            wq = torch.empty_strided((4, N, K), (1, K, 1), dtype=wq.dtype, device=device)
            msg = "batch stride must yield 16-byte-aligned per-batch pointers"
        with self.assertRaisesRegex(RuntimeError, msg):
            _mxfp8_scaled_grouped_mm(xq, wq, xs, ws, offs)

    @skipIfNoCuteDSLScaledGroupedMM
    def test_scaled_grouped_mm_mx_wide_scale_a(self, device):
        # Same scale storage as fewer but wider rows.
        xq, wq, xs, ws, offs = _zero_mxfp8_2d_3d_inputs(4, 256, 256, 256, device)
        xq = torch.randn(xq.shape, device=device).to(xq.dtype)
        wq = torch.randn(wq.shape, device=device).to(wq.dtype)
        xs, ws = (torch.ones(s.shape, device=device).to(s.dtype) for s in (xs, ws))
        expected = _mxfp8_scaled_grouped_mm(xq, wq, xs, ws, offs)
        self.assertGreater(expected.abs().max().item(), 0)
        with self._assert_runs_cutedsl():
            out = _mxfp8_scaled_grouped_mm(xq, wq, xs.view(256, 16), ws, offs)
        self.assertEqual(out, expected)

    @skipIfNoCuteDSLScaledGroupedMM
    @parametrize("layout,G,M,N,fits", [
        ("2d_3d", 1024, 32768, 4096, True),
        ("2d_3d", 1024, 32768, 16384, False),
        ("2d_2d", 1, 144, 2**24 - 256, True),
        ("2d_2d", 1, 144, 2**24, False),
    ])
    def test_scaled_grouped_mm_mx_launch_grid(self, layout, G, M, N, fits, device):
        module = importlib.import_module("torch._native.ops.scaled_grouped_mm.scaled_grouped_mm_blockscaled")
        fmt = module._BLOCKSCALED_FORMATS["mxfp8"]
        _, grid = module._select_launch(fmt, M, N, 128, G, layout == "2d_2d")
        self.assertEqual(max(grid[1:]) <= module._MAX_GRID_DIM_YZ, fits)

    @skipIfNoCuteDSLScaledGroupedMM
    @parametrize("layout", ["2d_2d", "2d_3d"])
    def test_scaled_grouped_mm_mx_declines_large_grid(self, layout, device):
        # A lower limit stands in for inputs too large to allocate here.
        module = importlib.import_module("torch._native.ops.scaled_grouped_mm.scaled_grouped_mm_blockscaled")
        make_inputs = _zero_mxfp8_2d_2d_inputs if layout == "2d_2d" else _zero_mxfp8_2d_3d_inputs
        xq, wq, xs, ws, offs = make_inputs(1, 256, 1024, 256, device)
        recipe, swizzle = [ScalingType.BlockWise1x32.value], [SwizzleType.SWIZZLE_32_4_4.value]
        args = (xq, wq.transpose(-2, -1), [xs], recipe, swizzle, [ws], recipe, swizzle, offs, None, None, (), False)
        self.assertTrue(module._should_use_cutedsl_scaled_grouped_mm_blockscaled(*args))
        with unittest.mock.patch.object(module, "_MAX_GRID_DIM_YZ", 0):
            self.assertFalse(module._should_use_cutedsl_scaled_grouped_mm_blockscaled(*args))

    @skipIfNoCuteDSLScaledGroupedMM
    @parametrize("shared", ["a", "b"])
    def test_scaled_grouped_mm_nvfp4_shared_global_scale(self, shared, device):
        G, M, N, K = 4, 512, 256, 512
        offs = torch.arange(1, G + 1, dtype=torch.int32, device=device) * (M // G)
        xq = torch.randint(256, (M, K // 2), dtype=torch.uint8, device=device).view(torch.float4_e2m1fn_x2)
        wq = torch.randint(256, (G, N, K // 2), dtype=torch.uint8, device=device).view(torch.float4_e2m1fn_x2)
        xs = torch.ones(M, K // 16, device=device).to(torch.float8_e4m3fn)
        ws = torch.ones(G, N * K // 16, device=device).to(torch.float8_e4m3fn)
        single = torch.full((1,), 0.5, device=device)
        per_group = torch.arange(1, G + 1, dtype=torch.float32, device=device)

        def run(shared_scale):
            x_global, w_global = (shared_scale, per_group) if shared == "a" else (per_group, shared_scale)
            kwargs = _build_scaled_grouped_mm_kwargs([xs, x_global], [ws, w_global], offs, "nvfp4")
            return scaled_grouped_mm_wrap(xq, wq.transpose(-2, -1), **kwargs)

        expected = run(single.repeat(G))
        self.assertGreater(expected.abs().max().item(), 0)
        with self._assert_runs_cutedsl():
            out = run(single)
        self.assertEqual(out, expected)

    @skipIfNoCuteDSLScaledGroupedMM
    def test_scaled_grouped_mm_mx_concurrent_streams(self, device):
        # Overlapping calls must not share per-call metadata such as TMA descriptors.
        cases = []
        for G in (4, 16):
            xq, wq, xs, ws, offs = _zero_mxfp8_2d_3d_inputs(G, 8192, 2048, 2048, device)
            xq = torch.randn(xq.shape, device=device).to(xq.dtype)
            wq = torch.randn(wq.shape, device=device).to(wq.dtype)
            xs, ws = (torch.ones(s.shape, device=device).to(s.dtype) for s in (xs, ws))
            cases.append((xq, wq, xs, ws, offs))
        with self._assert_runs_cutedsl():
            expected = [_mxfp8_scaled_grouped_mm(*case) for case in cases]
        torch.cuda.synchronize(device)

        streams = [torch.cuda.Stream(device) for _ in cases]
        results = []
        for _ in range(20):
            for i, (stream, case) in enumerate(zip(streams, cases)):
                with torch.cuda.stream(stream):
                    results.append((i, _mxfp8_scaled_grouped_mm(*case)))
        torch.cuda.synchronize(device)
        for i, result in results:
            self.assertEqual(result, expected[i])

    @skipIfRocm
    @unittest.skipIf(IS_SM10X and "USE_MSLK" in torch.__config__.show(), "MSLK grouped GEMM is supported")
    def test_scaled_grouped_mm_mslk_unsupported_platform(self, device):
        a = torch.empty(128, 64, device=device, dtype=torch.float4_e2m1fn_x2)
        scale = torch.empty(512, device=device, dtype=torch.float8_e8m0fnu)
        offs = torch.tensor([128], device=device, dtype=torch.int32)
        error = NotImplementedError if IS_SM10X else ValueError
        with self.assertRaisesRegex(error, "MSLK MXFP4 grouped GEMM requires"):
            scaled_grouped_mm_wrap(
                a, a.t(), scale, scale, ScalingType.BlockWise1x32, ScalingType.BlockWise1x32,
                swizzle_a=SwizzleType.SWIZZLE_32_4_4, swizzle_b=SwizzleType.SWIZZLE_32_4_4, offs=offs,
            )

    @parametrize("wrap_v2", [False, True])
    @parametrize("groups", [1, 2])
    def test_scaled_grouped_mm_offsets(self, device, wrap_v2, groups):
        if groups == 1 and not PLATFORM_SUPPORTS_FP8_GROUPED_GEMM:
            self.skipTest(f8_grouped_msg)
        if not wrap_v2 and not (PLATFORM_SUPPORTS_FP8_GROUPED_GEMM or IS_SM10X):
            self.skipTest("legacy grouped GEMM requires a supported device")
        a = torch.ones(16, 64, device=device, dtype=e4m3_type)
        scale = torch.ones(16 * groups, device=device)
        values = [64, 0] if groups == 1 else [32, 0, 64, 0]
        offs = torch.tensor(values, device=device, dtype=torch.int32)[::2]
        self.assertEqual(offs.stride(), (2,))
        self.assertEqual(offs.is_contiguous(), groups == 1)
        if groups == 1:
            result = scaled_grouped_mm_wrap(
                a, a.t(), scale, scale, ScalingType.RowWise, ScalingType.RowWise,
                offs=offs, wrap_v2=wrap_v2,
            )
            expected = torch.full((1, 16, 16), 64, device=device, dtype=torch.bfloat16)
            self.assertEqual(result, expected)
        else:
            with self.assertRaisesRegex(ValueError, "Offsets have to be contiguous"):
                scaled_grouped_mm_wrap(
                    a, a.t(), scale, scale, ScalingType.RowWise, ScalingType.RowWise,
                    offs=offs, wrap_v2=wrap_v2,
                )

    @skipIfRocm
    @parametrize("recipe", ["mxfp4", "nvfp4"])
    @parametrize("side", ["a", "b"])
    @parametrize("trailing", [False, True])
    def test_scaled_grouped_mm_rejects_unsupported_mnk4_swizzle(self, device, recipe, side, trailing):
        value = torch.ones(128, 128, device=device, dtype=torch.float32)
        a = _float32_to_float4_e2m1fn_x2(value)
        scaling = ScalingType.BlockWise1x32 if recipe == "mxfp4" else ScalingType.BlockWise1x16
        dtype = torch.float8_e8m0fnu if recipe == "mxfp4" else torch.float8_e4m3fn
        scale = torch.ones(512 if recipe == "mxfp4" else 1024, device=device, dtype=dtype).reshape(128, -1)
        if recipe == "nvfp4":
            scaling = [scaling, ScalingType.TensorWise]
            scale = [scale, torch.ones(1, device=device)]
        offs = torch.tensor([128], device=device, dtype=torch.int32)
        if PLATFORM_SUPPORTS_MXFP8_GROUPED_GEMM:
            result = scaled_grouped_mm(a, a.t(), scale, scaling, scale, scaling, offs=offs)
            self.assertEqual(result, torch.full_like(result, 128))
        swizzle = [SwizzleType.NO_SWIZZLE, SwizzleType.SWIZZLE_MN_K4] if trailing else SwizzleType.SWIZZLE_MN_K4
        kwargs = {f"swizzle_{side}": swizzle}
        with self.assertRaisesRegex(ValueError, "Invalid scaling configuration for grouped GEMM"):
            scaled_grouped_mm(
                a, a.t(), scale, scaling, scale, scaling, offs=offs, **kwargs,
            )

    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_MXFP8_GROUPED_GEMM, mxfp8_grouped_mm_skip_msg)
    def test_scaled_grouped_mm_mslk_rejects_padded_out(self, device):
        a = torch.ones(128, 128, device=device, dtype=torch.float8_e4m3fn)
        b = a.t().unsqueeze(0)
        scale_a = torch.ones(128, 4, device=device, dtype=torch.float8_e8m0fnu)
        scale_b = torch.ones(1, 512, device=device, dtype=torch.float8_e8m0fnu)
        offs = torch.tensor([128], device=device, dtype=torch.int32)
        out = torch.empty(128, 256, device=device, dtype=torch.bfloat16)[:, :128]
        with self.assertRaisesRegex(ValueError, "MSLK MXFP8 grouped GEMM requires a contiguous output"):
            scaled_grouped_mm_wrap(
                a, b, scale_a, scale_b, ScalingType.BlockWise1x32, ScalingType.BlockWise1x32,
                swizzle_a=SwizzleType.SWIZZLE_32_4_4, swizzle_b=SwizzleType.SWIZZLE_32_4_4,
                offs=offs, out=out,
            )

    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_MXFP8_GROUPED_GEMM, mxfp8_grouped_mm_skip_msg)
    @parametrize("legacy", [False, True])
    def test_scaled_grouped_mm_mslk_rejects_layout(self, device, legacy):
        a = torch.empty(2, 128, 128, device=device, dtype=torch.float8_e4m3fn)
        scale = torch.empty(2, 512, device=device, dtype=torch.float8_e8m0fnu)
        with self.assertRaisesRegex(ValueError, "requires 2D/2D or 2D/3D inputs"):
            if legacy:
                torch._scaled_grouped_mm(a, a.transpose(-2, -1), scale, scale)
            else:
                scaled_grouped_mm(
                    a, a.transpose(-2, -1), scale, ScalingType.BlockWise1x32, scale, ScalingType.BlockWise1x32,
                    swizzle_a=SwizzleType.SWIZZLE_32_4_4, swizzle_b=SwizzleType.SWIZZLE_32_4_4,
                )

    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_MXFP8_GROUPED_GEMM, mxfp8_grouped_mm_skip_msg)
    @parametrize("format,legacy", [("mxfp8", False), ("mxfp4", False), ("nvfp4", False), ("mxfp8", True)])
    def test_scaled_grouped_mm_mslk_rejects_group_count(self, device, format, legacy):
        offs = torch.tensor([128], device=device, dtype=torch.int32)
        value = torch.ones(128, 128, device=device, dtype=torch.bfloat16)
        _, a, block_scale, global_scale = _2d_grouped_tensor_to_blocked_scaled(
            value, 128, 1, offs, format=format
        )
        scale = [block_scale, global_scale] if format == "nvfp4" else block_scale
        kwargs = _build_scaled_grouped_mm_kwargs(scale, scale, offs.repeat(1025), format)
        with self.assertRaisesRegex(ValueError, r"batchCount must be in \[1, 1024\]"):
            if legacy:
                torch._scaled_grouped_mm(a, a.t(), block_scale, block_scale, offs=offs.repeat(1025))
            else:
                scaled_grouped_mm_wrap(a, a.t(), **kwargs)

    @parametrize("format", ["mxfp8", "mxfp4", "nvfp4"])
    @parametrize("out_dtype", [torch.float16, torch.float32])
    @parametrize("fake", [False, True])
    def test_scaled_grouped_mm_v2_rejects_blockwise_out_dtype(self, device, format, out_dtype, fake):
        with FakeTensorMode() if fake else contextlib.nullcontext():
            offs = torch.tensor([128], device=device, dtype=torch.int32)
            dtype = torch.float8_e4m3fn if format == "mxfp8" else torch.float4_e2m1fn_x2
            a = torch.empty(128, 128 if format == "mxfp8" else 64, device=device, dtype=dtype)
            scale_dtype = torch.float8_e4m3fn if format == "nvfp4" else torch.float8_e8m0fnu
            block_scale = torch.empty(128, 8 if format == "nvfp4" else 4, device=device, dtype=scale_dtype)
            scale = [block_scale, torch.ones(1, device=device)] if format == "nvfp4" else block_scale
            kwargs = _build_scaled_grouped_mm_kwargs(scale, scale, offs, format)
            kwargs["out_dtype"] = out_dtype
            with self.assertRaisesRegex(ValueError, "^Grouped scaling configuration requires BFloat16 output$"):
                scaled_grouped_mm_wrap(a, a.t(), **kwargs)

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_CUBLASLT_FP8_GROUPED_GEMM,
        cublaslt_grouped_mm_skip_msg
    )
    @parametrize("op,scale_mode", [("2d/2d", "groupwise"), ("3d/3d", "tensorwise")])
    @parametrize("mode", ["default", "reduce-overhead"])
    def test_scaled_grouped_gemm_cublaslt_compiled(self, op, scale_mode, mode, device):
        torch._dynamo.reset()  # each shape combination needs fresh compilation state
        A, B_T, scale_a, scale_b, offs, _, _, _ = (
            self.scaled_grouped_gemm_cublaslt_helper(
                op, e4m3_type, e4m3_type, scale_mode, device
            )
        )

        recipe = ScalingType.TensorWise
        args = (A, B_T.transpose(-2, -1), scale_a, recipe, scale_b, recipe)
        f_ref = scaled_grouped_mm
        f = torch.compile(f_ref, fullgraph=True, mode=mode)
        C_ref = f_ref(*args, offs=offs)
        skips_before = torch._dynamo.utils.counters["inductor"]["cudagraph_skips"]
        for _ in range(3):
            torch.compiler.cudagraph_mark_step_begin()
            C = f(*args, offs=offs)
            self.assertEqual(C, C_ref)
            del C
        if mode == "reduce-overhead":
            self.assertEqual(torch._dynamo.utils.counters["inductor"]["cudagraph_skips"], skips_before)

    def scaled_grouped_gemm_cublaslt_hopper_scale_helper(
        self, op, recipe_a, recipe_b, device, case="regular", out_dtype=torch.bfloat16
    ):
        ngroups = 33 if case == "many_groups" else 3
        fixed = [144 if case == "partial" else 256] * ngroups
        varying = [0, 144, 528] if case == "padded" else [128, 256, 384]
        if case == "many_groups":
            fixed = [16] * ngroups
            varying = [128, 256, 384] * (ngroups // 3)
        group_m = varying if op == "2d/3d" else fixed
        group_n = varying if op == "3d/2d" else fixed
        group_k = varying if op == "2d/2d" else fixed
        if case == "empty_m":
            group_m = [0] * ngroups
        if case == "empty_n":
            group_n = [0] * ngroups

        def make_scale(recipe, outer, k, group, is_a):
            inner_blocks = ceil_div(k, 128)
            if recipe == ScalingType.BlockWise1x128:
                outer_blocks = outer
            else:
                outer_blocks = ceil_div(outer, 128)
            outer_index = torch.arange(outer_blocks, device=device).unsqueeze(1)
            inner_index = torch.arange(inner_blocks, device=device).unsqueeze(0)
            if is_a:
                exponent = (outer_index + 2 * inner_index + group) % 3
            else:
                exponent = (2 * outer_index + inner_index + 2 * group + 1) % 3
            logical_scale = torch.exp2(exponent.float())
            if recipe == ScalingType.BlockWise1x128:
                packed_scale = logical_scale.t().contiguous().flatten()
            else:
                packed_scale, _ = _pad_128x128_scales(logical_scale)
                packed_scale = packed_scale.flatten()
            return logical_scale, packed_scale

        a_hp_groups = []
        b_hp_groups = []

        def make(recipe, is_a, hp_groups):
            def make_group(group, outer, k):
                value = torch.ones((outer, k), device=device, dtype=torch.float8_e4m3fn)
                logical_scale, packed_scale = make_scale(recipe, outer, k, group, is_a)
                expanded = logical_scale.repeat_interleave(128, dim=1)[:, :k]
                if recipe == ScalingType.BlockWise128x128:
                    expanded = expanded.repeat_interleave(128, dim=0)[:outer]
                hp_groups.append(value.float() * expanded)
                return value, packed_scale
            return make_group

        (A, scale_a), (B_T, scale_b), offs, out_cat, _, _ = (
            make_grouped_gemm_inputs(
                op,
                group_m,
                group_n,
                group_k,
                make(recipe_a, True, a_hp_groups),
                make(recipe_b, False, b_hp_groups),
                device,
            )
        )
        expected_groups = [
            (a @ b.t()).to(out_dtype)
            for a, b in zip(a_hp_groups, b_hp_groups)
        ]
        expected = combine_grouped_gemm_values(expected_groups, out_cat)
        if case == "padded":
            if op in ("2d/2d", "2d/3d"):
                A = torch.nn.functional.pad(A, (0, 128) if op == "2d/2d" else (0, 0, 0, 128))
            if op in ("2d/2d", "3d/2d"):
                B_T = torch.nn.functional.pad(B_T, (0, 128) if op == "2d/2d" else (0, 0, 0, 128))
        return A, B_T, scale_a, scale_b, offs, expected

    def scaled_grouped_gemm_cublaslt_mnk4_helper(
        self, op, recipe, device, case="regular", out_dtype=torch.bfloat16,
        a_dtype=torch.float8_e4m3fn, b_dtype=torch.float8_e4m3fn,
    ):
        ngroups = 3
        group_m = group_n = [128] * ngroups
        group_k = [640] * ngroups
        block_size = 32 if recipe == ScalingType.BlockWise1x32 else 128
        if case == "jagged_m":
            group_m, group_n = [3, 5, 8], [16] * ngroups
        elif case == "jagged_n":
            align = 4 if out_dtype == torch.float32 else 8
            group_m, group_n = [16] * ngroups, [align, align, 2 * align]
        elif case == "partial_k":
            group_k = [block_size + 16] * ngroups
        elif case == "zero_group":
            if op == "2d/2d":
                group_k = [0, 640, 640]
            elif op == "2d/3d":
                group_m = [0, 128, 128]
            else:
                group_n = [0, 128, 128]
        hp_groups = [[], []]

        def make(is_a):
            def make_group(group, outer, k):
                values = torch.exp2(-(torch.arange(k, device=device) // block_size % 5).float())
                value = values.expand(outer, k).to(a_dtype if is_a else b_dtype).contiguous()
                rows = torch.arange(outer, device=device).unsqueeze(1)
                kb = torch.arange(ceil_div(k, block_size), device=device).unsqueeze(0)
                exponent = (rows + kb) % 3 if is_a else (2 * rows + kb + 1) % 3
                scales = torch.exp2((exponent + kb // 4 + group - 4).float())
                hp_groups[0 if is_a else 1].append(value.float() * scales.repeat_interleave(block_size, dim=1)[:, :k])
                return value, to_mnk4(scales)
            return make_group

        (A, scale_a), (B_T, scale_b), offs, out_cat, _, _ = (
            make_grouped_gemm_inputs(
                op, group_m, group_n, group_k, make(True), make(False), device
            )
        )
        expected_groups = [(a @ b.t()).to(out_dtype) for a, b in zip(*hp_groups)]
        expected = combine_grouped_gemm_values(expected_groups, out_cat)
        return A, B_T, scale_a, scale_b, offs, expected

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_CUBLASLT_FP8_GROUPED_GEMM,
        cublaslt_grouped_mm_skip_msg,
    )
    @parametrize("scalar_a", [False, True])
    @parametrize("scalar_shape", [(), (1,)])
    @parametrize("op", ["2d/2d", "2d/3d", "3d/2d", "3d/3d"])
    def test_scaled_grouped_gemm_cublaslt_mixed_scale_layouts(self, scalar_a, scalar_shape, op, device):
        A, B_T, _, _, offs, a_groups, b_groups, out_cat = self.scaled_grouped_gemm_cublaslt_helper(
            op, e4m3_type, e4m3_type, "tensorwise", device
        )
        A.fill_(1)
        B_T.fill_(1)
        ngroups = len(a_groups)
        scalar = torch.full(scalar_shape, 2.0, device=device)
        per_group = torch.arange(ngroups, device=device).float() + 3
        scale_a, scale_b = (scalar, per_group) if scalar_a else (per_group, scalar)
        result = scaled_grouped_mm_wrap(
            A, B_T.transpose(-2, -1), scale_a, scale_b,
            ScalingType.TensorWise, ScalingType.TensorWise, offs=offs,
        )
        expected_groups = []
        for group, (a, b) in enumerate(zip(a_groups, b_groups)):
            sa = scale_a.flatten()[0 if scalar_a else group]
            sb = scale_b.flatten()[group if scalar_a else 0]
            group_value = torch.full((a.size(0), b.size(0)), a.size(1), device=device)
            expected_groups.append(group_value * sa * sb)
        expected = combine_grouped_gemm_values(expected_groups, out_cat).to(result.dtype)
        self.assertEqual(result, expected)

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUBLASLT_FP8_GROUPED_GEMM, cublaslt_grouped_mm_skip_msg)
    @parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
    @parametrize("shape", [(0, 16, 16), (2, 0, 16), (2, 16, 0)])
    def test_scaled_grouped_gemm_cublaslt_empty_output(self, device, out_dtype, shape):
        groups, m, n = shape
        a = torch.empty(groups, m, 32, device=device, dtype=torch.float8_e4m3fn)
        b = torch.empty(groups, n, 32, device=device, dtype=torch.float8_e4m3fn).transpose(-2, -1)
        scale = torch.ones(1, device=device)
        result = scaled_grouped_mm(
            a, b, scale, ScalingType.TensorWise, scale, ScalingType.TensorWise, output_dtype=out_dtype,
        )
        self.assertEqual(result, torch.empty(shape, device=device, dtype=out_dtype))

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUBLASLT_FP8_GROUPED_GEMM, cublaslt_grouped_mm_skip_msg)
    @parametrize("op", ["2d/3d", "3d/2d"])
    def test_scaled_grouped_gemm_cublaslt_zero_groups_nonempty_output(self, device, op):
        a_shape, b_shape = ((16, 32), (0, 16, 32)) if op == "2d/3d" else ((0, 16, 32), (16, 32))
        a = torch.empty(a_shape, device=device, dtype=torch.float8_e4m3fn)
        b = torch.empty(b_shape, device=device, dtype=torch.float8_e4m3fn).transpose(-2, -1)
        scale = torch.ones(1, device=device)
        offs = torch.empty(0, device=device, dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, r"batchCount must be in \[1, 1024\]"):
            scaled_grouped_mm_wrap(
                a, b, scale, scale, ScalingType.TensorWise, ScalingType.TensorWise, offs=offs,
            )

    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUBLASLT_FP32_BLOCK_GROUPED_GEMM, cublaslt_fp32_block_skip_msg)
    @parametrize("op,case,out_dtype", [
        ("2d/2d", "regular", torch.bfloat16),
        ("2d/3d", "regular", torch.bfloat16),
        ("3d/2d", "regular", torch.bfloat16),
        ("3d/3d", "regular", torch.bfloat16),
        ("2d/2d", "many_groups", torch.bfloat16),
        ("2d/2d", "empty_m", torch.bfloat16),
        ("2d/2d", "empty_n", torch.bfloat16),
        ("2d/2d", "padded", torch.float32),
        ("2d/3d", "padded", torch.float16),
        ("3d/2d", "padded", torch.bfloat16),
        ("3d/3d", "partial", torch.float32),
    ])
    @parametrize("scale_pair", ["1x128/1x128", "1x128/128x128", "128x128/1x128"])
    def test_scaled_grouped_gemm_cublaslt_hopper_block_scales(self, op, case, out_dtype, scale_pair, device):
        recipe_by_name = {
            "1x128": ScalingType.BlockWise1x128,
            "128x128": ScalingType.BlockWise128x128,
        }
        a_name, b_name = scale_pair.split("/")
        recipe_a = recipe_by_name[a_name]
        recipe_b = recipe_by_name[b_name]
        A, B_T, scale_a, scale_b, offs, expected = (
            self.scaled_grouped_gemm_cublaslt_hopper_scale_helper(
                op, recipe_a, recipe_b, device, case=case, out_dtype=out_dtype
            )
        )

        C = scaled_grouped_mm_wrap(
            A,
            B_T.transpose(-2, -1),
            scale_a,
            scale_b,
            recipe_a,
            recipe_b,
            offs=offs,
            out_dtype=out_dtype,
        )

        self.assertEqual(C[..., :expected.size(-2), :expected.size(-1)], expected)
        if case == "partial" and scale_pair == "1x128/1x128":
            compiled = torch.compile(scaled_grouped_mm, fullgraph=True)
            self.assertEqual(
                compiled(A, B_T.transpose(-2, -1), scale_a, recipe_a, scale_b, recipe_b,
                         output_dtype=out_dtype),
                expected,
            )

    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUBLASLT_FP32_BLOCK_GROUPED_GEMM, cublaslt_fp32_block_skip_msg)
    @parametrize("case,side,swizzle", [
        (case, None, None) for case in ("pair", "fixed_m_2d", "fixed_m_3d", "shape", "fast_accum")
    ] + [
        ("swizzle", side, swizzle) for side in ("a", "b")
        for swizzle in (SwizzleType.SWIZZLE_32_4_4, [SwizzleType.NO_SWIZZLE, SwizzleType.SWIZZLE_32_4_4])
    ])
    def test_scaled_grouped_gemm_cublaslt_hopper_validation(self, device, case, side, swizzle):
        recipe = ScalingType.BlockWise1x128
        recipe_a = ScalingType.BlockWise128x128 if case in ("pair", "fixed_m_2d") else recipe
        recipe_b = ScalingType.BlockWise128x128 if case == "pair" else recipe
        op = "2d/2d" if case == "fixed_m_2d" else "3d/3d"
        a, b_t, sa, sb, offs, _ = self.scaled_grouped_gemm_cublaslt_hopper_scale_helper(
            op, recipe_a, recipe_b, device
        )
        if case.startswith("fixed_m"):
            a = a[..., :6, :]
        elif case == "shape":
            sa = sa[:, :-1].contiguous()
        messages = {
            "pair": "Invalid scaling configuration for grouped GEMM",
            "fixed_m_2d": "outer dimension to be divisible by 4",
            "fixed_m_3d": "outer dimension to be divisible by 4",
            "shape": "must have shape",
            "fast_accum": "doesn't support fast accum",
            "swizzle": "empty or NO_SWIZZLE",
        }
        kwargs = {f"swizzle_{side}": swizzle} if case == "swizzle" else {}
        error = RuntimeError if case == "fast_accum" else ValueError
        with self.assertRaisesRegex(error, messages[case]):
            scaled_grouped_mm_wrap(
                a, b_t.transpose(-2, -1), sa, sb, recipe_a, recipe_b,
                offs=offs, use_fast_accum=case == "fast_accum", **kwargs,
            )

    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUBLASLT_FP32_BLOCK_GROUPED_GEMM, cublaslt_fp32_block_skip_msg)
    @parametrize("op,side", [("2d/2d", "a"), ("2d/2d", "b"), ("2d/3d", "a"), ("3d/2d", "b")])
    @parametrize("recipe_a,recipe_b", [
        (ScalingType.BlockWise1x128, ScalingType.BlockWise1x128),
        (ScalingType.BlockWise1x128, ScalingType.BlockWise128x128),
        (ScalingType.BlockWise128x128, ScalingType.BlockWise1x128),
    ])
    def test_scaled_grouped_gemm_cublaslt_hopper_scale_rank(self, device, op, side, recipe_a, recipe_b):
        a, b_t, sa, sb, offs, _ = self.scaled_grouped_gemm_cublaslt_hopper_scale_helper(
            op, recipe_a, recipe_b, device
        )
        if side == "a":
            sa = sa.reshape(-1, 2)
        else:
            sb = sb.reshape(-1, 2)
        with self.assertRaisesRegex(ValueError, f"scale_{side}.*must be a 1D tensor"):
            scaled_grouped_mm(a, b_t.transpose(-2, -1), sa, recipe_a, sb, recipe_b, offs=offs)

    @skipIfRocm
    @unittest.skipIf(
        not (PLATFORM_SUPPORTS_CUBLASLT_FP8_GROUPED_GEMM and not IS_SM90),
        "Hopper block scaling rejection requires CUDA 13.4+ on a non-Hopper GPU",
    )
    @parametrize("recipe_a,recipe_b", [
        (ScalingType.BlockWise1x128, ScalingType.BlockWise1x128),
        (ScalingType.BlockWise1x128, ScalingType.BlockWise128x128),
        (ScalingType.BlockWise128x128, ScalingType.BlockWise1x128),
    ])
    def test_scaled_grouped_gemm_cublaslt_hopper_arch(self, device, recipe_a, recipe_b):
        a = torch.ones(1, 128, 128, device=device, dtype=torch.float8_e4m3fn)
        sa = torch.ones(1, 128 if recipe_a == ScalingType.BlockWise1x128 else 4, device=device)
        sb = torch.ones(1, 128 if recipe_b == ScalingType.BlockWise1x128 else 4, device=device)
        with self.assertRaisesRegex(ValueError, "requires SM9.x"):
            scaled_grouped_mm(a, a.transpose(-2, -1), sa, recipe_a, sb, recipe_b)


    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUBLASLT_FP32_BLOCK_GROUPED_GEMM, cublaslt_fp32_block_skip_msg)
    def test_scaled_grouped_gemm_cublaslt_hopper_zero_scale_stride(self, device):
        a = torch.ones(1, 128, 128, device=device, dtype=torch.float8_e4m3fn)
        scale = torch.ones(1, 128, device=device).as_strided((1, 128), (0, 1))
        self.assertEqual(scale.stride(0), 0)
        recipe = ScalingType.BlockWise1x128
        result = scaled_grouped_mm(a, a.transpose(-2, -1), scale, recipe, scale, recipe)
        self.assertEqual(result, torch.full_like(result, 128))

    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUBLASLT_FP32_BLOCK_GROUPED_GEMM, cublaslt_fp32_block_skip_msg)
    @parametrize("side", ["a", "b"])
    def test_scaled_grouped_gemm_cublaslt_hopper_jagged_alignment(self, device, side):
        _, stderr = self.run_process_no_exception(f"""
import torch
from torch.nn.functional import scaled_grouped_mm, ScalingType
a = torch.ones(16, 128, device='cuda', dtype=torch.float8_e4m3fn)
b = torch.ones(2, 128, 128, device='cuda', dtype=torch.float8_e4m3fn)
sa = torch.ones(16, device='cuda')
sb = torch.ones(2, 128, device='cuda')
if {side!r} == 'b':
    a, b, sa, sb = b, a, sb, sa
scaled_grouped_mm(a, b.transpose(-2, -1), sa, ScalingType.BlockWise1x128,
                  sb, ScalingType.BlockWise1x128,
                  offs=torch.tensor([8, 14], device='cuda', dtype=torch.int32))
torch.cuda.synchronize()
""")
        dimension = "M" if side == "a" else "N"
        self.assertIn(f"scale_{side} requires group {dimension} divisible by 4".encode(), stderr)

    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUBLASLT_FP32_BLOCK_GROUPED_GEMM, cublaslt_fp32_block_skip_msg)
    def test_scaled_grouped_gemm_cublaslt_hopper_scale_bounds(self, device):
        _, stderr = self.run_process_no_exception("""
import torch
from torch.nn.functional import scaled_grouped_mm, ScalingType
a = torch.ones(128, 128, device='cuda', dtype=torch.float8_e4m3fn)
b = a.unsqueeze(0).transpose(-2, -1)
scaled_grouped_mm(a, b, torch.empty(0, device='cuda'), ScalingType.BlockWise1x128,
                  torch.ones(1, 128, device='cuda'), ScalingType.BlockWise1x128,
                  offs=torch.tensor([128], device='cuda', dtype=torch.int32))
torch.cuda.synchronize()
""")
        self.assertIn(b"scale_a is too small for the grouped block scale layout", stderr)

    @skipIfRocm
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_CUBLASLT_MNK4,
        cublaslt_mnk4_skip_msg,
    )
    @parametrize("op,case,a_dtype,b_dtype,out_dtype,fast_accum", [
        (op, "regular", a_dtype, b_dtype, out_dtype, fast_accum)
        for op in ("2d/2d", "2d/3d", "3d/2d", "3d/3d")
        for a_dtype, b_dtype in (
            (torch.float8_e4m3fn, torch.float8_e4m3fn),
            (torch.float8_e4m3fn, torch.float8_e5m2),
            (torch.float8_e5m2, torch.float8_e4m3fn),
        )
        for out_dtype in (torch.bfloat16, torch.float16, torch.float32)
        for fast_accum in (False, True)
    ] + [
        (op, case, torch.float8_e4m3fn, torch.float8_e4m3fn, torch.bfloat16, False)
        for op, case in (
            ("2d/3d", "jagged_m"), ("3d/2d", "jagged_n"), ("2d/2d", "partial_k"),
            ("2d/2d", "zero_group"), ("2d/3d", "zero_group"), ("3d/2d", "zero_group"),
        )
    ] + [
        ("3d/2d", "jagged_n", torch.float8_e4m3fn, torch.float8_e4m3fn, torch.float32, False),
    ])
    @parametrize("recipe", [ScalingType.BlockWise1x32, ScalingType.BlockWise1x128])
    def test_scaled_grouped_gemm_cublaslt_mnk4(
        self, op, case, a_dtype, b_dtype, recipe, out_dtype, fast_accum, device
    ):
        A, B_T, scale_a, scale_b, offs, expected = self.scaled_grouped_gemm_cublaslt_mnk4_helper(
            op, recipe, device, case=case, out_dtype=out_dtype, a_dtype=a_dtype, b_dtype=b_dtype
        )
        C = scaled_grouped_mm_wrap(
            A,
            B_T.transpose(-2, -1),
            scale_a,
            scale_b,
            recipe,
            recipe,
            offs=offs,
            swizzle_a=SwizzleType.SWIZZLE_MN_K4,
            swizzle_b=SwizzleType.SWIZZLE_MN_K4,
            use_fast_accum=fast_accum,
            out_dtype=out_dtype,
        )
        self.assertEqual(C, expected)

    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUBLASLT_MNK4, cublaslt_mnk4_skip_msg)
    @parametrize("recipe", [ScalingType.BlockWise1x32, ScalingType.BlockWise1x128])
    @parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_scaled_grouped_gemm_cublaslt_mnk4_jagged_n_alignment(self, device, recipe, out_dtype):
        offs = [2, 8, 16] if out_dtype == torch.float32 else [4, 8, 16]
        scale_b_elems = 80 if out_dtype == torch.float32 else 64
        _, stderr = self.run_process_no_exception(f"""
import torch
from torch.nn.functional import scaled_grouped_mm, ScalingType, SwizzleType
a = torch.ones(3, 16, 128, device={device!r}, dtype=torch.float8_e4m3fn)
b = torch.ones(16, 128, device={device!r}, dtype=torch.float8_e4m3fn)
sa = torch.ones(3, 64, device={device!r}, dtype=torch.float8_e8m0fnu)
sb = torch.ones({scale_b_elems}, device={device!r}, dtype=torch.float8_e8m0fnu)
recipe = ScalingType({recipe.value})
scaled_grouped_mm(a, b.t(), sa, recipe, sb, recipe,
                  offs=torch.tensor({offs}, device={device!r}, dtype=torch.int32),
                  swizzle_a=SwizzleType.SWIZZLE_MN_K4, swizzle_b=SwizzleType.SWIZZLE_MN_K4,
                  output_dtype={out_dtype})
torch.cuda.synchronize()
""")
        self.assertIn(b"expected output tensor dynamic dimension byte size", stderr)

    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUBLASLT_MNK4, cublaslt_mnk4_skip_msg)
    @parametrize("recipe", [ScalingType.BlockWise1x32, ScalingType.BlockWise1x128])
    @parametrize("op,side", [("2d/2d", "a"), ("2d/2d", "b"), ("2d/3d", "a"), ("3d/2d", "b")])
    def test_scaled_grouped_gemm_cublaslt_mnk4_scale_rank(self, device, recipe, op, side):
        a, b_t, sa, sb, offs, _ = self.scaled_grouped_gemm_cublaslt_mnk4_helper(op, recipe, device)
        if side == "a":
            sa = sa.reshape(-1, 2)
        else:
            sb = sb.reshape(-1, 2)
        with self.assertRaisesRegex(ValueError, f"scale_{side}.*must be a 1D tensor"):
            scaled_grouped_mm(
                a, b_t.transpose(-2, -1), sa, recipe, sb, recipe, offs=offs,
                swizzle_a=SwizzleType.SWIZZLE_MN_K4, swizzle_b=SwizzleType.SWIZZLE_MN_K4,
            )

    @skipIfRocm
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_CUBLASLT_MNK4,
        cublaslt_mnk4_skip_msg,
    )
    @parametrize("recipe", [ScalingType.BlockWise1x32, ScalingType.BlockWise1x128])
    @parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_scaled_grouped_gemm_cublaslt_mnk4_jagged_scale_offsets(self, recipe, out_dtype, device):
        m = n = 16
        group_k = [128, 384, 640]
        offs = torch.tensor(group_k, device=device, dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        block_size = 32 if recipe == ScalingType.BlockWise1x32 else 128
        a_groups, b_groups, scales_a, scales_b, expected_groups = [], [], [], [], []
        for group, k in enumerate(group_k):
            rows = torch.arange(m, device=device).unsqueeze(1)
            kb = torch.arange(ceil_div(k, block_size), device=device).unsqueeze(0)
            sa = torch.exp2(((rows + kb) % 3 + kb // 4 + group - 4).float())
            sb = torch.exp2(((2 * rows + kb + 1) % 3 + kb // 4 + group - 4).float())
            values = torch.exp2(-(torch.arange(k, device=device) // block_size % 5).float())
            a = values.expand(m, k).to(torch.float8_e4m3fn).contiguous()
            b = torch.ones((n, k), device=device, dtype=torch.float8_e4m3fn)
            a_groups.append(a)
            b_groups.append(b)
            scales_a.append(to_mnk4(sa))
            scales_b.append(to_mnk4(sb))
            a_hp = a.float() * sa.repeat_interleave(block_size, dim=1)
            b_hp = b.float() * sb.repeat_interleave(block_size, dim=1)
            expected_groups.append((a_hp @ b_hp.t()).to(out_dtype))
        A, B_T = torch.cat(a_groups, dim=1), torch.cat(b_groups, dim=1)
        scale_a, scale_b = torch.cat(scales_a), torch.cat(scales_b)
        C = scaled_grouped_mm_wrap(
            A,
            B_T.transpose(-2, -1),
            scale_a,
            scale_b,
            recipe,
            recipe,
            offs=offs,
            swizzle_a=SwizzleType.SWIZZLE_MN_K4,
            swizzle_b=SwizzleType.SWIZZLE_MN_K4,
            out_dtype=out_dtype,
        )
        expected = torch.stack(expected_groups)
        self.assertEqual(C, expected)

    @skipIfRocm
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_CUBLASLT_MNK4,
        cublaslt_mnk4_skip_msg,
    )
    @parametrize("recipe,block_size", [
        (ScalingType.BlockWise1x32, 32),
        (ScalingType.BlockWise1x128, 128),
    ])
    @parametrize("shape,a_dtype,b_dtype,partial_k,out_dtype", [
        ((16, 32, 4), a_dtype, b_dtype, False, out_dtype)
        for a_dtype, b_dtype in (
            (torch.float8_e4m3fn, torch.float8_e4m3fn),
            (torch.float8_e4m3fn, torch.float8_e5m2),
            (torch.float8_e5m2, torch.float8_e4m3fn),
        )
        for out_dtype in (torch.bfloat16, torch.float16, torch.float32)
    ] + [
        (shape, torch.float8_e4m3fn, torch.float8_e4m3fn, partial_k, torch.bfloat16)
        for shape, partial_k in (
            ((128, 128, 5), False), ((17, 16, 7), False),
            ((16, 32, 4), True), ((128, 128, 5), True), ((17, 16, 7), True),
        )
    ])
    def test_scaled_mm_cublaslt_mnk4(self, recipe, block_size, shape, a_dtype, b_dtype, partial_k, out_dtype, device):
        m, n, k_blocks = shape
        k = block_size * k_blocks - (16 if partial_k else 0)
        kb = torch.arange(k_blocks, device=device)
        k_scales = torch.exp2((kb % 4 + kb // 4 - 3).float())
        values = k_scales.reciprocal().square()
        a = values.repeat_interleave(block_size)[:k].expand(m, -1).contiguous().to(a_dtype)
        b = torch.ones((n, k), device=device, dtype=b_dtype).t()
        row_scales = 2.0 ** (torch.arange(m, device=device) % 3)
        col_scales = 2.0 ** ((2 * torch.arange(n, device=device) + 1) % 3)
        scale_a = to_mnk4(row_scales[:, None] * k_scales)
        scale_b = to_mnk4(col_scales[:, None] * k_scales)
        args = (a, b, scale_a, recipe, scale_b, recipe)
        kwargs = dict(swizzle_a=SwizzleType.SWIZZLE_MN_K4, swizzle_b=SwizzleType.SWIZZLE_MN_K4,
                      output_dtype=out_dtype)
        expected = (k * row_scales[:, None] * col_scales).to(out_dtype)
        # Row-major output exercises cuBLAS operand and scale-pointer swapping.
        for fast_accum in (False, True):
            self.assertEqual(scaled_mm(*args, **kwargs, use_fast_accum=fast_accum), expected)

        bias = torch.arange(n, device=device, dtype=out_dtype)
        if out_dtype == torch.float32:
            with self.assertRaisesRegex(ValueError, "Bias is not supported when out_dtype is set to Float32"):
                scaled_mm(*args, **kwargs, bias=bias)
        else:
            self.assertEqual(scaled_mm(*args, **kwargs, bias=bias), expected + bias)

        kwargs.pop("output_dtype")
        input = torch.full_like(expected, 8)
        expected_addmm = expected * 2 + 32
        self.assertEqual(scaled_addmm(input, *args, alpha=2, beta=4, **kwargs), expected_addmm)
        self.assert_scaled_addmm_inplace(input.clone(), expected_addmm, args, alpha=2, beta=4, **kwargs)

    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUBLASLT_MNK4, cublaslt_mnk4_skip_msg)
    @parametrize("recipe", [ScalingType.BlockWise1x32, ScalingType.BlockWise1x128])
    @parametrize("grouped", [False, True])
    def test_scaled_mm_cublaslt_mnk4_compiled(self, recipe, grouped, device):
        if grouped:
            a, b_t, scale_a, scale_b, offs, expected = self.scaled_grouped_gemm_cublaslt_mnk4_helper(
                "2d/3d", recipe, device
            )
            op = scaled_grouped_mm
            kwargs = {"offs": offs}
        else:
            block_size = 32 if recipe == ScalingType.BlockWise1x32 else 128
            k = block_size * 5
            kb = torch.arange(5, device=device)
            k_scales = torch.exp2((kb % 4 + kb // 4 - 3).float())
            values = k_scales.reciprocal().square()
            a = values.repeat_interleave(block_size).expand(16, -1).contiguous().to(torch.float8_e4m3fn)
            b_t = torch.ones((32, k), device=device, dtype=torch.float8_e4m3fn)
            row_scales = 2.0 ** (torch.arange(16, device=device) % 3)
            col_scales = 2.0 ** ((2 * torch.arange(32, device=device) + 1) % 3)
            scale_a = to_mnk4(row_scales[:, None] * k_scales)
            scale_b = to_mnk4(col_scales[:, None] * k_scales)
            expected = (k * row_scales[:, None] * col_scales).to(torch.bfloat16)
            op = scaled_mm
            kwargs = {}
        compiled = torch.compile(op, backend="inductor", fullgraph=True)
        result = compiled(
            a, b_t.transpose(-2, -1), scale_a, recipe, scale_b, recipe,
            swizzle_a=SwizzleType.SWIZZLE_MN_K4, swizzle_b=SwizzleType.SWIZZLE_MN_K4, **kwargs,
        )
        self.assertEqual(result, expected)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("recipe,block_size", [(ScalingType.BlockWise1x32, 32), (ScalingType.BlockWise1x128, 128)])
    @parametrize("shortcut", ["alpha_zero", "empty_k"])
    @parametrize("inplace", [False, True])
    def test_scaled_mm_cublaslt_mnk4_addmm_shortcut(self, device, recipe, block_size, shortcut, inplace):
        k = 0 if shortcut == "empty_k" else 128
        a = torch.ones(16, k, device=device, dtype=torch.float8_e4m3fn)
        scale = to_mnk4(torch.ones(16, ceil_div(k, block_size), device=device))
        input = torch.full((16, 16), 8, device=device, dtype=torch.bfloat16)
        args = (a, a.t(), scale, recipe, scale, recipe)
        kwargs = dict(swizzle_a=SwizzleType.SWIZZLE_MN_K4, swizzle_b=SwizzleType.SWIZZLE_MN_K4,
                      alpha=0 if shortcut == "alpha_zero" else 1, beta=4)
        op = scaled_addmm_ if inplace else scaled_addmm
        if PLATFORM_SUPPORTS_CUBLASLT_MNK4:
            self.assertEqual(op(input, *args, **kwargs), torch.full_like(input, 32))
        else:
            message = "is not implemented for ROCm" if torch.version.hip else "packed MNxK4 scaling"
            with self.assertRaisesRegex(NotImplementedError, message):
                op(input, *args, **kwargs)

    @unittest.skipIf(PLATFORM_SUPPORTS_CUBLASLT_MNK4, "requires an unsupported MNxK4 platform")
    @parametrize("recipe,block_size", [(ScalingType.BlockWise1x32, 32), (ScalingType.BlockWise1x128, 128)])
    @parametrize("grouped", [False, True])
    def test_scaled_mm_cublaslt_mnk4_unsupported(self, device, recipe, block_size, grouped):
        if not grouped and not PLATFORM_SUPPORTS_FP8:
            self.skipTest(f8_msg)
        a = torch.ones(16, 128, device=device, dtype=torch.float8_e4m3fn)
        scale = to_mnk4(torch.ones(16, ceil_div(128, block_size), device=device))
        if grouped:
            a, scale = a.unsqueeze(0), scale.unsqueeze(0)
        op = scaled_grouped_mm if grouped else scaled_mm
        message = "packed MNxK4 scaling"
        if grouped and (torch.version.hip or _get_torch_cuda_version() < (13, 4)):
            message = "cuBLASLt scaled grouped GEMM requires CUDA >= 13.4 and a non-ROCm build"
        if not grouped and torch.version.hip:
            message = "packed MNxK4 scaling is not supported on ROCm"
        with self.assertRaisesRegex(NotImplementedError, message):
            op(a, a.transpose(-2, -1), scale, recipe, scale, recipe,
               swizzle_a=SwizzleType.SWIZZLE_MN_K4, swizzle_b=SwizzleType.SWIZZLE_MN_K4)

    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUBLASLT_MNK4, cublaslt_mnk4_skip_msg)
    @parametrize("recipe,block_size", [(ScalingType.BlockWise1x32, 32), (ScalingType.BlockWise1x128, 128)])
    def test_scaled_mm_cublaslt_mnk4_tunableop(self, device, recipe, block_size):
        with tempfile.TemporaryDirectory() as directory:
            stdout, stderr = self.run_process_no_exception(f"""
import torch
from torch.nn.functional import scaled_mm, ScalingType, SwizzleType
from torch.testing._internal.common_quantized import to_blocked, to_mnk4
from torch.testing._internal.common_utils import TestCase

case = TestCase()
tunable = torch.cuda.tunable
tunable._clear_all()
tunable.set_filename({(directory + '/results.csv')!r})
tunable.set_max_tuning_duration(1)
tunable.set_max_tuning_iterations(1)
tunable.set_rotating_buffer_size(0)
tunable.tuning_enable(True)
tunable.enable(True)
k = {block_size} * 5
kb = torch.arange(5, device={device!r})
k_scales = torch.exp2((kb % 4 + kb // 4 - 3).float())
values = k_scales.reciprocal().square()
a = values.repeat_interleave({block_size}).expand(128, -1).contiguous().to(torch.float8_e4m3fn)
b = torch.ones((128, k), device={device!r}, dtype=torch.float8_e4m3fn).t()
row_scales = 2.0 ** (torch.arange(128, device={device!r}) % 3)
col_scales = 2.0 ** ((2 * torch.arange(128, device={device!r}) + 1) % 3)
sa = row_scales[:, None] * k_scales
sb = col_scales[:, None] * k_scales
expected = (k * row_scales[:, None] * col_scales).to(torch.bfloat16)
for swizzle in (SwizzleType.SWIZZLE_32_4_4, SwizzleType.SWIZZLE_MN_K4):
    if swizzle == SwizzleType.SWIZZLE_MN_K4:
        scale_a, scale_b = to_mnk4(sa), to_mnk4(sb)
        recipe = ScalingType({recipe.value})
    else:
        scale_a = to_blocked(sa.repeat_interleave({block_size} // 32, dim=1)).to(torch.float8_e8m0fnu)
        scale_b = to_blocked(sb.repeat_interleave({block_size} // 32, dim=1)).to(torch.float8_e8m0fnu)
        recipe = ScalingType.BlockWise1x32
    result = scaled_mm(a, b, scale_a, recipe, scale_b, recipe, swizzle_a=swizzle, swizzle_b=swizzle)
    case.assertEqual(result, expected)
    keys = {{row[1] for row in tunable.get_results()}}
    if swizzle == SwizzleType.SWIZZLE_32_4_4:
        case.assertEqual(len(keys), 1)
        legacy_key = next(iter(keys))
        case.assertTrue(legacy_key.endswith("_bias_None"))
        case.assertNotIn("_swz_", legacy_key)
    else:
        case.assertEqual(len(keys - {{legacy_key}}), 1)
        case.assertTrue(next(iter(keys - {{legacy_key}})).endswith("_swz_SWIZZLE_MN_K4_SWIZZLE_MN_K4"))
results = tunable.get_results()
case.assertEqual(len(results), 2)
case.assertEqual(len({{row[1] for row in results}}), 2)
print("tunableop_keys_ok")
""")
            self.assertIn(b"tunableop_keys_ok", stdout, stderr.decode())


    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_CUBLASLT_MNK4, cublaslt_mnk4_skip_msg)
    @parametrize("recipe", [ScalingType.BlockWise1x32, ScalingType.BlockWise1x128])
    @parametrize("case", ["output_dtype", "alignment", "layout_a", "layout_b", "layout_ab"])
    def test_scaled_mm_cublaslt_mnk4_kernel_validation(self, recipe, case, device):
        a = torch.ones((16, 512), device=device, dtype=torch.float8_e4m3fn)
        b = torch.ones_like(a).t()
        elems = 256 if recipe == ScalingType.BlockWise1x32 else 64
        scale_a = torch.ones(elems, device=device).to(torch.float8_e8m0fnu)
        scale_b = scale_a.clone()
        output_dtype = torch.bfloat16
        if case == "output_dtype":
            output_dtype = torch.float8_e4m3fn
            message = "packed MNxK4 output dtype must be"
        elif case == "alignment":
            scale_a = torch.empty(elems + 1, device=device, dtype=scale_a.dtype)[1:]
            message = "16-byte aligned"
        else:
            if case in ("layout_a", "layout_ab"):
                a = a.t().contiguous().t()
            if case in ("layout_b", "layout_ab"):
                b = b.contiguous()
            message = "packed MNxK4 scaling requires row-major"
        with self.assertRaisesRegex(ValueError, message):
            scaled_mm(a, b, scale_a, recipe, scale_b, recipe,
                      swizzle_a=SwizzleType.SWIZZLE_MN_K4, swizzle_b=SwizzleType.SWIZZLE_MN_K4,
                      output_dtype=output_dtype)

    @skipIfRocm
    @parametrize("recipe", [ScalingType.BlockWise1x32, ScalingType.BlockWise1x128])
    @parametrize("case", ["dtype", "float_scale", "numel", "noncontiguous", "alignment", "missing_swizzle", "mismatched_swizzle", "recipe"])
    def test_scaled_grouped_gemm_cublaslt_mnk4_errors(self, recipe, case, device):
        if case in ("numel", "noncontiguous", "alignment") and not PLATFORM_SUPPORTS_CUBLASLT_MNK4:
            self.skipTest(cublaslt_mnk4_skip_msg)
        a = torch.ones((2, 16, 512), device=device, dtype=torch.float8_e4m3fn)
        b = torch.ones_like(a).transpose(-2, -1)
        elems = 256 if recipe == ScalingType.BlockWise1x32 else 64
        scale_a = torch.ones((2, elems), device=device).to(torch.float8_e8m0fnu)
        scale_b = scale_a.clone()
        swizzle_a = swizzle_b = SwizzleType.SWIZZLE_MN_K4
        recipe_b = recipe
        if case == "dtype":
            scale_a = scale_a.view(torch.int32)
            message = "Invalid scaling configuration for grouped GEMM"
        elif case == "float_scale":
            scale_a = scale_a.float()
            scale_b = scale_b.float()
            message = "Invalid scaling configuration for grouped GEMM"
        elif case == "numel":
            scale_a = scale_a[:, :-16].contiguous()
            message = "must have shape"
        elif case == "noncontiguous":
            scale_a = torch.empty((2, elems * 2), device=device, dtype=scale_a.dtype)[:, ::2]
            message = "blockwise scale must be a contiguous"
        elif case == "alignment":
            scale_a = torch.empty(2 * elems + 1, device=device, dtype=scale_a.dtype)[1:].view(2, elems)
            message = "16-byte aligned"
        elif case == "missing_swizzle":
            swizzle_b = []
            message = "packed MNxK4 requires"
        elif case == "mismatched_swizzle":
            swizzle_b = SwizzleType.SWIZZLE_32_4_4
            message = "packed MNxK4 requires"
        else:
            recipe_b = ScalingType.TensorWise
            message = "packed MNxK4 requires"
        with self.assertRaisesRegex(ValueError, message):
            scaled_grouped_mm(a, b, scale_a, recipe, scale_b, recipe_b,
                              swizzle_a=swizzle_a, swizzle_b=swizzle_b)

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_CUBLASLT_FP8_GROUPED_GEMM,
        cublaslt_grouped_mm_skip_msg
    )
    @parametrize("case", ["unsupported_input_dtype", "too_many_groups"])
    def test_scaled_grouped_gemm_cublaslt_backend_errors(self, case, device):
        m, n, k = 16, 16, 64
        offs = torch.tensor([0, 16, 32, 32, k], device=device, dtype=torch.int32)
        scale_a = torch.rand(1, device=device, dtype=torch.float32)
        scale_b = torch.rand(1, device=device, dtype=torch.float32)
        a = torch.randn(m, k, device=device).to(e4m3_type)
        b = torch.randn(n, k, device=device).to(e4m3_type)
        out_dtype = torch.bfloat16
        if case == "unsupported_input_dtype":
            a, b = a.to(torch.float8_e5m2), b.to(torch.float8_e5m2)
            message = "with at least one float8_e4m3fn input"
        else:
            offs = torch.full((1025,), k, device=device, dtype=torch.int32)
            message = r"batchCount must be in \[1, 1024\]"
        with self.assertRaisesRegex(ValueError, message):
            scaled_grouped_mm(
                a, b.t(), scale_a, ScalingType.TensorWise, scale_b, ScalingType.TensorWise,
                offs=offs, output_dtype=out_dtype,
            )

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_CUBLASLT_FP8_GROUPED_GEMM,
        cublaslt_grouped_mm_skip_msg,
    )
    @parametrize("case", ["wrong_length", "wrong_dim", "strided"])
    def test_scaled_grouped_gemm_cublaslt_tensorwise_scale_error(self, device, case):
        A, B_T, scale_a, scale_b, offs, _, _, _ = (
            self.scaled_grouped_gemm_cublaslt_helper(
                "2d/2d", e4m3_type, e4m3_type, "groupwise", device
            )
        )
        if case == "wrong_length":
            scale_a = scale_a[:-1]
        elif case == "wrong_dim":
            scale_a = scale_a.unsqueeze(0)
        else:
            scale_a = scale_a.repeat_interleave(2)[::2]
        message = "scale_a tensorwise scale must be"
        with self.assertRaisesRegex(ValueError, message):
            scaled_grouped_mm_wrap(
                A, B_T.transpose(-2, -1), scale_a, scale_b,
                ScalingType.TensorWise, ScalingType.TensorWise, offs=offs,
            )

    @parametrize("recipe", [ScalingType.BlockWise1x32, ScalingType.BlockWise1x128])
    @parametrize("out_dtype", [torch.float16, torch.float32])
    def test_mnk4_output_dtype(self, recipe, out_dtype, device):
        if not PLATFORM_SUPPORTS_CUBLASLT_MNK4:
            self.skipTest(cublaslt_mnk4_skip_msg)
        a = torch.ones(2, 16, 128, device=device, dtype=torch.float8_e4m3fn)
        scale = torch.ones(2, 64, device=device, dtype=torch.float8_e8m0fnu)
        result = scaled_grouped_mm(
            a, a.transpose(-2, -1), scale, recipe, scale, recipe,
            swizzle_a=SwizzleType.SWIZZLE_MN_K4, swizzle_b=SwizzleType.SWIZZLE_MN_K4,
            output_dtype=out_dtype,
        )
        self.assertEqual(result.shape, (2, 16, 16))
        self.assertEqual(result.dtype, out_dtype)
        self.assertEqual(result, torch.full_like(result, 128))

    @parametrize("case", ["block_block", "tensor_row", "mixed_block", "one_swizzle", "extra_swizzle",
                          "e5m2_mnk4", "fp4_mnk4"])
    @parametrize("out_dtype", [torch.float16, torch.float32])
    def test_scaled_grouped_mm_invalid_recipe(self, case, out_dtype, device):
        a = torch.empty(2, 16, 128, device=device, dtype=torch.float8_e4m3fn)
        scale = torch.empty(2, 64, device=device, dtype=torch.float8_e8m0fnu)
        recipe_a = recipe_b = ScalingType.BlockWise1x32
        swizzle_a = swizzle_b = SwizzleType.SWIZZLE_MN_K4
        message = "packed MNxK4 requires"
        if case == "block_block":
            recipe_a = recipe_b = ScalingType.BlockWise128x128
            swizzle_a = swizzle_b = None
            message = "Grouped scaling configuration requires BFloat16 output"
        elif case == "tensor_row":
            recipe_a, recipe_b = ScalingType.TensorWise, ScalingType.RowWise
            swizzle_a = swizzle_b = None
            message = "Grouped scaling configuration requires BFloat16 output"
        elif case == "mixed_block":
            recipe_b = ScalingType.BlockWise1x128
            swizzle_a = swizzle_b = None
            message = "Grouped scaling configuration requires BFloat16 output"
        elif case == "one_swizzle":
            swizzle_b = None
        elif case == "extra_swizzle":
            swizzle_b = [SwizzleType.NO_SWIZZLE, SwizzleType.SWIZZLE_MN_K4]
        elif case == "e5m2_mnk4":
            a = a.to(torch.float8_e5m2)
        elif case == "fp4_mnk4":
            a = torch.empty(2, 16, 64, device=device, dtype=torch.float4_e2m1fn_x2)
        with self.assertRaisesRegex(ValueError, message):
            scaled_grouped_mm(
                a, a.transpose(-2, -1), scale, recipe_a, scale, recipe_b,
                swizzle_a=swizzle_a, swizzle_b=swizzle_b, output_dtype=out_dtype,
            )

    @skipIfRocm
    @unittest.skipIf(not IS_SM90, "cuBLASLt accumulation requires SM90")
    @unittest.skipIf(
        _get_torch_cuda_version() < (12, 9),
        "cuBLASLt accumulation requires CUDA 12.9+",
    )
    @parametrize("output_dtype", [torch.bfloat16, torch.float16, torch.float32])
    @parametrize(
        "recipe_a,recipe_b",
        [
            (ScalingType.RowWise, ScalingType.RowWise),
            (ScalingType.BlockWise1x128, ScalingType.BlockWise1x128),
            (ScalingType.BlockWise128x128, ScalingType.BlockWise1x128),
            (ScalingType.BlockWise1x128, ScalingType.BlockWise128x128),
        ],
    )
    def test_scaled_addmm_cublas_recipes(
        self, device, output_dtype, recipe_a, recipe_b
    ):
        is_rowwise = recipe_a == ScalingType.RowWise
        m = n = k = 32 if is_rowwise else 256
        alpha, beta = 1.25, -0.5
        input = torch.randn(m, n, device=device, dtype=output_dtype)
        mat1 = torch.eye(m, k, device=device, dtype=e4m3_type)
        mat2 = torch.eye(n, k, device=device, dtype=e4m3_type).t()
        if is_rowwise:
            scale_a = torch.ones(m, 1, device=device)
            scale_b = torch.ones(1, n, device=device)
        else:
            scale_a = make_cublas_block_scale(recipe_a, m, k, device)
            scale_b = make_cublas_block_scale(recipe_b, n, k, device)

        expected = (beta * input.float() + alpha * mat1.float() @ mat2.float()).to(
            output_dtype
        )
        actual = scaled_addmm(
            input,
            mat1,
            mat2,
            scale_a,
            recipe_a,
            scale_b,
            recipe_b,
            beta=beta,
            alpha=alpha,
        )
        self.assertEqual(actual, expected, atol=5e-2, rtol=5e-2)

    @unittest.skipIf(IS_WINDOWS, "Windows doesn't support row-wise scaling")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @unittest.skipIf(IS_SM89, "sm89 kernel isn't opted into carveout yet")
    def test_honor_sm_carveout(self, device) -> None:
        torch.manual_seed(42)

        x = torch.randn(8192, 2048, device=device, dtype=torch.float32)
        y = torch.randn(8192, 2048, device=device, dtype=torch.float32).t()
        x_scales = tensor_to_scale(x, e4m3_type, dim=1).reciprocal()
        y_scales = tensor_to_scale(y, e4m3_type, dim=0).reciprocal()
        x_fp8 = to_fp8_saturated(x / x_scales, e4m3_type)
        y_fp8 = to_fp8_saturated(y / y_scales, e4m3_type)

        cu_count = torch.cuda.get_device_properties().multi_processor_count

        # Warm up so hipBLASLt's one-time init kernel does not appear in the profile trace below.
        scaled_mm_wrap(x_fp8, y_fp8, scale_a=x_scales, scale_b=y_scales, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()

        with tempfile.NamedTemporaryFile() as f:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
                self.assertIsNone(torch._C._get_sm_carveout_experimental())
                scaled_mm_wrap(x_fp8, y_fp8, scale_a=x_scales, scale_b=y_scales, out_dtype=torch.bfloat16)
                torch._C._set_sm_carveout_experimental(0)
                self.assertEqual(torch._C._get_sm_carveout_experimental(), 0)
                scaled_mm_wrap(x_fp8, y_fp8, scale_a=x_scales, scale_b=y_scales, out_dtype=torch.bfloat16)
                torch._C._set_sm_carveout_experimental(66)
                self.assertEqual(torch._C._get_sm_carveout_experimental(), 66)
                scaled_mm_wrap(x_fp8, y_fp8, scale_a=x_scales, scale_b=y_scales, out_dtype=torch.bfloat16)
                torch._C._set_sm_carveout_experimental(None)
                self.assertIsNone(torch._C._get_sm_carveout_experimental())
                scaled_mm_wrap(x_fp8, y_fp8, scale_a=x_scales, scale_b=y_scales, out_dtype=torch.bfloat16)

            prof.export_chrome_trace(f.name)
            if torch.version.hip:
                with open(f.name) as file:
                    trace = json.load(file)["traceEvents"]
                # Attribute kernels to the four _scaled_mm calls through the External id
                # kineto stamps on both the cpu op and its kernels, instead of assuming the
                # trace holds exactly four kernel events (#164271: a dropped or extra kernel
                # record made the unpack raise). Each call's GEMM is its longest kernel.
                mm_ops = sorted(
                    (evt for evt in trace if evt.get("cat") == "cpu_op" and evt.get("name", "").startswith("aten::_scaled_mm")),
                    key=lambda evt: evt["ts"],
                )
                self.assertEqual(len(mm_ops), 4, f"expected four _scaled_mm ops in the trace, got {len(mm_ops)}")
                gemms = []
                for op in mm_ops:
                    ext_id = op["args"]["External id"]
                    kernels = [evt for evt in trace if evt.get("cat") == "kernel" and evt.get("args", {}).get("External id") == ext_id]
                    self.assertTrue(kernels, f"no kernel recorded for _scaled_mm External id {ext_id}")
                    gemms.append(max(kernels, key=lambda evt: float(evt.get("dur", 0.0))))
                # The ROCm carveout is a CU-masked stream. The carved GEMM runs slower on
                # fewer CUs, but that ordering depends on whatever else is on the GPU
                # (it inverted next to a co-tenant process locally), so the durations
                # are only reported; the assertions check that the carved call ran on a
                # different stream and the others returned to the original one.
                durations = [float(evt.get("dur", 0.0)) for evt in gemms]
                info = f"cu_count={cu_count} durations(us) no_carveout={durations[0]} carveout_0={durations[1]} carveout={durations[2]} no_carveout_again={durations[3]}"
                no_carveout, carveout_0, carveout, no_carveout_again = [int(evt.get("tid", 0)) for evt in gemms]
                self.assertTrue(no_carveout == no_carveout_again, info)
                self.assertTrue(no_carveout == carveout_0, info)
                self.assertTrue(no_carveout != carveout, info)
                self.assertTrue(carveout_0 != carveout, info)
            else:
                with open(f.name) as file:
                    no_carveout, carveout_0, carveout_66, no_carveout_again = [
                        math.prod(evt.get("args", {}).get("grid", []))
                        for evt in json.load(file)["traceEvents"]
                        if evt.get("cat", "") == "kernel"
                    ]

                self.assertEqual(no_carveout, no_carveout_again)
                if SM100OrLater:
                    # expected failure
                    # CUTLASS only supports SM carveout via green contexts on SM100
                    self.assertEqual(no_carveout, carveout_66)
                    self.assertEqual(carveout_66, carveout_0)
                else:
                    # correct behavior
                    self.assertNotEqual(no_carveout, carveout_66)
                    self.assertNotEqual(carveout_66, carveout_0)

    @skipIfRocm
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    def test_scaled_addmm_inplace_tunableop(self, device):
        # The tunable scaled-gemm path only computes the plain product, so an
        # in-place scaled_addmm_ with TunableOp enabled must bypass it and still
        # accumulate beta * input rather than overwriting it with the product.
        torch.manual_seed(42)
        alpha, beta = 1.25, -0.5
        input, mat1, mat2, scale_a, scale_b = make_tensorwise_scaled_addmm_inputs(
            64, 48, 32, device, torch.bfloat16
        )
        args = tensorwise_scaled_mm_args(mat1, mat2, scale_a, scale_b)
        kwargs = {"beta": beta, "alpha": alpha}
        reference = (
            beta * input.float()
            + alpha * ((mat1.float() * scale_a) @ (mat2.float() * scale_b))
        ).to(input.dtype)

        prev_enabled = torch.cuda.tunable.is_enabled()
        prev_tuning = torch.cuda.tunable.tuning_is_enabled()
        torch.cuda.tunable.enable(True)
        # Default selection (no tuning), matching the reviewer's repro.
        torch.cuda.tunable.tuning_enable(False)
        try:
            self.assert_scaled_addmm_inplace(input.clone(), reference, args, **kwargs)
        finally:
            torch.cuda.tunable.tuning_enable(prev_tuning)
            torch.cuda.tunable.enable(prev_enabled)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @skipCUDAIfNotRocm
    @skipIfTorchDynamo("error message checks rely on eager exception types")
    def test_rowwise_tn_only_on_rocm(self, device) -> None:
        M, K, N = 16, 32, 16
        x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
        y = torch.randn(N, K, device=device, dtype=torch.bfloat16)
        x_scale = tensor_to_scale(x, e4m3_type, dim=1).float()
        y_scale = tensor_to_scale(y, e4m3_type, dim=1).float()
        x_fp8 = to_fp8_saturated(x * x_scale, e4m3_type)
        y_fp8 = to_fp8_saturated(y * y_scale, e4m3_type)

        out = scaled_mm_wrap(
            x_fp8,
            y_fp8.t(),
            scale_a=x_scale.reciprocal(),
            scale_b=y_scale.t().reciprocal(),
            scale_recipe_a=ScalingType.RowWise,
            scale_recipe_b=ScalingType.RowWise,
            out_dtype=torch.bfloat16,
        )
        out_emulated = mm_float8_emulated(x_fp8, x_scale, y_fp8.t(), y_scale.t(), torch.bfloat16)
        self.assertEqual(out, out_emulated, atol=7e-2, rtol=7e-2)

        # Same operands without the transpose on B: hipBLASLt has no non-TN rowwise solution.
        with self.assertRaisesRegex(RuntimeError, "hipBLASLt for non-tensorwise scaling"):
            scaled_mm_wrap(
                x_fp8,
                y_fp8.t().contiguous(),
                scale_a=x_scale.reciprocal(),
                scale_b=y_scale.t().reciprocal(),
                scale_recipe_a=ScalingType.RowWise,
                scale_recipe_b=ScalingType.RowWise,
                out_dtype=torch.bfloat16,
            )

    @unittest.skipIf(not PLATFORM_SUPPORTS_MX_GEMM, mx_skip_msg)
    @skipCUDAIfNotRocm
    @skipIfTorchDynamo("error message checks rely on eager exception types")
    def test_mxfp8_tn_only_on_rocm(self, device) -> None:
        M, K, N = 128, 128, 128
        x = torch.randn(M, K, device=device).to(e4m3_type)
        y = torch.randn(N, K, device=device).to(e4m3_type)
        # Unit scales keep the reference exact: the only quantization is the fp8 cast above.
        x_scale = torch.full((M, K // 32), 1., dtype=torch.float8_e8m0fnu, device=device)
        y_scale = torch.full((N, K // 32), 1., dtype=torch.float8_e8m0fnu, device=device)

        # K=128 makes the gfx1250 order a no-op, so these linear scales are
        # already a valid SWIZZLE_128 buffer. gfx1250 rejects NO_SWIZZLE.
        # gfx950 still accepts it.
        gfx1250_swizzle = {}
        if is_gfx1250_family():
            gfx1250_swizzle = {
                "swizzle_a": SwizzleType.SWIZZLE_128,
                "swizzle_b": SwizzleType.SWIZZLE_128,
            }
        out = scaled_mm_wrap(
            x,
            y.t(),
            scale_a=x_scale,
            scale_b=y_scale,
            scale_recipe_a=ScalingType.BlockWise1x32,
            scale_recipe_b=ScalingType.BlockWise1x32,
            out_dtype=torch.bfloat16,
            **gfx1250_swizzle,
        )
        out_ref = (x.float() @ y.t().float()).to(torch.bfloat16)
        self.assertEqual(out, out_ref, atol=1e-2, rtol=1e-2)

        # Same operands without the transpose on B: hipBLASLt has no non-TN MX solution.
        with self.assertRaisesRegex(RuntimeError, "hipBLASLt for non-tensorwise scaling"):
            scaled_mm_wrap(
                x,
                y.t().contiguous(),
                scale_a=x_scale,
                scale_b=y_scale,
                scale_recipe_a=ScalingType.BlockWise1x32,
                scale_recipe_b=ScalingType.BlockWise1x32,
                out_dtype=torch.bfloat16,
                **gfx1250_swizzle,
            )

    @unittest.skipIf(PLATFORM_SUPPORTS_FP8 or not torch.cuda.is_available(), f8_msg)
    def test_error_message_fp8_pre_sm89(self, device) -> None:
        (k, l, m) = (16, 48, 32)
        x = torch.rand((k, l), device=device).to(e4m3_type)
        y = torch.rand((m, l), device=device).to(e4m3_type).t()
        scale_a = torch.tensor(1.0, device=device)
        scale_b = torch.tensor(1.0, device=device)
        self.assertRaisesRegex(
            RuntimeError,
            r"torch\.\_scaled\_mm is only supported on CUDA devices with compute capability \>\= 9\.0 or 8\.9, or ROCm MI300\+",
            lambda: scaled_mm_wrap(x, y, scale_a, scale_b, out_dtype=torch.float32),
        )

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8 or IS_WINDOWS, f8_msg)
    @parametrize("wrap_v2", [True, False])
    @unittest.skipIf(torch.version.hip, 'hipblaslt rowwise _scaled_mm only supports BFloat16')
    def test_scaled_mm_row_wise_fp32_out_with_bias_errors(self, wrap_v2, device):
        # fp32 output combined with a bias is not supported on the row-wise path.
        if torch.version.hip:
            raise unittest.SkipTest("hipblaslt rowwise _scaled_mm only supports BFloat16")

        M, K, N = 16, 32, 48
        input_dtype = e4m3_type
        x = random_matrix_with_scaled_reduction_dim(M, K, dtype=torch.float32, device=device, reduction_dim=-1)
        y = random_matrix_with_scaled_reduction_dim(N, K, dtype=torch.float32, device=device, reduction_dim=-1).t()
        x_scales = tensor_to_scale(x, input_dtype, dim=1).float()
        y_scales = tensor_to_scale(y, input_dtype, dim=0).float()
        x_fp8 = to_fp8_saturated(x * x_scales, e4m3_type)
        y_fp8 = to_fp8_saturated(y * y_scales, e4m3_type)
        bias = torch.randn((N,), device=device, dtype=torch.bfloat16)

        with self.assertRaisesRegex(
            (ValueError, RuntimeError),
            "Bias is not supported when out_dtype is set to Float32",
        ):
            scaled_mm_wrap(
                x_fp8,
                y_fp8,
                scale_a=x_scales.reciprocal(),
                scale_b=y_scales.reciprocal(),
                out_dtype=torch.float32,
                bias=bias,
                wrap_v2=wrap_v2,
            )

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8 or IS_WINDOWS, f8_msg)
    @unittest.skipIf(IS_SM90, "DeepSeek style (1x128, 128x128) blockwise scaling works on SM90 (Hopper)")
    @unittest.skipIf(
        not torch.version.hip and _get_torch_cuda_version() < (12, 9),
        "cuBLAS blockwise scaling added in CUDA 12.9",
    )
    @runOnRocmArch(MI350_ARCH + NAVI4_ARCH)
    @parametrize("output_dtype", [torch.bfloat16, ])
    @parametrize("lhs_block,rhs_block", [(1, 1), (128, 1), (1, 128)])
    @parametrize("M,N,K", [(256, 256, 256), (256, 256, 512)])
    def test_scaled_mm_deepseek_error_messages(
        self, output_dtype, lhs_block, rhs_block, M, N, K, device
    ):

        torch.manual_seed(42)

        x = torch.randn(M, K, device=device, dtype=output_dtype).pow(3)
        y = torch.randn(N, K, device=device, dtype=output_dtype).pow(3)

        x_fp8, x_scales = tensor_to_scale_block(x, e4m3_type, lhs_block, 128)
        y_fp8, y_scales = tensor_to_scale_block(y, e4m3_type, rhs_block, 128)

        # 1x128 blocks need scales to be outer-dim-major
        if lhs_block == 1:
            x_scales = x_scales.t().contiguous().t()
            lhs_recipe = ScalingType.BlockWise1x128
        else:
            lhs_recipe = ScalingType.BlockWise128x128

        if rhs_block == 1:
            y_scales = y_scales.t().contiguous().t()
            rhs_recipe = ScalingType.BlockWise1x128
        else:
            rhs_recipe = ScalingType.BlockWise128x128

        # Verify that actual F8 mm raises expected error
        if torch.version.hip:
            # ROCm does not yet support DeepSeek-style blockwise scaling
            expected_error = NotImplementedError
            expected_pattern = "1x128 and 128x128 scaling not available with ROCm"
        else:
            # CUDA non-SM90 should raise NotImplementedError
            expected_error = NotImplementedError
            expected_pattern = ".*DeepSeek.*scaling.*only supported in CUDA for SM90.*"
        with self.assertRaisesRegex(
            expected_error,
            expected_pattern
        ):
            scaled_mm_wrap(
                x_fp8,
                y_fp8.t(),
                scale_a=x_scales,
                scale_recipe_a=lhs_recipe,
                scale_b=y_scales.t(),
                scale_recipe_b=rhs_recipe,
                out_dtype=output_dtype,
            )

    @unittest.skipIf(not PLATFORM_SUPPORTS_MX_GEMM or IS_WINDOWS, mx_skip_msg)
    def test_passed_swizzle_arrays(self, device) -> None:
        # Ensure that incorrectly-sized swizzle arrays are caught
        M, N, K = 128, 128, 128

        # MXFP8: swizzle=[SWIZZLE_32_4_4]
        x = torch.randn(M, K, device=device).to(torch.float8_e4m3fn)
        w = torch.randn(N, K, device=device).to(torch.float8_e4m3fn)

        x_scale = torch.full((M, K // 32), 1., dtype=torch.float8_e8m0fnu, device=device)
        w_scale = torch.full((N, K // 32), 1., dtype=torch.float8_e8m0fnu, device=device)

        # No swizzle passed - must fail on swizzle_a
        with self.assertRaisesRegex(
            ValueError,
            "swizzle_a and swizzle_b must each have 1 value"
            if torch.version.hip
            else "swizzle_a must have 1 value, got 0",
        ):
            _ = torch.nn.functional.scaled_mm(
                x,
                w.t(),
                x_scale,
                ScalingType.BlockWise1x32,
                w_scale,
                ScalingType.BlockWise1x32,
            )

        # swizzle_a passed, not b, must fail on swizzle_b
        with self.assertRaisesRegex(
            ValueError,
            "swizzle_a and swizzle_b must each have 1 value"
            if torch.version.hip
            else "swizzle_b must have 1 value, got 0",
        ):
            _ = torch.nn.functional.scaled_mm(
                x,
                w.t(),
                x_scale,
                ScalingType.BlockWise1x32,
                w_scale,
                ScalingType.BlockWise1x32,
                swizzle_a=SwizzleType.SWIZZLE_32_4_4,
            )
        if torch.version.hip:
            with self.assertRaisesRegex(
                ValueError,
                "swizzle_a and swizzle_b must both be NO_SWIZZLE",
            ):
                _ = torch.nn.functional.scaled_mm(
                    x,
                    w.t(),
                    x_scale,
                    ScalingType.BlockWise1x32,
                    w_scale,
                    ScalingType.BlockWise1x32,
                    swizzle_a=SwizzleType.NO_SWIZZLE,
                    swizzle_b=SwizzleType.SWIZZLE_32_4_4,
                )

        # NVFP4 two-level: swizzle=[SWIZZLE_32_4_4, NO_SWIZZLE]
        x = _float32_to_float4_e2m1fn_x2(x.float())
        w = _float32_to_float4_e2m1fn_x2(w.float())

        x_scale = torch.full((M, K // 16), 1., dtype=torch.float8_e4m3fn, device=device)
        w_scale = torch.full((N, K // 16), 1., dtype=torch.float8_e4m3fn, device=device)

        global_scale = torch.full((1, ), 1., dtype=torch.float, device=device)

        rocm_swizzle_count_msg = "swizzle_a/swizzle_b must match the number of scale recipes"

        # No swizzles passed - must fail on swizzle_a
        with self.assertRaisesRegex(
            ValueError,
            rocm_swizzle_count_msg
            if torch.version.hip
            else "swizzle_a must have 2 values, got 0",
        ):
            _ = torch.nn.functional.scaled_mm(
                x,
                w.t(),
                [x_scale, global_scale],
                [ScalingType.BlockWise1x16, ScalingType.TensorWise],
                [w_scale, global_scale],
                [ScalingType.BlockWise1x16, ScalingType.TensorWise],
            )

        # Not enough swizzles passed - must fail on swizzle_a
        with self.assertRaisesRegex(
            ValueError,
            rocm_swizzle_count_msg
            if torch.version.hip
            else "swizzle_a must have 2 values, got 1",
        ):
            _ = torch.nn.functional.scaled_mm(
                x,
                w.t(),
                [x_scale, global_scale],
                [ScalingType.BlockWise1x16, ScalingType.TensorWise],
                [w_scale, global_scale],
                [ScalingType.BlockWise1x16, ScalingType.TensorWise],
                swizzle_a=[SwizzleType.SWIZZLE_32_4_4, ],
            )

        # Not enough swizzles passed to b - must fail on swizzle_b
        with self.assertRaisesRegex(
            ValueError,
            rocm_swizzle_count_msg
            if torch.version.hip
            else "swizzle_b must have 2 values, got 1",
        ):
            _ = torch.nn.functional.scaled_mm(
                x,
                w.t(),
                [x_scale, global_scale],
                [ScalingType.BlockWise1x16, ScalingType.TensorWise],
                [w_scale, global_scale],
                [ScalingType.BlockWise1x16, ScalingType.TensorWise],
                swizzle_a=[SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE],
                swizzle_b=[SwizzleType.SWIZZLE_32_4_4, ],
            )

        # A full swizzle list that is not SWIZZLE_128 is rejected before the
        # size check, on every ROCm arch.
        if torch.version.hip:
            with self.assertRaisesRegex(
                NotImplementedError,
                r"NVFP4 block scaling on ROCm requires gfx1250/gfx1250-strict with ROCm 10\.0 and SWIZZLE_128",
            ):
                _ = torch.nn.functional.scaled_mm(
                    x,
                    w.t(),
                    [x_scale, global_scale],
                    [ScalingType.BlockWise1x16, ScalingType.TensorWise],
                    [w_scale, global_scale],
                    [ScalingType.BlockWise1x16, ScalingType.TensorWise],
                    swizzle_a=[SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE],
                    swizzle_b=[SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE],
                )



    @onlyAccelerator
    @unittest.skipIf(not PLATFORM_SUPPORTS_MX_GEMM, mx_skip_msg)
    @unittest.skipIf(not torch.version.hip, "The MX scale layout is fixed by arch and ROCm version only on ROCm")
    @runOnRocmArch(MI450_ARCH)
    @parametrize("recipe", ["mxfp8", "mxfp4"])
    def test_rocm_gfx1250_mx_swizzle(self, device, recipe) -> None:
        # K=256 so the permutation is not the identity. Constant scales would
        # hide a wrong order.
        M, K, N = 128, 256, 128
        BLOCK_SIZE = 32
        A_ref = torch.randn((M, K), device=device, dtype=torch.bfloat16) * 1000
        B_ref = torch.randn((N, K), device=device, dtype=torch.bfloat16) * 1000
        A_scale = data_to_mx_scale(A_ref, BLOCK_SIZE, recipe)
        B_scale = data_to_mx_scale(B_ref, BLOCK_SIZE, recipe)

        def quantize(ref, scale, rows):
            blocks = scale.reshape(rows * ceil_div(K, BLOCK_SIZE), 1)
            if recipe == "mxfp8":
                q = (ref.reshape(-1, BLOCK_SIZE) / blocks.float()).reshape(rows, K)
                return q.clamp(-F8E4M3_MAX_VAL, F8E4M3_MAX_VAL).to(torch.float8_e4m3fn)
            q = (ref.reshape(-1, BLOCK_SIZE) / blocks.float()).reshape(rows, K)
            return _float32_to_float4_e2m1fn_x2(q.clamp(-FP4_MAX_VAL, FP4_MAX_VAL))

        A, B = quantize(A_ref, A_scale, M), quantize(B_ref, B_scale, N)
        C_ref = A_ref @ B_ref.t()
        sqnr_target = 15.0 if recipe == "mxfp4" else 15.8

        C = scaled_mm(
            A, B.t(),
            to_mx_swizzled_gfx1250(A_scale), ScalingType.BlockWise1x32,
            to_mx_swizzled_gfx1250(B_scale), ScalingType.BlockWise1x32,
            swizzle_a=SwizzleType.SWIZZLE_128, swizzle_b=SwizzleType.SWIZZLE_128,
            output_dtype=torch.bfloat16,
        )
        sqnr = compute_error(C_ref, C).item()
        self.assertGreater(sqnr, sqnr_target, f"SWIZZLE_128 gave sqnr {sqnr}")

        with self.assertRaisesRegex(
            NotImplementedError,
            r"requires SWIZZLE_128 scales\. Pass swizzle_a=swizzle_b=SwizzleType\.SWIZZLE_128",
        ):
            scaled_mm(
                A, B.t(),
                A_scale, ScalingType.BlockWise1x32,
                B_scale, ScalingType.BlockWise1x32,
                swizzle_a=SwizzleType.NO_SWIZZLE, swizzle_b=SwizzleType.NO_SWIZZLE,
                output_dtype=torch.bfloat16,
            )


class TestFP8MatmulMpsOnly(TestCase):

    hw_classification = HardwareClassification.MPS

    @parametrize("recipe", ["mxfp8", "nvfp4"])
    @parametrize("layout", ["dense", "padded", "unaligned"])
    @parametrize("mnk", [(1, 7, 2048), (3, 130, 1024), (4, 64, 512), (8, 100, 256), (64, 96, 2048)],
                 name_fn=lambda mnk: f"{mnk[0]}_{mnk[1]}_{mnk[2]}")
    def test_blockwise_layouts(self, recipe, layout, mnk, device) -> None:
        # MPS picks a decode kernel for M <= 4, MPP or tiles otherwise, and the native
        # Metal 4.1 kernel for dense MXFP8; padded and unaligned operands must take or
        # fall back to a kernel that handles them.
        M, N, K = mnk
        block = 16 if recipe == "nvfp4" else 32
        packed = 2 if recipe == "nvfp4" else 1
        dtype = torch.float4_e2m1fn_x2 if recipe == "nvfp4" else torch.float8_e4m3fn
        scale_dtype = torch.float8_e4m3fn if recipe == "nvfp4" else torch.float8_e8m0fnu
        pad = {"dense": 0, "padded": 32, "unaligned": 0}[layout]
        offset = 1 if layout == "unaligned" else 0

        def operand(rows):
            codes = torch.randint(0, 256, (rows * (K // packed + pad) + offset,), dtype=torch.uint8)
            if recipe == "mxfp8":
                # avoid the NaN codes 0x7f and 0xff
                codes = codes.view(torch.float8_e4m3fn).float().nan_to_num().to(torch.float8_e4m3fn).view(torch.uint8)
            # take the views on the device too: copying a view to MPS makes it dense

            def view(t):
                return t[offset:].view(rows, K // packed + pad)[:, : K // packed].view(dtype)

            return view(codes), view(codes.to(device))

        def scales(rows):
            if recipe == "nvfp4":
                s = (torch.rand(rows, K // block) + 0.25).to(scale_dtype)
            else:
                s = torch.randint(118, 128, (rows, K // block), dtype=torch.uint8).view(scale_dtype)
            return s, s.to(device)

        def dequant(data, s):
            if recipe == "nvfp4":
                u8 = data.view(torch.uint8)
                codes = torch.stack([u8 & 0xF, u8 >> 4], -1).flatten(-2)
                values = _floatx_unpacked_to_f32(codes, 2, 1).double()
            else:
                values = data.double()
            return (values.unflatten(-1, (-1, block)) * s.double().unsqueeze(-1)).flatten(-2)

        (a, a_dev), (b, b_dev) = operand(M), operand(N)
        (sa, sa_dev), (sb, sb_dev) = scales(M), scales(N)
        recipe_enum = ScalingType.BlockWise1x16 if recipe == "nvfp4" else ScalingType.BlockWise1x32
        out = torch._scaled_mm_v2(
            a_dev, b_dev.t(), [sa_dev], [recipe_enum], [SwizzleType.NO_SWIZZLE],
            [sb_dev], [recipe_enum], [SwizzleType.NO_SWIZZLE], None, torch.float32,
        )
        ref = dequant(a, sa) @ dequant(b, sb).t()
        # float32 accumulation over K: measure the error against the output's magnitude
        err = ((out.cpu().double() - ref).abs() / (ref.abs() + ref.abs().mean())).max().item()
        self.assertLess(err, 1e-5)


instantiate_device_type_tests(TestFP8MatmulDevice, globals(), allow_xpu=True, allow_mps=True)
instantiate_device_type_tests(TestFP8MatmulCudaOnly, globals(), only_for=("cuda",))
instantiate_device_type_tests(TestFP8MatmulMpsOnly, globals(), only_for=("mps",), allow_mps=True)

if __name__ == '__main__':
    TestCase._default_dtype_check_enabled = True
    run_tests()
