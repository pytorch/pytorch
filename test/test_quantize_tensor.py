# Owner(s): ["module: linear algebra"]

import inspect
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.nn.functional import SwizzleType
from torch.testing._internal.common_cuda import (
    PLATFORM_SUPPORTS_MX_GEMM,
    PLATFORM_SUPPORTS_MXFP4_GEMM,
    PLATFORM_SUPPORTS_MXFP8_CAST,
)
from torch.testing._internal.common_device_type import (
    expectedFailureMPS,
    instantiate_device_type_tests,
    skipCUDAIf,
)
from torch.testing._internal.common_quantized import (
    _f32_to_e8m0_rceil,
    _f32_to_floatx_unpacked,
    compute_error,
    FP4_EBITS,
    FP4_MBITS,
    from_blocked,
    from_blocked_format,
    mxfp8_32x32_swizzle_f,
    to_blocked,
    to_mxfp as to_mxfp_reference,
    to_nvfp4,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skipIfNoCuteDSL,
    subtest,
    TEST_CUTEDSL,
    TEST_WITH_ROCM,
    TestCase,
)
from torch.testing._internal.mxfp4_test_utils import (
    assert_mxfp4_semantics,
    make_mxfp4_semantic_cases,
)
from torch.testing._internal.mxfp8_test_utils import (
    assert_mxfp8_semantics,
    make_f32_to_e8m0_rceil_cases,
    make_mxfp8_semantic_cases,
)
from torch.testing._internal.nvfp4_test_utils import (
    assert_nvfp4_semantics,
    make_nvfp4_outer_scale_cases,
    make_nvfp4_semantic_cases,
)


def _quantize_mxfp_reference_inner(
    input: torch.Tensor,
    dim: int,
    is_square_scaling: bool,
    is_scale_swizzled: bool,
    qdata_dtype: torch.dtype = torch.float8_e4m3fn,
):
    if input.ndim != 2 or dim not in (-2, -1, 0, 1):
        raise ValueError("unsupported MXFP reference configuration")
    dim %= 2
    if is_square_scaling and qdata_dtype == torch.float4_e2m1fn_x2:
        raise ValueError("MXFP4 does not support square scaling")
    if is_square_scaling and not is_scale_swizzled:
        raise ValueError("square MXFP8 reference requires swizzled scales")
    swizzle = (
        SwizzleType.SWIZZLE_32_4_4 if is_scale_swizzled else SwizzleType.NO_SWIZZLE
    )
    source = (input if dim == 1 else input.t()).contiguous()
    if is_square_scaling:
        qdata, scales = mxfp8_32x32_swizzle_f(source)
    else:
        mx_format = {torch.float8_e4m3fn: "mxfp8", torch.float4_e2m1fn_x2: "mxfp4"}[
            qdata_dtype
        ]
        scales, qdata = to_mxfp_reference(
            source,
            format=mx_format,
            swizzle_type=swizzle,
        )
    if dim == 0:
        qdata = qdata.t()
        # For packed scales, the singleton axis makes this a metadata-only transpose.
        scales = scales.t()
    return qdata, scales


def _quantize_mxfp_reference_nd(
    input: torch.Tensor,
    dim: tuple[int, int],
    is_square_scaling: bool,
    is_scale_swizzled: bool,
    qdata_dtype: torch.dtype = torch.float8_e4m3fn,
):
    r"""_quantize_mxfp_reference_nd(input, dim, is_square_scaling, is_scale_swizzled, qdata_dtype=torch.float8_e4m3fn) -> tuple[Tensor, Tensor]

    Args:
        input (Tensor): Tensor containing the matrices to quantize.
        dim (tuple[int, int]): Row and quantized axes, in that order.
        is_square_scaling (bool): Compute scales per square block before expansion.
          Requires ``is_scale_swizzled=True``.
        is_scale_swizzled (bool): Return packed, swizzled scales when true.
        qdata_dtype (torch.dtype): ``torch.float8_e4m3fn`` or
          ``torch.float4_e2m1fn_x2``. Square scaling requires ``torch.float8_e4m3fn``.

    Returns:
        tuple[Tensor, Tensor]: MXFP qdata and E8M0 scales. Each matrix is
        stored with its quantized axis contiguous, including for batched dim-M.
        MXFP4 halves that axis because each element packs two values.

    Examples::

        # Shape @ stride; is_square_scaling=False in every example.
        # Compact means is_scale_swizzled=False; swizzled means True.
        # L = 512 * ceil(M / 128) * ceil(K / 128).
        input (M, K), dim=(-2, -1):
            qdata             (M, K) @ (K, 1)
            scales compact    (M, K//32) @ (K//32, 1)
            scales swizzled   (1, L) @ (L, 1)

        input (M, K), dim=(-1, -2):
            qdata             (M, K) @ (1, M)
            scales compact    (M//32, K) @ (1, M//32)
            scales swizzled   (L, 1) @ (1, L)

        input (B, M, K), dim=(-2, -1):
            qdata             (B, M, K) @ (M*K, K, 1)
            scales compact    (B, M, K//32) @ (M*(K//32), K//32, 1)
            scales swizzled   (B, 1, L) @ (L, L, 1)

        input (B, M, K), dim=(-1, -2):
            qdata             (B, M, K) @ (M*K, 1, M)
            scales compact    (B, M//32, K) @ ((M//32)*K, 1, M//32)
            scales swizzled   (B, L, 1) @ (L, 1, L)

        input (B0, M, B1, K, B2), dim=(1, 3):
            qdata             (B0, M, B1, K, B2)
                              @ (B1*B2*M*K, K, B2*M*K, 1, M*K)
            scales compact    (B0, M, B1, K//32, B2)
                              @ (B1*B2*M*(K//32), K//32, B2*M*(K//32), 1,
                                 M*(K//32))
            scales swizzled   (B0, 1, B1, L, B2)
                              @ (B1*B2*L, L, B2*L, 1, L)
    """
    # canonicalize quantization axes to positive
    # for example, if ndim == 3 then dim = (-2, -1) is canonicalized to dim = (1, 2)
    axes = tuple(axis % input.ndim for axis in dim)
    # sort the quantization axes
    matrix_axes = tuple(sorted(axes))
    # calculate batch axes that do not participate in quantization
    batch_axes = tuple(axis for axis in range(input.ndim) if axis not in matrix_axes)
    # canonicalize axis order into (*B, M, K)
    permutation = (*batch_axes, *matrix_axes)
    # find the permutation to go from canonicalized axis order back to original axis order
    inverse = tuple(permutation.index(axis) for axis in range(input.ndim))
    batch_shape = tuple(input.shape[axis] for axis in batch_axes)
    # make the canonicalized order contiguous, to keep the reference simple
    canonical = input.permute(permutation).contiguous()
    matrices = canonical.reshape(-1, *canonical.shape[-2:])
    # the line below selects dim-k vs dim-m in the 2d reference
    matrix_dim = -1 if axes[-1] == matrix_axes[-1] else -2
    # loop over 2d reference for each flattened batch
    outputs = [
        _quantize_mxfp_reference_inner(
            matrix, matrix_dim, is_square_scaling, is_scale_swizzled, qdata_dtype
        )
        for matrix in matrices
    ]
    if batch_shape:
        if matrix_dim == -2:
            qdata = torch.stack([result[0].t() for result in outputs]).transpose(-2, -1)
            scales = torch.stack(
                [result[1].t().view(torch.uint8) for result in outputs]
            ).transpose(-2, -1)
        else:
            qdata = torch.stack([result[0] for result in outputs])
            scales = torch.stack([result[1].view(torch.uint8) for result in outputs])
        if len(batch_shape) > 1:
            qdata = qdata.unflatten(0, batch_shape)
            scales = scales.unflatten(0, batch_shape)
        scales = scales.view(torch.float8_e8m0fnu)
    else:
        qdata, scales = outputs[0]
    # undo the axis order permutation
    return qdata.permute(inverse), scales.permute(inverse)


_MXFP_DTYPE_SQUARE = (
    (torch.float8_e4m3fn, False),
    (torch.float8_e4m3fn, True),
    (torch.float4_e2m1fn_x2, False),
)


_MXFP8_IMPLEMENTATIONS = (
    subtest(_quantize_mxfp_reference_nd, name="reference"),
    subtest(F.quantize_tensor, name="public", decorators=[skipIfNoCuteDSL]),
)
# Match MXFP8: semantic byte cases cover the reference and single API.
# Dual has separate tests; mixing these case rows invalidates its reverse blocks.
_MXFP4_IMPLEMENTATIONS = (
    subtest(_quantize_mxfp_reference_nd, name="reference"),
    subtest(F.quantize_tensor, name="public", decorators=[skipIfNoCuteDSL]),
)
_skip_cuda_if_no_nvfp4_cast = skipCUDAIf(
    not TEST_CUTEDSL or not PLATFORM_SUPPORTS_MXFP8_CAST,
    "NVFP4 cast is not implemented on this CUDA platform",
)
_NVFP4_IMPLEMENTATIONS = (
    subtest(to_nvfp4, name="reference"),
    subtest(F.quantize_tensor, name="public", decorators=[skipIfNoCuteDSL]),
)
_NVFP4_NO_SWIZZLE_IMPLEMENTATIONS = (
    subtest(to_nvfp4, name="reference"),
    subtest(
        F.quantize_tensor, name="public", decorators=[_skip_cuda_if_no_nvfp4_cast]
    ),
)
_NVFP4_CORNER_CASE_IMPLEMENTATIONS = (
    subtest(
        to_nvfp4,
        name="reference",
        # MPS eager float32 arithmetic flushes subnormals to zero in to_nvfp4.
        decorators=[expectedFailureMPS],
    ),
    subtest(
        F.quantize_tensor, name="public", decorators=[_skip_cuda_if_no_nvfp4_cast]
    ),
)
_MXFP_KWARGS = {
    "dim": (-2, -1),
    "scaling_algorithm": F.ScalingAlgorithm.MXFP_E8M0_RU,
    "scaling_type": F.ScalingType.BlockWise1x32,
}
_MXFP8_KWARGS = {**_MXFP_KWARGS, "qdata_dtype": torch.float8_e4m3fn}
_MXFP8_NO_SWIZZLE_KWARGS = {
    **_MXFP8_KWARGS,
    "swizzle_type": SwizzleType.NO_SWIZZLE,
}
_NVFP4_NO_SWIZZLE_KWARGS = {
    "dim": (-2, -1),
    "scaling_type": F.ScalingType.BlockWise1x16,
    "qdata_dtype": torch.float4_e2m1fn_x2,
    "scaling_algorithm": F.ScalingAlgorithm.NVFP4_E4M3_RN,
    "swizzle_type": SwizzleType.NO_SWIZZLE,
}


def _get_scale_shape(qdata_shape, swizzle_type):
    if swizzle_type == SwizzleType.NO_SWIZZLE:
        return (qdata_shape[0], qdata_shape[1] // 32)
    if swizzle_type == SwizzleType.SWIZZLE_32_4_4:
        scale_bytes = (
            ((qdata_shape[0] + 127) // 128) * ((qdata_shape[1] + 127) // 128) * 512
        )
        return (1, scale_bytes)
    raise ValueError(f"unsupported MXFP8 swizzle type: {swizzle_type}")


def _make_nd_quantize_input(layout, device):
    if layout == "2d":
        return torch.randn(64, 128, dtype=torch.bfloat16, device=device), (0, 1)
    if layout == "leading":
        return torch.randn(2, 3, 64, 128, dtype=torch.bfloat16, device=device), (2, 3)
    if layout == "interleaved":
        return torch.randn(2, 64, 3, 128, 4, dtype=torch.bfloat16, device=device), (
            1,
            3,
        )
    if layout == "trailing":
        return torch.randn(2, 64, 128, 3, dtype=torch.bfloat16, device=device), (1, 2)
    if layout == "transposed":
        return torch.randn(2, 128, 64, dtype=torch.bfloat16, device=device).transpose(
            -2, -1
        ), (1, 2)
    if layout == "unaligned":
        return torch.randn(2, 64, 128, 33, dtype=torch.bfloat16, device=device)[
            ..., 1:
        ], (1, 2)
    if layout == "fallback":
        return torch.randn(2, 64, 256, 3, dtype=torch.bfloat16, device=device)[
            :, :, ::2, :
        ], (1, 2)
    raise ValueError(f"unknown quantization test layout: {layout}")


def _get_tensor_and_quant_dims(
    test_case_name: str,
    device: str,
) -> tuple[torch.Tensor, tuple[int, int]]:
    if test_case_name == "leading":
        data_hp = torch.randn(2, 3, 64, 128, dtype=torch.bfloat16, device=device)
        axes = (2, 3)
    elif test_case_name == "leading_reverse":
        data_hp = torch.randn(2, 3, 64, 128, dtype=torch.bfloat16, device=device)
        axes = (3, 2)
    elif test_case_name == "leading_short_tile":
        # Distinct batches expose aliases in the short dim-K tile's compact scale store.
        data_hp = torch.empty((2, 1024, 1152), dtype=torch.bfloat16, device=device)
        data_hp[0].fill_(0.25)
        data_hp[1].fill_(2.5)
        axes = (1, 2)
    elif test_case_name == "trailing":
        data_hp = torch.randn(2, 64, 128, 3, dtype=torch.bfloat16, device=device)
        axes = (1, 2)
    elif test_case_name == "trailing_singleton":
        data_hp = torch.randn(2, 64, 128, 1, dtype=torch.bfloat16, device=device)
        axes = (1, 2)
    elif test_case_name == "trailing_reverse":
        data_hp = torch.randn(2, 64, 128, 3, dtype=torch.bfloat16, device=device)
        axes = (2, 1)
    elif test_case_name == "trailing_short_tile":
        batched = torch.empty((2, 1024, 1152), dtype=torch.bfloat16, device=device)
        batched[0].fill_(0.25)
        batched[1].fill_(2.5)
        data_hp = batched.permute(1, 2, 0).contiguous()
        axes = (0, 1)
    elif test_case_name == "trailing_batch_tile":
        data_hp = torch.randn(2, 64, 128, 32, dtype=torch.bfloat16, device=device)
        axes = (1, 2)
    elif test_case_name == "trailing_batch_partial":
        data_hp = torch.randn(2, 160, 96, 33, dtype=torch.bfloat16, device=device)
        axes = (1, 2)
    elif test_case_name == "interleaved_trailing_batch":
        data_hp = torch.randn(2, 160, 3, 96, 64, dtype=torch.bfloat16, device=device)
        axes = (1, 3)
    elif test_case_name == "interleaved_batch":
        data_hp = torch.randn(2, 64, 4, 128, dtype=torch.bfloat16, device=device)
        axes = (1, 3)
    elif test_case_name == "interleaved_rank3":
        data_hp = torch.randn(64, 4, 128, dtype=torch.bfloat16, device=device)
        axes = (0, 2)
    elif test_case_name == "interleaved_singleton":
        data_hp = torch.randn(64, 1, 128, dtype=torch.bfloat16, device=device)
        axes = (0, 2)
    elif test_case_name == "interleaved_multi_batch":
        data_hp = torch.randn(2, 3, 64, 4, 5, 128, dtype=torch.bfloat16, device=device)
        axes = (2, 5)
    elif test_case_name == "permuted_interleaved_batch":
        data_hp = torch.randn(
            2, 3, 64, 4, 128, dtype=torch.bfloat16, device=device
        ).permute(2, 4, 0, 3, 1)
        axes = (0, 1)
    elif test_case_name == "transposed_interleaved_batch":
        data_hp = torch.randn(
            2, 64, 4, 128, dtype=torch.bfloat16, device=device
        ).permute(0, 3, 2, 1)
        axes = (1, 3)
    elif test_case_name == "permuted_trailing_batch":
        data_hp = torch.randn(
            2, 160, 96, 32, dtype=torch.bfloat16, device=device
        ).permute(0, 3, 1, 2)
        axes = (2, 3)
    elif test_case_name == "sliced_trailing_batch":
        data_hp = torch.randn(2, 64, 256, 32, dtype=torch.bfloat16, device=device)[
            :, :, ::2, :
        ]
        axes = (1, 2)
    elif test_case_name == "interleaved":
        data_hp = torch.randn(2, 64, 3, 128, 4, dtype=torch.bfloat16, device=device)
        axes = (1, 3)
    elif test_case_name == "permuted":
        data_hp = torch.randn(
            2, 3, 64, 128, dtype=torch.bfloat16, device=device
        ).permute(0, 2, 3, 1)
        axes = (1, 2)
    elif test_case_name == "transposed":
        data_hp = torch.randn(
            2, 3, 128, 64, dtype=torch.bfloat16, device=device
        ).permute(0, 3, 2, 1)
        axes = (1, 2)
    else:
        raise ValueError(f"unknown MXFP8 layout: {test_case_name}")
    return data_hp, axes


_MXFP8_SINGLE_LAYOUTS = (
    "leading",
    "leading_short_tile",
    "trailing",
    "trailing_singleton",
    "trailing_short_tile",
    "trailing_batch_tile",
    "trailing_batch_partial",
    "interleaved_trailing_batch",
    "interleaved_batch",
    "interleaved_rank3",
    "interleaved_singleton",
    "interleaved_multi_batch",
    "permuted_interleaved_batch",
    "transposed_interleaved_batch",
    "permuted_trailing_batch",
    "sliced_trailing_batch",
    "interleaved",
    "permuted",
    "transposed",
)

_MXFP8_DUAL_LAYOUTS = (
    "leading",
    "leading_reverse",
    "trailing",
    "trailing_reverse",
    "trailing_batch_tile",
    "interleaved_batch",
    "interleaved_rank3",
    "interleaved_singleton",
    "interleaved_multi_batch",
    "permuted_interleaved_batch",
    "transposed_interleaved_batch",
    "interleaved",
    "permuted",
)


def _assert_bitwise_eq(a: torch.Tensor, b: torch.Tensor) -> None:
    # Repeating uint8 views at each call site is verbose; self.assertEqual
    # on floats misses wrong signs on zero and NaN encodings.
    # TODO: Use this helper for other qdata checks in a future PR.
    torch.testing.assert_close(a.view(torch.uint8), b.view(torch.uint8), rtol=0, atol=0)


def _quantize_nvfp4_reference_nd(input, dim, scale, swizzle_type):
    axes = tuple(axis % input.ndim for axis in dim)
    batch_axes = tuple(axis for axis in range(input.ndim) if axis not in axes)
    permutation = (*batch_axes, *axes)
    batch_shape = tuple(input.shape[axis] for axis in batch_axes)
    matrices = input.permute(permutation).reshape(
        -1, input.shape[axes[0]], input.shape[axes[1]]
    )
    plane_shape = tuple(
        1 if axis in axes else size for axis, size in enumerate(input.shape)
    )
    outer_scales = scale.expand(plane_shape).permute(permutation).reshape(-1)
    outputs = [
        to_nvfp4(matrix, outer_scale, swizzle_type)
        for matrix, outer_scale in zip(matrices, outer_scales)
    ]
    scales = torch.stack([out[0] for out in outputs])
    qdata = torch.stack([out[1] for out in outputs])
    inverse = tuple(permutation.index(axis) for axis in range(input.ndim))

    def restore(value):
        return value.reshape(*batch_shape, *value.shape[-2:]).permute(inverse)

    return restore(qdata), restore(scales)


class TestNVFP4ReferenceNumerics(TestCase):
    hw_classification = HardwareClassification.CUDA

    @parametrize("quantize_fn", _NVFP4_IMPLEMENTATIONS)
    @parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
    def test_nvfp4_swizzle_bytes(self, quantize_fn, dtype, device):
        if quantize_fn is F.quantize_tensor and not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("NVFP4 cast is not implemented on this platform")
        rows, blocks = 160, 6
        row = torch.arange(rows, device=device).unsqueeze(1)
        block = torch.arange(blocks, device=device).unsqueeze(0)
        exponent = (row + block) % 4
        input = (6 * 2.0**exponent).repeat_interleave(16, dim=-1).to(dtype)
        scale = torch.ones((), device=device)
        if quantize_fn is F.quantize_tensor:
            kwargs = {
                **_NVFP4_NO_SWIZZLE_KWARGS,
                "swizzle_type": SwizzleType.SWIZZLE_32_4_4,
            }
            qdata, scales = quantize_fn(input, **kwargs, precalculated_scale=[scale])
        else:
            scales, qdata = quantize_fn(input, scale, SwizzleType.SWIZZLE_32_4_4)
        # Place known scales 1, 2, 4, and 8 using the documented 128x4 tile offsets.
        offset = (
            ((row // 128) * 2 + block // 4) * 512
            + (row % 32) * 16
            + ((row % 128) // 32) * 4
            + block % 4
        )
        expected_scales = torch.zeros((1, 2048), dtype=torch.uint8, device=device)
        expected_scales[0, offset] = (0x38 + 8 * exponent).to(torch.uint8)
        _assert_bitwise_eq(scales, expected_scales)
        _assert_bitwise_eq(
            qdata,
            torch.full((rows, blocks * 8), 0x77, dtype=torch.uint8, device=device),
        )

    @parametrize(
        "case",
        (
            "dtype",
            "width",
            "scalar",
            "swizzle",
            "swizzled_rank",
            "scale_rank",
            "scale_shape",
            "scale_dtype",
            "scale_device",
        ),
    )
    def test_nvfp4_reference_invalid_input(self, case, device):
        input = torch.ones((32, 32), device=device)
        scale = torch.ones((), device=device)
        swizzle = SwizzleType.NO_SWIZZLE
        if case == "dtype":
            input = input.to(torch.int32)
            message = "unsupported NVFP4 input dtype"
        elif case == "width":
            input = input[:, :17]
            message = "last dimension divisible by 16"
        elif case == "scalar":
            input = input[0, 0]
            message = "last dimension divisible by 16"
        elif case == "swizzle":
            swizzle = -1
            message = "unsupported NVFP4 swizzle type"
        elif case == "swizzled_rank":
            input = input.unsqueeze(0)
            swizzle = SwizzleType.SWIZZLE_32_4_4
            message = "requires a 2D input"
        elif case == "scale_rank":
            scale = scale.reshape(1, 1, 1)
            swizzle = SwizzleType.SWIZZLE_32_4_4
            message = "precalculated_scale must broadcast"
        elif case == "scale_shape":
            scale = torch.ones((32, 3), device=device)
            message = "precalculated_scale must broadcast"
        elif case == "scale_dtype":
            scale = scale.to(torch.float64)
            message = "precalculated_scale must have dtype float32"
        elif case == "scale_device":
            scale = scale.cpu()
            message = "precalculated_scale must be on the input device"
        else:
            raise RuntimeError(f"Bad case: {case}")
        with self.assertRaisesRegex(ValueError, message):
            to_nvfp4(input, scale, swizzle)

    @parametrize("input_dtype", (torch.bfloat16, torch.float16, torch.float32))
    @parametrize("dual", (False, True))
    @parametrize(
        "layout",
        (
            subtest("matrix", name="matrix"),
            subtest("large_matrix", name="large_matrix"),
            subtest("leading_batch", name="leading_batch"),
            subtest("interleaved_batch", name="interleaved_batch"),
            subtest("partial_broadcast", name="partial_broadcast"),
            subtest(
                "partial_broadcast_multi_batch", name="partial_broadcast_multi_batch"
            ),
            subtest("strided_scale", name="strided_scale"),
            subtest("transposed", name="transposed"),
            subtest("reversed_axes", name="reversed_axes"),
            subtest("trailing_batch", name="trailing_batch"),
            subtest("broadcast", name="broadcast"),
        ),
    )
    @skipIfNoCuteDSL
    def test_nvfp4_precalculated_scales(self, input_dtype, dual, layout, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("NVFP4 cast is not implemented on this platform")
        if layout == "large_matrix":
            input = torch.randn(2080, 2048, dtype=input_dtype, device=device)
            dim = (0, 1)
        elif layout == "matrix":
            input = torch.randn(160, 192, dtype=input_dtype, device=device)
            dim = (0, 1)
        elif layout == "partial_broadcast_multi_batch":
            input = torch.randn(2, 160, 2, 3, 192, dtype=input_dtype, device=device)
            dim = (1, 4)
        elif layout in ("interleaved_batch", "partial_broadcast", "strided_scale"):
            input = torch.randn(2, 160, 3, 192, dtype=input_dtype, device=device)
            dim = (1, 3)
        elif layout == "trailing_batch":
            input = torch.randn(160, 192, 2, dtype=input_dtype, device=device)
            dim = (0, 1)
        else:
            input = torch.randn(2, 160, 192, dtype=input_dtype, device=device)
            dim = (1, 2)
            if layout == "transposed":
                input = input.transpose(-2, -1)
            if layout == "reversed_axes":
                dim = dim[::-1]
        scale = input.float().abs().amax(dim=dim, keepdim=True) / (6 * 448)
        if layout == "broadcast":
            scale = scale.amax().reshape(1)
        elif layout == "partial_broadcast":
            scale = scale.amax(dim=0, keepdim=True)
        elif layout == "partial_broadcast_multi_batch":
            scale = scale.amax(dim=2, keepdim=True)
        elif layout == "strided_scale":
            scale = scale.repeat_interleave(2, dim=0)[::2]
        separate_scales = dual and layout != "matrix"
        reverse_scale = scale * 2 if separate_scales else scale
        kwargs = {
            **_NVFP4_NO_SWIZZLE_KWARGS,
            "dim": dim,
            "swizzle_type": SwizzleType.SWIZZLE_32_4_4,
        }
        fn = F.quantize_tensor_dual if dual else F.quantize_tensor
        kwargs["precalculated_scale"] = (
            ([scale], [reverse_scale]) if separate_scales else [scale]
        )
        actual = fn(input, **kwargs)
        expected = _quantize_nvfp4_reference_nd(
            input, dim, scale, kwargs["swizzle_type"]
        )
        if dual:
            expected = (
                *expected,
                *_quantize_nvfp4_reference_nd(
                    input, dim[::-1], reverse_scale, kwargs["swizzle_type"]
                ),
            )
            for orientation, levels, pair in (
                (dim, [scale], actual[:2]),
                (dim[::-1], [reverse_scale], actual[2:]),
            ):
                single_kwargs = {
                    **kwargs,
                    "dim": orientation,
                    "precalculated_scale": levels,
                }
                for value, single in zip(
                    pair, F.quantize_tensor(input, **single_kwargs)
                ):
                    _assert_bitwise_eq(value, single)
        for value, reference in zip(actual, expected):
            _assert_bitwise_eq(value, reference)
            self.assertEqual(value.shape, reference.shape)
        self.assertEqual(actual[1].dtype, torch.float8_e4m3fn)
        meta_kwargs = {
            **kwargs,
            "precalculated_scale": ([scale.to("meta")], [reverse_scale.to("meta")])
            if separate_scales
            else [scale.to("meta")],
        }
        for value, meta in zip(actual, fn(input.to("meta"), **meta_kwargs)):
            self.assertEqual(value.shape, meta.shape)
            self.assertEqual(value.stride(), meta.stride())
            self.assertEqual(value.dtype, meta.dtype)

    @skipIfNoCuteDSL
    def test_nvfp4_scaled_mm(self, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST or not PLATFORM_SUPPORTS_MX_GEMM:
            self.skipTest("NVFP4 GEMM is not implemented on this platform")
        a = torch.randn(160, 192, device=device, dtype=torch.bfloat16)
        b = torch.randn(160, 192, device=device, dtype=torch.bfloat16)
        scale_a = a.float().abs().amax().reshape(1) / (6 * 448)
        scale_b = b.float().abs().amax().reshape(1) / (6 * 448)
        kwargs = {
            **_NVFP4_NO_SWIZZLE_KWARGS,
            "swizzle_type": SwizzleType.SWIZZLE_32_4_4,
        }
        qa, sa = F.quantize_tensor(a, **kwargs, precalculated_scale=[scale_a])
        qb, sb = F.quantize_tensor(b, **kwargs, precalculated_scale=[scale_b])
        scale_recipe = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
        swizzle = [SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE]
        mm_kwargs = dict(
            scale_recipe_a=scale_recipe,
            scale_recipe_b=scale_recipe,
            swizzle_a=swizzle,
            swizzle_b=swizzle,
            output_dtype=torch.bfloat16,
        )
        result = F.scaled_mm(
            qa, qb.t(), scale_a=[sa, scale_a], scale_b=[sb.t(), scale_b], **mm_kwargs
        )
        ref_qa, ref_sa = _quantize_nvfp4_reference_nd(
            a, kwargs["dim"], scale_a, kwargs["swizzle_type"]
        )
        ref_qb, ref_sb = _quantize_nvfp4_reference_nd(
            b, kwargs["dim"], scale_b, kwargs["swizzle_type"]
        )
        expected = F.scaled_mm(
            ref_qa,
            ref_qb.t(),
            scale_a=[ref_sa, scale_a],
            scale_b=[ref_sb.t(), scale_b],
            **mm_kwargs,
        )
        self.assertEqual(result, expected)
        self.assertGreater(
            compute_error(a.float() @ b.float().t(), result.float()).item(), 10
        )

    @parametrize("dual", (False, True))
    @skipIfNoCuteDSL
    def test_nvfp4_compile(self, dual, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("NVFP4 cast is not implemented on this platform")
        kwargs = {
            **_NVFP4_NO_SWIZZLE_KWARGS,
            "swizzle_type": SwizzleType.SWIZZLE_32_4_4,
        }

        def quantize(input, scale, reverse_scale):
            return (
                F.quantize_tensor_dual(
                    input, **kwargs, precalculated_scale=([scale], [reverse_scale])
                )
                if dual
                else F.quantize_tensor(input, **kwargs, precalculated_scale=[scale])
            )

        compiled = torch.compile(quantize, fullgraph=True)
        input = torch.randn(2, 160, 192, dtype=torch.bfloat16, device=device)
        scale = input.float().abs().amax(dim=(-2, -1), keepdim=True) / (6 * 448)
        for multiplier in (1, 2):
            for actual, expected in zip(
                compiled(input, scale * multiplier, scale * 3),
                quantize(input, scale * multiplier, scale * 3),
            ):
                _assert_bitwise_eq(actual, expected)

    @parametrize(
        "swizzle_type",
        (SwizzleType.NO_SWIZZLE, SwizzleType.SWIZZLE_32_4_4),
        name_fn=lambda value: value.name,
    )
    @parametrize("dim", ((0, 1), (1, 0)))
    @skipIfNoCuteDSL
    def test_nvfp4_single_layout(self, swizzle_type, dim, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("NVFP4 cast is not implemented on this platform")
        input = torch.randn(160, 192, dtype=torch.bfloat16, device=device)
        scale = input.float().abs().amax().reshape(1) / (6 * 448)
        actual = F.quantize_tensor(
            input,
            **{**_NVFP4_NO_SWIZZLE_KWARGS, "dim": dim, "swizzle_type": swizzle_type},
            precalculated_scale=[scale],
        )
        for value, expected in zip(
            actual, _quantize_nvfp4_reference_nd(input, dim, scale, swizzle_type)
        ):
            _assert_bitwise_eq(value, expected)


class TestNVFP4QuantizeTensor(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("quantize_fn", _NVFP4_CORNER_CASE_IMPLEMENTATIONS)
    @parametrize("dtype", (torch.float32, torch.bfloat16))
    def test_nvfp4_corner_case_bytes(self, quantize_fn, dtype, device):
        cases = make_nvfp4_semantic_cases(dtype, device=device)
        if quantize_fn is F.quantize_tensor:
            # Repeat each 16-value block to satisfy CUDA TMA's 32-column requirement.
            qdata, scales = quantize_fn(
                cases.inputs.repeat(1, 1, 2),
                **_NVFP4_NO_SWIZZLE_KWARGS,
                precalculated_scale=[cases.precalculated_scale],
            )
            qdata, repeated_qdata = qdata.chunk(2, dim=-1)
            scales, repeated_scales = scales.chunk(2, dim=-1)
            _assert_bitwise_eq(qdata, repeated_qdata)
            _assert_bitwise_eq(scales, repeated_scales)
        else:
            scales, qdata = quantize_fn(cases.inputs, cases.precalculated_scale)

        self.assertEqual(qdata.dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(scales.dtype, torch.float8_e4m3fn)
        assert_nvfp4_semantics(qdata, scales, cases)

    @parametrize("quantize_fn", _NVFP4_NO_SWIZZLE_IMPLEMENTATIONS)
    @parametrize("dtype", (torch.float32, torch.bfloat16))
    def test_nvfp4_outer_scale_bytes(self, quantize_fn, dtype, device):
        cases = make_nvfp4_outer_scale_cases(dtype, device=device)
        if quantize_fn is F.quantize_tensor:
            qdata, scales = quantize_fn(
                cases.inputs,
                **_NVFP4_NO_SWIZZLE_KWARGS,
                precalculated_scale=[cases.precalculated_scale],
            )
        else:
            scales, qdata = quantize_fn(cases.inputs, cases.precalculated_scale)

        self.assertEqual(scales.dtype, torch.float8_e4m3fn)
        self.assertEqual(qdata.dtype, torch.float4_e2m1fn_x2)
        assert_nvfp4_semantics(qdata, scales, cases)

    @_skip_cuda_if_no_nvfp4_cast
    def test_nvfp4_zero_plane(self, device):
        input = torch.zeros(3, 64, 96, device=device, dtype=torch.bfloat16)
        scale = torch.tensor([0.0, -0.0, 1.0], device=device).reshape(3, 1, 1)
        qdata, scales = F.quantize_tensor(
            input,
            **{**_NVFP4_NO_SWIZZLE_KWARGS, "dim": (1, 2)},
            precalculated_scale=[scale],
        )
        self.assertEqual(
            qdata.view(torch.uint8), torch.zeros_like(qdata.view(torch.uint8))
        )
        self.assertEqual(scales.float(), torch.zeros_like(scales.float()))

    @parametrize(
        "input_dtype,layout",
        (
            subtest((torch.bfloat16, "matrix"), name="bf16_matrix"),
            subtest((torch.float16, "matrix"), name="fp16_matrix"),
            subtest((torch.float32, "matrix"), name="fp32_matrix"),
            subtest((torch.bfloat16, "large_matrix"), name="bf16_large_matrix"),
            subtest((torch.bfloat16, "leading_batch"), name="bf16_leading_batch"),
            subtest(
                (torch.bfloat16, "interleaved_batch"), name="bf16_interleaved_batch"
            ),
            subtest(
                (torch.float16, "interleaved_batch"), name="fp16_interleaved_batch"
            ),
            subtest(
                (torch.float32, "interleaved_batch"), name="fp32_interleaved_batch"
            ),
            subtest(
                (torch.bfloat16, "partial_broadcast"), name="bf16_partial_broadcast"
            ),
            subtest(
                (torch.bfloat16, "partial_broadcast_multi_batch"),
                name="bf16_partial_broadcast_multi_batch",
            ),
            subtest((torch.bfloat16, "strided_scale"), name="bf16_strided_scale"),
            subtest((torch.bfloat16, "transposed"), name="bf16_transposed"),
            subtest((torch.bfloat16, "reversed_axes"), name="bf16_reversed_axes"),
            subtest((torch.bfloat16, "trailing_batch"), name="bf16_trailing_batch"),
            subtest(
                (torch.bfloat16, "trailing_singleton"), name="bf16_trailing_singleton"
            ),
            subtest(
                (torch.bfloat16, "misaligned_offset"), name="bf16_misaligned_offset"
            ),
            subtest((torch.bfloat16, "broadcast"), name="bf16_broadcast"),
            subtest(
                (torch.bfloat16, "batch_axis_transpose"),
                name="bf16_batch_axis_transpose",
            ),
        ),
    )
    @_skip_cuda_if_no_nvfp4_cast
    def test_nvfp4_no_swizzle_layouts(self, input_dtype, layout, device):
        if layout == "large_matrix":
            input = torch.randn(512, 1024, dtype=input_dtype, device=device)
            dim = (0, 1)
        elif layout == "matrix":
            input = torch.randn(160, 192, dtype=input_dtype, device=device)
            dim = (0, 1)
        elif layout == "partial_broadcast_multi_batch":
            input = torch.randn(2, 64, 2, 3, 96, dtype=input_dtype, device=device)
            dim = (1, 4)
        elif layout in ("interleaved_batch", "partial_broadcast", "strided_scale"):
            input = torch.randn(2, 64, 3, 96, dtype=input_dtype, device=device)
            dim = (1, 3)
        elif layout == "trailing_batch":
            input = torch.randn(64, 96, 2, dtype=input_dtype, device=device)
            dim = (0, 1)
        elif layout == "trailing_singleton":
            input = torch.randn(2, 64, 96, 1, dtype=input_dtype, device=device)
            dim = (1, 2)
        elif layout == "misaligned_offset":
            storage = torch.randn(2 * 32 * 64 + 1, dtype=input_dtype, device=device)
            input = storage[1:].view(2, 32, 64)
            dim = (1, 2)
        elif layout == "batch_axis_transpose":
            input = torch.randn(2, 32, 64, 3, dtype=input_dtype, device=device).transpose(
                0, 3
            )
            dim = (1, 2)
        else:
            input = torch.randn(2, 64, 96, dtype=input_dtype, device=device)
            dim = (1, 2)
            if layout == "transposed":
                input = input.transpose(-2, -1)
            if layout == "reversed_axes":
                dim = dim[::-1]

        scale = input.float().abs().amax(dim=dim, keepdim=True) / (6 * 448)
        if layout == "broadcast":
            scale = scale.amax().reshape(1)
        elif layout == "partial_broadcast":
            scale = scale.amax(dim=0, keepdim=True)
        elif layout == "partial_broadcast_multi_batch":
            scale = scale.amax(dim=2, keepdim=True)
        elif layout == "strided_scale":
            scale = scale.repeat_interleave(2, dim=0)[::2]

        kwargs = {**_NVFP4_NO_SWIZZLE_KWARGS, "dim": dim}
        actual = F.quantize_tensor(input, **kwargs, precalculated_scale=[scale])
        expected = _quantize_nvfp4_reference_nd(
            input.cpu(), dim, scale.cpu(), SwizzleType.NO_SWIZZLE
        )
        for value, reference in zip(actual, expected, strict=True):
            _assert_bitwise_eq(value.cpu(), reference)
            self.assertEqual(value.shape, reference.shape)
        self.assertEqual(actual[0].dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(actual[1].dtype, torch.float8_e4m3fn)

        meta_input = torch.empty_strided(
            input.shape, input.stride(), dtype=input.dtype, device="meta"
        )
        meta_scale = torch.empty_strided(
            scale.shape, scale.stride(), dtype=scale.dtype, device="meta"
        )
        meta = F.quantize_tensor(
            meta_input, **kwargs, precalculated_scale=[meta_scale]
        )
        for value, meta_value in zip(actual, meta, strict=True):
            self.assertEqual(value.shape, meta_value.shape)
            self.assertEqual(value.stride(), meta_value.stride())
            self.assertEqual(value.dtype, meta_value.dtype)

    @parametrize(
        "shape",
        ((0, 32), (32, 0), (0, 0), (2, 0, 64, 128)),
        name_fn=lambda shape: "".join(f"B{size}_" for size in shape[:-2])
        + f"M{shape[-2]}_K{shape[-1]}",
    )
    @_skip_cuda_if_no_nvfp4_cast
    def test_nvfp4_no_swizzle_empty(self, shape, device):
        input = torch.empty(shape, dtype=torch.bfloat16, device=device)
        scale = torch.ones((), dtype=torch.float32, device=device)
        qdata, scales = F.quantize_tensor(
            input, **_NVFP4_NO_SWIZZLE_KWARGS, precalculated_scale=[scale]
        )
        self.assertEqual(tuple(qdata.shape), (*shape[:-1], shape[-1] // 2))
        self.assertEqual(tuple(scales.shape), (*shape[:-1], shape[-1] // 16))
        self.assertEqual(qdata.dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(scales.dtype, torch.float8_e4m3fn)
        self.assertEqual(qdata.device, input.device)
        self.assertEqual(scales.device, input.device)
        self.assertEqual(qdata.numel(), 0)
        self.assertEqual(scales.numel(), 0)
        meta = F.quantize_tensor(
            input.to("meta"),
            **_NVFP4_NO_SWIZZLE_KWARGS,
            precalculated_scale=[scale.to("meta")],
        )
        self.assertEqual(qdata.stride(), meta[0].stride())
        self.assertEqual(scales.stride(), meta[1].stride())

    @_skip_cuda_if_no_nvfp4_cast
    def test_nvfp4_no_swizzle_compile(self, device):
        def quantize(x, scale):
            return F.quantize_tensor(
                x, **_NVFP4_NO_SWIZZLE_KWARGS, precalculated_scale=[scale]
            )

        compiled = torch.compile(quantize, fullgraph=True)
        x = torch.randn(2, 32, 64, dtype=torch.bfloat16, device=device)
        scale = x.float().abs().amax(dim=(-2, -1), keepdim=True) / (6 * 448)
        for actual, expected in zip(
            compiled(x, scale), quantize(x, scale), strict=True
        ):
            _assert_bitwise_eq(actual, expected)
            self.assertEqual(actual.stride(), expected.stride())


class TestMXFPReferenceNumerics(TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_f32_to_e8m0_rceil(self, device):
        # copied from
        # https://github.com/pytorch/ao/blob/3972ed015091f659418dedf12edb980a8ca56b53/test/prototype/mx_formats/test_mx_tensor.py#L113
        values, expected = make_f32_to_e8m0_rceil_cases(device=device)
        self.assertEqual(_f32_to_e8m0_rceil(values), expected.to(device))

    @parametrize("quantize_fn", _MXFP8_IMPLEMENTATIONS)
    @parametrize("input_dtype", (torch.float32, torch.bfloat16))
    def test_mxfp8_corner_case_bytes(self, quantize_fn, input_dtype, device):
        if (
            quantize_fn is not _quantize_mxfp_reference_nd
            and not PLATFORM_SUPPORTS_MXFP8_CAST
        ):
            self.skipTest("MXFP cast is not implemented on this platform")
        # copied from
        # https://github.com/pytorch/ao/blob/3972ed015091f659418dedf12edb980a8ca56b53/test/prototype/mx_formats/test_mx_tensor.py#L264
        cases = make_mxfp8_semantic_cases(input_dtype, device=device)
        if quantize_fn is F.quantize_tensor:
            qdata, scales = quantize_fn(cases.inputs, **_MXFP8_NO_SWIZZLE_KWARGS)
        else:
            qdata, scales = quantize_fn(cases.inputs, (-2, -1), False, False)
        assert_mxfp8_semantics(qdata, scales, cases)

    @parametrize("quantize_fn", _MXFP4_IMPLEMENTATIONS)
    @parametrize("transposed", (False, True))
    @parametrize("dtype", (torch.float32, torch.bfloat16))
    def test_mxfp4_corner_case_bytes(self, quantize_fn, transposed, dtype, device):
        if (
            quantize_fn is not _quantize_mxfp_reference_nd
            and not PLATFORM_SUPPORTS_MXFP8_CAST
        ):
            self.skipTest("MXFP cast is not implemented on this platform")
        cases = make_mxfp4_semantic_cases(dtype, device=device)
        # Pad to 32x32 for TMA shape requirements in both orientations.
        input = torch.ones((32, 32), dtype=dtype, device=device)
        input[: len(cases.names)] = cases.inputs
        source = input.t().contiguous() if transposed else input
        dim = (-1, -2) if transposed else (-2, -1)
        if quantize_fn is _quantize_mxfp_reference_nd:
            qdata, scales = quantize_fn(
                source, dim, False, True, qdata_dtype=torch.float4_e2m1fn_x2
            )
        else:
            qdata, scales = quantize_fn(
                source,
                **{**_MXFP_KWARGS, "dim": dim},
                qdata_dtype=torch.float4_e2m1fn_x2,
                swizzle_type=SwizzleType.SWIZZLE_32_4_4,
            )
        self.assertEqual(qdata.dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(scales.dtype, torch.float8_e8m0fnu)
        if transposed:
            qdata = qdata.t()
        scales = from_blocked(input, scales.flatten(), 32)
        assert_mxfp4_semantics(
            qdata[: len(cases.names)], scales[: len(cases.names)], cases
        )

    @parametrize("qdata_dtype", (torch.float8_e4m3fn, torch.float4_e2m1fn_x2))
    @parametrize(
        "swizzle_type",
        (SwizzleType.NO_SWIZZLE, SwizzleType.SWIZZLE_32_4_4),
        name_fn=lambda swizzle_type: swizzle_type.name,
    )
    @parametrize("input_dtype", (torch.float32, torch.bfloat16, torch.float16))
    @parametrize(
        "shape",
        (
            (1, 32),
            (31, 96),
            (128, 64),
            (128, 128),
            (129, 160),
            (256, 256),
            (1024, 1152),
            (2080, 2048),
            (2048, 4224),
            (1, 32, 128),
            (3, 1, 32),
            (3, 129, 64),
            (3, 160, 160),
            (2, 1024, 2048),
        ),
        # Keep this lambda inline because a shared helper would add indirection.
        name_fn=lambda shape: (f"B{shape[0]}_" if len(shape) == 3 else "")
        + f"M{shape[-2]}_K{shape[-1]}",
    )
    @skipIfNoCuteDSL
    def test_to_mx_dim_k(self, qdata_dtype, swizzle_type, input_dtype, shape, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        if len(shape) == 3 and input_dtype != torch.bfloat16:
            # Run one batched fp32 case to keep the test count down.
            if (input_dtype, shape, swizzle_type) != (
                torch.float32,
                (2, 1024, 2048),
                SwizzleType.SWIZZLE_32_4_4,
            ):
                self.skipTest("3D MXFP uses bf16, plus one fp32 case")
        swizzled = swizzle_type == SwizzleType.SWIZZLE_32_4_4
        data_hp = torch.randn(shape, device=device, dtype=input_dtype)
        qdata_ref, scales_ref = _quantize_mxfp_reference_nd(
            data_hp, (-2, -1), False, swizzled, qdata_dtype=qdata_dtype
        )
        qdata, scales = F.quantize_tensor(
            data_hp,
            **_MXFP_KWARGS,
            qdata_dtype=qdata_dtype,
            swizzle_type=swizzle_type,
        )
        _assert_bitwise_eq(qdata, qdata_ref)
        self.assertEqual(scales.shape, scales_ref.shape)
        self.assertEqual(scales, scales_ref)
        if len(shape) == 3:
            _, M, K = shape
            expected_shape = (
                *shape[:-1],
                K // (2 if qdata_dtype == torch.float4_e2m1fn_x2 else 1),
            )
            self.assertEqual(qdata.shape, expected_shape)
            self.assertEqual(
                qdata.stride(), (M * expected_shape[-1], expected_shape[-1], 1)
            )
        dequantized = from_blocked_format(
            qdata, scales, swizzle_type=swizzle_type
        ).float()
        sqnr = compute_error(data_hp.float(), dequantized)
        self.assertGreater(
            sqnr.item(), 10.0 if qdata_dtype == torch.float4_e2m1fn_x2 else 18.0
        )

    @parametrize("qdata_dtype", (torch.float8_e4m3fn, torch.float4_e2m1fn_x2))
    @parametrize("input_dtype", (torch.float32, torch.bfloat16, torch.float16))
    @parametrize(
        "shape",
        (
            (32, 16),
            (64, 128),
            (160, 144),
            (2048, 2080),
            (1, 32, 128),
            (3, 160, 160),
            (2, 2048, 2080),
        ),
        name_fn=lambda shape: (f"B{shape[0]}_" if len(shape) == 3 else "")
        + f"M{shape[-2]}_K{shape[-1]}",
    )
    @skipIfNoCuteDSL
    def test_to_mx_dim_m(self, qdata_dtype, input_dtype, shape, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        if len(shape) == 3 and input_dtype != torch.bfloat16:
            # Run one batched fp32 case to keep the test count down.
            if input_dtype != torch.float32 or shape != (2, 2048, 2080):
                self.skipTest("3D MXFP uses bf16, plus one fp32 case")
        data_hp = torch.randn(shape, device=device, dtype=input_dtype)
        qdata_ref, scales_ref = _quantize_mxfp_reference_nd(
            data_hp, (-1, -2), False, True, qdata_dtype=qdata_dtype
        )
        qdata, scales = F.quantize_tensor(
            data_hp,
            **{**_MXFP_KWARGS, "dim": (-1, -2)},
            qdata_dtype=qdata_dtype,
            swizzle_type=SwizzleType.SWIZZLE_32_4_4,
        )
        _assert_bitwise_eq(qdata, qdata_ref)
        pack_factor = 2 if qdata_dtype == torch.float4_e2m1fn_x2 else 1
        expected_shape = (*shape[:-2], shape[-2] // pack_factor, shape[-1])
        self.assertEqual(qdata.shape, expected_shape)
        self.assertEqual(qdata.stride(), qdata_ref.stride())
        M, K = expected_shape[-2:]
        self.assertEqual(qdata.stride(), (M * K, 1, M) if len(shape) == 3 else (1, M))
        self.assertEqual(scales.shape, scales_ref.shape)
        self.assertEqual(scales.shape[-1], 1)
        self.assertEqual(scales, scales_ref)
        self.assertEqual(scales.stride(), scales_ref.stride())

    @parametrize("qdata_dtype", (torch.float8_e4m3fn, torch.float4_e2m1fn_x2))
    @parametrize("input_dtype", (torch.bfloat16, torch.float16))
    @parametrize(
        "shape",
        ((32896, 128), (11008, 384)),
        name_fn=lambda shape: f"M{shape[0]}_K{shape[1]}",
    )
    @skipIfNoCuteDSL
    def test_to_mx_rceil_dim_m_large_k_tile_boundary(
        self, qdata_dtype, input_dtype, shape, device
    ):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        data_hp = torch.randn(*shape, device=device, dtype=input_dtype)
        qdata_ref, scales_ref = _quantize_mxfp_reference_nd(
            data_hp, (-1, -2), False, True, qdata_dtype=qdata_dtype
        )
        qdata, scales = F.quantize_tensor(
            data_hp,
            **{**_MXFP_KWARGS, "dim": (-1, -2)},
            qdata_dtype=qdata_dtype,
            swizzle_type=SwizzleType.SWIZZLE_32_4_4,
        )
        self.assertEqual(qdata.view(torch.uint8), qdata_ref.view(torch.uint8))
        self.assertEqual(scales, scales_ref)

    @parametrize("input_dtype", (torch.float32, torch.bfloat16, torch.float16))
    @parametrize(
        "shape",
        (
            (32, 32),
            (64, 128),
            (160, 160),
            (2048, 2080),
            (3, 160, 160),
            (2, 2048, 2080),
        ),
        name_fn=lambda shape: (f"B{shape[0]}_" if len(shape) == 3 else "")
        + f"M{shape[-2]}_K{shape[-1]}",
    )
    @parametrize("qdata_dtype,square", _MXFP_DTYPE_SQUARE)
    @skipIfNoCuteDSL
    def test_to_mx_rceil_dim_km(self, qdata_dtype, input_dtype, shape, square, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        data_hp = torch.randn(shape, device=device, dtype=input_dtype)
        qdata_k_ref, scales_k_ref = _quantize_mxfp_reference_nd(
            data_hp, (-2, -1), square, True, qdata_dtype=qdata_dtype
        )
        qdata_m_ref, scales_m_ref = _quantize_mxfp_reference_nd(
            data_hp, (-1, -2), square, True, qdata_dtype=qdata_dtype
        )
        qdata_k, scales_k, qdata_m, scales_m = F.quantize_tensor_dual(
            data_hp,
            **_MXFP_KWARGS,
            qdata_dtype=qdata_dtype,
            swizzle_type=SwizzleType.SWIZZLE_32_4_4,
            scaling_type_use_square_block_size=square,
        )
        M, K = shape[-2:]
        pack_factor = 2 if qdata_dtype == torch.float4_e2m1fn_x2 else 1
        m_blocks, k_blocks = (M + 127) // 128, (K + 127) // 128
        scale_bytes = m_blocks * k_blocks * 512
        if len(shape) == 3:
            B = shape[0]
            stride_k = (M * K // pack_factor, K // pack_factor, 1)
            stride_m = (M * K // pack_factor, 1, M // pack_factor)
            scale_k_shape = (B, 1, scale_bytes)
            scale_m_shape = (B, scale_bytes, 1)
        else:
            stride_k = (K // pack_factor, 1)
            stride_m = (1, M // pack_factor)
            scale_k_shape = (1, scale_bytes)
            scale_m_shape = (scale_bytes, 1)
        _assert_bitwise_eq(qdata_k, qdata_k_ref)
        _assert_bitwise_eq(qdata_m, qdata_m_ref)
        if square:
            _assert_bitwise_eq(qdata_k, qdata_m)
        self.assertEqual(scales_k, scales_k_ref)
        self.assertEqual(scales_m, scales_m_ref)
        self.assertEqual(qdata_k.shape, (*shape[:-1], K // pack_factor))
        self.assertEqual(qdata_m.shape, (*shape[:-2], M // pack_factor, K))
        self.assertEqual(qdata_k.stride(), stride_k)
        self.assertEqual(qdata_m.stride(), stride_m)
        self.assertEqual(scales_k.shape, scale_k_shape)
        self.assertEqual(scales_m.shape, scale_m_shape)

    @parametrize("input_dtype", (torch.float32, torch.bfloat16, torch.float16))
    @parametrize(
        "shape,transposed",
        (
            ((32, 32), False),
            ((64, 128), False),
            ((160, 160), False),
            ((2048, 4224), False),
            ((3, 160, 160), False),
            ((3, 160, 160), True),
        ),
        name_fn=lambda shape, transposed: (
            (f"B{shape[0]}_" if len(shape) == 3 else "")
            + f"M{shape[-2]}_K{shape[-1]}"
            + ("_transposed" if transposed else "")
        ),
    )
    @skipIfNoCuteDSL
    def test_to_mx_rceil_dim_k_square(self, input_dtype, shape, transposed, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        if len(shape) == 3 and input_dtype != torch.bfloat16:
            self.skipTest("3D MXFP8 coverage uses only bfloat16")
        data_hp = torch.randn(shape, device=device, dtype=input_dtype)
        if transposed:
            data_hp = data_hp.transpose(-2, -1)
        dim = (-1, -2) if transposed else (-2, -1)
        qdata_ref, scales_ref = _quantize_mxfp_reference_nd(data_hp, dim, True, True)
        qdata, scales = F.quantize_tensor(
            data_hp,
            **{**_MXFP8_KWARGS, "dim": dim},
            swizzle_type=SwizzleType.SWIZZLE_32_4_4,
            scaling_type_use_square_block_size=True,
        )
        _assert_bitwise_eq(qdata, qdata_ref)
        self.assertEqual(scales, scales_ref)
        if len(shape) == 3:
            scale_shape = (3, 2 * 2 * 512, 1) if transposed else (3, 1, 2 * 2 * 512)
            self.assertEqual(scales.shape, scale_shape)

    @parametrize("input_dtype", (torch.float32, torch.bfloat16, torch.float16))
    @skipIfNoCuteDSL
    def test_to_mx_rceil_dim_k_square_nan(self, input_dtype, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        data_hp = torch.randn(64, 64, device=device, dtype=input_dtype)
        data_hp[0, 0] = float("nan")
        qdata_ref, scales_ref = mxfp8_32x32_swizzle_f(data_hp)
        qdata, scales = F.quantize_tensor(
            data_hp,
            **_MXFP8_KWARGS,
            swizzle_type=SwizzleType.SWIZZLE_32_4_4,
            scaling_type_use_square_block_size=True,
        )
        self.assertEqual(qdata.view(torch.uint8), qdata_ref.view(torch.uint8))
        self.assertEqual(scales, scales_ref)
        expected_nan = torch.zeros((64, 64), device=device, dtype=torch.bool)
        expected_nan[:32, :32] = True
        self.assertEqual(torch.isnan(qdata), expected_nan)

        scale_bytes = from_blocked(qdata, scales.flatten(), 32).view(torch.uint8)
        expected_nan_scale = torch.zeros((64, 2), device=device, dtype=torch.bool)
        expected_nan_scale[:32, 0] = True
        self.assertEqual(scale_bytes == 255, expected_nan_scale)

    @parametrize("input_dtype", (torch.float32, torch.bfloat16, torch.float16))
    @parametrize(
        "shape",
        ((64, 128), (2, 128, 64)),
        name_fn=lambda shape: (f"B{shape[0]}_" if len(shape) == 3 else "")
        + f"M{shape[-2]}_K{shape[-1]}",
    )
    @parametrize(
        "dim,is_scale_swizzled",
        (
            subtest(((-2, -1), True), name="dim_k_swizzled"),
            subtest(((-1, -2), True), name="dim_m_swizzled"),
            subtest(((-1, -2), False), name="dim_m_compact"),
        ),
    )
    @skipIfNoCuteDSL
    def test_to_mx_rceil_transposed_input(
        self, input_dtype, shape, dim, is_scale_swizzled, device
    ):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        if len(shape) == 3 and input_dtype != torch.bfloat16:
            self.skipTest("3D MXFP8 coverage uses only bfloat16")
        data_hp = torch.randn(shape, dtype=input_dtype, device=device).transpose(-2, -1)
        axis = dim[-1] % 2
        qdata_ref, scales_ref = _quantize_mxfp_reference_nd(
            data_hp, dim, False, is_scale_swizzled
        )
        swizzle_type = (
            SwizzleType.SWIZZLE_32_4_4 if is_scale_swizzled else SwizzleType.NO_SWIZZLE
        )
        qdata, scales = F.quantize_tensor(
            data_hp, **{**_MXFP8_KWARGS, "dim": dim}, swizzle_type=swizzle_type
        )
        self.assertEqual(qdata, qdata_ref)
        self.assertEqual(scales, scales_ref)
        self.assertEqual(qdata.shape, data_hp.shape)
        M, K = data_hp.shape[-2:]
        expected_stride = (K, 1) if axis == 1 else (1, M)
        if len(shape) == 3:
            expected_stride = (M * K, *expected_stride)
        self.assertEqual(qdata.stride(), expected_stride)
        if is_scale_swizzled:
            scale_bytes = ((M + 127) // 128) * ((K + 127) // 128) * 512
            scale_shape = (1, scale_bytes) if axis == 1 else (scale_bytes, 1)
        else:
            scale_shape = (M // 32, K)
        if len(shape) == 3:
            scale_shape = (shape[0], *scale_shape)
        self.assertEqual(scales.shape, scale_shape)
        if len(shape) == 2 and not is_scale_swizzled:
            self.assertEqual(scales.stride(), (1, M // 32))

    @parametrize(
        "shape",
        ((64, 128), (2, 128, 64)),
        name_fn=lambda shape: (f"B{shape[0]}_" if len(shape) == 3 else "")
        + f"M{shape[-2]}_K{shape[-1]}",
    )
    @parametrize("square", (False, True))
    @skipIfNoCuteDSL
    def test_to_mx_rceil_transposed_input_dual(self, shape, square, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        data_hp = torch.randn(shape, dtype=torch.bfloat16, device=device).transpose(
            -2, -1
        )
        qdata_k_ref, scales_k_ref = _quantize_mxfp_reference_nd(
            data_hp, (-2, -1), square, True
        )
        qdata_m_ref, scales_m_ref = _quantize_mxfp_reference_nd(
            data_hp, (-1, -2), square, True
        )
        qdata_k, scales_k, qdata_m, scales_m = F.quantize_tensor_dual(
            data_hp,
            **_MXFP8_KWARGS,
            swizzle_type=SwizzleType.SWIZZLE_32_4_4,
            scaling_type_use_square_block_size=square,
        )
        self.assertEqual(qdata_k, qdata_k_ref)
        self.assertEqual(qdata_m, qdata_m_ref)
        self.assertEqual(scales_k, scales_k_ref)
        self.assertEqual(scales_m, scales_m_ref)
        self.assertEqual(qdata_k.shape, data_hp.shape)
        self.assertEqual(qdata_m.shape, data_hp.shape)
        M, K = data_hp.shape[-2:]
        stride_k = (K, 1)
        stride_m = (1, M)
        if len(shape) == 3:
            stride_k = (M * K, *stride_k)
            stride_m = (M * K, *stride_m)
        self.assertEqual(qdata_k.stride(), stride_k)
        self.assertEqual(qdata_m.stride(), stride_m)
        scale_bytes = ((M + 127) // 128) * ((K + 127) // 128) * 512
        scale_k_shape = (1, scale_bytes)
        scale_m_shape = (scale_bytes, 1)
        if len(shape) == 3:
            scale_k_shape = (shape[0], *scale_k_shape)
            scale_m_shape = (shape[0], *scale_m_shape)
        self.assertEqual(scales_k.shape, scale_k_shape)
        self.assertEqual(scales_m.shape, scale_m_shape)

    @skipIfNoCuteDSL
    def test_to_mx_rceil_transposed_input_square(self, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        data_hp = torch.randn(64, 128, dtype=torch.bfloat16, device=device).t()
        qdata_ref, scales_ref = mxfp8_32x32_swizzle_f(data_hp.t())
        qdata, scales = F.quantize_tensor(
            data_hp,
            **{**_MXFP8_KWARGS, "dim": (-1, -2)},
            swizzle_type=SwizzleType.SWIZZLE_32_4_4,
            scaling_type_use_square_block_size=True,
        )
        self.assertEqual(qdata, qdata_ref.t())
        self.assertEqual(scales, scales_ref.t())
        self.assertEqual(scales.shape, (scales.numel(), 1))
        self.assertEqual(qdata.shape, data_hp.shape)
        self.assertEqual(qdata.stride(), (1, data_hp.shape[0]))

    @parametrize(
        "shape,dim",
        (
            subtest(((64, 128), (1, 0)), name="matrix"),
            subtest(((2, 64, 128, 3), (2, 1)), name="trailing_batch"),
        ),
    )
    @parametrize(
        "is_square_scaling,is_scale_swizzled",
        (
            subtest((False, False), name="compact"),
            subtest((True, True), name="square"),
        ),
    )
    @skipIfNoCuteDSL
    def test_to_mx_rceil_dim_m_recipe_fallback(
        self, shape, dim, is_square_scaling, is_scale_swizzled, device
    ):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        data_hp = torch.randn(shape, dtype=torch.bfloat16, device=device)
        qdata_ref, scales_ref = _quantize_mxfp_reference_nd(
            data_hp, dim, is_square_scaling, is_scale_swizzled
        )
        qdata, scales = F.quantize_tensor(
            data_hp,
            **{**_MXFP8_KWARGS, "dim": dim},
            swizzle_type=(
                SwizzleType.SWIZZLE_32_4_4
                if is_scale_swizzled
                else SwizzleType.NO_SWIZZLE
            ),
            scaling_type_use_square_block_size=is_square_scaling,
        )
        self.assertEqual(qdata, qdata_ref)
        self.assertEqual(scales, scales_ref)
        self.assertEqual(qdata.stride(dim[-1]), 1)
        self.assertEqual(scales.stride(dim[-1]), 1)

    @parametrize("is_square_scaling", (False, True))
    @skipIfNoCuteDSL
    def test_to_mx_rceil_dual_unsupported_recipe(self, is_square_scaling, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        data_hp = torch.randn(64, 128, dtype=torch.bfloat16, device=device)
        # Dual quantization requires swizzled scales for both orientations.
        with self.assertRaisesRegex(
            ValueError, "dual mxfp8 quantization currently requires SWIZZLE_32_4_4"
        ):
            F.quantize_tensor_dual(
                data_hp,
                **_MXFP8_KWARGS,
                swizzle_type=SwizzleType.NO_SWIZZLE,
                scaling_type_use_square_block_size=is_square_scaling,
            )

    @parametrize("layout", _MXFP8_SINGLE_LAYOUTS)
    @parametrize("mode", ("k_compact", "k_swizzled", "m_swizzled", "k_square"))
    @skipIfNoCuteDSL
    def test_to_mx_rceil_nd(self, layout, mode, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        data_hp, axes = _get_tensor_and_quant_dims(layout, device)
        dim = axes[::-1] if mode == "m_swizzled" else axes
        square = mode == "k_square"
        swizzled = mode != "k_compact"
        qdata_ref, scales_ref = _quantize_mxfp_reference_nd(
            data_hp, dim, square, swizzled
        )
        # Protect current no-copy fast paths, not a public API guarantee.
        expected_view = layout in {
            "leading",
            "leading_short_tile",
            "trailing_singleton",
            "interleaved_batch",
            "interleaved_rank3",
            "interleaved_singleton",
            "interleaved_multi_batch",
            "permuted_interleaved_batch",
            "permuted",
        } or (
            layout in {"transposed", "transposed_interleaved_batch"}
            and mode in {"k_swizzled", "m_swizzled"}
        )
        if expected_view:
            from torch._native.ops.quantize_tensor.blockscaled_tma.blockscaled_tma_layout import (
                _canonicalize_matrix_input,
                _plan_matrix_input,
            )

            matrix_layout = _plan_matrix_input(
                data_hp, dim, square, swizzled, dual=False, quant_block_size=(1, 32)
            )
            with patch.object(
                torch.Tensor,
                "contiguous",
                side_effect=AssertionError("materialized input"),
            ):
                matrix_input = _canonicalize_matrix_input(data_hp, matrix_layout)
            self.assertEqual(matrix_input.data_ptr(), data_hp.data_ptr())
        swizzle_type = (
            SwizzleType.SWIZZLE_32_4_4 if swizzled else SwizzleType.NO_SWIZZLE
        )
        qdata, scales = F.quantize_tensor(
            data_hp,
            **{**_MXFP8_KWARGS, "dim": dim},
            swizzle_type=swizzle_type,
            scaling_type_use_square_block_size=square,
        )
        self.assertEqual(qdata, qdata_ref)
        self.assertEqual(scales, scales_ref)
        self.assertEqual(qdata.shape, data_hp.shape)
        self.assertEqual(qdata.stride()[dim[-1]], 1)
        self.assertEqual(scales.shape, scales_ref.shape)
        batch_axes = tuple(
            sorted(
                (axis for axis in range(data_hp.ndim) if axis not in axes),
                key=lambda axis: -data_hp.stride(axis),
            )
        )
        output_order = (*batch_axes, *dim)
        self.assertTrue(qdata.permute(output_order).is_contiguous())
        self.assertTrue(scales.permute(output_order).is_contiguous())

    @parametrize(
        "dim,is_square_scaling,is_scale_swizzled",
        (
            subtest(((1, 2), False, False), name="dim_k_compact"),
            subtest(((1, 2), False, True), name="dim_k_swizzled"),
            subtest(((2, 1), False, True), name="dim_m_swizzled"),
            subtest(((1, 2), True, True), name="dim_k_square"),
        ),
    )
    @skipIfNoCuteDSL
    def test_to_mx_rceil_batch_axis_transpose_strides(
        self, dim, is_square_scaling, is_scale_swizzled, device
    ):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        input = torch.randn(2, 256, 128, 3, dtype=torch.bfloat16, device=device)
        swizzle = (
            SwizzleType.SWIZZLE_32_4_4 if is_scale_swizzled else SwizzleType.NO_SWIZZLE
        )
        kwargs = {
            **_MXFP8_KWARGS,
            "dim": dim,
            "swizzle_type": swizzle,
            "scaling_type_use_square_block_size": is_square_scaling,
        }
        outputs = F.quantize_tensor(input, **kwargs)
        transposed_outputs = F.quantize_tensor(input.transpose(0, 3), **kwargs)
        for output, transposed in zip(outputs, transposed_outputs, strict=True):
            expected = output.transpose(0, 3)
            self.assertEqual(transposed, expected)
            self.assertEqual(transposed.stride(), expected.stride())

    @parametrize("layout", _MXFP8_DUAL_LAYOUTS)
    @parametrize("square", (False, True))
    @skipIfNoCuteDSL
    def test_to_mx_rceil_nd_dual(self, layout, square, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        data_hp, axes = _get_tensor_and_quant_dims(layout, device)
        qdata_k_ref, scales_k_ref = _quantize_mxfp_reference_nd(
            data_hp, axes, square, True
        )
        qdata_m_ref, scales_m_ref = _quantize_mxfp_reference_nd(
            data_hp, axes[::-1], square, True
        )
        # Protect current no-copy fast paths, not a public API guarantee.
        if layout in {
            "leading",
            "leading_reverse",
            "interleaved_batch",
            "interleaved_rank3",
            "interleaved_singleton",
            "interleaved_multi_batch",
            "permuted_interleaved_batch",
            "transposed_interleaved_batch",
        }:
            from torch._native.ops.quantize_tensor.blockscaled_tma.blockscaled_tma_impl import (
                _canonicalize_matrix_input,
                _plan_matrix_input,
            )

            matrix_layout = _plan_matrix_input(
                data_hp, axes, square, True, dual=True, quant_block_size=(1, 32)
            )
            with patch.object(
                torch.Tensor,
                "contiguous",
                side_effect=AssertionError("materialized input"),
            ):
                matrix_input = _canonicalize_matrix_input(data_hp, matrix_layout)
            self.assertEqual(matrix_input.data_ptr(), data_hp.data_ptr())
        qdata_k, scales_k, qdata_m, scales_m = F.quantize_tensor_dual(
            data_hp,
            **{**_MXFP8_KWARGS, "dim": axes},
            swizzle_type=SwizzleType.SWIZZLE_32_4_4,
            scaling_type_use_square_block_size=square,
        )
        self.assertEqual(qdata_k, qdata_k_ref)
        self.assertEqual(scales_k, scales_k_ref)
        self.assertEqual(qdata_m, qdata_m_ref)
        self.assertEqual(scales_m, scales_m_ref)
        self.assertEqual(qdata_k.shape, data_hp.shape)
        self.assertEqual(qdata_m.shape, data_hp.shape)
        self.assertEqual(qdata_k.stride()[axes[-1]], 1)
        self.assertEqual(qdata_m.stride()[axes[0]], 1)
        batch_axes = tuple(
            sorted(
                (axis for axis in range(data_hp.ndim) if axis not in axes),
                key=lambda axis: -data_hp.stride(axis),
            )
        )
        for output in (qdata_k, scales_k):
            self.assertTrue(output.permute((*batch_axes, *axes)).is_contiguous())
        for output in (qdata_m, scales_m):
            self.assertTrue(output.permute((*batch_axes, *axes[::-1])).is_contiguous())

    @skipIfNoCuteDSL
    def test_to_mx_rceil_strided_input_fallback(self, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        data_hp = torch.randn(64, 256, dtype=torch.bfloat16, device=device)[:, ::2]
        qdata_ref, scales_ref = _quantize_mxfp_reference_nd(
            data_hp, (-2, -1), False, True
        )
        qdata, scales = F.quantize_tensor(
            data_hp, **_MXFP8_KWARGS, swizzle_type=SwizzleType.SWIZZLE_32_4_4
        )
        self.assertEqual(qdata, qdata_ref)
        self.assertEqual(scales, scales_ref)

    @parametrize(
        "invalid",
        ("dtype", "size", "alignment", "grid_z", "folded_grid_z", "tma_dim", "grid_y"),
    )
    @skipIfNoCuteDSL
    def test_to_mx_invalid_input_before_materialization(self, invalid, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        dim = (0, 1)
        from torch._native.ops.quantize_tensor.blockscaled_tma.blockscaled_tma_impl import (
            _blockscaled_tma_impl,
        )

        if invalid == "size":
            data_hp = torch.empty((64, 96), dtype=torch.bfloat16, device=device)[:, ::2]
            error = "quantized axis 1 must be divisible by 32; got size 48"
        elif invalid == "alignment":
            data_hp = torch.empty(64 * 48 + 1, dtype=torch.bfloat16, device=device)[
                1:
            ].view(64, 48)
            error = "quantized axis 1 must be divisible by 32; got size 48"
        elif invalid == "grid_z":
            data_hp = torch.empty(1, dtype=torch.bfloat16, device=device).expand(
                64, 128, 65536
            )
            error = r"batch axes \(2,\) have sizes \(65536,\); product 65536 exceeds CUDA grid.z limit 65535"
        elif invalid == "folded_grid_z":
            data_hp = torch.empty(1, dtype=torch.bfloat16, device=device).expand(
                300, 64, 300, 128
            )
            dim = (1, 3)
            error = r"batch axes \(0, 2\) have sizes \(300, 300\); product 90000 exceeds CUDA grid.z limit 65535"
        elif invalid == "tma_dim":
            data_hp = torch.empty(1, dtype=torch.bfloat16, device=device).expand(
                64, 2**32 + 32, 2
            )
            error = "input axis 1 has size 4294967328; maximum TMA dimension size is 4294967296"
        elif invalid == "grid_y":
            data_hp = torch.empty(1, dtype=torch.bfloat16, device=device).expand(
                65536 * 128, 32, 2
            )
            error = r"grid=\(1, 65536, 2\)"
        else:
            data_hp = torch.empty((64, 128), dtype=torch.float64, device=device)[:, ::2]
            error = "blockscaled TMA supports only bf16, fp16, and fp32 input"
        with (
            patch.object(
                torch.Tensor, "contiguous", side_effect=AssertionError("copied input")
            ),
            patch.object(
                torch.Tensor, "clone", side_effect=AssertionError("cloned input")
            ),
        ):
            with self.assertRaisesRegex(ValueError, error):
                _blockscaled_tma_impl(data_hp, dim, False, True)

    @skipIfNoCuteDSL
    def test_to_mx_rceil_nd_unaligned_fallback(self, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        data_hp = torch.randn(2, 64, 128, 33, dtype=torch.bfloat16, device=device)[
            ..., 1:
        ]
        qdata_ref, scales_ref = _quantize_mxfp_reference_nd(
            data_hp, (1, 2), False, True
        )
        qdata, scales = F.quantize_tensor(
            data_hp,
            **{**_MXFP8_KWARGS, "dim": (1, 2)},
            swizzle_type=SwizzleType.SWIZZLE_32_4_4,
        )
        self.assertEqual(qdata, qdata_ref)
        self.assertEqual(scales, scales_ref)

    @skipIfNoCuteDSL
    def test_to_mx_rceil_nd_misaligned_contiguous_input(self, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        storage = torch.randn(2 * 64 * 128 + 1, dtype=torch.bfloat16, device=device)
        data_hp = storage[1:].view(2, 64, 128)
        self.assertTrue(data_hp.is_contiguous())
        self.assertNotEqual(data_hp.data_ptr() % 16, 0)
        qdata_ref, scales_ref = _quantize_mxfp_reference_nd(
            data_hp, (1, 2), False, True
        )
        qdata, scales = F.quantize_tensor(
            data_hp,
            **{**_MXFP8_KWARGS, "dim": (1, 2)},
            swizzle_type=SwizzleType.SWIZZLE_32_4_4,
        )
        self.assertEqual(qdata, qdata_ref)
        self.assertEqual(scales, scales_ref)

    @skipIfNoCuteDSL
    def test_to_mx_rceil_nd_transposed_unaligned_pitch(self, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        data_hp = torch.randn(2, 64, 17, dtype=torch.bfloat16, device=device).transpose(
            -2, -1
        )
        qdata_ref, scales_ref = _quantize_mxfp_reference_nd(
            data_hp, (1, 2), False, True
        )
        qdata, scales = F.quantize_tensor(
            data_hp,
            **{**_MXFP8_KWARGS, "dim": (1, 2)},
            swizzle_type=SwizzleType.SWIZZLE_32_4_4,
        )
        self.assertEqual(qdata, qdata_ref)
        self.assertEqual(scales, scales_ref)

    @parametrize(
        "qdata_dtype,dim,is_square_scaling,is_scale_swizzled",
        tuple(
            subtest(
                (qdata_dtype, dim, square, swizzled),
                name=f"{name}_qdata_dtype{str(qdata_dtype).removeprefix('torch.')}",
            )
            for qdata_dtype in (torch.float8_e4m3fn, torch.float4_e2m1fn_x2)
            for dim, square, swizzled, name in (
                ((-2, -1), False, False, "dim_k_compact"),
                ((-2, -1), False, True, "dim_k_swizzled"),
                ((-2, -1), True, True, "dim_k_square"),
                ((-1, -2), False, True, "dim_m"),
            )
            if (qdata_dtype, square) in _MXFP_DTYPE_SQUARE
        ),
    )
    @parametrize(
        "shape",
        (
            (0, 32),
            (32, 0),
            (0, 0),
            (0, 32, 64),
            (2, 0, 32),
            (2, 32, 0),
            (2, 0, 64, 128),
        ),
        name_fn=lambda shape: "".join(f"B{size}_" for size in shape[:-2])
        + f"M{shape[-2]}_K{shape[-1]}",
    )
    @skipIfNoCuteDSL
    def test_to_mx_rceil_empty(
        self, qdata_dtype, dim, is_square_scaling, is_scale_swizzled, shape, device
    ):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        data_hp = torch.empty(shape, dtype=torch.bfloat16, device=device)
        M, K = shape[-2:]
        scale_k_shape = (
            (1, ((M + 127) // 128) * ((K + 127) // 128) * 32 * 16)
            if is_scale_swizzled
            else (M, K // 32)
        )
        scale_m_shape = (((K + 127) // 128) * ((M + 127) // 128) * 32 * 16, 1)
        scale_shape = scale_k_shape if dim[-1] == -1 else scale_m_shape
        scale_shape = (*shape[:-2], *scale_shape)
        qdata_shape = list(shape)
        qdata_shape[dim[-1]] //= 2 if qdata_dtype == torch.float4_e2m1fn_x2 else 1
        expected_shapes = (tuple(qdata_shape), scale_shape)
        swizzle_type = (
            SwizzleType.SWIZZLE_32_4_4 if is_scale_swizzled else SwizzleType.NO_SWIZZLE
        )
        outputs = F.quantize_tensor(
            data_hp,
            **{**_MXFP_KWARGS, "dim": dim},
            qdata_dtype=qdata_dtype,
            swizzle_type=swizzle_type,
            scaling_type_use_square_block_size=is_square_scaling,
        )
        self.assertEqual(len(outputs), len(expected_shapes))
        for index, (output, expected_shape) in enumerate(
            zip(outputs, expected_shapes, strict=True)
        ):
            self.assertEqual(tuple(output.shape), expected_shape)
            expected_dtype = qdata_dtype if index % 2 == 0 else torch.float8_e8m0fnu
            self.assertEqual(output.dtype, expected_dtype)
            self.assertEqual(output.device, data_hp.device)
            self.assertEqual(output.numel(), 0)

    @parametrize(
        "shape",
        (
            (0, 32),
            (32, 0),
            (0, 0),
            (0, 32, 64),
            (2, 0, 32),
            (2, 32, 0),
            (2, 0, 64, 128),
        ),
        name_fn=lambda shape: "".join(f"B{size}_" for size in shape[:-2])
        + f"M{shape[-2]}_K{shape[-1]}",
    )
    @parametrize("qdata_dtype,square", _MXFP_DTYPE_SQUARE)
    @skipIfNoCuteDSL
    def test_to_mx_rceil_dual_empty(self, qdata_dtype, shape, square, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        data_hp = torch.empty(shape, dtype=torch.bfloat16, device=device)
        M, K = shape[-2:]
        qdata_k, scales_k, qdata_m, scales_m = F.quantize_tensor_dual(
            data_hp,
            **_MXFP_KWARGS,
            qdata_dtype=qdata_dtype,
            swizzle_type=SwizzleType.SWIZZLE_32_4_4,
            scaling_type_use_square_block_size=square,
        )
        self.assertEqual(
            qdata_k.shape,
            (*shape[:-1], K // (2 if qdata_dtype == torch.float4_e2m1fn_x2 else 1)),
        )
        self.assertEqual(
            qdata_m.shape,
            (*shape[:-2], M // (2 if qdata_dtype == torch.float4_e2m1fn_x2 else 1), K),
        )
        scale_bytes = ((M + 127) // 128) * ((K + 127) // 128) * 512
        scale_k_shape = (1, scale_bytes)
        scale_m_shape = (scale_bytes, 1)
        scale_k_shape = (*shape[:-2], *scale_k_shape)
        scale_m_shape = (*shape[:-2], *scale_m_shape)
        self.assertEqual(scales_k.shape, scale_k_shape)
        self.assertEqual(scales_m.shape, scale_m_shape)
        for output in (qdata_k, scales_k, qdata_m, scales_m):
            self.assertEqual(output.device, data_hp.device)
            self.assertEqual(output.numel(), 0)

    @parametrize(
        "layout",
        (
            "2d",
            "leading",
            "interleaved",
            "trailing",
            "transposed",
            "fallback",
            "unaligned",
        ),
    )
    @parametrize(
        "qdata_dtype,mode",
        tuple(
            (qdata_dtype, mode)
            for qdata_dtype in (torch.float8_e4m3fn, torch.float4_e2m1fn_x2)
            for mode in ("k", "m", "compact", "square", "m_compact", "m_square")
            if (qdata_dtype, mode.endswith("square")) in _MXFP_DTYPE_SQUARE
        ),
    )
    @skipIfNoCuteDSL
    def test_quantize_tensor_nd_meta(self, qdata_dtype, layout, mode, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        input, axes = _make_nd_quantize_input(layout, device)
        dim = (
            axes[::-1]
            if mode in ("m", "m_compact", "m_square")
            or (mode == "square" and layout == "transposed")
            else axes
        )
        if layout in ("leading", "interleaved"):
            dim = (dim[0] - input.ndim, dim[1])
        square = mode.endswith("square")
        swizzle = (
            SwizzleType.NO_SWIZZLE
            if mode.endswith("compact")
            else SwizzleType.SWIZZLE_32_4_4
        )
        actual = F.quantize_tensor(
            input,
            **{**_MXFP_KWARGS, "dim": dim},
            qdata_dtype=qdata_dtype,
            swizzle_type=swizzle,
            scaling_type_use_square_block_size=square,
        )
        meta_input = torch.empty_strided(
            input.shape, input.stride(), dtype=input.dtype, device="meta"
        )
        meta = F.quantize_tensor(
            meta_input,
            **{**_MXFP_KWARGS, "dim": dim},
            qdata_dtype=qdata_dtype,
            swizzle_type=swizzle,
            scaling_type_use_square_block_size=square,
        )
        expected = _quantize_mxfp_reference_nd(
            input,
            dim,
            square,
            swizzle == SwizzleType.SWIZZLE_32_4_4,
            qdata_dtype=qdata_dtype,
        )
        for result, reference, meta_result in zip(actual, expected, meta, strict=True):
            self.assertEqual(result.view(torch.uint8), reference.view(torch.uint8))
            self.assertEqual(result.shape, meta_result.shape)
            self.assertEqual(result.stride(), reference.stride())
            self.assertEqual(result.stride(), meta_result.stride())

    @parametrize(
        "layout",
        (
            "2d",
            "leading",
            "interleaved",
            "trailing",
            "transposed",
            "fallback",
            "unaligned",
        ),
    )
    @parametrize("reversed_axes", (False, True))
    @parametrize("qdata_dtype,square", _MXFP_DTYPE_SQUARE)
    @skipIfNoCuteDSL
    def test_quantize_tensor_dual_nd_meta(
        self, qdata_dtype, layout, reversed_axes, square, device
    ):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        input, axes = _make_nd_quantize_input(layout, device)
        dim = axes[::-1] if reversed_axes else axes
        if layout in ("leading", "interleaved"):
            dim = (dim[0], dim[1] - input.ndim)
        expected = (
            *_quantize_mxfp_reference_nd(
                input, dim, square, True, qdata_dtype=qdata_dtype
            ),
            *_quantize_mxfp_reference_nd(
                input, dim[::-1], square, True, qdata_dtype=qdata_dtype
            ),
        )
        kwargs = {
            **_MXFP_KWARGS,
            "qdata_dtype": qdata_dtype,
            "dim": dim,
            "scaling_type_use_square_block_size": square,
        }
        actual = F.quantize_tensor_dual(
            input, **kwargs, swizzle_type=SwizzleType.SWIZZLE_32_4_4
        )
        meta_input = torch.empty_strided(
            input.shape, input.stride(), dtype=input.dtype, device="meta"
        )
        meta = F.quantize_tensor_dual(
            meta_input, **kwargs, swizzle_type=SwizzleType.SWIZZLE_32_4_4
        )
        for result, reference, meta_result in zip(actual, expected, meta, strict=True):
            self.assertEqual(result, reference)
            self.assertEqual(result.shape, meta_result.shape)
            self.assertEqual(result.stride(), reference.stride())
            self.assertEqual(result.stride(), meta_result.stride())

    @parametrize(
        "qdata_dtype,transposed,square",
        tuple(
            (qdata_dtype, transposed, square)
            for qdata_dtype in (torch.float8_e4m3fn, torch.float4_e2m1fn_x2)
            for transposed, square in ((False, False), (True, False), (False, True))
            if (qdata_dtype, square) in _MXFP_DTYPE_SQUARE
        ),
    )
    @skipIfNoCuteDSL
    def test_quantize_tensor_compile(self, qdata_dtype, transposed, square, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        data = torch.randn((160, 160), dtype=torch.bfloat16, device=device)
        api_input = data.t() if transposed else data

        def fn(x):
            return F.quantize_tensor(
                x,
                **_MXFP_KWARGS,
                qdata_dtype=qdata_dtype,
                swizzle_type=SwizzleType.SWIZZLE_32_4_4,
                scaling_type_use_square_block_size=square,
            )

        expected = fn(api_input)
        actual = torch.compile(fn, fullgraph=True)(api_input)
        for got, reference in zip(actual, expected, strict=True):
            self.assertEqual(got.view(torch.uint8), reference.view(torch.uint8))

    @skipIfNoCuteDSL
    def test_quantize_tensor_scaled_mm_mxfp8(self, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        if TEST_WITH_ROCM or not PLATFORM_SUPPORTS_MX_GEMM:
            self.skipTest("requires NVIDIA MX GEMM with SWIZZLE_32_4_4 support")
        mat_a = torch.randn((128, 256), dtype=torch.bfloat16, device=device)
        mat_b = torch.randn((256, 192), dtype=torch.bfloat16, device=device)
        swizzle = SwizzleType.SWIZZLE_32_4_4
        qa, sa = F.quantize_tensor(
            mat_a,
            **_MXFP_KWARGS,
            qdata_dtype=torch.float8_e4m3fn,
            swizzle_type=swizzle,
        )
        qb, sb = F.quantize_tensor(
            mat_b.t(),
            **_MXFP_KWARGS,
            qdata_dtype=torch.float8_e4m3fn,
            swizzle_type=swizzle,
        )
        out = F.scaled_mm(
            qa,
            qb.t(),
            sa,
            F.ScalingType.BlockWise1x32,
            sb,
            F.ScalingType.BlockWise1x32,
            swizzle_a=swizzle,
            swizzle_b=swizzle,
        )
        sa_ref, qa_ref = to_mxfp_reference(
            mat_a,
            format="mxfp8",
            swizzle_type=swizzle,
        )
        sb_ref, qb_ref = to_mxfp_reference(
            mat_b.t().contiguous(),
            format="mxfp8",
            swizzle_type=swizzle,
        )
        expected = F.scaled_mm(
            qa_ref,
            qb_ref.t(),
            sa_ref,
            F.ScalingType.BlockWise1x32,
            sb_ref,
            F.ScalingType.BlockWise1x32,
            swizzle_a=swizzle,
            swizzle_b=swizzle,
        )
        self.assertEqual(out, expected)
        self.assertEqual(tuple(out.shape), (128, 192))
        self.assertGreater(
            compute_error(mat_a.float() @ mat_b.float(), out.float()).item(),
            15.0,
        )

    @skipIfNoCuteDSL
    def test_quantize_tensor_scaled_mm_mxfp4(self, device):
        # Copy-pasted from the MXFP8 test instead of parametrized for simplicity.
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        if TEST_WITH_ROCM or not PLATFORM_SUPPORTS_MXFP4_GEMM:
            self.skipTest("requires NVIDIA MXFP4 GEMM with SWIZZLE_32_4_4 support")
        mat_a = torch.randn((128, 256), dtype=torch.bfloat16, device=device)
        mat_b = torch.randn((256, 192), dtype=torch.bfloat16, device=device)
        swizzle = SwizzleType.SWIZZLE_32_4_4
        qa, sa = F.quantize_tensor(
            mat_a,
            **_MXFP_KWARGS,
            qdata_dtype=torch.float4_e2m1fn_x2,
            swizzle_type=swizzle,
        )
        qb, sb = F.quantize_tensor(
            mat_b.t(),
            **_MXFP_KWARGS,
            qdata_dtype=torch.float4_e2m1fn_x2,
            swizzle_type=swizzle,
        )
        out = F.scaled_mm(
            qa,
            qb.t(),
            sa,
            F.ScalingType.BlockWise1x32,
            sb,
            F.ScalingType.BlockWise1x32,
            swizzle_a=swizzle,
            swizzle_b=swizzle,
        )
        sa_ref, qa_ref = to_mxfp_reference(
            mat_a,
            format="mxfp4",
            swizzle_type=swizzle,
        )
        sb_ref, qb_ref = to_mxfp_reference(
            mat_b.t().contiguous(),
            format="mxfp4",
            swizzle_type=swizzle,
        )
        expected = F.scaled_mm(
            qa_ref,
            qb_ref.t(),
            sa_ref,
            F.ScalingType.BlockWise1x32,
            sb_ref,
            F.ScalingType.BlockWise1x32,
            swizzle_a=swizzle,
            swizzle_b=swizzle,
        )
        self.assertEqual(out, expected)
        self.assertEqual(tuple(out.shape), (128, 192))
        self.assertGreater(
            compute_error(mat_a.float() @ mat_b.float(), out.float()).item(),
            10.0,
        )

    @parametrize("qdata_dtype,square", _MXFP_DTYPE_SQUARE)
    @skipIfNoCuteDSL
    def test_quantize_tensor_dual_compile(self, qdata_dtype, square, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        input = torch.randn((160, 192), dtype=torch.bfloat16, device=device)

        def fn(x):
            return F.quantize_tensor_dual(
                x,
                **_MXFP_KWARGS,
                qdata_dtype=qdata_dtype,
                swizzle_type=SwizzleType.SWIZZLE_32_4_4,
                scaling_type_use_square_block_size=square,
            )

        expected = fn(input)
        actual = torch.compile(fn, fullgraph=True)(input)
        for got, reference in zip(actual, expected, strict=True):
            self.assertEqual(got.view(torch.uint8), reference.view(torch.uint8))

    @skipIfNoCuteDSL
    def test_quantize_tensor_nd_compile(self, device):
        if not PLATFORM_SUPPORTS_MXFP8_CAST:
            self.skipTest("MXFP cast is not implemented on this platform")
        input, _ = _make_nd_quantize_input("interleaved", device)

        def fn(x):
            return (
                *F.quantize_tensor(
                    x,
                    **{**_MXFP8_KWARGS, "dim": (1, 3)},
                    swizzle_type=SwizzleType.SWIZZLE_32_4_4,
                ),
                *F.quantize_tensor_dual(
                    x,
                    **{**_MXFP8_KWARGS, "dim": (3, 1)},
                    swizzle_type=SwizzleType.SWIZZLE_32_4_4,
                ),
            )

        expected = fn(input)
        actual = torch.compile(fn, fullgraph=True)(input)
        for result, reference in zip(actual, expected, strict=True):
            self.assertEqual(result, reference)
            self.assertEqual(result.stride(), reference.stride())


@instantiate_parametrized_tests
class TestQuantizeTensorReference(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_fp4_nan_signs(self):
        # Block-scale arithmetic can lose the input NaN sign, so test both signs directly.
        # Build the signs from bits to avoid Dynamo canonicalizing Python NaNs.
        bits = torch.tensor([0x7FC00000, 0xFFC00000], dtype=torch.uint32)
        input = bits.view(torch.float32)
        self.assertEqual(torch.signbit(input), torch.tensor([False, True]))
        self.assertEqual(
            _f32_to_floatx_unpacked(input, FP4_EBITS, FP4_MBITS),
            torch.tensor([0x7, 0x7], dtype=torch.uint8),
        )

    @parametrize("blocksize", (16, 32))
    @parametrize("batched", (False, True))
    @parametrize(
        "swizzle_type",
        (SwizzleType.NO_SWIZZLE, SwizzleType.SWIZZLE_32_4_4),
        name_fn=lambda swizzle_type: swizzle_type.name,
    )
    def test_from_blocked_format_fp4(self, blocksize, batched, swizzle_type):
        # Each byte holds the positive code first and its negative counterpart second.
        packed_bytes = (torch.arange(8, dtype=torch.uint8) * 17 + 128).repeat(2)
        qdata = packed_bytes.repeat(2, 1).view(torch.float4_e2m1fn_x2)
        values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        expected = torch.stack((values, -values), dim=-1).flatten().repeat(2, 2)
        scale_dtype = torch.float8_e4m3fn if blocksize == 16 else torch.float8_e8m0fnu
        scales = torch.tensor([[1.0, 2.0], [4.0, 8.0]])[:, : 32 // blocksize]
        expected = expected * scales.repeat_interleave(blocksize, dim=-1)
        scales = scales.to(scale_dtype)
        if swizzle_type == SwizzleType.SWIZZLE_32_4_4:
            scales = to_blocked(scales).unsqueeze(0)
        if batched:
            qdata = torch.stack((qdata, qdata))
            scales = torch.stack((scales, scales))
            expected = torch.stack((expected, expected))

        actual = from_blocked_format(
            qdata, scales, blocksize=blocksize, swizzle_type=swizzle_type
        )
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertEqual(actual, expected.to(torch.bfloat16))

    @parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_mxfp4_reference_rounding(self, dtype):
        # The block scale is one. BF16 rounds 1.251 to the FP4 midpoint
        # 1.25, while FP16 and FP32 retain values above that midpoint.
        input = torch.zeros(1, 32, dtype=dtype)
        input[0, 0] = 1.251
        input[0, -1] = 6
        scales, qdata = to_mxfp_reference(input, format="mxfp4")

        expected = torch.zeros(1, 16, dtype=torch.uint8)
        expected[0, 0] = 2 if dtype == torch.bfloat16 else 3
        expected[0, -1] = 7 << 4
        self.assertEqual(qdata.dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(qdata.view(torch.uint8), expected)
        self.assertEqual(
            scales.view(torch.uint8), torch.tensor([[127]], dtype=torch.uint8)
        )


@instantiate_parametrized_tests
class TestQuantizeTensorMeta(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize(
        "orientation,case",
        [
            (orientation, case)
            for orientation in ("single", "first", "reverse")
            for case in (
                "missing",
                "empty",
                "extra_level",
                "dtype",
                "device",
                "per_row",
                "broadcast",
            )
        ]
        + [("shared", case) for case in ("empty", "extra_level")]
        + [
            (orientation, case)
            for orientation in ("single", "first")
            for case in ("square", "matrix_size", "reverse_matrix_size")
        ],
    )
    def test_nvfp4_scale_validation(self, orientation, case):
        input = torch.empty(2, 64, 96, device="meta", dtype=torch.bfloat16)
        scale = torch.empty(2, 1, 1, device="meta", dtype=torch.float32)
        levels = [scale]
        name = "precalculated_scale"
        if orientation != "single":
            output = "first" if orientation == "shared" else orientation
            name += f" for the {output} output"
        dim = (1, 2)
        if case == "missing":
            levels = None
            message = (
                f"NVFP4 requires {name} to be supplied"
                if orientation == "single"
                else "precalculated_scale must be a single list .* or a pair of lists"
            )
        elif case == "empty":
            levels = []
            message = f"{name} must contain exactly one tensor for NVFP4; got 0"
        elif case == "extra_level":
            levels = [scale, scale]
            message = f"{name} must contain exactly one tensor for NVFP4; got 2"
        elif case == "dtype":
            levels = [scale.to(torch.bfloat16)]
            message = f"{name} must have dtype float32"
        elif case == "device":
            levels = [torch.empty(2, 1, 1)]
            message = f"{name} must be on the input device"
        elif case == "per_row":
            levels = [torch.empty(2, 64, 1, device="meta")]
            message = f"{name} must be singleton along both quantization axes"
        elif case == "broadcast":
            levels = [torch.empty(3, 1, 1, device="meta")]
            message = f"{name} must be broadcastable to input"
        elif case == "square":
            message = "NVFP4 does not support square scaling"
        elif case == "matrix_size":
            input = torch.empty(2, 64, 80, device="meta", dtype=torch.bfloat16)
            message = "NVFP4 requires input dimension 2 to be divisible by 32; got 80"
        elif case == "reverse_matrix_size":
            input = torch.empty(2, 80, 96, device="meta", dtype=torch.bfloat16)
            dim = (2, 1)
            message = (
                "NVFP4 requires input dimension 1 to be divisible by 32 "
                "and dimension 2 to be divisible by 16 when quantizing along dimension 1"
            )
        else:
            raise AssertionError(f"Unexpected case {case}")

        if orientation == "single":
            fn, precalculated_scale = F.quantize_tensor, levels
        elif orientation == "shared":
            fn, precalculated_scale = F.quantize_tensor_dual, levels
        elif orientation == "first":
            fn, precalculated_scale = F.quantize_tensor_dual, (levels, [scale])
        else:
            fn, precalculated_scale = F.quantize_tensor_dual, ([scale], levels)
        with self.assertRaisesRegex(ValueError, message):
            fn(
                input,
                **{
                    **_NVFP4_NO_SWIZZLE_KWARGS,
                    "dim": dim,
                    "swizzle_type": SwizzleType.SWIZZLE_32_4_4,
                },
                scaling_type_use_square_block_size=case == "square",
                precalculated_scale=precalculated_scale,
            )

    @parametrize("case", ("short_tuple", "long_tuple", "tensor_pair", "nontensor_list"))
    def test_nvfp4_dual_scale_structure(self, case):
        input = torch.empty((64, 96), device="meta", dtype=torch.bfloat16)
        scale = torch.empty((), device="meta")
        scales = {
            "short_tuple": ([scale],),
            "long_tuple": ([scale], [scale], [scale]),
            "tensor_pair": (scale, scale),
            "nontensor_list": ([scale], [None]),
        }
        message = (
            "precalculated_scale lists must contain tensors"
            if case == "nontensor_list"
            else "precalculated_scale must be a single list .* or a pair of lists"
        )
        with self.assertRaisesRegex(ValueError, message):
            F.quantize_tensor_dual(
                input,
                **{
                    **_NVFP4_NO_SWIZZLE_KWARGS,
                    "swizzle_type": SwizzleType.SWIZZLE_32_4_4,
                },
                precalculated_scale=scales[case],
            )

    @parametrize("empty", (True, False))
    def test_mxfp8_dual_shared_scale_error(self, empty):
        input = torch.empty((64, 96), device="meta", dtype=torch.bfloat16)
        with self.assertRaisesRegex(
            ValueError, "^MXFP quantization does not use precalculated_scale$"
        ):
            F.quantize_tensor_dual(
                input,
                **_MXFP8_KWARGS,
                swizzle_type=SwizzleType.SWIZZLE_32_4_4,
                precalculated_scale=[] if empty else [torch.empty((), device="meta")],
            )

    def test_quantize_tensor_argument_names(self):
        # ensure that relevant argument names between F.quantize_tensor and
        # F.quantize_tensor_dual stay in sync
        self.assertEqual(F.ScalingAlgorithm.MXFP_E8M0_RU.value, 0)
        self.assertEqual(F.ScalingAlgorithm.NVFP4_E4M3_RN.value, 1)
        public_names = tuple(inspect.signature(F.quantize_tensor).parameters)
        dual_names = tuple(inspect.signature(F.quantize_tensor_dual).parameters)
        native = torch.ops.aten._quantize_tensor.default._schema.arguments
        native_dual = torch.ops.aten._quantize_tensor_dual.default._schema.arguments
        self.assertEqual(
            public_names,
            (
                "input",
                "dim",
                "scaling_type",
                "qdata_dtype",
                "scaling_algorithm",
                "swizzle_type",
                "scaling_type_use_square_block_size",
                "precalculated_scale",
            ),
        )
        self.assertEqual(public_names, dual_names)
        native_names = tuple(arg.name for arg in native)
        self.assertEqual(native_names, tuple(arg.name for arg in native_dual[:-1]))
        self.assertEqual(native_dual[-1].name, "precalculated_scale_reverse")
        self.assertEqual(public_names, native_names)
        for fn in (F.quantize_tensor, F.quantize_tensor_dual):
            params = tuple(inspect.signature(fn).parameters.values())
            self.assertEqual(params[0].kind, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for param in params[1:]:
                self.assertEqual(param.kind, inspect.Parameter.KEYWORD_ONLY)
            self.assertEqual(params[5].default, inspect.Parameter.empty)
        for schema_args in (native, native_dual):
            self.assertEqual(str(schema_args[1].type), "List[int]")
            self.assertEqual(str(schema_args[4].type), "int")
            self.assertFalse(schema_args[0].kwarg_only)
            for arg in schema_args[1:]:
                self.assertTrue(arg.kwarg_only)
            self.assertFalse(schema_args[5].has_default_value())
            self.assertTrue(schema_args[6].has_default_value())
            self.assertEqual(schema_args[6].default_value, False)
            for arg in schema_args[7:]:
                self.assertTrue(arg.has_default_value())
                self.assertIsNone(arg.default_value)

    @parametrize(
        "qdata_dtype,shape,transposed,square,swizzle",
        tuple(
            (qdata_dtype, shape, transposed, square, swizzle)
            for qdata_dtype in (torch.float8_e4m3fn, torch.float4_e2m1fn_x2)
            for shape, transposed, square, swizzle in (
                ((160, 160), False, False, SwizzleType.NO_SWIZZLE),
                ((160, 160), False, False, SwizzleType.SWIZZLE_32_4_4),
                ((160, 160), True, False, SwizzleType.SWIZZLE_32_4_4),
                ((160, 160), False, True, SwizzleType.SWIZZLE_32_4_4),
                ((0, 32), False, False, SwizzleType.NO_SWIZZLE),
            )
            if (qdata_dtype, square) in _MXFP_DTYPE_SQUARE
        ),
    )
    def test_meta_shapes(self, qdata_dtype, shape, transposed, square, swizzle):
        source = torch.empty(shape, dtype=torch.bfloat16, device="meta")
        api_input = source.t() if transposed else source
        qdata, scales = F.quantize_tensor(
            api_input,
            **_MXFP_KWARGS,
            qdata_dtype=qdata_dtype,
            swizzle_type=swizzle,
            scaling_type_use_square_block_size=square,
        )
        rows, cols = api_input.shape
        expected_scale_shape = _get_scale_shape((rows, cols), swizzle)
        self.assertEqual(
            tuple(qdata.shape),
            (rows, cols // (2 if qdata_dtype == torch.float4_e2m1fn_x2 else 1)),
        )
        self.assertEqual(tuple(scales.shape), expected_scale_shape)
        self.assertEqual(qdata.dtype, qdata_dtype)
        self.assertEqual(scales.dtype, torch.float8_e8m0fnu)

    @parametrize("qdata_dtype", (torch.float8_e4m3fn, torch.float4_e2m1fn_x2))
    def test_dispatch_transposed_shape(self, qdata_dtype):
        input = torch.empty((32, 160), dtype=torch.float16, device="meta").t()
        qdata, scales = torch._quantize_tensor(  # pyrefly: ignore[missing-attribute]
            input,
            dim=(-2, -1),
            qdata_dtype=qdata_dtype,
            scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU.value,
            scaling_type=F.ScalingType.BlockWise1x32.value,
            swizzle_type=SwizzleType.SWIZZLE_32_4_4.value,
        )
        self.assertEqual(
            tuple(qdata.shape),
            (160, 32 // (2 if qdata_dtype == torch.float4_e2m1fn_x2 else 1)),
        )
        self.assertEqual(tuple(scales.shape), (1, 1024))

    @parametrize("qdata_dtype,square", _MXFP_DTYPE_SQUARE)
    def test_dual_meta_shapes(self, qdata_dtype, square):
        input = torch.empty((160, 288), dtype=torch.bfloat16, device="meta")
        outputs = F.quantize_tensor_dual(
            input,
            **_MXFP_KWARGS,
            qdata_dtype=qdata_dtype,
            swizzle_type=SwizzleType.SWIZZLE_32_4_4,
            scaling_type_use_square_block_size=square,
        )
        pack_factor = 2 if qdata_dtype == torch.float4_e2m1fn_x2 else 1
        self.assertEqual(
            tuple(tuple(output.shape) for output in outputs),
            (
                (160, 288 // pack_factor),
                (1, 3072),
                (160 // pack_factor, 288),
                (3072, 1),
            ),
        )
        self.assertEqual(
            tuple(output.dtype for output in outputs),
            (
                qdata_dtype,
                torch.float8_e8m0fnu,
                qdata_dtype,
                torch.float8_e8m0fnu,
            ),
        )

    @parametrize("dual", (False, True))
    def test_mxfp4_square_rejected(self, dual):
        input = torch.empty((64, 128), dtype=torch.bfloat16, device="meta")
        fn = F.quantize_tensor_dual if dual else F.quantize_tensor
        with self.assertRaisesRegex(
            ValueError, "MXFP4 does not support square scaling"
        ):
            fn(
                input,
                **_MXFP_KWARGS,
                qdata_dtype=torch.float4_e2m1fn_x2,
                swizzle_type=SwizzleType.SWIZZLE_32_4_4,
                scaling_type_use_square_block_size=True,
            )

    @parametrize("dim", ((0, 0), (0, -2), (2, 1), (-3, 1), (0,), (0, 1, 2)))
    @parametrize("dual", (False, True))
    def test_invalid_dim(self, dim, dual):
        input = torch.empty((64, 128), dtype=torch.bfloat16, device="meta")
        fn = F.quantize_tensor_dual if dual else F.quantize_tensor
        with self.assertRaisesRegex(
            ValueError, "quantization dim|distinct quantization axes"
        ):
            fn(
                input,
                **{**_MXFP8_KWARGS, "dim": dim},
                swizzle_type=SwizzleType.SWIZZLE_32_4_4,
            )

    def test_dim_required(self):
        input = torch.empty((64, 128), dtype=torch.bfloat16, device="meta")
        for fn in (F.quantize_tensor, F.quantize_tensor_dual):
            with self.assertRaisesRegex(TypeError, "dim"):
                fn(
                    input,
                    **{
                        key: value
                        for key, value in _MXFP8_KWARGS.items()
                        if key != "dim"
                    },
                    swizzle_type=SwizzleType.SWIZZLE_32_4_4,
                )

    def test_invalid_matrix_size(self):
        input = torch.empty((48, 80), dtype=torch.bfloat16, device="meta")
        with self.assertRaisesRegex(
            ValueError, "quantized axis 1 must be divisible by 32; got size 80"
        ):
            F.quantize_tensor(
                input, **_MXFP8_KWARGS, swizzle_type=SwizzleType.SWIZZLE_32_4_4
            )
        with self.assertRaisesRegex(
            ValueError, "quantized axis 0 must be divisible by 32; got size 48"
        ):
            F.quantize_tensor_dual(
                input, **_MXFP8_KWARGS, swizzle_type=SwizzleType.SWIZZLE_32_4_4
            )


class TestNVFP4MPS(TestCase):
    hw_classification = HardwareClassification.MPS

    @parametrize("dtype", (torch.float32, torch.bfloat16))
    def test_nvfp4_k16(self, dtype, device):
        cases = make_nvfp4_semantic_cases(dtype, device=device)
        qdata, scales = F.quantize_tensor(
            cases.inputs,
            **_NVFP4_NO_SWIZZLE_KWARGS,
            precalculated_scale=[cases.precalculated_scale],
        )
        assert_nvfp4_semantics(qdata, scales, cases)

        empty = torch.empty((0, 16), dtype=dtype, device=device)
        scale = torch.ones((), dtype=torch.float32, device=device)
        q_empty, s_empty = F.quantize_tensor(
            empty, **_NVFP4_NO_SWIZZLE_KWARGS, precalculated_scale=[scale]
        )
        self.assertEqual(tuple(q_empty.shape), (0, 8))
        self.assertEqual(tuple(s_empty.shape), (0, 1))

    @parametrize("dtype", (torch.bfloat16, torch.float16))
    @parametrize("rows", (1, 160))
    def test_nvfp4_scaled_mm(self, dtype, rows, device):
        a = torch.randn(rows, 192, device=device, dtype=dtype)
        b = torch.randn(128, 192, device=device, dtype=dtype)
        scale_a = a.float().abs().amax().reshape(1) / (6 * 448)
        scale_b = b.float().abs().amax().reshape(1) / (6 * 448)
        qa, sa = F.quantize_tensor(
            a, **_NVFP4_NO_SWIZZLE_KWARGS, precalculated_scale=[scale_a]
        )
        qb, sb = F.quantize_tensor(
            b, **_NVFP4_NO_SWIZZLE_KWARGS, precalculated_scale=[scale_b]
        )
        scale_recipe = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
        swizzle = [SwizzleType.NO_SWIZZLE, SwizzleType.NO_SWIZZLE]
        mm_kwargs = dict(
            scale_recipe_a=scale_recipe,
            scale_recipe_b=scale_recipe,
            swizzle_a=swizzle,
            swizzle_b=swizzle,
            output_dtype=dtype,
        )
        result = F.scaled_mm(
            qa, qb.t(), scale_a=[sa, scale_a], scale_b=[sb, scale_b], **mm_kwargs
        )
        ref_sa, ref_qa = to_nvfp4(a.cpu(), scale_a.cpu(), SwizzleType.NO_SWIZZLE)
        ref_sb, ref_qb = to_nvfp4(b.cpu(), scale_b.cpu(), SwizzleType.NO_SWIZZLE)
        expected = F.scaled_mm(
            ref_qa.to(device),
            ref_qb.to(device).t(),
            scale_a=[ref_sa.to(device), scale_a],
            scale_b=[ref_sb.to(device), scale_b],
            **mm_kwargs,
        )
        self.assertEqual(result, expected)
        self.assertGreater(
            compute_error(a.float() @ b.float().t(), result.float()).item(), 10
        )

    def test_nvfp4_unsupported_and_invalid(self, device):
        x = torch.randn(32, 32, dtype=torch.bfloat16, device=device)
        scale = torch.ones((), dtype=torch.float32, device=device)
        with self.assertRaisesRegex(NotImplementedError, "does not support swizzle"):
            F.quantize_tensor(
                x,
                **{**_NVFP4_NO_SWIZZLE_KWARGS, "swizzle_type": SwizzleType.SWIZZLE_32_4_4},
                precalculated_scale=[scale],
            )
        with self.assertRaisesRegex(NotImplementedError, "currently only supports NVFP4"):
            F.quantize_tensor(x, **_MXFP8_NO_SWIZZLE_KWARGS)
        with self.assertRaisesRegex(ValueError, "does not support square scaling"):
            F.quantize_tensor(
                x,
                **_NVFP4_NO_SWIZZLE_KWARGS,
                scaling_type_use_square_block_size=True,
                precalculated_scale=[scale],
            )
        with self.assertRaisesRegex(ValueError, "divisible by 16"):
            F.quantize_tensor(
                x[:, :24], **_NVFP4_NO_SWIZZLE_KWARGS, precalculated_scale=[scale]
            )
        with self.assertRaisesRegex(ValueError, "must be on the input device"):
            F.quantize_tensor(
                x, **_NVFP4_NO_SWIZZLE_KWARGS, precalculated_scale=[scale.cpu()]
            )
        with self.assertRaisesRegex(ValueError, "must have dtype float32"):
            F.quantize_tensor(
                x,
                **_NVFP4_NO_SWIZZLE_KWARGS,
                precalculated_scale=[scale.to(torch.bfloat16)],
            )
        # Ensure int64 enum values cannot wrap modulo 256 past validation.
        with self.assertRaisesRegex(NotImplementedError, "currently only supports NVFP4"):
            torch.ops.aten._quantize_tensor.default(
                x,
                dim=(-2, -1),
                scaling_type=int(F.ScalingType.BlockWise1x16) + 256,
                qdata_dtype=torch.float4_e2m1fn_x2,
                scaling_algorithm=int(F.ScalingAlgorithm.NVFP4_E4M3_RN),
                swizzle_type=int(SwizzleType.NO_SWIZZLE),
                precalculated_scale=[scale],
            )
        with self.assertRaisesRegex(NotImplementedError, "currently only supports NVFP4"):
            torch.ops.aten._quantize_tensor.default(
                x,
                dim=(-2, -1),
                scaling_type=int(F.ScalingType.BlockWise1x16),
                qdata_dtype=torch.float4_e2m1fn_x2,
                scaling_algorithm=int(F.ScalingAlgorithm.NVFP4_E4M3_RN) + 256,
                swizzle_type=int(SwizzleType.NO_SWIZZLE),
                precalculated_scale=[scale],
            )
        with self.assertRaisesRegex(ValueError, "unsupported swizzle type"):
            torch.ops.aten._quantize_tensor.default(
                x,
                dim=(-2, -1),
                scaling_type=int(F.ScalingType.BlockWise1x16),
                qdata_dtype=torch.float4_e2m1fn_x2,
                scaling_algorithm=int(F.ScalingAlgorithm.NVFP4_E4M3_RN),
                swizzle_type=int(SwizzleType.NO_SWIZZLE) + 256,
                precalculated_scale=[scale],
            )
        # Reject > uint32 block counts before allocating outputs or materializing input.
        huge = torch.empty(1, dtype=torch.bfloat16, device=device).expand(
            1 << 20, 1 << 20, 16
        )
        with self.assertRaisesRegex(RuntimeError, "NVFP4"):
            F.quantize_tensor(
                huge, **_NVFP4_NO_SWIZZLE_KWARGS, precalculated_scale=[scale]
            )


instantiate_device_type_tests(TestMXFPReferenceNumerics, globals(), only_for="cuda")
instantiate_device_type_tests(TestNVFP4ReferenceNumerics, globals(), only_for="cuda")
instantiate_device_type_tests(
    TestNVFP4QuantizeTensor, globals(), except_for=("cpu", "xpu"), allow_mps=True
)
instantiate_device_type_tests(
    TestNVFP4MPS, globals(), only_for="mps", allow_mps=True
)

if __name__ == "__main__":
    run_tests()
