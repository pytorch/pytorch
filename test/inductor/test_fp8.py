# Owner(s): ["module: inductor"]

import contextlib
import functools
import unittest
from unittest import mock

import torch
import torch._inductor.lowering as inductor_lowering
from torch import Tensor
from torch._C import FileCheck
from torch._inductor import config, inductor_prims, ir, utils
from torch._inductor.fx_passes.misc_patterns import _misc_patterns_init
from torch._inductor.graph import GraphLowering
from torch._inductor.kernel.mm import scaled_mm_v2_choice, scaled_mm_v2_constraint
from torch._inductor.lowering import clone as lowering_clone, register_lowering
from torch._inductor.pattern_matcher import PatternMatcherPass
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code, sympy_index_symbol_with_prefix
from torch._inductor.virtualized import V
from torch.nn.functional import (  # type: ignore[attr-defined]
    scaled_mm,
    ScalingType,
    SwizzleType,
)
from torch.testing._internal.common_cuda import (
    _get_torch_cuda_version,
    evaluate_gfx_arch_within,
    IS_SM90,
    PLATFORM_SUPPORTS_FP8,
    PLATFORM_SUPPORTS_MX_GEMM,
    rocm_mx_swizzle,
)
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyCUDA,
    onlyOn,
    preserves_device_selection,
    skipCUDAIf,
    skipMPS,
)
from torch.testing._internal.common_quantized import (
    ceil_div,
    to_blocked,
    to_mnk4,
    to_mx_swizzled_gfx1250,
)
from torch.testing._internal.common_utils import (
    decorateIf,
    instantiate_parametrized_tests,
    parametrize,
    random_matrix_with_scaled_reduction_dim,
    skipIfRocm,
    skipIfXpu,
    xfailIf,
)
from torch.testing._internal.inductor_utils import (
    _quantize_blockwise,
    _quantize_rowwise,
    _quantize_tensorwise,
    _to_fp8_saturated,
    GPU_TYPE,
    HAS_CPU,
    HAS_CUDA_AND_TRITON,
    is_big_gpu,
)
from torch.utils._sympy.symbol import SymT
from torch.utils._triton import (
    has_datacenter_blackwell_tma_device,
    has_triton_tma_device,
)


_PRIOR_FP32_MATMUL_PRECISION: str | None = None


def setUpModule():
    global _PRIOR_FP32_MATMUL_PRECISION
    _PRIOR_FP32_MATMUL_PRECISION = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")


def tearDownModule():
    global _PRIOR_FP32_MATMUL_PRECISION
    if _PRIOR_FP32_MATMUL_PRECISION is not None:
        torch.set_float32_matmul_precision(_PRIOR_FP32_MATMUL_PRECISION)
        _PRIOR_FP32_MATMUL_PRECISION = None


f8_msg = "FP8 is only supported on H100+, SM 8.9 and MI300+, XPU and CPU devices"


def _is_cuda_device(device) -> bool:
    if isinstance(device, torch.device):
        return device.type == "cuda"
    if isinstance(device, str):
        return "cuda" in device
    return False


def _skip_if_unsupported_on_mps(dtypes: tuple[torch.dtype, ...], device) -> None:
    # MPS only implements float8_e4m3fn and float8_e8m0fnu
    if torch.device(device).type == "mps" and torch.float8_e5m2 in dtypes:
        raise unittest.SkipTest("float8_e5m2 is not supported on MPS")


def _fix_fp8_dtype_for_rocm(
    dtype: torch.dtype | list[torch.dtype] | tuple[torch.dtype], device
) -> torch.dtype | list[torch.dtype] | tuple[torch.dtype]:
    # This function is used to change FP8 data types
    # with MI300 supported FP8 types if device is GPU:
    #    e4m3fn -> e4m3fnuz
    #    e5m2   -> e5m2fnuz
    # Supports single, tuple and list of dtypes
    # Keeps the same test name for CUDA and ROCm
    # Also it allows to enable FP8 inductor tests for CPU
    if (
        torch.version.hip
        and (_is_cuda_device(device))
        and ("gfx94" in torch.cuda.get_device_properties(0).gcnArchName.split(":")[0])
    ):
        # MI300 uses different float8 dtypes
        if isinstance(dtype, tuple):
            return tuple(_fix_fp8_dtype_for_rocm(x, device) for x in dtype)
        if isinstance(dtype, list):
            return [_fix_fp8_dtype_for_rocm(x, device) for x in dtype]
        if dtype == torch.float8_e4m3fn:
            return torch.float8_e4m3fnuz
        elif dtype == torch.float8_e5m2:
            return torch.float8_e5m2fnuz
    return dtype


def _prepare_blockwise_scale(
    inverse_scale: torch.Tensor,
    block_outer: int,
    block_inner: int,
) -> torch.Tensor:
    # The cuBLAS blockwise kernels expect outer-dim-major scales for 1x128 blocks
    # and shape (round_up(K/128, 4), {M,N}/128) for 128x128 blocks (inner dim
    # padded to a multiple of 4 before the transpose).
    if (block_outer, block_inner) == (1, 128):
        out = inverse_scale.t().contiguous().t()
        return out
    pad_amount = (-inverse_scale.shape[-1]) % 4
    if pad_amount:
        inverse_scale = torch.nn.functional.pad(
            inverse_scale, (0, pad_amount), "constant", 0
        )
    return inverse_scale.t()


@contextlib.contextmanager
def _simulate_float8_e4m3fn_uint8_storage():
    # Make float8_e4m3fn behave as it does on SM < 89, where triton lacks native
    # fp8 support and inputs are read through uint8 storage
    import torch._inductor.codegen.triton as triton_codegen
    import torch._inductor.codegen.triton_utils as triton_utils
    import torch._inductor.lowering as inductor_lowering

    real_supported = inductor_lowering.is_triton_fp8_dtype_supported

    def force_uint8_storage(dtype, arg_name=None, *, device=None):
        return dtype == torch.float8_e4m3fn and (
            arg_name is None or arg_name.startswith("in_ptr")
        )

    def force_unsupported(dtype, device=None, **kwargs):
        if dtype == torch.float8_e4m3fn:
            return False
        return real_supported(dtype, device, **kwargs)

    with (
        mock.patch.object(
            triton_utils,
            "use_uint8_triton_storage_for_cuda_float8_e4m3fn",
            force_uint8_storage,
        ),
        mock.patch.object(
            triton_codegen,
            "use_uint8_triton_storage_for_cuda_float8_e4m3fn",
            force_uint8_storage,
        ),
        mock.patch.object(
            inductor_lowering,
            "is_triton_fp8_dtype_supported",
            force_unsupported,
        ),
    ):
        yield


class TestFP8Types(TestCase):
    setUp = preserves_device_selection(TestCase.setUp)
    setUpClass = classmethod(preserves_device_selection(TestCase.setUpClass.__func__))

    @onlyCUDA
    @skipIfRocm
    @config.patch({"force_disable_caches": True})
    @unittest.skip(
        "Disabled due to CI failures; see "
        "https://github.com/pytorch/pytorch/issues/189560"
    )
    def test_float8_e4m3fn_uint8_decode_codegen(self, device):
        from torch._inductor.graph import GraphLowering

        def fn(t):
            return t.float()

        bits = torch.arange(256, device=device, dtype=torch.uint8)
        t = bits.view(torch.float8_e4m3fn)
        expected = fn(t)
        source_codes = []

        def save_output_code(code):
            source_codes.append(code)

        with (
            _simulate_float8_e4m3fn_uint8_storage(),
            mock.patch.object(GraphLowering, "save_output_code", save_output_code),
        ):
            torch._dynamo.reset()
            actual = torch.compile(fn, fullgraph=True)(t)

        self.assertEqual(actual.view(torch.uint32), expected.view(torch.uint32))
        self.assertEqual(torch.signbit(actual), torch.signbit(expected))

        self.assertTrue(source_codes)
        code = "\n".join(source_codes)
        self.assertIn("'in_ptr0': '*u8'", code)
        self.assertIn("triton_helpers.fp8e4m3fn_to_float32", code)
        self.assertNotIn("'in_ptr0': '*fp8e4nv'", code)

    @onlyCUDA
    @config.patch({"force_disable_caches": True})
    def test_float8_e4m3fn_uint8_storage_arithmetic_falls_back(self, device):
        bits = torch.arange(256, device=device, dtype=torch.uint8)
        t = bits.view(torch.float8_e4m3fn)

        def fn(x):
            return x == x

        with _simulate_float8_e4m3fn_uint8_storage():
            torch._dynamo.reset()
            actual = torch.compile(fn, fullgraph=True)(t)
        expected = fn(t)
        self.assertEqual(actual, expected)

    @skipCUDAIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("float8_dtype", (torch.float8_e4m3fn, torch.float8_e5m2))
    def test_xblock_for_small_numel(self, float8_dtype: torch.dtype, device: str):
        """
        TritonOverrides.to_dtype will set min_elem_per_thread to 2 or 4
        depends on the variant of fp8 type.
        This cause triton_heuristics.triton_config pick a XBLOCK larger
        than numel and fail the config sanity check.

        We should not pick a XBLOCK larger than xnumel
        """
        _skip_if_unsupported_on_mps((float8_dtype,), device)
        float8_dtype = _fix_fp8_dtype_for_rocm(float8_dtype, device=device)

        def f(x):
            return x.to(dtype=float8_dtype)

        x = torch.randn(1, device=device)
        expected = f(x)
        actual = torch.compile(f)(x)
        torch.testing.assert_close(expected.half(), actual.half(), rtol=1e-2, atol=1e-2)

    @skipCUDAIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    @skipMPS
    def test_eager_fallback(self, dtype: torch.dtype, device: torch.device):
        weight_shape = (32, 16)

        e4m3_type = torch.float8_e4m3fn
        e4m3_type = _fix_fp8_dtype_for_rocm(e4m3_type, device=device)

        def fp8_matmul_unwrapped(x):
            a_scale = torch.Tensor([1.0]).to(device=device)
            b_scale = torch.Tensor([1.0]).to(device=device)
            output_scale = None
            input_bias = torch.rand(32, device=device, dtype=dtype)
            weight = torch.rand(*weight_shape, device=device, dtype=dtype).T.to(
                e4m3_type
            )
            a_inverse_scale = 1 / a_scale
            b_inverse_scale = 1 / b_scale
            output = torch._scaled_mm(
                x,
                weight,
                bias=input_bias,
                out_dtype=dtype,
                scale_a=a_inverse_scale,
                scale_b=b_inverse_scale,
                scale_result=output_scale,
            )
            return output

        compiled_fp8_matmul = torch.compile(
            fp8_matmul_unwrapped, backend="inductor", dynamic=True
        )

        x_shape = (16, 16)
        x = torch.rand(*x_shape, device=device, dtype=dtype).to(e4m3_type)
        y_fp8 = compiled_fp8_matmul(x)

        x_shape = (15, 16)
        x = torch.rand(*x_shape, device=device, dtype=dtype).to(e4m3_type)
        y_fp8 = compiled_fp8_matmul(x)  # noqa: F841

    @skipCUDAIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("dtype", (torch.float16, torch.bfloat16, torch.float))
    @parametrize("shape", ("15,3,13", "4,2048,4096"))
    @parametrize("dst_types", [(torch.float8_e4m3fn, torch.float8_e5m2)])
    def test_valid_cast(
        self, dtype: torch.dtype, shape: str, dst_types: tuple, device: torch.device
    ):
        _skip_if_unsupported_on_mps(dst_types, device)
        dst_types = _fix_fp8_dtype_for_rocm(dst_types, device=device)
        e4m3, e5m2 = dst_types

        def fp8_cast(x):
            y0 = x.to(dtype=e4m3).to(dtype)
            y1 = x.to(dtype=e5m2).to(dtype)
            return y0, y1

        compiled_fp8_cast = torch.compile(fp8_cast, backend="inductor", dynamic=True)

        shape = [int(dim) for dim in shape.split(",")]
        x = torch.rand(*shape, device=device, dtype=dtype)
        y0_fp8, y1_fp8 = compiled_fp8_cast(x)

        torch.testing.assert_close(y0_fp8, x, rtol=5e-1, atol=5e-1)
        torch.testing.assert_close(y1_fp8, x, rtol=5e-1, atol=5e-1)

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "Requires CUDA + Triton")
    @skipIfRocm
    @onlyCUDA
    def test_cuda_fp8_cast_fallback_for_unsupported_triton_dtype(self, device):
        def fp8_cast(x, dtype):
            return x.to(dtype=dtype)

        fp8_dtypes = [torch.float8_e4m3fnuz, torch.float8_e5m2fnuz]
        if not utils.is_triton_fp8_dtype_supported(torch.float8_e4m3fn, device):
            fp8_dtypes.append(torch.float8_e4m3fn)

        x = torch.tensor(
            [-32.0, -16.0, -1.0, -0.25, 0.0, 0.25, 1.0, 16.0],
            device=device,
            dtype=torch.float32,
        )
        compiled_fp8_cast = torch.compile(fp8_cast, backend="inductor", fullgraph=True)

        for fp8_dtype in fp8_dtypes:
            torch._dynamo.reset()
            expected = fp8_cast(x, fp8_dtype)
            actual, code = run_and_get_code(compiled_fp8_cast, x, fp8_dtype)

            self.assertEqual(actual.dtype, fp8_dtype)
            torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=0)
            self.assertNotIn(utils.triton_type(fp8_dtype), "\n".join(code))

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize(
        "src_dtype",
        (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64),
    )
    @parametrize("dst_dtype", (torch.float8_e4m3fn, torch.float8_e5m2))
    def test_int_to_float8_cast(
        self, src_dtype: torch.dtype, dst_dtype: torch.dtype, device: torch.device
    ):
        _skip_if_unsupported_on_mps((dst_dtype,), device)
        dst_dtype = _fix_fp8_dtype_for_rocm(dst_dtype, device=device)

        def fp8_cast(x):
            return x.to(dtype=dst_dtype)

        if src_dtype == torch.bool:
            x = torch.tensor([False, True, False, True], device=device)
        elif src_dtype == torch.uint8:
            x = torch.tensor([0, 1, 2, 16], dtype=src_dtype, device=device)
        else:
            x = torch.tensor([-16, -2, 0, 16], dtype=src_dtype, device=device)

        expected = fp8_cast(x)
        actual = torch.compile(fp8_cast, backend="inductor", fullgraph=True)(x)

        self.assertEqual(actual.dtype, dst_dtype)
        torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=0)

    @onlyCUDA
    @skipCUDAIf(not torch.version.hip, "fnuz fp8 Triton types are only used on ROCm")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize(
        "src_dtype",
        (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64),
    )
    @parametrize("dst_dtype", (torch.float8_e4m3fnuz, torch.float8_e5m2fnuz))
    def test_int_to_float8_fnuz_cast(
        self, src_dtype: torch.dtype, dst_dtype: torch.dtype, device: torch.device
    ):
        def fp8_cast(x):
            return x.to(dtype=dst_dtype)

        if src_dtype == torch.bool:
            x = torch.tensor([False, True, False, True], device=device)
        elif src_dtype == torch.uint8:
            x = torch.tensor([0, 1, 2, 16], dtype=src_dtype, device=device)
        else:
            x = torch.tensor([-16, -2, 0, 16], dtype=src_dtype, device=device)

        expected = fp8_cast(x)
        actual = torch.compile(fp8_cast, backend="inductor", fullgraph=True)(x)

        self.assertEqual(actual.dtype, dst_dtype)
        torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=0)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @skipMPS
    def test_bad_cast(self, device):
        def fp8_cast(x, dtype):
            return x.to(dtype=dtype)

        compiled_fp8_cast = torch.compile(fp8_cast, backend="inductor", dynamic=True)
        x_shape = (16, 16, 16)

        if "cuda" in device or "xpu" in device:
            with self.assertRaisesRegex(
                torch._dynamo.exc.BackendCompilerFailed,
                "Conversions between float8_e5m2 and float8_e4m3fn is not supported!",
            ):
                x = torch.rand(*x_shape, device=device).to(dtype=torch.float8_e4m3fn)
                compiled_fp8_cast(x, torch.float8_e5m2)

            with self.assertRaisesRegex(
                torch._dynamo.exc.BackendCompilerFailed,
                "Conversions between float8_e5m2 and float8_e4m3fn is not supported!",
            ):
                x = torch.rand(*x_shape, device=device).to(dtype=torch.float8_e5m2)
                compiled_fp8_cast(x, torch.float8_e4m3fn)

        else:
            x = torch.rand(*x_shape, device=device).to(dtype=torch.float8_e4m3fn)
            out = compiled_fp8_cast(x, torch.float8_e5m2)
            self.assertEqual(out.dtype, torch.float8_e5m2)

            x = torch.rand(*x_shape, device=device).to(dtype=torch.float8_e5m2)
            out = compiled_fp8_cast(x, torch.float8_e4m3fn)
            self.assertEqual(out.dtype, torch.float8_e4m3fn)

    @skipCUDAIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("src_dtype", (torch.float16, torch.bfloat16, torch.float))
    @parametrize("dst_dtype", (torch.float8_e4m3fn, torch.float8_e5m2))
    @parametrize("shape", ("16,16,16", "4,2048,4096"))
    def test_to_fp8_saturated(
        self,
        src_dtype: torch.dtype,
        dst_dtype: torch.dtype,
        shape: str,
        device: torch.device,
    ):
        _skip_if_unsupported_on_mps((dst_dtype,), device)
        dst_dtype = _fix_fp8_dtype_for_rocm(dst_dtype, device=device)

        def fp8_saturated(x, dtype):
            return _to_fp8_saturated(x, dtype)

        compiled_fp8_cast = torch.compile(
            fp8_saturated, backend="inductor", dynamic=True
        )
        shape = [int(dim) for dim in shape.split(",")]
        x = torch.rand(*shape, device=device, dtype=src_dtype)
        y_compiled = compiled_fp8_cast(x, dst_dtype)
        y = fp8_saturated(x, dst_dtype)

        torch.testing.assert_close(y_compiled.half(), y.half(), rtol=5e-1, atol=5e-1)

    @skipCUDAIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("float8_dtype", (torch.float8_e4m3fn, torch.float8_e5m2))
    @parametrize("shape", ("1,1,15", "1,10,15", "1,10,512", "1,10,4096", "4,2048,4096"))
    def test_amax_fp8_quant(
        self, float8_dtype: torch.dtype, shape: str, device: torch.device
    ):
        _skip_if_unsupported_on_mps((float8_dtype,), device)
        float8_dtype = _fix_fp8_dtype_for_rocm(float8_dtype, device=device)
        shape = [int(dim) for dim in shape.split(",")]
        batch_size, sequence_length, hidden_size = shape

        def amax_fp8(x: Tensor, scale: Tensor):
            y = torch.amax(torch.abs(x))
            y_scaled = y.to(dtype=torch.float) * scale
            bits_fp8 = _to_fp8_saturated(y_scaled, float8_dtype)
            return bits_fp8

        compiled_amax_fp8_quant = torch.compile(amax_fp8, backend="inductor")

        x_shape = (batch_size, sequence_length, hidden_size)
        x = torch.rand(*x_shape, device=device, dtype=torch.half)
        scale = torch.tensor(0.2, device=device, dtype=torch.float)

        y_compiled = compiled_amax_fp8_quant(x, scale)
        y = amax_fp8(x, scale)

        torch.testing.assert_close(y_compiled.half(), y.half(), rtol=1e-2, atol=1e-2)

    @skipCUDAIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("float8_dtype", (torch.float8_e4m3fn, torch.float8_e5m2))
    @parametrize("shape", ("1,1,15", "1,10,15", "1,10,512", "1,10,4096", "4,2048,4096"))
    def test_amax_along_with_fp8_quant(
        self, float8_dtype: torch.dtype, shape: str, device: torch.device
    ):
        _skip_if_unsupported_on_mps((float8_dtype,), device)
        float8_dtype = _fix_fp8_dtype_for_rocm(float8_dtype, device=device)
        shape = [int(dim) for dim in shape.split(",")]
        batch_size, sequence_length, hidden_size = shape

        def amax_fp8(x: Tensor, scale: Tensor, amax_buffer: Tensor):
            amax_buffer.fill_(torch.amax(torch.abs(x)))
            x_scaled = x.to(dtype=torch.float) * scale
            bits_fp8 = _to_fp8_saturated(x_scaled, float8_dtype)
            return bits_fp8

        compiled_amax_fp8_quant = torch.compile(amax_fp8, backend="inductor")

        x_shape = (batch_size, sequence_length, hidden_size)
        x = torch.rand(*x_shape, device=device, dtype=torch.half)
        scale = torch.tensor(1.0, device=device, dtype=torch.float)

        amax_buffer_compiled = torch.zeros((1), device=device, dtype=torch.half)
        y_compiled = compiled_amax_fp8_quant(x, scale, amax_buffer_compiled)
        amax_buffer = torch.zeros((1), device=device, dtype=torch.half)
        y = amax_fp8(x, scale, amax_buffer)

        torch.testing.assert_close(y_compiled.half(), y.half(), rtol=1e-1, atol=1e-1)
        torch.testing.assert_close(
            amax_buffer_compiled, amax_buffer, rtol=1e-2, atol=1e-2
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("float8_dtype", (torch.float8_e4m3fn, torch.float8_e5m2))
    @parametrize("amax_keep_dim", (True, False))
    @parametrize("shape", ("1,1,15", "1,10,15", "1,10,512", "1,10,4096", "4,2048,4096"))
    def test_layernorm_fp8_quant(
        self,
        float8_dtype: torch.dtype,
        amax_keep_dim: bool,
        shape: str,
        device: torch.device,
    ):
        _skip_if_unsupported_on_mps((float8_dtype,), device)
        float8_dtype = _fix_fp8_dtype_for_rocm(float8_dtype, device=device)
        shape = [int(dim) for dim in shape.split(",")]
        batch_size, sequence_length, hidden_size = shape

        def ln_fp8(x: Tensor, scale: Tensor, amax_buffer: Tensor):
            x = torch.nn.functional.layer_norm(
                x.to(dtype=torch.float),
                [hidden_size],
                weight=None,
                bias=None,
                eps=1e-05,
            )
            amax_buffer.fill_(
                torch.amax(torch.abs(x), keepdim=amax_keep_dim).reshape(-1)[0]
            )
            x_scaled = x * scale
            bits_fp8 = _to_fp8_saturated(x_scaled, float8_dtype)
            return bits_fp8

        compiled_ln_fp8_quant = torch.compile(ln_fp8, backend="inductor")

        x_shape = (batch_size, sequence_length, hidden_size)
        x = torch.rand(*x_shape, device=device, dtype=torch.half)
        scale = torch.tensor(0.2, device=device, dtype=torch.float)

        amax_buffer_compiled = torch.zeros((1), device=device, dtype=torch.half)
        y_compiled = compiled_ln_fp8_quant(x, scale, amax_buffer_compiled)
        amax_buffer = torch.zeros((1), device=device, dtype=torch.half)
        y = ln_fp8(x, scale, amax_buffer)

        torch.testing.assert_close(y_compiled.half(), y.half(), rtol=1e-1, atol=1e-1)
        torch.testing.assert_close(
            amax_buffer_compiled, amax_buffer, rtol=1e-2, atol=1e-2
        )

    @onlyOn(("cuda", "xpu"))
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("float8_dtype", (torch.float8_e4m3fn, torch.float8_e5m2))
    @parametrize("shape", ("4,2048,4096",))
    @parametrize("keepdim", (False, True))
    def test_layernorm_fp8_quant_benchmark(
        self,
        float8_dtype: torch.dtype,
        shape: str,
        keepdim: bool,
    ):
        float8_dtype = _fix_fp8_dtype_for_rocm(float8_dtype, device=GPU_TYPE)
        shape = [int(dim) for dim in shape.split(",")]
        batch_size, sequence_length, hidden_size = shape

        def ln(x: Tensor):
            x = torch.nn.functional.layer_norm(
                x.to(dtype=torch.float),
                [hidden_size],
                weight=None,
                bias=None,
                eps=1e-05,
            )
            return x

        def ln_fp8(x: Tensor, scale: Tensor, amax_buffer: Tensor):
            x = torch.nn.functional.layer_norm(
                x.to(dtype=torch.float),
                [hidden_size],
                weight=None,
                bias=None,
                eps=1e-05,
            )
            amax = torch.amax(torch.abs(x), keepdim=keepdim)
            amax_buffer.view_as(amax).copy_(amax)
            x_scaled = x * scale
            bits_fp8 = _to_fp8_saturated(x_scaled, float8_dtype)
            return bits_fp8

        compiled_ln_fp8_quant = torch.compile(ln_fp8, backend="inductor")

        x_shape = (batch_size, sequence_length, hidden_size)
        x = torch.rand(*x_shape, device=GPU_TYPE, dtype=torch.half)
        scale = torch.tensor(0.2, device=GPU_TYPE, dtype=torch.float)

        amax_buffer_compiled = torch.zeros((1), device=GPU_TYPE, dtype=torch.half)
        amax_buffer = torch.zeros((1), device=GPU_TYPE, dtype=torch.half)
        _ = compiled_ln_fp8_quant(x, scale, amax_buffer_compiled)
        compiled_latency = utils.do_bench_using_profiling(
            functools.partial(compiled_ln_fp8_quant, x, scale, amax_buffer_compiled)
        )
        eager_latency = utils.do_bench_using_profiling(
            functools.partial(ln_fp8, x, scale, amax_buffer)
        )

        compiled_ln = torch.compile(ln, backend="inductor")
        _ = compiled_ln(x)
        ln_latency = utils.do_bench_using_profiling(functools.partial(compiled_ln, x))

        print(
            f"Config: {float8_dtype=}, {shape=}, {keepdim=}. "
            f"Benchmark results: Inductor: {compiled_latency}ms, Eager: {eager_latency}ms, "
            f"LN only Inductor: {ln_latency}ms."
        )

    @skipCUDAIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @onlyOn(["cuda", "xpu", "cpu"])
    def test_scaled_mm_pdl_handles_none_bias(self, device):
        dtype_float8 = _fix_fp8_dtype_for_rocm(torch.float8_e4m3fn, device)
        M, K, N = 32, 64, 32

        # A row-major, B column-major view (transpose of contiguous)
        a = torch.randn(M, K, device=device, dtype=torch.float16).to(dtype_float8)
        b = torch.randn(N, K, device=device, dtype=torch.float16).to(dtype_float8).t()
        scale_a = torch.tensor(1.0, device=device)
        scale_b = torch.tensor(1.0, device=device)
        scale_r = torch.tensor(1.0, device=device)

        def linear(a, b, sa, sb, sr):
            return torch._scaled_mm(a, b, sa, sb, None, sr, out_dtype=torch.bfloat16)

        expected = linear(a, b, scale_a, scale_b, scale_r)

        patch_cfg = {
            "triton.enable_pdl": True,
            "triton.use_tensor_descriptor": False,
            "max_autotune_gemm": True,
            "max_autotune_gemm_backends": "ATEN,TRITON",
            "max_autotune_gemm_search_space": "EXHAUSTIVE",
        }

        with config.patch(patch_cfg):
            compiled = torch.compile(linear, mode="max-autotune")
            actual = compiled(a, b, scale_a, scale_b, scale_r)

        self.assertEqual(expected, actual, rtol=5e-2, atol=0.07)


class TestScaledMMNativeChoice(TestCase):
    def test_v2_native_choice_schema(self):
        a, b, sa, sb, out = (object() for _ in range(5))
        kernel = mock.Mock(return_value=out)
        result = scaled_mm_v2_choice(
            a,
            b,
            sa,
            sb,
            recipe_a=4,
            recipe_b=5,
            out_dtype=torch.float32,
            use_fast_accum=False,
            kernel=kernel,
            out=out,
        )
        self.assertIs(result, out)
        kernel.assert_called_once_with(
            a,
            b,
            [sa],
            [4],
            [0],
            [sb],
            [5],
            [0],
            None,
            torch.float32,
            [],
            False,
            out=out,
        )


class TestScaledMMLayoutConstraint(TestCase):
    @parametrize("device_type", ["cpu", "cuda", "xpu"])
    @parametrize(
        "recipe,cuda_strides,other_strides",
        [
            (ScalingType.TensorWise, [6, 2], [6, 2]),
            (ScalingType.RowWise, [3, 1], [3, 1]),
            (ScalingType.BlockWise1x16, [3, 1], [3, 1]),
            (ScalingType.BlockWise1x32, [3, 1], [3, 1]),
            (ScalingType.BlockWise1x128, [1, 4], [3, 1]),
            (ScalingType.BlockWise128x128, [1, 4], [3, 1]),
        ],
    )
    @parametrize("num_positional", [0, 10])
    def test_operand_layouts(
        self, device_type, recipe, cuda_strides, other_strides, num_positional
    ):
        graph = torch.fx.Graph()
        graph.output(())
        lowering = GraphLowering(torch.fx.GraphModule({}, graph))

        def tensor(name, size, stride):
            return ir.TensorBox.create(
                ir.InputBuffer(
                    name=name,
                    layout=ir.FixedLayout(
                        torch.device(device_type), torch.float32, size, stride
                    ),
                )
            )

        # Deliberately non-dense inputs with the right stride order: stride
        # order alone does not satisfy the unit-inner-stride requirements.
        a = tensor("a", [32, 64], [128, 2])
        b = tensor("b", [64, 32], [2, 128])
        scale = tensor("scale", [4, 3], [6, 2])
        scalar = tensor("scalar", [], [])
        bias = tensor("bias", [32], [2])
        op = torch.ops.aten._scaled_mm_v2.default
        args = (
            a,
            b,
            [scale, scalar],
            [recipe.value, ScalingType.TensorWise.value],
            [0, 0],
            [scale, scalar],
            [recipe.value, ScalingType.TensorWise.value],
            [0, 0],
            bias,
            torch.bfloat16,
        )
        names = [arg.name for arg in op._schema.arguments][: len(args)]
        kwargs = dict(zip(names[num_positional:], args[num_positional:]))
        node = graph.call_function(op)
        with V.set_graph_handler(lowering):
            new_args, new_kwargs = scaled_mm_v2_constraint(
                node, *args[:num_positional], **kwargs
            )
            result = dict(zip(names, new_args))
            result.update(new_kwargs)
            self.assertEqual(result["self"].get_stride(), [64, 1])
            self.assertEqual(result["mat2"].get_stride(), [1, 64])
            self.assertEqual(result["bias"].get_stride(), [1])
            expected_strides = (
                cuda_strides
                if device_type == "cuda" and not torch.version.hip
                else other_strides
            )
            for side in ("a", "b"):
                scales = result[f"scale_{side}"]
                self.assertIs(scales[1], scalar)
                self.assertEqual(scales[0].get_stride(), expected_strides)
                if recipe == ScalingType.TensorWise:
                    self.assertIs(scales[0], scale)
            self.assertEqual(len(new_args), num_positional)
            self.assertEqual(new_kwargs.keys(), kwargs.keys())

    @skipIfRocm(msg="NVIDIA DeepSeek scale orientation policy")
    @parametrize("scale_side", ["a", "b"])
    @parametrize("strides", [(4, 1), (1, 4)])
    @parametrize("keyword_args", [False, True])
    @parametrize("list_node", [False, True])
    def test_ambiguous_scale_metadata(
        self, scale_side, strides, keyword_args, list_node
    ):
        graph = torch.fx.Graph()
        graph.output(())
        lowering = GraphLowering(torch.fx.GraphModule({}, graph))

        def tensor(name, size, stride):
            value = ir.TensorBox.create(
                ir.InputBuffer(
                    name=name,
                    layout=ir.FixedLayout(
                        torch.device("cuda"), torch.float32, size, stride
                    ),
                )
            )
            node = graph.placeholder(name)
            node.meta["val"] = torch.empty_strided(size, stride, device="meta")
            return value, node

        m, n = (512, 80) if scale_side == "a" else (80, 512)
        a, fx_a = tensor("a", [m, 512], [512, 1])
        b, fx_b = tensor("b", [512, n], [1, 512])
        scale, fx_scale = tensor("scale", [4, 4], strides)
        other, fx_other = tensor("other", [80, 4], [1, 80])
        fx_scales: torch.fx.Node | list[torch.fx.Node] = [fx_scale]
        if list_node:
            fx_scales = graph.placeholder("scales")
            fx_scales.meta["val"] = [fx_scale.meta["val"]]

        op = torch.ops.aten._scaled_mm_v2.default
        with V.set_graph_handler(lowering):
            scale = lowering_clone(scale)
            self.assertIsNone(scale.maybe_get_stride())
            sa, sb = (scale, other) if scale_side == "a" else (other, scale)
            fx_sa, fx_sb = (
                (fx_scales, [fx_other])
                if scale_side == "a"
                else ([fx_other], fx_scales)
            )
            ra, rb = (5, 4) if scale_side == "a" else (4, 5)
            args = (a, b, [sa], [ra], [0], [sb], [rb], [0], None, torch.float32)
            fx_args = (
                fx_a,
                fx_b,
                fx_sa,
                [ra],
                [0],
                fx_sb,
                [rb],
                [0],
                None,
                torch.float32,
            )
            names = [arg.name for arg in op._schema.arguments][: len(args)]
            if keyword_args:
                node = graph.call_function(op, kwargs=dict(zip(names, fx_args)))
                _, result = scaled_mm_v2_constraint(node, **dict(zip(names, args)))
            else:
                node = graph.call_function(op, fx_args)
                result_args, _ = scaled_mm_v2_constraint(node, *args)
                result = dict(zip(names, result_args))
            self.assertEqual(
                result[f"scale_{scale_side}"][0].get_stride(), list(strides)
            )

    @parametrize("scale_side", ["a", "b"])
    @parametrize("producer", [False, True])
    def test_rocm_ambiguous_scale_without_metadata(self, scale_side, producer):
        graph = torch.fx.Graph()
        graph.output(())
        lowering = GraphLowering(torch.fx.GraphModule({}, graph))

        def tensor(name, size, strides):
            return ir.TensorBox.create(
                ir.InputBuffer(
                    name=name,
                    layout=ir.FixedLayout(
                        torch.device("cuda"), torch.float32, size, strides
                    ),
                )
            )

        m, n = (512, 80) if scale_side == "a" else (80, 512)
        a = tensor("a", [m, 512], [512, 1])
        b = tensor("b", [512, n], [1, 512])
        scale = tensor("scale", [4, 4], [1, 4])
        other = tensor("other", [80, 4], [1, 80])
        # Test the HIP layout policy, not execution of an unsupported DeepSeek GEMM.
        node = graph.call_function(torch.ops.aten._scaled_mm_v2.default)
        with (
            V.set_graph_handler(lowering),
            mock.patch.object(torch.version, "hip", torch.version.hip or "7.0"),
        ):
            if producer:
                scale = lowering_clone(scale)
                self.assertIsNone(scale.maybe_get_stride())
            sa, sb = (scale, other) if scale_side == "a" else (other, scale)
            ra, rb = (5, 4) if scale_side == "a" else (4, 5)
            args, _ = scaled_mm_v2_constraint(
                node, a, b, [sa], [ra], [0], [sb], [rb], [0], None, torch.float32
            )
            for constrained, original in ((args[2][0], sa), (args[5][0], sb)):
                self.assertEqual(constrained.get_size(), original.get_size())
                self.assertEqual(constrained.get_stride(), [4, 1])

    def test_compatible_leading_dimensions(self):
        graph = torch.fx.Graph()
        graph.output(())
        lowering = GraphLowering(torch.fx.GraphModule({}, graph))
        matrices = [
            ir.TensorBox.create(
                ir.InputBuffer(
                    name=name,
                    layout=ir.FixedLayout(
                        torch.device("cpu"), torch.float32, [32, 32], strides
                    ),
                )
            )
            for name, strides in (("a", [80, 1]), ("b", [1, 96]))
        ]
        node = graph.call_function(torch.ops.aten._scaled_mm_v2.default)
        with V.set_graph_handler(lowering):
            args, _ = scaled_mm_v2_constraint(
                node, *matrices, [], [], [], [], [], [], None, torch.bfloat16
            )
            self.assertIs(args[0], matrices[0])
            self.assertIs(args[1], matrices[1])

    def test_registry_and_hop_metadata(self):
        from torch._higher_order_ops.flex_gemm import flex_gemm_hop
        from torch.fx.experimental.proxy_tensor import PythonKeyTracer

        tracer = PythonKeyTracer()
        tracer.graph = torch.fx.Graph()
        for op in (
            torch.ops.aten._scaled_mm_v2.default,
            torch.ops.aten._scaled_mm_v2.out,
        ):
            self.assertNotIn(torch.Tag.needs_exact_strides, op.tags)
            self.assertIs(
                inductor_lowering.maybe_layout_constraints(op), scaled_mm_v2_constraint
            )
            # Exercise operator-as-data admission, not FlexGEMM's public allowlist.
            tracer.create_node("call_function", flex_gemm_hop, (op,), {})
        with self.assertRaisesRegex(RuntimeError, "NYI: The HOP.*needs exact strides"):
            tracer.create_node(
                "call_function", flex_gemm_hop, (torch.ops.aten._scaled_mm.default,), {}
            )


instantiate_parametrized_tests(TestScaledMMLayoutConstraint)


class TestFP8Lowering(TestCase):
    setUp = preserves_device_selection(TestCase.setUp)
    setUpClass = classmethod(preserves_device_selection(TestCase.setUpClass.__func__))

    @onlyCUDA
    @skipIfRocm
    @unittest.skipIf(not has_triton_tma_device(), "Requires device-side TMA")
    @parametrize("scale_side", ["a", "b"])
    @parametrize("native_layout", [False, True])
    @parametrize("scale_producer", [False, True])
    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "max_autotune_gemm_min_sms": 0,
            "triton.enable_persistent_tma_matmul": True,
            "test_configs.autotune_choice_name_regex": "triton_scaled_mm_device_tma_main_loop_scaling",
            "test_configs.max_mm_configs": 1,
            "force_disable_caches": True,
        }
    )
    def test_deepseek_v2_square_scale_orientation(
        self, device, scale_side, native_layout, scale_producer
    ):
        m, n, k = (512, 80, 512) if scale_side == "a" else (80, 512, 512)
        a = (torch.randint(-4, 5, (m, k), device=device).float() / 8).to(
            torch.float8_e4m3fn
        )
        b = (torch.randint(-4, 5, (n, k), device=device).float() / 8).to(
            torch.float8_e4m3fn
        )
        square = torch.arange(1, 17, device=device, dtype=torch.float32).reshape(4, 4)
        other = torch.randint(1, 5, (80, 4), device=device).float()
        other = _prepare_blockwise_scale(other, 1, 128)
        sa, sb = (square, other) if scale_side == "a" else (other, square)
        sa_expanded = sa.double().repeat_interleave(128, 1)
        sb_expanded = sb.double().repeat_interleave(128, 1)
        if scale_side == "a":
            sa_expanded = sa_expanded.repeat_interleave(128, 0)
            ra, rb = ScalingType.BlockWise128x128, ScalingType.BlockWise1x128
        else:
            sb_expanded = sb_expanded.repeat_interleave(128, 0)
            ra, rb = ScalingType.BlockWise1x128, ScalingType.BlockWise128x128
        # Dyadic inputs keep FP32 accumulation exact against this FP64 reference.
        reference = (a.double() * sa_expanded) @ (b.double() * sb_expanded).t()
        if scale_producer:
            reference *= 6
        square = square.t() if native_layout else square
        sa, sb = (square, other) if scale_side == "a" else (other, square)

        def fn(a, b, sa, sb):
            if scale_producer:
                sa, sb = sa * 2, sb * 3
            return scaled_mm(a, b, sa, ra, sb, rb, output_dtype=torch.float32)

        actual, code = run_and_get_code(
            torch.compile(fn, fullgraph=True), a, b.t(), sa, sb
        )
        self.assertEqual(actual.double(), reference, atol=0, rtol=0)
        self.assertIn("def blockwise128x128_scaling", code[0])

    @onlyCUDA
    @skipIfRocm
    @unittest.skipIf(not has_triton_tma_device(), "Requires device-side TMA")
    @parametrize(
        "scale_a_size,scale_b_size",
        [((11, 3), (128, 10)), ((384, 10), (128, 10)), ((12, 3), (10, 128))],
    )
    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "max_autotune_gemm_min_sms": 0,
            "triton.enable_persistent_tma_matmul": True,
        }
    )
    def test_deepseek_v2_invalid_scale_extents(
        self, device, scale_a_size, scale_b_size
    ):
        a = torch.empty(384, 1280, device=device, dtype=torch.float8_e4m3fn)
        b = torch.empty(128, 1280, device=device, dtype=torch.float8_e4m3fn).t()
        sa = torch.empty(scale_a_size, device=device)
        sb = torch.empty(scale_b_size, device=device)

        def fn(a, b, sa, sb):
            return scaled_mm(
                a,
                b,
                sa,
                ScalingType.BlockWise128x128,
                sb,
                ScalingType.BlockWise1x128,
                output_dtype=torch.float32,
            )

        with self.assertRaisesRegex(RuntimeError, "DeepSeek scale|expect_true"):
            torch.compile(fn, fullgraph=True, dynamic=False)(a, b, sa, sb)

    @onlyCUDA
    @skipIfRocm
    @unittest.skipIf(not has_triton_tma_device(), "Requires device-side TMA")
    @parametrize("use_out", [False, True])
    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "max_autotune_gemm_min_sms": 0,
            "triton.enable_persistent_tma_matmul": True,
            "test_configs.autotune_choice_name_regex": "triton_scaled_mm_device_tma_main_loop_scaling",
            "test_configs.max_mm_configs": 1,
            "force_disable_caches": True,
        }
    )
    def test_deepseek_v2_single_k_block(self, device, use_out):
        m, n, k = 80, 112, 128
        a = (torch.randint(-4, 5, (m, k), device=device).float() / 8).to(
            torch.float8_e4m3fn
        )
        b = (torch.randint(-4, 5, (n, k), device=device).float() / 8).to(
            torch.float8_e4m3fn
        )
        sa = torch.randint(1, 5, (m, 1), device=device).float()
        sb = torch.full((1, 1), 3.0, device=device)
        # Dyadic values keep FP32 accumulation exact against this FP64 reference.
        reference = ((a.double() * sa.double()) @ (b.double() * sb.double()).t()) * 6
        out = torch.empty(m, n, device=device, dtype=torch.float32)
        op = (
            torch.ops.aten._scaled_mm_v2.out
            if use_out
            else torch.ops.aten._scaled_mm_v2.default
        )

        def fn(a, b, sa, sb, out):
            sa, sb = sa * 2, sb * 3
            return op(
                a,
                b,
                [sa],
                [ScalingType.BlockWise1x128.value],
                [0],
                [sb],
                [ScalingType.BlockWise128x128.value],
                [0],
                None,
                torch.float32,
                **({"out": out} if use_out else {}),
            )

        actual, code = run_and_get_code(
            torch.compile(fn, fullgraph=True), a, b.t(), sa, sb, out
        )
        self.assertEqual(actual.double(), reference, atol=0, rtol=0)
        if use_out:
            self.assertIs(actual, out)
        self.assertIn("def blockwise128x128_scaling", code[0])

    @onlyCUDA
    @skipIfRocm
    @unittest.skipIf(not IS_SM90, "cuBLAS DeepSeek scaling requires SM90")
    @unittest.skipIf(
        _get_torch_cuda_version() < (12, 9),
        "cuBLAS blockwise scaling added in CUDA 12.9",
    )
    @config.patch({"max_autotune": True, "max_autotune_gemm_backends": "ATEN"})
    def test_deepseek_v2_aten_routing(self, device):
        m, n, k = 384, 128, 1280
        # Dyadic inputs and integer scales make this product exact in FP32.
        a = (torch.randint(-4, 5, (m, k), device=device).float() / 8).to(
            torch.float8_e4m3fn
        )
        b = (torch.randint(-4, 5, (n, k), device=device).float() / 8).to(
            torch.float8_e4m3fn
        )
        sa = torch.randint(1, 5, (m // 128, k // 128), device=device).float()
        sb = torch.randint(1, 5, (n, k // 128), device=device).float()
        reference = (
            a.double() * sa.double().repeat_interleave(128, 0).repeat_interleave(128, 1)
        ) @ (b.double() * sb.double().repeat_interleave(128, 1)).t()
        sa = _prepare_blockwise_scale(sa, 128, 128)
        # V2 RHS scales are [N, K/128], unlike v1's [K/128, N].
        sb = _prepare_blockwise_scale(sb, 1, 128)

        def fn(a, b, sa, sb):
            return scaled_mm(
                a,
                b,
                sa,
                ScalingType.BlockWise128x128,
                sb,
                ScalingType.BlockWise1x128,
                output_dtype=torch.float32,
            )

        expected = fn(a, b.t(), sa, sb)
        actual, code = run_and_get_code(
            torch.compile(fn, fullgraph=True), a, b.t(), sa, sb
        )
        self.assertEqual(actual, expected, atol=0, rtol=0)
        self.assertEqual(actual.double(), reference, atol=0, rtol=0)
        FileCheck().check("torch.ops.aten._scaled_mm_v2.default(").check_not(
            "extern_kernels._scaled_mm("
        ).run(code[0])

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @onlyOn(["cpu", "cuda", "xpu"])
    @parametrize("rowwise", [False, True])
    @parametrize("keyword_args", [False, True])
    def test_scaled_mm_v2_constructs_layouts(self, device, rowwise, keyword_args):
        m, k, n = 32, 64, 32
        dtype_float8 = _fix_fp8_dtype_for_rocm(torch.float8_e4m3fn, device)
        a = torch.randn(m, k, device=device).to(dtype_float8)
        b = torch.randn(k, n, device=device).to(dtype_float8)
        sa = torch.rand((m, 1) if rowwise else (), device=device) + 0.5
        sb = torch.rand((1, n) if rowwise else (), device=device) + 0.5
        recipe = ScalingType.RowWise if rowwise else ScalingType.TensorWise
        op = torch.ops.aten._scaled_mm_v2.default

        def fn(a, b, sa, sb):
            operands = dict(
                self=a,
                mat2=b,
                scale_a=[sa],
                recipe_a=[recipe.value],
                swizzle_a=[0],
                scale_b=[sb],
                recipe_b=[recipe.value],
                swizzle_b=[0],
                bias=None,
                out_dtype=torch.bfloat16,
            )
            return op(**operands) if keyword_args else op(*operands.values())

        # Use a valid native layout for the reference. The compiled input B is
        # deliberately row-major; lowering must construct a column-major layout.
        expected = fn(a, b.t().contiguous().t(), sa, sb)
        reference = (a.double() * sa.double()) @ (b.double() * sb.double())
        actual = torch.compile(fn, fullgraph=True)(a, b, sa, sb)
        self.assertTrue(torch.isfinite(actual).all())
        eager_error = (expected.double() - reference).abs()
        actual_error = (actual.double() - reference).abs()
        rounding = torch.finfo(torch.bfloat16).eps * reference.abs()
        self.assertTrue(torch.all(actual_error <= eager_error + rounding + 1e-5))

    @onlyOn(["cpu", "cuda", "xpu"])
    @parametrize("contraction_dim", [(0, 0), (1, 1), (0, 1)])
    def test_scaled_mm_v2_invalid_contraction_dim(self, device, contraction_dim):
        def fn(a, b, scale):
            return torch.ops.aten._scaled_mm_v2.default(
                a,
                b,
                [scale],
                [0],
                [0],
                [scale],
                [0],
                [0],
                None,
                torch.bfloat16,
                contraction_dim=contraction_dim,
            )

        a = torch.empty(32, 32, device=device, dtype=torch.float8_e4m3fn)
        scale = torch.ones((), device=device)
        with self.assertRaisesRegex(RuntimeError, "only supports contraction_dim"):
            torch.compile(fn, fullgraph=True)(a, a.t(), scale)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @onlyOn(["cpu", "cuda", "xpu"])
    def test_scaled_mm_v2_out_dynamic_layouts(self, device):
        def fn(a, b, scale, bias, out):
            return torch.ops.aten._scaled_mm_v2.out(
                a,
                b,
                [scale],
                [ScalingType.TensorWise.value],
                [0],
                [scale],
                [ScalingType.TensorWise.value],
                [0],
                bias,
                torch.bfloat16,
                out=out,
            )

        compiled = torch.compile(fn, fullgraph=True, dynamic=True)
        dtype_float8 = _fix_fp8_dtype_for_rocm(torch.float8_e4m3fn, device)
        for m in (32, 64):
            a = torch.randn(m, 64, device=device).to(dtype_float8)
            b = torch.randn(64, 32, device=device).to(dtype_float8)
            scale = torch.tensor(0.5, device=device)
            bias = torch.randn(64, device=device, dtype=torch.bfloat16)[::2]
            out = torch.empty(m, 32, device=device, dtype=torch.bfloat16)
            expected = fn(
                a,
                b.t().contiguous().t(),
                scale,
                bias.contiguous(),
                torch.empty_like(out),
            )
            actual = compiled(a, b, scale, bias, out)
            self.assertIs(actual, out)
            self.assertEqual(actual, expected)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @onlyOn(("cuda", "xpu"))
    def test_functional_scaled_mm_fullgraph(self, device):
        M, N, K = 128, 128, 128
        x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
        w = torch.randn(N, K, device=device, dtype=torch.bfloat16)
        dtype_float8 = _fix_fp8_dtype_for_rocm(torch.float8_e4m3fn, device)
        x_fp8, x_scale = _quantize_tensorwise(x, dtype_float8)
        w_fp8, w_scale = _quantize_tensorwise(w, dtype_float8)

        def fn(x_fp8, w_fp8_t, x_scale, w_scale):
            return scaled_mm(
                x_fp8,
                w_fp8_t,
                x_scale,
                ScalingType.TensorWise,
                w_scale,
                ScalingType.TensorWise,
                output_dtype=torch.bfloat16,
            )

        expected = fn(x_fp8, w_fp8.t(), x_scale, w_scale)
        actual = torch.compile(fn, fullgraph=True)(x_fp8, w_fp8.t(), x_scale, w_scale)
        self.assertEqual(expected, actual)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @onlyOn(("cuda", "xpu"))
    @parametrize(
        "scale_a_shape,scale_b_shape",
        [
            ((1,), ()),
            ((), (1,)),
            ((1, 1, 1), ()),
            ((1, 1, 1), (1,)),
            ((1, 1, 1), (1, 1)),
        ],
    )
    def test_scaled_mm_mixed_tensorwise_scale_ranks(
        self, scale_a_shape, scale_b_shape, device
    ):
        M = N = K = 64
        dtype_float8 = _fix_fp8_dtype_for_rocm(torch.float8_e4m3fn, device)
        x_fp8 = torch.ones(M, K, device=device, dtype=dtype_float8)
        w_fp8 = torch.ones(N, K, device=device, dtype=dtype_float8)
        scale_a = torch.ones(scale_a_shape, device=device)
        scale_b = torch.ones(scale_b_shape, device=device)

        def fn(x_fp8, w_fp8, scale_a, scale_b):
            return torch._scaled_mm(
                x_fp8,
                w_fp8.T,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.float32,
            )

        expected = fn(x_fp8, w_fp8, scale_a, scale_b)
        actual = torch.compile(fn, fullgraph=True)(x_fp8, w_fp8, scale_a, scale_b)
        self.assertEqual(expected, actual, rtol=1e-2, atol=1e-2)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @onlyOn(("cuda", "xpu"))
    def test_scaled_mm_rejects_high_rank_scale_b(self, device):
        M = N = K = 64
        dtype_float8 = _fix_fp8_dtype_for_rocm(torch.float8_e4m3fn, device)
        x_fp8 = torch.ones(M, K, device=device, dtype=dtype_float8)
        w_fp8 = torch.ones(N, K, device=device, dtype=dtype_float8)
        scale_a = torch.ones(1, 1, 1, device=device)
        scale_b = torch.ones(1, 1, 1, device=device)

        def fn(x_fp8, w_fp8, scale_a, scale_b):
            return torch._scaled_mm(
                x_fp8,
                w_fp8.T,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.float32,
            )

        with self.assertRaisesRegex(RuntimeError, r"t\(\) expects"):
            fn(x_fp8, w_fp8, scale_a, scale_b)
        with self.assertRaisesRegex(RuntimeError, r"t\(\) expects"):
            torch.compile(fn, fullgraph=True)(x_fp8, w_fp8, scale_a, scale_b)

    @decorateIf(
        unittest.skip("bias is not supported when output dtype is float32"),
        lambda params: params["dtype"] is torch.float32 and params["has_bias"],
    )
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @parametrize("dtype", (torch.bfloat16, torch.float32))
    @parametrize("shape", ("16,16,32", "16,32,32", "1024,1024,512"))
    @parametrize("has_bias", (False, True))
    @parametrize("use_fast_accum", (False, True))
    @parametrize(
        "persistent_matmul", [False, True] if has_triton_tma_device() else [False]
    )
    @onlyOn(("cuda", "xpu"))
    def test_tensorwise_scaling(
        self,
        dtype: torch.dtype,
        shape: str,
        has_bias: bool,
        use_fast_accum: bool,
        persistent_matmul: bool,
        device,
    ):
        if dtype is torch.float32 and has_bias:
            self.skipTest("bias is not supported when output dtype is float32")
        dtype_float8 = torch.float8_e4m3fn
        dtype_float8 = _fix_fp8_dtype_for_rocm(dtype_float8, device)

        shape = [int(dim) for dim in shape.split(",")]
        M, K, N = shape  # Matmul Y = X [M, K] x W [N, K]
        # input and output dtypes of _scaled_mm do not need to be the same, but
        # typically in a model they are
        x = random_matrix_with_scaled_reduction_dim(
            M, K, dtype=dtype, device=device, reduction_dim=-1
        )
        w = random_matrix_with_scaled_reduction_dim(
            N, K, dtype=dtype, device=device, reduction_dim=-1
        )
        bias = None
        if has_bias:
            bias = torch.randn(N, device=device, dtype=torch.bfloat16)

        # quantize weight (prior to inference)
        w_fp8, w_inverse_scale = _quantize_tensorwise(w, dtype_float8)
        w_t_fp8 = w_fp8.t()

        # quantize input x
        x_fp8, x_inverse_scale = _quantize_tensorwise(x, dtype_float8)

        def linear(x_fp8, x_inverse_scale, w_t_fp8, w_inverse_scale, bias):
            y = torch.nn.functional.scaled_mm(
                x_fp8,
                w_t_fp8,
                x_inverse_scale,
                ScalingType.TensorWise,
                w_inverse_scale,
                ScalingType.TensorWise,
                bias=bias,
                output_dtype=dtype,
                use_fast_accum=use_fast_accum,
            )
            return y

        y_eager = linear(
            x_fp8,
            x_inverse_scale,
            w_t_fp8,
            w_inverse_scale,
            bias,
        )
        with config.patch({"triton.enable_persistent_tma_matmul": persistent_matmul}):
            linear_compiled = torch.compile(
                linear, backend="inductor", mode="max-autotune"
            )
            y_compiled = linear_compiled(
                x_fp8,
                x_inverse_scale,
                w_t_fp8,
                w_inverse_scale,
                bias,
            )
            self.assertEqual(y_eager.dtype, dtype)
            self.assertEqual(y_compiled.dtype, dtype)
            # depending on the kernel config (BLOCK_M size, etc) selected during Inductor
            # autotuning for the compiled case, the results can be different because of
            # the way blocks of results are accumulated (float addition not associative), so
            # setting a small absolute tolerance in these tests
            if dtype == torch.bfloat16:
                self.assertEqual(y_eager, y_compiled, rtol=5e-2, atol=0.07)
            else:
                self.assertEqual(y_eager, y_compiled, rtol=1e-2, atol=0.05)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @onlyOn(("cuda", "xpu"))
    def test_scaled_mm_preserves_strides(self, device):
        """Test that scaled_mm preserves stride ordering through a custom pass."""

        GPU_TYPE = device
        use_fast_accum = True
        if "xpu" in device:
            use_fast_accum = False

        def f(a, b, scale_a, scale_b):
            # Convert to fp8 with correct strides for scaled_mm
            dtype_float8 = torch.float8_e4m3fn
            dtype_float8 = _fix_fp8_dtype_for_rocm(dtype_float8, GPU_TYPE)
            a_fp8 = a.to(dtype_float8).contiguous()  # row-major
            b_fp8 = b.t().contiguous().t().to(dtype_float8)  # column-major
            return torch.nn.functional.scaled_mm(
                a_fp8,
                b_fp8,
                scale_a,
                ScalingType.TensorWise,
                scale_b,
                ScalingType.TensorWise,
                output_dtype=torch.bfloat16,
                use_fast_accum=use_fast_accum,
            )

        class ScaledMMStridePass(PatternMatcherPass):
            def __init__(self) -> None:
                super().__init__()
                self.called = False

            def __call__(self, g: torch.fx.Graph):
                # Directly manipulate the graph without using pattern matching
                for node in g.nodes:
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten._scaled_mm_v2.default
                    ):
                        # Insert clone operations before scaled_mm
                        with g.inserting_before(node):
                            a_fp8, b_fp8 = node.args[0], node.args[1]

                            # Clone the inputs to potentially change stride ordering
                            a_cloned = g.call_function(
                                torch.ops.aten.clone.default,
                                (a_fp8,),
                                {"memory_format": torch.contiguous_format},
                            )
                            b_cloned = g.call_function(
                                torch.ops.aten.clone.default,
                                (b_fp8,),
                                {"memory_format": torch.contiguous_format},
                            )

                            # Replace the arguments in the scaled_mm call
                            node.args = (a_cloned, b_cloned) + node.args[2:]
                            self.called = True

                g.lint()
                return g

        stride_pass = ScaledMMStridePass()

        # Create inputs with correct strides for scaled_mm
        a = torch.randn((64, 128), dtype=torch.bfloat16, device=GPU_TYPE)
        b = torch.randn((128, 64), dtype=torch.bfloat16, device=GPU_TYPE)
        scale_a = torch.tensor(1.0, device=GPU_TYPE)
        scale_b = torch.tensor(1.0, device=GPU_TYPE)

        # First, verify that f works without the pass (baseline)
        expected = f(a, b, scale_a, scale_b)

        from torch._inductor import config

        with config.patch(
            {
                "post_grad_custom_post_pass": stride_pass,
                # Force cache miss so our post-grad pass actually runs
                "force_disable_caches": True,
            }
        ):
            f_compiled = torch.compile(f, dynamic=False)
            result = f_compiled(a, b, scale_a, scale_b)

            # Verify the pattern was called
            self.assertTrue(stride_pass.called, "Stride ordering pass was not called")

            # Verify correctness - the pass should preserve correctness
            # even though it modified strides
            self.assertEqual(expected, result, atol=1e-2, rtol=1e-2)

            # Verify the generated code contains the clones inserted by our pass
            _, (wrapper,) = run_and_get_code(f_compiled, a, b, scale_a, scale_b)
            self.assertIn("scaled_mm", wrapper.lower())
            # The clones should be visible in the generated code
            self.assertIn("clone", wrapper.lower())

    @onlyOn(("cuda", "xpu"))
    @skipIfXpu(msg="torch-xpu-ops/issues/4852")
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @unittest.skipIf(
        not has_triton_tma_device() or not is_big_gpu(),
        "Need device-side TMA support in Triton and max-autotune",
    )
    @parametrize("dtype", (torch.bfloat16, torch.float32))
    @parametrize("shape", ("16,32,32", "1024,1024,512"))
    @parametrize("use_fast_accum", (False, True))
    def test_tensorwise_scaling_tma_template(
        self,
        dtype: torch.dtype,
        shape: str,
        use_fast_accum: bool,
        device,
    ):
        dtype_float8 = torch.float8_e4m3fn
        dtype_float8 = _fix_fp8_dtype_for_rocm(dtype_float8, device)

        shape = [int(dim) for dim in shape.split(",")]
        M, K, N = shape  # Matmul Y = X [M, K] x W [N, K]
        # input and output dtypes of _scaled_mm do not need to be the same, but
        # typically in a model they are
        x = torch.randn(M, K, dtype=dtype, device=device)
        w = torch.randn(N, K, dtype=dtype, device=device)
        bias = None

        # quantize weight (prior to inference)
        w_fp8, w_inverse_scale = _quantize_tensorwise(w, dtype_float8)
        w_t_fp8 = w_fp8.t()

        # quantize input x
        x_fp8, x_inverse_scale = _quantize_tensorwise(x, dtype_float8)

        def linear(x_fp8, x_inverse_scale, w_t_fp8, w_inverse_scale, bias):
            y = torch.nn.functional.scaled_mm(
                x_fp8,
                w_t_fp8,
                x_inverse_scale,
                ScalingType.TensorWise,
                w_inverse_scale,
                ScalingType.TensorWise,
                bias=bias,
                output_dtype=dtype,
                use_fast_accum=use_fast_accum,
            )
            return y

        y_eager = linear(
            x_fp8,
            x_inverse_scale,
            w_t_fp8,
            w_inverse_scale,
            bias,
        )
        with config.patch(
            {
                "triton.enable_persistent_tma_matmul": True,
                "test_configs.autotune_choice_name_regex": "triton_scaled_mm_device_tma",
                "max_autotune_gemm_backends": "TRITON",
                "max_autotune": True,
            }
        ):
            linear_compiled = torch.compile(
                linear, backend="inductor", mode="max-autotune"
            )
            y_compiled, code = run_and_get_code(
                linear_compiled,
                x_fp8,
                x_inverse_scale,
                w_t_fp8,
                w_inverse_scale,
                bias,
            )

            FileCheck().check(
                f"SCALE_RECIPE_A : tl.constexpr = {ScalingType.TensorWise.value}"
            ).run(code[0])
            FileCheck().check(
                f"SCALE_RECIPE_B : tl.constexpr = {ScalingType.TensorWise.value}"
            ).run(code[0])
            self.assertEqual(y_eager.dtype, dtype)
            self.assertEqual(y_compiled.dtype, dtype)
            # depending on the kernel config (BLOCK_M size, etc) selected during Inductor
            # autotuning for the compiled case, the results can be different because of
            # the way blocks of results are accumulated (float addition not associative), so
            # setting a small absolute tolerance in these tests
            torch.testing.assert_close(y_eager, y_compiled, rtol=1e-2, atol=0.05)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @onlyOn(["cuda", "xpu", "cpu"])
    @parametrize("shape", ("16,16,32", "16,32,32", "1024,1024,512"))
    @parametrize("has_bias", (False, True))
    @parametrize("use_fast_accum", (False, True))
    @parametrize(
        "persistent_matmul", [False, True] if has_triton_tma_device() else [False]
    )
    def test_rowwise_scaling(
        self,
        shape: str,
        has_bias: bool,
        use_fast_accum: bool,
        persistent_matmul: bool,
        device,
    ):
        # Only bf16 output type is supported for row-wise scaling, not fp32
        dtype: torch.dtype = torch.bfloat16
        dtype_float8 = torch.float8_e4m3fn
        dtype_float8 = _fix_fp8_dtype_for_rocm(dtype_float8, device)

        shape = [int(dim) for dim in shape.split(",")]
        M, K, N = shape  # Matmul Y = X [M, K] x W [N, K]
        x = torch.randn(M, K, dtype=dtype, device=device)
        w = torch.randn(N, K, dtype=dtype, device=device)
        bias = None
        if has_bias:
            bias = torch.randn(N, device=device, dtype=torch.bfloat16)

        # quantize weight (prior to inference)
        w_fp8, w_inverse_scale = _quantize_rowwise(w, dtype_float8)
        w_t_fp8 = w_fp8.t()
        w_inverse_scale = w_inverse_scale.t()  # scale_b should be (1, N)

        # quantize input x
        x_fp8, x_inverse_scale = _quantize_rowwise(x, dtype_float8)

        def linear(x_fp8, x_inverse_scale, w_t_fp8, w_inverse_scale, bias):
            y = torch.nn.functional.scaled_mm(
                x_fp8,
                w_t_fp8,
                x_inverse_scale,
                ScalingType.RowWise,
                w_inverse_scale,
                ScalingType.RowWise,
                bias=bias,
                output_dtype=dtype,
                use_fast_accum=use_fast_accum,
            )
            return y

        y_eager = linear(
            x_fp8,
            x_inverse_scale,
            w_t_fp8,
            w_inverse_scale,
            bias,
        )
        with config.patch({"triton.enable_persistent_tma_matmul": persistent_matmul}):
            linear_compiled = torch.compile(
                linear, backend="inductor", mode="max-autotune"
            )
        y_compiled = linear_compiled(
            x_fp8,
            x_inverse_scale,
            w_t_fp8,
            w_inverse_scale,
            bias,
        )
        self.assertEqual(y_eager.dtype, dtype)
        self.assertEqual(y_compiled.dtype, dtype)
        torch.testing.assert_close(y_eager, y_compiled, rtol=5e-2, atol=0.07)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @unittest.skipIf(
        not has_triton_tma_device() or not is_big_gpu(),
        "Need device-side TMA support in Triton and max-autotune",
    )
    @onlyOn(("cuda", "xpu"))
    @skipIfXpu(msg="torch-xpu-ops/issues/4852")
    @parametrize("shape", ("16,32,32", "1024,1024,512"))
    @parametrize("use_fast_accum", (False, True))
    def test_rowwise_scaling_tma_template(
        self,
        shape: str,
        use_fast_accum: bool,
        device,
    ):
        # Only bf16 output type is supported for row-wise scaling, not fp32
        dtype: torch.dtype = torch.bfloat16
        dtype_float8 = torch.float8_e4m3fn
        dtype_float8 = _fix_fp8_dtype_for_rocm(dtype_float8, device)

        shape = [int(dim) for dim in shape.split(",")]
        M, K, N = shape  # Matmul Y = X [M, K] x W [N, K]
        x = torch.randn(M, K, dtype=dtype, device=device)
        w = torch.randn(N, K, dtype=dtype, device=device)
        bias = None

        # quantize weight (prior to inference)
        w_fp8, w_inverse_scale = _quantize_rowwise(w, dtype_float8)
        w_t_fp8 = w_fp8.t()
        w_inverse_scale = w_inverse_scale.t()  # scale_b should be (1, N)

        # quantize input x
        x_fp8, x_inverse_scale = _quantize_rowwise(x, dtype_float8)

        def linear(x_fp8, x_inverse_scale, w_t_fp8, w_inverse_scale, bias):
            y = torch.nn.functional.scaled_mm(
                x_fp8,
                w_t_fp8,
                x_inverse_scale,
                ScalingType.RowWise,
                w_inverse_scale,
                ScalingType.RowWise,
                bias=bias,
                output_dtype=dtype,
                use_fast_accum=use_fast_accum,
            )
            return y

        y_eager = linear(
            x_fp8,
            x_inverse_scale,
            w_t_fp8,
            w_inverse_scale,
            bias,
        )
        with config.patch(
            {
                "triton.enable_persistent_tma_matmul": True,
                "test_configs.autotune_choice_name_regex": "triton_scaled_mm_device_tma",
                "max_autotune_gemm_backends": "TRITON",
                "max_autotune": True,
            }
        ):
            linear_compiled = torch.compile(
                linear, backend="inductor", mode="max-autotune"
            )
            y_compiled, code = run_and_get_code(
                linear_compiled,
                x_fp8,
                x_inverse_scale,
                w_t_fp8,
                w_inverse_scale,
                bias,
            )

        FileCheck().check(
            f"SCALE_RECIPE_A : tl.constexpr = {ScalingType.RowWise.value}"
        ).run(code[0])
        FileCheck().check(
            f"SCALE_RECIPE_B : tl.constexpr = {ScalingType.RowWise.value}"
        ).run(code[0])
        self.assertEqual(y_eager.dtype, dtype)
        self.assertEqual(y_compiled.dtype, dtype)
        torch.testing.assert_close(y_eager, y_compiled, rtol=1e-2, atol=0.05)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need datacenter Blackwell with device-side TMA support in Triton",
    )
    @onlyCUDA
    @parametrize(
        "shape,path",
        (
            # native block-scaled MMA, which reads the packed scales directly
            ((1536, 1280, 4096), "native"),
            ((1282, 1153, 4208), "native"),
            ((2048, 1024, 4096), "native"),
            # partial 128-row tiles
            ((16, 256, 256), "native"),
            ((65, 321, 4208), "native"),
            # BLOCK_K=256 over 33 K blocks: the last scale tile is half out of bounds
            ((1282, 1153, 4208), "native_bk256"),
            # small-tile fp8 dot with register scaling
            ((256, 320, 384), "software"),
            ((258, 321, 400), "software"),
            ((256, 320, 640), "software"),
            ((16, 256, 256), "software"),
            ((65, 321, 128), "software"),
            ((65, 321, 4208), "software"),
            ((1536, 1280, 384), "software"),
            # a single K block; 128x256 tiles exceed tensor memory at this K
            ((16, 256, 128), "native_bn128"),
        ),
    )
    @parametrize("host_side_tma", (False, True))
    def test_k128_ue8m0_blockwise_scaling_sm100(
        self, shape, path, host_side_tma, device
    ):
        self._check_k128_ue8m0_blockwise_scaling(
            device, shape, path, host_side_tma=host_side_tma
        )

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need datacenter Blackwell with device-side TMA support in Triton",
    )
    @onlyCUDA
    @parametrize(
        "shape,path",
        (
            ((1536, 1280, 4096), "aten"),
            ((1536, 1280, 4096), "native"),
            ((1536, 1280, 4096), "software"),
            ((1536, 1280, 4096), "autotune"),
            ((16, 256, 256), "aten"),
            ((16, 256, 256), "autotune"),
            # eager rejects N % 16 != 0 with a ValueError, so no ATen choice
            ((258, 321, 400), "software"),
            ((258, 321, 400), "autotune"),
            # K < 32: tcgen05 fp8 MMA needs K >= 32, so no software template
            ((64, 256, 16), "autotune"),
        ),
    )
    def test_k128_ue8m0_blockwise_scaling_sm100_default_backends(
        self, shape, path, device
    ):
        # With ATen and Triton configured, the eager cuBLASLt op and both
        # templates are candidates in one autotuning pass over the same inputs.
        # "autotune" benchmarks them all; the other paths keep one candidate.
        if path in ("aten", "autotune"):
            self._skip_without_eager_mnk4(device)
        names = self._check_k128_ue8m0_blockwise_scaling(
            device, shape, path, backends="ATEN,TRITON"
        )
        _, N, K = shape
        self.assertEqual("_scaled_mm_v2" in names, N % 16 == 0 and K % 16 == 0, names)
        self.assertEqual(
            any("main_loop_sw_scaled_mm_" in name for name in names), K >= 32, names
        )

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need datacenter Blackwell with device-side TMA support in Triton",
    )
    @onlyCUDA
    @parametrize("shape", ((1536, 1280, 4096), (16, 256, 256)))
    def test_k128_ue8m0_blockwise_scaling_sm100_dynamic_shapes(self, shape, device):
        # With dynamic N and K the ATen choice must still be offered: the
        # multiple-of-16 gate guards on the sizes instead of needing them static.
        self._skip_without_eager_mnk4(device)
        names = self._check_k128_ue8m0_blockwise_scaling(
            device, shape, "aten", backends="ATEN,TRITON", dynamic=True
        )
        self.assertIn("_scaled_mm_v2", names)

    def _skip_without_eager_mnk4(self, device):
        # Eager packed MN x K4 scaling needs SM10.x/11.x and cuBLASLt >= 13.8.1.
        a = torch.zeros((16, 128), device=device, dtype=torch.float8_e4m3fn)
        b = torch.zeros((16, 128), device=device, dtype=torch.float8_e4m3fn).t()
        scale = to_mnk4(torch.ones((16, 1), device=device))
        try:
            scaled_mm(
                a,
                b,
                scale,
                ScalingType.BlockWise1x128,
                scale,
                ScalingType.BlockWise1x128,
                swizzle_a=SwizzleType.SWIZZLE_MN_K4,
                swizzle_b=SwizzleType.SWIZZLE_MN_K4,
                output_dtype=torch.bfloat16,
            )
        except NotImplementedError as e:
            self.skipTest(f"eager packed MN x K4 scaled_mm is unavailable: {e}")

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need datacenter Blackwell with device-side TMA support in Triton",
    )
    @onlyCUDA
    @parametrize(
        "path,variant",
        (
            # the layout constraint copies A and B to row-major A, column-major B
            ("native", "nt_mats"),
            ("native", "float16"),
            ("software", "float32"),
            # the native template needs persistent TMA; the software one does not
            ("software", "no_persistent_tma"),
        ),
    )
    def test_k128_ue8m0_blockwise_scaling_sm100_variants(self, path, variant, device):
        native_sized = path == "native" or variant == "no_persistent_tma"
        names = self._check_k128_ue8m0_blockwise_scaling(
            device,
            (1536, 1280, 4096) if native_sized else (258, 321, 400),
            path,
            output_dtype={"float16": torch.float16, "float32": torch.float32}.get(
                variant, torch.bfloat16
            ),
            nt_mats=variant == "nt_mats",
            persistent_tma=variant != "no_persistent_tma",
        )
        if native_sized:
            self.assertEqual(
                any(
                    "blackwell_ws_persistent_tma_main_loop_scaling_" in name
                    for name in names
                ),
                variant != "no_persistent_tma",
                names,
            )

    def _check_k128_ue8m0_blockwise_scaling(
        self,
        device,
        shape,
        path,
        *,
        backends="TRITON",
        host_side_tma=False,
        output_dtype=torch.bfloat16,
        nt_mats=False,
        persistent_tma=True,
        dynamic=False,
    ):
        """Compile the K128 UE8M0 scaled_mm, keep only the candidates for
        ``path`` (``"autotune"`` keeps all of them), check the result against an
        fp32 reference, and return the names of all candidates offered."""
        from torch._inductor.select_algorithm import (
            add_feedback_saver,
            add_preprocessing_fn,
            clear_feedback_savers,
            clear_preprocessing_fns,
        )

        M, N, K = shape
        k_blocks = ceil_div(K, 128)

        torch.manual_seed(0)
        a = torch.randint(-4, 5, (M, K), device=device)
        b_nk = torch.randint(-4, 5, (N, K), device=device)
        # Make the first partial positive so decoding E8M0 NaN as inf fails.
        a[0, :128] = 1
        b_nk[0, :128] = 1
        a = a.to(torch.float8_e4m3fn)
        b_nk = b_nk.to(torch.float8_e4m3fn)
        b = b_nk.t()
        contraction_dim = (1, 0) if host_side_tma else ()

        def make_scale(outer, modulus, offset, include_nan=False):
            # One code per (row, K block) drives the reference; the kernel gets
            # them packed into cuBLASLt's MN x K4 layout.
            codes = (
                torch.arange(outer * k_blocks, device=device).reshape(outer, k_blocks)
                % modulus
                + offset
            ).to(torch.uint8)
            if include_nan:
                codes[0, 0] = 255
            # Pack like to_mnk4, but with NaN (0xFF) in the padding, which no
            # kernel may apply: rows past `outer` and K blocks past K.
            padded = torch.full(
                (4 * ceil_div(outer, 4), 4 * ceil_div(k_blocks, 4)),
                255,
                dtype=torch.uint8,
                device=device,
            )
            padded[:outer, :k_blocks] = codes
            packed = padded.reshape(padded.shape[0], -1, 4).permute(1, 0, 2)
            values = codes.view(torch.float8_e8m0fnu)
            return packed.contiguous().flatten().view(torch.float8_e8m0fnu), values

        scale_a, scale_a_values = make_scale(M, 7, 124, include_nan=True)
        scale_b, scale_b_values = make_scale(N, 5, 125)

        expected = torch.zeros((M, N), device=device, dtype=torch.float32)
        for block in range(k_blocks):
            k_start = block * 128
            k_end = min(k_start + 128, K)
            partial = a[:, k_start:k_end].float() @ b[k_start:k_end].float()
            expected += (
                partial
                * scale_a_values[:, block].float()[:, None]
                * scale_b_values[:, block].float()[None, :]
            )
        expected = expected.to(output_dtype)
        self.assertTrue(torch.isnan(expected[0, 0]))
        if nt_mats:
            a = a.t().contiguous().t()
            b = b.contiguous()

        def fn(a, b, scale_a, scale_b):
            return scaled_mm(
                a,
                b,
                scale_a,
                ScalingType.BlockWise1x128,
                scale_b,
                ScalingType.BlockWise1x128,
                swizzle_a=SwizzleType.SWIZZLE_MN_K4,
                swizzle_b=SwizzleType.SWIZZLE_MN_K4,
                contraction_dim=contraction_dim,
                output_dtype=output_dtype,
                use_fast_accum=False,
            )

        native = path.startswith("native")
        forced_config = ()
        if native:
            template_name = "blackwell_ws_persistent_tma_main_loop_scaling_"
            forced_config = {
                "native": (
                    "BLOCK_M=128, BLOCK_N=256",
                    "BLOCK_K=128",
                    "num_stages=3, num_warps=8",
                ),
                "native_bk256": (
                    "BLOCK_M=128, BLOCK_N=128",
                    "BLOCK_K=256",
                    "num_stages=3, num_warps=4",
                ),
                "native_bn128": (
                    "BLOCK_M=128, BLOCK_N=128",
                    "BLOCK_K=128",
                    "num_stages=4, num_warps=4",
                ),
            }[path]
        elif path == "software":
            template_name = "main_loop_sw_scaled_mm_"
        elif path == "aten":
            template_name = "_scaled_mm_v2"
        else:
            self.assertEqual(path, "autotune")
            template_name = ""
        choice_records = []

        def record_and_keep_k128_ue8m0(choices):
            choice_records.extend(
                (choice.name, choice.description) for choice in choices
            )
            if path == "aten":
                matching = [
                    choice for choice in choices if choice.name == "_scaled_mm_v2"
                ]
            else:
                matching = [
                    choice for choice in choices if template_name in choice.name
                ]
            self.assertTrue(matching, choice_records)
            if not forced_config:
                return matching
            forced = [
                choice
                for choice in matching
                if all(field in choice.description for field in forced_config)
            ]
            self.assertEqual(len(forced), 1, choice_records)
            return forced

        aten_timings = []

        def record_aten_timing(timings, *args):
            aten_timings.extend(
                t for choice, t in timings.items() if choice.name == "_scaled_mm_v2"
            )

        torch._dynamo.reset()
        add_preprocessing_fn(record_and_keep_k128_ue8m0)
        add_feedback_saver(record_aten_timing)
        try:
            with config.patch(
                {
                    "fx_graph_cache": False,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": backends,
                    "triton.enable_persistent_tma_matmul": persistent_tma,
                    "triton.enable_host_side_tma": host_side_tma,
                    "test_configs.autotune_choice_name_regex": None,
                    "test_configs.autotune_choice_desc_regex": None,
                }
            ):
                actual, (code,) = run_and_get_code(
                    torch.compile(
                        fn, backend="inductor", fullgraph=True, dynamic=dynamic
                    ),
                    a,
                    b,
                    scale_a,
                    scale_b,
                )
        finally:
            clear_preprocessing_fns(clear_defaults=False)
            clear_feedback_savers()

        self.assertEqual(actual, expected)
        if (
            path == "autotune"
            and len(choice_records) > 1
            and any(name == "_scaled_mm_v2" for name, _ in choice_records)
        ):
            # autotuning turns a failing benchmark into an inf timing; make sure
            # cuBLASLt was really timed (a single choice is not benchmarked)
            self.assertTrue(aten_timings, choice_records)
            self.assertTrue(all(t < float("inf") for t in aten_timings), aten_timings)
        if native:
            # the native block-scaled MMA reads the packed scales itself, so no
            # scale re-layout kernel runs first
            FileCheck().check("disallow_acc_multi_buffer=True").check(
                "scale_a = tl.load("
            ).check("accumulator = tl.dot_scaled(").run(code)
            self.assertNotIn("_e8m0_to_fp32", code)
            if not nt_mats:
                self.assertNotIn("def triton_poi_fused", code)
            # host-side descriptors arrive as tensordesc kernel args; device-side
            # ones are built in the kernel from the same shapes and strides
            self.assertEqual("tl.make_tensor_descriptor(" in code, not host_side_tma)
        elif path == "software":
            # Module-level kernels suffix template helpers with the kernel name.
            FileCheck().check("scale_block = (k_idx * BLOCK_K) // 128").check(
                "_e8m0_to_fp32"
            ).check("partial = tl.dot(").run(code)
            self.assertNotIn("tl.dot_scaled(", code)
            self.assertNotIn("def triton_poi_fused", code)
        elif path == "aten":
            FileCheck().check("aten._scaled_mm_v2.default(").run(code)
            self.assertNotIn("tl.dot_scaled(", code)
            self.assertNotIn("_e8m0_to_fp32", code)
        return [name for name, _ in choice_records]

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need datacenter Blackwell with device-side TMA support in Triton",
    )
    @onlyCUDA
    @parametrize(
        "case",
        (
            "fp8_output",
            "no_max_autotune",
            # max-autotune without the Triton backend: eager is the only candidate
            "aten_backend_only",
            "no_swizzle",
            "blockwise_128x128",
            "wrong_numel",
        ),
    )
    def test_k128_ue8m0_blockwise_scaling_unsupported_falls_back(self, case, device):
        from torch._inductor.exc import InductorError
        from torch._inductor.kernel import mm

        M = N = K = 128
        a = torch.ones((M, K), device=device, dtype=torch.float8_e4m3fn)
        b = torch.ones((N, K), device=device, dtype=torch.float8_e4m3fn).t()
        ones = torch.ones((M, 1), device=device)
        scale_a = scale_b = to_mnk4(ones)
        recipe_b = ScalingType.BlockWise1x128
        swizzle = SwizzleType.SWIZZLE_MN_K4
        if case == "no_swizzle":
            scale_a = scale_b = ones.to(torch.float8_e8m0fnu)
            swizzle = SwizzleType.NO_SWIZZLE
        elif case == "blockwise_128x128":
            recipe_b = ScalingType.BlockWise128x128
        elif case == "wrong_numel":
            scale_a = scale_a[: scale_a.numel() // 2]
        output_dtype = torch.float8_e4m3fn if case == "fp8_output" else torch.bfloat16

        def fn(a, b, scale_a, scale_b):
            return scaled_mm(
                a,
                b,
                scale_a,
                ScalingType.BlockWise1x128,
                scale_b,
                recipe_b,
                swizzle_a=swizzle,
                swizzle_b=swizzle,
                output_dtype=output_dtype,
                use_fast_accum=False,
            )

        torch._dynamo.reset()
        with (
            mock.patch.object(
                mm,
                "scaled_mm_v2_fallback",
                side_effect=RuntimeError("expected scaled_mm_v2 fallback"),
            ),
            config.patch(
                {
                    "fx_graph_cache": False,
                    "max_autotune": case != "no_max_autotune",
                    "max_autotune_gemm_backends": (
                        "ATEN" if case == "aten_backend_only" else "TRITON"
                    ),
                    "triton.enable_persistent_tma_matmul": True,
                }
            ),
            self.assertRaisesRegex(InductorError, "expected scaled_mm_v2 fallback"),
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(
                a, b, scale_a, scale_b
            )

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @unittest.skipIf(
        not has_triton_tma_device(), "Need device-side TMA support in Triton"
    )
    @unittest.skipIf(
        _get_torch_cuda_version() < (12, 9),
        "cuBLAS blockwise scaling added in CUDA 12.9",
    )
    @onlyOn(("cuda", "xpu"))
    @xfailIf(
        torch.cuda.is_available() and torch.cuda.get_device_capability() != (9, 0)
    )  # cuBLAS 128-element blockwise scaling is only supported for CC 9.0
    @parametrize(
        "shape",
        (
            # New shapes go on the end: the DISABLED bot skips by index.
            (16, 256, 256),
            (1024, 512, 1024),
            (2048, 4096, 4096),
            (16, 256, 640),  # K padding with a degenerate 128x128 row block
            (256, 384, 640),  # non-square 128x128 block grid with K padding
            (256, 32, 4096),  # N == ceil(K/128): v1 and v2 scale_b shapes collide
        ),
    )
    @parametrize("use_fast_accum", (False, True))
    @parametrize(
        "scaling_block_sizes",
        ((1, 128, 128, 128), (1, 128, 1, 128), (128, 128, 1, 128)),
    )  # (BlockWise1x128, BlockWise128x128), (BlockWise1x128, BlockWise1x128), (BlockWise128x128, BlockWise1x128)
    def test_main_loop_scaling(
        self,
        shape: tuple[int, int, int],
        use_fast_accum: bool,
        scaling_block_sizes: tuple[int, int, int, int],
        device,
    ):
        if "xpu" in device and use_fast_accum:
            self.skipTest("XPU does not support use_fast_accum=True for now")
        # Only bf16 output type is supported for non-tensorwise scaling, not fp32
        dtype: torch.dtype = torch.bfloat16
        dtype_float8 = torch.float8_e4m3fn
        dtype_float8 = _fix_fp8_dtype_for_rocm(dtype_float8, device)

        M, N, K = shape  # Matmul Y = X [M, K] x W [N, K]
        x = torch.randn(M, K, dtype=dtype, device=device)
        w = torch.randn(N, K, dtype=dtype, device=device)
        bias = None

        am, ak, bn, bk = scaling_block_sizes

        # quantize weight (prior to inference)
        w_fp8, w_inverse_scale = _quantize_blockwise(
            w, dtype_float8, block_outer=bn, block_inner=bk
        )
        w_t_fp8 = w_fp8.t()
        w_inverse_scale = _prepare_blockwise_scale(w_inverse_scale, bn, bk)

        # quantize input x
        x_fp8, x_inverse_scale = _quantize_blockwise(
            x, dtype_float8, block_outer=am, block_inner=ak
        )
        x_inverse_scale = _prepare_blockwise_scale(x_inverse_scale, am, ak)

        recipe_x = (
            ScalingType.BlockWise1x128
            if (am, ak) == (1, 128)
            else ScalingType.BlockWise128x128
        )
        recipe_w = (
            ScalingType.BlockWise1x128
            if (bn, bk) == (1, 128)
            else ScalingType.BlockWise128x128
        )

        def linear(x_fp8, x_inverse_scale, w_t_fp8, w_inverse_scale, bias):
            y = torch.nn.functional.scaled_mm(
                x_fp8,
                w_t_fp8,
                x_inverse_scale,
                recipe_x,
                w_inverse_scale,
                recipe_w,
                bias=bias,
                output_dtype=dtype,
                use_fast_accum=use_fast_accum,
            )
            return y

        # BlockWise1x128 and BlockWise128x128 scaling modes are not compatible with fast_accum
        # Only take this branch on SM90 because other versions xfail everything
        if use_fast_accum and IS_SM90:
            with self.assertRaisesRegex(
                RuntimeError, "scaled_gemm doesn't support fast accum"
            ):
                y_eager = linear(
                    x_fp8,
                    x_inverse_scale,
                    w_t_fp8,
                    w_inverse_scale,
                    bias,
                )
        else:
            y_eager = linear(
                x_fp8,
                x_inverse_scale,
                w_t_fp8,
                w_inverse_scale,
                bias,
            )

        with config.patch(
            {
                "triton.enable_persistent_tma_matmul": True,
                "test_configs.autotune_choice_name_regex": "triton_scaled_mm_device_tma",
                "max_autotune_gemm_backends": "TRITON",
                "max_autotune_gemm_min_sms": 0,
                "max_autotune": True,
            }
        ):
            linear_compiled = torch.compile(
                linear, backend="inductor", mode="max-autotune"
            )
            y_compiled, code = run_and_get_code(
                linear_compiled,
                x_fp8,
                x_inverse_scale,
                w_t_fp8,
                w_inverse_scale,
                bias,
            )

        # Verify that Inductor chooses the correct scaling recipes
        check_scale_recipe_a = (
            ScalingType.BlockWise1x128.value
            if (am, ak) == (1, 128)
            else ScalingType.BlockWise128x128.value
        )
        FileCheck().check(
            f"SCALE_RECIPE_A : tl.constexpr = {check_scale_recipe_a}"
        ).run(code[0])

        check_scale_recipe_b = (
            ScalingType.BlockWise1x128.value
            if (bn, bk) == (1, 128)
            else ScalingType.BlockWise128x128.value
        )
        FileCheck().check(
            f"SCALE_RECIPE_B : tl.constexpr = {check_scale_recipe_b}"
        ).run(code[0])

        self.assertEqual(y_compiled.dtype, dtype)
        if not use_fast_accum:
            self.assertEqual(y_eager.dtype, dtype)
            torch.testing.assert_close(y_eager, y_compiled, rtol=1e-2, atol=0.05)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @onlyCUDA
    @unittest.skipIf(
        torch.version.hip is not None
        or (torch.cuda.is_available() and torch.cuda.get_device_capability() < (9, 0)),
        "main loop scaling template is registered for CUDA CC 9.0+ only",
    )
    @parametrize(
        "shape",
        (
            (256, 256, 256),  # ceil(K/128) == ceil(N/128): scale_b is square
            (256, 256, 640),  # ceil(K/128) % 4 != 0 and not square
            (1024, 512, 1024),
        ),
    )
    @parametrize(
        "scaling_block_sizes",
        ((1, 128, 128, 128), (1, 128, 1, 128), (128, 128, 1, 128)),
    )
    def test_scaled_mm_v1_blockwise(
        self,
        shape: tuple[int, int, int],
        scaling_block_sizes: tuple[int, int, int, int],
        device,
    ):
        # torch._scaled_mm takes scale_b in the transposed, unpadded layout, which
        # the Triton template has to convert. Checked against a dequantized fp32
        # matmul rather than against eager: ATen accepts a scale_b whose row stride
        # is ceil(K/128) floats, but cuBLAS needs that stride 16-byte aligned, so
        # eager returns garbage whenever ceil(K/128) % 4 != 0.
        M, N, K = shape
        am, ak, bn, bk = scaling_block_sizes
        dtype_float8 = torch.float8_e4m3fn

        x = torch.randn(M, K, dtype=torch.bfloat16, device=device)
        w = torch.randn(N, K, dtype=torch.bfloat16, device=device)
        # Give each scale block a distinct magnitude. With uniform input every
        # block's amax is nearly equal, so a transposed scale read is invisible.
        for i in range((N + bn - 1) // bn):
            for j in range((K + bk - 1) // bk):
                w[i * bn : (i + 1) * bn, j * bk : (j + 1) * bk] *= 2.0 ** (
                    (i + 2 * j) % 7
                )

        x_fp8, x_scale = _quantize_blockwise(x, dtype_float8, am, ak)
        w_fp8, w_scale = _quantize_blockwise(w, dtype_float8, bn, bk)

        def expand(scale, rows, cols, outer, inner):
            return (
                scale.float()
                .repeat_interleave(outer, 0)[:rows]
                .repeat_interleave(inner, 1)[:, :cols]
            )

        ref = (x_fp8.float() * expand(x_scale, M, K, am, ak)) @ (
            w_fp8.float() * expand(w_scale, N, K, bn, bk)
        ).t()

        # v1 layouts: scale_a outer-dim-major, scale_b the transpose of scale_w.
        x_scale_v1 = x_scale.t().contiguous().t() if (am, ak) == (1, 128) else x_scale
        w_scale_v1 = w_scale.t().contiguous() if (bn, bk) == (1, 128) else w_scale.t()

        def linear(x_fp8, w_t_fp8, x_scale, w_scale):
            return torch._scaled_mm(
                x_fp8, w_t_fp8, x_scale, w_scale, out_dtype=torch.float32
            )

        with config.patch(
            {
                "triton.enable_persistent_tma_matmul": True,
                "test_configs.autotune_choice_name_regex": "triton_scaled_mm_device_tma",
                "max_autotune_gemm_backends": "TRITON",
                "max_autotune_gemm_min_sms": 0,
                "max_autotune": True,
            }
        ):
            y_compiled = torch.compile(linear, backend="inductor", mode="max-autotune")(
                x_fp8, w_fp8.t(), x_scale_v1, w_scale_v1
            )

        rel = ((y_compiled - ref).abs().sum() / ref.abs().sum()).item()
        self.assertLess(rel, 1e-3, f"relative error {rel} against fp32 reference")

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @onlyOn(["cuda", "xpu", "cpu"])
    @parametrize("M", (1, 3, 33, 257, 1024))
    @parametrize("K", (16, 32, 1024))
    @parametrize("N", (16, 2048))
    @parametrize(
        "persistent_matmul", [False, True] if has_triton_tma_device() else [False]
    )
    def test_tensorwise_scaling_acceptable_input_dims(
        self, M: int, K: int, N: int, persistent_matmul: bool, device
    ):
        # alignment requirements: K and N divisible by 16
        dtype: torch.dtype = torch.bfloat16
        use_fast_accum = True
        # xpu does not support fast_accum now
        if "xpu" in device:
            use_fast_accum = False
        dtype_float8 = torch.float8_e4m3fn
        dtype_float8 = _fix_fp8_dtype_for_rocm(dtype_float8, device)

        x = torch.randn(M, K, dtype=dtype, device=device)
        w = torch.randn(N, K, dtype=dtype, device=device)
        bias = None
        w_fp8, w_inverse_scale = _quantize_tensorwise(w, dtype_float8)
        w_t_fp8 = w_fp8.t()
        x_fp8, x_inverse_scale = _quantize_tensorwise(x, dtype_float8)

        def linear(x_fp8, x_inverse_scale, w_t_fp8, w_inverse_scale, bias):
            y = torch.nn.functional.scaled_mm(
                x_fp8,
                w_t_fp8,
                x_inverse_scale,
                ScalingType.TensorWise,
                w_inverse_scale,
                ScalingType.TensorWise,
                bias=bias,
                output_dtype=dtype,
                use_fast_accum=use_fast_accum,
            )
            return y

        y_eager = linear(
            x_fp8,
            x_inverse_scale,
            w_t_fp8,
            w_inverse_scale,
            bias,
        )

        # On gfx120x, autotuned kernels have issues with small M
        compile_mode = "max-autotune"
        if (
            torch.version.hip is not None
            and M < 16
            and torch.cuda.is_available()
            and "gfx120" in torch.cuda.get_device_properties(0).gcnArchName
        ):
            compile_mode = "default"

        with config.patch({"triton.enable_persistent_tma_matmul": persistent_matmul}):
            linear_compiled = torch.compile(
                linear, backend="inductor", mode=compile_mode
            )
            y_compiled = linear_compiled(
                x_fp8,
                x_inverse_scale,
                w_t_fp8,
                w_inverse_scale,
                bias,
            )
        self.assertEqual(y_eager.dtype, dtype)
        self.assertEqual(y_compiled.dtype, dtype)
        torch.testing.assert_close(y_eager, y_compiled, rtol=5e-2, atol=0.07)

    @onlyOn(("cuda", "xpu"))
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @torch._inductor.config.patch("emulate_precision_casts", True)
    def test_mx_fusion(self, device):
        # use a device key for library registration
        device_type = torch.device(device).type
        device_dispatch_key = "CUDA" if device_type == "cuda" else "XPU"
        # Register fake_scaled_mm custom op scoped to this test
        with torch.library._scoped_library("test_fp8", "FRAGMENT") as lib:
            # Define the op schema
            lib.define(
                "fake_scaled_mm(Tensor mat_a, Tensor mat_b, Tensor scale_a, Tensor scale_b, "
                "Tensor? bias=None, Tensor? scale_result=None, ScalarType? out_dtype=None, "
                "bool use_fast_accum=False) -> Tensor"
            )
            input_values = []

            # Register CUDA/XPU implementation
            @torch.library.impl(lib, "fake_scaled_mm", device_dispatch_key)
            def fake_scaled_mm_impl(
                mat_a,
                mat_b,
                scale_a,
                scale_b,
                bias=None,
                scale_result=None,
                out_dtype=None,
                use_fast_accum=False,
            ):
                """Software-emulated scaled_mm for testing without CUDA 12.8"""
                out_dtype = out_dtype or torch.bfloat16
                # just using add, because without real dtypes,
                # was seeing overflow/instability
                nonlocal input_values
                input_values.append((mat_a, mat_b, scale_a, scale_b))
                result = mat_a.to(torch.float32) + mat_b.to(torch.float32)
                if bias is not None:
                    result = result + bias.to(torch.float32)
                return result.to(out_dtype)

            # Register fake implementation
            @torch.library.impl(lib, "fake_scaled_mm", "Meta")
            def fake_scaled_mm_meta(
                mat_a,
                mat_b,
                scale_a,
                scale_b,
                bias=None,
                scale_result=None,
                out_dtype=None,
                use_fast_accum=False,
            ):
                """FakeTensor implementation"""
                out_dtype = out_dtype or torch.bfloat16
                M, K = mat_a.shape
                K2, N = mat_b.shape
                torch._check(
                    K == K2,
                    lambda: f"Incompatible shapes: {mat_a.shape} @ {mat_b.shape}",
                )
                return torch.empty((M, N), dtype=out_dtype, device=mat_a.device)

            def forward(
                arg0_1,
                arg1_1,
            ):
                view = torch.ops.aten.reshape.default(arg0_1, [8192, 256, 32])
                abs_1 = torch.ops.aten.abs.default(view)
                amax = torch.ops.aten.amax.default(abs_1, [-1])
                unsqueeze = torch.ops.aten.unsqueeze.default(amax, -1)
                view_1 = torch.ops.aten.view.dtype(unsqueeze, torch.int32)
                bitwise_right_shift = torch.ops.aten.bitwise_right_shift.Tensor_Scalar(
                    view_1, 23
                )
                bitwise_and = torch.ops.aten.bitwise_and.Scalar(
                    bitwise_right_shift, 255
                )
                sub = torch.ops.aten.sub.Tensor(bitwise_and, 127)
                sub_1 = torch.ops.aten.sub.Tensor(sub, 8)
                clamp_min = torch.ops.aten.clamp_min.default(sub_1, -127)
                clamp_max = torch.ops.aten.clamp_max.default(clamp_min, 128)
                add = torch.ops.aten.add.Tensor(clamp_max, 127)
                convert_element_type = torch.ops.prims.convert_element_type.default(
                    add, torch.uint8
                )
                isnan = torch.ops.aten.isnan.default(unsqueeze)
                scalar_tensor = torch.ops.aten.scalar_tensor.default(
                    255, dtype=torch.uint8, layout=torch.strided, device=device
                )
                where = torch.ops.aten.where.self(
                    isnan, scalar_tensor, convert_element_type
                )
                convert_element_type_1 = torch.ops.prims.convert_element_type.default(
                    where, torch.int32
                )
                bitwise_left_shift = torch.ops.aten.bitwise_left_shift.Tensor_Scalar(
                    convert_element_type_1, 23
                )
                view_2 = torch.ops.aten.view.dtype(bitwise_left_shift, torch.float32)
                clamp_min_1 = torch.ops.aten.clamp_min.default(
                    view_2, 1.1754943508222875e-38
                )
                div = torch.ops.aten.div.Tensor(view, clamp_min_1)
                clamp_min_2 = torch.ops.aten.clamp_min.default(div, -448.0)
                clamp_max_1 = torch.ops.aten.clamp_max.default(clamp_min_2, 448.0)
                convert_element_type_2 = torch.ops.prims.convert_element_type.default(
                    clamp_max_1, torch.float8_e4m3fn
                )
                view_3 = torch.ops.aten.reshape.default(
                    convert_element_type_2, [8192, 8192]
                )
                convert_element_type_2 = None
                view_4 = torch.ops.aten.view.dtype(where, torch.float8_e8m0fnu)
                squeeze = torch.ops.aten.squeeze.dim(view_4, -1)

                view_5 = torch.ops.aten.reshape.default(arg1_1, [8192, 256, 32])
                abs_2 = torch.ops.aten.abs.default(view_5)
                amax_1 = torch.ops.aten.amax.default(abs_2, [-1])
                unsqueeze_1 = torch.ops.aten.unsqueeze.default(amax_1, -1)
                view_6 = torch.ops.aten.view.dtype(unsqueeze_1, torch.int32)
                bitwise_right_shift_1 = (
                    torch.ops.aten.bitwise_right_shift.Tensor_Scalar(view_6, 23)
                )
                bitwise_and_1 = torch.ops.aten.bitwise_and.Scalar(
                    bitwise_right_shift_1, 255
                )
                sub_2 = torch.ops.aten.sub.Tensor(bitwise_and_1, 127)
                sub_3 = torch.ops.aten.sub.Tensor(sub_2, 8)
                clamp_min_3 = torch.ops.aten.clamp_min.default(sub_3, -127)
                clamp_max_2 = torch.ops.aten.clamp_max.default(clamp_min_3, 128)
                add_1 = torch.ops.aten.add.Tensor(clamp_max_2, 127)
                convert_element_type_3 = torch.ops.prims.convert_element_type.default(
                    add_1, torch.uint8
                )
                isnan_1 = torch.ops.aten.isnan.default(unsqueeze_1)
                unsqueeze_1 = None
                scalar_tensor_1 = torch.ops.aten.scalar_tensor.default(
                    255, dtype=torch.uint8, layout=torch.strided, device=device
                )
                where_1 = torch.ops.aten.where.self(
                    isnan_1, scalar_tensor_1, convert_element_type_3
                )
                convert_element_type_4 = torch.ops.prims.convert_element_type.default(
                    where_1, torch.int32
                )
                bitwise_left_shift_1 = torch.ops.aten.bitwise_left_shift.Tensor_Scalar(
                    convert_element_type_4, 23
                )
                convert_element_type_4 = None
                view_7 = torch.ops.aten.view.dtype(bitwise_left_shift_1, torch.float32)
                bitwise_left_shift_1 = None
                clamp_min_4 = torch.ops.aten.clamp_min.default(
                    view_7, 1.1754943508222875e-38
                )
                div_1 = torch.ops.aten.div.Tensor(view_5, clamp_min_4)
                clamp_min_5 = torch.ops.aten.clamp_min.default(div_1, -448.0)
                clamp_max_3 = torch.ops.aten.clamp_max.default(clamp_min_5, 448.0)
                convert_element_type_5 = torch.ops.prims.convert_element_type.default(
                    clamp_max_3, torch.float8_e4m3fn
                )
                view_8 = torch.ops.aten.reshape.default(
                    convert_element_type_5, [8192, 8192]
                )
                view_9 = torch.ops.aten.view.dtype(where_1, torch.float8_e8m0fnu)
                squeeze_1 = torch.ops.aten.squeeze.dim(view_9, -1)

                permute = torch.ops.aten.permute.default(view_8, [1, 0])

                view_13 = torch.ops.aten.reshape.default(squeeze, [64, 128, 64, 4])
                permute_2 = torch.ops.aten.permute.default(view_13, [0, 2, 1, 3])
                clone = torch.ops.aten.clone.default(
                    permute_2, memory_format=torch.contiguous_format
                )
                view_14 = torch.ops.aten.reshape.default(clone, [4096, 4, 32, 4])
                permute_3 = torch.ops.aten.permute.default(view_14, [0, 2, 1, 3])
                clone_1 = torch.ops.aten.clone.default(
                    permute_3, memory_format=torch.contiguous_format
                )
                view_15 = torch.ops.aten.reshape.default(clone_1, [4096, 32, 16])

                view_16 = torch.ops.aten.reshape.default(view_15, [2097152])

                view_18 = torch.ops.aten.reshape.default(squeeze_1, [64, 128, 64, 4])
                permute_5 = torch.ops.aten.permute.default(view_18, [0, 2, 1, 3])
                clone_2 = torch.ops.aten.clone.default(
                    permute_5, memory_format=torch.contiguous_format
                )
                view_19 = torch.ops.aten.reshape.default(clone_2, [4096, 4, 32, 4])
                permute_6 = torch.ops.aten.permute.default(view_19, [0, 2, 1, 3])
                clone_3 = torch.ops.aten.clone.default(
                    permute_6, memory_format=torch.contiguous_format
                )
                view_20 = torch.ops.aten.reshape.default(clone_3, [4096, 32, 16])

                view_21 = torch.ops.aten.reshape.default(view_20, [2097152])

                _scaled_mm = torch.ops.test_fp8.fake_scaled_mm.default(
                    view_3, permute, view_16, view_21, None, None, torch.float32
                )
                return (_scaled_mm,)

            # Run with largest shape
            M, K, N = 8192, 8192, 8192

            A = torch.randn(M, K, dtype=torch.float32, device=device)
            B = torch.randn(K, N, dtype=torch.float32, device=device)
            f_c = torch.compile(fullgraph=True)(forward)

            _, code = run_and_get_code(f_c, A, B)

            FileCheck().check(".run(").check(".run(").check("fake_scaled_mm").run(
                code[0]
            )

            for seed in range(5):
                input_values.clear()
                torch.manual_seed(seed)
                # without dividing, outputs get way too large
                A = torch.randn(M, K, dtype=torch.float32, device=device)
                B = torch.randn(K, N, dtype=torch.float32, device=device)

                # Uses fake_scaled_mm custom op (no CUDA 12.8 needed!)
                torch._dynamo.reset()
                torch.compile(forward)(A, B)

                torch._dynamo.reset()
                with config.patch({"loop_index_inversion_in_fusion": False}):
                    torch.compile(forward)(A, B)

                if len(input_values) != 2:
                    raise AssertionError
                for i in range(4):
                    self.assertEqual(
                        input_values[0][i],
                        input_values[1][i],
                        msg=lambda msg: f"{msg}\nidx {i} seed {seed}",
                    )

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @onlyOn(("cuda", "xpu"))
    def test_mxfp8_dtype_view_indexer_e2e(self, device):
        with (
            torch.library._scoped_library("test_fp8", "FRAGMENT") as lib,
            mock.patch.dict(inductor_lowering.lowerings),
        ):
            lib.define("dtype_view_indexing_consumer(Tensor x) -> Tensor")
            torch.library.impl(lib, "dtype_view_indexing_consumer", "CUDA")(
                lambda x: x.clone()
            )
            torch.library.impl(lib, "dtype_view_indexing_consumer", "XPU")(
                lambda x: x.clone()
            )
            torch.library.impl(lib, "dtype_view_indexing_consumer", "Meta")(
                lambda x: torch.empty_like(x)
            )

            def lowering(x):
                x.realize()
                ir.as_storage_and_layout(x.unwrap_view(), freeze=True)
                index = [
                    sympy_index_symbol_with_prefix(SymT.INDEX, i)
                    for i in range(len(x.get_size()))
                ]
                x.make_indexer()(index)
                return lowering_clone(x)

            register_lowering(
                torch.ops.test_fp8.dtype_view_indexing_consumer.default,
                type_promotion_kind=None,
            )(lowering)

            def fn(x):
                x = x.reshape(128, 4, 32)
                amax = torch.amax(torch.abs(x), -1, keepdim=True).float()
                descale = amax / torch.finfo(torch.float8_e4m3fn).max
                exponent = torch.where(
                    torch.isnan(descale),
                    torch.full((), 255, dtype=torch.uint8, device=x.device),
                    (
                        torch.clamp(torch.ceil(torch.log2(descale)), min=-127, max=127)
                        + 127
                    ).to(torch.uint8),
                )
                scale = exponent.view(torch.float8_e8m0fnu)
                return torch.ops.test_fp8.dtype_view_indexing_consumer.default(
                    scale
                ).squeeze(-1)

            x = torch.randn((128, 128), device=device, dtype=torch.bfloat16)
            expected = fn(x)
            actual = torch.compile(fn, fullgraph=True)(x)

        self.assertEqual(actual.shape, (128, 4))
        self.assertEqual(actual.dtype, torch.float8_e8m0fnu)
        self.assertEqual(actual.view(torch.uint8), expected.view(torch.uint8))

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @onlyOn(["cuda", "xpu", "cpu"])
    @parametrize("M", (1, 3, 33, 257, 1024))
    @parametrize("K", (16, 32, 1024))
    @parametrize("N", (16, 2048))
    @parametrize(
        "persistent_matmul", [False, True] if has_triton_tma_device() else [False]
    )
    def test_rowwise_scaling_acceptable_input_dims(
        self, M: int, K: int, N: int, persistent_matmul: bool, device
    ):
        dtype: torch.dtype = torch.bfloat16
        use_fast_accum = True
        # xpu does not support fast_accum now
        if "xpu" in device:
            use_fast_accum = False
        dtype_float8 = torch.float8_e4m3fn
        dtype_float8 = _fix_fp8_dtype_for_rocm(dtype_float8, device)

        x = torch.randn(M, K, dtype=dtype, device=device)
        w = torch.randn(N, K, dtype=dtype, device=device)
        bias = torch.randn(N, device=device, dtype=torch.bfloat16)

        w_fp8, w_inverse_scale = _quantize_rowwise(w, dtype_float8)
        w_t_fp8 = w_fp8.t()
        w_inverse_scale = w_inverse_scale.t()  # scale_b should be (1, N)
        x_fp8, x_inverse_scale = _quantize_rowwise(x, dtype_float8)

        def linear(x_fp8, x_inverse_scale, w_t_fp8, w_inverse_scale, bias):
            y = torch.nn.functional.scaled_mm(
                x_fp8,
                w_t_fp8,
                x_inverse_scale,
                ScalingType.RowWise,
                w_inverse_scale,
                ScalingType.RowWise,
                bias=bias,
                output_dtype=dtype,
                use_fast_accum=use_fast_accum,
            )
            return y

        y_eager = linear(
            x_fp8,
            x_inverse_scale,
            w_t_fp8,
            w_inverse_scale,
            bias,
        )

        # On gfx120x, autotuned kernels have issues with small M
        compile_mode = "max-autotune"
        if (
            torch.version.hip is not None
            and M < 16
            and torch.cuda.is_available()
            and "gfx120" in torch.cuda.get_device_properties(0).gcnArchName
        ):
            compile_mode = "default"

        with config.patch({"triton.enable_persistent_tma_matmul": persistent_matmul}):
            linear_compiled = torch.compile(
                linear, backend="inductor", mode=compile_mode
            )
            y_compiled = linear_compiled(
                x_fp8,
                x_inverse_scale,
                w_t_fp8,
                w_inverse_scale,
                bias,
            )
        self.assertEqual(y_eager.dtype, dtype)
        self.assertEqual(y_compiled.dtype, dtype)
        torch.testing.assert_close(y_eager, y_compiled, rtol=1e-2, atol=0.07)

    @onlyOn(("cuda", "xpu"))
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    def test_scaled_mm_v2_no_swizzle(self, device):
        """Regression test: _scaled_mm_v2 must not segfault when swizzle is
        omitted (empty) or explicitly set to NO_SWIZZLE."""
        from torch.nn.functional import SwizzleType

        m, k, n = 32, 64, 16
        dtype_float8 = torch.float8_e4m3fn
        dtype_float8 = _fix_fp8_dtype_for_rocm(dtype_float8, device)
        a = torch.randn(m, k, device=device, dtype=torch.bfloat16).to(dtype_float8)
        b = torch.randn(n, k, device=device, dtype=torch.bfloat16).to(dtype_float8).t()
        scale_a = torch.ones(1, device=device)
        scale_b = torch.ones(1, device=device)

        # swizzle omitted (None -> empty list in C++)
        out_no_swizzle = scaled_mm(
            a,
            b,
            scale_a=scale_a,
            scale_recipe_a=ScalingType.TensorWise,
            scale_b=scale_b,
            scale_recipe_b=ScalingType.TensorWise,
            output_dtype=torch.bfloat16,
        )
        self.assertEqual(out_no_swizzle.shape, (m, n))

        # swizzle explicitly NO_SWIZZLE
        out_explicit = scaled_mm(
            a,
            b,
            scale_a=scale_a,
            scale_recipe_a=ScalingType.TensorWise,
            swizzle_a=SwizzleType.NO_SWIZZLE,
            scale_b=scale_b,
            scale_recipe_b=ScalingType.TensorWise,
            swizzle_b=SwizzleType.NO_SWIZZLE,
            output_dtype=torch.bfloat16,
        )
        self.assertEqual(out_no_swizzle, out_explicit)

    @onlyCUDA
    @unittest.skipIf(not PLATFORM_SUPPORTS_MX_GEMM, "Not supported on non B200")
    @parametrize("strided_scales", [False, True])
    def test_scaled_mm_v2_swizzle_compile(self, device, strided_scales):
        """Swizzled scales are not supported by any inductor template; the
        lowering must fall back to the ATen kernel instead of failing compile.
        gfx950 requests SWIZZLE_32_8. gfx1250 requests SWIZZLE_128."""
        from torch.nn.functional import SwizzleType

        # SWIZZLE_32_4_4 has no ROCm scale mode. Older ROCm and other archs stay skipped.
        use_32_8 = rocm_mx_swizzle(torch.float8_e4m3fn)
        if torch.version.hip and not use_32_8:
            raise unittest.SkipTest(
                "MX FP8 block swizzle requires gfx950 or gfx1250 and ROCm 7.14"
            )
        if use_32_8 and evaluate_gfx_arch_within(["gfx1250", "gfx1250-strict"]):
            swizzle = SwizzleType.SWIZZLE_128
        elif use_32_8:
            swizzle = SwizzleType.SWIZZLE_32_8
        else:
            swizzle = SwizzleType.SWIZZLE_32_4_4

        M, K, N = 128, 128, 128
        BLOCK_SIZE = 32
        A = torch.randn(M, K, device=device).to(torch.float8_e4m3fn)
        B = torch.randn(N, K, device=device).to(torch.float8_e4m3fn)
        A_scale = (2.0 ** torch.randint(-2, 3, (M, K // BLOCK_SIZE), device=device)).to(
            torch.float8_e8m0fnu
        )
        B_scale = (2.0 ** torch.randint(-2, 3, (N, K // BLOCK_SIZE), device=device)).to(
            torch.float8_e8m0fnu
        )
        reference = (A.double() * A_scale.double().repeat_interleave(BLOCK_SIZE, 1)) @ (
            B.double() * B_scale.double().repeat_interleave(BLOCK_SIZE, 1)
        ).t()
        if use_32_8 and evaluate_gfx_arch_within(["gfx1250", "gfx1250-strict"]):
            A_scale = to_mx_swizzled_gfx1250(A_scale)
            B_scale = to_mx_swizzled_gfx1250(B_scale)
        else:
            A_scale = to_blocked(A_scale, swizzle_32_8=use_32_8)
            B_scale = to_blocked(B_scale, swizzle_32_8=use_32_8)

        def fn(A, B, A_scale, B_scale):
            return scaled_mm(
                A,
                B.t(),
                A_scale,
                ScalingType.BlockWise1x32,
                B_scale,
                ScalingType.BlockWise1x32,
                swizzle_a=swizzle,
                swizzle_b=swizzle,
                output_dtype=torch.bfloat16,
            )

        y_eager = fn(A, B, A_scale, B_scale)
        if strided_scales:

            def strided_copy(scale):
                result = torch.empty_strided(
                    scale.shape, (2,), dtype=scale.dtype, device=device
                )
                return result.copy_(scale)

            A_scale, B_scale = strided_copy(A_scale), strided_copy(B_scale)
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        y_compiled, (code,) = run_and_get_code(compiled, A, B, A_scale, B_scale)
        self.assertTrue(torch.isfinite(y_compiled).all())
        eager_error = (y_eager.double() - reference).abs()
        actual_error = (y_compiled.double() - reference).abs()
        rounding = torch.finfo(torch.bfloat16).eps * reference.abs()
        self.assertTrue(torch.all(actual_error <= eager_error + rounding + 1e-5))
        # The swizzled path must use the ATen fallback, not a generated kernel
        FileCheck().check("_scaled_mm_v2").run(code)
        with self.assertRaisesRegex((ValueError, RuntimeError), "scale_a.*elements"):
            compiled(A, B, A_scale[:-1], B_scale)

    @onlyOn(("cuda", "xpu"))
    @unittest.skipIf(not PLATFORM_SUPPORTS_MX_GEMM, "Not supported on non B200")
    def test_mx_fp8_max_autotune(self, device):
        # K must match the operands, which are eye(M)/eye(N) (i.e. 128 wide);
        # using a smaller K would size the MX 1x32 scales for fewer K-blocks
        # than the data has (XPU rejects this; CUDA only masks it via the
        # to_blocked() zero-padding below).
        if torch.version.hip and evaluate_gfx_arch_within(
            ["gfx1250", "gfx1250-strict"]
        ):
            raise unittest.SkipTest(
                "gfx1250 MX scaling requires SWIZZLE_128, which v1 _scaled_mm cannot express"
            )
        M, K, N = 128, 128, 128
        BLOCK_SIZE = 32
        dtype = torch.bfloat16
        A_ref = torch.eye(M, device=device, dtype=torch.bfloat16)
        B_ref = torch.eye(N, device=device, dtype=torch.bfloat16)
        A = A_ref.to(torch.float8_e4m3fn)
        B = B_ref.to(torch.float8_e4m3fn)
        A_scale = torch.full(
            (M, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu
        )
        B_scale = torch.full(
            (N, ceil_div(K, BLOCK_SIZE)), 1.0, device=device, dtype=torch.float8_e8m0fnu
        )
        if "cuda" in device:
            # v1 `torch._scaled_mm` below has no swizzle argument, so it only
            # accepts the default layout.
            A_scale = to_blocked(A_scale)
            B_scale = to_blocked(B_scale)
        elif "xpu" in device:
            B_scale = B_scale.t()

        def linear(A, B, A_scale, B_scale):
            y = torch._scaled_mm(
                A,
                B.t(),
                A_scale,
                B_scale,
                out_dtype=torch.bfloat16,
                use_fast_accum=False,
            )
            return y

        y_eager = linear(A, B, A_scale, B_scale)

        linear_compiled = torch.compile(linear, backend="inductor", mode="max-autotune")
        y_compiled = linear_compiled(A, B, A_scale, B_scale)
        self.assertEqual(y_eager.dtype, dtype)
        self.assertEqual(y_compiled.dtype, dtype)
        torch.testing.assert_close(y_eager, y_compiled, rtol=1e-2, atol=0.07)

    @onlyOn(("cuda", "xpu"))
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    def test_unacceptable_input_dims(self, device):
        # for compiled ops, type checking is in torch/_meta_registrations.py
        dtype: torch.dtype = torch.bfloat16
        dtype_float8 = torch.float8_e4m3fn
        dtype_float8 = _fix_fp8_dtype_for_rocm(dtype_float8, device)

        # xpu does not support fast_accum now
        use_fast_accum = True
        if "xpu" in device:
            use_fast_accum = False
        M, K, N = 64, 15, 2048  # K needs to be a multiple of 16
        x = torch.randn(M, K, dtype=dtype, device=device)
        w = torch.randn(N, K, dtype=dtype, device=device)
        bias = torch.randn(N, device=device, dtype=torch.bfloat16)
        w_fp8, w_inverse_scale = _quantize_tensorwise(w, dtype_float8)
        w_t_fp8 = w_fp8.t()

        def linear(x, w_t_fp8, w_inverse_scale, bias):
            x_fp8, x_inverse_scale = _quantize_tensorwise(x, dtype_float8)
            y = torch._scaled_mm(
                x_fp8,
                w_t_fp8,
                x_inverse_scale,
                w_inverse_scale,
                bias,
                out_dtype=dtype,
                use_fast_accum=use_fast_accum,
            )
            return y

        linear_compiled = torch.compile(linear, backend="inductor", mode="max-autotune")
        with self.assertRaises(torch._dynamo.exc.TorchRuntimeError) as cm:
            linear_compiled(
                x,
                w_t_fp8,
                w_inverse_scale,
                bias,
            )
        self.assertTrue(
            f"Expected self.size(1) to be divisible by 16, but got self.size(1)={K}"
            in str(cm.exception)
        )

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @onlyOn(["cuda", "xpu", "cpu"])
    def test_unacceptable_scale_dims_rowwise_scaling(self, device):
        dtype: torch.dtype = torch.bfloat16
        dtype_float8 = torch.float8_e4m3fn
        dtype_float8 = _fix_fp8_dtype_for_rocm(dtype_float8, device)

        M, K, N = 233, 32, 128
        x = torch.randn(M, K, dtype=dtype, device=device)
        w = torch.randn(N, K, dtype=dtype, device=device)
        bias = torch.randn(N, device=device, dtype=torch.bfloat16)
        w_fp8, w_inverse_scale = _quantize_rowwise(w, dtype_float8)
        w_t_fp8 = w_fp8.t()
        # xpu does not support fast_accum now
        use_fast_accum = True
        if "xpu" in device:
            use_fast_accum = False

        def linear(x, w_t_fp8, w_inverse_scale, bias):
            x_fp8, x_inverse_scale = _quantize_rowwise(x, dtype_float8)
            y = torch._scaled_mm(
                x_fp8,
                w_t_fp8,
                w_inverse_scale.t(),  # testing with w and x scales switched
                x_inverse_scale,
                bias,
                out_dtype=dtype,
                use_fast_accum=use_fast_accum,
            )
            return y

        linear_compiled = torch.compile(linear, backend="inductor", mode="max-autotune")
        with self.assertRaises(torch._dynamo.exc.TorchRuntimeError) as cm:
            linear_compiled(
                x,
                w_t_fp8,
                w_inverse_scale,
                bias,
            )
        self.assertTrue("Invalid scaling configuration." in str(cm.exception))


class TestE8M0ToFloat(TestCase):
    @parametrize(
        "dtype",
        (torch.float64, torch.float32, torch.float16, torch.bfloat16),
    )
    @parametrize("direct_input", (False, True))
    @onlyOn(["cpu", "cuda", "mps"])
    def test_conversion(self, device, dtype, direct_input):
        if torch.device(device).type == "mps" and dtype is torch.float64:
            raise unittest.SkipTest("MPS does not support float64")
        raw = torch.tensor(
            [0, 1, 126, 127, 128, 129, 254, 255],
            device=device,
            dtype=torch.uint8,
        )
        if direct_input:
            inp = raw.view(torch.float8_e8m0fnu)

            def fn(value):
                return value.to(dtype)

        else:
            inp = raw

            def fn(value):
                return value.view(torch.float8_e8m0fnu).to(dtype)

        expected = fn(inp)
        actual = torch.compile(fn, fullgraph=True)(inp)
        self.assertEqual(actual, expected)
        if dtype is torch.float32:
            self.assertEqual(actual.view(torch.int32), expected.view(torch.int32))

    @parametrize("direct_input", (False, True))
    @onlyOn(["cpu", "cuda", "mps"])
    def test_codegen(self, device, direct_input):
        raw = torch.tensor(
            [0, 1, 126, 127, 128, 129, 254, 255],
            device=device,
            dtype=torch.uint8,
        )
        if direct_input:
            inp = raw.view(torch.float8_e8m0fnu)

            def fn(value):
                return value.float()

        else:
            inp = raw

            def fn(value):
                return value.view(torch.float8_e8m0fnu).float()

        actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), inp)
        expected = fn(inp)
        self.assertEqual(actual.view(torch.int32), expected.view(torch.int32))

        code_str = "\n".join(code)
        self.assertIn("4194304", code_str)
        self.assertIn("2139095041", code_str)
        if torch.device(device).type == "cuda":
            self.assertIn("bitcast=True", code_str)
            self.assertNotIn("libdevice.ldexp", code_str)
        elif torch.device(device).type == "mps":
            self.assertIn("async_compile.metal", code_str)
        else:
            self.assertIn("async_compile.cpp_pybinding", code_str)
            if direct_input:
                self.assertIn("at::Float8_e8m0fnu", code_str)


class TestCvtE8M0RceilGating(TestCase):
    def test_nvidia_sm100_gate_excludes_rocm_gfx1101(self):
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=(11, 0)
            ),
            mock.patch.object(torch.version, "hip", "7.2.26015"),
        ):
            self.assertFalse(utils.is_nvidia_sm100_or_later())


@unittest.skipIf(
    not utils.is_nvidia_sm100_or_later(),
    "Requires NVIDIA SM100+ (Blackwell) for PTX instruction",
)
class TestCvtE8M0Rceil(TestCase):
    """Tests for cvt_e8m0_rceil prim with PTX lowering on NVIDIA Blackwell."""

    def test_correctness(self):
        """Test correctness for various dtypes."""

        def fn(inp):
            return inductor_prims.cvt_e8m0_rceil(inp)

        for dtype in [torch.float32, torch.bfloat16, torch.float16]:
            inp = torch.cat(
                [
                    torch.arange(-1024, 0, device="cuda", dtype=dtype),
                    torch.arange(1, 1025, device="cuda", dtype=dtype),
                ]
            )
            eager_result = fn(inp)
            compiled_result = torch.compile(fn)(inp)
            self.assertEqual(compiled_result, eager_result)

    def test_pattern_match(self):
        """Test that the log2+ceil pattern gets matched and replaced."""
        _misc_patterns_init("cuda")

        E8M0_BIAS = 127

        def fn_with_log2_pattern(inp):
            log2_val = torch.log2(inp)
            ceil_val = torch.ceil(log2_val)
            clamped = torch.clamp(ceil_val, min=-E8M0_BIAS, max=E8M0_BIAS)
            biased = clamped + E8M0_BIAS
            return biased.to(torch.uint8)

        inp = torch.tensor(
            [1.0, 2.0, 4.0, 3.0, 1.5], device="cuda", dtype=torch.float32
        )

        eager_result = fn_with_log2_pattern(inp)
        compiled_result = torch.compile(fn_with_log2_pattern)(inp)
        self.assertEqual(compiled_result, eager_result)

    def test_ptx_code_generation(self):
        """Test that PTX instruction appears in generated code."""

        def fn(inp):
            return inductor_prims.cvt_e8m0_rceil(inp)

        inp = torch.rand(32, device="cuda", dtype=torch.float32)
        compiled_fn = torch.compile(fn)
        _, code = run_and_get_code(compiled_fn, inp)

        code_str = "\n".join(code)
        self.assertIn("cvt.rp.satfinite.ue8m0x2.f32", code_str)

    def test_log2_pattern_near_power_of_two(self):
        """Values within 1 ULP above a power of 2 must ceil to the next integer.

        Software log2 may round a value like 2^e + 1 ULP down to exactly e
        (the ULP of log2's output at e is larger than the true fractional part),
        so ceil(log2(x)) would incorrectly return e instead of e+1.
        The PTX/bit-manipulation replacement must always return the correct value.
        """
        _misc_patterns_init("cuda")
        E8M0_BIAS = 127

        def fn(inp):
            log2_val = torch.log2(inp)
            ceil_val = torch.ceil(log2_val)
            clamped = torch.clamp(ceil_val, min=-E8M0_BIAS, max=E8M0_BIAS)
            biased = clamped + E8M0_BIAS
            return biased.to(torch.uint8)

        # Build values that are exactly 1 ULP above each power of 2 from 2^0..2^7.
        # For these, ceil(log2(x)) must equal the exponent + 1.
        powers = [float(2**e) for e in range(8)]
        one_ulp_above = [
            torch.nextafter(torch.tensor(p), torch.tensor(float("inf"))).item()
            for p in powers
        ]
        inp = torch.tensor(one_ulp_above, device="cuda", dtype=torch.float32)

        expected = torch.tensor(
            [E8M0_BIAS + e + 1 for e in range(8)], dtype=torch.uint8, device="cuda"
        )
        compiled_result = torch.compile(fn)(inp)
        self.assertEqual(compiled_result, expected)


@unittest.skipIf(not HAS_CUDA_AND_TRITON, "Requires CUDA + Triton")
@unittest.skipIf(
    utils.is_nvidia_sm100_or_later(),
    "Pre-NVIDIA-SM100 path: uses bit-manipulation fallback",
)
class TestE8M0Log2PatternBitManip(TestCase):
    """Tests for the e8m0_rceil_log2 pattern on pre-SM100 hardware.

    On hardware without the SM100 PTX instruction, Inductor replaces the
    software log2+ceil sequence with an equivalent IEEE 754 bit-manipulation
    that reads the biased exponent directly.  This avoids 1 ULP errors in
    software log2 near exact powers of 2 (gh-178045).
    """

    def test_pattern_fires_and_is_correct(self):
        """The log2+ceil pattern should be matched and produce correct uint8."""
        _misc_patterns_init("cuda")
        E8M0_BIAS = 127

        def fn(inp):
            log2_val = torch.log2(inp)
            ceil_val = torch.ceil(log2_val)
            clamped = torch.clamp(ceil_val, min=-E8M0_BIAS, max=E8M0_BIAS)
            biased = clamped + E8M0_BIAS
            return biased.to(torch.uint8)

        inp = torch.tensor(
            [1.0, 2.0, 4.0, 3.0, 1.5, 0.5, 0.25], device="cuda", dtype=torch.float32
        )
        eager_result = fn(inp)
        compiled_result = torch.compile(fn)(inp)
        self.assertEqual(compiled_result, eager_result)

    def test_correct_for_values_one_ulp_above_power_of_two(self):
        """Values 1 ULP above a power of 2 must produce the correct (higher) exponent.

        Software log2 for x = 2^e + 1 ULP may round to exactly e when e is
        large (the ULP of the log2 output exceeds the true fractional part).
        The bit-manipulation replacement reads the exponent field directly and
        is always correct.
        """
        E8M0_BIAS = 127

        def fn(inp):
            log2_val = torch.log2(inp)
            ceil_val = torch.ceil(log2_val)
            clamped = torch.clamp(ceil_val, min=-E8M0_BIAS, max=E8M0_BIAS)
            biased = clamped + E8M0_BIAS
            return biased.to(torch.uint8)

        powers = [float(2**e) for e in range(8)]
        one_ulp_above = [
            torch.nextafter(torch.tensor(p), torch.tensor(float("inf"))).item()
            for p in powers
        ]
        inp = torch.tensor(one_ulp_above, device="cuda", dtype=torch.float32)

        expected = torch.tensor(
            [E8M0_BIAS + e + 1 for e in range(8)], dtype=torch.uint8, device="cuda"
        )
        compiled_result = torch.compile(fn)(inp)
        self.assertEqual(compiled_result, expected)

    def test_regression_gh178045_encoding_correctness(self):
        """Regression for gh-178045: encoding must be correct for inputs near power-of-2.

        When a compiled kernel (e.g. fused GELU) produces a float value that is
        just above a power of 2 (say 2^e + 1 ULP), the software log2+ceil
        pipeline may give the WRONG result because float32 log2 rounds the
        result down to exactly e, making ceil return e instead of the correct
        e+1.  The bit-manipulation replacement always returns the correct value.

        This test specifically validates that the bit-manipulation codepath gives
        mathematically correct results for such boundary values (i.e. that it
        fixes the correctness bug distinct from the GELU input discrepancy).
        """
        E8M0_BIAS = 127

        # Craft a function that mimics what fused GELU might produce: an
        # output that is exactly 1 ULP above a series of powers of 2.
        def encode_fn(inp):
            # This is the e8m0_rceil_log2 pattern that gets rewritten
            log2_val = torch.log2(inp)
            ceil_val = torch.ceil(log2_val)
            clamped = torch.clamp(ceil_val, min=-E8M0_BIAS, max=E8M0_BIAS)
            biased = clamped + E8M0_BIAS
            return biased.to(torch.uint8)

        # For each exponent e in [0..6], the value 2^e + 1 ULP has exponent e
        # and a non-zero mantissa, so the correct e8m0 ceiling is e+1.
        # Software log2+ceil may return e for large e (the fractional part of
        # log2 becomes smaller than the ULP of log2's output at that magnitude).
        powers = [float(2**e) for e in range(7)]
        one_ulp_above = [
            torch.nextafter(torch.tensor(p), torch.tensor(float("inf"))).item()
            for p in powers
        ]
        inp = torch.tensor(one_ulp_above, device="cuda", dtype=torch.float32)

        # The correct e8m0 encoding for "1 ULP above 2^e" is E8M0_BIAS + (e+1)
        expected = torch.tensor(
            [E8M0_BIAS + e + 1 for e in range(7)], dtype=torch.uint8, device="cuda"
        )

        torch._dynamo.reset()
        compiled_result = torch.compile(encode_fn)(inp)
        self.assertEqual(
            compiled_result,
            expected,
            msg="Bit-manipulation replacement must return the correct e8m0 ceiling "
            "for values 1 ULP above a power of 2 (gh-178045 regression).",
        )


instantiate_device_type_tests(TestFP8Types, globals(), allow_xpu=True, allow_mps=True)
instantiate_device_type_tests(TestFP8Lowering, globals(), allow_xpu=True)
instantiate_device_type_tests(TestE8M0ToFloat, globals(), allow_mps=True)


if __name__ == "__main__":
    if HAS_CUDA_AND_TRITON or HAS_CPU:
        run_tests()
