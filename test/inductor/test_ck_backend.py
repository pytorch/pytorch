# Owner(s): ["module: inductor"]
import contextlib
import logging
import os
import re
import shlex
import subprocess
import tempfile
import unittest
from unittest.mock import patch


try:
    from .test_aot_inductor_utils import AOTIRunnerUtil
except ImportError:
    from test_aot_inductor_utils import AOTIRunnerUtil

import torch
from torch._inductor import config
from torch._inductor.ir import Buffer, FixedLayout
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code, try_import_ck_lib
from torch.testing import FileCheck
from torch.testing._internal.common_cuda import tf32_off
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    skipIfRocmVersionLessThan,
    subtest,
)
from torch.testing._internal.inductor_utils import (
    _quantize_rowwise,
    _quantize_tensorwise,
    HAS_CPU,
    HAS_CUDA_AND_TRITON,
)


if HAS_CUDA_AND_TRITON:
    torch.cuda.memory._set_allocator_settings("expandable_segments:False")

log = logging.getLogger(__name__)


# patch env for tests if needed
_test_env = {}


def _dtype_test_name(dtype):
    return {torch.float16: "float16", torch.bfloat16: "bfloat16"}[dtype]


_parametrize_dtype = parametrize(
    "dtype",
    (torch.float16, torch.bfloat16),
    name_fn=_dtype_test_name,
)


# A selected CK-Tile kernel embeds the CK-Tile instance name
# `ck_tile_gemm_universal_*` (see CKTileGemmOperation.name()) inside its
# async_compile.rocm block. Matching that name rather than the generic
# `async_compile.rocm(` marker is what distinguishes CK-Tile from the classic
# CKGemmTemplate, which also emits a ROCm kernel and would satisfy the marker.
_CKTILE_KERNEL_RE = re.compile(r"ck_tile_gemm_universal_")


def _assert_cktile_selected(codes):
    if not _CKTILE_KERNEL_RE.search("\n".join(codes)):
        raise AssertionError(
            "Expected a CK-Tile (ck_tile_gemm_universal_) kernel in the generated "
            "code; CK-Tile was not selected (fell back to ATen/Triton/classic-CK)."
        )


def _skip_bare_ck_on_gfx1250(test_case, backends):
    """Skip a CK-only autotune case on gfx1250.

    The classic CK instances are XDL, which gfx1250 largely does not support, so
    CK rejects them one by one at runtime ("invalid argument for gemm instance
    DeviceGemmMultiD_Xdl_CShuffle_V3<...>"). A GEMM lowering has no ATen
    fallback, so every choice ends up scoring +inf and autotune has nothing left
    to pick. Only the single-token "CK" selection is affected -- anything that
    also lists ATen still has a viable path, which is why the fallback variants
    of these same tests pass here.
    """
    if backends.upper() != "CK":
        return
    runtime_arch = torch.cuda.get_device_properties(0).gcnArchName
    if "gfx1250" in runtime_arch:
        test_case.skipTest(f"No viable classic-CK instances on {runtime_arch}")


@instantiate_parametrized_tests
class TestCKBackend(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        # The new inductor cache refresh mechanism
        # introduced with https://github.com/pytorch/pytorch/pull/122661
        # interacts badly with persistent subprocesses during
        # autotuning. So we need to disable automatic cache refresh
        # before calling setUp() on the parent class.
        old_disable_fresh_cache_envvar = os.environ.get(
            "INDUCTOR_TEST_DISABLE_FRESH_CACHE", ""
        )

        torch.random.manual_seed(1234)

        self.ck_dir, _, _, _ = try_import_ck_lib()
        if not self.ck_dir:
            raise unittest.SkipTest("Composable Kernel library is not installed")

        try:
            os.environ["INDUCTOR_TEST_DISABLE_FRESH_CACHE"] = "1"
            super().setUp()
        finally:
            os.environ["INDUCTOR_TEST_DISABLE_FRESH_CACHE"] = (
                old_disable_fresh_cache_envvar
            )

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @unittest.mock.patch.dict(os.environ, _test_env)
    @parametrize(
        "max_autotune_gemm_backends,dtype",
        (
            # CK float16 is covered by test_max_autotune_precompile_preselected
            # and test_max_autotune_addmm. Only CKTILE needs a float16 cell here.
            subtest(("CK", torch.bfloat16), name="standalone_ck"),
            subtest(("CKTILE", torch.float16), name="standalone_cktile_float16"),
            subtest(("CKTILE", torch.bfloat16), name="standalone_cktile_bfloat16"),
            subtest(("ATen,CK", torch.bfloat16), name="fallback"),
        ),
    )
    @parametrize("autotune_in_subproc", (True, False))
    @parametrize("use_aoti", (True, False))
    def test_max_autotune_precompile_matmul(
        self, max_autotune_gemm_backends, dtype, autotune_in_subproc, use_aoti
    ):
        """
        Make sure autotuning mm doesn't crash.
        """

        def mm(a, b):
            return a @ b

        tensor_options = {"device": "cuda", "dtype": dtype}

        a = torch.randn(2240, 256, **tensor_options)
        b = torch.randn(256, 2048, **tensor_options)

        if "rocm" not in dir(config):
            raise AssertionError("'rocm' not found in dir(config)")

        with (
            config.patch(
                {
                    "max_autotune": True,
                    "autotune_in_subproc": autotune_in_subproc,
                    "max_autotune_gemm_backends": max_autotune_gemm_backends,
                    "compile_threads": 16,
                    "rocm.ck_max_profiling_configs": 8,
                    "rocm.ck_tile_max_profiling_configs": 8,
                    "rocm.ck_dir": self.ck_dir,
                }
            ),
            tf32_off(),
        ):
            if use_aoti:
                Y_compiled = AOTIRunnerUtil.run(
                    model=mm,
                    example_inputs=(a, b),
                )
            else:

                @torch.compile(dynamic=False)
                def compiled_mm(x, w):
                    return mm(x, w)

                Y_compiled = compiled_mm(a, b)

            Y = mm(a=a, b=b)
            torch.testing.assert_close(Y_compiled, Y)

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @unittest.mock.patch.dict(os.environ, _test_env)
    def test_cktile_selected_smoke_mm(self):
        """
        Tier-1 smoke for the CK-Tile backend: on the runtime GPU, force the
        standalone CK-Tile backend for a small float16 mm and assert a CK-Tile
        kernel is actually selected (not ATen/Triton/classic-CK) and produces
        correct numerics. The shape (M=N=512, K=256, Row/Row/Row) is served by a
        CK-Tile instance on both gfx9 (MFMA 32x32x16) and gfx1250 (WMMA 16x16x32):
        the block tile 256x256 divides M/N and K is a multiple of both warp-tile K
        values, so a CK-Tile candidate must win when the backend works.

        Deliberately float16 (F16), not bf16: the CK-Tile ops() product previously
        tagged fp16 as "FP16" which did not match the "F16" dtype key, silently
        filtering out every fp16 CK-Tile instance. This test is the CI regression
        guard for that mismatch class -- it fails if the dtype tokens drift again.
        A bf16 test would have stayed green through the entire bug.
        """

        def mm(a, b):
            return a @ b

        tensor_options = {"device": "cuda", "dtype": torch.float16}
        a = torch.randn(512, 256, **tensor_options)
        b = torch.randn(256, 512, **tensor_options)

        if "rocm" not in dir(config):
            raise AssertionError("'rocm' not found in dir(config)")

        with (
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "CKTILE",
                    "compile_threads": 4,
                    "rocm.ck_tile_max_profiling_configs": 8,
                    "rocm.ck_dir": self.ck_dir,
                }
            ),
            tf32_off(),
        ):

            @torch.compile(dynamic=False)
            def compiled_mm(x, w):
                return mm(x, w)

            Y_compiled, codes = run_and_get_code(compiled_mm, a, b)
            _assert_cktile_selected(codes)

            Y = mm(a=a, b=b)
            torch.testing.assert_close(Y_compiled, Y)

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @unittest.mock.patch.dict(os.environ, _test_env)
    @parametrize(
        "max_autotune_gemm_backends",
        ("CK", "ATen,CK"),
        name_fn=lambda b: "standalone" if b == "CK" else "fallback",
    )
    @parametrize("autotune_in_subproc", (True,))
    def test_max_autotune_precompile_matmul_dynamic(
        self, max_autotune_gemm_backends, autotune_in_subproc
    ):
        """
        Test matmul with dynamic shapes
        """

        tensor_options = {"device": "cuda", "dtype": torch.bfloat16}

        a = torch.randn(2240, 256, **tensor_options)
        b = torch.randn(256, 2048, **tensor_options)

        torch._dynamo.mark_dynamic(a, 0)

        if "rocm" not in dir(config):
            raise AssertionError("'rocm' not found in dir(config)")

        with (
            config.patch(
                {
                    "max_autotune": True,
                    "autotune_in_subproc": autotune_in_subproc,
                    "max_autotune_gemm_backends": max_autotune_gemm_backends,
                    "compile_threads": 16,
                    "rocm.ck_max_profiling_configs": 8,
                    "rocm.ck_tile_max_profiling_configs": 8,
                    "rocm.ck_dir": self.ck_dir,
                }
            ),
            tf32_off(),
        ):

            @torch.compile(dynamic=True)
            def compiled_mm(a, b):
                return a @ b

            Y_compiled = compiled_mm(a, b)
            Y = a @ b
            torch.testing.assert_close(Y_compiled, Y)

            a1 = torch.randn(1024, 256, **tensor_options)
            Y1_compiled = compiled_mm(a1, b)
            Y1 = a1 @ b
            torch.testing.assert_close(Y1_compiled, Y1)

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @unittest.mock.patch.dict(os.environ, _test_env)
    @parametrize("num_gemms", (1, 2))
    @skipIfRocmVersionLessThan((10, 3))
    def test_max_autotune_ck_backend_cpp_wrapper(self, num_gemms):
        """
        Verify that CK GEMM templates work under JIT cpp_wrapper mode.
        ``num_gemms=2`` chains a second GEMM of a different shape so the
        wrapper has to link against multiple distinct .so files.
        """
        M, N, K = 2240, 2048, 256
        tensor_options = {"device": "cuda", "dtype": torch.bfloat16}

        class MyModel(torch.nn.Module):
            def forward(self, a, b, c):
                out = a @ b
                if num_gemms > 1:
                    out = out @ c
                return out

        model = MyModel().cuda()
        # Non-negative inputs: the num_gemms=2 case chains a second GEMM that
        # contracts over K=2048 in bf16. Signed inputs cause cancellation and
        # near-zero outputs whose relative error against eager's separately
        # rounded bf16 result explodes; rand() keeps outputs well-conditioned so
        # the default assert_close tolerance stays meaningful.
        a = torch.rand(M, K, **tensor_options)
        b = torch.rand(K, N, **tensor_options)
        c = torch.rand(N, N // 2, **tensor_options)
        expected = model(a, b, c)

        if "rocm" not in dir(config):
            raise AssertionError("'rocm' not found in dir(config)")

        with (
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "CK",
                    "compile_threads": 2,
                    "rocm.ck_max_profiling_configs": 2,
                    "rocm.ck_dir": self.ck_dir,
                    "cpp_wrapper": True,
                }
            ),
            tf32_off(),
        ):
            from torch._inductor.utils import run_and_get_code

            compiled = torch.compile(model, fullgraph=True)
            actual, codes = run_and_get_code(compiled, a, b, c)
            torch.testing.assert_close(actual, expected)
            # JIT path must call the bare extern "C" symbol, not via the
            # AOT-only `kernels.` member.
            FileCheck().check("rocm_").check_not("kernels.rocm_").run(codes[0])

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @unittest.mock.patch.dict(os.environ, _test_env)
    @parametrize(
        "max_autotune_gemm_backends",
        ("CK", "ATen,CK"),
        name_fn=lambda b: "standalone" if b == "CK" else "fallback",
    )
    def test_max_autotune_precompile_preselected(self, max_autotune_gemm_backends):
        """
        End to end test for picking preselected ck instances
        """

        def mm(a, b):
            return a @ b

        tensor_options = {"device": "cuda", "dtype": torch.float16}

        a = torch.randn(2240, 256, **tensor_options)
        b = torch.randn(2048, 256, **tensor_options).transpose(0, 1)

        if "rocm" not in dir(config):
            raise AssertionError("'rocm' not found in dir(config)")

        with (
            config.patch(
                {
                    "max_autotune": True,
                    "autotune_in_subproc": True,
                    "max_autotune_gemm_backends": max_autotune_gemm_backends,
                    "compile_threads": 12,
                    "rocm.ck_dir": self.ck_dir,
                    "rocm.use_preselected_instances": True,
                }
            ),
            tf32_off(),
        ):
            Y_compiled = torch.compile(mm, dynamic=False)(a, b)
            Y = mm(a, b)
            torch.testing.assert_close(Y_compiled, Y)

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @unittest.mock.patch.dict(os.environ, _test_env)
    @parametrize("max_autotune_gemm_backends", ("Aten,CK",))
    def test_max_autotune_precompile_non_contiguous(self, max_autotune_gemm_backends):
        """
        Make sure the matmul with non-contiguous inputs can fallback
        """

        tensor_options = {"device": "cuda", "dtype": torch.float16}

        a = torch.empty_strided((50257, 32768), (1, 50304), **tensor_options)
        b = torch.empty_strided((32768, 768), (768, 1), **tensor_options)

        if "rocm" not in dir(config):
            raise AssertionError("'rocm' not found in dir(config)")

        with (
            config.patch(
                {
                    "max_autotune": True,
                    "autotune_in_subproc": True,
                    "max_autotune_gemm_backends": max_autotune_gemm_backends,
                    "compile_threads": 16,
                    "rocm.ck_dir": self.ck_dir,
                    "rocm.ck_max_profiling_configs": 8,
                    "rocm.ck_tile_max_profiling_configs": 8,
                }
            ),
            tf32_off(),
        ):

            @torch.compile(dynamic=False)
            def mm(a, b):
                return a @ b

            Y_compiled = mm(a, b)
            Y_eager = a @ b
            torch.testing.assert_close(Y_compiled, Y_eager, equal_nan=True)

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @unittest.mock.patch.dict(os.environ, _test_env)
    @parametrize(
        "max_autotune_gemm_backends",
        ("CK", "ATen,CK"),
        name_fn=lambda b: "standalone" if b == "CK" else "fallback",
    )
    @parametrize(
        "x_shape",
        ([4096, 2048], [2048], [4096, 1]),
        name_fn=lambda x_shape: f"x_shape_{'x'.join(map(str, x_shape))}",
    )
    @_parametrize_dtype
    def test_max_autotune_addmm(self, max_autotune_gemm_backends, x_shape, dtype):
        _skip_bare_ck_on_gfx1250(self, max_autotune_gemm_backends)
        m, k, n = 4096, 224, 2048
        alpha, beta = 1.0, 1.0

        tensor_options = {"device": "cuda", "dtype": dtype}
        x = torch.ones(x_shape, **tensor_options)
        a = torch.randn(m, k, **tensor_options)
        b = torch.randn(k, n, **tensor_options)

        if "rocm" not in dir(config):
            raise AssertionError("'rocm' not found in dir(config)")

        with (
            config.patch(
                {
                    "max_autotune": True,
                    "autotune_in_subproc": True,
                    "max_autotune_gemm_backends": max_autotune_gemm_backends,
                    "compile_threads": 2,
                    "rocm.ck_dir": self.ck_dir,
                    "rocm.ck_max_profiling_configs": 2,
                }
            ),
            tf32_off(),
        ):

            @torch.compile(dynamic=False)
            def addmm(x, a, b, alpha, beta):
                return torch.addmm(x, a, b, alpha=alpha, beta=beta)

            Y_compiled = addmm(x, a, b, alpha, beta)
            Y_eager = torch.addmm(x, a, b, alpha=alpha, beta=beta)

            torch.testing.assert_close(Y_compiled, Y_eager)

    @unittest.skip(
        "FIXME(tenpercent): kernel compilation errors on gfx942 as of 09/01/25"
    )
    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @unittest.mock.patch.dict(os.environ, _test_env)
    @parametrize(
        "max_autotune_gemm_backends",
        ("CK", "ATen,CK"),
        name_fn=lambda b: "standalone" if b == "CK" else "fallback",
    )
    @parametrize("quantize_type", ("tensorwise", "rowwise"))
    @parametrize("has_bias", (True, False))
    def test_max_autotune_scaled_mm(
        self, max_autotune_gemm_backends, quantize_type, has_bias
    ):
        use_fast_accum = False
        runtime_arch = torch.cuda.get_device_properties(0).gcnArchName
        if "gfx94" not in runtime_arch and "gfx95" not in runtime_arch:
            self.skipTest(f"Unsupported arch {runtime_arch}")
        # output dtype
        dtype = torch.bfloat16
        tensor_options = {"device": "cuda", "dtype": dtype}

        M = 2240
        N = 2048
        K = 256

        x = torch.randn(M, K, **tensor_options)
        w = torch.randn(N, K, **tensor_options)

        bias = None
        if has_bias:
            bias = torch.randn(N, **tensor_options)

        dtype_float8 = (
            torch.float8_e4m3fnuz if "gfx94" in runtime_arch else torch.float8_e4m3fn
        )

        f_quantize = (
            _quantize_tensorwise if quantize_type == "tensorwise" else _quantize_rowwise
        )

        # quantize weight (prior to inference)
        w_fp8, w_inverse_scale = f_quantize(w, dtype_float8)
        w_t_fp8 = w_fp8.t()
        w_inverse_scale_t = w_inverse_scale.t()

        # quantize input x
        x_fp8, x_inverse_scale = f_quantize(x, dtype_float8)

        if "rocm" not in dir(config):
            raise AssertionError("'rocm' not found in dir(config)")

        def linear(x_fp8, x_inverse_scale, w_t_fp8, w_inverse_scale, bias):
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

        y_eager = linear(
            x_fp8,
            x_inverse_scale,
            w_t_fp8,
            w_inverse_scale_t,
            bias,
        )

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": max_autotune_gemm_backends,
                "compile_threads": 24,
                "rocm.ck_max_profiling_configs": 24,
                "rocm.ck_dir": self.ck_dir,
            }
        ):
            linear_compiled = torch.compile(
                linear, backend="inductor", mode="max-autotune"
            )
            y_compiled = linear_compiled(
                x_fp8,
                x_inverse_scale,
                w_t_fp8,
                w_inverse_scale_t,
                bias,
            )
            self.assertEqual(y_eager.dtype, dtype)
            self.assertEqual(y_compiled.dtype, dtype)

            torch.testing.assert_close(y_eager, y_compiled, rtol=1e-2, atol=0.05)

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @unittest.mock.patch.dict(
        os.environ,
        {**_test_env, "PYTORCH_MIOPEN_SUGGEST_NHWC": "1"},
    )
    @parametrize(
        "max_autotune_conv_backends",
        ("CK", "ATEN,CK"),
        name_fn=lambda b: "standalone" if b == "CK" else "fallback",
    )
    def test_max_autotune_conv2d(self, max_autotune_conv_backends):
        _skip_bare_ck_on_gfx1250(self, max_autotune_conv_backends)
        tensor_options = {"device": "cuda", "dtype": torch.float32}

        x = torch.randn(1, 8, 224, 224, **tensor_options)
        w = torch.randn(64, 8, 7, 7, **tensor_options)
        x_cl = x.to(memory_format=torch.channels_last)
        w_cl = w.to(memory_format=torch.channels_last)

        if "rocm" not in dir(config):
            raise AssertionError("'rocm' not found in dir(config)")

        with (
            config.patch(
                {
                    "max_autotune": True,
                    "autotune_in_subproc": False,
                    "max_autotune_conv_backends": max_autotune_conv_backends,
                    "compile_threads": 4,
                    "rocm.ck_dir": self.ck_dir,
                    "rocm.ck_max_profiling_configs": 4,
                }
            ),
            tf32_off(),
        ):

            @torch.compile(dynamic=False)
            def conv2d(x, w):
                return torch.conv2d(x, w)

            Y_eager = torch.conv2d(x_cl, w_cl)
            Y_compiled = conv2d(x_cl, w_cl)

            torch.testing.assert_close(Y_compiled, Y_eager, atol=2e-4, rtol=2e-4)

    @contextlib.contextmanager
    def _offered_ck_conv_ops(self):
        """Collects every CK conv instance offered to autotuning in the block."""
        from torch._inductor.codegen.rocm.ck_conv_template import (
            CKGroupedConvFwdTemplate,
        )

        offered: list = []
        original_gen_ops = CKGroupedConvFwdTemplate.gen_ops

        def gen_ops(template):
            ops = original_gen_ops(template)
            offered.extend(ops)
            return ops

        with patch.object(CKGroupedConvFwdTemplate, "gen_ops", gen_ops):
            yield offered

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @unittest.mock.patch.dict(
        os.environ,
        {**_test_env, "PYTORCH_MIOPEN_SUGGEST_NHWC": "1"},
    )
    @parametrize(
        "max_autotune_conv_backends",
        ("CK", "ATEN,CK"),
        name_fn=lambda b: "standalone" if b == "CK" else "fallback",
    )
    @parametrize(
        "conv_params",
        (((3, 3, 3), 1, 0, 1), ((3, 5, 7), 2, 1, 3)),
        name_fn=lambda p: "default" if p[1:] == (1, 0, 1) else "strided",
    )
    def test_max_autotune_conv3d(self, max_autotune_conv_backends, conv_params):
        """
        ck4inductor ships only 2D instances; CKGroupedConvFwdTemplate re-stamps
        the channels-last arm of those for 3D. The strided case uses a
        non-cubic filter and non-default stride/padding/dilation so the spatial
        size args cannot be permuted or sourced from the wrong field unnoticed.
        """
        kernel_size, stride, padding, dilation = conv_params
        tensor_options = {"device": "cuda", "dtype": torch.float32}

        x = torch.randn(1, 8, 32, 64, 64, **tensor_options).to(
            memory_format=torch.channels_last_3d
        )
        w = torch.randn(64, 8, *kernel_size, **tensor_options).to(
            memory_format=torch.channels_last_3d
        )

        if "rocm" not in dir(config):
            raise AssertionError("'rocm' not found in dir(config)")

        with (
            config.patch(
                {
                    "max_autotune": True,
                    "autotune_in_subproc": False,
                    "max_autotune_conv_backends": max_autotune_conv_backends,
                    "compile_threads": 4,
                    # a warm FX graph cache skips the lowering, so nothing is offered
                    "fx_graph_cache": False,
                    "rocm.ck_dir": self.ck_dir,
                    "rocm.ck_max_profiling_configs": 4,
                }
            ),
            tf32_off(),
        ):

            @torch.compile(dynamic=False)
            def conv3d(x, w):
                return torch.conv3d(
                    x, w, stride=stride, padding=padding, dilation=dilation
                )

            Y_eager = torch.conv3d(
                x, w, stride=stride, padding=padding, dilation=dilation
            )
            with self._offered_ck_conv_ops() as offered:
                Y_compiled, codes = run_and_get_code(conv3d, x, w)

            torch.testing.assert_close(Y_compiled, Y_eager, atol=2e-4, rtol=2e-4)

            # ATen can win the benchmark in fallback mode, so assert CK was
            # offered rather than that it was selected.
            self.assertGreater(len(offered), 0)
            if max_autotune_conv_backends == "CK":
                FileCheck().check("async_compile.rocm").run(codes[0])

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @unittest.mock.patch.dict(
        os.environ, {**_test_env, "PYTORCH_MIOPEN_SUGGEST_NHWC": "1"}
    )
    @parametrize("case", ("contiguous_3d", "grouped_2d", "grouped_3d"))
    def test_max_autotune_conv_skips_ck(self, case):
        """
        Shapes CK must decline: contiguous 3D (only the channels-last arm is
        re-stamped for 3D) and grouped at either rank (size_args passes total
        channel counts where CK expects per-group; silently wrong at rank 2).

        Asserts no CK instance was *offered* -- checking the output alone also
        passes when CK was offered but lost the benchmark. The instance library
        is checked non-empty and the FX graph cache disabled so the assertion
        cannot pass vacuously.
        """
        from torch._inductor.codegen.rocm.ck_conv_template import gen_conv_ops_library

        self.assertGreater(len(gen_conv_ops_library()), 0)
        tensor_options = {"device": "cuda", "dtype": torch.float32}
        groups = 2 if case.startswith("grouped") else 1
        conv = torch.conv2d if case == "grouped_2d" else torch.conv3d

        if case == "grouped_2d":
            x = torch.randn(1, 64, 32, 32, **tensor_options)
            w = torch.randn(64, 64 // groups, 3, 3, **tensor_options)
            x = x.to(memory_format=torch.channels_last)
            w = w.to(memory_format=torch.channels_last)
        else:
            x = torch.randn(1, 8, 32, 64, 64, **tensor_options)
            w = torch.randn(64, 8 // groups, 3, 3, 3, **tensor_options)
            if case == "grouped_3d":
                x = x.to(memory_format=torch.channels_last_3d)
                w = w.to(memory_format=torch.channels_last_3d)

        with (
            config.patch(
                {
                    "max_autotune": True,
                    "autotune_in_subproc": False,
                    "max_autotune_conv_backends": "ATEN,CK",
                    "compile_threads": 4,
                    "fx_graph_cache": False,
                    "rocm.ck_dir": self.ck_dir,
                    "rocm.ck_max_profiling_configs": 4,
                }
            ),
            tf32_off(),
        ):

            @torch.compile(dynamic=False)
            def conv_fn(x, w):
                return conv(x, w, groups=groups)

            Y_eager = conv(x, w, groups=groups)
            with self._offered_ck_conv_ops() as offered:
                Y_compiled = conv_fn(x, w)

            self.assertEqual(offered, [])
            torch.testing.assert_close(Y_compiled, Y_eager, atol=2e-4, rtol=2e-4)

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @unittest.mock.patch.dict(
        os.environ,
        {**_test_env, "PYTORCH_MIOPEN_SUGGEST_NHWC": "1"},
    )
    def test_max_autotune_conv_transpose2d_skips_forward_ck(self):
        tensor_options = {"device": "cuda", "dtype": torch.float32}
        x = torch.randn(1, 64, 32, 32, **tensor_options).to(
            memory_format=torch.channels_last
        )
        w = torch.randn(64, 64, 3, 3, **tensor_options).to(
            memory_format=torch.channels_last
        )

        with (
            config.patch(
                {
                    "max_autotune": True,
                    "autotune_in_subproc": False,
                    "max_autotune_conv_backends": "CK",
                    "compile_threads": 4,
                    "rocm.ck_dir": self.ck_dir,
                    "rocm.ck_max_profiling_configs": 4,
                }
            ),
            tf32_off(),
        ):

            @torch.compile(dynamic=False)
            def conv_transpose2d(x, w):
                return torch.conv_transpose2d(x, w, stride=1, padding=1)

            y_eager = torch.conv_transpose2d(x, w, stride=1, padding=1)
            y_compiled, codes = run_and_get_code(conv_transpose2d, x, w)

            self.assertFalse(any("async_compile.rocm" in c for c in codes))
            torch.testing.assert_close(y_compiled, y_eager, atol=2e-4, rtol=2e-4)

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @unittest.mock.patch.dict(os.environ, _test_env)
    @parametrize(
        "max_autotune_gemm_backends",
        ("CK", "ATen,CK"),
        name_fn=lambda b: "standalone" if b == "CK" else "fallback",
    )
    def test_max_autotune_precompile_bmm(
        self,
        max_autotune_gemm_backends,
    ):
        """
        Test gemm-max-autotune torch.bmm with CK backend
        """
        _skip_bare_ck_on_gfx1250(self, max_autotune_gemm_backends)

        def bmm(a, b):
            return torch.bmm(a, b)

        tensor_options = {"device": "cuda", "dtype": torch.bfloat16}

        a = torch.randn(16, 2240, 256, **tensor_options)
        b = torch.randn(16, 2048, 256, **tensor_options).transpose(1, 2)

        if "rocm" not in dir(config):
            raise AssertionError("'rocm' not found in dir(config)")

        with (
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": max_autotune_gemm_backends,
                    "compile_threads": 2,
                    "rocm.ck_max_profiling_configs": 2,
                    "rocm.ck_dir": self.ck_dir,
                }
            ),
            tf32_off(),
        ):

            @torch.compile(dynamic=False)
            def compiled_bmm(x, w):
                return bmm(x, w)

            Y_compiled = compiled_bmm(a, b)

            Y_eager = bmm(a=a, b=b)
            torch.testing.assert_close(Y_compiled, Y_eager)


_LEGACY_PIPELINE_HEADER = """
template <typename ADataType_,
          typename BDataType_,
          typename CDataType_,
          typename BlockGemmShape_,
          typename Traits_,
          GemmPipelineScheduler Scheduler_ = GemmPipelineScheduler::Intrawave,
          bool HasHotLoop_                 = true,
          TailNumber TailNum_              = TailNumber::Full,
          typename ComputeDataType_        = ADataType_,
          bool FixedVectorSize_            = false,
          index_t VectorSizeA_             = 1,
          index_t VectorSizeB_             = 1>
struct UniversalGemmPipelineProblem
{
};
"""

_V2_PIPELINE_HEADER = """
template <typename AsDataType_,
          typename BsDataType_,
          typename EDataType_,
          typename BlockGemmShape_,
          typename Traits_,
          GemmPipelineScheduler Scheduler_ = GemmPipelineScheduler::Intrawave,
          typename AElementWise_           = ck_tile::element_wise::PassThrough,
          typename BElementWise_           = ck_tile::element_wise::PassThrough,
          typename AComputeDataType_       = AsDataType_,
          typename BComputeDataType_       = BsDataType_,
          bool FixedVectorSize_            = false,
          index_t VectorSizeA_             = 1,
          index_t VectorSizeB_             = 1>
struct UniversalGemmPipelineProblem
{
};
"""


@instantiate_parametrized_tests
@unittest.skipIf(not torch.version.hip, "ROCM only")
class TestCKTileUniversalGemmTemplate(TestCase):
    hw_classification = HardwareClassification.CUDA

    _MODULE = "torch._inductor.codegen.rocm.ck_tile_universal_gemm_template"

    def setUp(self):
        super().setUp()
        from torch._inductor.codegen.rocm import ck_tile_universal_gemm_template

        self._ck_tile = ck_tile_universal_gemm_template
        # _ck_tile_universal_gemm_v2_api is functools.cache'd on the search path.
        self._ck_tile._ck_tile_universal_gemm_v2_api.cache_clear()

    def _make_template(self, m=2048, n=2048, k=2048, *, dtype):
        device = torch.device("cuda")
        X = Buffer(name="X", layout=FixedLayout(device, dtype, [m, k]))
        W = Buffer(name="W", layout=FixedLayout(device, dtype, [k, n]))
        return self._ck_tile.CKTileGemmTemplate(
            [X, W], FixedLayout(device, dtype, [m, n])
        )

    def _find_ck_tile_op(self, pipeline="CompV3", epilogue="Default", *, dtype):
        ck_dtype = self._ck_tile.CKTileGemmTemplate._TORCH_DTYPE_TO_CK[dtype]
        for op in self._ck_tile.ops():
            if (
                (op.pipeline, op.epilogue) == (pipeline, epilogue)
                and (op.layout_a, op.layout_b, op.layout_c) == ("Row", "Row", "Row")
                and op.datatype_a == ck_dtype
            ):
                return op
        raise AssertionError(f"no CK-Tile gemm op for {pipeline=} {epilogue=}")

    def _compile_ck_tile_source(self, source: str, arch: str | None = None) -> None:
        from torch._inductor.codegen.rocm.compile_command import rocm_compile_command

        if arch is None:
            if not torch.cuda.is_available():
                raise unittest.SkipTest("ROCm device required to select --offload-arch")
            arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]

        with tempfile.TemporaryDirectory() as tmp_dir:
            src_path = os.path.join(tmp_dir, "instance.hip")
            with open(src_path, "w") as f:
                f.write(source)
            with config.patch({"rocm.arch": [arch]}):
                cmd = rocm_compile_command(
                    [src_path],
                    os.path.join(tmp_dir, "instance.o"),
                    "o",
                    ["-fsyntax-only"],
                )
            result = subprocess.run(
                shlex.split(cmd), capture_output=True, text=True, check=False
            )
        if result.returncode != 0:
            self.fail(f"{cmd}\n{result.stdout}\n{result.stderr}")

    def _write_pipeline_header(self, include_root: str, body: str) -> None:
        header_dir = os.path.join(
            include_root,
            "include",
            os.path.dirname(self._ck_tile._CK_TILE_PIPELINE_PROBLEM_HEADER),
        )
        os.makedirs(header_dir, exist_ok=True)
        with open(
            os.path.join(
                header_dir,
                os.path.basename(self._ck_tile._CK_TILE_PIPELINE_PROBLEM_HEADER),
            ),
            "w",
        ) as f:
            f.write(body)

    @contextlib.contextmanager
    def _probe_env(self, rocm_home_header=None, ck_dir_header=None):
        """
        A fake ROCm install plus an empty CK directory, so that the header the
        probe picks is determined by the test rather than by the environment.
        """
        with (
            tempfile.TemporaryDirectory() as rocm_home,
            tempfile.TemporaryDirectory() as ck_dir,
        ):
            if rocm_home_header is not None:
                self._write_pipeline_header(rocm_home, rocm_home_header)
            if ck_dir_header is not None:
                self._write_pipeline_header(ck_dir, ck_dir_header)
            with config.patch({"rocm.ck_dir": ck_dir}):
                yield rocm_home

    def _probe(self, rocm_home):
        return self._ck_tile._ck_tile_universal_gemm_v2_api(
            rocm_home, config.rocm.ck_dir
        )

    def test_header_probe_legacy_api(self):
        with self._probe_env(rocm_home_header=_LEGACY_PIPELINE_HEADER) as rocm_home:
            self.assertFalse(self._probe(rocm_home))

    def test_header_probe_v2_api(self):
        with self._probe_env(rocm_home_header=_V2_PIPELINE_HEADER) as rocm_home:
            self.assertTrue(self._probe(rocm_home))

    def test_header_probe_prefers_ck_dir_over_rocm_home(self):
        """
        The compiler searches the CK directory before $ROCM_HOME, so the probe
        has to resolve the header the same way.
        """
        with self._probe_env(
            rocm_home_header=_LEGACY_PIPELINE_HEADER,
            ck_dir_header=_V2_PIPELINE_HEADER,
        ) as rocm_home:
            self.assertTrue(self._probe(rocm_home))

    def test_header_probe_on_installed_header(self):
        """
        The synthetic headers above cannot catch the probe silently failing to
        classify the real thing, which is how this shipped broken once already.
        """
        header_path = self._ck_tile._find_ck_tile_header(
            config.rocm.rocm_home, config.rocm.ck_dir
        )
        if header_path is None:
            raise unittest.SkipTest("ck_tile headers are not installed")
        with open(header_path) as f:
            header_text = f.read()
        self.assertIsNotNone(
            self._ck_tile._header_has_v2_universal_gemm_pipeline(header_text),
            f"could not classify the universal GEMM API in {header_path}",
        )

    def test_header_probe_handles_long_template_clause(self):
        padding = "".join(f"          typename Unused{i}_ = void,\n" for i in range(64))
        header_text = _V2_PIPELINE_HEADER.replace(
            "          typename AElementWise_",
            padding + "          typename AElementWise_",
        )
        self.assertTrue(
            self._ck_tile._header_has_v2_universal_gemm_pipeline(header_text)
        )

    def test_header_probe_does_not_use_later_flatmm_signature(self):
        header_text = """
template <typename AsDataType_,
          typename BsDataType_,
          typename EDataType_,
          typename BlockGemmShape_,
          typename Traits_,
          GemmPipelineScheduler Scheduler_ = GemmPipelineScheduler::Intrawave,
          typename AElementWise_           = ck_tile::element_wise::PassThrough,
          typename BElementWise_           = ck_tile::element_wise::PassThrough>
struct UniversalGemmPipelineProblem
{
};

template <typename ADataType_,
          typename BDataType_,
          typename CDataType_,
          typename BlockGemmShape_,
          typename Traits_,
          GemmPipelineScheduler Scheduler_ = GemmPipelineScheduler::Intrawave,
          bool HasHotLoop_                 = true,
          TailNumber TailNum_              = TailNumber::Full>
struct FlatmmPipelineProblem
{
};
"""
        self.assertTrue(
            self._ck_tile._header_has_v2_universal_gemm_pipeline(header_text)
        )

    @patch(f"{_MODULE}.torch.version.hip", "7.14.0")
    def test_header_probe_fallback_v2_when_header_missing(self):
        with self._probe_env() as rocm_home:
            self.assertTrue(self._probe(rocm_home))

    @patch(f"{_MODULE}.torch.version.hip", "7.2.0")
    def test_header_probe_fallback_v1_when_header_missing(self):
        with self._probe_env() as rocm_home:
            self.assertFalse(self._probe(rocm_home))

    @patch(f"{_MODULE}.torch.version.hip", "7.14.0")
    def test_header_probe_fallback_v2_when_header_unrecognized(self):
        header = "struct UniversalGemmPipelineProblem\n{\n};\n"
        with self._probe_env(rocm_home_header=header) as rocm_home:
            self.assertTrue(self._probe(rocm_home))

    @patch(f"{_MODULE}.torch.version.hip", "7.rc1")
    def test_header_probe_fallback_tolerates_malformed_hip_version(self):
        with self._probe_env() as rocm_home:
            self.assertFalse(self._probe(rocm_home))

    def test_ops_dtype_labels_agree_with_maps(self):
        template_cls = self._ck_tile.CKTileGemmTemplate
        globals_src = self._make_template(dtype=torch.float16).globals().getvalue()
        cpp_aliases = set(re.findall(r"using (\w+) =", globals_src))
        labels = {
            dt
            for op in self._ck_tile.ops()
            for dt in (op.datatype_a, op.datatype_b, op.datatype_c)
        }
        self.assertTrue(labels)
        self.assertEqual(labels, set(self._ck_tile.GEMM_DTYPES))
        # emit_ck_instance splices these labels into `using ADataType = ...;`, so a
        # label without a rendered alias produces HIP that does not compile.
        self.assertLessEqual(labels, cpp_aliases)
        self.assertLessEqual(labels, set(template_cls.ck_dtype_to_size))

    @_parametrize_dtype
    @parametrize("epilogue", ("Default", "CShuffle"))
    def test_emit_v1_legacy_instance(self, dtype, epilogue):
        code = self._make_template(dtype=dtype).emit_ck_instance(
            self._find_ck_tile_op(epilogue=epilogue, dtype=dtype), use_v2_api=False
        )
        self.assertIn("has_hot_loop_v", code)
        # "GemmPipelineProblem" alone would also match "UniversalGemmPipelineProblem",
        # which both API variants emit.
        self.assertIn("ck_tile::GemmPipelineProblem<", code)
        self.assertIn("BaseGemmPipeline", code)

    @_parametrize_dtype
    @parametrize("epilogue", ("Default", "CShuffle"))
    def test_emit_v2_simplified_instance(self, dtype, epilogue):
        code = self._make_template(dtype=dtype).emit_ck_instance(
            self._find_ck_tile_op(epilogue=epilogue, dtype=dtype), use_v2_api=True
        )
        self.assertNotIn("has_hot_loop_v", code)
        self.assertNotIn("BaseGemmPipeline", code)
        self.assertIn(
            "using Kernel = ck_tile::GemmKernel<TilePartitioner, GemmPipeline, GemmEpilogue>;",
            code,
        )

    def test_kernel_launch_v1_has_tail_handler(self):
        tmpl = self._ck_tile.CKTileGemmTemplate
        code = tmpl._template_from_string(tmpl.gemm_kernel_launch).render(
            instance_namespace="test_ns", use_v2_api=False
        )
        self.assertIn("BaseGemmPipeline::TailHandler", code)
        self.assertIn("has_hot_loop_v", code)

    def test_kernel_launch_v2_no_tail_handler(self):
        tmpl = self._ck_tile.CKTileGemmTemplate
        code = tmpl._template_from_string(tmpl.gemm_kernel_launch).render(
            instance_namespace="test_ns", use_v2_api=True
        )
        self.assertNotIn("TailHandler", code)
        self.assertNotIn("BaseGemmPipeline", code)
        self.assertIn("Kernel::GridSize", code)

    @_parametrize_dtype
    @parametrize("use_v2_api", (True, False))
    def test_cshuffle_epilogue_offered_only_with_v2_api(self, dtype, use_v2_api):
        """
        Pre-change ck_tile cannot compile the CShuffle epilogue we emit, so those
        instances must not reach autotuning and burn a compile each.
        """
        template = self._make_template(dtype=dtype)
        with (
            config.patch({"rocm.ck_tile_max_profiling_configs": None}),
            patch.object(
                self._ck_tile,
                "_ck_tile_universal_gemm_v2_api",
                lambda *_: use_v2_api,
            ),
        ):
            epilogues = {op.epilogue for op in template.gen_ops()}
        self.assertIn("Default", epilogues)
        self.assertEqual("CShuffle" in epilogues, use_v2_api)

    @_parametrize_dtype
    @parametrize("pipeline", ("CompV3", "CompV4", "Mem"))
    @parametrize("epilogue", ("Default", "CShuffle"))
    def test_offered_instance_compiles(self, dtype, epilogue, pipeline):
        """
        Every instance filter_op accepts must compile against the ck_tile headers
        installed on this host, whichever universal GEMM API they expose.
        """
        rocm = config.rocm
        if self._ck_tile._find_ck_tile_header(rocm.rocm_home, rocm.ck_dir) is None:
            raise unittest.SkipTest("ck_tile headers are not installed")
        template = self._make_template(dtype=dtype)
        op = self._find_ck_tile_op(pipeline=pipeline, epilogue=epilogue, dtype=dtype)
        if template.filter_op(op) is None:
            raise unittest.SkipTest(f"{pipeline}/{epilogue} not offered on this ROCm")
        use_v2_api = self._probe(config.rocm.rocm_home)
        self._compile_ck_tile_source(
            "\n".join(
                [
                    template.header().getvalue(),
                    template.globals().getvalue(),
                    template.emit_ck_instance(op, use_v2_api=use_v2_api),
                ]
            )
        )

    @_parametrize_dtype
    @parametrize("arch", ("gfx942", "gfx950", "gfx1250"))
    def test_offered_instance_compiles_for_arch(self, dtype, arch):
        """
        The warp tile is chosen from the compile target, so an instance must
        compile for an arch other than the one this test runs on.

        This is what catches emitting source for one arch while compiling it for
        another: gfx1250 needs a 16x16 WMMA warp tile, and rendering that shape
        into a gfx9 compile (or the reverse) leaves the warp GEMM unresolved.
        Driving the arch through config.rocm.arch rather than the runtime device
        is the only way to cover the target that is not under the test.
        """
        rocm = config.rocm
        if self._ck_tile._find_ck_tile_header(rocm.rocm_home, rocm.ck_dir) is None:
            raise unittest.SkipTest("ck_tile headers are not installed")

        with config.patch({"rocm.arch": [arch]}):
            template = self._make_template(dtype=dtype)
            ops = template.gen_ops()
            if not ops:
                raise unittest.SkipTest(f"no instance offered for {arch}")
            # One instance per distinct block tile. Compiling only ops[0] builds
            # whichever tile happens to sort first and leaves every other tile
            # in the arch's set unbuilt.
            by_tile: dict[tuple[int, int, int], object] = {}
            for candidate in ops:
                by_tile.setdefault(
                    (candidate.tile_m, candidate.tile_n, candidate.tile_k), candidate
                )
            selected = list(by_tile.values())
            expected = (16, 16) if arch == "gfx1250" else (32, 32)
            sources = []
            for op in selected:
                self.assertEqual((op.warp_tile_m, op.warp_tile_n), expected)
                sources.append(
                    "\n".join(
                        [
                            template.header().getvalue(),
                            template.globals().getvalue(),
                            template.emit_ck_instance(
                                op, use_v2_api=self._probe(rocm.rocm_home)
                            ),
                        ]
                    )
                )
        for op, source in zip(selected, sources):
            with self.subTest(block_tile=(op.tile_m, op.tile_n, op.tile_k)):
                self._compile_ck_tile_source(source, arch=arch)


@unittest.skipIf(not torch.version.hip, "ROCM only")
class TestCKRowwiseScale(TestCase):
    hw_classification = HardwareClassification.CUDA

    @parametrize("use_aoti", (False, True))
    @parametrize("has_bias", (False, True))
    def test_singleton_column_scale(self, device, use_aoti, has_bias):
        arch = torch.cuda.get_device_properties(device).gcnArchName
        if "gfx94" not in arch and "gfx95" not in arch:
            self.skipTest(f"Unsupported FP8 arch {arch}")
        ck_dir, _, _, _ = try_import_ck_lib()
        if not ck_dir:
            self.skipTest("Composable Kernel library is not installed")
        fp8_dtype = torch.float8_e4m3fnuz if "gfx94" in arch else torch.float8_e4m3fn

        class RowwiseMM(torch.nn.Module):
            def forward(self, x, w, scale_x, scale_w, bias):
                return torch._scaled_mm(
                    x,
                    w,
                    scale_x.view(-1, 1),
                    scale_w.view(1, -1),
                    bias,
                    out_dtype=torch.bfloat16,
                )

        model = RowwiseMM().eval()
        w = torch.randn(4096, 5888, device=device).to(fp8_dtype).t()
        scale_w = torch.linspace(0.5, 2.0, 4096, device=device)
        bias = (
            torch.randn(4096, device=device, dtype=torch.bfloat16) if has_bias else None
        )
        inputs = [
            (
                torch.randn(rows, 5888, device=device).to(fp8_dtype),
                w,
                torch.linspace(0.01, 1.0, rows, device=device),
                scale_w,
                bias,
            )
            for rows in (384, 32, 1920)
        ]
        with (
            torch.no_grad(),
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "CK",
                    "epilogue_fusion": False,
                    "rocm.ck_max_profiling_configs": 8,
                    "rocm.ck_dir": ck_dir,
                }
            ),
        ):
            if use_aoti:
                rows = torch.export.Dim("rows", min=1, max=4096)
                ep = torch.export.export(
                    model,
                    inputs[0],
                    dynamic_shapes=({0: rows}, None, {0: rows}, None, None),
                )
                package = torch._inductor.aoti_compile_and_package(ep)
                optimized = AOTIRunnerUtil.load_package(package)
            else:
                optimized = torch.compile(model, fullgraph=True, dynamic=True)
                _, codes = run_and_get_code(optimized, *inputs[0])
                # A CK kernel ran, reading scale_x by row and scale_w by column.
                FileCheck().check("/* ds_layouts */ Tuple<Col, Row").run(codes[0])
            for args in inputs:
                self.assertEqual(optimized(*args), model(*args), rtol=1e-2, atol=0.05)


instantiate_device_type_tests(TestCKRowwiseScale, globals(), only_for="cuda")


if __name__ == "__main__":
    from torch._inductor.utils import is_big_gpu

    # Set env to make it work in CI.
    if HAS_CUDA_AND_TRITON and HAS_CPU and is_big_gpu():
        run_tests()
