# Owner(s): ["module: inductor"]
import gc
import itertools
import logging
import math
import os
import re
import sysconfig
import time
import unittest
import unittest.mock as mock
from collections.abc import Callable
from enum import Enum
from pathlib import Path

import torch


_CUTLASS_DIR_ENV_VAR = "TORCHINDUCTOR_CUTLASS_DIR"


def _maybe_set_cutlass_dir_env_from_checkout() -> None:
    # Set this before importing torch._inductor.config below. This matters when
    # running source-checkout tests against an installed torch package.
    if _CUTLASS_DIR_ENV_VAR in os.environ:
        return

    default_cutlass_dir = (
        Path(torch.__file__).resolve().parent.parent / "third_party" / "cutlass"
    )
    if (default_cutlass_dir / "python").is_dir():
        return

    checkout_cutlass_dir = (
        Path(__file__).resolve().parents[2] / "third_party" / "cutlass"
    )
    if (checkout_cutlass_dir / "python").is_dir():
        os.environ[_CUTLASS_DIR_ENV_VAR] = str(checkout_cutlass_dir)


_maybe_set_cutlass_dir_env_from_checkout()

from torch._dynamo.exc import BackendCompilerFailed
from torch._inductor.codegen.cutlass.serialization import (
    get_cutlass_operation_serializer,
)
from torch._inductor.utils import clear_caches
from torch.export import Dim
from torch.testing._internal.common_utils import random_matrix_with_scaled_reduction_dim
from torch.testing._internal.logging_utils import log_settings
from torch.utils import _pytree as pytree


try:
    from test_aot_inductor_utils import AOTIRunnerUtil
except ImportError:
    from .test_aot_inductor_utils import AOTIRunnerUtil

import torch._inductor.codecache
import torch.version
from torch._dynamo import config as dynamo_config
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.codecache import XPUCodeCache
from torch._inductor.codegen.cutlass.kernel import CUTLASSTemplateCaller
from torch._inductor.codegen.cutlass.utils import (
    _gen_ops_cached,
    _normalize_cuda_arch,
    get_max_alignment,
    try_import_cutlass,
)
from torch._inductor.exc import InductorError
from torch._inductor.ir import FixedLayout
from torch._inductor.select_algorithm import (
    create_benchmark_cache_key,
    NoValidChoicesError,
)
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import fp32_matmul_precision_key, fresh_cache
from torch.sparse import SparseSemiStructuredTensor, to_sparse_semi_structured
from torch.testing import FileCheck
from torch.testing._internal.common_cuda import (
    IS_SM100,
    PLATFORM_SUPPORTS_FP8,
    SM100OrLater,
    SM120OrLater,
    SM80OrLater,
    SM90OrLater,
    xfailIfSM120OrLater,
    xfailIfSM12X,
)
from torch.testing._internal.common_device_type import (
    expectedFailureXPU,
    skipCUDAIf,
    skipXPUIf,
)
from torch.testing._internal.common_utils import (
    IN_RE_WORKER,
    instantiate_parametrized_tests,
    IS_FBCODE,
    parametrize,
)
from torch.testing._internal.common_xpu import PLATFORM_SUPPORTS_SYCL_TLA
from torch.testing._internal.inductor_utils import (
    _quantize_rowwise,
    _quantize_tensorwise,
    GPU_TYPE,
    HAS_CPU,
    HAS_CUDA_AND_TRITON,
)


# We don't need triton in this test suite.
HAS_XPU = torch.xpu.is_available()
HAS_CUDA = torch.cuda.is_available()
HAS_GPU = HAS_CUDA or HAS_XPU

if HAS_CUDA_AND_TRITON:
    torch.cuda.memory._set_allocator_settings("expandable_segments:False")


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


log = logging.getLogger(__name__)


def _get_path_without_sccache() -> str:
    """
    Get the PATH environment variable without sccache.
    """
    path_envs = os.environ.get("PATH", "").split(":")
    path_envs = [env for env in path_envs if "/opt/cache/bin" not in env]
    return ":".join(path_envs)


def _check_if_instances_equal(op1, op2) -> bool:
    """
    Utility function to check if two instances of a class are equal.
    """
    # cutlass uses list and tuple inconsistently
    if isinstance(op1, (list | tuple)):
        return tuple(op1) == tuple(op2)

    if type(op1) is not type(op2):
        return False

    # some classes have __eq__ defined but they may be insufficient
    if op1.__class__.__dict__.get("__eq__") and op1 != op2:
        return False

    if isinstance(op1, Enum):
        return op1.value == op2.value

    if hasattr(op1, "__dict__"):
        for key, value in op1.__dict__.items():
            if key not in op2.__dict__:
                return False
            if not _check_if_instances_equal(value, op2.__dict__[key]):
                return False

    return True


un_ops_under_test = [torch.relu, torch.tanh, torch.exp, torch.sigmoid]
bin_ops_under_test = [torch.add, torch.mul, torch.sub, torch.div]

evt_all_ops = parametrize(
    "op", un_ops_under_test + bin_ops_under_test, name_fn=lambda f: f.__name__
)

evt_un_ops = parametrize("op", un_ops_under_test, name_fn=lambda f: f.__name__)

evt_bin_ops = parametrize("op", bin_ops_under_test, name_fn=lambda f: f.__name__)

evt_shapes = list(itertools.product([512, 1024], repeat=2))

evt_basic_cases = parametrize(
    "op,shape",
    [
        (op, shape)
        for op in un_ops_under_test + bin_ops_under_test
        for shape in evt_shapes
        if not (GPU_TYPE == "cuda" and IS_SM100)
        or shape == (512, 512)
        or op in (torch.relu, torch.mul)
    ],
    name_fn=lambda op, shape: f"{op.__name__}_shape{evt_shapes.index(shape)}",
)


def gen_args(op, shape, dtype=torch.float16):
    if op in bin_ops_under_test:
        return (torch.rand(*shape, device=f"{GPU_TYPE}:0", dtype=dtype),)
    else:
        return ()


use_evt_config = config.patch(
    {
        "max_autotune": True,
        "max_autotune_gemm_backends": "CUTLASS",
        "cutlass.cutlass_max_profiling_configs": 1,
        "benchmark_template_fusion": False,  # EVT doesn't support benchmark fusion yet
        "cutlass.cutlass_tma_only": GPU_TYPE
        == "cuda",  # Only CUDA requires TMA for EVT.
        "cutlass.cutlass_epilogue_fusion_enabled": True,
    }
)

fp8_config = config.patch(
    {
        "max_autotune": True,
        "max_autotune_gemm_backends": "CUTLASS",
        "cutlass.cutlass_max_profiling_configs": 1,
        "benchmark_template_fusion": False,  # EVT doesn't support benchmark fusion yet
        "cutlass.cutlass_tma_only": True,
    }
)


def select_no_algorithm(*args, **kwargs):
    """
    Utility function to skip precompilation and autotuning.
    """
    raise NoValidChoicesError


@unittest.skipIf(not HAS_GPU, f"{GPU_TYPE} and triton are not available")
@unittest.skipIf(torch.version.hip, "CUTLASS backend is not supported on HIP")
@instantiate_parametrized_tests
class TestCutlassBackend(TestCase):
    # device_type of each test case is necessary for skipCUDAIf decorator.
    device_type = GPU_TYPE

    def setUp(self):
        # The new inductor cache refresh mechanism
        # introduced with https://github.com/pytorch/pytorch/pull/122661
        # interacts badly with persistent subprocesses during
        # autotuning. So we need to disable automatic cache refresh
        # before calling setUp() on the parent class.
        old_disable_fresh_cache_envvar = os.environ.get(
            "INDUCTOR_TEST_DISABLE_FRESH_CACHE", ""
        )
        try:
            os.environ["INDUCTOR_TEST_DISABLE_FRESH_CACHE"] = "1"
            super().setUp()
        finally:
            os.environ["INDUCTOR_TEST_DISABLE_FRESH_CACHE"] = (
                old_disable_fresh_cache_envvar
            )
        torch.random.manual_seed(1234)
        if GPU_TYPE == "xpu":
            driver = torch.xpu.get_device_properties().driver_version
            # Workaround for a driver issue in older XPU drivers.
            if tuple(map(int, re.findall(r"\d+", driver))) < (1, 18, 40196, 15):
                igc_flag = {"IGC_EnableVectorizer": "0"}
                self.enterContext(mock.patch.dict(os.environ, igc_flag))

    def tearDown(self):
        super().tearDown()
        clear_caches()
        if GPU_TYPE == "xpu":
            for dll in XPUCodeCache.dll_cache.values():
                dll.close()
            XPUCodeCache.dll_cache.clear()
            gc.collect()
            torch.xpu.empty_cache()

    def run_evt_test(self, model, op, shape, num_fusions=1):
        M, N = shape
        a = torch.ones(M, N).to(GPU_TYPE).half()
        b = torch.ones(N, N).to(GPU_TYPE).half().t()
        extra_args = gen_args(op, (M, N))
        model = model.to(GPU_TYPE)

        result = torch.compile(model)(a, b, extra_args)
        ref_result = model(a, b, extra_args)

        self.assertEqual(
            torch._dynamo.utils.counters["inductor"]["cutlass_epilogue_fusion_counter"],
            num_fusions,
        )
        torch.testing.assert_close(result, ref_result)

    def test_check_paths(self):
        cutlass_mock_imports_path = os.path.join(
            os.path.dirname(torch.__file__),
            "_inductor/codegen/cutlass/lib_extensions/cutlass_mock_imports",
        )
        cutlass_mock_cuda_path = os.path.join(cutlass_mock_imports_path, "cuda")
        cutlass_mock_pydot_path = os.path.join(cutlass_mock_imports_path, "pydot")
        cutlass_mock_scipy_path = os.path.join(cutlass_mock_imports_path, "scipy")
        self.assertTrue(os.path.exists(cutlass_mock_imports_path))
        self.assertTrue(os.path.exists(cutlass_mock_cuda_path))
        self.assertTrue(os.path.exists(cutlass_mock_pydot_path))
        self.assertTrue(os.path.exists(cutlass_mock_scipy_path))

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_max_autotune_cutlass_threshold(self):
        """
        Make sure Cutlass GEMM threshold works as intended.
        """

        def mm(a, b):
            return a @ b

        a = torch.randn(100, 10).to(GPU_TYPE).half()
        b = torch.randn(100, 10).to(GPU_TYPE).half().t()

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "CUTLASS",
                "compile_threads": 4,
                # Make it slightly too large to be accepted (m*n*k)
                "cutlass.cutlass_backend_min_gemm_size": 100 * 100 * 10 + 1,
                "cutlass.cutlass_max_profiling_configs": 2,
            }
        ):
            with mock.patch(
                "torch._inductor.kernel.mm.autotune_select_algorithm",
                wraps=select_no_algorithm,
            ) as sa:
                with self.assertRaisesRegex(InductorError, r".*NoValidChoicesError.*"):
                    _ = torch.compile(mm, dynamic=False)(a, b)
                args, _ = sa.call_args
                _, choices, _, __ = args

                self.assertEqual(choices, [])

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_max_profiling_configs_and_swizzles_limit_choices(self):
        a = torch.randn(128, 128).to(GPU_TYPE).half()
        b = torch.randn(128, 128).to(GPU_TYPE).half().t()

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "CUTLASS",
                "cutlass.cutlass_max_profiling_configs": 2,
                "cutlass.cutlass_max_profiling_swizzle_options": [1, 2],
            }
        ):
            with mock.patch(
                "torch._inductor.kernel.mm.autotune_select_algorithm",
                wraps=select_no_algorithm,
            ) as sa:
                with self.assertRaisesRegex(InductorError, r".*NoValidChoicesError.*"):
                    _ = torch.compile(torch.mm, dynamic=False)(a, b)
                args, _ = sa.call_args
                _, choices, _, __ = args

                self.assertEqual(len(choices), 2 * 2)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_import_cutlass(self):
        self.assertTrue(try_import_cutlass())

        import cutlass_cppgen  # type: ignore[import-not-found]  # noqa: F401
        import cutlass_library  # noqa: F401

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    def test_cutlass_key(self):
        self.assertTrue(try_import_cutlass())
        from torch._inductor.codecache import cutlass_key

        self.assertIsNotNone(cutlass_key())

    @skipXPUIf(True, "CUDA-specific CUTLASS arch feature set")
    @parametrize("arch", ("103", "107"))
    def test_sm103_and_sm107_cutlass_ops_skip_int8_umma(self, arch):
        from torch.utils import _pytree as pytree

        self.assertTrue(try_import_cutlass())

        ops = pytree.tree_flatten(_gen_ops_cached(arch, "13.3", "cuda"))[0]
        cutlass_ops = [op for op in ops if hasattr(op, "configuration_name")]
        int8_ops = [op for op in cutlass_ops if "s8_s8_s32" in op.configuration_name()]
        self.assertGreater(len(cutlass_ops), 0)
        self.assertEqual(int8_ops, [])

    @skipXPUIf(True, "CUDA-specific CUTLASS arch feature set")
    def test_sm121_reuses_sm120_generator(self):
        from torch.utils import _pytree as pytree

        self.assertTrue(try_import_cutlass())
        self.assertEqual(_normalize_cuda_arch("sm_121"), "121")

        ops = pytree.tree_flatten(_gen_ops_cached("121", "13.3", "cuda"))[0]
        cutlass_ops = [op for op in ops if hasattr(op, "configuration_name")]
        self.assertGreater(len(cutlass_ops), 0)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_cutlass_backend_subproc_mm(self):
        """
        Test autotune_in_subproc works for mm.

        NOTE: Shape like M, N, K = 100, 100, 10 would get filtered out due to
        alignment mismatch.
        """

        M, N, K = 4096, 2048, 25728

        cutlass_dir = config.cutlass.cutlass_dir
        self.assertTrue(
            try_import_cutlass(),
            lambda msg: f"{msg}\n"
            + (
                "CUTLASS backend is required by this test but could not be imported. "
                f"Set {_CUTLASS_DIR_ENV_VAR} to a valid CUTLASS checkout; "
                f"current cutlass_dir={cutlass_dir!r}."
            ),
        )

        # Scale inputs by 1/sqrt(K) to avoid large accumulation differences
        # between CUTLASS and ATen in half precision.
        a = random_matrix_with_scaled_reduction_dim(
            M, K, dtype=torch.float16, device=GPU_TYPE, reduction_dim=-1
        )
        b = random_matrix_with_scaled_reduction_dim(
            N, K, dtype=torch.float16, device=GPU_TYPE, reduction_dim=-1
        ).t()

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": True,
                "max_autotune_gemm_backends": "CUTLASS",
                "compile_threads": 4,
                "cutlass.cutlass_max_profiling_configs": 4,
            }
        ):
            Y_compiled = torch.compile(torch.mm)(a, b)
            Y = torch.mm(a, b)
            if GPU_TYPE == "xpu":
                atol = 1e-3  # default is 1e-5
                rtol = 1e-3  # default is 1e-3
            else:
                atol = None
                rtol = None

            self.assertEqual(Y_compiled, Y, atol=atol, rtol=rtol)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_cutlass_backend_subproc_addmm(self, dtype):
        """
        Test autotune_in_subproc works for addmm.
        """

        M, N, K = 4096, 2048, 25728

        # Scale inputs by 1/sqrt(K) so that the matmul output has O(1)
        # magnitude, avoiding large accumulation errors in half precision
        # that would require loose tolerances.
        a = random_matrix_with_scaled_reduction_dim(
            M, K, dtype=dtype, device=GPU_TYPE, reduction_dim=-1
        )
        b = random_matrix_with_scaled_reduction_dim(
            N, K, dtype=dtype, device=GPU_TYPE, reduction_dim=-1
        ).t()

        x_shapes = [
            (M, N),
            (M, 1),
            (1, N),
            (N,),
        ]

        alpha = 2.0
        beta = 0.4

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": True,
                "max_autotune_gemm_backends": "CUTLASS",
                "compile_threads": 4,
                "cutlass.cutlass_max_profiling_configs": 4,
            }
        ):
            for x_shape in x_shapes:
                torch._dynamo.reset()
                clear_caches()

                x = torch.randn(x_shape).to(GPU_TYPE).to(dtype)
                Y_compiled = torch.compile(torch.addmm)(x, a, b, alpha=alpha, beta=beta)
                Y = torch.addmm(x, a, b, alpha=alpha, beta=beta)
                if GPU_TYPE == "xpu":
                    if dtype == torch.bfloat16:
                        atol = 5e-3
                        rtol = 5e-3
                    else:
                        atol = 1e-3
                        rtol = 1e-3
                else:
                    # use default
                    atol = None
                    rtol = None
                torch.testing.assert_close(Y_compiled, Y, atol=atol, rtol=rtol)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_cutlass_backend_subproc_bmm(self):
        """
        Test autotune_in_subproc works for bmm.
        """

        B, M, N, K = 10, 4096, 2048, 25728

        a = torch.randn(B, M, K).to(GPU_TYPE).half()
        b = torch.randn(B, N, K).to(GPU_TYPE).half().permute(0, 2, 1)

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": True,
                "max_autotune_gemm_backends": "CUTLASS",
                "compile_threads": 4,
                "cutlass.cutlass_max_profiling_configs": 4,
            }
        ):
            Y_compiled = torch.compile(torch.bmm)(a, b)
            Y = torch.bmm(a, b)
            torch.testing.assert_close(Y_compiled, Y)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @parametrize("dynamic", (False, True))
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_diff_matmul_share_same_kernel(self, dynamic):
        max_autotune_gemm_backends = "CUTLASS"

        class MyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, a, b, c):
                ab = a @ b
                ac = a @ c
                return ab, ac

        model = MyModel()
        a = torch.randn(128, 16).to(GPU_TYPE).half()
        b = torch.randn(128, 16).to(GPU_TYPE).half().t()
        c = torch.randn(512, 16).to(GPU_TYPE).half().t()

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": True,
                "max_autotune_gemm_backends": max_autotune_gemm_backends,
                "cutlass.cutlass_max_profiling_configs": 1,
            }
        ):
            from torch._inductor.utils import run_and_get_code

            compiled = torch.compile(model, dynamic=dynamic)
            expected = model(a, b, c)
            actual, codes = run_and_get_code(compiled, a, b, c)
            torch.testing.assert_close(actual, expected)
            pattern = r"cutlass_[\w]+\.cutlass_[\w]+"
            match = re.search(pattern, codes[0])
            self.assertTrue(match is not None)
            cutlass_kernel = match.group()
            FileCheck().check_count(
                cutlass_kernel,
                2,
            ).run(codes[0])

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_number_mm_precompiles(self):
        torch._dynamo.utils.counters.clear()
        max_autotune_gemm_backends = "CUTLASS"

        class MyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, a, b, c):
                ab = a @ b
                return ab

        model = MyModel()
        a = torch.randn(128, 16).to(GPU_TYPE).half()
        b = torch.randn(128, 16).to(GPU_TYPE).half().t()
        c = torch.randn(512, 16).to(GPU_TYPE).half().t()

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": True,
                "max_autotune_gemm_backends": max_autotune_gemm_backends,
                "cutlass.cutlass_max_profiling_configs": 1,
                "cutlass.cutlass_max_profiling_swizzle_options": [
                    1,
                    2,
                    4,
                ],  # guarantees > 1 choices
                "fx_graph_cache": False,
                "fx_graph_remote_cache": False,
                "autotune_local_cache": False,
            }
        ):
            from torch._inductor.utils import run_and_get_code

            compiled = torch.compile(model, dynamic=True)
            expected = model(a, b, c)
            actual, codes = run_and_get_code(compiled, a, b, c)
            torch.testing.assert_close(actual, expected)
            self.assertTrue(re.search(r"cutlass_.*.cutlass_.*", codes[0]))
            # Verifies expected number of precompilations
            self.assertEqual(
                torch._dynamo.utils.counters["inductor"][
                    "select_algorithm_num_precompiles"
                ],
                1,
            )

    # NOTE: right now tuned_mm doesn't support cutlass 2x, which is used by A100
    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @parametrize("dynamic", (False, True))
    @parametrize("use_aoti", (False, True))
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_max_autotune_cutlass_backend_regular_mm(
        self,
        dynamic: bool,
        max_autotune_gemm_backends: str = "CUTLASS",
        use_aoti: bool = False,
        dtype: torch.dtype = torch.float16,
    ):
        """
        Main test for mm.
        """

        # M, N, K
        shapes = [
            (128, 128, 16),
            (1024, 1024, 256),
        ]

        # M, N, K
        shapes = shapes if dynamic else shapes[0:1]

        class MyModel(torch.nn.Module):
            def forward(self, a, b):
                return a @ b

        model = MyModel().to(GPU_TYPE)

        inputs = [
            (
                torch.randn(M, K).to(GPU_TYPE).to(dtype),
                torch.randn(K, N).to(GPU_TYPE).to(dtype),
            )
            for (M, N, K) in shapes
        ]

        dynamic_shapes = (
            {
                "a": {0: Dim.DYNAMIC, 1: Dim.DYNAMIC},
                "b": {0: Dim.DYNAMIC, 1: Dim.DYNAMIC},
            }
            if dynamic
            else None
        )

        with (
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": max_autotune_gemm_backends,
                    "cutlass.cutlass_max_profiling_configs": 2,
                }
            ),
            dynamo_config.patch({"error_on_recompile": dynamic}),
        ):
            expected = [model(*input) for input in inputs]
            if use_aoti:
                actual = AOTIRunnerUtil.run_multiple(
                    model, inputs, dynamic_shapes=dynamic_shapes
                )
            else:
                compiled_model = torch.compile(model, dynamic=True)
                actual = [compiled_model(*input) for input in inputs]

            torch.testing.assert_close(actual, expected)

    @unittest.skipIf(torch.version.hip is not None, "ROCm not supported")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    @parametrize("num_gemms", (1, 2))
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_max_autotune_cutlass_backend_cpp_wrapper(
        self,
        dtype: torch.dtype,
        num_gemms: int,
    ):
        """
        Verify that CUTLASS GEMM templates work under JIT cpp_wrapper mode.
        ``num_gemms=2`` chains a second GEMM of a different shape so the
        wrapper has to link against multiple distinct .so files.
        """
        M, N, K = 128, 128, 16

        class MyModel(torch.nn.Module):
            def forward(self, a, b, c):
                out = a @ b
                if num_gemms > 1:
                    out = out @ c
                return out

        model = MyModel().to(GPU_TYPE)
        a = torch.randn(M, K, device=GPU_TYPE, dtype=dtype)
        b = torch.randn(K, N, device=GPU_TYPE, dtype=dtype)
        c = torch.randn(N, N // 2, device=GPU_TYPE, dtype=dtype)
        expected = model(a, b, c)

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "CUTLASS",
                "cutlass.cutlass_max_profiling_configs": 2,
                "cpp_wrapper": True,
            }
        ):
            from torch._inductor.utils import run_and_get_code

            compiled = torch.compile(model, fullgraph=True)
            actual, codes = run_and_get_code(compiled, a, b, c)
            torch.testing.assert_close(actual, expected)
            # JIT path must call the bare extern "C" symbol, not via the
            # AOT-only `kernels.` member.
            FileCheck().check("cutlass_").check_not("kernels.cutlass_").run(codes[0])

    @skipXPUIf(True, "XPU SYCL-TLA has not supported fp8 yet")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @parametrize("dynamic", (False, True))
    @parametrize("use_aoti", (False, True))
    @parametrize("dtype", (torch.float8_e4m3fn,))
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_max_autotune_cutlass_backend_fp8_scaled_mm(
        self,
        dynamic: bool,
        max_autotune_gemm_backends: str = "CUTLASS",
        use_aoti: bool = False,
        dtype: torch.dtype = torch.float16,
    ):
        """
        Main test for mm.
        """

        # M, N, K
        shapes = [
            (128, 128, 16),
            (1024, 1024, 256),
        ]

        # M, N, K
        shapes = shapes if dynamic else shapes[0:1]

        inputs = []
        for shape in shapes:
            M, N, K = shape
            output_dtype = torch.bfloat16
            device = GPU_TYPE

            x = torch.randn(M, K, dtype=output_dtype, device=device)
            w = torch.randn(N, K, dtype=output_dtype, device=device)

            # quantize weight (prior to inference)
            w_fp8, w_inverse_scale = _quantize_rowwise(w, dtype)
            w_t_fp8 = w_fp8.t()
            w_inverse_scale = w_inverse_scale.t()  # scale_b should be (1, N)

            # quantize input x
            x_fp8, x_inverse_scale = _quantize_rowwise(x, dtype)

            inputs.append((x_fp8, x_inverse_scale, w_t_fp8, w_inverse_scale))

        class MyModel(torch.nn.Module):
            def forward(self, x_fp8, x_inverse_scale, w_t_fp8, w_inverse_scale):
                y = torch._scaled_mm(
                    x_fp8,
                    w_t_fp8,
                    x_inverse_scale,
                    w_inverse_scale,
                    None,
                    out_dtype=torch.bfloat16,
                    use_fast_accum=False,
                )
                return y

        dynamic_shapes = (
            {
                "x_fp8": {0: Dim.DYNAMIC, 1: Dim.DYNAMIC},
                "x_inverse_scale": {0: Dim.DYNAMIC, 1: 1},
                "w_t_fp8": {0: Dim.DYNAMIC, 1: Dim.DYNAMIC},
                "w_inverse_scale": {0: 1, 1: Dim.DYNAMIC},
            }
            if dynamic
            else None
        )
        model = MyModel().to(GPU_TYPE)

        with (
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": max_autotune_gemm_backends,
                    "cutlass.cutlass_max_profiling_configs": 2,
                    "benchmark_template_fusion": False,  # EVT doesn't support benchmark fusion yet
                    "cutlass.cutlass_tma_only": True,
                }
            ),
            dynamo_config.patch({"error_on_recompile": dynamic}),
        ):
            expected = [model(*input) for input in inputs]
            if use_aoti:
                actual = AOTIRunnerUtil.run_multiple(
                    model, inputs, dynamic_shapes=dynamic_shapes
                )
            else:
                compiled_model = torch.compile(model, dynamic=True)
                actual = [compiled_model(*input) for input in inputs]

            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=0.05)

    @unittest.skipIf(
        torch.cuda.is_available() and not PLATFORM_SUPPORTS_FP8,
        "FP8 is only supported on H100+",
    )
    @unittest.skipIf(not SM90OrLater, "need sm_90")
    @mock.patch.dict(
        os.environ,
        # note: It seems necessary to set these here, instead of `config.patch`.
        {
            "PATH": _get_path_without_sccache(),
            "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM": "1",
            "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS": "CUTLASS",
        },
    )
    def test_cutlass_backend_fp8_scaled_mm_mixed_dtypes(self):
        """Test that CUTLASS backend works with mixed FP8 dtypes (e4m3fn x e5m2)."""
        m, k, n = 256, 256, 256

        # Create mixed FP8 dtypes: e4m3fn x e5m2
        a8 = torch.randn(m, k, device=GPU_TYPE, dtype=torch.float16).to(
            torch.float8_e4m3fn
        )
        b8 = torch.randn(k, n, device=GPU_TYPE, dtype=torch.float16).to(
            torch.float8_e5m2
        )
        # _scaled_mm requires mat2 to be column-major
        b8 = b8.t().contiguous().t()

        sa = torch.tensor(1.0, device=a8.device)
        sb = torch.tensor(2.0, device=b8.device)

        def scaled_mm_fn(a, b):
            return torch._scaled_mm(
                a, b, scale_a=sa, scale_b=sb, out_dtype=torch.float16
            )

        compiled_fn = torch.compile(scaled_mm_fn, fullgraph=True)
        actual = compiled_fn(a8, b8)
        expected = scaled_mm_fn(a8, b8)
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=0.05)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @parametrize("dynamic", (False, True))
    @parametrize("use_aoti", (False, True))
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_max_autotune_cutlass_backend_addmm(
        self,
        dynamic: bool,
        max_autotune_gemm_backends: str = "CUTLASS",
        use_aoti: bool = False,
        dtype: torch.dtype = torch.float16,
    ):
        """
        Main test for addmm.
        """
        if dtype == torch.bfloat16 and GPU_TYPE == "cuda":
            # Mismatched elements: 4539 / 16384 (27.7%)
            # Greatest absolute difference: 0.125 at index (12, 33) (up to 0.001 allowed)
            # Greatest relative difference: inf at index (15, 7) (up to 0.002 allowed)
            raise unittest.SkipTest(
                "This case with bfloat16 has known accuracy issues that need to be resolved."
            )

        class MyModel(torch.nn.Module):
            def forward(self, x, a, b):
                return torch.addmm(x, a, b)

        model = MyModel().to(GPU_TYPE)
        # M, N, K
        shapes = [
            (128, 128, 16),
            (512, 512, 128),
        ]
        shapes = shapes[0:1] if not dynamic else shapes

        x_shapes = [
            lambda M, N: (M, N),
            lambda M, N: (M, 1),
            lambda M, N: (1, N),
            lambda M, N: (N,),
        ]
        for x_shape in x_shapes:
            torch._dynamo.reset()
            clear_caches()

            inputs = [
                (
                    torch.randn(x_shape(M, N)).to(GPU_TYPE).to(dtype),
                    random_matrix_with_scaled_reduction_dim(
                        M, K, dtype=dtype, device=GPU_TYPE, reduction_dim=-1
                    ),
                    random_matrix_with_scaled_reduction_dim(
                        N, K, dtype=dtype, device=GPU_TYPE, reduction_dim=-1
                    ).t(),
                )
                for (M, N, K) in shapes
            ]
            dynamic_shapes = (
                {
                    "x": {
                        i: v
                        for i, v in enumerate(x_shape(Dim.DYNAMIC, Dim.DYNAMIC))
                        if v != 1
                    },
                    "a": {0: Dim.DYNAMIC, 1: Dim.DYNAMIC},
                    "b": {0: Dim.DYNAMIC, 1: Dim.DYNAMIC},
                }
                if dynamic
                else None
            )
            with (
                config.patch(
                    {
                        "max_autotune": True,
                        "max_autotune_gemm_backends": max_autotune_gemm_backends,
                        "cutlass.cutlass_max_profiling_configs": 2,
                    }
                ),
                dynamo_config.patch({"error_on_recompile": dynamic}),
            ):
                expected = [
                    model(*[t.float() for t in input]).to(dtype) for input in inputs
                ]
                if use_aoti:
                    actual = AOTIRunnerUtil.run_multiple(
                        model, inputs, dynamic_shapes=dynamic_shapes
                    )
                else:
                    compiled_model = torch.compile(model, dynamic=dynamic)
                    actual = [compiled_model(*input) for input in inputs]

                torch.testing.assert_close(actual, expected)

    @unittest.skipIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_max_autotune_cutlass_backend_addmm_input_reorder(self):
        """
        Without input_reorder on the CUTLASS call in tuned_addmm, the CUTLASS
        C kernel's argument order doesn't match the benchmark tensor order,
        causing illegal memory access during autotuning.

        NOTE: Uses ATEN+CUTLASS (not CUTLASS-only) because the existing addmm test
        has a pre-existing CUTLASS accuracy issue at all shapes. Also verifies that neither ATen nor CUTLASS
        choices get inf timings (which would indicate benchmark failures).
        """
        from torch._inductor.select_algorithm import (
            AlgorithmSelectorCache,
            ExternKernelCaller,
        )

        original_benchmark_choices = AlgorithmSelectorCache.benchmark_choices
        timings_by_type: dict[str, list[float]] = {"aten": [], "cutlass": []}

        @classmethod
        def tracking_benchmark_choices(cls, choices, autotune_args, **kwargs):
            result = original_benchmark_choices.__func__(
                cls, choices, autotune_args, **kwargs
            )
            for choice, timing in result.items():
                if isinstance(choice, ExternKernelCaller):
                    timings_by_type["aten"].append(timing)
                else:
                    timings_by_type["cutlass"].append(timing)
            return result

        AlgorithmSelectorCache.benchmark_choices = tracking_benchmark_choices
        try:
            M, K, N = 256, 3520, 2048
            bias = torch.randn(N, device=GPU_TYPE, dtype=torch.bfloat16)
            x = random_matrix_with_scaled_reduction_dim(
                M, K, dtype=torch.bfloat16, device=GPU_TYPE, reduction_dim=-1
            )
            w = random_matrix_with_scaled_reduction_dim(
                K, N, dtype=torch.bfloat16, device=GPU_TYPE, reduction_dim=-2
            )

            with config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "ATEN,CUTLASS",
                    "cutlass.cutlass_max_profiling_configs": 2,
                }
            ):
                expected = torch.addmm(bias.float(), x.float(), w.float()).to(
                    torch.bfloat16
                )
                actual = torch.compile(torch.addmm)(bias, x, w)
                torch.testing.assert_close(actual, expected)

            self.assertTrue(
                all(t != float("inf") for t in timings_by_type["aten"]),
                lambda msg: f"{msg}\nATen benchmark failed: {timings_by_type['aten']}",
            )
            self.assertTrue(
                all(t != float("inf") for t in timings_by_type["cutlass"]),
                lambda msg: f"{msg}\nCUTLASS benchmark failed: {timings_by_type['cutlass']}",
            )
        finally:
            AlgorithmSelectorCache.benchmark_choices = original_benchmark_choices

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @parametrize("dynamic", (False, True))
    @parametrize("use_aoti", (False, True))
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    @parametrize("use_expand", (False, True))
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_max_autotune_cutlass_backend_bmm(
        self,
        dynamic: bool,
        use_aoti: bool = False,
        max_autotune_gemm_backends: str = "CUTLASS",
        dtype: torch.dtype = torch.float16,
        use_expand: bool = False,
    ):
        """
        Main test for bmm.
        """

        class MyModel(torch.nn.Module):
            def forward(self, a, b):
                return torch.bmm(a, b)

        model = MyModel().to(GPU_TYPE)
        # B, M, N, K
        shapes = [
            (10, 4096, 2048, 25728),
            (20, 2048, 1024, 12864),
        ]
        shapes = shapes[0:1] if not dynamic else shapes

        inputs = []
        for B, M, N, K in shapes:
            if use_expand:
                A = (
                    random_matrix_with_scaled_reduction_dim(
                        M, K, dtype=dtype, device=GPU_TYPE, reduction_dim=-1
                    )
                    .unsqueeze(0)
                    .expand(B, -1, -1)
                )
            else:
                A = random_matrix_with_scaled_reduction_dim(
                    M, K, B, dtype=dtype, device=GPU_TYPE, reduction_dim=-1
                )

            B_tensor = random_matrix_with_scaled_reduction_dim(
                N, K, B, dtype=dtype, device=GPU_TYPE, reduction_dim=-1
            ).permute(0, 2, 1)
            inputs.append((A, B_tensor))
        dynamic_shapes = (
            {
                "a": {0: Dim.DYNAMIC, 1: Dim.DYNAMIC, 2: Dim.DYNAMIC},
                "b": {0: Dim.DYNAMIC, 1: Dim.DYNAMIC, 2: Dim.DYNAMIC},
            }
            if dynamic
            else None
        )
        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": max_autotune_gemm_backends,
                "cutlass.cutlass_max_profiling_configs": 2,
            }
        ):
            expected = [model(*input) for input in inputs]
            if use_aoti:
                actual = AOTIRunnerUtil.run_multiple(
                    model, inputs, dynamic_shapes=dynamic_shapes
                )
            else:
                compiled_model = torch.compile(model, dynamic=dynamic)
                actual = [compiled_model(*input) for input in inputs]
            torch.testing.assert_close(actual, expected)

    @skipXPUIf(True, "streamk kernels not supported on xpu cutlass backend yet")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_max_autotune_cutlass_backend_regular_mm_streamk(
        self, dynamic: bool = False, max_autotune_gemm_backends: str = "CUTLASS"
    ):
        """
        Make sure autotuning mm in sub processes work without crashes.
        """

        compiled_model = torch.compile(torch.mm, dynamic=dynamic)

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": True,
                "max_autotune_gemm_backends": max_autotune_gemm_backends,
                "cutlass.cutlass_max_profiling_configs": 2,
                "cutlass.cutlass_op_allowlist_regex": "stream_k",  # only stream-k GEMM Kernels
            }
        ):
            for M, K, N in (
                (128, 16, 128),
                (1024, 256, 1024),
                (
                    16384,
                    1024,
                    16384,
                ),
                (
                    16384,
                    1408,
                    16384,
                ),
            ):
                a = torch.randn(M, K).to(GPU_TYPE).half()
                b = torch.randn(N, K).to(GPU_TYPE).half().t()
                Y_compiled = compiled_model(a, b)
                Y = torch.mm(a, b)
                # we need relaxed numerical limits due to the sheer size of the
                # matmuls involved. Many small addition differences add up.
                torch.testing.assert_close(Y_compiled, Y, atol=0.01, rtol=0.01)

    @skipXPUIf(True, "streamk kernels not supported on xpu cutlass backend yet")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    def test_streamk_with_dynamic(
        self,
    ):
        """
        Test streamk with dynamic=True. Streamk should be filtered out.

        Problem is streamk can have a different workspace depending on the
        shape. Without a correct workspace, the kernel will fail at runtime.
        """

        a = torch.randn(128, 16).to(GPU_TYPE).half()
        b = torch.randn(128, 16).to(GPU_TYPE).half().t()

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "CUTLASS",
                "cutlass.cutlass_op_allowlist_regex": "stream_k",  # only stream-k GEMM Kernels
            }
        ):
            with self.assertRaisesRegex(InductorError, r".*NoValidChoicesError.*"):
                _ = torch.compile(torch.mm, dynamic=True)(a, b)

    @skipXPUIf(True, "streamk kernels not supported on xpu cutlass backend yet")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    def test_streamk_with_static(
        self,
    ):
        """
        Test streamk with dynamic=False. Streamk should work.
        """

        shapes = [
            (18432, 3072, 6144),
            (9216, 3072, 6144),
            (4608, 3072, 6144),
        ]
        compiled_model = torch.compile(torch.mm, dynamic=False)

        for shape in shapes:
            M, N, K = shape
            a = torch.randn(M, K).to(GPU_TYPE).half()
            b = torch.randn(N, K).to(GPU_TYPE).half().t()

            with config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "CUTLASS",
                    "cutlass.cutlass_max_profiling_configs": 1,
                    "cutlass.cutlass_op_allowlist_regex": "stream_k",  # only stream-k GEMM Kernels
                }
            ):
                _ = compiled_model(a, b)

    def _test_max_autotune_cutlass_backend_epilogue_fusion(
        self,
        dynamic: bool = False,
        max_autotune_gemm_backends: str = "CUTLASS",
        fp16=True,
        expected_fuse_count=0,
        mm: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        batch_size: int | None = None,
    ):
        # Note: The ops that are available
        # also depend on the alignment of the shapes
        # so if these shapes don't all align to at least 8 elements
        # it can happen that no Cutlass 3.x op is available
        # that allows fusions
        if batch_size is None:
            a = torch.randn(256, 32).to(GPU_TYPE)
            b = torch.randn(256, 32).to(GPU_TYPE).t()
        else:
            a = torch.randn(batch_size, 256, 32).to(GPU_TYPE)
            b = torch.randn(batch_size, 256, 32).to(GPU_TYPE).permute(0, 2, 1)
        if fp16:
            a = a.half()
            b = b.half()

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": True,
                "max_autotune_gemm_backends": max_autotune_gemm_backends,
                "cutlass.cutlass_max_profiling_configs": 4,
            }
        ):
            counters["inductor"]["cutlass_epilogue_fusion_counter"] = 0
            if mm is None:
                raise AssertionError("mm is None")
            Y_compiled = torch.compile(mm, dynamic=dynamic)(a, b)
            Y = mm(a, b)
            actual_count = counters["inductor"]["cutlass_epilogue_fusion_counter"]
            if actual_count != expected_fuse_count:
                raise AssertionError(
                    f"Expected fuse count of {expected_fuse_count} but got {actual_count}"
                )
            torch.testing.assert_close(Y_compiled, Y, atol=1e-2, rtol=1e-2)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    def test_max_autotune_cutlass_backend_simple_fusion_fp16_fp32acc(self):
        def mm(a, b):
            return (a @ b) * 3.0

        self._test_max_autotune_cutlass_backend_epilogue_fusion(
            fp16=True, expected_fuse_count=0, mm=mm
        )

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    def test_max_autotune_cutlass_backend_chained_fusion_fp16_fp32acc(self):
        def mm(a, b):
            return (a @ b) * 3.3 - 1.234

        self._test_max_autotune_cutlass_backend_epilogue_fusion(
            fp16=True, expected_fuse_count=0, mm=mm
        )

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    def test_max_autotune_cutlass_backend_relu_fusion_fp16_fp32acc(self):
        def mm(a, b):
            return torch.nn.functional.relu((a @ b) * 3.3 - 1.234)

        #  The pointwise ops seem to be pre-fused into a single Pointwise
        self._test_max_autotune_cutlass_backend_epilogue_fusion(
            fp16=True, expected_fuse_count=0, mm=mm
        )

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    def test_max_autotune_cutlass_backend_relu6_fusion_fp16_fp32acc(self):
        def mm(a, b):
            return torch.clamp(torch.nn.functional.relu(a @ b), max=6.0)

        #  The pointwise ops seem to be pre-fused into a single Pointwise
        self._test_max_autotune_cutlass_backend_epilogue_fusion(
            fp16=True, expected_fuse_count=0, mm=mm
        )

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    def test_max_autotune_cutlass_backend_no_fusion_dtype_mismatch(self):
        def mm(a, b):
            # this should not be fused, since the output dtype is different from the matmul dtype
            return (a @ b).to(torch.float32) * 0.00001

        self._test_max_autotune_cutlass_backend_epilogue_fusion(
            fp16=True, expected_fuse_count=0, mm=mm
        )

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    def test_max_autotune_cutlass_backend_shape_dependent_normalization_fusion(self):
        def mm(a, b):
            return (a @ b) / b.size(1)

        self._test_max_autotune_cutlass_backend_epilogue_fusion(
            fp16=True, expected_fuse_count=0, mm=mm
        )

    @skipXPUIf(True, "int_mm not supported on xpu cutlass backend")
    # TODO: Enable dynamic test cases when dynamic support is added.
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @skipCUDAIf(
        torch.version.hip is None
        and HAS_CUDA
        and torch.cuda.get_device_capability() in ((10, 3), (10, 7)),
        "int_mm not supported on SM103 or SM107",
    )
    @xfailIfSM120OrLater
    @parametrize("dynamic", (False,))
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_max_autotune_cutlass_backend_int_mm(
        self, dynamic: bool, max_autotune_gemm_backends: str = "CUTLASS"
    ):
        """
        Make sure autotuning mm in sub processes work without crashes.
        """

        def mm(a, b):
            return torch._int_mm(a, b)

        # CUTLASS only supports row-major/column-major combination of
        # layouts for this operation, thus the transpose of tensor b
        # (on the other side, Triton at the moment doesn't support
        # this combination, so it's excluded from the test).  Also,
        # for CUTLASS alignment requirements, number of columns in
        # both tensors has to be divisible by 16.
        a = torch.randint(0, 5, (100, 16), dtype=torch.int8).to(GPU_TYPE)
        b = torch.randint(0, 5, (32, 16), dtype=torch.int8).to(GPU_TYPE).T

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": True,
                "max_autotune_gemm_backends": max_autotune_gemm_backends,
                "cutlass.cutlass_max_profiling_configs": 2,
            }
        ):
            Y_compiled = torch.compile(mm, dynamic=dynamic)(a, b)
            Y = mm(a, b)
            torch.testing.assert_close(Y_compiled, Y)

    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    def test_force_cutlass_backend_aoti_dynamic(self):
        class MyModel(torch.nn.Module):
            def forward(self, x, w):
                return x @ w

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": False,
                "max_autotune_gemm_backends": "CUTLASS",
                "cutlass.cutlass_max_profiling_configs": 2,
            }
        ):
            model = MyModel()
            M, N, K = 16, 32, 64
            dynamic_shapes = {
                "x": {0: M, 1: K},
                "w": {0: K, 1: N},
            }

            x = torch.randn(M, K).to(GPU_TYPE).half()
            w = torch.randn(N, K).to(GPU_TYPE).half().t()

            actual = AOTIRunnerUtil.run(
                model,
                (x, w),
                dynamic_shapes=dynamic_shapes,
            )
            expected = model(x, w)
            torch.testing.assert_close(expected, actual)

    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    def test_force_cutlass_backend_aoti_cexpr_codegen(self):
        class MyModel(torch.nn.Module):
            def forward(self, x, w):
                x0, x1 = x.shape
                x = x.reshape(x0 // 2, x1, 2)[:, :, 0]
                x = x.contiguous()
                x = x.as_strided(x.size(), x.stride())

                return x @ w

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": False,
                "max_autotune_gemm_backends": "CUTLASS",
                "cutlass.cutlass_max_profiling_configs": 2,
            }
        ):
            model = MyModel()
            M, N, K = 128, 64, 64
            dynamic_shapes = {
                "x": {0: Dim.DYNAMIC},
                "w": None,
            }

            x = torch.randn(M, K).to(GPU_TYPE).half()
            w = torch.randn(N, K).to(GPU_TYPE).half().t()

            actual = AOTIRunnerUtil.run(
                model,
                (x, w),
                dynamic_shapes=dynamic_shapes,
            )
            expected = model(x, w)
            torch.testing.assert_close(expected, actual)

    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    @skipXPUIf(True, "streamk kernels not supported on xpu cutlass backend yet")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    def test_aoti_workspace_ptr(self):
        class MyModel(torch.nn.Module):
            def forward(self, x, w):
                return x @ w

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": False,
                "max_autotune_gemm_backends": "CUTLASS",
                "cutlass.cutlass_op_allowlist_regex": "128x256x64.*stream_k",
                "cutlass.cutlass_max_profiling_configs": 1,
            }
        ):
            model = MyModel()
            M, N, K = 200, 5216, 10_432

            x = torch.randn(M, K).to(GPU_TYPE).half()
            w = torch.randn(N, K).to(GPU_TYPE).half().t()

            if SM120OrLater:
                with self.assertRaisesRegex(InductorError, r".*NoValidChoicesError.*"):
                    AOTIRunnerUtil.run(
                        model,
                        (x, w),
                    )
                return

            actual = AOTIRunnerUtil.run(
                model,
                (x, w),
            )
            expected = model(x, w)
            torch.testing.assert_close(expected, actual, atol=0.01, rtol=0.01)

    # TODO: Enable dynamic test cases when dynamic support is added.
    @unittest.skipIf(not SM80OrLater or SM90OrLater, "need sm_8x exactly")
    @parametrize("dynamic", (False,))
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_max_autotune_cutlass_backend_sparse_semi_structured_mm(
        self, dynamic: bool
    ):
        """
        Make sure autotuning mm in sub processes work without crashes.
        """

        SparseSemiStructuredTensor._FORCE_CUTLASS = True

        def mm(a, b):
            return torch.mm(a, b)

        m, n, k = 32, 8, 64
        mask = torch.tensor([0, 0, 1, 1]).tile(m, k // 4).to(GPU_TYPE).half()
        a = torch.rand(m, k).to(GPU_TYPE).half() * mask
        a_sparse = to_sparse_semi_structured(a)
        b = torch.rand(k, n).to(GPU_TYPE).half()

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": True,
                "max_autotune_gemm_backends": "CUTLASS",
                "cutlass.cutlass_max_profiling_configs": 2,
                "autotune_local_cache": True,
            }
        ):
            Y_compiled = torch.compile(mm, dynamic=dynamic)(a_sparse, b)
            Y = mm(a, b)
            torch.testing.assert_close(Y_compiled, Y)
            # The benchmark policy in the key depends on max_autotune, so build
            # it while the autotuning config is still patched in.
            cache_key = create_benchmark_cache_key(
                f"[('cuda', 'torch.float16', {m}, {k // 2}, {k // 2}, 1, 0), "
                f"('cuda', 'torch.int16', {m}, {k // 16}, {k // 16}, 1, 0), "
                f"('cuda', 'torch.float16', {k}, {n}, {n}, 1, 0)]",
                "cuda",
                benchmark_with_cudagraphs=False,
            )

        cache = torch._inductor.codecache.LocalCache().lookup(
            "sparse_semi_structured_mm"
        )
        if cache is None:
            raise AssertionError("cache is None")
        timings = cache[cache_key][fp32_matmul_precision_key()]
        cutlass_kernels_count = 0
        for kernel, duration in timings.items():
            if kernel.startswith("cutlass_gemm") and not math.isinf(duration):
                cutlass_kernels_count += 1
        if cutlass_kernels_count <= 0:
            raise AssertionError(
                f"Expected cutlass_kernels_count > 0, got {cutlass_kernels_count}"
            )

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM12X
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_cutlass_backend_op_denylist(
        self,
    ):
        def my_addmm(x, a, b, alpha, beta):
            return torch.addmm(x, a, b, alpha=beta, beta=alpha)

        x = torch.randn((128, 128)).to(GPU_TYPE).half()
        a = torch.randn(128, 128).to(GPU_TYPE).half()
        b = torch.randn(128, 128).to(GPU_TYPE).half().t()

        with fresh_cache():
            with config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "CUTLASS",
                    "cutlass.cutlass_max_profiling_configs": 2,
                    "cutlass.cutlass_op_allowlist_regex": "",
                    "cutlass.cutlass_op_denylist_regex": "pingpong",
                }
            ):
                with mock.patch(
                    "torch._inductor.kernel.mm.autotune_select_algorithm",
                    wraps=select_no_algorithm,
                ) as sa:
                    with self.assertRaisesRegex(
                        InductorError, r".*NoValidChoicesError.*"
                    ):
                        torch.compile(my_addmm, dynamic=False)(x, a, b, 1.0, 2.0)
                    args, _ = sa.call_args
                    op_name, choices, _, __ = args
                    if op_name != "addmm":
                        raise AssertionError(
                            f"Expected op_name 'addmm', got {op_name!r}"
                        )
                    cuda_template_count = 0
                    for choice in choices:
                        if isinstance(choice, CUTLASSTemplateCaller):
                            choice_info = choice.info_dict()
                            op_conf_name = choice_info.get("op_conf_name", "")
                            if not isinstance(op_conf_name, str):
                                raise AssertionError(
                                    f"Expected op_conf_name to be str, got {type(op_conf_name)}"
                                )
                            if "pingpong" in op_conf_name:
                                raise AssertionError(
                                    "All pingpong Kernels should have been filtered"
                                )
                            cuda_template_count += 1
                    if cuda_template_count <= 0:
                        raise AssertionError("No CUTLASSTemplateCaller choices")

    @skipXPUIf(True, "Intel cutlass doesn't have pingpong kernels yet")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM12X
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_cutlass_backend_op_allowlist(
        self,
    ):
        def addmm(x, a, b, alpha, beta):
            return torch.addmm(x, a, b, alpha=alpha, beta=beta)

        x = torch.randn((128, 128)).to(GPU_TYPE).half()
        a = torch.randn(128, 128).to(GPU_TYPE).half()
        b = torch.randn(128, 128).to(GPU_TYPE).half().t()
        allowlist_regex = "stream_k" if SM100OrLater else "pingpong"

        with fresh_cache():
            with config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "CUTLASS",
                    "cutlass.cutlass_max_profiling_configs": 2,
                    "cutlass.cutlass_op_allowlist_regex": allowlist_regex,
                    "cutlass.cutlass_op_denylist_regex": None,
                }
            ):
                with mock.patch(
                    "torch._inductor.kernel.mm.autotune_select_algorithm",
                    wraps=select_no_algorithm,
                ) as sa:
                    with self.assertRaisesRegex(
                        InductorError, r".*NoValidChoicesError.*"
                    ):
                        torch.compile(addmm, dynamic=False)(x, a, b, 1.0, 1.0)
                    args, _ = sa.call_args
                    op_name, choices, _, __ = args
                    if op_name != "addmm":
                        raise AssertionError(
                            f"Expected op_name 'addmm', got {op_name!r}"
                        )
                    cuda_template_count = 0
                    for choice in choices:
                        if isinstance(choice, CUTLASSTemplateCaller):
                            choice_info = choice.info_dict()
                            op_conf_name = choice_info.get("op_conf_name", "")
                            if not isinstance(op_conf_name, str):
                                raise AssertionError(
                                    f"Expected op_conf_name to be str, got {type(op_conf_name)}"
                                )
                            if allowlist_regex not in op_conf_name:
                                raise AssertionError(
                                    f"Only {allowlist_regex} kernels should have been allowed"
                                )
                            cuda_template_count += 1
                    if cuda_template_count <= 0:
                        raise AssertionError("No CUTLASSTemplateCaller choices")

    @skipXPUIf(True, "fp8 not supported on xpu cutlass backend yet")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM12X
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_cutlass_backend_fp8_scaled_mm_fast_accum_filtering(
        self,
    ):
        float8_dtype = torch.float8_e4m3fn
        # Only bf16 output type is supported for row-wise scaling, not fp32
        output_dtype: torch.dtype = torch.bfloat16
        device = GPU_TYPE
        M, K, N = 128, 128, 128  # Matmul Y = X [M, K] x W [N, K]
        x = torch.randn(M, K, dtype=output_dtype, device=device)
        w = torch.randn(N, K, dtype=output_dtype, device=device)
        bias = None
        # quantize weight (prior to inference)
        w_fp8, w_inverse_scale = _quantize_rowwise(w, float8_dtype)
        w_t_fp8 = w_fp8.t()
        w_inverse_scale = w_inverse_scale.t()  # scale_b should be (1, N)

        # quantize input x
        x_fp8, x_inverse_scale = _quantize_rowwise(x, float8_dtype)

        def linear(
            x_fp8, x_inverse_scale, w_t_fp8, w_inverse_scale, bias, use_fast_accum
        ):
            y = torch._scaled_mm(
                x_fp8,
                w_t_fp8,
                x_inverse_scale,
                w_inverse_scale,
                bias,
                out_dtype=output_dtype,
                use_fast_accum=use_fast_accum,
            )
            return y

        linear_compiled = torch.compile(linear, backend="inductor")

        def run_test(use_fast_accum):
            with fresh_cache():
                with config.patch(
                    {
                        "max_autotune": True,
                        "max_autotune_gemm_backends": "CUTLASS",
                        "cutlass.cutlass_max_profiling_configs": 2,
                    }
                ):
                    with mock.patch(
                        "torch._inductor.kernel.mm.autotune_select_algorithm",
                        wraps=select_no_algorithm,
                    ) as sa:
                        with self.assertRaisesRegex(
                            InductorError, r".*NoValidChoicesError.*"
                        ):
                            linear_compiled(
                                x_fp8,
                                x_inverse_scale,
                                w_t_fp8,
                                w_inverse_scale,
                                bias,
                                use_fast_accum,
                            )

                        args, _ = sa.call_args
                        _, choices, _, _ = args
                        cuda_template_count = 0
                        for choice in choices:
                            if isinstance(choice, CUTLASSTemplateCaller):
                                choice_info = choice.info_dict()
                                op_conf_name = choice_info.get("op_conf_name", "")
                                if not isinstance(op_conf_name, str):
                                    raise AssertionError(
                                        f"Expected op_conf_name to be str, got {type(op_conf_name)}"
                                    )
                                if use_fast_accum:
                                    if "fastaccum" not in op_conf_name:
                                        raise AssertionError(
                                            "Only fastaccum Kernels should have been allowed"
                                        )
                                else:
                                    if "fastaccum" in op_conf_name:
                                        raise AssertionError(
                                            "fastaccum Kernels should have been filtered"
                                        )
                                cuda_template_count += 1
                        if cuda_template_count <= 0:
                            raise AssertionError("No CUTLASSTemplateCaller choices")

        if not SM100OrLater:
            run_test(True)
        run_test(False)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM12X
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_cutlass_backend_shape_coverage_mm(
        self,
    ):
        """
        Checks if cutlass backend produces some ops for a variety of shapes.

        This test doesn't compile and check the correctness of the ops.

        NOTE: K has to be even.
        """

        inputs = [
            (
                torch.randn(128, 500).to(GPU_TYPE).half(),
                torch.randn(500, 576).to(GPU_TYPE).half(),
            ),
            (
                torch.randn(500, 128).to(GPU_TYPE).half(),
                torch.randn(128, 576).to(GPU_TYPE).half(),
            ),
            (
                torch.randn(128, 250).to(GPU_TYPE).half(),
                torch.randn(250, 576).to(GPU_TYPE).half(),
            ),
            (
                torch.randn(250, 128).to(GPU_TYPE).half(),
                torch.randn(128, 576).to(GPU_TYPE).half(),
            ),
            (
                torch.randn(125, 128).to(GPU_TYPE).half(),
                torch.randn(128, 576).to(GPU_TYPE).half(),
            ),
        ]

        with (
            fresh_cache(),
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "CUTLASS",
                    "cutlass.cutlass_max_profiling_configs": 2,
                }
            ),
            mock.patch(
                "torch._inductor.kernel.mm.autotune_select_algorithm",
                wraps=select_no_algorithm,
            ) as sa,
        ):
            for input in inputs:
                A, B = input
                M, K = A.shape
                _, N = B.shape

                with self.assertRaisesRegex(InductorError, r".*NoValidChoicesError.*"):
                    torch.compile(torch.mm, dynamic=False)(*input)

                self.assertTrue(
                    sa.called,
                    lambda msg: f"{msg}\nautotune_select_algorithm was not called  with shape M={M}, N={N}, K={K}",
                )
                args, _ = sa.call_args
                op_name, choices, _, __ = args
                if op_name != "mm":
                    raise AssertionError(f"Expected op_name 'mm', got {op_name!r}")
                cuda_template_count = 0
                for choice in choices:
                    if isinstance(choice, CUTLASSTemplateCaller):
                        choice_info = choice.info_dict()
                        op_conf_name = choice_info.get("op_conf_name", "")
                        if not isinstance(op_conf_name, str):
                            raise AssertionError(
                                f"Expected op_conf_name to be str, got {type(op_conf_name)}"
                            )
                        cuda_template_count += 1

                self.assertGreater(
                    cuda_template_count,
                    0,
                    lambda msg: f"{msg}\n"
                    + (
                        "No CUTLASSTemplateCaller choices found for matmul with shape "
                        f"M={M}, N={N}, K={K}"
                    ),
                )

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM80OrLater, "need sm_80")
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_get_max_alignment(self):
        l4 = FixedLayout(
            torch.device("cpu"), torch.half, size=[1, 2, 4], stride=[0, 4, 1]
        )
        m4 = get_max_alignment(l4)
        self.assertEqual(
            m4, 4, "Wrong max alignment. Should have been 4. (simple, contiguous case)"
        )

        l4_2 = FixedLayout(
            torch.device("cpu"), torch.half, size=[1, 4, 2], stride=[0, 1, 4]
        )
        m4_2 = get_max_alignment(l4_2)
        self.assertEqual(
            m4_2,
            4,
            "Wrong max alignment. Should have been 4. Did not deal with strides correctly",
        )

        l1 = FixedLayout(
            torch.device("cpu"), torch.half, size=[2, 4, 2], stride=[23, 1, 4]
        )
        m1 = get_max_alignment(l1)
        self.assertEqual(
            m1,
            1,
            "Wrong max alignment. Should have been 1. Did not take stride into account correctly",
        )

        l2 = FixedLayout(
            torch.device("cpu"), torch.half, size=[1, 2, 4], stride=[0, 4, 1], offset=6
        )
        m2 = get_max_alignment(l2)
        self.assertEqual(
            m2, 2, "Wrong max alignment. Should have been 2. (due to choice of offset)"
        )

        l8 = FixedLayout(
            torch.device("cpu"),
            torch.half,
            size=[2, 2, 8],
            stride=[32, 8, 1],
            offset=24,
        )
        m8 = get_max_alignment(l8)
        self.assertEqual(m8, 8, "Wrong max alignment. Should have been 8.")

        l4 = FixedLayout(
            torch.device("cpu"),
            torch.float32,
            size=[2, 2, 8],
            stride=[32, 8, 1],
            offset=24,
        )
        m4 = get_max_alignment(l4)
        self.assertEqual(
            m4, 4, "Wrong max alignment. Should have been 4 (due to float32 dtype )."
        )

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_standalone_runner(self):
        max_autotune_gemm_backends = "CUTLASS"

        a = torch.randn(128, 16).to(GPU_TYPE).half()
        b = torch.randn(128, 16).to(GPU_TYPE).half().t()

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": max_autotune_gemm_backends,
                "cutlass.cutlass_max_profiling_configs": 2,
                "cutlass.generate_test_runner": True,  # put standalone runner in the generated code
            }
        ):
            from tempfile import NamedTemporaryFile

            from torch._inductor.codegen.cutlass.utils import (
                cutlass_standalone_runner_compile_command,
                CUTLASSCompileSourceCapturingContext,
            )

            # Run compilation, check results just in case, and save
            # CUTLASS-based generated code.
            with CUTLASSCompileSourceCapturingContext(GPU_TYPE) as ctx:
                compiled = torch.compile(torch.mm, dynamic=False)

                expected = torch.mm(a, b)
                actual = compiled(a, b)

                torch.testing.assert_close(actual, expected)

                sources = ctx.sources

            if len(sources) < 1:
                raise AssertionError(f"Expected len(sources) >= 1, got {len(sources)}")

            # Get names for temporary source and executable files.
            suffix = ".cpp" if GPU_TYPE == "xpu" else ".cu"
            cu_file = NamedTemporaryFile("w", suffix=suffix, delete=False)  # noqa: SIM115
            cu_file.close()
            exe_file = NamedTemporaryFile("w", suffix="", delete=False)  # noqa: SIM115
            exe_file.close()

            # Save the generated code into the .cu file.
            with open(cu_file.name, "w") as file:
                file.write(sources[0])

            # Get command to compile .cu file, and run the
            # compilation.
            command = cutlass_standalone_runner_compile_command(
                GPU_TYPE, Path(cu_file.name), Path(exe_file.name)
            )

            if IS_FBCODE:
                # hack to bypass the following error:
                # error while loading shared libraries: IX}: invalid mode for dlopen(): Invalid argument
                platform_path = sysconfig.get_config_var("LIBDIR")
                cuda_path = os.path.realpath(os.path.join(platform_path, "libcuda.so"))
                command = command.replace("-lcuda ", f"-L{cuda_path} ")

            repro_message = (
                f"Reproduce with: {command}\n"
                f"exe_file.name: {exe_file.name}\n"
                f"cu_file.name: {cu_file.name}\n"
            )

            retcode = os.system(command)
            self.assertEqual(retcode, 0, repro_message)

            # Run the executable generated.
            if not IS_FBCODE or not IN_RE_WORKER:
                retcode = os.system(exe_file.name)
                self.assertEqual(retcode, 0, repro_message)

            # Remove temporary files.
            os.remove(cu_file.name)
            os.remove(exe_file.name)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM12X
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_cutlass_backend_integration(self):
        """
        Test if cutlass backend can be autotune with other backends
        """

        def mm(a, b):
            return a @ b

        a = torch.randn(128, 16).to(GPU_TYPE).half()
        b = torch.randn(128, 16).to(GPU_TYPE).half().t()

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "ATEN,TRITON,CUTLASS",
                "cutlass.cutlass_max_profiling_configs": 2,
                # needed for log searching
                "fx_graph_cache": False,
                "fx_graph_remote_cache": False,
            }
        ):
            with (
                log_settings("+inductor"),
                self.assertLogs(
                    logger="torch._inductor.codegen.cutlass", level=logging.DEBUG
                ) as test_log,
            ):
                Y_compiled = torch.compile(mm, dynamic=False)(a, b)
                Y = mm(a, b)
                torch.testing.assert_close(Y_compiled, Y)

            output = "\n".join(record.getMessage() for record in test_log.records)

            match = re.search(
                r"Got cutlass configs: total number of ops: (\d+)", output
            )
            if not match:
                raise AssertionError("Expect to find the cutlass configs log")
            num_ops = int(match.group(1))
            self.assertTrue(num_ops > 0, "The number of ops should be greater than 0")

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @expectedFailureXPU
    def test_maybe_append_choice_caching(self):
        """
        Test if maybe_append_choice's caching leads to correct results and
        shorter maybe_append_choice time.
        """

        NUM_ITERATIONS = 10

        class TestModule(torch.nn.Module):
            def forward(self, A, B):
                for _ in range(NUM_ITERATIONS):
                    A = A @ B / 32
                return A

        model = TestModule().to(GPU_TYPE)
        A = torch.randn(1024, 1024, dtype=torch.bfloat16, device=GPU_TYPE)
        B = torch.randn(1024, 1024, dtype=torch.bfloat16, device=GPU_TYPE).t()

        expected = model(A, B)

        # Track render calls
        from torch._inductor.codegen.cutlass.gemm_template import CUTLASSGemmTemplate

        original_render = CUTLASSGemmTemplate.render
        render_call_count = 0

        def counting_render(self, *args, **kwargs):
            nonlocal render_call_count
            render_call_count += 1
            return original_render(self, *args, **kwargs)

        with mock.patch.object(CUTLASSGemmTemplate, "render", counting_render):
            with config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "CUTLASS",
                    "fx_graph_cache": False,
                    "fx_graph_remote_cache": False,
                    "cutlass.enable_caching_codegen": True,
                    "cutlass.cutlass_max_profiling_configs": 2,
                }
            ):
                compiled_model = torch.compile(model, fullgraph=True)
                actual = compiled_model(A, B)

        torch.testing.assert_close(actual, expected)

        self.assertEqual(render_call_count, NUM_ITERATIONS + 2)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_multiple_mm(self):
        """
        Test multiple matrix multiplications with different shapes in a single nn.Module.
        """

        class MultipleMMModel(torch.nn.Module):
            def forward(self, a, b, c, d):
                # First mm with shape (128, 64) @ (64, 32) -> (128, 32)
                mm1 = a @ b
                # Second mm with shape (256, 128) @ (128, 64) -> (256, 64)
                mm2 = c @ d
                return mm1, mm2

        model = MultipleMMModel().to(GPU_TYPE)

        # Create tensors with different shapes
        a = torch.randn(128, 64).to(GPU_TYPE).half()
        b = torch.randn(32, 64).to(GPU_TYPE).half().t()
        c = torch.randn(256, 128).to(GPU_TYPE).half()
        d = torch.randn(64, 128).to(GPU_TYPE).half().t()

        # Track render calls
        from torch._inductor.codegen.cutlass.gemm_template import CUTLASSGemmTemplate

        original_render = CUTLASSGemmTemplate.render
        render_call_count = 0

        def counting_render(self, *args, **kwargs):
            nonlocal render_call_count
            render_call_count += 1
            return original_render(self, *args, **kwargs)

        with mock.patch.object(CUTLASSGemmTemplate, "render", counting_render):
            with config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "CUTLASS",
                    "cutlass.cutlass_max_profiling_configs": 2,
                    "fx_graph_cache": False,
                    "fx_graph_remote_cache": False,
                    "cutlass.enable_caching_codegen": True,
                }
            ):
                # Get expected results
                expected = model(a, b, c, d)

                # Compile and run
                compiled_model = torch.compile(model)
                actual = compiled_model(a, b, c, d)

                # Verify results
                torch.testing.assert_close(actual, expected)

        num_matmuls = 2
        expected_count = num_matmuls + num_matmuls * 2
        self.assertEqual(render_call_count, expected_count)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_multiple_mm_with_dynamic_shape(self):
        """
        Test multiple matrix multiplications where one has dynamic shapes.
        """

        class MultipleMMDynamicModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.c = torch.randn(64, 256).to(GPU_TYPE).half()
                self.d = torch.randn(128, 256).to(GPU_TYPE).half().t()

            def forward(self, a, b):
                # dynamic shape matmul
                mm1 = a @ b
                # static shape matmul
                mm2 = self.c @ self.d
                return mm1, mm2

        model = MultipleMMDynamicModel().to(GPU_TYPE)

        # Create tensors with different shapes
        a = torch.randn(128, 64).to(GPU_TYPE).half()
        b = torch.randn(32, 64).to(GPU_TYPE).half().t()

        # Track render calls
        from torch._inductor.codegen.cutlass.gemm_template import CUTLASSGemmTemplate

        original_render = CUTLASSGemmTemplate.render
        render_call_count = 0

        def counting_render(self, *args, **kwargs):
            nonlocal render_call_count
            render_call_count += 1
            return original_render(self, *args, **kwargs)

        with mock.patch.object(CUTLASSGemmTemplate, "render", counting_render):
            with config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "CUTLASS",
                    "cutlass.cutlass_max_profiling_configs": 2,
                    "fx_graph_cache": False,
                    "fx_graph_remote_cache": False,
                    "cutlass.enable_caching_codegen": True,
                }
            ):
                # Get expected results
                expected = model(a, b)

                # Compile and run
                compiled_model = torch.compile(model, dynamic=True)
                actual = compiled_model(a, b)

                # Verify results
                torch.testing.assert_close(actual, expected)

        num_matmuls = 2
        expected_count = num_matmuls + num_matmuls * 2
        self.assertEqual(render_call_count, expected_count)

    @unittest.skipIf(not SM90OrLater, "need sm_90")
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_input_freeze_keeps_triton_choices(self):
        # Triton choices are built first and snapshot the current input order, so
        # CUTLASS must not reorder a computed transpose when it freezes its inputs.
        from torch._inductor.codegen.cutlass.kernel import CUTLASSTemplateCaller
        from torch._inductor.select_algorithm import (
            AlgorithmSelectorCache,
            TritonTemplateCaller,
        )

        def fn(x, w):
            return (x.t() * 2) @ w

        choices = []
        do_autotuning = AlgorithmSelectorCache.do_autotuning

        def record_choices(self, *args, **kwargs):
            choices.extend(args[5])
            return do_autotuning(self, *args, **kwargs)

        x, w = torch.randn(2, 128, 128, device=GPU_TYPE, dtype=torch.bfloat16)
        with (
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "ATEN,TRITON,CUTLASS",
                    "cutlass.cutlass_max_profiling_configs": 1,
                }
            ),
            mock.patch.object(AlgorithmSelectorCache, "do_autotuning", record_choices),
        ):
            actual = torch.compile(fn)(x, w)
        self.assertEqual(actual, fn(x, w), atol=1.0, rtol=2e-2)
        self.assertTrue(any(isinstance(c, CUTLASSTemplateCaller) for c in choices))
        self.assertTrue(any(isinstance(c, TritonTemplateCaller) for c in choices))

    @unittest.skipIf(not SM90OrLater, "need sm_90")
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_bmm_padded_operands(self):
        # Padding widens the batch stride past M * K. The second bmm has the same
        # shapes but is a graph output, which is not padded, so it must not reuse
        # the code generated for the first one.
        from torch._inductor.utils import run_and_get_code

        def fn(a, b):
            padded = torch.bmm(a.cos(), b.sin()).relu().sum(-1)
            return padded, torch.bmm(a.sin(), b.cos())

        a, b = torch.randn(2, 4, 104, 104, device=GPU_TYPE, dtype=torch.bfloat16)
        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "CUTLASS",
                "cutlass.cutlass_max_profiling_configs": 1,
                "comprehensive_padding": True,
                "padding_stride_threshold": 0,
            }
        ):
            actual, codes = run_and_get_code(torch.compile(fn), a, b)
        self.assertIn("async_compile.cuda", "\n".join(codes))
        self.assertEqual(actual, fn(a, b), atol=1.0, rtol=2e-2)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_cutlass_backend_matmul_same_tensor(self):
        max_autotune_gemm_backends = "CUTLASS"

        M = 128
        A = torch.randn(M, M).to(GPU_TYPE).half()

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": max_autotune_gemm_backends,
                "cutlass.cutlass_max_profiling_configs": 2,
            }
        ):
            compiled = torch.compile(torch.mm)

            torch.testing.assert_close(A @ A.t(), compiled(A, A.t()))

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_cutlass_backend_matmul_nonzero_offset(self):
        max_autotune_gemm_backends = "CUTLASS"

        M = 129
        A = torch.randn(M, M - 1).to(GPU_TYPE).half()

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": max_autotune_gemm_backends,
                "cutlass.cutlass_max_profiling_configs": 2,
            }
        ):
            compiled = torch.compile(torch.mm)
            torch.testing.assert_close(
                A[1:, :] @ A[1:, :].t(), compiled(A[1:, :], A[1:, :].t())
            )

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    def test_flexible_layout(self):
        class TestModel(torch.nn.Module):
            def forward(self, B):
                A = torch.zeros_like(B)
                return A @ B.t()

        M = 1024
        B = torch.randn(M, M).to(GPU_TYPE).half()
        model = TestModel().to(GPU_TYPE)

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "CUTLASS",
                "cutlass.cutlass_max_profiling_configs": 1,
            }
        ):
            _ = torch.compile(model)(B)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    @use_evt_config
    def test_evt_flexible_layout(self):
        class TestModel(torch.nn.Module):
            def forward(self, B):
                A = torch.zeros_like(B)
                return (A @ B.t()).relu()

        M = 1024
        B = torch.randn(M, M).to(GPU_TYPE).half()
        model = TestModel().to(GPU_TYPE).half()

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "CUTLASS",
                "cutlass.cutlass_max_profiling_configs": 1,
            }
        ):
            _ = torch.compile(model)(B)

        self.assertEqual(
            torch._dynamo.utils.counters["inductor"]["cutlass_epilogue_fusion_counter"],
            1,
        )

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    def test_filtered_ops_cache(self):
        class TestModel(torch.nn.Module):
            def forward(self, B):
                A = torch.zeros_like(B)
                for _ in range(100):
                    A = A @ B.t()
                return A

        M = 1024
        B = torch.randn(M, M).to(GPU_TYPE).half()
        model = TestModel().to(GPU_TYPE)

        counters.clear()
        with (
            fresh_cache(),
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "CUTLASS",
                    "cutlass.cutlass_max_profiling_configs": 1,
                }
            ),
        ):
            _ = torch.compile(model)(B)

        # All 100 matmuls share one input shape/dtype/layout, so they map to a
        # single filtered-ops cache key: op filtering runs exactly once (one
        # miss) and the remaining lowerings hit the cache.
        self.assertEqual(counters["inductor"]["cutlass_filtered_ops_cache_miss"], 1)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    @parametrize("use_aoti", (False, True))
    def test_compilation_time(self, use_aoti):
        M = 1024
        A = torch.randn(M, M).to(GPU_TYPE).half()
        B = torch.randn(M, M).to(GPU_TYPE).half().t()

        class MyModel(torch.nn.Module):
            def forward(self, a, b):
                return a @ b

        model = MyModel().to(GPU_TYPE)
        expected = model(A, B)

        start_time = time.time()
        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "CUTLASS",
                "cutlass.cutlass_max_profiling_configs": 1,
            }
        ):
            if use_aoti:
                actual = AOTIRunnerUtil.run(
                    model,
                    (A, B),
                )
            else:
                actual = torch.compile(model, fullgraph=True)(A, B)

            if GPU_TYPE == "xpu":
                atol = 1e-4  # default is 1e-5
                rtol = 1e-3  # default is 1e-3
                expected_time = 100
            else:
                atol = None
                rtol = None
                expected_time = 120
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        self.assertTrue(time.time() - start_time < expected_time)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @use_evt_config
    @evt_basic_cases
    def test_evt_fusions_basic(self, op, shape):
        class TestModel(torch.nn.Module):
            def forward(self, a, b, extra_args):
                res = (a @ b).relu()  # add extra activation to not hit addmm path
                return op(res, *extra_args)

        self.run_evt_test(TestModel(), op, shape)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @use_evt_config
    def test_evt_reshaped_external_read_fusion(self):
        """
        Regression test: when an epilogue node reads an external buffer whose
        shape is a compatible reshape of the GEMM output (e.g. [128, 128, 128]
        vs the 2D template output [16384, 128] where 128*128 == 16384), the
        CUTLASS EVT shape propagation used to raise a dimension mismatch:
            RuntimeError: Dimension mismatch between accum(1, 16384, 128),
            arg(128, 128, 128).
        The external read is now normalized to the 2D template shape (valid
        because the read is contiguous, so the row-major flatten is
        memory-equivalent), allowing the epilogue to be fused and producing
        correct results.
        """
        torch._dynamo.utils.counters.clear()
        M, N, K = 16384, 128, 256
        reshaped = (128, 128, N)  # 128 * 128 == M

        class TestModel(torch.nn.Module):
            def forward(self, a, b, bias3d):
                out = a @ b  # (M, N)
                out = out.reshape(*reshaped)  # (128, 128, N)
                out = out + bias3d  # external read with the reshaped shape
                return out.relu()

        a = torch.randn(M, K, device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn(K, N, device=GPU_TYPE, dtype=torch.float16)
        bias3d = torch.randn(*reshaped, device=GPU_TYPE, dtype=torch.float16)

        model = TestModel().to(GPU_TYPE)
        ref = model(a, b, bias3d)
        result = torch.compile(model, fullgraph=True)(a, b, bias3d)
        torch.testing.assert_close(result, ref, atol=1e-2, rtol=1e-2)
        self.assertEqual(
            torch._dynamo.utils.counters["inductor"]["cutlass_epilogue_fusion_counter"],
            1,
        )

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @use_evt_config
    @evt_bin_ops
    def test_evt_broadcasting(self, op):
        class TestModel(torch.nn.Module):
            def forward(self, a, b, extra_args):
                acc = a @ b
                return acc, op(acc.relu(), *extra_args)

        M = 1024
        N = 512
        a = torch.ones(M, N).to(GPU_TYPE).half()
        b = torch.ones(N, N).to(GPU_TYPE).half().t()
        extra_args = gen_args(op, (M, N))
        model = TestModel().to(GPU_TYPE)

        result = torch.compile(model)(a, b, extra_args)
        ref_result = model(a, b, extra_args)

        self.assertEqual(
            torch._dynamo.utils.counters["inductor"]["cutlass_epilogue_fusion_counter"],
            1,
        )
        torch.testing.assert_close(result, ref_result)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @use_evt_config
    @evt_un_ops
    def test_evt_activations(self, op):
        class TestModel(torch.nn.Module):
            def forward(self, a, b, extra_args):
                acc = a @ b
                return acc, op(acc, *extra_args)

        M = 1024
        N = 512
        a = torch.randn(M, N).to(GPU_TYPE).half()
        b = torch.randn(N, N).to(GPU_TYPE).half().t()
        extra_args = gen_args(op, (M, N))
        model = TestModel().to(GPU_TYPE)

        result = torch.compile(model)(a, b, extra_args)
        ref_result = model(a, b, extra_args)

        self.assertEqual(
            torch._dynamo.utils.counters["inductor"]["cutlass_epilogue_fusion_counter"],
            1,
        )
        torch.testing.assert_close(result, ref_result, atol=1e-2, rtol=1e-2)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @use_evt_config
    def test_evt_scalar_constant(self):
        # Python scalar literals in the epilogue (e.g. * 0.5, - 1.0) are lowered
        # by the CUTLASS EVT frontend into immediate-constant ("imm_*") nodes.
        # These are not input buffers, so EVT arg rendering must recover the
        # constant value and emit it as a scalar (see get_constant_value /
        # constant handling in evt_extensions.py); without it the renderer
        # raises KeyError on the imm_ name. The negative literal additionally
        # exercises the name-parsing fallback for signed immediates.
        class TestModel(torch.nn.Module):
            def forward(self, a, b):
                return (a @ b) * 0.5 - 1.0

        M = 1024
        N = 512
        a = torch.randn(M, N).to(GPU_TYPE).half()
        b = torch.randn(N, N).to(GPU_TYPE).half().t()
        model = TestModel().to(GPU_TYPE)

        result = torch.compile(model)(a, b)
        ref_result = model(a, b)

        self.assertEqual(
            torch._dynamo.utils.counters["inductor"]["cutlass_epilogue_fusion_counter"],
            1,
        )
        torch.testing.assert_close(result, ref_result, atol=1e-2, rtol=1e-2)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @use_evt_config
    def test_evt_gelu(self):
        # gelu is decomposed by Inductor into x * 0.5 * (1 + erf(x / sqrt(2)));
        # the EVT codegen re-folds this back into the native CUTLASS GELU
        # functor (see _fuse_activations in python_evt.py).
        class TestModel(torch.nn.Module):
            def forward(self, a, b):
                return torch.nn.functional.gelu(a @ b)

        M = 1024
        N = 512
        a = torch.randn(M, N).to(GPU_TYPE).half()
        b = torch.randn(N, N).to(GPU_TYPE).half().t()
        model = TestModel().to(GPU_TYPE)

        result = torch.compile(model)(a, b)
        ref_result = model(a, b)

        self.assertEqual(
            torch._dynamo.utils.counters["inductor"]["cutlass_epilogue_fusion_counter"],
            1,
        )
        torch.testing.assert_close(result, ref_result, atol=1e-2, rtol=1e-2)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @use_evt_config
    def test_evt_silu_fusion(self):
        """Test that SiLU activation can be fused into GEMM epilogue via EVT."""

        class TestModel(torch.nn.Module):
            def forward(self, a, b):
                return torch.nn.functional.silu(a @ b)

        M, N = 1024, 512
        a = torch.randn(M, N, device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn(N, N, device=GPU_TYPE, dtype=torch.float16).t()
        model = TestModel().to(GPU_TYPE)

        result = torch.compile(model)(a, b)
        ref_result = model(a, b)

        self.assertEqual(
            torch._dynamo.utils.counters["inductor"]["cutlass_epilogue_fusion_counter"],
            1,
        )
        torch.testing.assert_close(result, ref_result, atol=1e-2, rtol=1e-2)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @use_evt_config
    # XPU's default batch_linear_lhs merges the two GEMMs into one wide GEMM, so
    # there is no GEMM + aux-load pair left for the EVT epilogue to fuse.
    @config.patch(post_grad_fusion_options={})
    def test_evt_llama_mlp_pattern(self):
        """Test the Llama MLP pattern: silu(x @ gate.T) * (x @ up.T)."""

        class LlamaMLP(torch.nn.Module):
            def forward(self, x, gate_w, up_w):
                return torch.nn.functional.silu(x @ gate_w.t()) * (x @ up_w.t())

        M, K, N = 256, 256, 256
        x = torch.randn(M, K, device=GPU_TYPE, dtype=torch.float16)
        gate_w = torch.randn(N, K, device=GPU_TYPE, dtype=torch.float16)
        up_w = torch.randn(N, K, device=GPU_TYPE, dtype=torch.float16)
        model = LlamaMLP().to(GPU_TYPE)

        ref_result = model(x, gate_w, up_w)
        result = torch.compile(model)(x, gate_w, up_w)

        self.assertGreaterEqual(
            torch._dynamo.utils.counters["inductor"]["cutlass_epilogue_fusion_counter"],
            1,
        )
        torch.testing.assert_close(result, ref_result, atol=1e-2, rtol=1e-2)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @use_evt_config
    def test_evt_aux_load_mul(self):
        """Test that multiplying GEMM output with an external buffer uses AuxLoad."""

        class TestModel(torch.nn.Module):
            def forward(self, a, b, aux):
                return (a @ b) * aux

        M, N, K = 256, 256, 256
        a = torch.randn(M, K, device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn(K, N, device=GPU_TYPE, dtype=torch.float16)
        aux = torch.randn(M, N, device=GPU_TYPE, dtype=torch.float16)
        model = TestModel().to(GPU_TYPE)

        result = torch.compile(model)(a, b, aux)
        ref_result = model(a, b, aux)

        self.assertEqual(
            torch._dynamo.utils.counters["inductor"]["cutlass_epilogue_fusion_counter"],
            1,
        )
        torch.testing.assert_close(result, ref_result, atol=1e-2, rtol=1e-2)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @use_evt_config
    @evt_all_ops
    def test_evt_mixed_dtypes(self, op):
        M = 1024
        N = 256

        fp32_tensor = torch.ones(M, N).to(GPU_TYPE).float()

        class TestModel(torch.nn.Module):
            def forward(self, a, b, extra_args):
                acc = a @ b
                out0 = op(acc.relu(), *extra_args)
                out1 = torch.add(out0, fp32_tensor)
                return out1

        model = TestModel().to(GPU_TYPE)
        a = torch.ones(M, N).to(GPU_TYPE).half()
        b = torch.ones(N, N).to(GPU_TYPE).half().t()
        extra_args = gen_args(op, (M, N), dtype=torch.float16)

        # baseline is cutlass kernel + triton
        # matches expected casting behavior
        with config.patch({"cutlass.cutlass_epilogue_fusion_enabled": False}):
            ref_result = torch.compile(model)(a, b, extra_args)

        self.assertEqual(
            torch._dynamo.utils.counters["inductor"]["cutlass_epilogue_fusion_counter"],
            0,
        )

        torch._dynamo.reset()
        result = torch.compile(model)(a, b, extra_args)

        self.assertEqual(
            torch._dynamo.utils.counters["inductor"]["cutlass_epilogue_fusion_counter"],
            1,
        )

        torch.testing.assert_close(result, ref_result)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @use_evt_config
    @evt_all_ops
    def test_evt_multi_op(self, op):
        class TestModel(torch.nn.Module):
            def forward(self, a, b, extra_args):
                acc = a @ b
                return torch.add(op(acc.relu(), *extra_args).relu(), acc)

        self.run_evt_test(TestModel(), op, (1024, 512))

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    @use_evt_config
    @evt_all_ops
    def test_evt_reuse_matmul_input(self, op):
        class TestModel(torch.nn.Module):
            def forward(self, a, b, extra_args):
                acc = a @ b
                return torch.add(op(acc.relu(), *extra_args).relu(), a)

        self.run_evt_test(TestModel(), op, (1024, 1024))  # shape needs to be square

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @use_evt_config
    @evt_all_ops
    @parametrize(
        "dynamic", (False, True)
    )  # To not drastically increase test time we only test dynamic on this test
    @xfailIfSM120OrLater
    def test_evt_multi_output(self, op, dynamic):
        class TestModel(torch.nn.Module):
            def forward(self, a, b, extra_args):
                acc = a @ b
                z0 = acc.relu()
                z = op(z0, *extra_args)
                y = z + z0
                return z, y

        M = 1024
        N = 512
        shapes = [(512, 512)] if not dynamic else [(1024, 64), (128, 256)]
        for i, shape in enumerate(shapes):
            M, N = shape
            a = torch.ones(M, N).to(GPU_TYPE).half()
            b = torch.ones(N, N).to(GPU_TYPE).half().t()
            extra_args = gen_args(op, (M, N))
            model = TestModel().to(GPU_TYPE)

            result = torch.compile(model)(a, b, extra_args)
            ref_result = model(a, b, extra_args)

            self.assertEqual(
                torch._dynamo.utils.counters["inductor"][
                    "cutlass_epilogue_fusion_counter"
                ],
                2 * (i + 1),
            )
            torch.testing.assert_close(result, ref_result)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @use_evt_config
    @evt_un_ops
    def test_evt_reshape(self, op):
        # mm [M, N] -> view [batch, seq, N] -> pointwise op
        class TestModel(torch.nn.Module):
            def forward(self, a, b, extra_args):
                # a is 3D [batch, seq, K], b is 2D [K, N]
                batch, seq = a.shape[0], a.shape[1]
                acc = a.view(-1, a.shape[-1]) @ b
                acc = acc.view(batch, seq, -1)
                return op(acc, *extra_args)

        N = 512
        # Use batch=2, seq=512 so that M=batch*seq=1024.
        # Use ones (like run_evt_test) to avoid fp16 numerical noise.
        a = torch.ones(2, 512, N).to(GPU_TYPE).half()
        b = torch.ones(N, N).to(GPU_TYPE).half().t()
        extra_args = gen_args(op, (2, 512, N))
        model = TestModel().to(GPU_TYPE)

        result = torch.compile(model)(a, b, extra_args)
        ref_result = model(a, b, extra_args)

        self.assertEqual(
            counters["inductor"]["cutlass_epilogue_fusion_counter"],
            1,
        )
        torch.testing.assert_close(result, ref_result)

    def _test_gemm_operation_serialization(
        self, arch: str, cuda_version: str, min_ops=1000
    ):
        """
        Testing serialization for GEMM operations generated by CUTLASS.
        This should cover GroupedGemmOperation as well.
        """
        full_ops = _gen_ops_cached(arch, cuda_version, GPU_TYPE)
        ops = pytree.tree_flatten(full_ops)[0]

        # sanity check
        self.assertGreater(len(ops), min_ops, "Too few ops generated")

        # test if configuration name is unique
        op_config_names = [op.configuration_name() for op in ops]
        self.assertEqual(len(op_config_names), len(set(op_config_names)))

        serializer = get_cutlass_operation_serializer()
        self.assertIsNotNone(serializer)

        serialized_ops = [serializer.serialize(op) for op in ops]
        deserialized_ops = [
            serializer.deserialize(serialized_op) for serialized_op in serialized_ops
        ]
        for op, deserialized_op in zip(ops, deserialized_ops, strict=False):
            self.assertTrue(_check_if_instances_equal(op, deserialized_op))

    @unittest.skipIf(not HAS_CUDA, "CUDA not available")
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    @parametrize("arch", ("90", "100"))
    @parametrize("cuda_version", ("12.4", "12.8"))
    def test_gemm_operation_serialization_cuda(self, arch: str, cuda_version: str):
        self._test_gemm_operation_serialization(arch, cuda_version)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @unittest.skipIf(not HAS_XPU, "XPU not available")
    @mock.patch.dict(os.environ, {"PATH": _get_path_without_sccache()})
    @parametrize("arch", ("Xe12", "Xe20"))
    @parametrize("xpu_version", ("20250201", "20250301"))
    def test_gemm_operation_serialization_xpu(self, arch: str, xpu_version: str):
        from torch._inductor.codegen.cutlass.utils import _normalize_xpu_arch

        arch = _normalize_xpu_arch(arch)
        self._test_gemm_operation_serialization(arch, xpu_version, min_ops=40)

    @unittest.skipIf(
        torch.cuda.is_available() and not PLATFORM_SUPPORTS_FP8,
        "FP8 is only supported on H100+",
    )
    @skipXPUIf(True, "XPU SYCL-TLA has not supported fp8 yet")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @fp8_config
    @parametrize("float8_dtype", (torch.float8_e4m3fn,))
    @parametrize(
        "shape",
        (
            (
                512,
                128,
                64,
            ),
        ),
    )
    @xfailIfSM120OrLater
    @parametrize("has_bias", (False, True))
    @parametrize("use_fast_accum", (False, True))
    @parametrize("input_dtype", (torch.bfloat16, torch.float16))
    def test_fp8_rowwise_scaling(
        self,
        float8_dtype: torch.dtype,
        shape: tuple[int, int, int],
        has_bias: bool,
        use_fast_accum: bool,
        input_dtype: torch.dtype,
    ):
        # Only bf16 output type is supported for row-wise scaling, not fp32
        output_dtype: torch.dtype = torch.bfloat16
        device = GPU_TYPE
        M, K, N = shape  # Matmul Y = X [M, K] x W [N, K]
        x = torch.randn(M, K, dtype=input_dtype, device=device)
        w = torch.randn(N, K, dtype=input_dtype, device=device)
        bias = None
        if has_bias:
            bias = torch.randn(N, device=device, dtype=input_dtype).to(torch.bfloat16)

        # quantize weight (prior to inference)
        w_fp8, w_inverse_scale = _quantize_rowwise(w, float8_dtype)
        w_t_fp8 = w_fp8.t()
        w_inverse_scale = w_inverse_scale.t()  # scale_b should be (1, N)

        # quantize input x
        x_fp8, x_inverse_scale = _quantize_rowwise(x, float8_dtype)

        def linear(x_fp8, x_inverse_scale, w_t_fp8, w_inverse_scale, bias):
            y = torch._scaled_mm(
                x_fp8,
                w_t_fp8,
                x_inverse_scale,
                w_inverse_scale,
                bias,
                out_dtype=output_dtype,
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
        linear_compiled = torch.compile(linear, backend="inductor")
        y_compiled = linear_compiled(
            x_fp8,
            x_inverse_scale,
            w_t_fp8,
            w_inverse_scale,
            bias,
        )
        self.assertEqual(y_eager.dtype, output_dtype)
        self.assertEqual(y_compiled.dtype, output_dtype)
        torch.testing.assert_close(y_eager, y_compiled, rtol=1e-2, atol=0.05)

    @unittest.skipIf(
        torch.cuda.is_available() and not PLATFORM_SUPPORTS_FP8,
        "FP8 is only supported on H100+",
    )
    @skipXPUIf(True, "XPU SYCL-TLA has not supported fp8 yet")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @fp8_config
    @parametrize("float8_dtype", (torch.float8_e4m3fn,))
    @parametrize(
        "shape",
        (
            (
                512,
                1024,
            ),
        ),
    )
    @xfailIfSM120OrLater
    @parametrize("use_fast_accum", (True,))
    @parametrize("use_aoti", (False, True))
    @parametrize("dynamic", (False, True))
    def test_fp8_rowwise_scaling_multiple_linear(
        self,
        float8_dtype: torch.dtype,
        shape: tuple[int, int],
        use_fast_accum: bool,
        use_aoti: bool = False,
        dynamic: bool = False,
    ):
        """
        This test is meant to simulate a more realistic scenario.
        """
        if dynamic and use_aoti:
            self.skipTest("Accuracy issues when both AOTI and dynamic are enabled")
        # Only bf16 output type is supported for row-wise scaling, not fp32
        output_dtype: torch.dtype = torch.bfloat16
        device = GPU_TYPE
        M, N = shape  # Matmul Y = X [M, K] x W [N, K]
        x = torch.randn(M, N, dtype=output_dtype, device=device)
        w1 = torch.randn(N, N, dtype=output_dtype, device=device)
        w2 = torch.randn(N, N, dtype=output_dtype, device=device)

        class TestModule(torch.nn.Module):
            def __init__(self, w1, w2, float8_dtype):
                super().__init__()
                w1_fp8, self.w1_inverse_scale = _quantize_rowwise(w1, float8_dtype)
                w2_fp8, self.w2_inverse_scale = _quantize_rowwise(w2, float8_dtype)

                self.w1_t_fp8 = w1_fp8.t()
                self.w2_t_fp8 = w2_fp8.t()

                self.float8_dtype = float8_dtype

            def forward(self, x):
                x_fp8, x_inverse_scale = _quantize_rowwise(x, self.float8_dtype)
                y1 = torch._scaled_mm(
                    x_fp8,
                    self.w1_t_fp8,
                    x_inverse_scale.view(-1, 1),
                    self.w1_inverse_scale.view(1, -1),
                    out_dtype=output_dtype,
                    use_fast_accum=use_fast_accum,
                )

                y1_fp8, y1_inverse_scale = _quantize_rowwise(y1, self.float8_dtype)
                y2 = torch._scaled_mm(
                    y1_fp8,
                    self.w2_t_fp8,
                    y1_inverse_scale.view(-1, 1),
                    self.w2_inverse_scale.view(1, -1),
                    out_dtype=output_dtype,
                    use_fast_accum=use_fast_accum,
                )
                return y2

        model = TestModule(w1, w2, float8_dtype).to(GPU_TYPE)

        dynamic_shapes = (
            {
                "x": {0: Dim.DYNAMIC, 1: Dim.DYNAMIC},
            }
            if dynamic
            else None
        )

        expected = model(x)

        if use_aoti:
            actual = AOTIRunnerUtil.run(
                model,
                (x,),
                dynamic_shapes=dynamic_shapes,
            )
        else:
            compiled_model = torch.compile(model, fullgraph=True, dynamic=dynamic)
            actual = compiled_model(x)

        torch.testing.assert_close(expected, actual, rtol=1e-2, atol=0.05)

    @unittest.skipIf(
        torch.cuda.is_available() and not PLATFORM_SUPPORTS_FP8,
        "FP8 is only supported on H100+",
    )
    @skipXPUIf(True, "XPU SYCL-TLA has not supported fp8 yet")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @fp8_config
    @parametrize("float8_dtype", (torch.float8_e4m3fn,))
    @parametrize(
        "shape",
        (
            (
                512,
                128,
                64,
            ),
        ),
    )
    @xfailIfSM120OrLater
    @parametrize("has_bias", (False, True))
    @parametrize("use_fast_accum", (False,))
    @parametrize("input_dtype", (torch.bfloat16, torch.float16))
    def test_fp8_tensorwise_scaling(
        self,
        float8_dtype: torch.dtype,
        shape: tuple[int, int, int],
        has_bias: bool,
        use_fast_accum: bool,
        input_dtype: torch.dtype,
    ):
        device = GPU_TYPE
        M, K, N = shape  # Matmul Y = X [M, K] x W [N, K]
        output_dtype = input_dtype
        # input and output dtypes of _scaled_mm do not need to be the same, but
        # typically in a model they are
        x = torch.randn(M, K, dtype=input_dtype, device=device)
        w = torch.randn(N, K, dtype=input_dtype, device=device)
        bias = None
        if has_bias:
            bias = torch.randn(N, device=device, dtype=input_dtype)

        # quantize weight (prior to inference)
        w_fp8, w_inverse_scale = _quantize_tensorwise(w, float8_dtype)
        w_t_fp8 = w_fp8.t()

        # quantize input x
        x_fp8, x_inverse_scale = _quantize_tensorwise(x, float8_dtype)

        def linear(x_fp8, x_inverse_scale, w_t_fp8, w_inverse_scale, bias):
            y = torch._scaled_mm(
                x_fp8,
                w_t_fp8,
                x_inverse_scale,
                w_inverse_scale,
                bias,
                out_dtype=output_dtype,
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
        linear_compiled = torch.compile(linear, backend="inductor", mode="max-autotune")
        y_compiled = linear_compiled(
            x_fp8,
            x_inverse_scale,
            w_t_fp8,
            w_inverse_scale,
            bias,
        )
        self.assertEqual(y_eager.dtype, output_dtype)
        self.assertEqual(y_compiled.dtype, output_dtype)
        # depending on the kernel config (BLOCK_M size, etc) selected during Inductor
        # autotuning for the compiled case, the results can be different because of
        # the way blocks of results are accumulated (float addition not associative), so
        # setting a small absolute tolerance in these tests
        torch.testing.assert_close(y_eager, y_compiled, rtol=1e-2, atol=0.05)

    @skipXPUIf(not PLATFORM_SUPPORTS_SYCL_TLA, "")
    @skipCUDAIf(not SM90OrLater, "need sm_90")
    @xfailIfSM120OrLater
    def test_config_number_post_filtering(self) -> None:
        """
        Test if cutlass backend produces the same number of configs after filtering
        regardless of layout and dtype.
        """
        layouts = ["rr", "rc", "cr", "cc"]
        dtypes = [torch.float16, torch.bfloat16]

        config_counts = {}

        for layout in layouts:
            for dtype in dtypes:
                a = torch.randn(128, 128, dtype=dtype).to(GPU_TYPE)
                b = torch.randn(128, 128, dtype=dtype).to(GPU_TYPE)
                if layout[0] == "c":
                    a = a.t()
                if layout[1] == "c":
                    b = b.t()

                with config.patch(
                    {
                        "max_autotune": True,
                        "max_autotune_gemm_backends": "CUTLASS",
                        # needed for log searching
                        "force_disable_caches": True,
                        "cutlass.cutlass_max_profiling_swizzle_options": [2],
                    }
                ):
                    with mock.patch(
                        "torch._inductor.kernel.mm.autotune_select_algorithm",
                        wraps=select_no_algorithm,
                    ) as sa:
                        with self.assertRaisesRegex(
                            BackendCompilerFailed, r".*NoValidChoicesError.*"
                        ):
                            _ = torch.compile(torch.mm, dynamic=False)(a, b)
                        args, _ = sa.call_args
                        _, choices, _, __ = args

                        config_counts[(layout, dtype)] = len(choices)

        # Check that all config counts are equal
        all_counts = list(config_counts.values())
        self.assertTrue(
            len(set(all_counts)) == 1,
            lambda msg: f"{msg}\nConfig counts should be equal across all layout/dtype combinations. "
            f"Got counts: {config_counts}",
        )


if __name__ == "__main__":
    from torch._inductor.utils import is_big_gpu

    # Set env to make it work in CI.
    if HAS_GPU and HAS_CPU and is_big_gpu():
        run_tests()
