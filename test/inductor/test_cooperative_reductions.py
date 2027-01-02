# Owner(s): ["module: inductor"]
import contextlib
from typing import Any

import sympy

import torch
import torch._inductor
from torch._inductor import config
from torch._inductor.choices import InductorChoices
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.codegen.triton import FixedTritonConfig, TritonKernel
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.runtime.runtime_utils import ceildiv
from torch._inductor.test_case import TestCase
from torch._inductor.utils import run_and_get_code
from torch.testing import assert_close
from torch.testing._internal.common_device_type import (
    dtypes,
    dtypesIfCUDA,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    skipIfXpu,
)
from torch.testing._internal.inductor_utils import HAS_TRITON


class TestVarianceReductionHeuristic(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        super().setUp()
        torch._dynamo.reset()

    @skipIfXpu(msg="intel/torch-xpu-ops/issues/5221")
    @dtypes(torch.float16)
    @dtypesIfCUDA(torch.float16, torch.bfloat16)
    def test_var_mean_uses_two_step_for_non_split_reductions(self, device, dtype):
        def fn(x):
            return torch.var_mean(x, dim=-1, correction=0)

        x = torch.randn([4, 4096], device=device, dtype=dtype)
        expected = fn(x)
        result, (source_code,) = run_and_get_code(torch.compile(fn, fullgraph=True), x)

        self.assertEqual(result, expected)
        self.assertIn("tl.sum", source_code)
        self.assertNotIn("welford_reduce", source_code)

    def test_var_mean_keeps_welford_for_float32_reductions(self, device):
        def fn(x):
            return torch.var_mean(x, dim=-1, correction=0)

        x = torch.randn([4, 4096], device=device, dtype=torch.float32)
        expected = fn(x)
        result, (source_code,) = run_and_get_code(torch.compile(fn, fullgraph=True), x)

        self.assertEqual(result, expected)
        self.assertIn("welford_", source_code)

    @config.patch("triton.force_cooperative_reductions", True)
    @dtypes(torch.float16)
    @dtypesIfCUDA(torch.float16, torch.bfloat16)
    def test_var_mean_keeps_welford_for_small_reductions(self, device, dtype):
        def fn(x):
            return torch.var_mean(x, dim=-1, correction=0)

        x = torch.randn([4, 512], device=device, dtype=dtype)
        expected = fn(x)
        result, (source_code,) = run_and_get_code(torch.compile(fn, fullgraph=True), x)

        self.assertEqual(result, expected)
        self.assertIn("welford_", source_code)

    @config.patch(
        {
            "triton.cooperative_reductions": False,
            "triton.force_cooperative_reductions": False,
            "triton.use_two_step_variance_threshold": 2_000_000,
        }
    )
    @dtypes(torch.float16)
    @dtypesIfCUDA(torch.float16, torch.bfloat16)
    def test_var_mean_keeps_welford_for_split_reductions(self, device, dtype):
        def fn(x):
            return torch.var_mean(x, dim=-1, correction=0)

        x = torch.randn([2, 1024 * 1024], device=device, dtype=dtype)
        expected = fn(x)
        result, (source_code,) = run_and_get_code(torch.compile(fn, fullgraph=True), x)

        self.assertEqual(result, expected)
        self.assertIn("welford_", source_code)


class _TestingHeuristics(InductorChoices):
    def __init__(self, *, cooperative: bool, persistent: bool, cfg: dict[str, int]):
        super().__init__()
        self.cooperative = cooperative
        self.persistent = persistent
        self.cfg = cfg
        self.call_count = 0

    def triton_kernel_kwargs(
        self,
        kernel_cls: type[TritonKernel],
        features: SIMDKernelFeatures,
        groups: list[sympy.Expr],
        kernel_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        self.call_count += 1
        return {
            **kernel_kwargs,
            "override_cooperative_reduction": self.cooperative,
            "override_persistent_reduction": self.persistent,
            "fixed_config": FixedTritonConfig(self.cfg),
        }


class CooperativeReductionTests(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        super().setUp()
        self._stack = contextlib.ExitStack()
        self._stack.enter_context(
            config.patch(
                {
                    "triton.cooperative_reductions": True,
                    "triton.force_cooperative_reductions": True,
                }
            )
        )
        torch._inductor.metrics.generated_kernel_count = 0
        torch._dynamo.reset()

    def tearDown(self):
        self._stack.close()
        super().tearDown()

    def run_and_check(self, device, fn, args, dtype=None, *, expect_kernel_count=1):
        # Cooperative reductions accumulate in a different order than eager, so a
        # single fixed tolerance is too tight for large-magnitude reductions
        # (e.g. sum over ~1M elements). Scale rtol with the input dtype's
        # precision, keeping atol tight and the float64/default path tight. sum is
        # a large-magnitude relative-error problem, so rtol alone covers it; a loose
        # atol would slash sensitivity for small-magnitude outputs (softmax ~1e-6,
        # mean over 1M ~1e-3) sharing this parametrization.
        RTOL, ATOL = {
            torch.float16: (1e-2, 1e-6),
            torch.bfloat16: (1e-2, 1e-6),
            torch.float32: (1e-3, 1e-6),
        }.get(dtype, (1e-5, 1e-6))

        # Compute the reference in float64 for reduced-precision inputs so the
        # eager baseline does not itself carry the same accumulation error that
        # the compiled reduction does.
        ref_dtype = dtype
        if dtype in (torch.float16, torch.float32):
            ref_dtype = torch.float64

        # Cast to the determined reference dtype
        args_ref = [tensor.to(ref_dtype) for tensor in args]

        # Calculate expected output
        raw_expected = fn(*args_ref)

        if isinstance(raw_expected, (tuple, list)):
            # If it's a tuple or list, apply .to(dtype) to each tensor within it
            # Also, handle cases where dtype might not be provided (e.g., for bool reductions)
            if dtype is not None:
                expected = type(raw_expected)(
                    [
                        t.to(dtype) if isinstance(t, torch.Tensor) else t
                        for t in raw_expected
                    ]
                )
            else:
                expected = type(raw_expected)(
                    [
                        t.to(torch.float64) if isinstance(t, torch.Tensor) else t
                        for t in raw_expected
                    ]
                )
        else:
            # If it's a single tensor
            if dtype is not None:
                expected = raw_expected.to(dtype)
            else:
                expected = raw_expected.to(torch.float64)

        fn_compiled = torch.compile(fn, fullgraph=True)
        result, (source_code,) = run_and_get_code(fn_compiled, *args)

        # For comparison, ensure result is also a tuple/list if expected is
        if isinstance(expected, (tuple, list)):
            if isinstance(result, torch.Tensor):
                result = (result,)
            elif not isinstance(result, type(expected)):
                result = type(expected)(result)

            if dtype is not None:
                result = type(result)(
                    [t.to(dtype) if isinstance(t, torch.Tensor) else t for t in result]
                )
            else:
                result = type(result)(
                    [
                        t.to(torch.float64) if isinstance(t, torch.Tensor) else t
                        for t in result
                    ]
                )
        else:
            if dtype is not None and isinstance(result, torch.Tensor):
                result = result.to(dtype)
            elif isinstance(result, torch.Tensor):
                result = result.to(torch.float64)

        # Apply assert_close with fixed tolerances for tensor comparisons
        if isinstance(result, torch.Tensor) and isinstance(expected, torch.Tensor):
            assert_close(result, expected, rtol=RTOL, atol=ATOL)
        elif isinstance(result, (tuple, list)) and isinstance(expected, (tuple, list)):
            # Iterate through elements for comparison
            for r_item, e_item in zip(result, expected):
                if isinstance(r_item, torch.Tensor) and isinstance(
                    e_item, torch.Tensor
                ):
                    assert_close(r_item, e_item, rtol=RTOL, atol=ATOL)
                else:
                    # Fallback to assertEqual for non-tensor elements (e.g., bool, int)
                    self.assertEqual(r_item, e_item)
        else:
            # Fallback to assertEqual for other types not handled by assert_close
            self.assertEqual(result, expected)

        if "@triton_heuristics.fixed_config" in source_code:
            self.assertIn("cooperative_reduction_grid", source_code)
        else:
            self.assertIn("@triton_heuristics.cooperative_reduction", source_code)
        if torch.device(device).type == "cuda":
            self.assertIn("'launch_cooperative_grid': True", source_code)
        if "async_compile.multi_kernel" not in source_code:
            self.assertEqual(
                torch._inductor.metrics.generated_kernel_count, expect_kernel_count
            )
        return source_code

    @parametrize(
        "name",
        [
            "sum",
            "mean",
            "prod",
            "amin",
            "amax",
            "min",
            "max",
            "var_mean",
            "std",
            "softmax",
        ],
    )
    @parametrize("dtype", [torch.float16, torch.float32, torch.float64])
    def test_reduction_fns(self, device, name, dtype):
        def fn(x, y):
            return reduction_fn(x + y, dim=-1)

        reduction_fn = getattr(torch, name)
        args = [torch.randn(1, 1024**2, device=device, dtype=dtype) for _ in range(2)]
        self.run_and_check(device, fn, args, dtype)

    def test_bool_reduction_fns(self, device):
        def fn(x, y):
            return [
                torch.any(x == y),
                torch.all(x == y),
                torch.any(x != y),
                torch.all(x != y),
                torch.any(x < y),
                torch.all(x > y),
            ]

        args = [torch.randn(1024, device=device) for _ in range(2)]
        source_code = self.run_and_check(device, fn, args)
        if "async_compile.multi_kernel" in source_code:
            return
        before, after = source_code.split("triton_helpers.x_grid_barrier")
        self.assertEqual(before.count("if rsplit_id == ("), 0)
        self.assertEqual(after.count("if rsplit_id == ("), 6)

    @parametrize("bs", [1, 2, 5, 15])
    @parametrize("count", [1024**2 + 1, 1024**2 - 1, 1024])
    def test_non_power_of_2(self, device, bs, count):
        def fn(x):
            return x.mean(), x.std() + x.min()

        args = [torch.randn([bs, count], device=device)]
        self.run_and_check(device, fn, args)

    def test_chained_reductions(self, device):
        def fn(x):
            for _ in range(8):
                x = x + torch.softmax(x, 1)
            return x

        args = [torch.randn(4, 100000, device=device)]
        source_code = self.run_and_check(device, fn, args)
        if "async_compile.multi_kernel" in source_code:
            return

        # With online softmax, the computation of max and sum are done
        # jointly and they share a single barrier call.
        expected_num_barrier = 8 if config.online_softmax else 16
        self.assertEqual(
            source_code.count("triton_helpers.x_grid_barrier"), expected_num_barrier
        )
        device = torch.device(device).type
        self.assertEqual(source_code.count(f"empty_strided_{device}"), 5)

    def test_reduce_split(self, device):
        def fn(a, b):
            a1 = torch.linalg.vector_norm(a)
            b1 = torch.sum(b, dim=0)
            return a1, b1

        inps = [
            torch.rand(2048, 512, device=device),
            torch.rand(20, 20, device=device),
        ]
        self.run_and_check(device, fn, inps, expect_kernel_count=2)


def _copy_test_methods(target_cls, source_cls):
    for name, attr in source_cls.__dict__.items():
        if name.startswith("test_") and callable(attr):
            setattr(target_cls, name, attr)


class NoPersistCooperativeReductionTests(CooperativeReductionTests):
    hw_classification = HardwareClassification.ACCELERATOR

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._stack = contextlib.ExitStack()
        cls._stack.enter_context(
            config.patch(
                {
                    "triton.persistent_reductions": not config.triton.persistent_reductions,
                }
            )
        )

    @classmethod
    def tearDownClass(cls):
        cls._stack.close()
        super().tearDownClass()


class MultiKernelCooperativeReductionTests(CooperativeReductionTests):
    hw_classification = HardwareClassification.ACCELERATOR

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._stack = contextlib.ExitStack()
        cls._stack.enter_context(
            config.patch(
                {
                    "triton.multi_kernel": int(not config.triton.multi_kernel),
                }
            )
        )

    @classmethod
    def tearDownClass(cls):
        cls._stack.close()
        super().tearDownClass()


_copy_test_methods(NoPersistCooperativeReductionTests, CooperativeReductionTests)
_copy_test_methods(MultiKernelCooperativeReductionTests, CooperativeReductionTests)


class TestFixedConfigs(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._stack = contextlib.ExitStack()
        cls._stack.enter_context(
            config.patch(
                {
                    "triton.cooperative_reductions": True,
                }
            )
        )

    @classmethod
    def tearDownClass(cls):
        cls._stack.close()
        super().tearDownClass()

    def _check(self, fn, args, *, persistent=False, cooperative=True, cfg):
        expected = fn(*args)
        heuristic = _TestingHeuristics(
            persistent=persistent, cooperative=cooperative, cfg=cfg
        )
        with torch._inductor.virtualized.V.set_choices_handler(heuristic):
            result, (source_code,) = run_and_get_code(
                torch.compile(fn, fullgraph=True), *args
            )
        self.assertEqual(result, expected)
        self.assertEqual(heuristic.call_count, 1)
        self.assertIn("@triton_heuristics.fixed_config(", source_code)

    def _skip_if_too_few_sms(self, device, cfg, xnumel):
        # A cooperative launch needs all of its blocks resident at once. These
        # configs can be heavy enough that only one block fits per SM, so a
        # device with fewer SMs than blocks (e.g. a small MIG slice) rejects
        # the launch with "too many blocks in cooperative launch".
        num_blocks = cfg["RSPLIT"] * ceildiv(xnumel, cfg["XBLOCK"])
        sm_count = DeviceProperties.create(torch.device(device)).multi_processor_count
        if num_blocks > sm_count:
            self.skipTest(
                f"cooperative launch needs {num_blocks} SMs, device has {sm_count}"
            )

    @parametrize(
        "persistent,cooperative,cfg",
        [
            (False, False, {"XBLOCK": 1, "R0_BLOCK": 128}),
            (False, False, {"XBLOCK": 2, "R0_BLOCK": 128}),
            (True, False, {"XBLOCK": 1}),
            (True, False, {"XBLOCK": 2}),
            (False, True, {"XBLOCK": 1, "R0_BLOCK": 128, "RSPLIT": 16}),
            (False, True, {"XBLOCK": 2, "R0_BLOCK": 128, "RSPLIT": 16}),
            (True, True, {"XBLOCK": 1, "RSPLIT": 16}),
            (True, True, {"XBLOCK": 2, "RSPLIT": 16}),
            (False, True, {"XBLOCK": 1, "R0_BLOCK": 128, "RSPLIT": 17}),
            (False, True, {"XBLOCK": 2, "R0_BLOCK": 128, "RSPLIT": 17}),
            (True, True, {"XBLOCK": 1, "RSPLIT": 17}),
            (True, True, {"XBLOCK": 2, "RSPLIT": 17}),
        ],
    )
    def test_fixed_configs(self, device, persistent, cooperative, cfg):
        def fn(x):
            return torch.softmax(x + 1, dim=-1) + x

        args = [torch.randn(8, 8000, device=device)]
        self._check(fn, args, persistent=persistent, cooperative=cooperative, cfg=cfg)

    @parametrize(
        "persistent,x,r,rsplit",
        [
            (False, 1, 8000, 17),
            (False, 4, 8123, 33),
            (False, 9, 8000, 17),
            (False, 1, 8192, 33),
            (False, 3, 8192, 17),
            (True, 1, 7567, 17),
            (True, 4, 8000, 17),
            (True, 9, 8000, 37),
            (True, 1, 8192, 17),
            (True, 3, 8192, 40),
        ],
    )
    def test_welford_non_power_of_2_rsplit(self, device, persistent, x, r, rsplit):
        def fn(x):
            return torch.var_mean(x, dim=-1)

        cfg = {"XBLOCK": 64, "RSPLIT": rsplit, "num_warps": 8}
        if not persistent:
            cfg["R0_BLOCK"] = 64
        self._skip_if_too_few_sms(device, cfg, x)
        args = [torch.randn(x, r, device=device)]
        self._check(fn, args, persistent=persistent, cfg=cfg)

    @parametrize("persistent", [True, False])
    def test_min_max_non_power_of_2_rsplit(self, device, persistent):
        def fn(x):
            return (
                torch.amin(x, dim=-1),
                torch.amax(x, dim=-1),
                torch.argmin(x, dim=-1),
                torch.argmax(x, dim=-1),
            )

        cfg = {"XBLOCK": 2, "RSPLIT": 33, "num_warps": 8}
        if not persistent:
            cfg["R0_BLOCK"] = 32
        self._skip_if_too_few_sms(device, cfg, 2)

        args = [
            torch.stack(
                [
                    torch.arange(10, 4096, device=device),
                    -torch.arange(10, 4096, device=device),
                ]
            )
        ]
        self._check(fn, args, persistent=persistent, cfg=cfg)
        args = [
            torch.stack(
                [
                    torch.tensor(
                        [0.0] * 150 + [float("inf")] * 150,
                        device=device,
                        dtype=torch.float32,
                    ),
                    torch.tensor(
                        [0.0] * 150 + [-float("inf")] * 150,
                        device=device,
                        dtype=torch.float32,
                    ),
                ]
            )
        ]
        self._check(fn, args, persistent=persistent, cfg=cfg)

    @parametrize("persistent", [False, True])
    @parametrize("rsplit", [32, 33])
    def test_fixed_config_with_larger_xblock_than_xnumel(
        self, device, persistent, rsplit
    ):
        def fn(x, y):
            return [
                torch.any(x == y),
                torch.all(x == y),
                torch.any(x != y),
                torch.all(x != y),
                torch.mean(x + y),
            ]

        cfg = {"XBLOCK": 128, "RSPLIT": rsplit, "num_warps": 16, "num_stages": 1}
        if not persistent:
            cfg["R0_BLOCK"] = 64
        self._skip_if_too_few_sms(device, cfg, 1)
        args = [torch.randn(1024, device=device) for _ in range(2)]
        self._check(fn, args, persistent=persistent, cfg=cfg)


instantiate_device_type_tests(
    TestVarianceReductionHeuristic, globals(), allow_xpu=True, except_for="cpu"
)
instantiate_device_type_tests(
    CooperativeReductionTests, globals(), allow_xpu=True, except_for="cpu"
)
instantiate_device_type_tests(
    NoPersistCooperativeReductionTests, globals(), allow_xpu=True, except_for="cpu"
)
instantiate_device_type_tests(
    MultiKernelCooperativeReductionTests, globals(), allow_xpu=True, except_for="cpu"
)
instantiate_device_type_tests(
    TestFixedConfigs, globals(), allow_xpu=True, except_for="cpu"
)

if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    if HAS_TRITON:
        run_tests(needs="filelock")
