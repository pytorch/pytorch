# Owner(s): ["module: inductor"]

import contextlib
import dataclasses
import functools
import re
import unittest
from unittest import mock
from unittest.mock import patch

import torch
import torch._inductor.config as inductor_config
import torch.nn.functional as F
import torch.utils._pytree as pytree
from torch import nn
from torch._dynamo.testing import CompileCounterWithBackend
from torch._dynamo.utils import same
from torch._inductor import metrics, utils
from torch._inductor.choices import InductorChoices
from torch._inductor.codecache import PyCodeCache
from torch._inductor.codegen.common import BackendFeature
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.codegen.triton import (
    FixedTritonConfig,
    TritonKernel,
    TritonScheduling,
)
from torch._inductor.heuristics.registry import get_codegen_heuristic
from torch._inductor.runtime.hints import DeviceProperties, TRITON_MAX_MIX_ORDER_XBLOCK
from torch._inductor.runtime.triton_compat import Config
from torch._inductor.runtime.triton_heuristics import (
    CachingAutotuner,
    generate_lookup_hash_from_source_code,
    lookup_autotune_config,
    persistent_reduction,
)
from torch._inductor.scheduler import (
    BaseScheduling,
    FusedMixOrderReductions,
    MixOrderReduction,
    SchedulerNode,
)
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.virtualized import V
from torch.testing import FileCheck
from torch.testing._internal.common_cuda import SM80OrLater
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    largeTensorTest,
)
from torch.testing._internal.common_utils import (
    decorateIf,
    instantiate_parametrized_tests,
    parametrize,
    recover_orig_fp32_precision,
    skipIfXpu,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU
from torch.utils._ordered_set import OrderedSet
from torch.utils._triton import (
    has_triton_cuda_tma_device,
    has_triton_stable_tma_api,
    has_triton_tma_device,
)


# has_triton_tma_device() is also true on a pre-SM90 CUDA GPU when Triton has a
# CPU backend, so CUDA needs the stricter check.
HAS_GPU_TMA = has_triton_tma_device() and (
    GPU_TYPE != "cuda" or has_triton_cuda_tma_device()
)


class TestBase(TestCase):
    def setUp(self):
        super().setUp()
        metrics.reset()
        torch._dynamo.utils.clear_compilation_metrics()

    def check_numeric(self, f, args, tol=1e-3):
        ref = f(*args)
        act = torch.compile(f)(*args)
        self.assertTrue(same(ref, act, tol=tol))


def _supports_tensor_descriptors(device):
    device_type = torch.device(device).type
    return has_triton_stable_tma_api() and (
        device_type == "xpu"
        or (device_type == "cuda" and torch.cuda.get_device_capability()[0] >= 9)
    )


class _FixedMixOrderChoices(InductorChoices):
    def __init__(self, fixed_config):
        self.fixed_config = fixed_config

    def triton_kernel_kwargs(self, kernel_cls, features, groups, kernel_kwargs):
        if kernel_kwargs.get("mix_order_reduction"):
            return {
                **kernel_kwargs,
                "fixed_config": FixedTritonConfig(self.fixed_config),
            }
        return kernel_kwargs


class _SplitOuterReductionChoices(InductorChoices):
    """Pin the split factor for outer reductions with numel outputs."""

    def __init__(self, numel, split):
        self.numel = numel
        self.split = split

    def reduction_split_factor(
        self, device, reduction_numel_hint, numel_hint, inner_reduction
    ):
        return self.split if not inner_reduction and numel_hint == self.numel else 1


def _small_ints(shape, dtype=torch.float):
    # Their sums are exact in any order, so compiled results match eager ones.
    return torch.randint(-4, 5, shape, device=GPU_TYPE, dtype=dtype)


class SkipPatternTest(TestBase):
    """
    Illustate the cases that we skip mix-order reduction. We skip in cases
    like when the outer reduction is followed by a pointwise that load
    the un-reduced tensor.
    """

    @inductor_config.patch(split_reductions=False)
    def test_workload_too_small(self):
        """768x768 = 589824 elements, under `size_thres = 5 * 2**20` elements in `MixOrderReduction.can_fuse`."""

        def f(x):
            out1 = x.sum(dim=1)
            out2 = x.sum(dim=0)
            return out1, out2

        x = torch.randn(768, 768, device=GPU_TYPE)
        torch.compile(f)(x)
        self.assertEqual(2, metrics.generated_kernel_count)


# Cooperative reductions disable split reductions, which are necessary for mix order
# reductions.
@inductor_config.patch(
    {
        "triton.cooperative_reductions": False,
        "triton.force_cooperative_reductions": False,
    }
)
@instantiate_parametrized_tests
class MixOrderReductionTest(TestBase):
    @decorateIf(
        unittest.skip("Invalid combination"),
        lambda params: params["name"] == "prod" and len(params["shape"]) == 3,
    )
    @parametrize(
        "name",
        [
            "sum",
            "prod",
            "mean",
        ],
    )
    @parametrize("dtype", (torch.bfloat16, torch.float))
    @parametrize("swap", (False, True))
    @parametrize("split_reductions", (False, True))
    @parametrize("shape", ((32768, 768), (32769, 768), (32, 1024, 768)))
    def test_mix_order_reduction(self, name, dtype, swap, split_reductions, shape):
        # torch.prod does not accept tuple for dim argument
        if name == "prod" and len(shape) == 3:
            self.skipTest("Invalid combination")

        def f(x):
            def outer_red():
                if len(shape) == 3:
                    return reduction_fn(x, dim=(0, 1))
                else:
                    assert len(shape) == 2  # noqa: S101
                    return reduction_fn(x, dim=0)

            if swap:
                return outer_red(), reduction_fn(x, dim=-1)
            else:
                return reduction_fn(x, dim=-1), outer_red()

        reduction_fn = getattr(torch, name)
        x = torch.randn(shape, dtype=dtype, device=GPU_TYPE)

        opt_f = torch.compile(
            f,
            options={
                "split_reductions": split_reductions,
            },
        )

        ref = f(x)
        act = opt_f(x)
        tol = 1e-3 if dtype == torch.float else 1e-2
        self.assertTrue(
            same(ref, act, tol=tol), lambda msg: f"{msg}\nref:\n{ref}\nact:\n{act}"
        )
        self.assertEqual(
            inductor_config.triton.mix_order_reduction,
            metrics.codegen_mix_order_reduction,
        )

    @parametrize("shape", ((4096, 8192), (4096, 16384), (8192, 16384)))
    def test_wide_reduction_fuses_in_strict_mode(self, shape):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        M, N = shape

        def f(x):
            return x.sum(dim=1), x.sum(dim=0)

        x = torch.randn(M, N, device=GPU_TYPE, dtype=torch.bfloat16)
        ref = f(x)
        act = torch.compile(f)(x)

        self.assertTrue(same(ref, act, tol=1e-2), f"ref:\n{ref}\nact:\n{act}")
        self.assertEqual(
            1,
            metrics.codegen_mix_order_reduction,
            f"wide reduction {shape} should use mix-order fusion in strict mode",
        )

    @parametrize("shape", ((6144, 4000), (8192, 6144)))
    def test_flat_reduction_fuses_in_strict_mode(self, shape):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        M, N = shape

        def f(x):
            return x.sum(dim=1), x.sum(dim=0)

        x = torch.randn(M, N, device=GPU_TYPE, dtype=torch.bfloat16)
        ref = f(x)
        act = torch.compile(f)(x)

        self.assertTrue(same(ref, act, tol=1e-2), f"ref:\n{ref}\nact:\n{act}")
        self.assertEqual(
            1,
            metrics.codegen_mix_order_reduction,
            f"flat reduction {shape} should use mix-order fusion in strict mode",
        )

    def test_wide_reduction_respects_row_floor(self):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x):
            return x.sum(dim=1), x.sum(dim=0)

        # ncol=8192 is wide, but nrow=2048 < 4096 -> conservatively not fused.
        x = torch.randn(2048, 8192, device=GPU_TYPE, dtype=torch.bfloat16)
        ref = f(x)
        act = torch.compile(f)(x)

        self.assertTrue(same(ref, act, tol=1e-2), f"ref:\n{ref}\nact:\n{act}")
        self.assertEqual(
            0,
            metrics.codegen_mix_order_reduction,
            "wide reduction with too few rows should not fuse in strict mode",
        )

    @inductor_config.patch({"triton.mix_order_reduction_non_strict_mode": True})
    def test_same_order_reductions_with_non_common_strided_read(self):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x, y):
            return x.sum(dim=1), (x * y.t()).sum(dim=1)

        M = N = 8192
        x = torch.randn(M, N, device=GPU_TYPE)
        y = torch.randn(N, M, device=GPU_TYPE)

        opt_f = torch.compile(f)

        ref = f(x, y)
        act = opt_f(x, y)

        self.assertTrue(same(ref, act, tol=1e-3), f"ref:\n{ref}\nact:\n{act}")
        self.assertEqual(
            0,
            metrics.codegen_mix_order_reduction,
            "same-order reductions must not be classified as mix-order",
        )

    def test_square_mix_order_reductions(self):
        """8192x8192 clears both strict checks, so no non-strict override."""
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x):
            return x.sum(dim=1), x.sum(dim=0)

        M = N = 8192
        x = torch.randn(M, N, device=GPU_TYPE)

        opt_f = torch.compile(f)

        ref = f(x)
        act = opt_f(x)

        self.assertTrue(same(ref, act, tol=1e-3), f"ref:\n{ref}\nact:\n{act}")
        self.assertEqual(
            1,
            metrics.codegen_mix_order_reduction,
            "square reductions with opposite common-read access should use mix-order",
        )

    def test_xmask(self):
        """
        Make sure xmask is setup properly
        """
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x):
            return x.sum(dim=0), x.sum(dim=1)

        M, N = 32768 + 1023, 768
        EXTRA_ROW = 1
        buf = torch.randn(M + EXTRA_ROW, N, device=GPU_TYPE)
        x = buf[:M, :]
        # make sure wrong xmask error loud if read excess elements
        buf[M:, :] = 1000000

        opt_f = torch.compile(
            f,
            options={
                "triton.mix_order_reduction_initial_xblock": 2,
            },
        )

        ref = f(x)
        act = opt_f(x)

        self.assertTrue(
            same(ref, act, tol=1e-3), lambda msg: f"{msg}\nref:\n{ref}\nact:\n{act}"
        )
        self.assertEqual(
            inductor_config.triton.mix_order_reduction,
            metrics.codegen_mix_order_reduction,
        )

    def test_row_invariant_load_stays_in_row_loop(self):
        # Without row groups, a weight row stays in the row loop.
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        x, dy = (torch.randn(32768, 768, device=GPU_TYPE) for _ in range(2))
        rstd = torch.rand(32768, 1, device=GPU_TYPE) + 0.5
        w = torch.randn(768, device=GPU_TYPE)
        ref = _rms_norm_bwd(x, rstd, w, dy)
        act, (kernel,) = run_and_get_mix_order_kernels(
            torch.compile(_rms_norm_bwd), x, rstd, w, dy
        )
        self.assertEqual(act, ref, atol=1e-3, rtol=1e-3)
        self.assertNotIn("mix_order_row_groups", kernel)
        before, _ = kernel.split("for _ in tl.range(")
        self.assertNotIn("tl.load(", before)

    def test_avoid_non_coalesced_access(self):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x, y):
            return (x + y).sum(dim=-1), x.sum(dim=(0, 1))

        x = torch.randn(128, 256, 768, device=GPU_TYPE)
        y = torch.randn(128, 768, 256, device=GPU_TYPE).transpose(1, 2)
        self.check_numeric(f, (x, y))

        # we skip mix order reduction for such kernel since
        # we force XBLOCK to be 1, the access to tensor y would be
        # very inefficient.
        # TODO: support XBLOCK larger than 1. But in that case, we
        # would have bigger restriction on rnumel to avoid exploding
        # shared memory.
        self.assertEqual(metrics.codegen_mix_order_reduction, 0)

    @inductor_config.patch(split_reductions=False)
    def test_fuse_non_contiguous_pointwise(self):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        # Regression: mix-order reduction can appear valid pre-fusion, but a pointwise
        # fused into one side can change access patterns and break the contiguity
        # invariant. This test builds a reduction + pointwise path plus a second
        # reduction, matching the shape/ordering pattern seen in the E2E failure.

        def f(x):
            # First reduction (contiguous on its own).
            r1 = x.sum(dim=1)
            # Pointwise depends on both reduced and unreduced data, so fusing it
            # with the reduction can change access strides.
            y = r1 * x[:, 0]
            # Second reduction across a different dimension to trigger mix-order logic.
            r2 = x.sum(dim=0)
            return y, r2

        # Large, asymmetric shape encourages mix-order reduction heuristics.
        x = torch.randn(32768, 768, dtype=torch.float, device=GPU_TYPE)
        self.check_numeric(f, (x,))

    @parametrize("reduction_type", ("amax", "amin"))
    @inductor_config.patch(
        {
            "benchmark_fusion": False,
            "split_reductions": False,
        }
    )
    def test_later_fusion_rejects_unsupported_reduction(self, reduction_type):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        reduction = getattr(torch, reduction_type)

        def f(x):
            x = x.float()
            return x.sum(dim=1), x.sum(dim=0), reduction(x, dim=0)

        x = torch.randint(0, 10, (32768, 768), dtype=torch.uint8, device=GPU_TYPE)
        self.check_numeric(f, (x,))
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)

    @inductor_config.patch(
        {
            "benchmark_fusion": False,
            "split_reductions": False,
        }
    )
    def test_integer_noncontiguous_reduction_is_not_mix_order(self):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x):
            return x.sum(dim=1), x.sum(dim=0)

        x = torch.full((131073, 129), 255, dtype=torch.uint8, device=GPU_TYPE)
        expected = f(x)
        actual = torch.compile(f)(x)

        self.assertEqual(actual, expected)
        self.assertEqual(metrics.codegen_mix_order_reduction, 0)

    @inductor_config.patch(coordinate_descent_tuning=True)
    def test_XBLOCK_coordest_tuning(self):
        """
        We should skip XBLOCK coordinate descent tuning for
        mix order reduction.
        """
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x):
            return x.sum(dim=-1), x.sum(dim=0)

        x = torch.randn(32768, 256, dtype=torch.float, device=GPU_TYPE)
        self.check_numeric(f, (x,))
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)

    @inductor_config.patch(unroll_reductions_threshold=1)
    def test_3layer_split_reduction(self):
        """
        Use a larger M and smaller N to trigger a 3 layer split reduction.
        """
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x):
            return x.sum(dim=-1), x.sum(dim=0)

        M = 32768 * 1024 if torch.version.hip is not None else 32768 * 256
        # The split size grows with M / num_sm. On devices with few SMs
        # (e.g. a 14-SM MIG slice) a large M only needs a 2 layer split.
        num_sm = DeviceProperties.create(torch.device(GPU_TYPE)).multi_processor_count
        M = min(M, 262144 * num_sm)
        x = torch.randn(M, 2, dtype=torch.float, device=GPU_TYPE)
        self.check_numeric(f, (x,))
        # We don't do mix order reduction for split redutions
        # with more than 2 layers
        self.assertEqual(
            metrics.codegen_mix_order_reduction,
            1
            if inductor_config.triton.cooperative_reductions
            or inductor_config.triton.force_cooperative_reductions
            else 0,
        )

    def test_independent_split_size(self):
        """
        Make sure mix order reduction can pick the split size it wants
        """
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x):
            return x.sum(dim=-1), x.sum(dim=0)

        def check_one_split_size(split_size):
            torch._dynamo.reset()

            with inductor_config.patch(
                "triton.mix_order_reduction_split_size", split_size
            ):
                self.check_numeric(f, (x,))
                self.assertEqual(
                    inductor_config.triton.mix_order_reduction,
                    metrics.codegen_mix_order_reduction,
                )

                _, (code,) = utils.run_and_get_code(torch.compile(f), x)
                self.assertTrue(f"'RSPLIT_SIZE': {split_size}" in code)

        x = torch.randn(32768, 768, dtype=torch.float, device=GPU_TYPE)

        check_one_split_size(8)
        check_one_split_size(16)

    @inductor_config.patch(
        {
            "triton.mix_order_reduction_autotune_split_size": True,
            # Raise instead of timing a failing benchmark module as inf.
            "triton.disallow_failing_autotune_kernels_TESTING_ONLY": True,
        }
    )
    @parametrize("dtype", (torch.float, torch.bfloat16))
    def test_split_size_autotune_times_finish(self, dtype):
        """Split-size autotuning also times the wrapper's finish of the
        partials, not just the kernel."""
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")
        from torch._inductor.codegen.simd import SIMDScheduling

        sources = []
        generate = SIMDScheduling._generate_kernel_code_for_mix_order_reduction

        def spy(self, kernel, for_benchmark):
            ws_name, src_code = generate(self, kernel, for_benchmark)
            if for_benchmark:
                sources.append(src_code)
            return ws_name, src_code

        def f(x):
            return x.sum(dim=-1), x.sum(dim=0), (x * x).sum(dim=0)

        x = torch.randn(32768, 768, dtype=dtype, device=GPU_TYPE)
        with mock.patch.object(
            SIMDScheduling, "_generate_kernel_code_for_mix_order_reduction", spy
        ):
            self.check_numeric(f, (x,), tol=1e-3 if dtype == torch.float else 1e-2)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        self.assertTrue(sources)
        for src in sources:
            call = src.split("def call(args):")[1].split("def benchmark_all_configs")[0]
            # One finish per column partial, the second offset past the first.
            check = FileCheck().check(".run(")
            for i in range(2):
                check.check(f"[{i} * (").check(".view(").check(".sum(dim=0)")
                if dtype != torch.float:
                    check.check(f".to({dtype})")
            check.run(call)
            # The finish must run, not just appear in the source.
            mod = PyCodeCache.load(src)
            mod.call(mod.get_args())

    @inductor_config.patch(split_reductions=False)
    def test_non_contiguous_input(self):
        def f(x):
            return x.sum(dim=-1), x.sum(dim=[0, 1])

        x = torch.randn(1024, 32, 768, dtype=torch.float, device=GPU_TYPE).permute(
            1, 0, 2
        )
        self.check_numeric(f, (x,))
        self.assertEqual(
            inductor_config.triton.mix_order_reduction,
            metrics.codegen_mix_order_reduction,
        )

    @inductor_config.patch(split_reductions=False)
    def test_multi_workspace_allocation(self):
        def f(x, y):
            return x.sum(dim=0), x.sum(dim=1), y.sum(dim=0), y.sum(dim=1)

        x = torch.randn(4096 * 64, 32, device=GPU_TYPE)
        y = torch.randn(4098 * 64, 34, device=GPU_TYPE)

        self.check_numeric(f, (x, y), tol=1e-2)
        expected_mix_order_reduction = (
            0 if not inductor_config.triton.mix_order_reduction else 2
        )
        self.assertEqual(
            expected_mix_order_reduction, metrics.codegen_mix_order_reduction
        )

    @decorateIf(
        unittest.skip("Skip non-critical tests to save resources."),
        lambda params: params["shape"] != (1000000, 256) and params["add_1dim"],
    )
    @parametrize(
        "wdtype",
        [
            torch.bfloat16,  # extra down cast for dw is needed
            torch.float,
        ],
    )
    @parametrize("split_reductions", (False, True))
    @parametrize(
        "shape", ((1000000, 256), (32768, 2048), (32768, 768), (32768 + 1023, 768))
    )
    @parametrize("max_autotune", (False, True))
    @parametrize("initial_xblock", (1, 2))
    @parametrize("add_1dim", (False, True))
    # The test OOM in CI sometimes. Ask for more memory to make it stable.
    @largeTensorTest("16GB", device=GPU_TYPE, inductor=True)
    def test_rms_norm_bwd(
        self,
        wdtype,
        split_reductions,
        shape,
        max_autotune,
        initial_xblock,
        add_1dim,
    ):
        # max_autotune can be slow and cost resource, trim down the tests
        # for max autotune
        if max_autotune and not (
            wdtype == torch.bfloat16
            and not split_reductions
            and shape in ((32768, 768), (32769, 768))
            and initial_xblock == 1
            and inductor_config.triton.mix_order_reduction
        ):
            self.skipTest("Skip non-critical tests to save resources.")

        if shape != (1000000, 256) and add_1dim:
            self.skipTest("Skip non-critical tests to save resources.")

        def f(x, w, eps):
            orig_dtype = x.dtype

            x = x.float()
            rsqrt = torch.rsqrt((x * x).sum(dim=-1) / x.shape[-1] + eps)
            y = (x * rsqrt[:, None] * w).to(dtype=orig_dtype)
            return y

        def fwd_bwd(f):
            x.grad = None
            w.grad = None
            out = f(x, w, eps)
            out.backward(dy)
            return x.grad, w.grad

        torch.manual_seed(1337)

        # M, N = 1152 * 500, 384
        M, N = shape
        x = torch.randn(M, N, dtype=torch.bfloat16, device=GPU_TYPE, requires_grad=True)
        if add_1dim:
            x = x[:, None, :]

        w = torch.randn(N, dtype=wdtype, device=GPU_TYPE, requires_grad=True)
        dy = torch.randn_like(x)
        eps = 1e-5

        opt_f = torch.compile(
            f,
            options={
                "split_reductions": split_reductions,
                "triton.mix_order_reduction_initial_xblock": initial_xblock,
                **(
                    {
                        "max_autotune": True,
                        "coordinate_descent_tuning": True,
                    }
                    if max_autotune
                    else {}
                ),
            },
        )

        ref = fwd_bwd(f)
        act, (_, bwd_wrapper) = utils.run_and_get_code(fwd_bwd, opt_f)

        self.assertTrue(
            same(ref, act, tol=1e-2), lambda msg: f"{msg}\nref:\n{ref}\nact:\n{act}"
        )
        self.assertEqual(
            inductor_config.triton.mix_order_reduction,
            metrics.codegen_mix_order_reduction,
        )

    @unittest.skipUnless(HAS_GPU_TMA, "Test requires Triton TMA device support")
    @parametrize("allow_multi_stages", (False, True))
    @inductor_config.patch(
        {
            "triton.use_tensor_descriptor": True,
            "assume_aligned_inputs": True,
        }
    )
    # The 1M-row input plus its grads needs a fair amount of device memory.
    @largeTensorTest("16GB", device=GPU_TYPE, inductor=True)
    def test_rms_norm_bwd_tma(self, allow_multi_stages):
        """
        Regression test for https://github.com/pytorch/pytorch/issues/186241.

        With TMA enabled, the mix-order reduction loop used to leave the scalar
        `xoffset` (which TMA descriptors index off) frozen while only advancing
        the `xindex` tensor, so every loop iteration read/wrote the first tile
        and produced wrong results. Triton cannot pipeline device-side tensor
        map creation, so these kernels use one stage.

        ``allow_multi_stages=True`` verifies that device-side TMA still forces
        NUM_STAGES=1; ``False`` disables multi-staging globally as a sanity check.
        """
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x, w, eps):
            orig_dtype = x.dtype
            x = x.float()
            rsqrt = torch.rsqrt((x * x).sum(dim=-1) / x.shape[-1] + eps)
            return (x * rsqrt[:, None] * w).to(dtype=orig_dtype)

        def fwd_bwd(compiled_f):
            x.grad = None
            w.grad = None
            out = compiled_f(x, w, eps)
            out.backward(dy)
            return x.grad, w.grad

        torch.manual_seed(1337)
        # Large M so the RSPLIT loop runs many iterations per program: this is
        # what surfaces the stale-xoffset bug (a single iteration would hide it).
        M, N = 1000000, 256
        x = torch.randn(M, N, dtype=torch.bfloat16, device=GPU_TYPE, requires_grad=True)
        w = torch.randn(N, dtype=torch.bfloat16, device=GPU_TYPE, requires_grad=True)
        dy = torch.randn_like(x)
        eps = 1e-5

        opt_f = torch.compile(
            f,
            options={
                "split_reductions": False,
                "triton.mix_order_reduction_allow_multi_stages": allow_multi_stages,
            },
        )

        ref = fwd_bwd(f)
        act, (_, bwd_wrapper) = utils.run_and_get_code(fwd_bwd, opt_f)

        self.assertTrue(same(ref, act, tol=1e-2), f"ref:\n{ref}\nact:\n{act}")
        self.assertEqual(
            inductor_config.triton.mix_order_reduction,
            metrics.codegen_mix_order_reduction,
        )
        if inductor_config.triton.mix_order_reduction:
            # The fix advances the scalar xoffset inside the mix-order loop so
            # TMA descriptors point at the right tile each iteration.
            (
                FileCheck()
                .check("'uses_tma': True")
                .check("'uses_device_tma': True")
                .check("xoffset += XBLOCK")
                .run(bwd_wrapper)
            )

    @unittest.skipUnless(HAS_GPU_TMA, "Test requires Triton TMA device support")
    @parametrize("allow_multi_stages", (False, True))
    @parametrize("shape", ((32768, 256), (32768 + 1023, 768)))
    @inductor_config.patch(
        {
            "triton.use_tensor_descriptor": True,
            "assume_aligned_inputs": True,
            # Pin the split size so each program runs several loop iterations
            # (iterations = RSPLIT_SIZE // XBLOCK) regardless of the input size
            # and SM count. This is what lets a small input surface the
            # stale-xoffset bug that test_rms_norm_bwd_tma reproduces at 1M rows.
            "triton.mix_order_reduction_split_size": 64,
        }
    )
    def test_rms_norm_bwd_tma_small(self, allow_multi_stages, shape):
        """
        Small, CI-friendly variant of test_rms_norm_bwd_tma (regression test for
        https://github.com/pytorch/pytorch/issues/186241).

        With the split size pinned, every program advances its TMA descriptor
        offset across multiple loop iterations, so a stale xoffset still
        produces wrong results at these sizes. The non-divisible-M shape also
        exercises the masked tail with TMA descriptors.
        """
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x, w, eps):
            orig_dtype = x.dtype
            x = x.float()
            rsqrt = torch.rsqrt((x * x).sum(dim=-1) / x.shape[-1] + eps)
            return (x * rsqrt[:, None] * w).to(dtype=orig_dtype)

        def fwd_bwd(compiled_f):
            x.grad = None
            w.grad = None
            out = compiled_f(x, w, eps)
            out.backward(dy)
            return x.grad, w.grad

        torch.manual_seed(1337)
        M, N = shape
        x = torch.randn(M, N, dtype=torch.bfloat16, device=GPU_TYPE, requires_grad=True)
        w = torch.randn(N, dtype=torch.bfloat16, device=GPU_TYPE, requires_grad=True)
        dy = torch.randn_like(x)
        eps = 1e-5

        opt_f = torch.compile(
            f,
            options={
                "split_reductions": False,
                "triton.mix_order_reduction_allow_multi_stages": allow_multi_stages,
            },
        )

        ref = fwd_bwd(f)
        act, (_, bwd_wrapper) = utils.run_and_get_code(fwd_bwd, opt_f)

        self.assertTrue(same(ref, act, tol=1e-2), f"ref:\n{ref}\nact:\n{act}")
        self.assertEqual(
            inductor_config.triton.mix_order_reduction,
            metrics.codegen_mix_order_reduction,
        )
        if inductor_config.triton.mix_order_reduction:
            (
                FileCheck()
                .check("'uses_tma': True")
                .check("'uses_device_tma': True")
                .check("xoffset += XBLOCK")
                .run(bwd_wrapper)
            )

    @parametrize(
        "wbdtype",
        [
            torch.bfloat16,  # extra down cast for dw/db is needed
            torch.float,
        ],
    )
    @parametrize("split_reductions", (False, True))
    @parametrize("shape", ((32768, 768), (32769, 768)))
    def test_layer_norm_bwd_with_bias(self, wbdtype, split_reductions, shape):
        def f(x, w, b, eps):
            return F.layer_norm(x, x.shape[-1:], w.float(), b.float(), eps)

        def fwd_bwd(f):
            x.grad = None
            w.grad = None
            b.grad = None
            out = f(x, w, b, eps)
            out.backward(dy)
            return x.grad, w.grad, b.grad

        # M, N = 1152 * 500, 384
        M, N = shape
        xdtype = torch.float
        x = torch.randn(M, N, dtype=xdtype, device=GPU_TYPE, requires_grad=True)
        w = torch.randn(N, dtype=wbdtype, device=GPU_TYPE, requires_grad=True)
        b = torch.randn(N, dtype=wbdtype, device=GPU_TYPE, requires_grad=True)
        dy = torch.randn_like(x)
        eps = 1e-5

        opt_f = torch.compile(
            f,
            options={
                "split_reductions": split_reductions,
            },
        )

        ref = fwd_bwd(f)
        act, (_, bwd_wrapper) = utils.run_and_get_code(fwd_bwd, opt_f)

        self.assertTrue(
            same(ref, act, tol=1e-2), lambda msg: f"{msg}\nref:\n{ref}\nact:\n{act}"
        )
        self.assertEqual(
            inductor_config.triton.mix_order_reduction,
            metrics.codegen_mix_order_reduction,
        )

    @parametrize("dynamic_dims", ([0], [1], [0, 1]))
    def test_rms_norm_bwd_with_dynamic_shape(self, dynamic_dims):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x, w, eps):
            return F.rms_norm(x, x.shape[-1:], weight=w, eps=eps)

        def fwd_bwd(f):
            x.grad = None
            w.grad = None
            out = f(x, w, eps)
            out.backward(dy)
            return x.grad, w.grad

        M0, M1, N = 251, 223, 128
        wbdtype = torch.float
        xdtype = torch.float
        x = torch.randn(M0, M1, N, dtype=xdtype, device=GPU_TYPE, requires_grad=True)
        torch._dynamo.mark_dynamic(x, (0, 1))
        w = torch.randn(N, dtype=wbdtype, device=GPU_TYPE, requires_grad=True)
        dy = torch.randn_like(x)
        eps = 1e-5

        opt_f = torch.compile(
            f,
            options={
                "split_reductions": False,
            },
        )

        ref = fwd_bwd(f)
        act, (_, bwd_wrapper) = utils.run_and_get_code(fwd_bwd, opt_f)

        self.assertTrue(
            same(ref, act, tol=1e-2), lambda msg: f"{msg}\nref:\n{ref}\nact:\n{act}"
        )
        self.assertEqual(
            inductor_config.triton.mix_order_reduction,
            metrics.codegen_mix_order_reduction,
        )

    @parametrize("dynamic_dims", ([0], [1], [0, 1]))
    def test_layer_norm_bwd_with_dynamic_shape(self, dynamic_dims):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x, w, eps):
            return F.layer_norm(x, x.shape[-1:], weight=w, bias=None, eps=eps)

        def fwd_bwd(f):
            x.grad = None
            w.grad = None
            out = f(x, w, eps)
            out.backward(dy)
            return x.grad, w.grad

        M0, M1, N = 251, 223, 128
        wbdtype = torch.float
        xdtype = torch.float
        x = torch.randn(M0, M1, N, dtype=xdtype, device=GPU_TYPE, requires_grad=True)
        torch._dynamo.mark_dynamic(x, dynamic_dims)
        w = torch.randn(N, dtype=wbdtype, device=GPU_TYPE, requires_grad=True)
        dy = torch.randn_like(x)
        eps = 1e-5

        opt_f = torch.compile(f)

        ref = fwd_bwd(f)
        act, (_, bwd_wrapper) = utils.run_and_get_code(fwd_bwd, opt_f)

        self.assertTrue(
            same(ref, act, tol=1e-2), lambda msg: f"{msg}\nref:\n{ref}\nact:\n{act}"
        )
        self.assertEqual(
            inductor_config.triton.mix_order_reduction,
            metrics.codegen_mix_order_reduction,
        )

    @parametrize("split_reductions", (False, True))
    @parametrize("shape", ((32768, 768), (32769, 768)))
    def test_layer_norm_bwd_no_bias(self, split_reductions, shape):
        def f(x, w, eps):
            return F.layer_norm(x, x.shape[-1:], w, bias=None, eps=eps)

        def fwd_bwd(f):
            x.grad = None
            w.grad = None
            out = f(x, w, eps)
            out.backward(dy)
            return x.grad, w.grad

        # M, N = 1152 * 500, 384
        M, N = shape
        xdtype = torch.float
        wbdtype = torch.float
        x = torch.randn(M, N, dtype=xdtype, device=GPU_TYPE, requires_grad=True)
        w = torch.randn(N, dtype=wbdtype, device=GPU_TYPE, requires_grad=True)
        dy = torch.randn_like(x)
        eps = 1e-5

        opt_f = torch.compile(
            f,
            options={
                "split_reductions": split_reductions,
            },
        )

        ref = fwd_bwd(f)
        act, (_, bwd_wrapper) = utils.run_and_get_code(fwd_bwd, opt_f)

        self.assertTrue(
            same(ref, act, tol=1e-2), lambda msg: f"{msg}\nref:\n{ref}\nact:\n{act}"
        )
        self.assertEqual(
            inductor_config.triton.mix_order_reduction,
            metrics.codegen_mix_order_reduction,
        )

    @parametrize("split_reductions", (False, True))
    @parametrize("dtype", [torch.bfloat16, torch.float])
    def test_rms_norm_sharing_weights(self, split_reductions, dtype):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(xs, w, eps):
            ys = []
            for x in xs:
                ys.append(F.rms_norm(x, x.shape[-1:], w, eps=eps))
            return ys

        num_norm = 3
        M, N = 32768, 768
        xs = [
            torch.randn(M, N, dtype=dtype, device=GPU_TYPE, requires_grad=True)
            for _ in range(num_norm)
        ]
        w = torch.randn(N, dtype=dtype, device=GPU_TYPE, requires_grad=True)
        dys = [torch.randn_like(xs[0]) for _ in range(num_norm)]
        eps = 1e-5

        ref = f(xs, w, eps)

        # use float64 to compute ref_grads for precision
        # and cast back to original dtype
        xs_f64 = [x.to(torch.float64) for x in xs]
        w_f64 = w.to(torch.float64)
        dys_f64 = [dy.to(torch.float64) for dy in dys]
        ref_f64 = f(xs_f64, w_f64, eps)
        ref_grads_f64 = torch.autograd.grad(ref_f64, [*xs_f64, w_f64], dys_f64)
        ref_grads = [g.to(dtype) for g in ref_grads_f64]

        act = torch.compile(
            f,
            options={
                "split_reductions": split_reductions,
            },
        )(xs, w, eps)
        act_grads, (wrapper,) = utils.run_and_get_code(
            lambda: torch.autograd.grad(act, [*xs, w], dys)
        )
        # bfloat16 cause big numerical instability for grad_weight
        tol = 1e-3 if dtype == torch.float32 else 0.5
        self.assertTrue(same((ref, ref_grads), (act, act_grads), tol=tol))
        self.assertEqual(
            metrics.codegen_mix_order_reduction,
            num_norm,
        )

        # a single mix order reduction kernel get shared
        FileCheck().check_count("MixOrderReductionGrid", 1, exactly=True).run(wrapper)

    @parametrize("split_reductions", (False, True))
    @parametrize("dtype", [torch.bfloat16, torch.float])
    @parametrize("has_bias", [False, True])
    def test_layer_norm_sharing_weights(self, split_reductions, dtype, has_bias):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(xs, w, bias, eps):
            ys = []
            for x in xs:
                ys.append(F.layer_norm(x, x.shape[-1:], w, bias=bias, eps=eps))
            return ys

        num_norm = 3
        M, N = 32768, 768
        xs = [
            torch.randn(M, N, dtype=dtype, device=GPU_TYPE, requires_grad=True)
            for _ in range(num_norm)
        ]
        w = torch.randn(N, dtype=dtype, device=GPU_TYPE, requires_grad=True)
        b = (
            torch.randn(N, dtype=dtype, device=GPU_TYPE, requires_grad=True)
            if has_bias
            else None
        )
        dys = [torch.randn_like(xs[0]) for _ in range(num_norm)]
        eps = 1e-5

        ref = f(xs, w, b, eps)
        act = torch.compile(
            f,
            options={
                "split_reductions": split_reductions,
            },
        )(xs, w, b, eps)

        inputs_for_grad = [*xs, w]
        if has_bias:
            inputs_for_grad.append(b)
        ref_grads = torch.autograd.grad(ref, inputs_for_grad, dys)
        act_grads, (wrapper,) = utils.run_and_get_code(
            lambda: torch.autograd.grad(act, inputs_for_grad, dys)
        )
        tol = 1e-3 if dtype == torch.float32 else 1e-2
        if GPU_TYPE == "xpu":
            tol = 1e-3 if dtype == torch.float32 else 2e-2
        self.assertTrue(same((ref, ref_grads[:-2]), (act, act_grads[:-2]), tol=tol))
        if dtype == torch.float32:
            # bfloat16 cause big numerical instability for grad_weight
            # and grad_bias
            torch.testing.assert_close(
                ref_grads[-2:], act_grads[-2:], atol=tol, rtol=tol
            )
        self.assertEqual(
            metrics.codegen_mix_order_reduction,
            num_norm,
        )

        # a single mix order reduction kernel get shared
        FileCheck().check_count("MixOrderReductionGrid", 1, exactly=True).run(wrapper)

    @parametrize("split_reductions", (False, True))
    def test_chained_modulated_norm_shared_table(self, split_reductions):
        """
        Regression test for https://github.com/pytorch/pytorch/issues/193061

        The grads of the chunk()-ed shared table assemble into one buffer via
        cat, so the mix-order reduction outputs have NonOwningLayout. The
        final reduction must write through the view instead of rebinding the
        name, otherwise the second norm's slice grads are never written.
        """
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        M, N = 32768, 512
        eps = 1e-6

        def f(x, table):
            mods = table.chunk(4, dim=1)
            for i in range(2):
                shift, scale = mods[2 * i], mods[2 * i + 1]
                x = x + (F.layer_norm(x, x.shape[-1:], eps=eps) * (1 + scale) + shift)
            return x.square().mean()

        x = torch.randn(1, M, N, device=GPU_TYPE)
        table = torch.randn(1, 4, N, device=GPU_TYPE, requires_grad=True)

        (ref_grad,) = torch.autograd.grad(f(x, table), table)
        act = torch.compile(
            f,
            options={
                "split_reductions": split_reductions,
            },
        )(x, table)
        (act_grad,), (wrapper,) = utils.run_and_get_code(
            lambda: torch.autograd.grad(act, table)
        )

        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        # the slice grads alias the shared cat buffer: the final reduction
        # must be written through the view, never bound to a fresh tensor
        FileCheck().check(".copy_(workspace_").run(wrapper)
        self.assertNotIn("= workspace_", wrapper)
        torch.testing.assert_close(ref_grad, act_grad, atol=1e-4, rtol=1e-4)

    @inductor_config.patch(split_reductions=False)
    def test_dont_fuse_nodes_that_introduce_producer_consumer_rel(self):
        """
        The test constructs an inner reduction, an outer reduction and
        a pointwise kernel.

        The inner reduction and outer reduction will be fused first.
        We don't further fuse the pointwise kernel (with the inner reduction part)
        since that introduces producer/consumer relationship between
        the inner and outer reduction.
        """
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x):
            out1 = x.sum(dim=1)
            out2 = x.sum(dim=0, keepdim=True) + x
            return out1, out2

        x = torch.randn(32768, 768, device=GPU_TYPE)
        self.check_numeric(f, (x,))
        self.assertEqual(1, metrics.codegen_mix_order_reduction)
        # two kernels
        # one is the mix-order reduction kernel
        # the other is the piontwise kernel
        self.assertTrue(2, metrics.generated_kernel_count)

    # A split reduction's finishing stage would already block this fusion.
    @inductor_config.patch(split_reductions=False)
    @parametrize("through_pointwise", (False, True))
    def test_outer_reduction_reads_outer_reduction(self, through_pointwise):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x, w):
            col = x.sum(0)
            if through_pointwise:
                col = col * 2 + 1
            return (x * w).sum(-1), col, (x * col).sum(0)

        x = torch.randn(8192, 1024, device=GPU_TYPE)
        w = torch.randn(1024, device=GPU_TYPE)
        self.check_numeric(f, (x, w))
        # The direct case fuses the column sums first. With a pointwise node,
        # the first column sum can still fuse with the row sum.
        self.assertEqual(int(through_pointwise), metrics.codegen_mix_order_reduction)

    def test_merge_outer_reduction_reads_other_outer_side(self):
        from torch._inductor.scheduler import BaseSchedulerNode, FusedMixOrderReductions

        # Construct the mix-order merge directly to exercise its legality check.
        def reduction(name, ancestors=()):
            node = mock.create_autospec(BaseSchedulerNode, instance=True)
            node.get_operation_names.return_value = OrderedSet([name])
            node.get_nodes.return_value = [node]
            node.is_reduction.return_value = True
            node.ancestors = OrderedSet(ancestors)
            return node

        def mix_order(row, outer, row_groups=1):
            node = mock.create_autospec(FusedMixOrderReductions, instance=True)
            node.node1, node.node2 = row, outer
            node.row_groups = row_groups
            node.has_strict_reduction.return_value = False
            node.sub_node_can_fuse.return_value = True
            return node

        first = mix_order(reduction("row1"), reduction("col1"))
        independent = mix_order(reduction("row2"), reduction("col2"))
        dependent = mix_order(reduction("row2"), reduction("col2", ["col1"]))
        self.assertTrue(FusedMixOrderReductions.can_fuse_with(first, independent))
        self.assertFalse(FusedMixOrderReductions.can_fuse_with(first, dependent))
        grouped = mix_order(reduction("row2"), reduction("col2"), row_groups=16)
        self.assertFalse(FusedMixOrderReductions.can_fuse_with(first, grouped))

    @patch("torch._inductor.scheduler.MixOrderReduction.get_numel_rnumel")
    @patch("torch._inductor.scheduler.MixOrderReduction.get_common_read")
    @patch("torch._inductor.scheduler.MixOrderReduction.has_mix_reduction_orders")
    def test_mix_order_reduction_non_strict_mode(
        self,
        mock_has_mix_reduction_orders: mock.Mock,
        mock_get_common_read: mock.Mock,
        mock_get_numel_rnumel: mock.Mock,
    ):
        """
        This tests whether we can skip some non-critical checks
        when non_strict mode is on
        """
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        from torch._inductor.scheduler import BaseSchedulerNode

        mock_node_1 = mock.create_autospec(BaseSchedulerNode)
        mock_node_2 = mock.create_autospec(BaseSchedulerNode)

        mock_node_1.is_gpu.return_value = True
        mock_node_2.is_gpu.return_value = True

        mock_node_1.get_device.return_value.type = "cuda"
        mock_node_1.is_reduction.return_value = True
        mock_node_2.is_reduction.return_value = True
        mock_node_1.has_strict_reduction.return_value = False
        mock_node_2.has_strict_reduction.return_value = False

        from torch._inductor.utils import OrderedSet

        mock_node_1.ancestors = OrderedSet()
        mock_node_2.ancestors = OrderedSet()
        mock_node_1.get_operation_names.return_value = OrderedSet()
        mock_node_2.get_operation_names.return_value = OrderedSet()

        mock_has_mix_reduction_orders.return_value = True
        mock_get_common_read.return_value = "common_read"
        from sympy import Integer

        mock_get_numel_rnumel.side_effect = [
            (Integer(2), Integer(1)),
            (Integer(1), Integer(2)),
            (Integer(2), Integer(1)),
            (Integer(1), Integer(2)),
        ]

        mock_node_1.read_writes = mock.Mock()
        mock_node_1.read_writes.reads = []
        mock_node_1.scheduler = mock.Mock(get_backend=lambda d: BaseScheduling(None))

        # Create a dummy graph
        from torch._inductor.graph import GraphLowering
        from torch._inductor.virtualized import V
        from torch.fx.experimental.proxy_tensor import make_fx

        gm = make_fx(lambda: torch.zeros(2, 3))()
        graph = GraphLowering(gm)

        with (
            V.set_graph_handler(graph),
            inductor_config.patch(
                {"triton.mix_order_reduction_non_strict_mode": False}
            ),
        ):
            self.assertFalse(MixOrderReduction.can_fuse(mock_node_1, mock_node_2))
        with (
            V.set_graph_handler(graph),
            inductor_config.patch(
                {
                    "triton.mix_order_reduction_non_strict_mode": True,
                }
            ),
        ):
            self.assertTrue(MixOrderReduction.can_fuse(mock_node_1, mock_node_2))

    @patch("torch._inductor.scheduler.MixOrderReduction.get_numel_rnumel")
    @patch("torch._inductor.scheduler.MixOrderReduction.get_common_read")
    @patch("torch._inductor.scheduler.MixOrderReduction.has_mix_reduction_orders")
    def test_mix_order_reduction_data_dependent_checks_skip_fusion(
        self,
        mock_has_mix_reduction_orders: mock.Mock,
        mock_get_common_read: mock.Mock,
        mock_get_numel_rnumel: mock.Mock,
    ):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        from torch._inductor.scheduler import BaseSchedulerNode
        from torch._inductor.virtualized import V
        from torch.fx.experimental.proxy_tensor import make_fx

        mock_node_1 = mock.create_autospec(BaseSchedulerNode)
        mock_node_2 = mock.create_autospec(BaseSchedulerNode)

        mock_node_1.is_gpu.return_value = True
        mock_node_2.is_gpu.return_value = True
        mock_node_1.get_device.return_value.type = "cuda"
        mock_node_1.is_reduction.return_value = True
        mock_node_2.is_reduction.return_value = True
        mock_node_1.has_strict_reduction.return_value = False
        mock_node_2.has_strict_reduction.return_value = False

        from torch._inductor.utils import OrderedSet

        mock_node_1.ancestors = OrderedSet()
        mock_node_2.ancestors = OrderedSet()
        mock_node_1.get_operation_names.return_value = OrderedSet()
        mock_node_2.get_operation_names.return_value = OrderedSet()

        mock_has_mix_reduction_orders.return_value = True
        mock_get_common_read.return_value = ["common_read"]

        mock_node_1.read_writes = mock.Mock()
        mock_node_1.read_writes.reads = []

        from torch._inductor.graph import GraphLowering

        gm = make_fx(lambda: torch.zeros(2, 3))()
        graph = GraphLowering(gm)
        nrow = graph.sizevars.shape_env.create_unbacked_symint().node.expr
        ncol = graph.sizevars.shape_env.create_unbacked_symint().node.expr
        mock_get_numel_rnumel.return_value = (nrow, ncol)

        with (
            V.set_graph_handler(graph),
            inductor_config.patch(
                {"triton.mix_order_reduction_non_strict_mode": False}
            ),
        ):
            self.assertFalse(MixOrderReduction.can_fuse(mock_node_1, mock_node_2))

    @inductor_config.patch({"triton.mix_order_reduction_non_strict_mode": True})
    def test_no_recompile(self):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x):
            return x.sum(dim=1), x.sum(dim=0)

        x0 = torch.randn(2048, 1024, device=GPU_TYPE)
        torch._dynamo.mark_dynamic(x0, (0,))
        opt_f = torch.compile(f)

        ref = f(x0)
        act = opt_f(x0)

        torch.testing.assert_close(ref, act, atol=1e-3, rtol=1e-3)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)

        opt_f(torch.randn(4096, 1024, device=GPU_TYPE))
        opt_f(torch.randn(512, 1024, device=GPU_TYPE))

        compile_metrics = torch._dynamo.utils._compilation_metrics
        self.assertEqual(len(compile_metrics), 1, "Don't recompile")

    @skipIfXpu(msg="https://github.com/intel/intel-xpu-backend-for-triton/issues/6398")
    def test_additive_rnumel(self):
        """
        Fix https://github.com/pytorch/pytorch/issues/176375
        """
        x = torch.randn(32768, 300, device=GPU_TYPE)
        y = torch.randn(32768, 200, device=GPU_TYPE)
        w = torch.randn(550, device=GPU_TYPE)
        torch._dynamo.mark_dynamic(x, 1)
        torch._dynamo.mark_dynamic(y, 1)

        def f(x, y, w):
            z = torch.cat((x, y), dim=1)

            # Slice w_pool to match dynamic dim. This avoids a guard that would
            # resolve s0+s1 to a concrete value (640), which is essential for
            # keeping rnumel symbolic in the generated code.
            w = w[: z.shape[-1]]  # [s0+s1], no concrete-equality guard
            z = z * w
            scale = z.sum()
            z = z + scale
            return z.sum(dim=0), z.sum(dim=1)

        ref = f(x, y, w)
        act = torch.compile(f)(x, y, w)

        torch.testing.assert_close(ref, act, atol=1e-3, rtol=1e-3)

        self.assertEqual(
            inductor_config.triton.mix_order_reduction,
            metrics.codegen_mix_order_reduction,
        )

    @recover_orig_fp32_precision
    def test_additive_num_splits(self):
        """
        When the `num_splits` is an additive expression, a pair of
        parenthesis is required.
        """
        torch.set_float32_matmul_precision("high")
        linear1 = nn.Linear(1000, 1000).to(GPU_TYPE)
        norm = nn.LayerNorm(1000).to(GPU_TYPE)

        def model(x):
            return norm(linear1(x[:, :-1].reshape(-1, 1000)))

        compiled_model = torch.compile(model)
        x = torch.randn(32, 200, 1000, device=GPU_TYPE)
        torch._dynamo.mark_dynamic(x, 1)
        compiled_model(x).sum().backward()

        act = linear1.weight.grad, linear1.bias.grad

        linear1.zero_grad()
        norm.zero_grad()
        model(x).sum().backward()
        ref = linear1.weight.grad, linear1.bias.grad

        torch.testing.assert_close(ref, act, atol=1e-3, rtol=1e-3)

    @largeTensorTest("36GB", device=GPU_TYPE, inductor=True)
    def test_out_of_shared_memory(self):
        """
        Fix https://github.com/pytorch/pytorch/issues/175250
        """
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        NUM_HEADS = 32
        NUM_KV_HEADS = 8
        HEAD_DIM = 128
        HIDDEN_SIZE = NUM_HEADS * HEAD_DIM * 2
        SEQ_LEN = 8192 * 2

        def rotate_half(x):
            x1 = x[..., : x.shape[-1] // 2]
            x2 = x[..., x.shape[-1] // 2 :]
            return torch.cat((-x2, x1), dim=-1)

        def apply_rotary_pos_emb(q, k, cos, sin):
            cos = cos[:, None, :, :]
            sin = sin[:, None, :, :]
            return (q * cos) + (rotate_half(q) * sin), (k * cos) + (
                rotate_half(k) * sin
            )

        @torch.compile
        def forward(
            x,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            embed_norm,
            hidden_norm,
            cos,
            sin,
        ):
            batch, seq_len, _ = x.shape

            # Eagle3 first layer: split concatenated [embeds, hidden] input
            mid = x.shape[2] // 2
            embeds, hidden = x.split(mid, dim=-1)

            # Dual RMSNorm (pow, sum, div, mul in backward)
            embeds = embed_norm(embeds)
            hidden = hidden_norm(hidden)
            residual = hidden

            # Recombine for attention input (2 * HIDDEN_SIZE)
            x = torch.cat([embeds, hidden], dim=-1)

            # Adding a graph break here "fixes" the issue
            # by breaking up the fused op
            # torch._dynamo.graph_break()

            # Q/K/V projections from 2*hidden_size input
            q = q_proj(x).view(batch, seq_len, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            k = k_proj(x).view(batch, seq_len, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
            v = v_proj(x).view(batch, seq_len, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)

            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k = torch.repeat_interleave(k, NUM_HEADS // NUM_KV_HEADS, dim=1)
            v = torch.repeat_interleave(v, NUM_HEADS // NUM_KV_HEADS, dim=1)
            out = q.contiguous() @ k.contiguous().transpose(-2, -1) @ v.contiguous()

            out = out.transpose(1, 2).contiguous().reshape(batch, seq_len, -1)
            return o_proj(out) + residual

        # Layers
        embed_norm = nn.RMSNorm(HIDDEN_SIZE).to(GPU_TYPE)
        hidden_norm = nn.RMSNorm(HIDDEN_SIZE).to(GPU_TYPE)
        # Q/K/V project from 2*HIDDEN_SIZE (concatenated embeds + hidden)
        q_proj = nn.Linear(2 * HIDDEN_SIZE, NUM_HEADS * HEAD_DIM, bias=False).to(
            GPU_TYPE
        )
        k_proj = nn.Linear(2 * HIDDEN_SIZE, NUM_KV_HEADS * HEAD_DIM, bias=False).to(
            GPU_TYPE
        )
        v_proj = nn.Linear(2 * HIDDEN_SIZE, NUM_KV_HEADS * HEAD_DIM, bias=False).to(
            GPU_TYPE
        )
        o_proj = nn.Linear(NUM_HEADS * HEAD_DIM, HIDDEN_SIZE, bias=False).to(GPU_TYPE)

        # Block mask - simple causal only
        def causal_mask(_b, _h, q, kv):
            return q >= kv

        # Rotary embeddings (precomputed, no grad needed)
        inv_freq = 1.0 / (
            500000.0
            ** (
                torch.arange(0, HEAD_DIM, 2, dtype=torch.float32, device=GPU_TYPE)
                / HEAD_DIM
            )
        )
        pos = torch.arange(1, SEQ_LEN + 1, dtype=torch.float32, device=GPU_TYPE)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(0)
        cos, sin = emb.cos(), emb.sin()

        # Input: 2*HIDDEN_SIZE to match split [embeds, hidden]
        x = torch.randn(
            1, SEQ_LEN, 2 * HIDDEN_SIZE, device=GPU_TYPE, requires_grad=True
        )

        out = forward(
            x,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            embed_norm,
            hidden_norm,
            cos,
            sin,
        )
        loss = out.sum()
        loss.backward()
        self.assertTrue(metrics.codegen_mix_order_reduction > 1)

    @inductor_config.patch("triton.mix_order_reduction", True)
    @inductor_config.patch("triton.mix_order_reduction_non_strict_mode", True)
    def test_dimension_refactoring_mismatch(self):
        """
        This reproduces an issue where `simplify_and_reorder()` produces a different
        dimension factorization than `_original_ranges` used during fusion decision.
        For example, fusion might see (13, 8472) but codegen sees (26, 4236) after
        the reduction split optimization adds a factor of 2 to the pointwise dimensions.

        We skip fusing split reductions for node1 in this case.
        """

        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        # Reproduce the RMSNorm backward pattern that triggered the bug.
        # The key is:
        # - Shape (M, N) = (13, 8472) where N=8472 is large enough to trigger split
        # - RMSNorm backward creates reductions along both dimensions
        # - The feature dimension reduction (8472) gets split with factor 2
        # - Mix order reduction tries to fuse these, but groups don't match after split
        def f(x, w, eps):
            orig_dtype = x.dtype
            x = x.float()
            # RMSNorm forward: y = x * rsqrt(mean(x^2) + eps) * w
            rsqrt = torch.rsqrt((x * x).sum(dim=-1) / x.shape[-1] + eps)
            y = (x * rsqrt[:, None] * w).to(dtype=orig_dtype)
            return y

        def fwd_bwd(compiled_f):
            x.grad = None
            w.grad = None
            out = compiled_f(x, w, eps)
            out.backward(dy)
            return x.grad, w.grad

        # Use the exact shape from the bug report: (13, 8472)
        # 8472 = 2 * 4236, so split with factor 2 gives sub-reductions of 4236
        M, N = 13, 8472
        x = torch.randn(M, N, dtype=torch.float32, device=GPU_TYPE, requires_grad=True)
        w = torch.randn(N, dtype=torch.float32, device=GPU_TYPE, requires_grad=True)
        dy = torch.randn_like(x)
        eps = 1e-5

        opt_f = torch.compile(f)

        ref = fwd_bwd(f)
        act = fwd_bwd(opt_f)
        torch.testing.assert_close(ref, act, atol=1e-3, rtol=1e-3)
        self.assertGreaterEqual(metrics.codegen_mix_order_reduction, 0)

    def test_keepdim_shape_mismatch(self):
        """
        Test that MixOrderReduction correctly handles keepdim=True reductions.

        This test reproduces a bug where the final reduction in MixOrderReduction
        generates `view(nsplit, rnumel).sum(dim=0)` which produces shape [rnumel],
        but the expected output should be [1, rnumel] when keepdim=True.

        The error manifests as:
        RuntimeError: Function CompiledFunctionBackward returned an invalid gradient
        at index N - got [2048] but expected shape compatible with [1, 2048]
        """
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        # Create a model that produces reductions with keepdim=True in the backward pass
        # This pattern is common in normalization layers like RMSNorm/LayerNorm
        class KeepDimReductionModel(nn.Module):
            def __init__(self, hidden_size):
                super().__init__()
                # Using shape [1, hidden_size] to ensure keepdim=True in backward
                self.weight = nn.Parameter(torch.ones(1, hidden_size))
                self.bias = nn.Parameter(torch.zeros(1, hidden_size))

            def forward(self, x):
                # x: [batch, hidden_size]
                # Normalization-like operation that produces keepdim reductions in backward
                mean = x.mean(dim=-1, keepdim=True)
                var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
                x_norm = (x - mean) / (var + 1e-5).sqrt()
                return x_norm * self.weight + self.bias

        M, N = 32768, 2048  # Large batch to trigger mix order reduction
        model = KeepDimReductionModel(N).to(GPU_TYPE)

        x = torch.randn(M, N, dtype=torch.float32, device=GPU_TYPE, requires_grad=True)
        dy = torch.randn_like(x)

        def fwd_bwd(model, x, dy):
            x.grad = None
            model.zero_grad()
            out = model(x)
            out.backward(dy)
            return x.grad, model.weight.grad, model.bias.grad

        # Reference (eager)
        ref = fwd_bwd(model, x, dy)

        # Compiled with mix order reduction
        compiled_model = torch.compile(model)
        act = fwd_bwd(compiled_model, x, dy)

        # Verify numerical correctness
        self.assertTrue(
            same(ref, act, tol=1e-3), lambda msg: f"{msg}\nref:\n{ref}\nact:\n{act}"
        )

        # Verify mix order reduction was used
        self.assertGreater(
            metrics.codegen_mix_order_reduction,
            0,
            "Mix order reduction should be triggered",
        )

    def test_multi_dim_reduction_output_shape(self):
        """
        Regression test for https://github.com/pytorch/pytorch/issues/178080:
        two reductions over different dims in the same compiled function must
        produce correctly-shaped outputs.

        x.sum(dim=(1, 2)) over [32768, 512, 2] -> [32768]
        x.sum(dim=0)      over [32768, 512, 2] -> [512, 2]
        """

        def f(x):
            return x.sum(dim=(1, 2)), x.sum(dim=0)

        x = torch.randn(32768, 512, 2, device=GPU_TYPE)
        ref = f(x)
        act = torch.compile(f)(x)

        self.assertEqual(list(act[0].shape), list(ref[0].shape))
        self.assertEqual(list(act[1].shape), list(ref[1].shape))
        self.assertTrue(same(ref, act, tol=1e-3))

    @parametrize(
        "split_reductions,coalesce_tiling_analysis,mutate_y",
        [
            (True, False, False),
            (True, True, False),
            (True, True, True),
            (False, True, False),
        ],
    )
    def test_leftover_pointwise_of_two_sizes(
        self, split_reductions, coalesce_tiling_analysis, mutate_y
    ):
        """
        The column sum's fused node also holds ``w + col`` (d) and
        ``y * w[:, None]`` (d * W). Mix-order codegen computes the column sum
        in the row-sum kernel, so these two are generated without it and fit
        together only in the column sum's (d, W) loop. That loop must be in
        the generated code, or this path did not run (e.g. W is not the split
        count of the column sum).
        """
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x, y, w):
            outs = x.sum(dim=1), w + x.sum(dim=0), y * w[:, None]
            if mutate_y:
                y.copy_(y * 0.5 + 1.0)
            return outs

        M, d = 16384, 512
        device = torch.device(
            GPU_TYPE, torch.get_device_module(GPU_TYPE).current_device()
        )
        W = (
            V.choices.reduction_split_factor(device, M, d, inner_reduction=False)
            if split_reductions
            else M
        )
        args = [
            torch.randn(M, d, device=GPU_TYPE),
            torch.randn(d, W, device=GPU_TYPE),
            torch.randn(d, device=GPU_TYPE),
        ]
        ref_args = [a.clone() for a in args]
        ref = f(*ref_args)
        with inductor_config.patch(
            {
                "split_reductions": split_reductions,
                "triton.coalesce_tiling_analysis": coalesce_tiling_analysis,
            }
        ):
            act, (code,) = utils.run_and_get_code(torch.compile(f), *args)

        self.assertTrue(same((ref, ref_args), (act, args), tol=1e-3))
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        self.assertRegex(code, rf"xnumel = {d}\n *r0_numel = {W}\n")

    def compile_with_outer_split(self, f, args, numel, split):
        """Compile f and verify that mix-order sees the requested outer split."""
        cancelled = []
        cancel = SchedulerNode.cancel_reduction_split

        def spy(node):
            cancelled.append(MixOrderReduction.is_split_reduction(node))
            return cancel(node)

        with (
            V.set_choices_handler(
                _SplitOuterReductionChoices(numel, 32 if split else 1)
            ),
            mock.patch.object(SchedulerNode, "cancel_reduction_split", spy),
        ):
            act, (code,) = utils.run_and_get_code(torch.compile(f), *args)
        self.assertEqual(1, metrics.codegen_mix_order_reduction)
        self.assertTrue(cancelled)
        self.assertEqual(cancelled, [split] * len(cancelled))
        return act, code

    @parametrize("split", (False, True))
    @parametrize("permuted", (False, True))
    def test_outer_reduction_of_permuted_view(self, permuted, split):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x, dy):
            t = x * dy
            outer = t.permute(0, 2, 4, 1, 3) if permuted else t
            return t.sum((1, 2, 3, 4)), outer.sum(0)

        args = [_small_ints((16384, 4, 8, 2, 8)) for _ in range(2)]
        act, code = self.compile_with_outer_split(f, args, 512, split)
        self.assertEqual(act, f(*args))
        if not permuted:
            self.assertIn(".sum(dim=0).view(", code)
            self.assertNotIn(".copy_(", code)

    @parametrize("split", (False, True))
    def test_outer_reduction_with_transposed_layout(self, split):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        dtype = torch.float
        if GPU_TYPE == "cuda" and torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            dtype = torch.bfloat16
        w = _small_ints((16, 64), dtype)
        x = _small_ints((16384, 16, 32), dtype)

        def f(x):
            return x.sum((1, 2)), x.transpose(1, 2).sum(0) @ w

        act, code = self.compile_with_outer_split(f, (x,), 512, split)
        self.assertEqual(act, f(x))
        self.assertEqual(1, code.count("tl.load("))
        self.assertIn(".as_strided(", code)
        self.assertNotIn(".copy_(", code)

    @inductor_config.patch({"comprehensive_padding": True, "pad_outputs": True})
    def test_padded_outer_reduction_feeds_mm(self):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        w = _small_ints((1100, 8))

        def f(x, dy):
            t = x * dy
            return t.sum((1, 2)), (t.sum(0) + 1) @ w

        args = [_small_ints((4096, 4, 1100)) for _ in range(2)]
        act, code = self.compile_with_outer_split(f, args, 4400, True)
        self.assertEqual(act, f(*args))
        self.assertRegex(code, r"empty_strided_\w+\(\(4, 1100\), \(1120, 1\),")

    def test_split_outer_reduction_input_overwritten(self):
        # The in-place write adds a weak user of the first split stage.
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x, w, dy):
            t = dy * x
            row = (t * w).sum(-1, keepdim=True)
            dx = dy * w - x * row
            dy.copy_(dx)
            return dx, t.sum(0)

        x, dy = (_small_ints((16384, 512)) for _ in range(2))
        w = _small_ints((512,))
        expected = f(x, w, dy.clone())
        act, _ = self.compile_with_outer_split(f, (x, w, dy), 512, True)
        self.assertEqual(act, expected)
        self.assertEqual(dy, expected[0])

    @parametrize("split", (False, True))
    @parametrize("dim", (0, -1))
    def test_outer_reductions_into_cat(self, dim, split):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x, y):
            t = (x * y).transpose(1, 2)
            u = (x + y).transpose(1, 2)
            return t.sum((1, 2)) + u.sum((1, 2)), torch.cat([t.sum(0), u.sum(0)], dim)

        args = [_small_ints((16384, 16, 32)) for _ in range(2)]
        act, code = self.compile_with_outer_split(f, args, 512, split)
        self.assertEqual(act, f(*args))
        self.assertEqual(2, code.count(".copy_("))

    def run_with_split_origin_spy(self, f, args, numel, split):
        """Pin the split and record rejections of pairs (1 node) and joins (2)."""
        rejected = []
        has_mixed_split_origins = MixOrderReduction.has_mixed_split_origins

        def spy(*nodes):
            if out := has_mixed_split_origins(*nodes):
                rejected.append(len(nodes))
            return out

        class SplitOuterReduction(InductorChoices):
            def reduction_split_factor(
                self, device, reduction_numel_hint, numel_hint, inner_reduction
            ):
                return split if not inner_reduction and numel_hint == numel else 1

        with (
            V.set_choices_handler(SplitOuterReduction()),
            mock.patch.object(MixOrderReduction, "has_mixed_split_origins", spy),
        ):
            self.check_numeric(f, args)
        return rejected

    def test_unsplit_reduction_does_not_join_split_outer_side(self):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        # The split stage and grouped sum have the same loops. The row sum
        # pairs with the split stage first because y is wider than x.
        N, D, S = 32768, 768, 256

        def f(x, y, z):
            x = x.float()
            return (y * z).sum(-1), (x * y).sum(0), (x.view(S, -1, D) * 2).sum(1)

        args = (
            torch.randint(0, 3, (N, D), device=GPU_TYPE, dtype=torch.uint8),
            torch.randn(N, D, device=GPU_TYPE),
            torch.randn(N, D, device=GPU_TYPE),
        )
        rejected = self.run_with_split_origin_spy(f, args, D, S)
        self.assertIn(2, rejected)
        self.assertEqual(1, metrics.codegen_mix_order_reduction)

    def test_mixed_split_node_does_not_pair(self):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        # The split stage and grouped sum fuse first. The combined node
        # has loops compatible with the row sum.
        N, D, S = 32768, 768, 8

        def f(x, w):
            x = x.float()
            row = (x.view(-1, S * D) * w).sum(-1)
            return row, x.sum(0), (x.view(S, -1, D) * 2).sum(1)

        args = (
            torch.randint(0, 3, (N, D), device=GPU_TYPE, dtype=torch.uint8),
            torch.randn(N // S, S * D, device=GPU_TYPE),
        )
        rejected = self.run_with_split_origin_spy(f, args, D, S)
        self.assertIn(1, rejected)
        self.assertEqual(0, metrics.codegen_mix_order_reduction)

    @inductor_config.patch({"triton.mix_order_reduction_non_strict_mode": True})
    def test_mixed_split_row_side_pairs(self):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        # The first stage of x.sum() can fuse with x.sum(-1) on the row side.
        M, N = 1024, 8192

        class SplitFullSum(InductorChoices):
            def reduction_split_factor(
                self, device, reduction_numel_hint, numel_hint, inner_reduction
            ):
                return M if numel_hint == 1 else 1

        def f(x):
            return x.sum(-1), x.sum(), x.sum(0)

        with V.set_choices_handler(SplitFullSum()):
            x = torch.randint(-4, 5, (M, N), device=GPU_TYPE, dtype=torch.float)
            self.check_numeric(f, (x,))
        self.assertEqual(1, metrics.codegen_mix_order_reduction)
        self.assertEqual(2, metrics.generated_kernel_count)

    @parametrize("loop_ordering_after_fusion", (False, True))
    @parametrize("joiner", ("contiguous", "strided", "amax"))
    @inductor_config.patch(split_reductions=False)
    def test_contiguous_outer_side_join(self, joiner, loop_ordering_after_fusion):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        # The first two sums pair before the third reduction can join.
        # They share fp32 z. The outer reductions share only uint8 x.
        N, D = 32768, 768

        def f(x, y, z):
            x = x.float()
            xv = x.view(D, N)
            yv = y.t() if joiner == "strided" else y.view(D, N)
            third = xv * yv
            third = third.amax(-1) if joiner == "amax" else third.sum(-1)
            return (x * z).sum(-1), (xv * z.view(D, N)).sum(-1), third

        args = (
            torch.randint(0, 3, (N, D), device=GPU_TYPE, dtype=torch.uint8),
            torch.randint(-4, 5, (N, D), device=GPU_TYPE, dtype=torch.float),
            torch.randint(-4, 5, (N, D), device=GPU_TYPE, dtype=torch.float),
        )
        with inductor_config.patch(
            loop_ordering_after_fusion=loop_ordering_after_fusion
        ):
            self.check_numeric(f, args)
        self.assertEqual(1, metrics.codegen_mix_order_reduction)
        self.assertEqual(2 if joiner == "amax" else 1, metrics.generated_kernel_count)

    @inductor_config.patch(split_reductions=False)
    def test_fuse_with_joins_outer_side_when_row_side_rejects(self):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        # As in test_contiguous_outer_side_join, the third sum joins the outer
        # side, which can_fuse_with checked. fuse_with asks only the row side
        # again and joins the outer side when it rejects, even if the outer side
        # would now reject the sum too (forced here; unreachable today).
        N, D = 32768, 768

        def f(x, y, z):
            x = x.float()
            xv = x.view(D, N)
            third = (xv * y.view(D, N)).sum(-1)
            return (x * z).sum(-1), (xv * z.view(D, N)).sum(-1), third

        fuse_with = FusedMixOrderReductions.fuse_with
        sub_node_can_fuse = FusedMixOrderReductions.sub_node_can_fuse

        def row_side_only(pair, side, other, opposite):
            return side is pair.node1 and sub_node_can_fuse(pair, side, other, opposite)

        def fuse_with_spy(pair, other):
            with mock.patch.object(
                FusedMixOrderReductions, "sub_node_can_fuse", row_side_only
            ):
                return fuse_with(pair, other)

        args = (
            torch.randint(0, 3, (N, D), device=GPU_TYPE, dtype=torch.uint8),
            torch.randint(-4, 5, (N, D), device=GPU_TYPE, dtype=torch.float),
            torch.randint(-4, 5, (N, D), device=GPU_TYPE, dtype=torch.float),
        )
        with mock.patch.object(FusedMixOrderReductions, "fuse_with", fuse_with_spy):
            self.check_numeric(f, args)
        self.assertEqual(1, metrics.codegen_mix_order_reduction)
        self.assertEqual(1, metrics.generated_kernel_count)

    @inductor_config.patch(
        {
            "loop_ordering_after_fusion": False,
            "split_reductions": False,
            "triton.nested_reduction": True,
        }
    )
    def test_nested_reduction_does_not_join_mix_order(self):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x, w):
            y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w
            return y.unflatten(-1, (6, 128)).abs().amax(-1), x.sum(0)

        x = torch.randn((32768, 768), device=GPU_TYPE)
        w = torch.randn(768, device=GPU_TYPE)
        self.check_numeric(f, (x, w))
        self.assertEqual(1, metrics.codegen_mix_order_reduction)
        self.assertEqual(2, metrics.generated_kernel_count)


def _rms_norm_bwd(x, rstd, w, dy):
    # dx is a row reduction, dw a column reduction
    xhat = x * rstd
    g = dy * w
    dx = rstd * (g - xhat * (xhat * g).mean(-1, keepdim=True))
    return dx, (dy * xhat).sum(0)


def _row_groups_norm_bwd(x, w, dy):
    # x, dy: [B, G, F]; w: [G, F], a weight row per row group
    t = dy * x
    row = (t * w).sum(-1, keepdim=True)
    return dy * w - x * row, t.sum(0)


@torch.library.custom_op("_mix_order_reduction::double_", mutates_args={"x"})
def _double_(x: torch.Tensor) -> None:
    x.mul_(2)


@_double_.register_fake
def _(x):
    return None


def run_and_get_mix_order_kernels(fn, *args):
    """Runs fn; returns its result and the sources of its mix-order kernels."""
    result, kernels = utils.run_and_get_kernels(fn, *args)
    return result, [kernel for kernel in kernels if "ws_ptr" in kernel]


_ROW_GROUPS_CONFIG = {
    "triton.cooperative_reductions": False,
    "triton.force_cooperative_reductions": False,
    "triton.mix_order_reduction": True,
    "triton.mix_order_reduction_row_groups": True,
    "force_disable_caches": True,
}


@inductor_config.patch(_ROW_GROUPS_CONFIG)
@unittest.skipIf(
    GPU_TYPE != "cuda" or torch.version.hip is not None,
    "row-group kernels are tested only on NVIDIA GPUs",
)
@instantiate_parametrized_tests
class MixOrderReductionRowGroupsTest(TestBase):
    """See Note [Mix-order reductions over row groups]."""

    def check_row_groups(self, f, args, expected_kernels, tol=1e-3, compiled=None):
        """
        Checks compiled f (or compiled) against float64 eager and its number of
        mix-order kernels; returns their sources.
        """
        ref = f(*pytree.tree_map(lambda a: a.double(), args))
        compiled = compiled or torch.compile(f)
        out, kernels = run_and_get_mix_order_kernels(compiled, *args)
        out = pytree.tree_map(lambda a: a.double(), out)
        self.assertEqual(out, ref, atol=tol, rtol=tol)
        self.assertEqual(metrics.codegen_mix_order_reduction, expected_kernels)
        self.assertEqual(len(kernels), expected_kernels)
        return kernels

    @contextlib.contextmanager
    def returns(self, check, value, where=None):
        # MixOrderReduction.<check> returns value in every call whose arguments
        # satisfy where (all calls by default), and is called so at least once
        results = []
        original = getattr(MixOrderReduction, check)

        def spy(*args, **kwargs):
            result = original(*args, **kwargs)
            if where is None or where(*args, **kwargs):
                results.append(result)
            return result

        with mock.patch.object(MixOrderReduction, check, spy):
            yield
        self.assertTrue(results, f"{check} was not called")
        self.assertEqual(results, [value] * len(results))

    def rejected_by(self, check):
        return self.returns(check, False)

    @staticmethod
    def outer_over(numel):
        # selects calls on reductions with numel outputs before any split
        return lambda node: MixOrderReduction.get_numel_rnumel(node)[0] == numel

    def check_loads_twice(self, f, args):
        # reads_as_row_groups rejects the pair, which reads an input at other
        # elements than the row side; fused anyway, it is still correct
        with self.rejected_by("reads_as_row_groups"):
            self.check_row_groups(f, args, 0)
        torch._dynamo.reset()
        metrics.reset()
        with mock.patch.object(
            MixOrderReduction, "reads_as_row_groups", return_value=True
        ):
            self.check_row_groups(f, args, 1)

    def norm_inputs(self, B, G, F, dtype=torch.float):
        x, dy = (torch.randn(B, G, F, device=GPU_TYPE, dtype=dtype) for _ in range(2))
        return x, torch.randn(G, F, device=GPU_TYPE, dtype=dtype), dy

    @parametrize(
        "shape, bias",
        (
            ((1024, 144, 128), False),
            ((8191, 16, 128), True),
            ((1024, 8, 1024), False),
            ((32768, 1, 256), False),
        ),
    )
    def test_row_groups_norm_bwd(self, shape, bias):
        # G not a power of 2; B not a multiple of the split, with db as a
        # second outer reduction; B == F; G == 1, an ordinary mix-order pair
        def f(x, w, dy):
            out = _row_groups_norm_bwd(x, w, dy)
            return (*out, dy.sum(0)) if bias else out

        (kernel,) = self.check_row_groups(f, self.norm_inputs(*shape), 1)
        B, G, _ = shape
        if G == 1:
            self.assertNotIn("mix_order_row_groups", kernel)
        else:
            self.assertIn(f"'mix_order_row_groups': {G}", kernel)
            # without a fixed XBLOCK, the x mask is dropped only if the
            # largest autotuned XBLOCK divides B
            self.assertEqual(
                "xmask = xindex < xnumel" in kernel,
                B % TRITON_MAX_MIX_ORDER_XBLOCK != 0,
            )
        # x, w and dy, each loaded once for all reductions
        loads = re.findall(r"tl\.load\((in_ptr\d+)", kernel)
        self.assertEqual(sorted(loads), ["in_ptr0", "in_ptr1", "in_ptr2"])
        self.assertEqual(kernel.count("tl.store(ws_ptr"), 1 + bias)

    @parametrize("dtype", (torch.float32, torch.bfloat16))
    def test_row_groups_load_before_row_loop(self, dtype):
        # The row group index and the group's weight row are the same on every
        # row of a program, so both go before the row loop, the weight without
        # the row mask (live: B is odd). A per-batch scale stays in the loop.
        B, G, F = 8191, 18, 128

        def f(x, w, s, dy):
            return _row_groups_norm_bwd(x * s, w, dy)

        x, w, dy = self.norm_inputs(B, G, F, dtype)
        s = torch.randn(B, 1, F, device=GPU_TYPE, dtype=dtype)
        tol = 1e-3 if dtype == torch.float32 else 5e-2
        (kernel,) = self.check_row_groups(f, (x, w, s, dy), 1, tol=tol)
        before, inside = kernel.split("for _ in tl.range(")
        (group,) = re.findall(
            rf"\b(x\d+) = tl\.broadcast_to\(\(xoffset % {G}\), \[XBLOCK, 1\]\)", before
        )
        ((w_index, w_mask),) = re.findall(
            r"tl\.load\(in_ptr\d+ \+ \((.*)\), (\w+)", before
        )
        self.assertRegex(w_index, rf"\b{group}\b")
        self.assertEqual(w_mask, "None")
        # x, s and dy
        loads = re.findall(r"tl\.load\(.*", inside)
        self.assertEqual(["xmask" in load for load in loads], [True] * 3)
        self.assertRegex(inside, rf"\bx\d+ = xindex // {G}\b")

    @parametrize("case", ("cat", "gather", "group_gather", "wide", "off"))
    def test_row_groups_load_in_row_loop(self, case):
        # A weight row built by cat (ops.masked loads) or gathered along the row
        # or the group dim (indirect loads) stays in the row loop; the row group
        # index still goes before it. With a tile over
        # MixOrderReduction.HOIST_MAX_TILE, or with
        # triton.mix_order_reduction_hoist_row_invariants off, nothing moves.
        B, G, F = (512, 8, 9000) if case == "wide" else (8192, 16, 128)
        x, w, dy = self.norm_inputs(B, G, F)
        w1, w2 = (torch.randn(G, F // 2, device=GPU_TYPE) for _ in range(2))
        perm = torch.randperm(F, device=GPU_TYPE)
        group_perm = torch.randperm(G, device=GPU_TYPE)

        def f(x, w, w1, w2, dy):
            if case == "gather":
                w = w[:, perm]
            elif case == "group_gather":
                w = w.index_select(0, group_perm)
            elif case == "cat":
                w = torch.cat([w1, w2], 1)
            return _row_groups_norm_bwd(x, w, dy)

        with (
            inductor_config.patch(
                "triton.mix_order_reduction_hoist_row_invariants", False
            )
            if case == "off"
            else contextlib.nullcontext()
        ):
            (kernel,) = self.check_row_groups(f, (x, w, w1, w2, dy), 1)
        self.assertIn(f"'mix_order_row_groups': {G}", kernel)
        before, inside = kernel.split("for _ in tl.range(")
        if case in ("wide", "off"):
            self.assertNotIn("tl.load(", before)
            self.assertRegex(inside, rf"\bx\d+ = \(xindex % {G}\)")
            return
        self.assertRegex(before, rf"\bx\d+ = tl\.broadcast_to\(\(xoffset % {G}\), ")
        # only a gather's index goes before the loop
        gather = case in ("gather", "group_gather")
        self.assertEqual(before.count("tl.load("), int(gather))
        if gather:
            self.assertRegex(inside, r"tl\.load\(in_ptr\d+ \+ \([^,]*\btmp\d+")

    @parametrize("case", ("rows_mod_6", "groups_div_6", "batch_dim"))
    def test_row_groups_load_periodic_rows(self, case):
        # A program steps over rows G = 18 apart, so a weight row indexed by
        # (row // d) % l is the same on all its rows only if d * l divides G: a
        # weight repeating every 6 rows, or one per block of 6 row groups, goes
        # before the row loop with the [G, F] weight; a per-B2 scale of a
        # [B1, B2, G, F] input, (row // 18) % 16, stays in the loop.
        B1, B2, G, F = 512, 16, 18, 128
        x, dy = (torch.randn(B1, B2, G, F, device=GPU_TYPE) for _ in range(2))
        w = torch.randn(G, F, device=GPU_TYPE)
        rows = {"rows_mod_6": 6, "groups_div_6": 3, "batch_dim": B2}
        s = torch.randn(rows[case], F, device=GPU_TYPE)

        def f(x, w, s, dy):
            if case == "batch_dim":
                scale = s[:, None, :]
            elif case == "rows_mod_6":
                scale = s.repeat(G // 6, 1)
            else:
                scale = s[:, None, :].expand(3, 6, F).reshape(G, F)
            t = dy * x
            ws = w * scale
            return dy * ws - x * (t * ws).sum(-1, keepdim=True), t.sum((0, 1))

        (kernel,) = self.check_row_groups(f, (x, w, s, dy), 1)
        self.assertIn(f"'mix_order_row_groups': {G}", kernel)
        before = kernel.split("for _ in tl.range(")[0]
        self.assertEqual(before.count("tl.load("), 1 if case == "batch_dim" else 2)

    def test_row_groups_load_short_row_loop(self):
        # The weight row and a shared [F] weight go before the row loop even if
        # the loop runs only once or twice per program, over 8 rows.
        def f(x, w, s, dy):
            return _row_groups_norm_bwd(x, w * s, dy)

        x, w, dy = self.norm_inputs(8192, 16, 128)
        s = torch.randn(128, device=GPU_TYPE)
        with inductor_config.patch("triton.mix_order_reduction_split_size", 8):
            (kernel,) = self.check_row_groups(f, (x, w, s, dy), 1)
        before = kernel.split("for _ in tl.range(")[0]
        self.assertEqual(before.count("tl.load("), 2)

    @parametrize("access", ("mutated", "inplace"))
    def test_row_groups_load_of_mutated_buffer(self, access):
        # No graph is known to load a row-invariant value from a buffer the
        # kernel mutates or updates in place, so mark each loaded buffer as one:
        # the weight row stays in the row loop.
        hoisted_indexing = TritonKernel._mix_order_hoisted_indexing

        def as_mutated(kernel, name, *args, **kwargs):
            if access == "mutated":
                marked = mock.patch.object(
                    kernel, "mutations", OrderedSet([*kernel.mutations, name])
                )
            else:
                marked = mock.patch.dict(kernel.args.inplace_buffers, {name: None})
            with marked:
                return hoisted_indexing(kernel, name, *args, **kwargs)

        with mock.patch.object(TritonKernel, "_mix_order_hoisted_indexing", as_mutated):
            (kernel,) = self.check_row_groups(
                _row_groups_norm_bwd, self.norm_inputs(8192, 16, 128), 1
            )
        before, inside = kernel.split("for _ in tl.range(")
        self.assertNotIn("tl.load(", before)
        self.assertEqual(inside.count("tl.load("), 3)

    @parametrize("xblock", (0, 1))
    def test_row_groups_load_tile_bound(self, xblock):
        # Rows of 4096 at split size 128: the default XBLOCK, 128 // 32 = 4, gives
        # a loop tile of 16384 elements, over MixOrderReduction.HOIST_MAX_TILE,
        # so only a fixed XBLOCK of 1 loads the weight row before the loop. A
        # kernel that does records the largest XBLOCK within the bound,
        # 8192 // 4096 = 2. (At split size 64, the default XBLOCK 2 loads it
        # there: test_row_groups_tuning_keeps_max_xblock.)
        choices = (
            V.set_choices_handler(
                _FixedMixOrderChoices({"XBLOCK": xblock, "NUM_STAGES": 1})
            )
            if xblock
            else contextlib.nullcontext()
        )
        with (
            inductor_config.patch("triton.mix_order_reduction_split_size", 128),
            choices,
        ):
            (kernel,) = self.check_row_groups(
                _row_groups_norm_bwd, self.norm_inputs(1024, 4, 4096), 1
            )
        before = kernel.split("for _ in tl.range(")[0]
        self.assertEqual(before.count("tl.load("), xblock)
        self.assertEqual("'mix_order_max_xblock': 2" in kernel, xblock == 1)

    def test_row_groups_configs_keep_max_xblock(self):
        # A kernel records mix_order_max_xblock only for rows over 512 elements
        # whose default XBLOCK is within it, as for rows of 4096 at split size 64
        # (XBLOCK 2). Its generated configs keep to it without reading it, with
        # max_autotune too: XBLOCK 8 and 16 are added only for rows of at most
        # 256 elements.
        heuristic = get_codegen_heuristic("reduction", GPU_TYPE)

        def xblocks(rnumel, rsplit_size, **meta):
            configs = heuristic.apply_rsplit_size(
                [Config({"XBLOCK": 1, "R0_BLOCK": rnumel}, num_warps=8)],
                size_hints={"x": 1 << 17, "r0_": rnumel},
                inductor_meta={
                    "RSPLIT_SIZE": rsplit_size,
                    "mix_order_row_groups": 4,
                    **meta,
                },
            )
            return sorted(c.kwargs["XBLOCK"] for c in configs)

        self.assertEqual(xblocks(128, 128), [4, 8, 16])
        self.assertEqual(xblocks(4096, 64), [2])
        self.assertEqual(xblocks(4096, 64, max_autotune=True), [2, 2])

    def test_row_groups_tuning_keeps_max_xblock(self):
        # Rows of 4096 at split size 64: the default XBLOCK, 2, gives a loop tile
        # of 8192 elements, within MixOrderReduction.HOIST_MAX_TILE, so the
        # kernel loads the weight row before its row loop and records XBLOCK 2
        # as its cap. Coordinate descent and autotune lookup tables keep to it:
        # XBLOCK 4 would exceed the bound.
        with inductor_config.patch("triton.mix_order_reduction_split_size", 64):
            (src,) = self.check_row_groups(
                _row_groups_norm_bwd, self.norm_inputs(1024, 4, 4096), 1
            )
        self.assertEqual(src.split("for _ in tl.range(")[0].count("tl.load("), 1)
        self.assertIn("'mix_order_max_xblock': 2", src)
        (kernel,) = (
            k
            for k in vars(PyCodeCache.load(src)).values()
            if isinstance(k, CachingAutotuner)
        )
        config = kernel.configs[0]
        self.assertEqual(config.kwargs["XBLOCK"], 2)
        neighbours = kernel.coordesc_tuner.get_neighbour_configs(config, "XBLOCK")
        self.assertEqual([c.kwargs["XBLOCK"] for c in neighbours], [1])
        fn_hash = generate_lookup_hash_from_source_code(
            str(kernel.size_hints), kernel.fn.src
        )
        for xblock in (2, 4):
            entry = {
                **config.kwargs,
                "XBLOCK": xblock,
                "num_warps": config.num_warps,
                "num_stages": config.num_stages,
            }
            with inductor_config.patch(autotune_lookup_table={fn_hash: entry}):
                found = lookup_autotune_config(
                    kernel.size_hints,
                    kernel.fn,
                    kernel.inductor_meta,
                    kernel.heuristic_type,
                )
            self.assertEqual(found is not None, xblock == 2)

    @parametrize(
        "shape, split",
        (
            # unsplit; as N == C, dbeta's column reduction can take dx too
            ((4096, 32, 128), 1),
            # 1024 outputs: few enough to split on any GPU with over 16 SMs
            ((8192, 16, 64), 16),
        ),
    )
    @torch._functorch.config.patch("force_non_lazy_backward_lowering", True)
    def test_row_groups_group_norm_bwd(self, shape, split):
        # bf16 GroupNorm's backward casts dx after viewing it as [N, C], so dx
        # matches the row side's (N * G, C // G) loops only once reindexed. The
        # row side must take dx, split or not, or dbeta's column reduction takes
        # it and stores it a column at a time. The backward lowers in this
        # thread, so the choices handler applies to it.
        N, G, Cg = shape
        C = G * Cg
        x, w, b, dy = (
            torch.randn(*size, device=GPU_TYPE, dtype=torch.bfloat16)
            for size in ((N, C), (C,), (C,), (N, C))
        )

        def group_norm(x, w, b):
            return F.group_norm(x, G, w, b)

        def grads(fn):
            args = [a.detach().requires_grad_() for a in (x, w, b)]
            fn(*args).backward(dy)
            return [a.grad for a in args]

        with (
            V.set_choices_handler(_SplitOuterReductionChoices(C, split)),
            self.returns("is_split_reduction", split > 1, self.outer_over(C)),
        ):
            act, kernels = run_and_get_mix_order_kernels(
                grads, torch.compile(group_norm)
            )
        # eager's bf16 gradients are as far from float64, so compare with them
        self.assertEqual(act, grads(group_norm), atol=2e-2, rtol=2e-2)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        (kernel,) = kernels
        self.assertIn(f"'mix_order_row_groups': {G}", kernel)
        # dx, stored a row of a group at a time
        self.assertRegex(kernel, r"tl\.store\(out_ptr\d+ \+ \(r0_")

    @parametrize("blocks", ("block_ptr", "tensor_descriptor"))
    def test_row_groups_rows_not_blocks(self, blocks):
        cfg, marker = {
            "block_ptr": ({"triton.use_block_ptr": True}, "tl.make_block_ptr"),
            "tensor_descriptor": (
                {"triton.use_tensor_descriptor": True, "assume_aligned_inputs": True},
                "'uses_tma': True",
            ),
        }[blocks]
        if blocks == "tensor_descriptor" and not _supports_tensor_descriptors(GPU_TYPE):
            self.skipTest("requires tensor descriptor support")
        args = self.norm_inputs(8192, 16, 128)
        with contextlib.ExitStack() as stack:
            stack.enter_context(inductor_config.patch(cfg))
            if blocks == "block_ptr":
                # only codegen needs block pointers; this kernel uses none
                stack.enter_context(
                    mock.patch(
                        "torch._inductor.codegen.triton_utils.has_triton_block_ptr",
                        return_value=True,
                    )
                )
            # the row reduction alone uses blocks
            dx = torch.compile(lambda *args: _row_groups_norm_bwd(*args)[0])
            self.assertIn(marker, "\n".join(utils.get_code(dx, *args)))
            torch._dynamo.reset()
            metrics.reset()
            (kernel,) = self.check_row_groups(_row_groups_norm_bwd, args, 1)
        # the mix-order kernel's rows are G apart, so it does not
        self.assertNotIn(marker, kernel)

    def test_row_groups_norm_bwd_viewed_input(self):
        # x is bf16 [B, G // 2, 2, F], viewed as [B, G, F]; both sides still
        # read it at the same elements
        _, w, dy = self.norm_inputs(8192, 48, 128)
        x = torch.randn(8192, 24, 2, 128, device=GPU_TYPE, dtype=torch.bfloat16)

        def f(x, w, dy):
            return _row_groups_norm_bwd(x.float().view(dy.shape), w, dy)

        self.check_row_groups(f, (x, w, dy), 1)

    @parametrize("layout", ("cat", "transposed", "several"))
    def test_row_groups_outer_output_layouts(self, layout):
        # The finish writes the outer outputs through their layouts: dw at an
        # offset in a cat with db, dw as [F, G], or several outer reductions
        # with different layouts.
        def f(x, w, dy):
            t = dy * x
            row = (t * w).sum(-1)
            if layout == "cat":
                return row, torch.cat([dy.sum(0), t.sum(0)])
            if layout == "transposed":
                return row, t.transpose(1, 2).sum(0)
            return row, t.sum(0), dy.sum(0).t().contiguous(), (x * x).sum(0)

        (kernel,) = self.check_row_groups(f, self.norm_inputs(8192, 16, 128), 1)
        self.assertIn("'mix_order_row_groups': 16", kernel)

    def test_row_groups_two_batch_dims(self):
        # the outer reduction runs over two batch dims, [B1, B2, G, F] rows
        x, dy = (torch.randn(64, 128, 16, 128, device=GPU_TYPE) for _ in range(2))
        w = torch.randn(16, 128, device=GPU_TYPE)

        def f(x, w, dy):
            t = dy * x
            return (t * w).sum(-1), t.sum((0, 1))

        (kernel,) = self.check_row_groups(f, (x, w, dy), 1)
        self.assertIn("'mix_order_row_groups': 16", kernel)

    @inductor_config.patch(split_reductions=False)
    def test_row_groups_nested_reduction_stays_out_of_pair(self):
        # As test_nested_reduction_does_not_join_mix_order, over 16 row groups:
        # the amax over each row's 16-element runs is a nested reduction that
        # mix-order codegen cannot emit, so it stays out of the pair, with the
        # right values. sub_node_can_fuse rejects it, but so does ordinary
        # fusion, so this checks the outcome rather than that reject.
        def f(x, w):
            y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w
            return y.unflatten(-1, (8, 16)).abs().amax(-1), x.sum(0)

        x = torch.randn(8192, 16, 128, device=GPU_TYPE)
        w = torch.randn(16, 128, device=GPU_TYPE)
        (kernel,) = self.check_row_groups(f, (x, w), 1)
        self.assertEqual(metrics.generated_kernel_count, 2)
        self.assertNotIn("triton_helpers.max2", kernel)

    def test_row_groups_wide_rows(self):
        self.check_row_groups(_row_groups_norm_bwd, self.norm_inputs(128, 32, 2560), 1)

    @parametrize("non_strict", (False, True))
    def test_row_groups_dynamic_batch(self, non_strict):
        def inputs(B):
            args = self.norm_inputs(B, 16, 128)
            torch._dynamo.mark_dynamic(args[0], 0)
            torch._dynamo.mark_dynamic(args[2], 0)
            return args

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(_row_groups_norm_bwd, backend=counter)
        with inductor_config.patch(
            "triton.mix_order_reduction_non_strict_mode", non_strict
        ):
            (kernel,) = self.check_row_groups(
                _row_groups_norm_bwd, inputs(8192), 1, compiled=compiled
            )
            # B is not known to be a multiple of any autotuned XBLOCK
            self.assertIn("xmask = xindex < xnumel", kernel)
            # the weight row is still loaded once, before the row loop
            before = kernel.split("for _ in tl.range(")[0]
            self.assertEqual(before.count("tl.load("), 1)
            if non_strict:
                # non-strict mode skips the size checks, which guard on the
                # batch, so another batch reuses the kernel
                args = inputs(100)
                out = pytree.tree_map(lambda a: a.double(), compiled(*args))
                ref = _row_groups_norm_bwd(*(a.double() for a in args))
                self.assertEqual(out, ref, atol=1e-3, rtol=1e-3)
                self.assertEqual(counter.frame_count, 1)

    def test_row_groups_cancelled_split_keeps_split_body(self):
        # The fusion checks read the outer reduction's body with its split
        # cancelled, which must not leave that body cached on the node.
        cancelled_split_body = SchedulerNode.cancelled_split_body
        calls = []

        def spy(snode):
            split_sizes = snode.node.get_default_sizes_body()[0]
            body = cancelled_split_body(snode)
            self.assertNotEqual(body.sizes, split_sizes)
            self.assertEqual(snode.node.get_default_sizes_body()[0], split_sizes)
            calls.append(snode)
            return body

        with mock.patch.object(SchedulerNode, "cancelled_split_body", spy):
            self.check_row_groups(
                _row_groups_norm_bwd, self.norm_inputs(8192, 16, 128), 1
            )
        self.assertTrue(calls)

    @parametrize(
        "check, mutation",
        (
            ("reads_as_row_groups", None),
            # dy's rename for a mutation later in the graph, or before the pair
            # in a custom op, must not hide the shifted load
            ("reads_as_row_groups", "later"),
            ("reads_as_row_groups", "custom_op_before"),
            ("tiles_as_row_groups", None),
        ),
    )
    def test_row_groups_rejected_pair_adds_no_guards(self, check, mutation):
        # The row-group checks reject the pair before the size checks, which
        # guard on the dynamic batch, so another batch does not recompile.
        if check == "reads_as_row_groups":
            # the outer reduction would load dy at the previous group's elements,
            # so the kernel would load dy twice
            def f(x, dy):
                if mutation == "custom_op_before":
                    _double_(dy)
                out = (x * dy).sum(-1), (x * dy.roll(1, 1)).sum(0)
                if mutation == "later":
                    dy.mul_(2)
                return out

            def inputs(B):
                return [torch.randn(B, 16, 128, device=GPU_TYPE) for _ in range(2)]

        else:
            # x is read in row order, but the outer reduction's [64, 48] loops,
            # which v keeps apart, do not tile as 48 groups of 64 columns
            def f(x, v):
                return x.sum(-1), (x.view(x.shape[0], 64, 48) * v).sum(0)

            def inputs(B):
                v = torch.randn(48, device=GPU_TYPE)
                return [torch.randn(B, 48, 64, device=GPU_TYPE), v]

        def dynamic_inputs(B):
            args = inputs(B)
            for arg in args:
                if arg.dim() == 3:
                    torch._dynamo.mark_dynamic(arg, 0)
            return args

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(f, backend=counter)
        with self.rejected_by(check):
            self.check_row_groups(f, dynamic_inputs(8192), 0, compiled=compiled)
            compiled(*dynamic_inputs(64))
        self.assertEqual(counter.frame_count, 1)

    def test_row_groups_rejected_side_keeps_loops(self):
        # Checking a side of a formed pair can reorder or reindex the loops of a
        # node that tries to join and still reject it. Make the row side's check
        # reorder dx's loops and reject dx: the outer side's check must see dx's
        # loops as they were.
        sub_node_can_fuse = FusedMixOrderReductions.sub_node_can_fuse
        sizes = []

        def spy(pair, side, other, opposite):
            if not other.is_reduction():
                sizes.append(other.get_ranges())
                if side is pair.node1:
                    other.apply_new_loop_order([2, 1, 0])
                    return False
            return sub_node_can_fuse(pair, side, other, opposite)

        with mock.patch.object(FusedMixOrderReductions, "sub_node_can_fuse", spy):
            self.check_row_groups(
                _row_groups_norm_bwd, self.norm_inputs(8192, 16, 128), 1
            )
        # the sizes that the row and the outer side saw, in turn
        self.assertTrue(sizes)
        self.assertEqual(sizes, [([8192, 16, 128], [])] * len(sizes))

    @parametrize("check", ("reads_as_row_groups", "tiles_as_row_groups"))
    @inductor_config.patch(split_reductions=False)
    def test_row_groups_rejected_joiner(self, check):
        # c tries to join the formed pair of a and b: m is uint8, so fusing c
        # with b scores m's bytes, no more than the pair (a's elements), which
        # comes first in graph order. The joiner takes the pair's checks, so c
        # stays a separate kernel.
        B, G, Fc = 8192, 48, 64
        m = torch.randint(0, 2, (B, G, Fc), device=GPU_TYPE, dtype=torch.uint8)
        randn = functools.partial(torch.randn, device=GPU_TYPE)
        if check == "reads_as_row_groups":
            # c would load dy at the previous group's elements, so dy twice; s
            # keeps b's loops over groups and columns apart, as the roll does c's
            def f(m, dy, s):
                a = (m * dy).sum(-1)
                b = (m * dy * s[:, None]).sum(0)
                c = (m * dy.roll(1, 1)).sum(0)
                return a, b, c

            args, patches = (m, randn(B, G, Fc), randn(G)), {}
        else:
            # without loop ordering, c's read of m normalizes to b's, but c's
            # [64, 48] loops do not tile as 48 groups of 64 columns
            def f(m, w, v):
                a = (m * w).sum(-1)
                b = (m * 2.0).sum(0)
                c = (m.view(B, Fc, G) * v).sum(0)
                return a, b, c

            args = (m, randn(G, Fc), randn(G))
            patches = {"loop_ordering_after_fusion": False}
        with inductor_config.patch(patches):
            (kernel,) = self.check_row_groups(f, args, 1)
        self.assertEqual(kernel.count("tl.store(ws_ptr"), 1)

    def test_row_groups_input_overwritten(self):
        # Writing dx into dy gives the split first stage of t.sum(0) a weak
        # user besides its second stage.
        def f(x, w, dy):
            dx, dw = _row_groups_norm_bwd(x, w, dy)
            dy.copy_(dx)
            return dx, dw

        # 1024 outputs: few enough to split on any GPU with over 16 SMs
        args = self.norm_inputs(8192, 16, 64)
        ref_args = [a.double() for a in args]
        f(*ref_args)
        with (
            V.set_choices_handler(_SplitOuterReductionChoices(16 * 64, 16)),
            self.returns("is_split_reduction", True, self.outer_over(16 * 64)),
        ):
            self.check_row_groups(f, args, 1)
        self.assertEqual(args, ref_args, atol=1e-3, rtol=1e-3, exact_dtype=False)

    @inductor_config.patch("triton.mix_order_reduction_autotune_split_size", True)
    def test_row_groups_autotuned_split_size(self):
        # every benchmarked split size runs over the 16 row groups
        benchmarked = []
        generate = TritonScheduling._generate_kernel_code_for_mix_order_reduction

        def spy(scheduling, kernel, for_benchmark):
            ws_name, src_code = generate(scheduling, kernel, for_benchmark)
            if for_benchmark:
                benchmarked.append((kernel.mix_order_row_groups, src_code))
            return ws_name, src_code

        with mock.patch.object(
            TritonScheduling, "_generate_kernel_code_for_mix_order_reduction", spy
        ):
            self.check_row_groups(
                _row_groups_norm_bwd, self.norm_inputs(8192, 16, 128), 1
            )
        self.assertTrue(benchmarked)
        for row_groups, src_code in benchmarked:
            self.assertEqual(row_groups, 16)
            # the harness finishes the partials over 16 * 128 outputs
            self.assertRegex(src_code, r"\.view\(\d+, 2048\)\.sum\(dim=0\)")

    def test_row_groups_split_size(self):
        # at most 128 splits per row group where the 128-row cap allows;
        # without row groups, about 8 programs per SM
        split_size = TritonScheduling._mix_order_split_size
        self.assertEqual(split_size(8192 * 8, 148, 1), 32)
        self.assertEqual(split_size(8192 * 8, 148, 8), 64)
        self.assertEqual(split_size(8192 * 144, 148, 144), 128)
        self.assertEqual(split_size(32768 * 8, 148, 8), 128)

    @parametrize(
        "B, xblock, dynamic, masked",
        (
            # XBLOCK divides B, so every step of a split is in bounds
            (8196, 4, False, False),
            # it does not, so the last step of a split needs the x mask
            (8208, 32, False, True),
            # B is not known to be a multiple of XBLOCK
            (8196, 4, True, True),
        ),
    )
    @inductor_config.patch("triton.mix_order_reduction_split_size", 64)
    def test_row_groups_fixed_config(self, B, xblock, dynamic, masked):
        # TRITON_MAX_MIX_ORDER_XBLOCK would give the other mask in the first two
        args = self.norm_inputs(B, 16, 128)
        if dynamic:
            torch._dynamo.mark_dynamic(args[0], 0)
            torch._dynamo.mark_dynamic(args[2], 0)
        with V.set_choices_handler(
            _FixedMixOrderChoices({"XBLOCK": xblock, "NUM_STAGES": 1})
        ):
            (kernel,) = self.check_row_groups(_row_groups_norm_bwd, args, 1)
        self.assertEqual("xmask = xindex < xnumel" in kernel, masked)

    @inductor_config.patch(split_reductions=False)
    def test_row_groups_outer_reduction_reads_outer_reduction(self):
        # The column variance reads the column mean, so the two cannot share
        # the outer side: the kernel would load the mean before the wrapper
        # finishes it. They fuse with each other first, so the outer side that
        # the check rejects holds both.
        def f(x):
            m = x.sum(0)
            return x.sum(-1), m, (x - m / x.shape[0]).pow(2).sum(0)

        def both_column_sums(*nodes):
            return sum(s.is_reduction() for n in nodes for s in n.get_nodes()) == 2

        x = torch.randn(4096, 16, 128, device=GPU_TYPE)
        with self.returns("has_dependent_outer_reduction", True, both_column_sums):
            self.check_row_groups(f, (x,), 0)

    def test_row_groups_group_major_rows_not_fused(self):
        # Rows b * G + g of x and dy are at g * B + b in memory, so the outer
        # reduction would load them at other elements than the row reduction.
        x, w, dy = self.norm_inputs(8192, 16, 128)
        x, dy = (a.view(16, 8192, 128).transpose(0, 1) for a in (x, dy))
        self.check_loads_twice(_row_groups_norm_bwd, (x, w, dy))

    @parametrize("mutate", (False, True))
    def test_row_groups_rolled_input_not_fused(self, mutate):
        # The outer reduction loads dy at the previous group's elements, here also
        # with dy written in place after the pair.
        def f(x, dy):
            out = (x * dy).sum(-1), (x * dy.roll(1, 1)).sum(0)
            if mutate:
                dy.mul_(2)
            return out

        x, dy = (torch.randn(8192, 16, 128, device=GPU_TYPE) for _ in range(2))
        expected_dy = dy * 4 if mutate else dy.clone()
        self.check_loads_twice(f, (x, dy))
        # each of the two compiled calls doubled dy
        self.assertEqual(dy, expected_dy)

    def test_row_groups_split_outer_reduction_over_two_dims_not_fused(self):
        # Cancelling the split orders the two reduction loops by the strides of
        # z1 and z2, so the outer reduction would read dy in another order than
        # the row reduction.
        def f(x, dy, z1, z2):
            return (dy * x).sum(-1), (dy * z1 * z2).sum((0, 1))

        x, dy = (torch.randn(64, 128, 16, 128, device=GPU_TYPE) for _ in range(2))
        z1, z2 = (
            torch.randn(128, 64, 16, 128, device=GPU_TYPE).transpose(0, 1)
            for _ in range(2)
        )
        self.check_loads_twice(f, (x, dy, z1, z2))

    @parametrize("second", ("contiguous", "transposed", "transposed_two_rows"))
    def test_same_order_reductions_not_row_groups(self, second):
        # On [131072, 128], a second reduction along rows also has the sizes of
        # an outer reduction over 1024 row groups of the first's rows, but it
        # reads x along rows, not as row groups. z.t() makes it non-contiguous,
        # and a view can sum two rows per output.
        rows = 2 if second == "transposed_two_rows" else 1

        def f(x, y, z):
            if second == "contiguous":
                return (x * y).sum(-1), (x * z).sum(-1)
            return (x * y).sum(-1), (x * z.t()).view(-1, 128 * rows).sum(-1)

        x, y = (torch.randn(131072, 128, device=GPU_TYPE) for _ in range(2))
        z_shape = (131072, 128) if second == "contiguous" else (128, 131072)
        z = torch.randn(z_shape, device=GPU_TYPE)
        self.check_loads_twice(f, (x, y, z))

    @parametrize(
        "shape, dtype, fused",
        (
            # 1024 outer outputs; 16-bit rows of 64 elements, 32-bit ones of 32
            ((8192, 8, 128), torch.float, True),
            ((8192, 16, 64), torch.bfloat16, True),
            ((8192, 16, 64), torch.float16, True),
            ((8192, 32, 32), torch.float, True),
            # 512: too few, also for 32-bit rows of 32
            ((16384, 8, 64), torch.float, False),
            ((16384, 16, 32), torch.float, False),
            # narrower rows
            ((8192, 32, 32), torch.bfloat16, False),
            ((8192, 64, 16), torch.float, False),
        ),
    )
    def test_row_groups_size_thresholds(self, shape, dtype, fused):
        # Pairs at row_groups_profitable's minimums fuse; below one of them,
        # they fuse only with that minimum lowered.
        args = self.norm_inputs(*shape, dtype=dtype)
        tol = 1e-3 if dtype == torch.float else 1e-2
        self.check_row_groups(_row_groups_norm_bwd, args, int(fused), tol=tol)
        if not fused:
            torch._dynamo.reset()
            metrics.reset()
            _, G, Fc = shape
            if G * Fc < MixOrderReduction.ROW_GROUPS_MIN_OUTPUTS:
                lowered = {"ROW_GROUPS_MIN_OUTPUTS": 1}
            else:
                lowered = {"ROW_GROUPS_MIN_COLS": 1, "ROW_GROUPS_MIN_COLS_32BIT": 1}
            with mock.patch.multiple(MixOrderReduction, **lowered):
                self.check_row_groups(_row_groups_norm_bwd, args, 1, tol=tol)

    @parametrize("full_first", (True, False))
    @inductor_config.patch("split_reductions", False)
    def test_row_groups_loop_free_epilogue(self, full_first):
        # The epilogue of the unsplit full reduction has no loops. Checking the
        # pair for row groups treats its load of s as a broadcast, with the full
        # reduction as either node of the pair.
        def f(x, s):
            full, outer = x.sum() * s, x.sum(0)
            return (full, outer) if full_first else (outer, full)

        x = torch.randn(64, 128, device=GPU_TYPE)
        s = torch.tensor(2.0, device=GPU_TYPE)
        self.check_row_groups(f, (x, s), 0)

    @inductor_config.patch("split_reductions", False)
    def test_row_groups_norm_bwd_with_loop_free_loss(self):
        # A scalar loss over the inputs of a row-group pair, as in a training
        # step, leaves the pair fused.
        def f(x, w, dy, s):
            return (*_row_groups_norm_bwd(x, w, dy), (dy * x).sum() * s)

        x, w, dy = self.norm_inputs(8192, 16, 128)
        s = torch.tensor(2.0, device=GPU_TYPE)
        self.check_row_groups(f, (x, w, dy, s), 1)

    @inductor_config.patch("triton.mix_order_reduction_row_groups", False)
    def test_row_groups_disabled(self):
        self.check_row_groups(_row_groups_norm_bwd, self.norm_inputs(8192, 16, 128), 0)


@inductor_config.patch(_ROW_GROUPS_CONFIG)
class MixOrderReductionRowGroupsGateTest(TestBase):
    """MixOrderReduction.row_groups_enabled keeps row groups to NVIDIA GPUs."""

    def test_row_groups_nvidia_only(self):
        enabled = MixOrderReduction.row_groups_enabled
        with mock.patch.object(torch.version, "hip", None):
            self.assertTrue(enabled(torch.device("cuda")))
            self.assertFalse(enabled(torch.device("xpu")))
            with inductor_config.patch("triton.mix_order_reduction_row_groups", False):
                self.assertFalse(enabled(torch.device("cuda")))
        with mock.patch.object(torch.version, "hip", "7.0"):
            self.assertFalse(enabled(torch.device("cuda")))

    def test_row_groups_fuse_only_where_enabled(self):
        # MixOrderReduction.can_fuse asks the gate for this device
        enabled = MixOrderReduction.row_groups_enabled
        x, dy = (torch.randn(8192, 16, 128, device=GPU_TYPE) for _ in range(2))
        w = torch.randn(16, 128, device=GPU_TYPE)
        with mock.patch.object(
            MixOrderReduction, "row_groups_enabled", wraps=enabled
        ) as gate:
            self.check_numeric(_row_groups_norm_bwd, (x, w, dy))
        gate.assert_called_with(torch.device(GPU_TYPE))
        self.assertEqual(
            metrics.codegen_mix_order_reduction, int(enabled(torch.device(GPU_TYPE)))
        )


def _run_scaled_sums(x, scale, x_view=(8, 128), scale_view=(8, 1)):
    y = x.float().view(-1, *x_view) * scale.float().view(-1, *scale_view)
    y = y.view(x.shape)
    return y.sum(1), y.sum(0)


@unittest.skipIf(
    GPU_TYPE != "cuda" or torch.version.hip is not None or not SM80OrLater,
    "reduction run loads require NVIDIA Ampere or newer",
)
@inductor_config.patch(
    {
        "triton.cooperative_reductions": False,
        "triton.force_cooperative_reductions": False,
        "triton.mix_order_reduction": True,
        "force_disable_caches": True,
    }
)
@instantiate_parametrized_tests
class ReductionRunLoadTest(TestBase):
    def inputs(self, width, scale_shape, dtype=torch.float32, *, rows=32769):
        # Odd row counts exercise the row mask. Small integers give exact sums.
        x = torch.randint(-4, 5, (rows, width), device=GPU_TYPE, dtype=dtype)
        scale = torch.randint(-4, 5, scale_shape, device=GPU_TYPE, dtype=dtype)
        return x, scale

    def compile(self, f, args, mix_order_kernels=1, *, exact=False):
        out, (code,) = utils.run_and_get_code(torch.compile(f), *args)
        if exact:
            self.assertEqual(out, f(*args), atol=0, rtol=0)
        else:
            ref = f(*pytree.tree_map(lambda arg: arg.double(), args))
            self.assertEqual(out, ref, atol=1e-3, rtol=1e-3, exact_dtype=False)
        self.assertEqual(metrics.codegen_mix_order_reduction, mix_order_kernels)
        return code

    def assert_run_load(self, code, runs, run, block="XBLOCK", index_dtype=""):
        arange = rf"(tmp\d+) = tl\.arange\(0, {runs}\)\[None, :\]"
        arange += rf"{re.escape(index_dtype)}\n"
        kernels = [k for k in code.split("@triton.jit") if re.search(arange, k)]
        self.assertEqual(len(kernels), 1, f"expected one kernel with {arange}")
        kernel = kernels[0]
        (run_index,) = re.findall(arange, kernel)
        # The scale is loaded once at the run index and then expanded.
        ((value, ptr, index),) = re.findall(
            rf"(tmp\d+) = tl\.load\((in_ptr\d+) \+ \((.*\b{run_index}\b.*?)\), ",
            kernel,
        )
        self.assertNotIn("r0_", index)
        self.assertEqual(kernel.count(f"tl.load({ptr} "), 1)
        self.assertIn(
            f"tl.reshape(tl.broadcast_to({value}[:, :, None], [{block}, {runs}, {run}]), "
            f"[{block}, R0_BLOCK])",
            kernel,
        )

    def assert_gather(self, code, run):
        self.assertRegex(
            code, rf"tl\.load\(in_ptr\d+ \+ \([^\n]*\br0_\w*\s*//\s*{run}\b"
        )

    @parametrize(
        "x_view,scale_view",
        (
            ((2, 4, 128), (1, 4, 1)),  # (r0 // 128) % 4
            ((2, 2, 2, 128), (2, 1, 2, 1)),  # r0 // 512 and (r0 // 128) % 2
        ),
    )
    def test_index_forms(self, x_view, scale_view):
        f = functools.partial(_run_scaled_sums, x_view=x_view, scale_view=scale_view)
        code = self.compile(f, self.inputs(1024, (32769, 4)), exact=True)
        self.assert_run_load(code, runs=8, run=128)

    @parametrize("mode", ("one_stage", "max_autotune"))
    def test_pipeline_configs(self, mode):
        options = {
            "one_stage": {"triton.mix_order_reduction_allow_multi_stages": False},
            "max_autotune": {"max_autotune": True},
        }[mode]
        with inductor_config.patch(options):
            args = self.inputs(1024, (32769, 8))
            code = self.compile(_run_scaled_sums, args, exact=True)
        self.assert_run_load(code, runs=8, run=128)

    @parametrize("loop_ordering_after_fusion", (False, True))
    def test_bf16(self, loop_ordering_after_fusion):
        f = functools.partial(_run_scaled_sums, x_view=(8, 64))
        args = self.inputs(512, (32769, 8), torch.bfloat16)
        with inductor_config.patch(
            "loop_ordering_after_fusion", loop_ordering_after_fusion
        ):
            code = self.compile(f, args, exact=True)
        self.assert_run_load(code, runs=8, run=64)
        self.assertRegex(
            code, r"tl\.load\(in_ptr\d+ \+ \(tmp\d+ \+ 8\*x0\).*\.to\(tl\.float32\)\n"
        )

    @parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
    def test_scale_without_row_term(self, dtype):
        code = self.compile(
            _run_scaled_sums, self.inputs(1024, (8,), dtype), exact=True
        )
        if dtype == torch.float32:
            self.assert_run_load(code, runs=8, run=128, block="1")
        else:
            self.assert_gather(code, run=128)

    @parametrize("group_size", (4, 8))
    def test_bf16_run_size_with_row_term(self, group_size):
        width = 2048
        groups = width // group_size
        f = functools.partial(
            _run_scaled_sums, x_view=(groups, group_size), scale_view=(groups, 1)
        )
        args = self.inputs(width, (16384, groups), torch.bfloat16, rows=16384)
        code = self.compile(f, args, exact=True)
        if group_size < 8:
            self.assert_gather(code, run=group_size)
        else:
            self.assert_run_load(code, runs=groups, run=group_size)

    def check_narrow_run_size(self, dtype, group_size):
        # Values expanded in a type narrower than 32 bits need runs of 16.
        groups = 1024 // group_size
        f = functools.partial(
            _run_scaled_sums, x_view=(groups, group_size), scale_view=(groups, 1)
        )
        x, scale = self.inputs(1024, (32769, groups))
        code = self.compile(f, (x, scale.to(dtype)), exact=True)
        if group_size < 16:
            self.assert_gather(code, run=group_size)
        else:
            self.assert_run_load(code, runs=groups, run=group_size)

    @parametrize("dtype", (torch.int8, torch.bool, torch.int16))
    @parametrize("group_size", (8, 16))
    def test_narrow_integer_run_size(self, dtype, group_size):
        # Runs of 8 narrow integer or bool values were slower than the gather.
        self.check_narrow_run_size(dtype, group_size)

    @parametrize("dtype", (torch.float16, torch.bfloat16))
    @parametrize("group_size", (8, 16))
    @inductor_config.patch("triton.codegen_upcast_to_fp32", False)
    def test_16bit_float_run_size_without_upcast(self, dtype, group_size):
        # Without the FP32 upcast, 16-bit floats are expanded in 16 bits.
        self.check_narrow_run_size(dtype, group_size)

    @inductor_config.patch("triton.mix_order_reduction_run_loads", False)
    def test_disabled_keeps_gather(self):
        code = self.compile(_run_scaled_sums, self.inputs(1024, (32769, 8)), exact=True)
        self.assert_gather(code, run=128)

    def test_int64_index(self):
        with mock.patch.object(
            SIMDKernelFeatures, "select_index_dtype", lambda self: torch.int64
        ):
            args = self.inputs(1024, (32769, 8))
            code = self.compile(_run_scaled_sums, args, exact=True)
        self.assert_run_load(code, runs=8, run=128, index_dtype=".to(tl.int64)")

    @parametrize("scale_shape", ("row", "group", "shared"))
    @inductor_config.patch("triton.mix_order_reduction_row_groups", True)
    def test_row_groups(self, scale_shape):
        # A row-group norm backward over [B, G, F] whose x is scaled per run of
        # 32. A per-row scale is loaded in the row loop; a per-group or shared one
        # is loaded and expanded once before it, like the weight row.
        def f(x, w, dy, scale):
            B, G, F = x.shape
            xs = (x.view(B, G, F // 32, 32) * scale[..., None]).view(B, G, F)
            return _row_groups_norm_bwd(xs, w, dy)

        B, G, F = 8191, 16, 128
        x, dy = (torch.randn(B, G, F, device=GPU_TYPE) for _ in range(2))
        w = torch.randn(G, F, device=GPU_TYPE)
        shape = {"row": (B, G, F // 32), "group": (G, F // 32), "shared": (F // 32,)}
        scale = torch.randn(shape[scale_shape], device=GPU_TYPE)
        code = self.compile(f, (x, w, dy, scale))
        self.assertIn(f"'mix_order_row_groups': {G}", code)
        block = "1" if scale_shape == "shared" else "XBLOCK"
        self.assert_run_load(code, runs=4, run=32, block=block)
        (kernel,) = (k for k in code.split("@triton.jit") if "for _ in tl.range(" in k)
        before, inside = kernel.split("for _ in tl.range(")
        hoisted = scale_shape != "row"
        self.assertEqual("tl.reshape(tl.broadcast_to(" in before, hoisted)
        # w, and a per-group or shared scale, before the loop; x, dy and a per-row
        # scale in it
        self.assertEqual(before.count("tl.load("), 1 + hoisted)
        self.assertEqual(inside.count("tl.load("), 3 - hoisted)

    def test_masked_row_keeps_gather(self):
        # 768 = 6 * 128 columns in a 1024 block need the reduction mask
        f = functools.partial(_run_scaled_sums, x_view=(6, 128), scale_view=(6, 1))
        code = self.compile(f, self.inputs(768, (32769, 6)), exact=True)
        self.assert_gather(code, run=128)

    def test_mismatched_run_shape_keeps_gather(self):
        # When expand() cannot produce the gather's shape, load() keeps the
        # gather and no run index is emitted.
        run_index = TritonKernel._reduction_run_index

        def mismatched(self, indexing, **kwargs):
            shape = ("1", *indexing.block_shape())
            return run_index(
                self, dataclasses.replace(indexing, expand_shape=shape), **kwargs
            )

        with mock.patch.object(TritonKernel, "_reduction_run_index", mismatched):
            args = self.inputs(1024, (32769, 8))
            code = self.compile(_run_scaled_sums, args, exact=True)
        self.assert_gather(code, run=128)
        self.assertNotIn("tl.arange(0, 8)", code)

    def test_masked_scale_keeps_gather(self):
        # Padding and slicing the scale masks its load.
        def f(x, scale):
            return _run_scaled_sums(x, torch.nn.functional.pad(scale, (0, 1))[:, :8])

        code = self.compile(f, self.inputs(1024, (32769, 8)), exact=True)
        self.assert_gather(code, run=128)

    def test_indirect_scale_keeps_gather(self):
        # The scale's address depends on a loaded index.
        def f(x, scale, index):
            scale = scale.view(-1, 8, 128).gather(2, index.view(-1, 8, 128))
            return _run_scaled_sums(x, scale, scale_view=(8, 128))

        x, scale = self.inputs(1024, (32769, 1024))
        index = torch.randint(0, 128, (32769, 1024), device=GPU_TYPE)
        code = self.compile(f, (x, scale, index), exact=True)
        self.assert_gather(code, run=128)

    @parametrize("width", (8192, 16384))
    def test_row_width_limit(self, width):
        groups = width // 128
        f = functools.partial(
            _run_scaled_sums, x_view=(groups, 128), scale_view=(groups, 1)
        )
        code = self.compile(
            f, self.inputs(width, (4097, groups), rows=4097), exact=True
        )
        if width <= 8192:
            self.assert_run_load(code, runs=groups, run=128)
        else:
            self.assert_gather(code, run=128)

    def test_plain_persistent_keeps_gather(self):
        def f(x, scale):
            return _run_scaled_sums(x, scale, (8, 8), (8, 1))[0]

        args = self.inputs(64, (32769, 8))
        code = self.compile(f, args, mix_order_kernels=0, exact=True)
        self.assertIn("@triton_heuristics.persistent_reduction(", code)
        self.assert_gather(code, run=8)


class OverFusionTest(TestBase):
    """
    Regression test for mix-order reduction over-fusion in transformer backward
    passes. When can_fuse_with absorbs too many pointwise nodes into a
    mixed-order kernel, the resulting kernel has excessive buffer reads (loads)
    per RSPLIT loop iteration, causing register spills and performance
    regression. See #179423.
    """

    @inductor_config.patch(
        {
            "triton.mix_order_reduction": True,
            "triton.mix_order_reduction_max_reads": 10,
            # These assertions inspect scheduler/codegen metrics populated only
            # during fresh compilation; a warm FX graph cache bypasses that path.
            "force_disable_caches": True,
        }
    )
    def test_max_reads_limits_fusion(self):
        """
        Verify that max_reads limits over-fusion in a transformer backward
        pass without disabling mix-order reduction entirely.

        Uses the exact model pattern from #179423: GQA attention with QK-norm
        and squared leaky-relu MLP. The QK-norm creates extra intermediate
        buffers in the backward pass that push read counts above the threshold.
        """
        if not HAS_GPU:
            self.skipTest("requires GPU")

        num_heads = 8
        num_kv_heads = 4
        dim = 512
        head_dim = dim // num_heads

        class Attention(nn.Module):
            def __init__(self):
                super().__init__()
                self.c_q = nn.Linear(dim, dim, bias=False)
                self.c_k = nn.Linear(dim, num_kv_heads * head_dim, bias=False)
                self.c_v = nn.Linear(dim, num_kv_heads * head_dim, bias=False)
                self.proj = nn.Linear(dim, dim, bias=False)

            def forward(self, x):
                B, T, D = x.shape
                q = self.c_q(x).reshape(B, T, num_heads, head_dim)
                k = self.c_k(x).reshape(B, T, num_kv_heads, head_dim)
                v = self.c_v(x).reshape(B, T, num_kv_heads, head_dim)
                q = F.rms_norm(q, (q.size(-1),))
                k = F.rms_norm(k, (k.size(-1),))
                q = q.transpose(1, 2)
                k = k.transpose(1, 2).repeat_interleave(
                    num_heads // num_kv_heads, dim=1
                )
                v = v.transpose(1, 2).repeat_interleave(
                    num_heads // num_kv_heads, dim=1
                )
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                return self.proj(y.transpose(1, 2).reshape(B, T, D))

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn_norm = nn.RMSNorm(dim)
                self.mlp_norm = nn.RMSNorm(dim)
                self.attn = Attention()
                self.fc1 = nn.Linear(dim, dim * 4, bias=False)
                self.fc2 = nn.Linear(dim * 4, dim, bias=False)

            def forward(self, x):
                x = x + self.attn(self.attn_norm(x))
                h = self.mlp_norm(x)
                x = x + self.fc2(F.leaky_relu(self.fc1(h), negative_slope=0.5).square())
                return x

        model = nn.Sequential(*[Block() for _ in range(3)]).to(GPU_TYPE).bfloat16()

        x = torch.randn(
            8, 2048, dim, device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True
        )
        dy = torch.randn_like(x)

        out_ref = model(x)
        out_ref.backward(dy)
        grad_ref = x.grad.clone()
        x.grad = None

        compiled = torch.compile(model, dynamic=False, fullgraph=True)
        out_act = compiled(x)
        out_act.backward(dy)
        grad_act = x.grad.clone()

        self.assertTrue(same(grad_ref, grad_act, tol=5e-2))

        # max_reads should limit over-fusion, not disable mix_order entirely
        self.assertGreater(metrics.codegen_mix_order_reduction, 0)
        self.assertGreater(metrics.rejected_mix_order_reduction_fusion, 0)


class MixOrderReductionNumericTest(TestBase):
    @parametrize("case", ("feature", "no_feature", "declines"))
    @inductor_config.patch(
        {
            "triton.cooperative_reductions": False,
            "triton.force_cooperative_reductions": False,
            "triton.mix_order_reduction": True,
            "force_disable_caches": True,
        }
    )
    def test_backend_feature_and_veto(self, device, case):
        def f(x):
            return x.sum(dim=1), x.sum(dim=0)

        features = OrderedSet(TritonScheduling.backend_features)
        if case == "no_feature":
            features.discard(BackendFeature.MIX_ORDER_REDUCTION)
        allowed = case != "declines"
        x = torch.randn(4096, 8192, device=device, dtype=torch.bfloat16)
        with (
            patch.object(TritonScheduling, "backend_features", features),
            patch.object(BaseScheduling, "can_fuse_mix_order", return_value=allowed),
        ):
            self.assertEqual(torch.compile(f)(x), f(x), atol=1e-2, rtol=1e-2)
        self.assertEqual(metrics.codegen_mix_order_reduction, int(case == "feature"))

    @parametrize("use_tensor_descriptor", (False, True))
    @inductor_config.patch(
        {
            "split_reductions": False,
            "triton.cooperative_reductions": False,
            "triton.force_cooperative_reductions": False,
            "triton.mix_order_reduction": True,
            "triton.mix_order_reduction_split_size": 18,
        }
    )
    def test_split_column_reduction_masks_padded_rows(
        self, device, use_tensor_descriptor
    ):
        if use_tensor_descriptor and not _supports_tensor_descriptors(device):
            self.skipTest("requires tensor descriptor support")

        def f(x):
            y = x * 2 + 0.25
            return y.max(dim=-1).values, y.float().sum(dim=0)

        x = torch.zeros((40961, 129), dtype=torch.bfloat16, device=device)
        expected = f(x)
        with inductor_config.patch(
            {
                "triton.use_tensor_descriptor": use_tensor_descriptor,
                "assume_aligned_inputs": use_tensor_descriptor,
            }
        ):
            actual = torch.compile(f)(x)

        self.assertEqual(actual, expected)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)

    @inductor_config.patch(
        {
            "split_reductions": False,
            "triton.cooperative_reductions": False,
            "triton.force_cooperative_reductions": False,
            "triton.mix_order_reduction": True,
            "triton.mix_order_reduction_autotune_split_size": True,
        }
    )
    @parametrize("use_tensor_descriptor", (False, True))
    def test_fixed_config_skips_split_autotuning(self, device, use_tensor_descriptor):
        if use_tensor_descriptor and not _supports_tensor_descriptors(device):
            self.skipTest("requires tensor descriptor support")

        rows = 40961

        def f(x):
            y = x * 2 + 0.25
            return y.max(dim=-1).values, y.float().sum(dim=0)

        x = torch.zeros((rows, 129), dtype=torch.bfloat16, device=device)
        expected = f(x)
        with (
            V.set_choices_handler(
                _FixedMixOrderChoices({"XBLOCK": 1, "NUM_STAGES": 1})
            ),
            inductor_config.patch(
                {
                    "triton.use_tensor_descriptor": use_tensor_descriptor,
                    "assume_aligned_inputs": use_tensor_descriptor,
                }
            ),
        ):
            actual = torch.compile(f)(x)

        self.assertEqual(actual, expected)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)

    @inductor_config.patch(
        {
            "split_reductions": False,
            "triton.cooperative_reductions": False,
            "triton.force_cooperative_reductions": False,
            "triton.mix_order_reduction": True,
            "triton.mix_order_reduction_autotune_split_size": True,
            "triton.use_tensor_descriptor": True,
            "assume_aligned_inputs": True,
        }
    )
    @parametrize("enable_host_side_tma", (False, True))
    @parametrize("num_stages", (1, 2))
    def test_fixed_config_tma_requires_single_stage(
        self, device, num_stages, enable_host_side_tma
    ):
        if not _supports_tensor_descriptors(device):
            self.skipTest("requires tensor descriptor support")

        def f(x, y):
            return x.sum(dim=1), (x + y).float().sum(dim=0)

        x = torch.zeros((40960, 128), dtype=torch.bfloat16, device=device)
        y = torch.ones_like(x)
        expected = f(x, y)
        with (
            V.set_choices_handler(
                _FixedMixOrderChoices({"XBLOCK": 8, "NUM_STAGES": num_stages})
            ),
            inductor_config.patch("triton.enable_host_side_tma", enable_host_side_tma),
        ):
            actual, (wrapper,) = utils.run_and_get_code(torch.compile(f), x, y)

        self.assertEqual(actual, expected)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        if enable_host_side_tma:
            self.assertIn("host_tma_descriptor_args", wrapper)
            if num_stages == 1:
                self.assertIn("'uses_device_tma': True", wrapper)
            else:
                self.assertNotIn("'uses_device_tma': True", wrapper)
        elif num_stages == 1:
            FileCheck().check("'uses_device_tma': True").run(wrapper)
        else:
            FileCheck().check_not("'uses_tma': True").run(wrapper)

    @inductor_config.patch(
        {
            "split_reductions": False,
            "triton.cooperative_reductions": False,
            "triton.force_cooperative_reductions": False,
            "triton.mix_order_reduction": True,
            "triton.mix_order_reduction_autotune_split_size": True,
            "triton.use_tensor_descriptor": True,
            "triton.enable_host_side_tma": True,
            "assume_aligned_inputs": True,
        }
    )
    def test_fixed_multistage_host_tma_reduction_store(self, device):
        if not _supports_tensor_descriptors(device):
            self.skipTest("requires tensor descriptor support")

        def f(x):
            y = x.float()
            return y.sum(dim=1), y.sum(dim=0)

        x = torch.ones((40960, 128), dtype=torch.bool, device=device)
        expected = f(x)
        with V.set_choices_handler(
            _FixedMixOrderChoices({"XBLOCK": 8, "NUM_STAGES": 2})
        ):
            actual, (wrapper,) = utils.run_and_get_code(torch.compile(f), x)

        self.assertEqual(actual, expected)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        self.assertIn("host_tma_descriptor_args", wrapper)
        self.assertNotIn("tl.make_tensor_descriptor", wrapper)
        self.assertNotIn("'uses_device_tma': True", wrapper)

    @inductor_config.patch(
        {
            "split_reductions": False,
            "triton.cooperative_reductions": False,
            "triton.force_cooperative_reductions": False,
            "triton.mix_order_reduction": True,
            "triton.use_tensor_descriptor": True,
            "assume_aligned_inputs": True,
        }
    )
    @parametrize("enable_host_side_tma", (False, True))
    def test_removed_reduction_store_drops_tma_metadata(
        self, device, enable_host_side_tma
    ):
        if not _supports_tensor_descriptors(device):
            self.skipTest("requires tensor descriptor support")

        def f(x):
            y = x.float()
            return y.sum(dim=1) > 0, y.sum(dim=0)

        x = torch.ones((40960, 128), dtype=torch.bool, device=device)
        expected = f(x)
        with inductor_config.patch("triton.enable_host_side_tma", enable_host_side_tma):
            actual, (wrapper,) = utils.run_and_get_code(torch.compile(f), x)

        self.assertEqual(actual, expected)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        self.assertNotIn("tl.make_tensor_descriptor", wrapper)
        self.assertNotIn("'uses_tma': True", wrapper)
        self.assertNotIn("'tma_min_block_sizes':", wrapper)
        self.assertNotIn("host_tma_descriptor_args", wrapper)


instantiate_device_type_tests(
    MixOrderReductionNumericTest,
    globals(),
    only_for=("cuda", "xpu"),
    allow_xpu=True,
)


class MixOrderReductionHeuristicTest(TestBase):
    """
    CPU-runnable unit tests for the mix-order persistent_reduction autotuning
    heuristic. These exercise the config generation logic directly (via
    ``return_configs=True``) without needing a GPU.
    """

    def _gen_num_stages(
        self, *, tma, allow_multi_stages, device_tma=False, rsplit_size=256, rnumel=256
    ):
        """
        Drive the mix-order branch of persistent_reduction and return the set of
        NUM_STAGES values across the generated configs.
        """
        inductor_meta = {
            "RSPLIT_SIZE": rsplit_size,
            "mix_order_reduction_allow_multi_stages": allow_multi_stages,
        }
        if tma:
            inductor_meta["uses_tma"] = True
        if device_tma:
            inductor_meta["uses_device_tma"] = True
        configs = persistent_reduction(
            {"x": 4096, "r0_": rnumel},
            triton_meta={
                "device": DeviceProperties(
                    type="cpu", index=0, multi_processor_count=1, cc=0
                )
            },
            inductor_meta=inductor_meta,
            return_configs=True,
        )
        self.assertTrue(configs, "expected at least one config")
        return {c.kwargs["NUM_STAGES"] for c in configs}

    def test_num_stages_support_matrix(self):
        cases = (
            ("no TMA", False, False, {3}),
            ("device TMA", True, True, {1}),
        )
        for name, tma, device_tma, expected in cases:
            with self.subTest(name):
                stages = self._gen_num_stages(
                    tma=tma,
                    device_tma=device_tma,
                    allow_multi_stages=True,
                )
                self.assertEqual(stages, expected)

    def test_num_stages_single_when_multi_stage_disabled(self):
        """
        When multi-staging is disabled, NUM_STAGES collapses to 1 regardless of
        whether TMA is active.
        """
        for tma in (False, True):
            stages = self._gen_num_stages(tma=tma, allow_multi_stages=False)
            self.assertEqual(stages, {1}, f"tma={tma}: expected {{1}}, got {stages}")

    def test_device_tma_disables_multi_stages_across_shapes(self):
        for rsplit_size in (16, 64, 128, 256):
            for rnumel in (256, 1024, 8192, 16384):
                stages = self._gen_num_stages(
                    tma=True,
                    device_tma=True,
                    allow_multi_stages=True,
                    rsplit_size=rsplit_size,
                    rnumel=rnumel,
                )
                self.assertEqual(stages, {1})

    def test_row_groups_narrow_row_configs(self):
        # A row-group kernel also gets unpipelined 2-warp steps of 8 and 16
        # rows that divide RSPLIT_SIZE, for tiles of at most 2048 elements.
        def gen_configs(rnumel, rsplit_size, row_groups):
            inductor_meta = {"RSPLIT_SIZE": rsplit_size}
            if row_groups:
                inductor_meta["mix_order_row_groups"] = row_groups
            configs = persistent_reduction(
                {"x": 4096, "r0_": rnumel},
                triton_meta={
                    "device": DeviceProperties(
                        type="cpu", index=0, multi_processor_count=1, cc=0
                    )
                },
                inductor_meta=inductor_meta,
                return_configs=True,
            )
            return [
                (c.kwargs["XBLOCK"], c.kwargs["NUM_STAGES"], c.num_warps)
                for c in configs
            ]

        cases = (
            # rnumel, RSPLIT_SIZE, added steps
            (64, 64, [8, 16]),
            (128, 64, [8, 16]),
            # a 16 x 256 tile has 4096 elements
            (256, 64, [8]),
            (512, 64, []),
            # 16 does not divide RSPLIT_SIZE
            (128, 8, [8]),
        )
        for rnumel, rsplit_size, steps in cases:
            with self.subTest(rnumel=rnumel, rsplit_size=rsplit_size):
                base = gen_configs(rnumel, rsplit_size, None)
                configs = gen_configs(rnumel, rsplit_size, 16)
                self.assertEqual(configs[: len(base)], base)
                self.assertEqual(configs[len(base) :], [(s, 1, 2) for s in steps])


@inductor_config.patch(
    "triton.mix_order_reduction", not inductor_config.triton.mix_order_reduction
)
class NoMixOrderReductionTest(MixOrderReductionTest):
    pass


if __name__ == "__main__":
    if HAS_GPU:
        run_tests()
