# Owner(s): ["module: inductor"]

import functools
import unittest
from unittest import mock
from unittest.mock import patch

import torch
import torch._inductor.config as inductor_config
import torch.nn.functional as F
from torch import nn
from torch._dynamo.utils import counters, same
from torch._inductor import metrics, utils
from torch._inductor.choices import InductorChoices
from torch._inductor.codecache import PyCodeCache
from torch._inductor.codegen.triton import FixedTritonConfig
from torch._inductor.dependencies import WeakDep
from torch._inductor.runtime.coordinate_descent_tuner import CoordescTuner
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.runtime.triton_heuristics import persistent_reduction
from torch._inductor.scheduler import (
    ExternKernelSchedulerNode,
    ForeachKernelSchedulerNode,
    FusedMixOrderReductions,
    MixOrderReduction,
    Scheduler,
)
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.virtualized import V
from torch.testing import FileCheck
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    largeTensorTest,
)
from torch.testing._internal.common_utils import (
    decorateIf,
    instantiate_parametrized_tests,
    OMIT_SKIPPED_TESTS,
    parametrize,
    recover_orig_fp32_precision,
    skipIfXpu,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU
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
        if inductor_config.triton.mix_order_reduction_sched_finalize:
            self.assertNotIn("workspace_", wrapper)
        else:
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

    @patch("torch._inductor.scheduler.MixOrderReduction.is_split_reduction")
    @patch("torch._inductor.scheduler.MixOrderReduction.get_numel_rnumel")
    @patch("torch._inductor.scheduler.MixOrderReduction.get_common_read")
    @patch("torch._inductor.scheduler.MixOrderReduction.has_mix_reduction_orders")
    def test_mix_order_reduction_non_strict_mode(
        self,
        mock_has_mix_reduction_orders: mock.Mock,
        mock_get_common_read: mock.Mock,
        mock_get_numel_rnumel: mock.Mock,
        mock_is_split_reduction: mock.Mock,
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
        mock_is_split_reduction.return_value = False

        mock_node_1.read_writes = mock.Mock()
        mock_node_1.read_writes.reads = []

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

    @patch("torch._inductor.scheduler.MixOrderReduction.is_split_reduction")
    @patch("torch._inductor.scheduler.MixOrderReduction.get_numel_rnumel")
    @patch("torch._inductor.scheduler.MixOrderReduction.get_common_read")
    @patch("torch._inductor.scheduler.MixOrderReduction.has_mix_reduction_orders")
    def test_mix_order_reduction_data_dependent_checks_skip_fusion(
        self,
        mock_has_mix_reduction_orders: mock.Mock,
        mock_get_common_read: mock.Mock,
        mock_get_numel_rnumel: mock.Mock,
        mock_is_split_reduction: mock.Mock,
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
        mock_is_split_reduction.return_value = False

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


@inductor_config.patch(
    "triton.mix_order_reduction", not inductor_config.triton.mix_order_reduction
)
class NoMixOrderReductionTest(MixOrderReductionTest):
    pass


def _norm_fwd(kind):
    def fwd(x, w, b, scale, shift):
        if kind == "rms":
            return F.rms_norm(x, x.shape[-1:], w)
        y = F.layer_norm(x, x.shape[-1:], w, b)
        return y * (1 + scale) + shift if kind == "modulated_ln" else y

    return fwd


# Column sums finalized per norm backward: dw; dw, db; dw, db, dscale, dshift.
_NORM_ACCUMULATORS = {"rms": 1, "ln": 2, "modulated_ln": 4}


@inductor_config.patch(
    {
        "triton.cooperative_reductions": False,
        "triton.force_cooperative_reductions": False,
        "triton.mix_order_reduction": True,
        "triton.mix_order_reduction_sched_finalize": True,
    }
)
@instantiate_parametrized_tests
class MixOrderReductionSchedFinalizeTest(TestBase):
    def _check_norm_bwd(self, kind, rows, cols, split_reductions, dynamic):
        fwd = _norm_fwd(kind)
        x = torch.randn(rows, cols, device=GPU_TYPE, dtype=torch.bfloat16)
        params = [
            torch.randn(cols, device=GPU_TYPE, dtype=torch.bfloat16) for _ in range(4)
        ]
        dy = torch.randn_like(x)

        leaves = [t.float().requires_grad_() for t in [x, *params]]
        ref = torch.autograd.grad(fwd(*leaves), leaves, dy.float(), allow_unused=True)

        leaves = [t.detach().clone().requires_grad_() for t in [x, *params]]
        if dynamic:
            torch._dynamo.mark_dynamic(leaves[0], 0)
        compiled = torch.compile(
            fwd,
            dynamic=None if dynamic else False,
            options={"split_reductions": split_reductions},
        )
        counters.clear()
        act, codes = utils.run_and_get_code(
            lambda: torch.autograd.grad(
                compiled(*leaves), leaves, dy, allow_unused=True
            )
        )
        for a, r in zip(act, ref):
            if r is None:
                self.assertIsNone(a)
                continue
            err = (a.float() - r).abs().max() / r.abs().max().clamp_min(1e-6)
            self.assertLess(err.item(), 2e-2)

        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        self.assertEqual(
            counters["inductor"]["mix_order_sched_finalize"], _NORM_ACCUMULATORS[kind]
        )
        # The partial sums are graph buffers; there is no workspace to finalize.
        self.assertNotIn("workspace_", codes[-1])
        return counters["inductor"]["mix_order_sched_finalize_new_stage"], codes[-1]

    def _check_grads(self, f, args, dynamic=False):
        """Check the gradients of compiled ``f`` against float64 eager.

        The gradients are w.r.t. the args that require grad, for one random
        gradient per output of ``f``. ``dynamic`` marks dim 0 of the 2-D args.
        The tolerance is 2e-2 for 16-bit gradients and 1e-4 for the others.
        """
        douts = [torch.randn_like(out) for out in f(*args)]
        args64 = [a.detach().double().requires_grad_(a.requires_grad) for a in args]
        ref = torch.autograd.grad(
            f(*args64),
            [a for a in args64 if a.requires_grad],
            [d.double() for d in douts],
        )
        if dynamic:
            for a in args:
                if a.dim() == 2:
                    torch._dynamo.mark_dynamic(a, 0)
        compiled = torch.compile(f, dynamic=None if dynamic else False)
        counters.clear()
        act = torch.autograd.grad(
            compiled(*args), [a for a in args if a.requires_grad], douts
        )
        for a, r in zip(act, ref):
            err = (a.double() - r).abs().max() / r.abs().max()
            self.assertLess(err.item(), 2e-2 if a.element_size() == 2 else 1e-4)

    @parametrize("kind", ["rms", "ln", "modulated_ln"])
    @parametrize("split_reductions", [True, False])
    @parametrize("dynamic", [False, True])
    def test_norm_bwd(self, kind, split_reductions, dynamic):
        new_stages, _ = self._check_norm_bwd(
            kind, 16384, 512, split_reductions, dynamic
        )
        # Without split reductions, the pass adds the second stages itself.
        self.assertEqual(new_stages > 0, not split_reductions)

    @parametrize("kind", ["rms", "modulated_ln"])
    def test_wide_norm_bwd(self, kind):
        # Inductor does not split reductions with at least num_SMs * 64 outputs, so
        # these column sums reach mix-order unsplit even with split_reductions.
        # Mix-order reduction takes at most 16384 columns.
        cols = max(12288, self._num_sm() * 64)
        if cols > 16384:
            self.skipTest(f"Inductor splits column sums narrower than {cols}")
        new_stages, _ = self._check_norm_bwd(kind, 16384, cols, True, False)
        self.assertEqual(new_stages, _NORM_ACCUMULATORS[kind])

    @parametrize("split_reductions", [True, False])
    @parametrize("loop_ordering_after_fusion", [False, True])
    def test_finalize_kernel_metadata(
        self, split_reductions, loop_ordering_after_fusion
    ):
        rows, cols = 16384, 512
        with inductor_config.patch(
            loop_ordering_after_fusion=loop_ordering_after_fusion
        ):
            _, code = self._check_norm_bwd("ln", rows, cols, split_reductions, False)
        launches = [
            line.split(".run(")[0].strip()
            for line in code.split("def call(")[-1].splitlines()
            if ".run(" in line
        ]
        # The mix-order kernel, then the dw and db finalizes as one combo kernel.
        self.assertEqual(len(launches), 2, launches)
        finalize = launches[-1]
        self.assertTrue(
            finalize.startswith("triton_red_fused_native_layer_norm"), finalize
        )
        header = code[: code.index(f"def {finalize}(")].rsplit("# kernel path:", 1)[1]
        self.assertIn("# Topologically Sorted Source Nodes: [", header)
        nsplit = rows // self._heuristic_split_size(rows)
        self.assertIn(f'Tensor "f32[{nsplit}, {cols}][{cols}, 1]', header)

    @parametrize("split_reductions", [True, False])
    @parametrize("dynamic", [False, True])
    @inductor_config.patch("graph_partition", True)
    def test_finalize_graph_partition(self, split_reductions, dynamic):
        # Graph partition reads the IR of the partials buffers, whose layouts the
        # pass changes to [nsplit, ...].
        self._check_norm_bwd("modulated_ln", 16384, 512, split_reductions, dynamic)

    @parametrize("split_reductions", [True, False])
    @inductor_config.patch("reorder_for_peak_memory", False)
    def test_finalize_schedule_order(self, split_reductions):
        # Each finalize runs right after its mix-order kernel, so that the partial
        # sums are freed before the matmul and the next norm layer. The other nodes
        # keep the order from fusion, here set by a post-fusion pass.
        def f(x, w1, b1, m, w2, b2):
            h = F.layer_norm(x, x.shape[-1:], w1, b1) @ m
            return F.layer_norm(h, h.shape[-1:], w2, b2)

        schedules = []
        matmul_orders = []
        finalize = Scheduler.finalize_mix_order_reductions

        def swap_backward_matmuls(nodes):
            mms = [
                i
                for i, n in enumerate(nodes)
                if isinstance(n, ExternKernelSchedulerNode)
            ]
            if len(mms) == 2 and mms[1] == mms[0] + 1:
                nodes[mms[0]], nodes[mms[1]] = nodes[mms[1]], nodes[mms[0]]
                matmul_orders.append([nodes[i].get_name() for i in mms])
            return nodes

        def record(scheduler):
            finalize(scheduler)
            schedules.append(
                [
                    "mix"
                    if isinstance(node, FusedMixOrderReductions)
                    else "finalize"
                    if getattr(node, "is_mix_order_finalize", False)
                    else "other"
                    for node in scheduler.nodes
                ]
            )
            schedules.append(
                [
                    node.get_name()
                    for node in scheduler.nodes
                    if isinstance(node, ExternKernelSchedulerNode)
                ]
            )

        args = [
            torch.randn(*shape, device=GPU_TYPE, requires_grad=True)
            for shape in [(16384, 512), (512,), (512,), (512, 512), (512,), (512,)]
        ]
        with (
            inductor_config.patch(
                split_reductions=split_reductions,
                _post_fusion_custom_pass=swap_backward_matmuls,
                fx_graph_cache=False,
            ),
            patch.object(Scheduler, "finalize_mix_order_reductions", record),
        ):
            torch.compile(f)(*args).sum().backward()
        kinds, matmuls = schedules[-2:]
        mix = [i for i, kind in enumerate(kinds) if kind == "mix"]
        finalizes = [i for i, kind in enumerate(kinds) if kind == "finalize"]
        self.assertEqual(len(mix), 2, kinds)
        self.assertEqual(finalizes, [i + 1 for i in mix], kinds)
        self.assertEqual(len(matmul_orders), 1)
        self.assertEqual(matmuls, matmul_orders[0])

    @parametrize("max_num_nodes,num_launches", [(2, 3), (0, 5)])
    def test_finalize_combo_kernel_max_num_nodes(self, max_num_nodes, num_launches):
        # Four column sums. At most two per combo kernel: the mix-order kernel and
        # two finalize combo kernels. No combo kernels: four finalize kernels.
        with inductor_config.patch("combo_kernel_max_num_nodes", max_num_nodes):
            _, code = self._check_norm_bwd("modulated_ln", 16384, 512, True, False)
        launches = [
            line for line in code.split("def call(")[-1].splitlines() if ".run(" in line
        ]
        self.assertEqual(len(launches), num_launches, launches)

    @inductor_config.patch(split_reductions=False, fx_graph_cache=False)
    def test_finalize_first_stage_keeps_control_deps(self):
        # Only the column reduction has a control dependency. The pass moves its
        # input reads into a new first stage in the mix-order kernel, so the
        # mix-order kernel must keep the dependency.
        def f(x, a, b):
            return x.sum(dim=1), x.sum(dim=0), a @ b

        cols = 512
        control_deps = []
        mix_deps = []
        finalize = Scheduler.finalize_mix_order_reductions

        def add_control_dep(nodes):
            mm = next(n for n in nodes if isinstance(n, ExternKernelSchedulerNode))
            (col,) = (
                n
                for n in nodes
                if n.is_reduction() and list(n.node.get_size()) == [cols]
            )
            (mm_buf,) = mm.get_buffer_names()
            (col_buf,) = col.get_buffer_names()
            col.add_fake_dep(WeakDep(mm_buf, col_buf, is_fake=True))
            control_deps.append(mm_buf)
            return nodes

        def record(scheduler):
            finalize(scheduler)
            mix_deps.extend(
                {dep.name for dep in node.unmet_dependencies}
                for node in scheduler.nodes
                if isinstance(node, FusedMixOrderReductions)
            )

        args = [
            torch.randn(*shape, device=GPU_TYPE)
            for shape in [(32768, cols), (64, 64), (64, 64)]
        ]
        counters.clear()
        with (
            inductor_config.patch(_pre_fusion_custom_pass=add_control_dep),
            patch.object(Scheduler, "finalize_mix_order_reductions", record),
        ):
            act = torch.compile(f)(*args)
        torch.testing.assert_close(act, f(*args), atol=1e-2, rtol=1e-3)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize_new_stage"], 1)
        self.assertEqual(len(control_deps), 1)
        self.assertEqual(len(mix_deps), 1)
        self.assertIn(control_deps[0], mix_deps[0])

    @parametrize("benchmark_combo_kernel", [False, True])
    @inductor_config.patch(split_reductions=False, fx_graph_cache=False)
    def test_finalize_combo_kernel_indirect_consumer(self, benchmark_combo_kernel):
        # The first finalize has a fused consumer that gathers by index. When combo
        # kernels are benchmarked on synthetic inputs, which can hold out-of-bounds
        # indices, it stays out of the combo kernel, as in combinable_nodes.
        def f(x, table, idx):
            return x.sum(dim=1), x.sum(dim=0) + table[idx], (x * x).sum(dim=0)

        combos = []
        finalize = Scheduler.finalize_mix_order_reductions

        def record(scheduler):
            finalize(scheduler)
            combos.extend(
                sorted(
                    ForeachKernelSchedulerNode.has_indirect_indexing(sub)
                    for sub in node.snodes
                )
                for node in scheduler.nodes
                if getattr(node, "is_mix_order_finalize", False)
            )

        x = torch.randn(32768, 512, device=GPU_TYPE)
        table = torch.randn(1000, device=GPU_TYPE)
        idx = torch.randint(0, 1000, (512,), device=GPU_TYPE)
        counters.clear()
        with (
            inductor_config.patch(benchmark_combo_kernel=benchmark_combo_kernel),
            patch.object(Scheduler, "finalize_mix_order_reductions", record),
        ):
            act = torch.compile(f)(x, table, idx)
        torch.testing.assert_close(act, f(x, table, idx), atol=1e-2, rtol=1e-3)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 2)
        self.assertEqual(combos, [] if benchmark_combo_kernel else [[False, True]])

    # In the tests below, fusion puts a split column sum's second stage in one
    # kernel with nodes that iterate its old reduction size, and the pass changes
    # that size to nsplit. Unless noted, these nodes then no longer fit in one
    # kernel.

    @parametrize("weight_dims", [1, 2])
    def test_finalize_param_shared_with_other_output(self, weight_dims):
        # dw adds the column sum of the norm and the column sum of h * w.
        def f(x, h, w):
            return F.rms_norm(x, w.shape, w), h * w

        shape = (512,) if weight_dims == 1 else (16, 32)
        x = torch.randn(16384, *shape, device=GPU_TYPE, requires_grad=True)
        h = torch.randn(16384, *shape, device=GPU_TYPE)
        w = torch.randn(shape, device=GPU_TYPE, requires_grad=True)
        self._check_grads(f, [x, h, w])
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 1)
        self.assertGreater(
            counters["inductor"]["mix_order_sched_finalize_fusions_undone"], 0
        )

    def test_finalize_tied_norm_with_bias(self):
        # dw and db each add the column sums of the two applications of the norm.
        def norm(x, w, b):
            xf = x.float()
            y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
            return y.to(x.dtype) * w + b

        def f(x, w, b):
            return (F.gelu(norm(norm(x, w, b), w, b)),)

        x = torch.randn(
            16384, 2048, device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True
        )
        w = (torch.randn(2048, device=GPU_TYPE) * 0.1 + 1).requires_grad_()
        b = (torch.randn(2048, device=GPU_TYPE) * 0.1).requires_grad_()
        self._check_grads(f, [x, w, b])
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 2)
        self.assertGreater(
            counters["inductor"]["mix_order_sched_finalize_fusions_undone"], 0
        )

    @parametrize("dynamic", [False, True])
    def test_finalize_norms_share_params(self, dynamic):
        # Two mix-order reductions write the column sums that dw and db add. With
        # static shapes, all their second stages get the same nsplit and still fit
        # in one kernel. With dynamic shapes, the two nsplit are different symbols.
        def f(x1, x2, w, b):
            return (
                F.layer_norm(x1, x1.shape[-1:], w, b),
                F.layer_norm(x2, x2.shape[-1:], w, b),
            )

        args = [
            torch.randn(*shape, device=GPU_TYPE, requires_grad=True)
            for shape in [(16384, 512), (16384, 512), (512,), (512,)]
        ]
        self._check_grads(f, args, dynamic=dynamic)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 4)
        undone = counters["inductor"]["mix_order_sched_finalize_fusions_undone"]
        if dynamic:
            self.assertGreater(undone, 0)
        else:
            self.assertEqual(undone, 0)

    def test_finalize_pointwise_fused_with_second_stage(self):
        # y * col[:, None] has as many elements as the second stage iterates.
        def f(x, g, y):
            t = x * g
            return t.sum(1), y * t.sum(0)[:, None]

        rows, cols = 16384, 512
        device = torch.device(
            GPU_TYPE, torch.get_device_module(GPU_TYPE).current_device()
        )
        old_rnumel = V.choices.reduction_split_factor(
            device, rows, cols, inner_reduction=False
        )
        x = torch.randn(rows, cols, device=GPU_TYPE)
        g = torch.randn(rows, cols, device=GPU_TYPE)
        y = torch.randn(cols, old_rnumel, device=GPU_TYPE)
        counters.clear()
        act = torch.compile(f)(x, g, y)
        torch.testing.assert_close(act, f(x, g, y), atol=1e-2, rtol=1e-3)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 1)
        self.assertGreater(
            counters["inductor"]["mix_order_sched_finalize_fusions_undone"], 0
        )

    def test_finalize_combo_kernels_do_not_depend_on_each_other(self):
        # The inputs have different row counts, so the second stages of x1 and x2
        # have different sizes. Fusion puts a1 + a2 with the second stage of a2,
        # and b2 + b1 with that of b1. A combo kernel of the x1 second stages and
        # one of the x2 second stages would then each need the other, so the pass
        # builds only the first.
        def f(x1, g1, x2, g2):
            t1 = x1 * g1
            t2 = x2 * g2
            r1 = t1.sum(1)
            r2 = t2.sum(1)
            a1 = t1.sum(0)
            a2 = t2.sum(0)
            b1 = (t1 * 2).sum(0)
            b2 = (t2 * 3).sum(0)
            return r1, r2, a1 + a2, b2 + b1

        args = [
            torch.randn(rows, 512, device=GPU_TYPE)
            for rows in [16384, 16384, 32768, 32768]
        ]
        counters.clear()
        act = torch.compile(f)(*args)
        torch.testing.assert_close(act, f(*args), atol=1e-2, rtol=1e-3)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 4)

    @parametrize("split_reductions", [True, False])
    def test_finalize_mutation_order_keeps_aten_finalize(self, split_reductions):
        # y * col[:, None] shares a kernel with the column sum (or its second
        # stage) and reads y before copy_ overwrites it. Fusion pruned the
        # ordering-only dependency of copy_ on it, so the pass keeps the ATen
        # finalize instead of taking that kernel apart.
        def f(x, g, y, w, v):
            t = x * g
            col = t.sum(0)
            a = y * col[:, None]
            c = col.flip(0)
            z = ((c[:, None] * w) @ v).sum()
            y.copy_(c[:, None] * z * 1e-3)
            return t.sum(1), a

        rows, cols = 16384, 512
        device = torch.device(
            GPU_TYPE, torch.get_device_module(GPU_TYPE).current_device()
        )
        rnumel = (
            V.choices.reduction_split_factor(device, rows, cols, inner_reduction=False)
            if split_reductions
            else rows
        )
        args = [
            torch.randn(rows, cols, device=GPU_TYPE),
            torch.randn(rows, cols, device=GPU_TYPE),
            torch.randn(cols, rnumel, device=GPU_TYPE),
            torch.randn(cols, 8192, device=GPU_TYPE) / 8192,
            torch.randn(8192, 64, device=GPU_TYPE),
        ]
        args64 = [a.double() for a in args]
        ref = f(*args64)
        counters.clear()
        with inductor_config.patch(split_reductions=split_reductions):
            act = torch.compile(f)(*args)
        for a, r in zip([*act, args[2]], [*ref, args64[2]]):
            torch.testing.assert_close(a, r.float(), atol=1e-3, rtol=1e-3)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 0)

    @inductor_config.patch("triton.mix_order_reduction_autotune_split_size", True)
    def test_heuristic_split_size_under_autotune(self):
        def f(x):
            return x.sum(dim=1), x.sum(dim=0)

        x = torch.randn(32768, 512, device=GPU_TYPE)
        for sched_finalize in [False, True]:
            torch._dynamo.reset()
            metrics.reset()
            counters.clear()
            with (
                inductor_config.patch(
                    "triton.mix_order_reduction_sched_finalize", sched_finalize
                ),
                patch.object(
                    CoordescTuner,
                    "autotune_single_field",
                    wraps=CoordescTuner.autotune_single_field,
                ) as autotune,
            ):
                act, (code,) = utils.run_and_get_code(torch.compile(f), x)
            torch.testing.assert_close(act, f(x), atol=1e-2, rtol=1e-3)
            self.assertEqual(metrics.codegen_mix_order_reduction, 1)
            self.assertEqual(autotune.call_count, int(not sched_finalize))
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 1)
        self.assertIn(f"'RSPLIT_SIZE': {self._heuristic_split_size(x.shape[0])}", code)

    def test_fuse_with_keeps_split_size(self):
        def mix_node(split_size):
            node = FusedMixOrderReductions.__new__(FusedMixOrderReductions)
            node.node1, node.node2, node.scheduler = (
                mock.Mock(),
                mock.Mock(),
                mock.Mock(),
            )
            node.mix_order_split_size = split_size
            return node

        with (
            patch.object(FusedMixOrderReductions, "__init__", lambda *args: None),
            patch.object(
                FusedMixOrderReductions, "sub_node_can_fuse", return_value=True
            ),
        ):
            self.assertEqual(
                mix_node(64).fuse_with(mock.Mock()).mix_order_split_size, 64
            )
            with self.assertRaisesRegex(
                AssertionError, "different finalize split sizes"
            ):
                mix_node(64).fuse_with(mix_node(32))

    @staticmethod
    def _num_sm():
        device = torch.device(
            GPU_TYPE, torch.get_device_module(GPU_TYPE).current_device()
        )
        return DeviceProperties.create(device).multi_processor_count

    @classmethod
    def _heuristic_split_size(cls, rows):
        split = 1 << max((rows // (cls._num_sm() * 8)).bit_length() - 1, 0)
        return min(max(split, 16), 128)


def _expect_sched_finalize(test):
    @functools.wraps(test)
    def wrapper(self):
        counters.clear()
        test(self)
        # Every mix-order reduction finalizes its column sums with regular
        # second-stage reductions.
        self.assertGreater(metrics.codegen_mix_order_reduction, 0)
        self.assertEqual(
            counters["inductor"]["mix_order_sched_finalize_nodes"],
            metrics.codegen_mix_order_reduction,
        )

    return wrapper


# MixOrderReductionTest cases whose column sums reach the finalize.
_SCHED_FINALIZE_CASES = (
    "test_mix_order_reduction_name_sum",
    "test_non_contiguous_input",
    "test_multi_workspace_allocation",
    "test_rms_norm_bwd_tma_small",
    "test_layer_norm_bwd_with_bias",
    "test_rms_norm_bwd_with_dynamic_shape",
    "test_layer_norm_bwd_with_dynamic_shape",
    "test_layer_norm_bwd_no_bias",
    "test_rms_norm_sharing_weights",
    "test_layer_norm_sharing_weights",
    "test_chained_modulated_norm_shared_table",
)
_matched_cases = set()
for _name in dir(MixOrderReductionTest):
    for _case in _SCHED_FINALIZE_CASES:
        if _name == _case or _name.startswith(f"{_case}_"):
            _matched_cases.add(_case)
            setattr(
                MixOrderReductionSchedFinalizeTest,
                _name,
                _expect_sched_finalize(getattr(MixOrderReductionTest, _name)),
            )
# PYTORCH_TEST_OMIT_SKIPPED=1 deletes skipped tests. Of the cases above, only the
# TMA case has a skip decorator.
_expected_cases = set(_SCHED_FINALIZE_CASES)
if OMIT_SKIPPED_TESTS and not HAS_GPU_TMA:
    _expected_cases.discard("test_rms_norm_bwd_tma_small")
if _missing_cases := _expected_cases - _matched_cases:
    raise AssertionError(
        f"no MixOrderReductionTest cases match {sorted(_missing_cases)}"
    )


if __name__ == "__main__":
    if HAS_GPU:
        run_tests()
