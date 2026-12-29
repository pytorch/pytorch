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
from torch._dynamo.utils import counters, same
from torch._inductor import metrics, utils
from torch._inductor.choices import InductorChoices
from torch._inductor.codecache import PyCodeCache
from torch._inductor.codegen.common import BackendFeature
from torch._inductor.codegen.simd import SIMDScheduling
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.codegen.triton import (
    _RUN_LOAD_MAX_WIDTH,
    FixedTritonConfig,
    TritonKernel,
    TritonScheduling,
)
from torch._inductor.dependencies import WeakDep
from torch._inductor.exc import InductorError
from torch._inductor.runtime.coordinate_descent_tuner import CoordescTuner
from torch._inductor.runtime.hints import (
    DeviceProperties,
    HeuristicType,
    TRITON_MAX_MIX_ORDER_XBLOCK,
)
from torch._inductor.runtime.triton_heuristics import (
    _could_dynamic_scale_rblock,
    persistent_reduction,
    reduction,
    triton_config_reduction,
)
from torch._inductor.scheduler import (
    BaseSchedulerNode,
    BaseScheduling,
    ExternKernelSchedulerNode,
    ForeachKernelSchedulerNode,
    FusedMixOrderReductions,
    MixOrderReduction,
    Scheduler,
    SchedulerNode,
)
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import IndentedBuffer
from torch._inductor.virtualized import V
from torch.testing import FileCheck
from torch.testing._internal.common_cuda import SM80OrLater, SM90OrLater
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
requires_mix_order_chunking = unittest.skipUnless(
    HAS_GPU and GPU_TYPE == "cuda" and torch.version.hip is None,
    "Column-chunked mix-order kernels are for NVIDIA GPUs only",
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


def _aten_finalize(enabled=True):
    """Keep the ATen finalize of every mix-order reduction if ``enabled``."""
    return inductor_config.patch(
        "triton.mix_order_reduction_finalize_pass", not enabled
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


def _check_compiled_grads(test, f, args, *, dynamic=False):
    """Check the gradients of compiled ``f`` against float64 eager, and return the
    source of the kernels that compute them.

    The gradients are w.r.t. the args that require grad, for one random gradient per
    output of ``f``. ``dynamic`` marks dim 0 of the 2-D args. The tolerance is 2e-2
    for 16-bit gradients and 1e-4 for the others.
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
    act, kernels = utils.run_and_get_kernels(
        lambda: torch.autograd.grad(
            compiled(*args), [a for a in args if a.requires_grad], douts
        )
    )
    for a, r in zip(act, ref):
        err = (a.double() - r).abs().max() / r.abs().max()
        test.assertLess(err.item(), 2e-2 if a.element_size() == 2 else 1e-4)
    return kernels


class _B200Properties:
    """Stands in for ``DeviceProperties`` in codegen/simd.py: the properties of the
    real device, with the compute capability of B200 (10.0)."""

    @staticmethod
    def create(device):
        return DeviceProperties.create(device)._replace(cc=100)


@contextlib.contextmanager
def _chunked():
    """Make every mix-order kernel without row groups column-chunked unless the
    switch is off. The real gate runs, and takes every NVIDIA GPU for a B200."""
    with (
        patch.object(
            SIMDScheduling,
            "_mix_order_chunked",
            staticmethod(
                lambda rnumel_hint, *, num_column_sums, row_groups, regs_per_sm: (
                    row_groups == 1
                )
            ),
        ),
        patch("torch._inductor.codegen.simd.DeviceProperties", _B200Properties),
    ):
        yield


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
        """768x768 = 589824 elements, under `MixOrderReduction.MIN_MIXED_ORDER_NUMEL`."""

        def f(x):
            out1 = x.sum(dim=1)
            out2 = x.sum(dim=0)
            return out1, out2

        x = torch.randn(768, 768, device=GPU_TYPE)
        torch.compile(f)(x)
        self.assertEqual(2, metrics.generated_kernel_count)

    @inductor_config.patch(
        {
            "force_disable_caches": True,
            "split_reductions": False,
            "triton.mix_order_reduction": True,
        }
    )
    def test_small_static_workload_is_rejected_early(self):
        def f(x):
            return x.sum(dim=1), x.sum(dim=0)

        get_common_read = MixOrderReduction.get_common_read
        for rows, large_enough in ((768, False), (8192, True)):
            x = torch.randn(rows, 768, device=GPU_TYPE)
            with (
                self.subTest(rows=rows),
                mock.patch.object(
                    MixOrderReduction, "get_common_read", side_effect=get_common_read
                ) as compared_reads,
            ):
                torch._dynamo.reset()
                torch.compile(f)(x)
                self.assertEqual(compared_reads.called, large_enough)

    @inductor_config.patch({"triton.mix_order_reduction": True})
    def test_only_reductions_are_checked_further(self):
        reduction, pointwise = (
            mock.create_autospec(BaseSchedulerNode, instance=True) for _ in range(2)
        )
        reduction.is_reduction.return_value = True
        pointwise.is_reduction.return_value = False
        for nodes in ((reduction, pointwise), (pointwise, reduction)):
            self.assertFalse(MixOrderReduction.can_fuse(*nodes))
        for node in (reduction, pointwise):
            for call in node.mock_calls:
                self.assertEqual(call, mock.call.is_reduction())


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

    @inductor_config.patch(benchmark_fusion=True)
    def test_benchmark_fusion(self):
        # Generic benchmark codegen cannot represent a mix-order kernel, so the
        # fusion is taken unbenchmarked.
        def f(x, w, dy):
            t = dy * x
            return dy * w - x * (t * w).sum(-1, keepdim=True), t.sum(0)

        x = torch.randn(32768, 768, device=GPU_TYPE)
        args = (x, torch.randn(768, device=GPU_TYPE), torch.randn_like(x))
        self.check_numeric(f, args)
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
        with (
            _aten_finalize(),
            mock.patch.object(
                SIMDScheduling, "_generate_kernel_code_for_mix_order_reduction", spy
            ),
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

        # Only the ATen finalize takes its partial sums from workspaces.
        with _aten_finalize():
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
    @parametrize("aten_finalize", (False, True))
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
    def test_rms_norm_bwd_tma_small(self, allow_multi_stages, shape, aten_finalize):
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
        counters.clear()
        act, kernels = run_and_get_mix_order_kernels(
            fwd_bwd, opt_f, aten_finalize=aten_finalize
        )

        self.assertTrue(same(ref, act, tol=1e-2), f"ref:\n{ref}\nact:\n{act}")
        self.assertEqual(
            inductor_config.triton.mix_order_reduction,
            metrics.codegen_mix_order_reduction,
        )
        if inductor_config.triton.mix_order_reduction:
            (kernel,) = kernels
            (
                FileCheck()
                .check("'uses_tma': True")
                .check("'uses_device_tma': True")
                .check("xoffset += XBLOCK")
                .run(kernel)
            )
            self.assertEqual(
                counters["inductor"]["mix_order_sched_finalize"], int(not aten_finalize)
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
    @parametrize("aten_finalize", (False, True))
    def test_chained_modulated_norm_shared_table(self, split_reductions, aten_finalize):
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
        with _aten_finalize(aten_finalize):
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
        if aten_finalize:
            FileCheck().check(".copy_(workspace_").run(wrapper)
        else:
            self.assertNotIn("workspace_", wrapper)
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
            node.mix_order_split_size = None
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

        # Runtime rows record Triton autotuning on a kernel's first call, not compiles.
        compile_metrics = torch._dynamo.utils.get_compilation_metrics()
        num_compiles = sum(not m.is_runtime for m in compile_metrics)
        self.assertEqual(num_compiles, 1, "Don't recompile")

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

    @parametrize("aten_finalize", (False, True))
    @parametrize(
        "split_reductions,coalesce_tiling_analysis,mutate_y",
        [
            (True, False, False),
            (True, True, False),
            (True, True, True),
            (False, True, False),
        ],
    )
    @inductor_config.patch(force_disable_caches=True)
    def test_leftover_pointwise_of_two_sizes(
        self, split_reductions, coalesce_tiling_analysis, mutate_y, aten_finalize
    ):
        """
        The column sum's fused node also holds ``w + col`` (d) and
        ``y * w[:, None]`` (d * W). Mix-order codegen computes the column sum
        in the row-sum kernel, so these two are generated without it and fit
        together only in the column sum's (d, W) loop. That loop must be in
        the generated code, or this path did not run (e.g. W is not the split
        count of the column sum). The path needs the ATen finalize, because
        ``Scheduler.finalize_mix_order_reductions`` makes the second stage of the
        column sum a regular reduction, split or not.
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
        num_sm = DeviceProperties.create(device).multi_processor_count
        if split_reductions and not aten_finalize and d >= 64 * num_sm:
            self.skipTest("Too few SMs to split the column sum")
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
        check_reason = mutate_y and not aten_finalize
        with (
            _aten_finalize(aten_finalize),
            inductor_config.patch(
                {
                    "split_reductions": split_reductions,
                    "triton.coalesce_tiling_analysis": coalesce_tiling_analysis,
                }
            ),
            self.assertLogs("torch._inductor.scheduler", level="DEBUG")
            if check_reason
            else contextlib.nullcontext() as logs,
        ):
            counters.clear()
            act, (code,) = utils.run_and_get_code(torch.compile(f), *args)

        self.assertTrue(same((ref, ref_args), (act, args), tol=1e-3))
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        # copy_ overwrites y after the (d, W) loop reads it, so the pass keeps the
        # ATen finalize; see test_finalize_mutation_order_keeps_aten_finalize.
        finalized = counters["inductor"]["mix_order_sched_finalize"]
        self.assertEqual(finalized > 0, not aten_finalize and not mutate_y)
        if check_reason:
            reason = "a node fused with a second stage has an ordering-only user"
            self.assertIn(f"keeps the ATen finalize: {reason}", "\n".join(logs.output))
        if not finalized:
            self.assertRegex(code, rf"xnumel = {d}\n *r0_numel = {W}\n")

    def compile_with_outer_split(self, f, args, numel, split, aten_finalize=True):
        """Compile f, by default with the ATen finalize, whose code most callers
        check, and verify that mix-order sees the requested outer split."""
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
            _aten_finalize(aten_finalize),
        ):
            counters.clear()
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

    @parametrize("aten_finalize", (False, True))
    @parametrize("split", (False, True))
    def test_outer_reduction_with_transposed_layout(self, split, aten_finalize):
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

        act, code = self.compile_with_outer_split(f, (x,), 512, split, aten_finalize)
        self.assertEqual(act, f(x))
        finalized = counters["inductor"]["mix_order_sched_finalize"]
        self.assertEqual(finalized > 0, not aten_finalize)
        if aten_finalize:
            self.assertEqual(1, code.count("tl.load("))
            self.assertIn(".as_strided(", code)
            self.assertNotIn(".copy_(", code)

    @parametrize("aten_finalize", (False, True))
    @inductor_config.patch({"comprehensive_padding": True, "pad_outputs": True})
    def test_padded_outer_reduction_feeds_mm(self, aten_finalize):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")
        # Reduction.num_splits splits no outer reduction with num_sm * 64 or
        # more outputs.
        num_sm = DeviceProperties.create(torch.device(GPU_TYPE)).multi_processor_count
        if 2200 >= num_sm * 64:
            self.skipTest("Too few SMs to split the outer reduction")

        w = _small_ints((1100, 8))

        def f(x, dy):
            t = x * dy
            return t.sum((1, 2)), (t.sum(0) + 1) @ w

        args = [_small_ints((4096, 2, 1100)) for _ in range(2)]
        act, code = self.compile_with_outer_split(f, args, 2200, True, aten_finalize)
        self.assertEqual(act, f(*args))
        finalized = counters["inductor"]["mix_order_sched_finalize"]
        self.assertEqual(finalized > 0, not aten_finalize)
        self.assertRegex(code, r"empty_strided_\w+\(\(2, 1100\), \(1120, 1\),")

    @parametrize("aten_finalize", (False, True))
    def test_split_outer_reduction_input_overwritten(self, aten_finalize):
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
        act, _ = self.compile_with_outer_split(f, (x, w, dy), 512, True, aten_finalize)
        self.assertEqual(act, expected)
        self.assertEqual(dy, expected[0])
        finalized = counters["inductor"]["mix_order_sched_finalize"]
        self.assertEqual(finalized > 0, not aten_finalize)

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

    @parametrize("aten_finalize", (False, True))
    @inductor_config.patch({"triton.mix_order_reduction_non_strict_mode": True})
    def test_mixed_split_row_side_pairs(self, aten_finalize):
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

        with V.set_choices_handler(SplitFullSum()), _aten_finalize(aten_finalize):
            x = torch.randint(-4, 5, (M, N), device=GPU_TYPE, dtype=torch.float)
            self.check_numeric(f, (x,))
        self.assertEqual(1, metrics.codegen_mix_order_reduction)
        finalized = int(not aten_finalize)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], finalized)
        # The finalized column sum adds its finalize kernel.
        self.assertEqual(2 + finalized, metrics.generated_kernel_count)

    @parametrize("aten_finalize", (False, True))
    @parametrize("loop_ordering_after_fusion", (False, True))
    @parametrize("joiner", ("contiguous", "strided", "amax"))
    @inductor_config.patch(split_reductions=False)
    def test_contiguous_outer_side_join(
        self, joiner, loop_ordering_after_fusion, aten_finalize
    ):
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
        with (
            inductor_config.patch(
                loop_ordering_after_fusion=loop_ordering_after_fusion
            ),
            _aten_finalize(aten_finalize),
        ):
            self.check_numeric(f, args)
        self.assertEqual(1, metrics.codegen_mix_order_reduction)
        finalized = 0 if aten_finalize else (1 if joiner == "amax" else 2)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], finalized)
        # The finalizes of the two column sums share a combo kernel.
        combos = counters["inductor"]["mix_order_sched_finalize_combo"]
        self.assertEqual(
            combos,
            int(
                not aten_finalize
                and joiner != "amax"
                and inductor_config.triton.mix_order_reduction_finalize_combo_kernels
            ),
        )
        self.assertEqual(
            (2 if joiner == "amax" else 1) + finalized - combos,
            metrics.generated_kernel_count,
        )

    @inductor_config.patch(
        {
            "loop_ordering_after_fusion": False,
            "split_reductions": False,
            "triton.nested_reduction": True,
        }
    )
    @parametrize("aten_finalize", (False, True))
    def test_nested_reduction_does_not_join_mix_order(self, aten_finalize):
        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("Mix order reduction not enabled")

        def f(x, w):
            y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w
            return y.unflatten(-1, (6, 128)).abs().amax(-1), x.sum(0)

        x = torch.randn((32768, 768), device=GPU_TYPE)
        w = torch.randn(768, device=GPU_TYPE)
        with _aten_finalize(aten_finalize):
            self.check_numeric(f, (x, w))
        self.assertEqual(1, metrics.codegen_mix_order_reduction)
        finalized = int(not aten_finalize)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], finalized)
        self.assertEqual(2 + finalized, metrics.generated_kernel_count)


def _row_groups_norm_bwd(x, w, dy):
    """Return a norm backward's dx and dw for x and dy of [B, G, F] and w of [G, F]."""
    t = dy * x
    row = (t * w).sum(-1, keepdim=True)
    return dy * w - x * row, t.sum(0)


@torch.library.custom_op("_mix_order_reduction::double_", mutates_args={"x"})
def _double_(x: torch.Tensor) -> None:
    x.mul_(2)


def run_and_get_mix_order_kernels(fn, *args, aten_finalize=True):
    """Run fn and return its result and the sources of its mix-order kernels.

    By default with the ATen finalize, whose workspace most callers check.
    """
    with _aten_finalize(aten_finalize):
        result, kernels = utils.run_and_get_kernels(fn, *args)
    return result, [kernel for kernel in kernels if "'RSPLIT_SIZE'" in kernel]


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

    def check_row_groups(
        self, f, args, expected_kernels, tol=1e-3, compiled=None, aten_finalize=True
    ):
        """Check compiled f against float64 eager and return its mix-order kernels."""
        ref = f(*pytree.tree_map(lambda a: a.double(), args))
        compiled = compiled or torch.compile(f)
        out, kernels = run_and_get_mix_order_kernels(
            compiled, *args, aten_finalize=aten_finalize
        )
        out = pytree.tree_map(lambda a: a.double(), out)
        self.assertEqual(out, ref, atol=tol, rtol=tol)
        self.assertEqual(metrics.codegen_mix_order_reduction, expected_kernels)
        self.assertEqual(len(kernels), expected_kernels)
        return kernels

    @contextlib.contextmanager
    def returns(self, check, value, where=None):
        # MixOrderReduction.<check> is called and returns value whenever where holds.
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
        # Select calls on reductions with numel outputs before any split.
        return lambda node: MixOrderReduction.get_numel_rnumel(node)[0] == numel

    def check_loads_twice(self, f, args):
        # reads_as_row_groups rejects the pair. Fused anyway, the pair is still correct.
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
        "shape, bias, aten_finalize",
        (
            ((1024, 144, 128), False, True),  # G not a power of 2
            # B is not a multiple of the split size, and db adds an outer reduction.
            ((8191, 16, 128), True, True),
            ((1024, 8, 1024), False, True),  # B == F
            ((32768, 1, 256), False, True),  # G == 1, an ordinary mix-order pair
            # ... whose column sum keeps a regular second stage
            ((32768, 1, 256), False, False),
            ((128, 32, 2560), False, True),  # wide rows
        ),
    )
    def test_row_groups_norm_bwd(self, shape, bias, aten_finalize):
        def f(x, w, dy):
            out = _row_groups_norm_bwd(x, w, dy)
            return (*out, dy.sum(0)) if bias else out

        (kernel,) = self.check_row_groups(
            f, self.norm_inputs(*shape), 1, aten_finalize=aten_finalize
        )
        B, G, _ = shape
        if G == 1:
            self.assertNotIn("mix_order_row_groups", kernel)
        else:
            self.assertIn(f"'mix_order_row_groups': {G}", kernel)
            # Without a fixed XBLOCK, the x mask is dropped only if the
            # largest autotuned XBLOCK divides B.
            self.assertEqual(
                "xmask = xindex < xnumel" in kernel,
                B % TRITON_MAX_MIX_ORDER_XBLOCK != 0,
            )
        # The kernel loads each of x, w and dy once for all reductions.
        loads = re.findall(r"tl\.load\((in_ptr\d+)", kernel)
        self.assertEqual(sorted(loads), ["in_ptr0", "in_ptr1", "in_ptr2"])
        self.assertEqual(kernel.count("tl.store(ws_ptr"), (1 + bias) * aten_finalize)

    @parametrize(
        "shape, split",
        (
            # It is unsplit. As N == C, dbeta's column reduction could also take dx.
            ((4096, 32, 128), 1),
            # 1024 outputs are few enough to split on any GPU with over 16 SMs.
            ((8192, 16, 64), 16),
        ),
    )
    @torch._functorch.config.patch("force_non_lazy_backward_lowering", True)
    def test_row_groups_group_norm_bwd(self, shape, split):
        # The bf16 dx, viewed as [N, C] before its cast, matches the (N * G, C // G)
        # rows only once reindexed. The row side must take it, split or not. The
        # backward lowers in this thread, so the choices handler applies to it.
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
        # Eager's bf16 gradients are as far from float64, so compare with them.
        self.assertEqual(act, grads(group_norm), atol=2e-2, rtol=2e-2)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        (kernel,) = kernels
        self.assertIn(f"'mix_order_row_groups': {G}", kernel)
        # The kernel stores dx one row of a group at a time.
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
        # Only codegen needs block pointer support. The mix-order kernel uses none.
        with (
            inductor_config.patch(cfg),
            mock.patch(
                "torch._inductor.codegen.triton_utils.has_triton_block_ptr",
                return_value=True,
            ),
        ):
            # The row reduction alone uses blocks.
            dx = torch.compile(lambda *args: _row_groups_norm_bwd(*args)[0])
            self.assertIn(marker, "\n".join(utils.get_code(dx, *args)))
            torch._dynamo.reset()
            metrics.reset()
            (kernel,) = self.check_row_groups(_row_groups_norm_bwd, args, 1)
        # The mix-order kernel's rows are G apart, so it does not.
        self.assertNotIn(marker, kernel)

    def test_row_groups_norm_bwd_viewed_input(self):
        # The bf16 x of [B, G // 2, 2, F] is viewed as [B, G, F]. Both sides
        # still read it at the same elements.
        _, w, dy = self.norm_inputs(8192, 48, 128)
        x = torch.randn(8192, 24, 2, 128, device=GPU_TYPE, dtype=torch.bfloat16)

        def f(x, w, dy):
            return _row_groups_norm_bwd(x.float().view(dy.shape), w, dy)

        self.check_row_groups(f, (x, w, dy), 1)

    @parametrize("layout", ("cat", "transposed", "several"))
    def test_row_groups_outer_output_layouts(self, layout):
        # The finish writes dw at an offset in a cat with db, as [F, G], or
        # beside outer reductions with other layouts.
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
        # The outer reduction runs over both batch dims of [B1, B2, G, F] inputs.
        x, dy = (torch.randn(64, 128, 16, 128, device=GPU_TYPE) for _ in range(2))
        w = torch.randn(16, 128, device=GPU_TYPE)

        def f(x, w, dy):
            t = dy * x
            return (t * w).sum(-1), t.sum((0, 1))

        (kernel,) = self.check_row_groups(f, (x, w, dy), 1)
        self.assertIn("'mix_order_row_groups': 16", kernel)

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
            # B is not known to be a multiple of any autotuned XBLOCK.
            self.assertIn("xmask = xindex < xnumel", kernel)
            if non_strict:
                # Non-strict mode skips the size checks, which guard on the
                # batch, so another batch reuses the kernel.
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
            # Renaming dy for a mutation later in the graph, or before the pair
            # in a custom op, must not hide the shifted load.
            ("reads_as_row_groups", "later"),
            ("reads_as_row_groups", "custom_op_before"),
            ("tiles_as_row_groups", None),
        ),
    )
    def test_row_groups_rejected_pair_adds_no_guards(self, check, mutation):
        # The row-group checks reject the pair before the size checks, which
        # guard on the dynamic batch, so another batch does not recompile.
        def batch(B, *shape):
            t = torch.randn(B, *shape, device=GPU_TYPE)
            torch._dynamo.mark_dynamic(t, 0)
            return t

        if check == "reads_as_row_groups":
            # The outer reduction would load dy at the previous group's elements.
            def f(x, dy):
                if mutation == "custom_op_before":
                    _double_(dy)
                out = (x * dy).sum(-1), (x * dy.roll(1, 1)).sum(0)
                if mutation == "later":
                    dy.mul_(2)
                return out

            def inputs(B):
                return [batch(B, 16, 128), batch(B, 16, 128)]

        else:
            # x is read in row order, but the outer reduction's [64, 48] loops,
            # which v keeps apart, do not tile as 48 groups of 64 columns.
            def f(x, v):
                return x.sum(-1), (x.view(x.shape[0], 64, 48) * v).sum(0)

            def inputs(B):
                return [batch(B, 48, 64), torch.randn(48, device=GPU_TYPE)]

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(f, backend=counter)
        with self.rejected_by(check):
            self.check_row_groups(f, inputs(8192), 0, compiled=compiled)
            compiled(*inputs(64))
        self.assertEqual(counter.frame_count, 1)

    def test_row_groups_rejected_side_keeps_loops(self):
        # The row side's check reorders dx's loops and rejects dx. The outer
        # side's check must see dx's loops as they were.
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
        # These are the sizes that the row side and then the outer side saw.
        self.assertTrue(sizes)
        self.assertEqual(sizes, [([8192, 16, 128], [])] * len(sizes))

    @parametrize("check", ("reads_as_row_groups", "tiles_as_row_groups"))
    @inductor_config.patch(split_reductions=False)
    def test_row_groups_rejected_joiner(self, check):
        # Reduction c tries to join the pair of a and b, which forms first because
        # fusing c with b scores only uint8 m. Then c fails the pair's checks.
        B, G, Fc = 8192, 48, 64
        m = torch.randint(0, 2, (B, G, Fc), device=GPU_TYPE, dtype=torch.uint8)
        randn = functools.partial(torch.randn, device=GPU_TYPE)
        if check == "reads_as_row_groups":
            # Reduction c would load dy a second time, at the previous group's elements.
            # Scaling by s keeps b's group and column loops apart, as the roll does c's.
            def f(m, dy, s):
                a = (m * dy).sum(-1)
                b = (m * dy * s[:, None]).sum(0)
                c = (m * dy.roll(1, 1)).sum(0)
                return a, b, c

            args, patches = (m, randn(B, G, Fc), randn(G)), {}
        else:
            # Without loop ordering, c's read of m normalizes to b's, but c's
            # [64, 48] loops do not tile as 48 groups of 64 columns.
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

        # 1024 outputs are few enough to split on any GPU with over 16 SMs.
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
        # Every benchmarked split size runs over the 16 row groups.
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
            # The harness finishes the partials over 16 * 128 outputs.
            self.assertRegex(src_code, r"\.view\(\d+, 2048\)\.sum\(dim=0\)")

    def test_row_groups_split_size(self):
        # A row group gets at most 128 splits unless that needs over 128 rows per
        # split. Without row groups, there are about 8 programs per SM.
        split_size = MixOrderReduction.split_size_for_rows
        self.assertEqual(split_size(8192 * 8, 148, 1), 32)
        self.assertEqual(split_size(8192 * 8, 148, 8), 64)
        self.assertEqual(split_size(8192 * 144, 148, 144), 128)
        self.assertEqual(split_size(32768 * 8, 148, 8), 128)

    @parametrize(
        "B, xblock, dynamic, masked",
        (
            # XBLOCK divides B, so every step of a split is in bounds.
            (8196, 4, False, False),
            # XBLOCK does not divide B, so the last step of a split needs the x mask.
            (8208, 32, False, True),
            # B is not known to be a multiple of XBLOCK.
            (8196, 4, True, True),
        ),
    )
    @inductor_config.patch("triton.mix_order_reduction_split_size", 64)
    def test_row_groups_fixed_config(self, B, xblock, dynamic, masked):
        # With TRITON_MAX_MIX_ORDER_XBLOCK, the first two cases would flip the mask.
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
        # The column variance reads the column mean, which is finished after the
        # kernel, so the check rejects the outer side holding both.
        def f(x):
            m = x.sum(0)
            return x.sum(-1), m, (x - m / x.shape[0]).pow(2).sum(0)

        def both_column_sums(*nodes):
            return sum(s.is_reduction() for n in nodes for s in n.get_nodes()) == 2

        x = torch.randn(4096, 16, 128, device=GPU_TYPE)
        with self.returns("has_dependent_outer_reduction", True, both_column_sums):
            self.check_row_groups(f, (x,), 0)

    def test_row_groups_group_major_rows_not_fused(self):
        # Rows b * G + g of x and dy are at g * B + b in memory.
        x, w, dy = self.norm_inputs(8192, 16, 128)
        x, dy = (a.view(16, 8192, 128).transpose(0, 1) for a in (x, dy))
        self.check_loads_twice(_row_groups_norm_bwd, (x, w, dy))

    def test_row_groups_rolled_input_not_fused(self):
        # dy is loaded at the previous group's elements, then written in place.
        def f(x, dy):
            out = (x * dy).sum(-1), (x * dy.roll(1, 1)).sum(0)
            dy.mul_(2)
            return out

        x, dy = (torch.randn(8192, 16, 128, device=GPU_TYPE) for _ in range(2))
        expected_dy = dy * 4
        self.check_loads_twice(f, (x, dy))
        # Each of the two compiled calls doubled dy.
        self.assertEqual(dy, expected_dy)

    def test_row_groups_split_outer_reduction_over_two_dims_not_fused(self):
        # Cancelling the split orders the two reduction loops by the strides of
        # z1 and z2, so the outer reduction reads dy in another order.
        def f(x, dy, z1, z2):
            return (dy * x).sum(-1), (dy * z1 * z2).sum((0, 1))

        randn = functools.partial(torch.randn, device=GPU_TYPE)
        x, dy = (randn(64, 128, 16, 128) for _ in range(2))
        z1, z2 = (randn(128, 64, 16, 128).transpose(0, 1) for _ in range(2))
        self.check_loads_twice(f, (x, dy, z1, z2))

    @parametrize("second", ("contiguous", "transposed", "transposed_two_rows"))
    def test_same_order_reductions_not_row_groups(self, second):
        # A second row reduction on [131072, 128] has the sizes of an outer one
        # over 1024 row groups but reads x along rows. Using z.t() makes it strided.
        rows = 2 if second == "transposed_two_rows" else 1

        def f(x, y, z):
            if second == "contiguous":
                return (x * y).sum(-1), (x * z).sum(-1)
            return (x * y).sum(-1), (x * z.t()).view(-1, 128 * rows).sum(-1)

        x, y = (torch.randn(131072, 128, device=GPU_TYPE) for _ in range(2))
        z_shape = (131072, 128) if second == "contiguous" else (128, 131072)
        self.check_loads_twice(f, (x, y, torch.randn(z_shape, device=GPU_TYPE)))

    @parametrize(
        "shape, dtype, fused",
        (
            # These have 1024 outer outputs and 16-bit rows of 64 or 32-bit rows of 32.
            ((8192, 16, 64), torch.bfloat16, True),
            ((8192, 32, 32), torch.float, True),
            # 512 outputs are too few, even for 32-bit rows of 32.
            ((16384, 16, 32), torch.float, False),
            # narrower rows
            ((8192, 32, 32), torch.bfloat16, False),
            ((8192, 64, 16), torch.float, False),
        ),
    )
    def test_row_groups_size_thresholds(self, shape, dtype, fused):
        # Pairs at row_groups_profitable's minimums fuse. Below one of them,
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
        # The unsplit full reduction's epilogue has no loops. Checking the pair
        # for row groups treats its load of s as a broadcast, either side first.
        def f(x, s):
            full, outer = x.sum() * s, x.sum(0)
            return (full, outer) if full_first else (outer, full)

        x = torch.randn(64, 128, device=GPU_TYPE)
        s = torch.tensor(2.0, device=GPU_TYPE)
        self.check_row_groups(f, (x, s), 0)

    @inductor_config.patch("split_reductions", False)
    def test_row_groups_norm_bwd_with_loop_free_loss(self):
        # A scalar loss over the pair's inputs, as in training, leaves it fused.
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
        # MixOrderReduction.can_fuse asks the gate for this device.
        enabled, device = MixOrderReduction.row_groups_enabled, torch.device(GPU_TYPE)
        x, dy = (torch.randn(8192, 16, 128, device=GPU_TYPE) for _ in range(2))
        w = torch.randn(16, 128, device=GPU_TYPE)
        with mock.patch.object(
            MixOrderReduction, "row_groups_enabled", wraps=enabled
        ) as gate:
            self.check_numeric(_row_groups_norm_bwd, (x, w, dy))
        gate.assert_called_with(device)
        self.assertEqual(metrics.codegen_mix_order_reduction, int(enabled(device)))


def _run_scaled_sums(x, scale, x_view=(8, 128), scale_view=None):
    """Scale x by one value per run and return its row and column sums."""
    # By default, a run is x_view[-1] columns.
    scale_view = scale_view or (*x_view[:-1], 1)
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
        "triton.mix_order_reduction_run_loads": True,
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
        (kernel,) = [k for k in code.split("@triton.jit") if re.search(arange, k)]
        (run_index,) = re.findall(arange, kernel)
        # The scale is loaded once, at the run index, and then expanded.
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
        self.assertNotRegex(code, r"tmp\d+ = tl\.arange\(")

    def test_index_forms(self):
        # The scale index uses r0 // 512 and (r0 // 128) % 2, so runs are 128 long.
        f = functools.partial(
            _run_scaled_sums, x_view=(2, 2, 2, 128), scale_view=(2, 1, 2, 1)
        )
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
        args = self.inputs(1024, (8,), dtype)
        code = self.compile(_run_scaled_sums, args, exact=True)
        if dtype == torch.float32:
            self.assert_run_load(code, runs=8, run=128, block="1")
        else:
            self.assert_gather(code, run=128)

    @parametrize(
        "dtype,upcast,min_run",
        (
            # BF16 is upcast to FP32 before the expansion, so runs of 8 qualify.
            (torch.bfloat16, True, 8),
            # These are expanded in a type narrower than 32 bits and need runs of 16.
            (torch.bfloat16, False, 16),
            (torch.float16, False, 16),
            (torch.int8, True, 16),
            (torch.bool, True, 16),
            (torch.int16, True, 16),
        ),
    )
    @parametrize("shorter", (True, False))
    def test_min_run(self, dtype, upcast, min_run, shorter):
        run = min_run // 2 if shorter else min_run
        f = functools.partial(_run_scaled_sums, x_view=(1024 // run, run))
        x, scale = self.inputs(1024, (32769, 1024 // run))
        with inductor_config.patch("triton.codegen_upcast_to_fp32", upcast):
            code = self.compile(f, (x, scale.to(dtype)), exact=True)
        if shorter:
            self.assert_gather(code, run=run)
        else:
            self.assert_run_load(code, runs=1024 // run, run=run)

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

    def test_dynamic_rows(self):
        x, scale = self.inputs(1024, (8193, 8), rows=8193)
        torch._dynamo.mark_dynamic(x, 0)
        torch._dynamo.mark_dynamic(scale, 0)
        code = self.compile(_run_scaled_sums, (x, scale), exact=True)
        self.assert_run_load(code, runs=8, run=128)

    def test_masked_row_keeps_gather(self):
        # A 768-wide row fills part of a 1024 block, so loads need the reduction mask.
        f = functools.partial(_run_scaled_sums, x_view=(6, 128))
        code = self.compile(f, self.inputs(768, (32769, 6)), exact=True)
        self.assert_gather(code, run=128)

    def test_masked_scale_keeps_gather(self):
        # Padding and slicing the scale masks its load.
        def f(x, scale):
            return _run_scaled_sums(x, F.pad(scale, (0, 1))[:, :8])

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
        f = functools.partial(_run_scaled_sums, x_view=(width // 128, 128))
        args = self.inputs(width, (4097, width // 128), rows=4097)
        code = self.compile(f, args, exact=True)
        if width <= _RUN_LOAD_MAX_WIDTH:
            self.assert_run_load(code, runs=width // 128, run=128)
        else:
            self.assert_gather(code, run=128)

    def test_plain_persistent_keeps_gather(self):
        def f(x, scale):
            return _run_scaled_sums(x, scale, (8, 8))[0]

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
        # Only the ATen finalize autotunes the split size, so only it reaches the
        # fixed-config skip.
        with (
            _aten_finalize(),
            V.set_choices_handler(
                _FixedMixOrderChoices({"XBLOCK": 1, "NUM_STAGES": 1})
            ),
            inductor_config.patch(
                {
                    "triton.use_tensor_descriptor": use_tensor_descriptor,
                    "assume_aligned_inputs": use_tensor_descriptor,
                }
            ),
            patch.object(
                CoordescTuner,
                "autotune_single_field",
                wraps=CoordescTuner.autotune_single_field,
            ) as autotune,
        ):
            actual = torch.compile(f)(x)

        self.assertEqual(actual, expected)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        self.assertEqual(autotune.call_count, 0)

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
    @parametrize("aten_finalize", (False, True))
    @parametrize("enable_host_side_tma", (False, True))
    @parametrize("num_stages", (1, 2))
    def test_fixed_config_tma_requires_single_stage(
        self, device, num_stages, enable_host_side_tma, aten_finalize
    ):
        if not _supports_tensor_descriptors(device):
            self.skipTest("requires tensor descriptor support")

        def f(x, y):
            return x.sum(dim=1), (x + y).float().sum(dim=0)

        x = torch.zeros((40960, 128), dtype=torch.bfloat16, device=device)
        y = torch.ones_like(x)
        expected = f(x, y)
        counters.clear()
        with (
            V.set_choices_handler(
                _FixedMixOrderChoices({"XBLOCK": 8, "NUM_STAGES": num_stages})
            ),
            inductor_config.patch("triton.enable_host_side_tma", enable_host_side_tma),
        ):
            actual, (kernel,) = run_and_get_mix_order_kernels(
                torch.compile(f), x, y, aten_finalize=aten_finalize
            )

        self.assertEqual(actual, expected)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        self.assertEqual(
            counters["inductor"]["mix_order_sched_finalize"], int(not aten_finalize)
        )
        if enable_host_side_tma:
            self.assertIn("host_tma_descriptor_args", kernel)
            if num_stages == 1:
                self.assertIn("'uses_device_tma': True", kernel)
            else:
                self.assertNotIn("'uses_device_tma': True", kernel)
        elif num_stages == 1:
            FileCheck().check("'uses_device_tma': True").run(kernel)
        else:
            FileCheck().check_not("'uses_tma': True").run(kernel)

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
    @parametrize("aten_finalize", (False, True))
    def test_fixed_multistage_host_tma_reduction_store(self, device, aten_finalize):
        if not _supports_tensor_descriptors(device):
            self.skipTest("requires tensor descriptor support")

        def f(x):
            y = x.float()
            return y.sum(dim=1), y.sum(dim=0)

        x = torch.ones((40960, 128), dtype=torch.bool, device=device)
        expected = f(x)
        counters.clear()
        with V.set_choices_handler(
            _FixedMixOrderChoices({"XBLOCK": 8, "NUM_STAGES": 2})
        ):
            actual, (kernel,) = run_and_get_mix_order_kernels(
                torch.compile(f), x, aten_finalize=aten_finalize
            )

        self.assertEqual(actual, expected)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        self.assertEqual(
            counters["inductor"]["mix_order_sched_finalize"], int(not aten_finalize)
        )
        self.assertIn("host_tma_descriptor_args", kernel)
        self.assertNotIn("tl.make_tensor_descriptor", kernel)
        self.assertNotIn("'uses_device_tma': True", kernel)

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
    @parametrize("aten_finalize", (False, True))
    @parametrize("enable_host_side_tma", (False, True))
    def test_removed_reduction_store_drops_tma_metadata(
        self, device, enable_host_side_tma, aten_finalize
    ):
        if not _supports_tensor_descriptors(device):
            self.skipTest("requires tensor descriptor support")

        def f(x):
            y = x.float()
            return y.sum(dim=1) > 0, y.sum(dim=0)

        x = torch.ones((40960, 128), dtype=torch.bool, device=device)
        expected = f(x)
        counters.clear()
        with inductor_config.patch("triton.enable_host_side_tma", enable_host_side_tma):
            actual, (kernel,) = run_and_get_mix_order_kernels(
                torch.compile(f), x, aten_finalize=aten_finalize
            )

        self.assertEqual(actual, expected)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        self.assertEqual(
            counters["inductor"]["mix_order_sched_finalize"], int(not aten_finalize)
        )
        self.assertNotIn("tl.make_tensor_descriptor", kernel)
        self.assertNotIn("'uses_tma': True", kernel)
        self.assertNotIn("'tma_min_block_sizes':", kernel)
        self.assertNotIn("host_tma_descriptor_args", kernel)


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
        device = DeviceProperties(type="cpu", index=0, multi_processor_count=1, cc=0)

        def gen_configs(rnumel, rsplit_size, row_groups):
            meta = {"RSPLIT_SIZE": rsplit_size, "mix_order_row_groups": row_groups}
            configs = persistent_reduction(
                {"x": 4096, "r0_": rnumel},
                triton_meta={"device": device},
                inductor_meta=meta,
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
            # A 16 x 256 tile has 4096 elements.
            (256, 64, [8]),
            (512, 64, []),
            # 16 does not divide RSPLIT_SIZE.
            (128, 8, [8]),
        )
        for rnumel, rsplit_size, steps in cases:
            with self.subTest(rnumel=rnumel, rsplit_size=rsplit_size):
                base = gen_configs(rnumel, rsplit_size, None)
                configs = gen_configs(rnumel, rsplit_size, 16)
                self.assertEqual(configs[: len(base)], base)
                self.assertEqual(configs[len(base) :], [(s, 1, 2) for s in steps])

    @inductor_config.patch("triton.mix_order_reduction", True)
    def test_fuse_with_keeps_split_size(self):
        def mix_node(split_size):
            node = FusedMixOrderReductions.__new__(FusedMixOrderReductions)
            node.node1, node.node2, node.scheduler = (
                mock.Mock(),
                mock.Mock(),
                mock.Mock(),
            )
            node.mix_order_split_size = split_size
            node.row_groups = 1
            return node

        with (
            patch.object(
                FusedMixOrderReductions, "__init__", return_value=None
            ) as init,
            patch.object(FusedMixOrderReductions, "_can_join", return_value=True),
        ):
            mix_node(64).fuse_with(mock.Mock())
            self.assertEqual(init.call_args.kwargs["split_size"], 64)
            with self.assertRaisesRegex(
                AssertionError, "different finalize split sizes"
            ):
                mix_node(64).fuse_with(mix_node(32))
        with (
            patch.object(
                FusedMixOrderReductions, "has_strict_reduction", return_value=False
            ),
            inductor_config.patch("triton.mix_order_reduction_max_reads", 0),
        ):
            self.assertFalse(mix_node(64).can_fuse_with(mix_node(32)))

    def test_chunked_configs(self):
        # Steps of XBLOCK rows that divide RSPLIT_SIZE, over at most as many columns
        # as the size hint.
        device = DeviceProperties(type="cpu", index=0, multi_processor_count=1, cc=0)
        cases = (
            # r0_ size hint, RSPLIT_SIZE, (XBLOCK, R0_BLOCK, num_warps) of each config
            (16384, 16, [(2, 1024, 4), (4, 1024, 4), (2, 2048, 8)]),
            (16384, 2, [(2, 1024, 4), (2, 2048, 8)]),
            (1024, 16, [(2, 1024, 4), (4, 1024, 4), (2, 1024, 8)]),
        )
        for rnumel, rsplit_size, expected in cases:
            with self.subTest(rnumel=rnumel, rsplit_size=rsplit_size):
                configs = reduction(
                    {"x": 16384, "r0_": rnumel},
                    triton_meta={"device": device, "signature": {}},
                    inductor_meta={"RSPLIT_SIZE": rsplit_size},
                    return_configs=True,
                )
                self.assertEqual(
                    [
                        (c.kwargs["XBLOCK"], c.kwargs["R0_BLOCK"], c.num_warps)
                        for c in configs
                    ],
                    expected,
                )
                for c in configs:
                    self.assertEqual(c.kwargs["RSPLIT_SIZE"], rsplit_size)
                    self.assertEqual(c.kwargs["NUM_STAGES"], 1)

    def test_chunked_extra_config_xblock(self):
        # As in persistent mix-order kernels, tiles have at most
        # TRITON_MAX_MIX_ORDER_XBLOCK rows, also for extra configs.
        device = DeviceProperties(type="cpu", index=0, multi_processor_count=1, cc=0)
        extra = {"XBLOCK": 64, "R0_BLOCK": 128, "num_warps": 2, "num_stages": 3}
        configs = reduction(
            {"x": 16384, "r0_": 16384},
            triton_meta={"device": device, "signature": {}},
            inductor_meta={"RSPLIT_SIZE": 128, "extra_autotune_configs": [extra]},
            return_configs=True,
        )
        self.assertIn(
            (TRITON_MAX_MIX_ORDER_XBLOCK, 128, 2, 1),
            [
                (
                    c.kwargs["XBLOCK"],
                    c.kwargs["R0_BLOCK"],
                    c.num_warps,
                    c.kwargs["NUM_STAGES"],
                )
                for c in configs
            ],
        )

    def test_chunked_extra_config_launch_check_after_clamp(self):
        # 512 x 4096 is over TRITON_MAX_TENSOR_NUMEL, but the kernel runs tiles of
        # TRITON_MAX_MIX_ORDER_XBLOCK x 4096, so the extra config is kept.
        device = DeviceProperties(type="cpu", index=0, multi_processor_count=1, cc=0)
        extra = {"XBLOCK": 512, "R0_BLOCK": 4096, "num_warps": 8, "num_stages": 1}
        configs = reduction(
            {"x": 8192, "r0_": 4096},
            triton_meta={"device": device, "signature": {}},
            inductor_meta={"RSPLIT_SIZE": 128, "extra_autotune_configs": [extra]},
            return_configs=True,
        )
        self.assertIn(
            (TRITON_MAX_MIX_ORDER_XBLOCK, 4096, 8),
            [(c.kwargs["XBLOCK"], c.kwargs["R0_BLOCK"], c.num_warps) for c in configs],
        )

    def test_chunked_configs_through_extra_configs(self):
        # The built-in configs go through _add_extra_autotune_configs with the extra
        # ones, as in other reductions, so the configs that it returns for a rule
        # with replace set (here only the extra one) are all that the kernel gets.
        device = DeviceProperties(type="cpu", index=0, multi_processor_count=1, cc=0)
        size_hints = {"x": 16384, "r0_": 16384}
        extra = triton_config_reduction(size_hints, 64, 128, num_warps=2)
        given = []

        def extra_only(configs, size_hints, inductor_meta):
            given.extend(configs)
            return [extra]

        with patch(
            "torch._inductor.runtime.triton_heuristics._add_extra_autotune_configs",
            extra_only,
        ):
            configs = reduction(
                size_hints,
                triton_meta={"device": device, "signature": {}},
                inductor_meta={"RSPLIT_SIZE": 128},
                return_configs=True,
            )
        self.assertEqual(len(given), 3)
        self.assertEqual(
            [(c.kwargs["XBLOCK"], c.kwargs["R0_BLOCK"], c.num_warps) for c in configs],
            [(TRITON_MAX_MIX_ORDER_XBLOCK, 128, 2)],
        )
        self.assertEqual(configs[0].kwargs["RSPLIT_SIZE"], 128)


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
        "triton.mix_order_reduction_finalize_pass": True,
        "triton.mix_order_reduction_finalize_combo_kernels": True,
    }
)
@instantiate_parametrized_tests
class MixOrderReductionFinalizeTest(TestBase):
    def _require_split_column_sums(self):
        # Inductor splits only column sums with fewer than 64 * num_SMs outputs.
        if self._num_sm() <= 8:
            self.skipTest("too few SMs to split column sums of 512 outputs")

    def _check_norm_bwd(self, kind, cols, split_reductions, dynamic):
        fwd = _norm_fwd(kind)
        x = torch.randn(16384, cols, device=GPU_TYPE, dtype=torch.bfloat16)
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
        return codes[-1]

    def _check_grads(self, f, args, dynamic=False):
        _check_compiled_grads(self, f, args, dynamic=dynamic)

    @parametrize("kind", ["rms", "modulated_ln"])
    @parametrize("split_reductions", [True, False])
    @parametrize("dynamic", [False, True])
    # Graph partition reads the IR of the partials buffers, whose layouts the pass
    # changes to [nsplit, ...].
    @inductor_config.patch("graph_partition", True)
    def test_norm_bwd(self, kind, split_reductions, dynamic):
        if split_reductions:
            self._require_split_column_sums()
        self._check_norm_bwd(kind, 512, split_reductions, dynamic)
        # Without split reductions, the pass adds the second stages itself.
        new_stages = counters["inductor"]["mix_order_sched_finalize_new_stage"]
        self.assertEqual(new_stages > 0, not split_reductions)

    # The bf16 16384 x 12288 backward peaks at about 5.6 GiB.
    @largeTensorTest("8GB", device=GPU_TYPE, inductor=True)
    def test_wide_norm_bwd(self):
        # Inductor does not split reductions with at least num_SMs * 64 outputs, so
        # these column sums reach mix-order unsplit even with split_reductions.
        # Mix-order reduction takes at most 16384 columns.
        cols = max(12288, self._num_sm() * 64)
        if cols > 16384:
            self.skipTest(f"Inductor splits column sums narrower than {cols}")
        self._check_norm_bwd("modulated_ln", cols, True, False)
        self.assertEqual(
            counters["inductor"]["mix_order_sched_finalize_new_stage"],
            _NORM_ACCUMULATORS["modulated_ln"],
        )

    @parametrize("split_reductions", [True, False])
    @parametrize("loop_ordering_after_fusion", [False, True])
    def test_finalize_kernel_metadata(
        self, split_reductions, loop_ordering_after_fusion
    ):
        if split_reductions:
            self._require_split_column_sums()
        rows, cols = 16384, 512
        headers = {}
        for combo in (True, False):
            torch._dynamo.reset()
            metrics.reset()
            with inductor_config.patch(
                {
                    "loop_ordering_after_fusion": loop_ordering_after_fusion,
                    "triton.mix_order_reduction_finalize_combo_kernels": combo,
                }
            ):
                code = self._check_norm_bwd("ln", cols, split_reductions, False)
            launches = [
                line.split(".run(")[0].strip()
                for line in code.split("def call(")[-1].splitlines()
                if ".run(" in line
            ]
            self.assertEqual(
                counters["inductor"]["mix_order_sched_finalize_combo"], int(combo)
            )
            for finalize in launches[1:]:
                self.assertTrue(
                    finalize.startswith("triton_red_fused_native_layer_norm"), finalize
                )
            headers[combo] = [
                code[: code.index(f"def {name}(")].rsplit("# kernel path:", 1)[1]
                for name in launches[1:]
            ]
        # After the mix-order kernel, the dw and db finalizes run as one combo
        # kernel, whose comment names its source nodes but has no graph fragment.
        (header,) = headers[True]
        self.assertIn("# Topologically Sorted Source Nodes: [", header)
        self.assertNotIn("Graph fragment", header)
        # As separate kernels, each finalize reads its partials buffer, with the
        # layout that the pass gave it.
        nsplit = rows // self._heuristic_split_size(rows)
        self.assertEqual(len(headers[False]), 2)
        for header in headers[False]:
            self.assertIn(f'Tensor "f32[{nsplit}, {cols}][{cols}, 1]', header)

    @parametrize("split_reductions", [True, False])
    @inductor_config.patch("reorder_for_peak_memory", False)
    def test_finalize_schedule_order(self, split_reductions):
        # Each finalize runs right after its mix-order kernel, so that the partial
        # sums are freed before the matmul and the next norm layer. The other nodes
        # keep the order from fusion, here changed after fuse_nodes. The redo of
        # fusion in the pass also calls fuse_nodes, but on nodes without matmuls.
        if split_reductions:
            self._require_split_column_sums()

        def f(x, w1, b1, m, w2, b2):
            h = F.layer_norm(x, x.shape[-1:], w1, b1) @ m
            return F.layer_norm(h, h.shape[-1:], w2, b2)

        schedules = []
        matmul_orders = []
        fuse_nodes = Scheduler.fuse_nodes
        finalize = Scheduler.finalize_mix_order_reductions

        def swap_backward_matmuls(scheduler, nodes):
            nodes = fuse_nodes(scheduler, nodes)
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
                    if isinstance(node, ForeachKernelSchedulerNode)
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
                split_reductions=split_reductions, force_disable_caches=True
            ),
            patch.object(Scheduler, "fuse_nodes", swap_backward_matmuls),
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

    @parametrize("combo_kernels,num_combos", [(True, 2), (False, 0)])
    @inductor_config.patch("combo_kernel_max_num_nodes", 2)
    def test_finalize_combo_kernel_max_num_nodes(self, combo_kernels, num_combos):
        # Four column sums. At most two per combo kernel: the mix-order kernel and
        # two finalize combo kernels. No combo kernels: four finalize kernels.
        self._require_split_column_sums()
        with inductor_config.patch(
            "triton.mix_order_reduction_finalize_combo_kernels", combo_kernels
        ):
            code = self._check_norm_bwd("modulated_ln", 512, True, False)
        launches = [
            line for line in code.split("def call(")[-1].splitlines() if ".run(" in line
        ]
        self.assertEqual(len(launches), 1 + 4 - num_combos, launches)
        self.assertEqual(
            counters["inductor"]["mix_order_sched_finalize_combo"], num_combos
        )

    @inductor_config.patch(split_reductions=False, force_disable_caches=True)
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

    @parametrize("graph", ["matmul", "rms_norm_bwd"])
    @torch._functorch.config.patch(donated_buffer=True)
    @inductor_config.patch(split_reductions=False, force_disable_caches=True)
    def test_finalize_first_stage_takes_over_buffer_users(self, graph):
        # The column reduction reads the matmul output y, or in the RMSNorm
        # backward a saved forward activation, which is a donated buffer. After the
        # pass, its new first stage reads the buffer instead, and the users of the
        # buffer say so.
        users = []
        finalize = Scheduler.finalize_mix_order_reductions

        def record(scheduler):
            finalize(scheduler)
            bufs = {**scheduler.name_to_buf, **scheduler.name_to_donated_buffer}
            for name in scheduler.mix_order_partials_buffers:
                partials = scheduler.name_to_buf[name]
                first = partials.defining_op
                (column,) = (use.node for use in partials.users)
                for dep in first.read_writes.reads:
                    if dep.name in bufs:
                        buf_users = [use.node for use in bufs[dep.name].users]
                        donated = dep.name in scheduler.name_to_donated_buffer
                        users.append((donated, first in buf_users, column in buf_users))

        counters.clear()
        with patch.object(Scheduler, "finalize_mix_order_reductions", record):
            if graph == "matmul":
                a = torch.randn(16384, 64, device=GPU_TYPE)
                b = torch.randn(64, 512, device=GPU_TYPE)

                def f(a, b):
                    y = a @ b
                    return y.sum(dim=1), y.sum(dim=0)

                torch.testing.assert_close(
                    torch.compile(f)(a, b), f(a, b), atol=1e-2, rtol=1e-3
                )
            else:
                x = torch.randn(16384, 512, device=GPU_TYPE, requires_grad=True)
                w = torch.randn(512, device=GPU_TYPE, requires_grad=True)
                torch.compile(F.rms_norm)(x, (512,), w).sum().backward()
                act = [x.grad, w.grad]
                x.grad = w.grad = None
                F.rms_norm(x, (512,), w).sum().backward()
                torch.testing.assert_close(act, [x.grad, w.grad], atol=1e-2, rtol=1e-3)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize_new_stage"], 1)
        expected = (graph == "rms_norm_bwd", True, False)
        self.assertIn(expected, users)
        self.assertTrue(all(u[1:] == (True, False) for u in users), users)

    @parametrize("autotune", ["default", "benchmark", "synthetic"])
    @inductor_config.patch(split_reductions=False, force_disable_caches=True)
    def test_finalize_combo_kernel_indirect_consumer(self, autotune):
        # The first finalize has a fused consumer that gathers by index. When combo
        # kernels autotune on synthetic inputs, which can hold out-of-bounds
        # indices, it stays out of the combo kernel, as in combinable_nodes. The
        # other two finalizes still share one. benchmark_combo_kernel uses synthetic
        # inputs only in the speedup check, which finalize combo kernels skip.
        synthetic_autotune = autotune == "synthetic"

        def f(x, table, idx):
            return (
                x.sum(dim=1),
                x.sum(dim=0) + table[idx],
                (x * x).sum(dim=0),
                x.abs().sum(dim=0),
            )

        from torch._inductor.codegen.simd import SIMDScheduling

        combos = []
        autotuned = []
        finalize = Scheduler.finalize_mix_order_reductions
        autotune_compile_time = SIMDScheduling._autotune_subkernels_compile_time

        def record(scheduler):
            finalize(scheduler)
            combo_nodes = [
                node
                for node in scheduler.nodes
                if isinstance(node, ForeachKernelSchedulerNode)
            ]
            combos.extend(
                sorted(
                    ForeachKernelSchedulerNode.has_indirect_indexing(sub)
                    for sub in node.snodes
                )
                for node in combo_nodes
            )

        def record_autotune(scheduling, group, node_schedule_map):
            autotuned.append(len(group))
            return autotune_compile_time(scheduling, group, node_schedule_map)

        configs = {
            "combo_kernel_per_subkernel_blocks": synthetic_autotune,
            "combo_kernel_compile_time_autotune": synthetic_autotune,
            "benchmark_combo_kernel": autotune == "benchmark",
        }
        with inductor_config.patch(configs):
            per_subkernel_blocks = inductor_config.combo_kernel_per_subkernel_blocks
            if (
                ForeachKernelSchedulerNode.autotunes_with_synthetic_inputs(
                    enable_autotune=inductor_config.combo_kernels_autotune > 0,
                    per_subkernel_blocks=per_subkernel_blocks,
                )
                != synthetic_autotune
            ):
                self.skipTest(
                    "deterministic mode or TORCHINDUCTOR_COMBO_KERNEL_COMPILE_TIME_"
                    "AUTOTUNE overrides the combo-kernel autotune configs"
                )
        x = torch.randn(32768, 512, device=GPU_TYPE)
        table = torch.randn(1000, device=GPU_TYPE)
        idx = torch.randint(0, 1000, (512,), device=GPU_TYPE)
        counters.clear()
        with (
            inductor_config.patch(configs),
            patch.object(Scheduler, "finalize_mix_order_reductions", record),
            patch.object(
                SIMDScheduling, "_autotune_subkernels_compile_time", record_autotune
            ),
        ):
            act = torch.compile(f)(x, table, idx)
        torch.testing.assert_close(act, f(x, table, idx), atol=1e-2, rtol=1e-3)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 3)
        # Codegen autotunes the sub-kernels of the combo kernel on synthetic inputs.
        self.assertEqual(autotuned, [2] if synthetic_autotune else [])
        self.assertEqual(
            combos,
            [[False, False]] if synthetic_autotune else [[False, False, True]],
        )

    @inductor_config.patch(
        {"triton.mix_order_reduction_split_size": 16, "force_disable_caches": True}
    )
    def test_finalize_combo_kernel_groups_independent_finalizes(self):
        # Fusion puts c * a.amax() with the finalize of c, which then depends on the
        # finalize of a through the amax. The finalizes of b and c are independent,
        # so they still share a combo kernel, and the finalize of a stays separate.
        self._require_split_column_sums()

        def f(x, g):
            t = x * g
            a = t.sum(0)
            c = (t * 3).sum(0)
            return t.sum(1), a, (t * 2).sum(0), c * a.amax()

        combos = []
        finalize = Scheduler.finalize_mix_order_reductions

        def record(scheduler):
            finalize(scheduler)
            combos.extend(
                sorted(len(container.get_nodes()) for container in node.snodes)
                for node in scheduler.nodes
                if isinstance(node, ForeachKernelSchedulerNode)
            )

        args = [torch.randn(16384, 512, device=GPU_TYPE) for _ in range(2)]
        counters.clear()
        with patch.object(Scheduler, "finalize_mix_order_reductions", record):
            act = torch.compile(f)(*args)
        torch.testing.assert_close(act, f(*args), atol=1e-2, rtol=1e-2)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 3)
        # The finalize of b alone, and that of c fused with c * a.amax().
        self.assertEqual(combos, [[1, 2]])

    @parametrize("cycle_check", [True, False])
    @inductor_config.patch(
        {"triton.mix_order_reduction_split_size": 16, "force_disable_caches": True}
    )
    def test_finalize_combo_kernels_cross_dependencies(self, cycle_check):
        # Fusion puts a * d.amax() with the finalize of a, and c * b.amax() with
        # that of c. The grouping must hold for any order of the finalizes; this
        # test gives it the order of the column sums in f. The finalizes of a and
        # b then share a combo kernel, and those of c and d cannot share another:
        # c needs that combo kernel through b, which needs d through a. Without
        # the cycle check of the grouping, they do, and the order check of the
        # pass raises.
        self._require_split_column_sums()

        def f(x, g):
            t = x * g
            a = t.sum(0)
            b = (t * 2).sum(0)
            c = (t * 3).sum(0)
            d = (t * 4).sum(0)
            return t.sum(1), a * d.amax(), b, c * b.amax(), d

        def column(container):
            (reduction,) = (n for n in container.get_nodes() if n.is_reduction())
            return min(o.name for o in reduction.node.get_origins() if "sum" in o.name)

        combo_safe_nodes = ForeachKernelSchedulerNode.combo_safe_nodes.__func__

        columns = []

        def in_source_order(cls, nodes, **kwargs):
            ordered = sorted(combo_safe_nodes(cls, nodes, **kwargs), key=column)
            columns[:] = map(column, ordered)
            return ordered

        combos = []
        finalize = Scheduler.finalize_mix_order_reductions

        def record(scheduler):
            finalize(scheduler)
            combos.extend(
                sorted(column(container) for container in node.snodes)
                for node in scheduler.nodes
                if isinstance(node, ForeachKernelSchedulerNode)
            )

        collect = Scheduler._collect_combo_members_from_schedule

        def collect_without_cycle_check(scheduler, *args, **kwargs):
            with patch.object(
                scheduler, "will_fusion_create_cycle", return_value=False
            ):
                return collect(scheduler, *args, **kwargs)

        args = [torch.randn(16384, 512, device=GPU_TYPE) for _ in range(2)]
        counters.clear()
        with (
            patch.object(
                ForeachKernelSchedulerNode,
                "combo_safe_nodes",
                classmethod(in_source_order),
            ),
            patch.object(Scheduler, "finalize_mix_order_reductions", record),
            contextlib.nullcontext()
            if cycle_check
            else patch.object(
                Scheduler,
                "_collect_combo_members_from_schedule",
                collect_without_cycle_check,
            ),
        ):
            if not cycle_check:
                with self.assertRaisesRegex(
                    InductorError, "finalize pass made a cycle"
                ):
                    torch.compile(f)(*args)
                return
            act = torch.compile(f)(*args)
        torch.testing.assert_close(act, f(*args), atol=1e-2, rtol=1e-2)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 4)
        # The combo kernel holds the finalizes of a and b, the first two in order.
        self.assertEqual(len(columns), 4)
        self.assertEqual(combos, [sorted(columns[:2])])

    # In the tests below, fusion puts a split column sum's second stage in one
    # kernel with nodes that iterate its old reduction size, and the pass changes
    # that size to nsplit. Unless noted, these nodes then no longer fit in one
    # kernel. Split size 16 makes nsplit = rows / 16 larger than any split factor
    # (at most rows / 128).

    @parametrize("weight_dims", [1, 2])
    @inductor_config.patch("triton.mix_order_reduction_split_size", 16)
    def test_finalize_param_shared_with_other_output(self, weight_dims):
        # dw adds the column sum of the norm and the column sum of h * w.
        self._require_split_column_sums()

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

    @inductor_config.patch("triton.mix_order_reduction_split_size", 16)
    def test_finalize_tied_norm_with_bias(self):
        # dw and db each add the column sums of the two applications of the norm.
        self._require_split_column_sums()

        def norm(x, w, b):
            xf = x.float()
            y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
            return y.to(x.dtype) * w + b

        def f(x, w, b):
            return (F.gelu(norm(norm(x, w, b), w, b)),)

        x = torch.randn(
            16384, 512, device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True
        )
        w = (torch.randn(512, device=GPU_TYPE) * 0.1 + 1).requires_grad_()
        b = (torch.randn(512, device=GPU_TYPE) * 0.1).requires_grad_()
        self._check_grads(f, [x, w, b])
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 2)
        self.assertGreater(
            counters["inductor"]["mix_order_sched_finalize_fusions_undone"], 0
        )

    @parametrize("dynamic", [False, True])
    @inductor_config.patch(
        {"triton.mix_order_reduction_split_size": 16, "force_disable_caches": True}
    )
    def test_finalize_norms_share_params(self, dynamic):
        # Two mix-order reductions write the column sums that dw and db add, and
        # fusion first puts the second stages of both in one kernel. After the
        # pass, the peak-memory fusion heuristic keeps them apart: their partials
        # buffers have the same size, so unfused, one could reuse the memory of the
        # other. Without that heuristic, static shapes give all second stages the
        # same nsplit, and they still fit in one kernel. With dynamic shapes, the
        # two nsplit are different symbols.
        self._require_split_column_sums()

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
        self.assertEqual(
            counters["inductor"]["mix_order_sched_finalize_fusions_undone"], 2
        )

        torch._dynamo.reset()
        with patch(
            "torch._inductor.scheduler.Scheduler.can_fusion_increase_peak_memory",
            return_value=False,
        ):
            self._check_grads(f, args, dynamic=dynamic)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 4)
        undone = counters["inductor"]["mix_order_sched_finalize_fusions_undone"]
        if dynamic:
            self.assertGreater(undone, 0)
        else:
            self.assertEqual(undone, 0)

    @parametrize("split_reductions", [True, False])
    @inductor_config.patch(force_disable_caches=True)
    def test_finalize_partials_buffers_need_split_size(self, split_reductions):
        # Without its split size, codegen would give the mix-order reduction the
        # ATen finalize, which cannot read the partials buffers of the pass.
        if split_reductions:
            self._require_split_column_sums()
        finalize = torch._inductor.scheduler.Scheduler.finalize_mix_order_reductions

        def drop_split_size(scheduler):
            finalize(scheduler)
            for node in scheduler.nodes:
                if isinstance(node, FusedMixOrderReductions):
                    node.mix_order_split_size = None

        x = torch.randn(16384, 512, device=GPU_TYPE)
        with (
            inductor_config.patch(split_reductions=split_reductions),
            patch(
                "torch._inductor.scheduler.Scheduler.finalize_mix_order_reductions",
                drop_split_size,
            ),
            self.assertRaisesRegex(
                InductorError, "is a partials buffer of a scheduled"
            ),
        ):
            torch.compile(lambda x: (x.sum(dim=1), x.sum(dim=0)))(x)

    @parametrize("split_reductions", [True, False])
    @parametrize("declared", [False, True])
    @inductor_config.patch(force_disable_caches=True)
    def test_finalize_needs_partials_feature(self, declared, split_reductions):
        # Without BackendFeature.MIX_ORDER_REDUCTION_PARTIALS, the mix-order kernel
        # stays and keeps the ATen finalize, on both paths.
        if split_reductions:
            self._require_split_column_sums()
        features = OrderedSet(TritonScheduling.backend_features)
        if not declared:
            features.discard(BackendFeature.MIX_ORDER_REDUCTION_PARTIALS)
        x = torch.randn(16384, 512, device=GPU_TYPE)
        counters.clear()
        with (
            inductor_config.patch(split_reductions=split_reductions),
            patch.object(TritonScheduling, "backend_features", features),
        ):
            act = torch.compile(lambda x: (x.sum(dim=1), x.sum(dim=0)))(x)
        torch.testing.assert_close(
            act, (x.sum(dim=1), x.sum(dim=0)), atol=1e-2, rtol=1e-3
        )
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        self.assertEqual(
            counters["inductor"]["mix_order_sched_finalize"], int(declared)
        )
        new_stages = counters["inductor"]["mix_order_sched_finalize_new_stage"]
        self.assertEqual(new_stages > 0, declared and not split_reductions)

    @inductor_config.patch(force_disable_caches=True)
    def test_finalize_drops_stale_fusion_reuse_keys(self):
        # Fusion memoizes the reuse key of each buffer, which includes its size.
        # The pass resizes the partials buffers, so _redo_fusion must not use the
        # keys of their old layouts.
        self._require_split_column_sums()
        from torch._inductor.codegen.wrapper import buffer_reuse_key

        finalize = torch._inductor.scheduler.Scheduler.finalize_mix_order_reductions
        keys = []

        def check_keys(scheduler):
            for node in scheduler.nodes:
                for leaf in node.get_nodes():
                    scheduler._single_user_read_reuse_keys(leaf)
            old_keys = dict(scheduler._fusion_reuse_keys)
            finalize(scheduler)
            for name in scheduler.mix_order_partials_buffers:
                key = buffer_reuse_key(scheduler.name_to_buf[name].node)
                cached = scheduler._fusion_reuse_keys.get(name, key)
                keys.append((old_keys.get(name), cached, key))

        x = torch.randn(16384, 512, device=GPU_TYPE)
        counters.clear()
        with patch(
            "torch._inductor.scheduler.Scheduler.finalize_mix_order_reductions",
            check_keys,
        ):
            torch.compile(lambda x: (x.sum(dim=1), x.sum(dim=0)))(x)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 1)
        ((old_key, cached, key),) = keys
        # The partials buffer had a key before the pass, and the resize changed it.
        self.assertIsNotNone(old_key)
        self.assertNotEqual(old_key, key)
        self.assertEqual(cached, key)

    @inductor_config.patch(force_disable_caches=True)
    def test_finalize_clears_node_caches(self):
        # The pass clears the cached results of the nodes whose IR it changes and of
        # their containers, also those of a cache_on_self method that it does not
        # know (here `probe`, added to BaseSchedulerNode). The names stay cached.
        self._require_split_column_sums()
        finalize = torch._inductor.scheduler.Scheduler.finalize_mix_order_reductions
        checked = []

        def probe(self):
            return object()

        def check_caches(scheduler):
            nodes = {}
            for node in scheduler.nodes:
                if isinstance(node, FusedMixOrderReductions):
                    firsts = [n for n in node.node2.get_nodes() if n.is_reduction()]
                    seconds = [n._split_second_stage() for n in firsts]
                    for n in (node, node.node2, *firsts, *seconds):
                        nodes[id(n)] = n
            old = [(n, n.probe(), n.get_buffer_names()) for n in nodes.values()]
            finalize(scheduler)
            for n, value, names in old:
                checked.append(
                    (
                        type(n).__name__,
                        n.probe() is value,
                        n.get_buffer_names() is names,
                    )
                )

        x = torch.randn(16384, 512, device=GPU_TYPE)
        counters.clear()
        with (
            patch.object(
                BaseSchedulerNode, "probe", utils.cache_on_self(probe), create=True
            ),
            patch(
                "torch._inductor.scheduler.Scheduler.finalize_mix_order_reductions",
                check_caches,
            ),
        ):
            torch.compile(lambda x: (x.sum(dim=1), x.sum(dim=0), (x * x).sum(dim=0)))(x)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 2)
        self.assertEqual(
            sorted(checked),
            [
                ("FusedMixOrderReductions", False, True),
                ("FusedSchedulerNode", False, True),
            ]
            + [("SchedulerNode", False, True)] * 4,
        )

    @inductor_config.patch(split_reductions=False, force_disable_caches=True)
    def test_finalize_leftover_epilogues_share_kernel(self):
        # Epilogues that read two column sums, or that read the output of another
        # epilogue (c, an output, which its consumer loads), fuse with no finalize.
        # They then fuse with each other, as they share one kernel after the ATen
        # finalize, so the pass adds only the combo kernel of the finalizes. That
        # includes a + b and c + d, which a * c links. Epilogues that read no buffer
        # in common (a + b, and c + d with c * d) stay two kernels.
        def two_epilogues(x):
            a, b = x.sum(dim=0), (x * x).sum(dim=0)
            return x.sum(dim=1), a + b, a - b

        def chain(x):
            a, b = x.sum(dim=0), (x * x).sum(dim=0)
            c = a - b / 128
            return x.sum(dim=1), c, (c / 128).sigmoid() * b

        def disjoint(x):
            a, b = x.sum(dim=0), (x * x).sum(dim=0)
            c, d = x.abs().sum(dim=0), x.relu().sum(dim=0)
            return x.sum(dim=1), a + b, c + d, c * d

        def linked(x):
            a, b = x.sum(dim=0), (x * x).sum(dim=0)
            c, d = x.abs().sum(dim=0), x.relu().sum(dim=0)
            return x.sum(dim=1), a + b, c + d, a * c

        x = torch.randn(16384, 512, device=GPU_TYPE)
        # The mix-order kernel and the epilogue kernels, plus the combo kernel of
        # the finalizes.
        for fn, finalizes, expected in (
            (two_epilogues, 2, [2, 3]),
            (chain, 2, [2, 3]),
            (disjoint, 4, [2, 4]),
            (linked, 4, [2, 3]),
        ):
            kernels = []
            for finalize_pass in (False, True):
                torch._dynamo.reset()
                metrics.reset()
                counters.clear()
                with inductor_config.patch(
                    {"triton.mix_order_reduction_finalize_pass": finalize_pass}
                ):
                    self.assertEqual(torch.compile(fn)(x), fn(x), atol=1e-2, rtol=1e-4)
                kernels.append(metrics.generated_kernel_count)
            self.assertEqual(
                counters["inductor"]["mix_order_sched_finalize_new_stage"], finalizes
            )
            self.assertEqual(kernels, expected)

    @parametrize("split_reductions", [True, False])
    @inductor_config.patch(force_disable_caches=True)
    def test_finalize_checks_partials_store(self, split_reductions):
        # Codegen checks that the kernel stores the partial sums in the order that
        # the finalize reads them.
        if split_reductions:
            self._require_split_column_sums()
        finalize = torch._inductor.scheduler.Scheduler.finalize_mix_order_reductions

        def shift_stores(scheduler):
            finalize(scheduler)
            records = scheduler.mix_order_partials_buffers
            for name, record in records.items():
                records[name] = dataclasses.replace(
                    record, strides=[s + 1 for s in record.strides]
                )

        x = torch.randn(16384, 512, device=GPU_TYPE)
        with (
            inductor_config.patch(split_reductions=split_reductions),
            patch(
                "torch._inductor.scheduler.Scheduler.finalize_mix_order_reductions",
                shift_stores,
            ),
            self.assertRaisesRegex(InductorError, "do not store its partial sums"),
        ):
            torch.compile(lambda x: (x.sum(dim=1), x.sum(dim=0)))(x)

    @inductor_config.patch({"split_reductions": False, "force_disable_caches": True})
    def test_finalize_checks_new_first_stage_rows(self):
        # Codegen uses the loop body of a new first stage as is, so it checks that
        # the body reduces all rows; see Note [Mix-order partials buffers].
        from torch._inductor.codegen.simd import SIMDScheduling

        codegen = SIMDScheduling.codegen_mix_order_reduction

        def drop_rows(scheduling, node):
            partials = node.scheduler.mix_order_partials_buffers
            for sub in node.node2.get_nodes():
                if any(buf in partials for buf in sub.get_buffer_names()):
                    sizes, reduction_sizes = sub._sizes
                    sub._sizes = (
                        sizes,
                        [reduction_sizes[0] // 2, *reduction_sizes[1:]],
                    )
            return codegen(scheduling, node)

        x = torch.randn(16384, 512, device=GPU_TYPE)
        with (
            patch.object(SIMDScheduling, "codegen_mix_order_reduction", drop_rows),
            self.assertRaisesRegex(InductorError, "over all 16384 rows"),
        ):
            torch.compile(lambda x: (x.sum(dim=1), x.sum(dim=0)))(x)

    @parametrize("split_reductions", [True, False])
    @inductor_config.patch(
        {
            "avoid_modular_indexing": True,
            "test_configs.raise_on_modular_indexing": True,
            "force_disable_caches": True,
        }
    )
    def test_finalize_partials_skip_affine_indexing_check(self, split_reductions):
        # The partials buffer of the column sum has one column per element of the
        # (16, 32) output. g broadcasts over dim 1, so the IR of the partials loads
        # it at ModularIndexing(column, 1, 32).
        if split_reductions:
            self._require_split_column_sums()

        def f(x, g):
            t = x * g
            return t.sum(dim=(1, 2)), t.sum(dim=0)

        # Only the IR of the partials skips the check: from the pass on, the loop
        # body that codegen builds the kernel from is checked when it is built.
        finalize = torch._inductor.scheduler.Scheduler.finalize_mix_order_reductions
        non_affine_dep = SchedulerNode._non_affine_dep
        partials, checked = [], []

        def record_partials(scheduler):
            partials.append(None)
            finalize(scheduler)
            partials[:] = scheduler.mix_order_partials_buffers

        def record_checked(node):
            if partials:
                checked.extend(node.get_buffer_names())
            return non_affine_dep(node)

        x = torch.randn(16384, 16, 32, device=GPU_TYPE)
        g = torch.randn(16384, 1, 32, device=GPU_TYPE)
        counters.clear()
        with (
            inductor_config.patch(split_reductions=split_reductions),
            patch(
                "torch._inductor.scheduler.Scheduler.finalize_mix_order_reductions",
                record_partials,
            ),
            patch.object(SchedulerNode, "_non_affine_dep", record_checked),
        ):
            act = torch.compile(f)(x, g)
        torch.testing.assert_close(act, f(x, g), atol=1e-2, rtol=1e-3)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 1)
        new_stages = counters["inductor"]["mix_order_sched_finalize_new_stage"]
        self.assertEqual(new_stages > 0, not split_reductions)
        self.assertEqual(len(partials), 1)
        self.assertIn(partials[0], checked)

    @inductor_config.patch("triton.mix_order_reduction_split_size", 16)
    def test_finalize_pointwise_fused_with_second_stage(self):
        # y * col[:, None] has as many elements as the second stage iterates.
        self._require_split_column_sums()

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

    @inductor_config.patch(
        {"triton.mix_order_reduction_split_size": 16, "force_disable_caches": True}
    )
    def test_finalize_combo_kernels_do_not_depend_on_each_other(self):
        # The inputs have different row counts, so the second stages of x1 and x2
        # have different sizes. Fusion puts a1 + a2 with the second stage of a2,
        # and b2 + b1 with that of b1. A combo kernel of the x1 second stages and
        # one of the x2 second stages would then each need the other, so the pass
        # builds only the first.
        self._require_split_column_sums()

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

        combos = []
        finalize = Scheduler.finalize_mix_order_reductions

        def record(scheduler):
            finalize(scheduler)
            combos.extend(
                sorted(int(n.group[1][1]) for n in node.get_nodes() if n.is_reduction())
                for node in scheduler.nodes
                if isinstance(node, ForeachKernelSchedulerNode)
            )

        args = [
            torch.randn(rows, 512, device=GPU_TYPE)
            for rows in [16384, 16384, 32768, 32768]
        ]
        counters.clear()
        with patch.object(Scheduler, "finalize_mix_order_reductions", record):
            act, (code,) = utils.run_and_get_code(torch.compile(f), *args)
        torch.testing.assert_close(act, f(*args), atol=1e-2, rtol=1e-3)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 4)
        # One combo kernel, of the x1 second stages over 16384 / 16 partial sums.
        self.assertEqual(combos, [[1024, 1024]])
        launches = [
            line for line in code.split("def call(")[-1].splitlines() if ".run(" in line
        ]
        # The two mix-order kernels, the combo kernel of the x1 second stages, and
        # the two x2 second stages.
        self.assertEqual(len(launches), 5, launches)

    @parametrize("split_reductions", [True, False])
    @inductor_config.patch(force_disable_caches=True)
    def test_finalize_mutation_order_keeps_aten_finalize(self, split_reductions):
        # y * col[:, None] shares a kernel with the column sum (or its second
        # stage) and reads y before copy_ overwrites it. Fusion pruned the
        # ordering-only dependency of copy_ on it, so the pass keeps the ATen
        # finalize instead of taking that kernel apart.
        if split_reductions:
            self._require_split_column_sums()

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
        with (
            inductor_config.patch(split_reductions=split_reductions),
            self.assertLogs("torch._inductor.scheduler", level="DEBUG") as logs,
        ):
            act = torch.compile(f)(*args)
        for a, r in zip([*act, args[2]], [*ref, args64[2]]):
            torch.testing.assert_close(a, r.float(), atol=1e-3, rtol=1e-3)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 0)
        reason = (
            "a node fused with a second stage has an ordering-only user"
            if split_reductions
            else "it has an ordering-only user"
        )
        self.assertIn(f"keeps the ATen finalize: {reason}", "\n".join(logs.output))

    @parametrize("split_reductions", [True, False])
    def test_finalize_prod(self, split_reductions):
        # Products of values near 1 over all rows neither underflow nor overflow, and
        # a lost partial product changes the result by about 5%.
        if split_reductions:
            self._require_split_column_sums()

        def f(x):
            return x.sum(dim=1), x.prod(dim=0)

        x = torch.empty(16384, 512, device=GPU_TYPE).uniform_(-0.01, 0.01).exp()
        counters.clear()
        act = torch.compile(f, options={"split_reductions": split_reductions})(x)
        for a, r in zip(act, f(x.double())):
            torch.testing.assert_close(a, r.float(), atol=1e-3, rtol=1e-4)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 1)
        new_stages = counters["inductor"]["mix_order_sched_finalize_new_stage"]
        self.assertEqual(new_stages > 0, not split_reductions)

    @parametrize("split_reductions", [True, False])
    @inductor_config.patch(
        {
            "triton.mix_order_reduction_autotune_split_size": True,
            "fx_graph_cache": False,
        }
    )
    def test_heuristic_split_size_under_autotune(self, split_reductions):
        if split_reductions:
            self._require_split_column_sums()

        def f(x):
            return x.sum(dim=1), x.sum(dim=0)

        x = torch.randn(32768, 512, device=GPU_TYPE)
        for aten_finalize in [True, False]:
            torch._dynamo.reset()
            metrics.reset()
            counters.clear()
            with (
                _aten_finalize(aten_finalize),
                inductor_config.patch(split_reductions=split_reductions),
                patch.object(
                    CoordescTuner,
                    "autotune_single_field",
                    wraps=CoordescTuner.autotune_single_field,
                ) as autotune,
                patch.object(torch._logging, "warning_once") as warning_once,
            ):
                act, (code,) = utils.run_and_get_code(torch.compile(f), x)
            torch.testing.assert_close(act, f(x), atol=1e-2, rtol=1e-3)
            self.assertEqual(metrics.codegen_mix_order_reduction, 1)
            self.assertEqual(autotune.call_count, int(aten_finalize))
            # The pass warns that it overrides the explicit autotune request.
            warned = [
                c
                for c in warning_once.call_args_list
                if "mix_order_reduction_autotune_split_size is set" in str(c.args[1:])
            ]
            self.assertEqual(len(warned), int(not aten_finalize))
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize"], 1)
        new_stages = counters["inductor"]["mix_order_sched_finalize_new_stage"]
        self.assertEqual(new_stages > 0, not split_reductions)
        self.assertIn(f"'RSPLIT_SIZE': {self._heuristic_split_size(x.shape[0])}", code)

    @inductor_config.patch(force_disable_caches=True)
    @parametrize("split", (False, True))
    @parametrize("graph", ("plain", "permuted_view", "cat_dim_0", "cat_dim_1"))
    def test_finalize_partials_order(self, graph, split):
        """The finalize reads the partials of column sums whose loops do not run in
        the row-major order of the output in loop order."""
        if split:
            self._require_split_column_sums()

        def f(x, y):
            t = x * y
            if graph == "plain":
                return t.sum((1, 2)), t.sum(0)
            if graph == "permuted_view":
                return t.sum((1, 2, 3, 4)), t.permute(0, 2, 4, 1, 3).sum(0)
            t, u = t.transpose(1, 2), (x + y).transpose(1, 2)
            dim = 0 if graph == "cat_dim_0" else 1
            return t.sum((1, 2)) + u.sum((1, 2)), torch.cat([t.sum(0), u.sum(0)], dim)

        shape = (16384, 4, 8, 2, 8) if graph == "permuted_view" else (16384, 16, 32)
        args = [_small_ints(shape) for _ in range(2)]
        counters.clear()
        with V.set_choices_handler(
            _SplitOuterReductionChoices(512, 32 if split else 1)
        ):
            act = torch.compile(f)(*args)
        self.assertEqual(act, f(*args))
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        self.assertEqual(counters["inductor"]["mix_order_sched_finalize_nodes"], 1)
        new_stages = counters["inductor"]["mix_order_sched_finalize_new_stage"]
        self.assertEqual(new_stages > 0, not split)

    @staticmethod
    def _num_sm():
        device = torch.device(
            GPU_TYPE, torch.get_device_module(GPU_TYPE).current_device()
        )
        return DeviceProperties.create(device).multi_processor_count

    @classmethod
    def _heuristic_split_size(cls, rows):
        return MixOrderReduction.split_size_for_rows(rows, cls._num_sm(), 1)


@inductor_config.patch(
    {
        "triton.cooperative_reductions": False,
        "triton.force_cooperative_reductions": False,
        "triton.mix_order_reduction": True,
        "triton.mix_order_reduction_chunked": True,
    }
)
@instantiate_parametrized_tests
class MixOrderReductionChunkedTest(TestBase):
    """Column-chunked mix-order kernels, see Note [Column-chunked mix-order kernels]."""

    def _check_grads(self, f, args, *, dynamic=False):
        """Check the gradients of compiled ``f`` (see _check_compiled_grads), and
        return the source of its one mix-order kernel."""
        kernels = _check_compiled_grads(self, f, args, dynamic=dynamic)
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        (kernel,) = (kernel for kernel in kernels if "'RSPLIT_SIZE'" in kernel)
        return kernel

    def _norm_args(self, kind, rows, cols, dtype=torch.bfloat16):
        nparams = {"rms": 1, "ln": 2, "modulated_ln": 4}[kind]
        x = torch.randn(rows, cols, device=GPU_TYPE, dtype=dtype, requires_grad=True)
        params = [
            torch.randn(cols, device=GPU_TYPE, dtype=dtype, requires_grad=True)
            for _ in range(nparams)
        ]
        fwd = _norm_fwd(kind)

        def f(x, *params):
            return (fwd(x, *params, *[None] * (4 - nparams)),)

        return f, [x, *params]

    def assert_chunked(self, kernel, chunked=True):
        self.assertEqual("for r0_offset in" in kernel, chunked, kernel)
        self.assertEqual("tl.debug_barrier()" in kernel, chunked, kernel)

    @requires_mix_order_chunking
    @parametrize("kind", ["rms", "ln", "modulated_ln"])
    @parametrize("aten_finalize", [False, True])
    def test_norm_bwd(self, kind, aten_finalize):
        # The built-in configs have R0_BLOCK 1024 or 2048, so 2560 columns take two or
        # three column chunks, and the last chunk masks columns.
        f, args = self._norm_args(kind, 8192, 2560)
        with _chunked(), _aten_finalize(aten_finalize):
            kernel = self._check_grads(f, args)
        self.assert_chunked(kernel)
        # Only the ATen finalize takes the partial sums from a workspace.
        self.assertEqual("ws_ptr" in kernel, aten_finalize)
        # Each column sum has one store of its partial sums, in the body of the loop
        # over the column chunks, so it stores them for each chunk.
        lines = kernel.splitlines()
        loop = max(i for i, line in enumerate(lines) if "for r0_offset in" in line)
        body = " " * (len(lines[loop]) - len(lines[loop].lstrip()) + 4)
        stores = [line for line in lines if "* r0_numel + r0_index, accum" in line]
        self.assertEqual(len(stores), _NORM_ACCUMULATORS[kind])
        for store in stores:
            self.assertGreater(lines.index(store), loop)
            self.assertTrue(store.startswith(body + "tl.store"), store)

    @requires_mix_order_chunking
    @parametrize("dynamic", [False, True])
    def test_norm_bwd_partial_split(self, dynamic):
        # The last split has one row, so every loop nest masks rows.
        f, args = self._norm_args("modulated_ln", 8193, 1024, torch.float)
        with _chunked():
            kernel = self._check_grads(f, args, dynamic=dynamic)
        self.assert_chunked(kernel)
        loop_nests = kernel.count("tl.debug_barrier()") + 1
        self.assertEqual(kernel.count("xmask = xindex < xnumel"), loop_nests)

    @requires_mix_order_chunking
    @parametrize("epilogue", [False, True])
    def test_row_reduction_beside_column_sums(self, epilogue):
        # The row sum needs no other row reduction, so it would share the loop of the
        # column sums. It gets a loop nest of its own.
        def f(x, y):
            t = x * y
            row = t.sum(1)
            return row + 1 if epilogue else row, t.sum(0), (t * 3).sum(0)

        args = [_small_ints((8192, 1536)) for _ in range(2)]
        with _chunked():
            act, (kernel,) = run_and_get_mix_order_kernels(
                torch.compile(f), *args, aten_finalize=False
            )
        self.assertEqual(act, f(*args))
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        self.assert_chunked(kernel)
        loop_nests = kernel.count("tl.debug_barrier()") + 1
        self.assertEqual(loop_nests, 3 if epilogue else 2)

    @requires_mix_order_chunking
    @unittest.skipIf(not SM90OrLater, "PDL needs sm90 or later")
    @inductor_config.patch("triton.enable_pdl", True)
    def test_norm_bwd_pdl(self):
        # The loads of the row values and their PDL wait and launch go to the per-tile
        # setup, which each row tile runs again.
        f, args = self._norm_args("ln", 8192, 1536)
        with _chunked():
            kernel = self._check_grads(f, args)
        self.assert_chunked(kernel)
        (
            FileCheck()
            .check("for _ in tl.range(0, split_size, XBLOCK)")
            .check_not("tl.load")
            .check(TritonKernel.GDC_WAIT)
            .check("tl.load")
            .check(TritonKernel.GDC_LAUNCH)
        ).run(kernel)

    @requires_mix_order_chunking
    @parametrize("check", ["nest_after_column_sums", "shared_nest", "no_column_sums"])
    def test_loop_nest_checks(self, check):
        # Codegen raises if a loop nest follows the one of the column sums, if the
        # column sums share a loop nest with a row reduction, or if the kernel does
        # not end with the loop nest of its column sums.
        nest = TritonKernel._codegen_mix_order_chunked_loop_nest

        def nest_after_column_sums(self):
            nest(self)
            if self._mix_order_kernel_body is None:
                nest(self)

        def nest_without_end(self):
            nest(self)
            if self._mix_order_kernel_body is None:
                self._mix_order_kernel_body, self.body = self.body, IndentedBuffer()

        change, message = {
            "nest_after_column_sums": (
                patch.object(
                    TritonKernel,
                    "_codegen_mix_order_chunked_loop_nest",
                    nest_after_column_sums,
                ),
                "must be its last",
            ),
            "shared_nest": (
                patch.object(
                    SIMDScheduling,
                    "_split_mix_order_column_sums",
                    staticmethod(lambda node_schedule, row_reductions: node_schedule),
                ),
                "cannot share a loop nest with a row reduction",
            ),
            "no_column_sums": (
                patch.object(
                    TritonKernel,
                    "_codegen_mix_order_chunked_loop_nest",
                    nest_without_end,
                ),
                "must end with the loop nest of its column sums",
            ),
        }[check]

        # Without the split of the schedule, the row sum shares the loop of the
        # column sums.
        def f(x, y):
            t = x * y
            return t.sum(1), t.sum(0), (t * 3).sum(0)

        args = [_small_ints((8192, 1536)) for _ in range(2)]
        with _chunked(), change, self.assertRaisesRegex(InductorError, message):
            torch.compile(f)(*args)

    def test_chunking_rule(self):
        def decide(cols, *, row_groups=1, regs_per_sm=65536):
            return SIMDScheduling._mix_order_chunked(
                cols, num_column_sums=4, row_groups=row_groups, regs_per_sm=regs_per_sm
            )

        self.assertTrue(decide(12288))
        self.assertTrue(decide(6144))
        self.assertFalse(decide(4096))
        self.assertTrue(decide(4096, regs_per_sm=32768))
        self.assertFalse(decide(12288, row_groups=16))
        self.assertFalse(decide(12288, regs_per_sm=None))

    @requires_mix_order_chunking
    def test_default_decision(self):
        # Widths well clear of the threshold of 65536 registers per SM. Only B200/GB200
        # and B300/GB300 chunk.
        blackwell = torch.cuda.get_device_capability() in ((10, 0), (10, 3))
        for rows, cols, expected in (
            (4096, 12288, blackwell),
            (8192, 1024, False),
        ):
            with self.subTest(cols=cols):
                metrics.reset()
                f, args = self._norm_args("modulated_ln", rows, cols)
                self.assert_chunked(self._check_grads(f, args), expected)

    def test_chunking_datacenter_blackwell_only(self):
        enabled = SIMDScheduling._mix_order_chunking_enabled
        cuda = torch.device("cuda")

        def with_cc(cc):
            props = DeviceProperties(
                type="cuda", index=0, multi_processor_count=1, cc=cc
            )
            return patch.object(
                DeviceProperties, "create", staticmethod(lambda device: props)
            )

        with patch.object(torch.version, "hip", None):
            for cc, expected in (
                (100, True),
                (103, True),
                (101, False),
                (80, False),
                (90, False),
                (120, False),
            ):
                with self.subTest(cc=cc), with_cc(cc):
                    self.assertEqual(enabled(cuda), expected)
            with (
                with_cc(100),
                inductor_config.patch("triton.mix_order_reduction_chunked", False),
            ):
                self.assertFalse(enabled(cuda))
            # With CC 10.0, only the device checks can make the next two calls
            # return False.
            with with_cc(100):
                self.assertFalse(enabled(torch.device("xpu")))
        with patch.object(torch.version, "hip", "7.0"), with_cc(100):
            self.assertFalse(enabled(cuda))

    @requires_mix_order_chunking
    @inductor_config.patch("triton.mix_order_reduction_chunked", False)
    def test_switch_keeps_persistent_kernel(self):
        f, args = self._norm_args("modulated_ln", 8192, 1536)
        with _chunked():
            self.assert_chunked(self._check_grads(f, args), False)

    @staticmethod
    @contextlib.contextmanager
    def _record_chunked_requests():
        """Record the ``chunked`` argument of each mix-order kernel that codegen
        builds (_create_kernel_for_mix_order_reduction)."""
        requests = []
        create = SIMDScheduling._create_kernel_for_mix_order_reduction

        def record(scheduling, *args, chunked=False, **kwargs):
            requests.append(chunked)
            return create(scheduling, *args, chunked=chunked, **kwargs)

        with patch.object(
            SIMDScheduling, "_create_kernel_for_mix_order_reduction", record
        ):
            yield requests

    @requires_mix_order_chunking
    def test_fixed_config_keeps_persistent_kernel(self):
        # No backward: the autograd thread would not see the choices handler.
        x = torch.randn(8192, 1024, device=GPU_TYPE)
        args = (x, torch.randn(1024, device=GPU_TYPE), torch.randn_like(x))
        with (
            _chunked(),
            self._record_chunked_requests() as requests,
            V.set_choices_handler(
                _FixedMixOrderChoices({"XBLOCK": 1, "NUM_STAGES": 1})
            ),
        ):
            act, (kernel,) = run_and_get_mix_order_kernels(
                torch.compile(_row_groups_norm_bwd), *args, aten_finalize=False
            )
        self.assertTrue(same(_row_groups_norm_bwd(*args), act, tol=1e-3))
        self.assertEqual(metrics.codegen_mix_order_reduction, 1)
        # The chunked kernel, then the persistent kernel for the fixed config.
        self.assertEqual(requests, [True, False])
        self.assert_chunked(kernel, False)

    @requires_mix_order_chunking
    @inductor_config.patch(force_disable_caches=True)
    def test_fixed_non_persistent_config_raises(self):
        # A fixed config that is not persistent either gets the error for a
        # non-persistent kernel, not endless retries of the persistent kernel.
        class NonPersistentChoices(_FixedMixOrderChoices):
            def triton_kernel_kwargs(self, kernel_cls, features, groups, kernel_kwargs):
                kwargs = super().triton_kernel_kwargs(
                    kernel_cls, features, groups, kernel_kwargs
                )
                if kwargs.get("mix_order_reduction"):
                    kwargs["override_persistent_reduction"] = False
                return kwargs

        x = torch.randn(8192, 1024, device=GPU_TYPE)
        args = (x, torch.randn(1024, device=GPU_TYPE), torch.randn_like(x))
        with (
            _chunked(),
            self._record_chunked_requests() as requests,
            V.set_choices_handler(NonPersistentChoices({"XBLOCK": 1, "NUM_STAGES": 1})),
            self.assertRaisesRegex(
                InductorError, "expected kernel.persistent_reduction"
            ),
        ):
            torch.compile(_row_groups_norm_bwd)(*args)
        # The error comes from the persistent kernel, after the chunked kernel.
        self.assertEqual(requests, [True, False])

    @requires_mix_order_chunking
    @inductor_config.patch(coordinate_descent_tuning=True)
    def test_coordinate_descent_tuning(self):
        # The ATen finalize also autotunes the split size, over chunked candidates.
        f, args = self._norm_args("ln", 8192, 1536)
        chunked = []
        create = SIMDScheduling._create_kernel_for_mix_order_reduction

        def record(self, *args, **kwargs):
            kernel = create(self, *args, **kwargs)
            chunked.append(kernel.mix_order_chunked)
            return kernel

        with (
            _chunked(),
            _aten_finalize(),
            patch.object(
                CoordescTuner,
                "autotune_single_field",
                wraps=CoordescTuner.autotune_single_field,
            ) as autotune,
            patch.object(
                SIMDScheduling, "_create_kernel_for_mix_order_reduction", record
            ),
        ):
            kernel = self._check_grads(f, args)
        self.assert_chunked(kernel)
        self.assertEqual(autotune.call_count, 1)
        # The kernel, then at least one benchmarked split size.
        self.assertGreater(len(chunked), 1)
        self.assertTrue(all(chunked), chunked)

    @requires_mix_order_chunking
    @parametrize("aten_finalize", [False, True])
    @inductor_config.patch("triton.mix_order_reduction_split_size", 2048)
    def test_split_size_above_r0_block(self, aten_finalize):
        # Dynamic rblock scaling halves the largest R* kwarg. Here that is
        # RSPLIT_SIZE, which would double the programs that store partial sums.
        can_scale = functools.partial(
            _could_dynamic_scale_rblock,
            size_hints={"x": 8192, "r0_": 2048},
            heuristic_type=HeuristicType.REDUCTION,
            device_prop=DeviceProperties.create(torch.device(GPU_TYPE)),
        )
        if not can_scale(inductor_meta={}):
            self.skipTest("no dynamic rblock scaling on this GPU")
        self.assertFalse(can_scale(inductor_meta={"RSPLIT_SIZE": 2048}))
        f, args = self._norm_args("modulated_ln", 8192, 1536, torch.float)
        with _chunked(), _aten_finalize(aten_finalize):
            kernel = self._check_grads(f, args)
        self.assert_chunked(kernel)
        self.assertIn("'RSPLIT_SIZE': 2048", kernel)


if __name__ == "__main__":
    if HAS_GPU:
        run_tests()
