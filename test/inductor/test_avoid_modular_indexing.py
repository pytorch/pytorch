# Owner(s): ["module: inductor"]
import contextlib
import dataclasses
import math
import re
from unittest import mock

import sympy

import torch
import torch.nn.functional as F
from torch._inductor import config, ir, metrics
from torch._inductor.choices import InductorChoices
from torch._inductor.exc import InductorError, NonAffineIndexingError
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import is_affine_indexing, run_and_get_triton_code
from torch._inductor.virtualized import ops, V
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    subtest,
)
from torch.testing._internal.inductor_utils import HAS_CPU, HAS_GPU
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, Identity, Min, ModularIndexing, Where
from torch.utils._sympy.symbol import make_symbol, SymT


_p0, _p1 = make_symbol(SymT.INDEX, 0), make_symbol(SymT.INDEX, 1)
_s0, _s1 = make_symbol(SymT.SIZE, 0), make_symbol(SymT.SIZE, 1)


class AffineIndexingPredicateTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize(
        "expr,affine",
        [
            subtest((sympy.Integer(7), True), name="constant"),
            subtest((_p0 + 3 * _p1, True), name="affine"),
            subtest((_s0 * _s1 * _p0 + _s1 * _p1, True), name="symbolic_strides"),
            subtest(
                (FloorDiv(_s0, 2) * _p0 + ModularIndexing(_s1, 1, 4), True),
                name="floordiv_of_sizes",
            ),
            subtest((Identity(_p0 - 3) + 5, True), name="identity_wrapper"),
            subtest((16 * Identity(Identity(_p0)) + _p1, True), name="nested_identity"),
            subtest((ModularIndexing(_p0, 1, 4), False), name="modular"),
            subtest((FloorDiv(_p0, 2) + _p1, False), name="floordiv"),
            subtest((Min(_p0, 3), False), name="min"),
            subtest((sympy.Abs(_p0 - 1), False), name="abs"),
            subtest((Where(_p0 < 0, _p0 + 8, _p0), False), name="where"),
            subtest((_p0 * _p1, False), name="product"),
        ],
    )
    def test_is_affine_indexing(self, expr, affine):
        self.assertEqual(is_affine_indexing(expr), affine)


instantiate_parametrized_tests(AffineIndexingPredicateTest)


class ModularIndexingDecisionTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("avoid", [False, True])
    def test_config_decides(self, avoid):
        # the option, when set, is the answer for every device and construct
        with config.patch(avoid_modular_indexing=avoid):
            for device in ("cpu", "cuda", None):
                for kind in (
                    "view",
                    "reduction",
                    "repeat",
                    "roll",
                    "slice_scatter",
                    "index",
                    "reindex",
                ):
                    self.assertEqual(
                        V.choices.use_modular_indexing(device, numel=8, kind=kind),
                        not avoid,
                    )

    def test_config_overrides_backend(self):
        with config.patch(avoid_modular_indexing=True):
            self.assertFalse(
                V.choices.use_modular_indexing("cpu", numel=8, kind="view")
            )
            self.assertFalse(V.choices.use_modular_indexing("cuda", kind="reindex"))
            # index arithmetic has no affine form without indirect indexing,
            # so forcing the option leaves it inlined there
            with config.patch(cpu_backend="pallas"):
                self.assertTrue(V.choices.use_modular_indexing("cpu", kind="index"))
        with config.patch(avoid_modular_indexing=False):
            self.assertTrue(
                V.choices.use_modular_indexing("mtia", numel=8, kind="view")
            )

    @parametrize("kind", ["view", "reduction", "slice_scatter", "repeat", "reindex"])
    @config.patch(avoid_modular_indexing=None)
    def test_cpp_backend_inlines(self, kind):
        self.assertTrue(V.choices.use_modular_indexing("cpu", numel=2**30, kind=kind))

    @config.patch(avoid_modular_indexing=None)
    def test_affine_backends(self):
        # backends declaring PREFER_AFFINE_INDEXING keep load/store indices
        # affine; a scheduling that declares nothing inlines unless it is a
        # Triton GPU backend (test_triton_gpu_avoids)
        for kind in ("view", "view_linear", "index", "reindex"):
            self.assertFalse(V.choices.use_modular_indexing("mtia", numel=8, kind=kind))
        with config.patch(cpu_backend="pallas"):
            self.assertFalse(
                V.choices.use_modular_indexing("cpu", numel=8, kind="reduction")
            )
            # index arithmetic can only move behind an indirect variable where
            # the backend supports indirect indexing
            self.assertTrue(
                V.choices.use_modular_indexing("cpu", numel=8, kind="index")
            )

    @parametrize("kind", ["reduction", "slice_scatter"])
    @config.patch(avoid_modular_indexing=None)
    def test_triton_gpu_avoids(self, kind):
        self.assertFalse(V.choices.use_modular_indexing("cuda", numel=8, kind=kind))

    @parametrize(
        "kind",
        ["repeat", "roll", "index", "reindex", "view_linear", "view_copy", "view_pass"],
    )
    @config.patch(avoid_modular_indexing=None)
    def test_triton_gpu_inlines(self, kind):
        self.assertTrue(V.choices.use_modular_indexing("cuda", numel=2**30, kind=kind))

    @config.patch(avoid_modular_indexing=None, batch_invariant=True)
    def test_triton_gpu_batch_invariant_keeps_flat_split(self):
        # the dim-aligned split is not stable across batch sizes everywhere
        # the flat one is; where affine indices are required it still applies
        self.assertTrue(
            V.choices.use_modular_indexing("cuda", numel=8, kind="reduction")
        )
        self.assertFalse(
            V.choices.use_modular_indexing("mtia", numel=8, kind="reduction")
        )
        with config.patch(avoid_modular_indexing=True):
            self.assertFalse(
                V.choices.use_modular_indexing("cuda", numel=8, kind="reduction")
            )

    @config.patch(avoid_modular_indexing=None, realize_modular_view_min_numel=1024)
    def test_triton_gpu_view_threshold(self):
        self.assertTrue(V.choices.use_modular_indexing("cuda", numel=1023, kind="view"))
        self.assertFalse(
            V.choices.use_modular_indexing("cuda", numel=1024, kind="view")
        )
        self.assertTrue(V.choices.use_modular_indexing("cuda", kind="view"))
        self.assertFalse(
            V.choices.use_modular_indexing("cuda", numel=1024, kind=lambda: "view")
        )

    @config.patch(avoid_modular_indexing=None)
    def test_unknown_device_inlines(self):
        # no Inductor backend or no device: inline as before
        self.assertTrue(
            V.choices.use_modular_indexing("meta", numel=8, kind="reduction")
        )
        self.assertTrue(V.choices.use_modular_indexing(None, numel=8, kind="reduction"))

    def test_view_classification_is_lazy(self):
        def classify():
            raise AssertionError("classified where the answer does not need it")

        with config.patch(avoid_modular_indexing=None):
            self.assertTrue(
                V.choices.use_modular_indexing("cpu", numel=2**30, kind=classify)
            )
            self.assertFalse(
                V.choices.use_modular_indexing("mtia", numel=2**30, kind=classify)
            )
            # below the realization threshold every view kind inlines
            with config.patch(realize_modular_view_min_numel=1024):
                self.assertTrue(
                    V.choices.use_modular_indexing("cuda", numel=1023, kind=classify)
                )
        with config.patch(avoid_modular_indexing=True):
            self.assertFalse(
                V.choices.use_modular_indexing("cuda", numel=2**30, kind=classify)
            )
        with config.patch(avoid_modular_indexing=False):
            self.assertTrue(
                V.choices.use_modular_indexing("cuda", numel=2**30, kind=classify)
            )

    def test_choices_override(self):
        # a backend can replace the whole decision, config check included
        class AlwaysAffine(InductorChoices):
            def use_modular_indexing(
                self, device, *, numel=None, reduction_numel=None, kind
            ):
                return False

        with (
            V.set_choices_handler(AlwaysAffine()),
            config.patch(avoid_modular_indexing=False),
        ):
            self.assertFalse(
                V.choices.use_modular_indexing("cpu", numel=8, kind="view")
            )


instantiate_parametrized_tests(ModularIndexingDecisionTest)


class AvoidModularIndexingTest(TestCase):
    """
    With avoid_modular_indexing every load/store index stays affine in the loop
    and indirect variables; raise_on_modular_indexing turns any remaining
    ModularIndexing, FloorDiv, Min/Max/Abs or product of loop variables into an
    error.
    """

    hw_classification = HardwareClassification.ACCELERATOR

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._config_stack = contextlib.ExitStack()
        cls._config_stack.enter_context(
            config.patch(
                {
                    "avoid_modular_indexing": True,
                    "test_configs.raise_on_modular_indexing": True,
                }
            )
        )

    @classmethod
    def tearDownClass(cls):
        cls._config_stack.close()
        super().tearDownClass()

    def check(self, fn, *args, kernel_count=None, modular_without_option=False):
        """
        Compile fn with the option on and compare with eager. kernel_count is
        checked on GPUs (the CPU backend splits work into kernels differently).
        modular_without_option asserts that the same program hits the
        detector with the option off, so the test cannot pass vacuously once
        a lowering stops producing modular indexing on its own.
        """
        metrics.reset()
        expected = fn(*args)
        actual = torch.compile(fn)(*args)
        self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
        if kernel_count is not None and args[0].device.type != "cpu":
            self.assertEqual(metrics.generated_kernel_count, kernel_count)
        if modular_without_option:
            self.assert_modular_without_option(fn, *args)

    def assert_modular_without_option(self, fn, *args):
        torch._dynamo.reset()
        with config.patch(avoid_modular_indexing=False):
            with self.assertRaises(InductorError) as cm:
                torch.compile(fn)(*args)
        self.assertIsInstance(cm.exception.inner_exception, NonAffineIndexingError)
        self.assertIn("non-affine indexing in", str(cm.exception.inner_exception))
        torch._dynamo.reset()

    def test_detection(self, device):
        def fn(a, b):
            return (a.permute(0, 2, 1) + b).reshape(a.shape[0], -1) * 2

        a = torch.randn(4, 8, 16, device=device)
        b = torch.randn(4, 16, 8, device=device)
        self.assert_modular_without_option(fn, a, b)
        # the detector names the kernel and the FX origins of the offending index
        with config.patch(avoid_modular_indexing=False):
            with self.assertRaises(InductorError) as cm:
                torch.compile(fn)(a, b)
        self.assertIn("origins:", str(cm.exception.inner_exception))

    def test_reshape_of_permuted_pointwise(self, device):
        def fn(a, b):
            return (a.permute(0, 2, 1) + b).reshape(a.shape[0], -1) * 2

        a = torch.randn(4, 8, 16, device=device)
        b = torch.randn(4, 16, 8, device=device)
        # the realized copy fuses with its consumer
        self.check(fn, a, b, kernel_count=1, modular_without_option=True)

    def test_contiguous_merge_stays_fused(self, device):
        def fn(a, b):
            return (a + b).view(-1, a.shape[-1]) * 2

        a = torch.randn(4, 8, 16, device=device)
        b = torch.randn(4, 8, 16, device=device)
        self.check(fn, a, b, kernel_count=1)

    def test_split_view_is_inlined(self, device):
        def fn(a):
            return (a * 3).view(4, 8, 16).sum(dim=1)

        self.check(fn, torch.randn(32, 16, device=device), kernel_count=1)

    def test_repeat(self, device):
        def fn(x):
            return x.repeat(2, 3) + 1

        x = torch.randn(5, 7, device=device)
        self.check(fn, x, kernel_count=1, modular_without_option=True)

    def test_repeat_unrealized_input(self, device):
        def fn(x, y):
            return (x + y).repeat(3, 1, 2).sum(dim=0)

        x = torch.randn(2, 5, 7, device=device)
        y = torch.randn(5, 7, device=device)
        self.check(fn, x, y, modular_without_option=True)

    def test_repeat_dynamic_shapes(self, device):
        def fn(x):
            return x.repeat(2, 3) + 1

        x = torch.randn(5, 7, device=device)
        torch._dynamo.mark_dynamic(x, 0)
        torch._dynamo.mark_dynamic(x, 1)
        self.check(fn, x, kernel_count=1, modular_without_option=True)

    def test_cat_with_merged_view(self, device):
        # flatten(2).transpose(1, 2) of a conv-bias add followed by cat with a
        # cls token: the cat shifts the index, so the merge must be realized.
        def fn(x, cls_tok, w, b):
            y = (x + b.view(1, -1, 1, 1)).flatten(2).transpose(1, 2)
            y = torch.cat((cls_tok.expand(x.shape[0], -1, -1), y), dim=1)
            return torch.nn.functional.layer_norm(y, (y.shape[-1],), w, None)

        x = torch.randn(2, 8, 4, 4, device=device)
        cls_tok = torch.randn(1, 1, 8, device=device)
        w = torch.randn(8, device=device)
        b = torch.randn(8, device=device)
        # the CPU backend copies each input into the output, and that copy's
        # loop splits at the merge; only the pointwise cat keeps the modular
        # index
        self.check(
            fn, x, cls_tok, w, b, kernel_count=2, modular_without_option=device != "cpu"
        )

    def test_cat_of_inlined_cat(self, device):
        # the pointwise cat wraps each input's index in Identity, so a cat of
        # an inlined cat nests them; the index is affine all the same
        def fn(a, b, c):
            return torch.cat([torch.cat([a * 2, b * 2], 0), c], 0)

        self.check(fn, *(torch.randn(n, 16, device=device) for n in (4, 5, 3)))

    def test_reshape_of_strided_buffer(self, device):
        # a realized channels-last buffer reshaped across non-contiguous dims
        def fn(x):
            y = torch.nn.functional.relu(x).to(memory_format=torch.channels_last)
            return y.reshape(x.shape[0], -1) + 1

        self.check(fn, torch.randn(2, 3, 4, 5, device=device))

    def check_split_reduction(
        self, fn, *args, kernel_count=2, modular_without_option=True
    ):
        """
        The CPU backend never splits reductions, so these tests only compare
        numbers there; on GPUs the kernel count proves the split happened and
        the detector run proves the flat split is what the option replaces.
        """
        if args[0].device.type == "cpu":
            self.check(fn, *args)
        else:
            self.check(
                fn,
                *args,
                kernel_count=kernel_count,
                modular_without_option=modular_without_option,
            )

    def test_split_reduction(self, device):
        # the split of a multi-dim reduction must fall on a dim boundary so the
        # per-batch operand is indexed linearly
        def fn(x, y):
            return (x.float() * y).sum(dim=(0, 2, 3), keepdim=True)

        x = torch.randn(128, 256, 7, 7, device=device, dtype=torch.float16)
        x = x.to(memory_format=torch.channels_last)
        y = torch.randn(128, 1, 1, 1, device=device)
        self.check_split_reduction(fn, x, y)

    def test_split_reduction_to_scalar(self, device):
        def fn(x, y):
            return (x * y).sum()

        x = torch.randn(1000, 3, 65, device=device)
        y = torch.randn(1000, 1, 1, device=device)
        self.check_split_reduction(fn, x, y)

    def test_split_reduction_kept_unit_dims(self, device):
        # kept size-1 dims are not reduction dims: the input's dense dim must
        # be mapped onto the reduction dims (here it is the only one, so
        # nothing is permuted) instead of indexing past them
        # (a one-dim reduction's flat split is affine too)
        x = torch.randn(1, 100003, 1, device=device)
        self.check_split_reduction(lambda x: x.sum(1), x, modular_without_option=False)
        self.check_split_reduction(
            lambda x: torch.softmax(x, 1),
            x,
            kernel_count=3,
            modular_without_option=False,
        )

    def test_split_reduction_channels_last_keepdim(self, device):
        # with the batch dim kept, the dense channel dim is input dim 1 but
        # reduction dim 0; the flat split's block is a multiple of the inner
        # dims here, so loop splitting keeps even the flat split affine
        def fn(x):
            return x.sum((1, 2, 3), keepdim=True)

        x = torch.randn(1, 64, 128, 128, device=device)
        self.check_split_reduction(
            fn, x.to(memory_format=torch.channels_last), modular_without_option=False
        )

    def test_split_reduction_channels_last_dense_dim(self, device):
        # a full reduction over a channels-last buffer reduces the channel dim
        # innermost, like the flat split does, so the inner loop stays
        # contiguous after the split
        def fn(x):
            return (x * 2).mean()

        x = torch.randn(1, 64, 128, 128, device=device)
        # the flat split's block is a multiple of the inner dims here, so loop
        # splitting keeps even the flat split affine
        self.check_split_reduction(
            fn, x.to(memory_format=torch.channels_last), modular_without_option=False
        )

    def test_roll(self, device):
        # roll decomposes to two slices instead of a (iota + shift) % size gather
        def fn(x):
            return torch.roll(x, shifts=(-3, 2), dims=(1, 2)) * 2

        x = torch.randn(2, 7, 9, 4, device=device)
        self.check(fn, x, kernel_count=1, modular_without_option=True)

    def test_roll_flattened(self, device):
        def fn(x):
            return torch.roll(x, 5) + 1

        x = torch.randn(6, 5, device=device)
        self.check(fn, x, kernel_count=1, modular_without_option=True)

    def test_roll_dynamic_shapes(self, device):
        # the shift is reduced modulo a symbolic size and the no-op check must
        # not guard on it
        def fn(x):
            return torch.roll(x, shifts=(-3, 2), dims=(0, 1)) * 2

        x = torch.randn(7, 9, 4, device=device)
        torch._dynamo.mark_dynamic(x, 0)
        torch._dynamo.mark_dynamic(x, 1)
        self.check(fn, x, kernel_count=1, modular_without_option=True)

    def test_split_reduction_uneven_dim(self, device):
        # a prime leading dim has no even split, so the boundary dim is split
        # into masked chunks instead of falling back to a flat split
        def fn(x, y):
            return (x * y).sum()

        x = torch.randn(100003, 2, device=device)
        y = torch.randn(100003, 1, device=device)
        self.check_split_reduction(fn, x, y)

    def test_var_mean_split_reduction(self, device):
        def fn(x, y):
            return torch.var_mean(x * y, dim=(0, 2))

        x = torch.randn(1000, 4, 65, device=device)
        y = torch.randn(1000, 1, 1, device=device)
        self.check_split_reduction(fn, x, y)

    def test_var_mean_split_reduction_uneven_dim(self, device):
        # the masked welford_combine path: the chunks of the prime dim
        # overshoot it, so the tail must not count towards the weight
        def fn(x, y):
            return torch.var_mean(x * y, dim=(0, 2))

        x = torch.randn(100003, 4, 3, device=device)
        y = torch.randn(100003, 1, 1, device=device)
        self.check_split_reduction(fn, x, y)

    @parametrize("var_mean,shape", [(False, (64, 4097)), (True, (2, 128, 8193))])
    def test_inner_split_reduction_first_stage_is_final(self, device, var_mean, shape):
        # no chunking of 64 (128) rows gives the 33 (129) partials the split
        # asks for, so the first stage reduces 8194 (8193) elements, above
        # the size that devices with this threshold split: it must stay one
        # kernel, like the first stage of the flat split
        def fn(x, y):
            return torch.var_mean(x * y, (1, 2)) if var_mean else (x * y).sum()

        x = torch.randn(shape, device=device)
        y = torch.randn(*shape[:-1], 1, device=device)
        with mock.patch.object(
            InductorChoices, "_inner_reduction_no_split_threshold", return_value=8192
        ):
            self.check_split_reduction(fn, x, y)

    def test_outer_split_reduction_splits_like_flat(self, device):
        # an outer reduction over few outputs is split recursively by design,
        # and so is the first stage of its dim-aligned split
        def fn(x, y):
            return (x * y).sum((0, 1))

        def split_factor(
            self, device, reduction_numel_hint, numel_hint, inner_reduction
        ):
            return 16 if reduction_numel_hint > 1024 else 1

        x = torch.randn(4096, 2048, 2, device=device)
        y = torch.randn(4096, 1, 1, device=device)
        if device == "cpu":
            self.check(fn, x, y)
            return
        with mock.patch.object(InductorChoices, "reduction_split_factor", split_factor):
            metrics.reset()
            with config.patch(
                {
                    "avoid_modular_indexing": False,
                    "test_configs.raise_on_modular_indexing": False,
                }
            ):
                torch.compile(fn)(x, y)
            flat_kernel_count = metrics.generated_kernel_count
            self.assertGreater(flat_kernel_count, 2)
            torch._dynamo.reset()
            # with these even splits the flat one happens to be affine too
            self.check_split_reduction(
                fn, x, y, kernel_count=flat_kernel_count, modular_without_option=False
            )

    def test_one_dim_reduction_keeps_flat_split(self, device):
        # the flat split of one reduction dim is affine as it is, so the
        # kernels are those of the option being off, split three times here
        def fn(x):
            return x.sum(0)

        x = torch.randn(32768 * 256, 2, device=device)
        if device == "cpu":
            self.check(fn, x)
            return
        codes = []
        for avoid in (False, True):
            torch._dynamo.reset()
            with config.patch(avoid_modular_indexing=avoid):
                code = run_and_get_triton_code(torch.compile(fn), x)
            codes.append(re.sub(r"# AOT ID: .*", "", code))
        self.assertEqual(*codes)

    def test_online_softmax_split_reduction(self, device):
        # a long softmax row is split; the chunks of the prime row length
        # overshoot it, so the tail is masked out of the max and the weight
        def fn(x):
            return torch.softmax(x, -1)

        x = torch.randn(4, 100003, device=device)
        # the flat split of a one-dim reduction is affine too
        self.check_split_reduction(fn, x, kernel_count=3, modular_without_option=False)

    def test_fusion_does_not_reindex_loops(self, device):
        # RMS norm over a reshape: fusion would reindex the pointwise's
        # [256, 8192] loops to the reduction's [16384, 128], which turns the
        # per-row bias read into FloorDiv(t0, 64), so the reindex is undone;
        # the detector also runs after every loop transformation, so on GPUs
        # (the CPU backend never reindexes) this fails if the reindex is kept
        def fn(x, b, w):
            h = (x + b[:, None]).view(-1, 128)
            var = (h * h).mean(-1, keepdim=True)
            return h * torch.rsqrt(var + 1e-6) * w

        x = torch.randn(256, 8192, device=device)
        b = torch.randn(256, device=device)
        w = torch.randn(128, device=device)
        self.check(fn, x, b, w)

    def test_fusion_keeps_affine_loop_reindexing(self, device):
        # the normalized rows are realized at [1024, 128] (their merge back to
        # [16, 8192] would load the variance through a FloorDiv) and the
        # pointwise after the merge only reads that contiguous buffer, so
        # reindexing its [16, 8192] loops to [1024, 128] leaves the affine
        # 128 * t0 + t1 and is kept: it fuses with the reduction
        def fn(x):
            h = x.view(-1, 128)
            var = (h * h).mean(-1, keepdim=True)
            return (h * torch.rsqrt(var + 1e-6)).view(x.shape) + 1

        x = torch.randn(16, 8192, device=device)
        self.check(fn, x, kernel_count=1)

    def test_roll_noop_does_not_alias(self, device):
        def fn(x):
            y = torch.roll(x, 7, 1)
            x.add_(1)
            return y

        x = torch.zeros(3, 7, device=device)
        self.assertEqual(torch.compile(fn)(x.clone()), fn(x.clone()))

    def test_max_pool2d_backward_with_padding(self, device):
        # the realized copy of the pooling indices is fused back into the
        # scatter kernel; the bounds assert must keep the kernel mask
        def fn(x):
            return torch.nn.functional.max_pool2d(x, 3, 2, 1).square().sum()

        x = torch.randn(2, 3, 17, 19, device=device, requires_grad=True)
        expected = torch.autograd.grad(fn(x), x)
        actual = torch.autograd.grad(torch.compile(fn)(x), x)
        self.assertEqual(actual, expected)

    @parametrize("start,end,step", [(3, 11, 3), (4, 12, 3), (1, 12, 2)])
    def test_strided_slice_scatter(self, device, start, end, step):
        # start // step and start % step are both nonzero in the second case
        def fn(x, src):
            return torch.slice_scatter(x, src, 1, start, end, step) + 1

        x = torch.randn(4, 12, device=device)
        src = torch.randn(4, len(range(start, end, step)), device=device)
        self.check(fn, x, src, modular_without_option=True)
        # backends whose default avoids the modular slice_scatter take the
        # split-space lowering in automatic mode too, and the realized split
        # result keeps the consumer's index affine
        with config.patch(avoid_modular_indexing=None):
            if not V.choices.use_modular_indexing(
                device, numel=48, kind="slice_scatter"
            ):
                torch._dynamo.reset()
                self.check(fn, x, src)

    def test_strided_slice_backward(self, device):
        # gpt-j rotate_every_two: the backward is a slice_scatter with step 2
        def fn(x, w):
            x1, x2 = x[..., ::2], x[..., 1::2]
            return (torch.stack((-x2, x1), dim=-1).flatten(-2) * w).sum()

        x = torch.randn(2, 4, 64, device=device, requires_grad=True)
        w = torch.randn(64, device=device)
        expected = torch.autograd.grad(fn(x, w), x)
        actual = torch.autograd.grad(torch.compile(fn)(x, w), x)
        self.assertEqual(actual, expected)

    def test_dynamic_shapes(self, device):
        def fn(a, b):
            return (a.transpose(1, 2) * b).reshape(a.shape[0], -1).cumsum(-1)

        a = torch.randn(3, 8, 6, device=device)
        b = torch.randn(3, 6, 8, device=device)
        torch._dynamo.mark_dynamic(a, 0)
        torch._dynamo.mark_dynamic(b, 0)
        # the CPU backend realizes the scan input, and that copy's loop
        # splits at the merge
        self.check(fn, a, b, modular_without_option=device != "cpu")

    def test_dynamic_merged_dims(self, device):
        # the merged dims themselves are symbolic
        def fn(a, b):
            return (a.transpose(1, 2) * b).reshape(a.shape[0], -1) * 2

        a = torch.randn(3, 8, 6, device=device)
        b = torch.randn(3, 6, 8, device=device)
        for t in (a, b):
            torch._dynamo.mark_dynamic(t, 1)
            torch._dynamo.mark_dynamic(t, 2)
        self.check(fn, a, b, kernel_count=1, modular_without_option=True)

    def test_index_arithmetic_stays_indirect(self, device):
        # %, // and negative wrapping of an index tensor are kept as value
        # computations; the loads go through an indirect variable instead of
        # a ModularIndexing/FloorDiv/Where address
        def fn(x):
            i = torch.arange(16, device=x.device)
            return x[i % 4] + x[i // 2] + x[i - 8]

        x = torch.randn(8, 3, device=device)
        self.check(fn, x, kernel_count=1, modular_without_option=True)

    def test_reflection_and_replication_pad(self, device):
        # the decompositions index with abs() and clamp() of an iota
        def fn(x):
            return F.pad(x, (1, 2, 2, 1), mode="reflect") + F.pad(
                x, (1, 2, 2, 1), mode="replicate"
            )

        x = torch.randn(2, 3, 6, 7, device=device)
        self.check(fn, x, modular_without_option=True)

    def test_reflection_pad_backward(self, device):
        def fn(x):
            return F.pad(x, (1, 2, 2, 1), mode="reflect").square().sum()

        x = torch.randn(2, 3, 6, 7, device=device, requires_grad=True)
        expected = torch.autograd.grad(fn(x), x)
        actual = torch.autograd.grad(torch.compile(fn)(x), x)
        self.assertEqual(actual, expected)

    def test_auto_mode_inlines_row_major_merge_into_cat(self, device):
        # flatten(2) of the conv-bias add is a row-major merge, so the view
        # itself is affine and inlined at any threshold; the ModularIndexing
        # only appears once the cat offsets the index, which the automatic
        # mode accepts rather than realizing the merge (no extra kernel)
        def fn(x, cls_tok, w, b):
            y = (x + b.view(1, -1, 1, 1)).flatten(2).transpose(1, 2)
            y = torch.cat((cls_tok.expand(x.shape[0], -1, -1), y), dim=1)
            return torch.nn.functional.layer_norm(y, (y.shape[-1],), w, None)

        x = torch.randn(2, 8, 4, 4, device=device)
        cls_tok = torch.randn(1, 1, 8, device=device)
        w = torch.randn(8, device=device)
        b = torch.randn(8, device=device)
        with config.patch(
            {
                "avoid_modular_indexing": None,
                "test_configs.raise_on_modular_indexing": False,
                "realize_modular_view_min_numel": 1,
            }
        ):
            if V.choices.use_modular_indexing(device, numel=256, kind="view_linear"):
                self.check(fn, x, cls_tok, w, b, kernel_count=1)
            else:
                self.check(fn, x, cls_tok, w, b)

    def check_view_threshold(self, fn, x):
        # a merge of 512 elements of fresh compute with modular loads, whose
        # realization costs no pass of its own, is realized on Triton GPU
        # backends once it reaches realize_modular_view_min_numel; below that
        # (and on other backends) it is inlined
        with config.patch(
            {
                "avoid_modular_indexing": None,
                "test_configs.raise_on_modular_indexing": True,
            }
        ):
            for threshold in (1024, 512):
                torch._dynamo.reset()
                with config.patch(realize_modular_view_min_numel=threshold):
                    if V.choices.use_modular_indexing(x.device, numel=512, kind="view"):
                        with self.assertRaises(InductorError) as cm:
                            torch.compile(fn)(x)
                        self.assertIsInstance(
                            cm.exception.inner_exception, NonAffineIndexingError
                        )
                    else:
                        self.check(fn, x)

    def test_auto_mode_view_threshold_shared(self, device):
        # the merged compute has two users: realized, it is computed once
        def fn(x):
            y = (x[:, :, 1:] + 1).reshape(x.shape[0], -1)
            return y * 2, y.sum(1)

        self.check_view_threshold(fn, torch.randn(4, 8, 17, device=device))

    def test_auto_mode_view_threshold_after_reduction(self, device):
        # the merged compute reads a reduction's result in the reduction's
        # loop order: realized, the reduction's kernel stores it
        def fn(x):
            return torch.softmax(x[:, :, 1:], dim=-1).reshape(x.shape[0], -1) * 2

        self.check_view_threshold(fn, torch.randn(4, 8, 17, device=device))

    def test_merge_classification(self, device):
        # what View._merge_kind hands the decision for fresh compute whose
        # inlined loads need modular indexing; the heuristic only asks for it
        # on Triton GPUs above the threshold, an override on any device
        kinds = []

        class Recording(InductorChoices):
            def use_modular_indexing(
                self, device, *, numel=None, reduction_numel=None, kind
            ):
                if callable(kind):
                    kinds.append(kind())
                return True

        def shared(x):
            y = (x[:, :, 1:] + 1).reshape(x.shape[0], -1)
            return y * 2, y + 1

        def single_use(x):
            return (x[:, :, 1:] + 1).reshape(x.shape[0], -1) * 2

        def after_reduction(x):
            y = x[:, :, 1:]
            return (y - y.amax(-1, keepdim=True)).reshape(x.shape[0], -1) * 2

        def after_unrelated_reduction(x):
            return (x[:, :, 1:] + x.sum()).reshape(x.shape[0], -1) * 2

        def shared_flipped(x):
            y = (x[:, :, 1:].flip(0) + 1).reshape(x.shape[0], -1)
            return y * 2, y + 1

        def shared_permuted(x):
            y = (x[:, :, 1:].permute(0, 2, 1) + 1).reshape(x.shape[0], -1)
            return y * 2, y + 1

        x = torch.randn(4, 8, 17, device=device)
        expected = {
            shared: "view",
            single_use: "view_pass",
            after_reduction: "view",
            after_unrelated_reduction: "view_pass",
            shared_flipped: "view",
            shared_permuted: "view_pass",
        }
        with (
            V.set_choices_handler(Recording()),
            config.patch({"test_configs.raise_on_modular_indexing": False}),
        ):
            for fn, kind in expected.items():
                kinds.clear()
                torch._dynamo.reset()
                self.check(fn, x)
                self.assertEqual(kinds, [kind], msg=fn.__name__)

    def check_merge_stays_inlined(self, kind, fn, *args, ir_nodes=1):
        # merged views that backends inlining modular indexing at all keep
        # inlined above the size threshold: realizing a realized buffer or a
        # load/cast of one only writes a copy (view_copy), and realizing
        # compute that nothing shares and no kernel upstream can store, or
        # that reads its inputs out of order, adds a pass over it (view_pass)
        with config.patch(
            {
                "avoid_modular_indexing": None,
                "test_configs.raise_on_modular_indexing": False,
                "realize_modular_view_min_numel": 1,
            }
        ):
            x = args[0]
            if V.choices.use_modular_indexing(x.device, numel=x.numel(), kind=kind):
                self.check(fn, *args, kernel_count=1)
                self.assertEqual(metrics.ir_nodes_pre_fusion, ir_nodes)
            else:
                self.check(fn, *args)
        self.assert_modular_without_option(fn, *args)

    def test_auto_mode_keeps_cast_merge_inlined(self, device):
        # a float32 cast of a permuted bf16 buffer, merged
        def fn(x):
            return x.permute(0, 2, 1).float().reshape(x.shape[0], -1) * 2

        x = torch.randn(2, 8, 64, device=device, dtype=torch.bfloat16)
        self.check_merge_stays_inlined("view_copy", fn, x)

    def test_auto_mode_keeps_realized_merge_inlined(self, device):
        # a view chain over a realized buffer (the permuted input)
        def fn(x):
            return x.permute(0, 2, 1).reshape(x.shape[0], -1) * 2

        x = torch.randn(2, 8, 64, device=device)
        self.check_merge_stays_inlined("view_copy", fn, x)

    def test_auto_mode_keeps_single_use_merge_inlined(self, device):
        # fresh compute with one user and no reduction to store it
        def fn(x):
            return (x[:, :, 1:] + 1).reshape(x.shape[0], -1) * 2

        x = torch.randn(4, 8, 17, device=device)
        self.check_merge_stays_inlined("view_pass", fn, x)

    def test_auto_mode_keeps_permuted_merge_inlined(self, device):
        # two users, but the compute reads its inputs out of row-major
        # order: the realized buffer would need a transposing kernel
        def fn(a, b):
            y = (a.permute(0, 2, 1) + b).reshape(a.shape[0], -1)
            return y * 2, y + 1

        a = torch.randn(4, 8, 16, device=device)
        b = torch.randn(4, 16, 8, device=device)
        self.check_merge_stays_inlined("view_pass", fn, a, b, ir_nodes=2)

    def test_auto_mode_dynamic_merged_dims(self, device):
        # symbolic merged dims skip the footprint rule, so the merge of shared
        # fresh compute is classified as a view and realized above the
        # threshold on the backends that realize views; the copy has a
        # symbolic shape
        def fn(x):
            y = (x[:, :, 1:] + 1).reshape(x.shape[0], -1)
            return y * 2, y + 1

        x = torch.randn(3, 8, 7, device=device)
        torch._dynamo.mark_dynamic(x, 1)
        torch._dynamo.mark_dynamic(x, 2)
        with config.patch(
            {
                "avoid_modular_indexing": None,
                "test_configs.raise_on_modular_indexing": False,
                "realize_modular_view_min_numel": 1,
            }
        ):
            if V.choices.use_modular_indexing(device, numel=x.numel(), kind="view"):
                self.check(fn, x)
            else:
                # realized: the kernel indices stay affine
                with config.patch({"test_configs.raise_on_modular_indexing": True}):
                    self.check(fn, x)

    def test_affine_backend_auto_mode(self, device):
        # a backend declaring PREFER_AFFINE_INDEXING gets affine indices in
        # automatic mode end to end: the merged view, the index arithmetic,
        # the split reduction and the loop reindexing that fusion would apply
        # all consult the device of the buffer being lowered or fused
        from torch._inductor.codegen.common import (
            BackendFeature,
            device_codegens,
            init_backend_registration,
        )

        init_backend_registration()
        device_type = torch.device(device).type
        codegen = device_codegens[device_type]
        # the registered constructor is a lambda picking the configured
        # backend; subclass what it builds
        scheduling_cls = type(codegen.scheduling(None))

        class AffineScheduling(scheduling_cls):  # type: ignore[misc,valid-type]
            def get_backend_features(self, device):
                return OrderedSet(
                    [
                        *super().get_backend_features(device),
                        BackendFeature.PREFER_AFFINE_INDEXING,
                    ]
                )

        def merge_and_gather(a, b):
            i = torch.arange(32, device=a.device)
            y = (a.permute(0, 2, 1) + b).reshape(a.shape[0], -1)
            return y[:, i % 8].sum(0) + y.sum()

        def rms(x, b, w):
            h = (x + b[:, None]).view(-1, 128)
            var = (h * h).mean(-1, keepdim=True)
            return h * torch.rsqrt(var + 1e-6) * w

        def split(x, y):
            return (x * y).sum()

        a = torch.randn(4, 8, 16, device=device)
        b = torch.randn(4, 16, 8, device=device)
        x = torch.randn(256, 8192, device=device)
        bias = torch.randn(256, device=device)
        w = torch.randn(128, device=device)
        xs = torch.randn(1000, 3, 65, device=device)
        ys = torch.randn(1000, 1, 1, device=device)
        affine = dataclasses.replace(codegen, scheduling=AffineScheduling)
        with (
            mock.patch.dict(device_codegens, {device_type: affine}),
            config.patch(
                {
                    "avoid_modular_indexing": None,
                    "test_configs.raise_on_modular_indexing": True,
                }
            ),
        ):
            self.assertFalse(V.choices.use_modular_indexing(device, kind="view"))
            self.check(merge_and_gather, a, b)
            self.check(rms, x, bias, w)
            self.check_split_reduction(split, xs, ys)

    def test_choices_override_realizes_merge(self, device):
        class AlwaysAffine(InductorChoices):
            def use_modular_indexing(
                self, device, *, numel=None, reduction_numel=None, kind
            ):
                return False

        def fn(a, b):
            return (a.permute(0, 2, 1) + b).reshape(a.shape[0], -1) * 2

        a = torch.randn(4, 8, 16, device=device)
        b = torch.randn(4, 16, 8, device=device)
        with (
            V.set_choices_handler(AlwaysAffine()),
            config.patch(
                {
                    "avoid_modular_indexing": False,
                    "test_configs.raise_on_modular_indexing": True,
                }
            ),
        ):
            self.check(fn, a, b, kernel_count=1)

    @config.patch(loop_ordering_after_fusion=True)
    def test_decision_receives_sizes(self, device):
        # every call site tells the decision how many elements the affected
        # kernel touches, and a split reduction also how many of them each
        # output reduces, so that an override can depend on the size
        calls: dict[str, set[tuple[int | None, int | None]]] = {}

        class Recording(InductorChoices):
            def use_modular_indexing(
                self, device, *, numel=None, reduction_numel=None, kind
            ):
                sizes = tuple(
                    None if n is None else int(n) for n in (numel, reduction_numel)
                )
                calls.setdefault("view" if callable(kind) else kind, set()).add(sizes)
                return super().use_modular_indexing(
                    device, numel=numel, reduction_numel=reduction_numel, kind=kind
                )

        def roll(x):
            return torch.roll(x, 3, 1) + 1

        def index(x):
            i = torch.arange(16, device=x.device)
            return x[i % 4] + x[i // 2]

        def reduction(x, y):
            return (x * y).sum((1, 2))

        def reindex(x, b, w):
            h = (x + b[:, None]).view(-1, 128)
            var = (h * h).mean(-1, keepdim=True)
            return h * torch.rsqrt(var + 1e-6) * w

        x = torch.randn(4, 64, 4097, device=device)
        y = torch.randn(4, 64, 1, device=device)
        h = torch.randn(256, 8192, device=device)
        b = torch.randn(256, device=device)
        w = torch.randn(128, device=device)
        with V.set_choices_handler(Recording()):
            self.check(roll, torch.randn(4, 16, device=device))
            self.check(index, torch.randn(8, 3, device=device))
            self.check(reduction, x, y)
            self.check(reindex, h, b, w)
        self.assertEqual(calls["roll"], {(64, None)})
        self.assertEqual(calls["index"], {(48, None)})
        self.assertEqual(calls["view"], {(h.numel(), None)})
        if device != "cpu":
            # the CPU backend neither splits reductions nor reindexes loops
            reduction_sizes = {(x.numel(), x[0].numel())}
            self.assertEqual(calls["reduction"], reduction_sizes)
            self.assertEqual(calls["reduction_linear"], reduction_sizes)
            self.assertEqual(calls["reindex"], {(h.numel(), None)})

    def test_auto_mode_keeps_broadcast_merge_inlined(self, device):
        # the only modular load is the table broadcast over the batch (the
        # labels in the causal-LM loss backward, position embeddings): its
        # index arithmetic is negligible next to the affine traffic, so the
        # merge is inlined even above the size threshold
        def fn(a, p):
            return (a + p[None]).view(-1, a.shape[-1]) * 2

        a = torch.randn(8, 8, 16, device=device)
        p = torch.randn(8, 16, device=device)
        with config.patch(
            {
                "avoid_modular_indexing": None,
                "test_configs.raise_on_modular_indexing": False,
                "realize_modular_view_min_numel": 1,
            }
        ):
            if V.choices.use_modular_indexing(device, numel=1024, kind="view_linear"):
                self.check(fn, a, p, kernel_count=1)
                self.assertEqual(metrics.ir_nodes_pre_fusion, 1)
            else:
                self.check(fn, a, p)

    def test_auto_mode_keeps_row_major_merge_inlined(self, device):
        # a row-major merge of fresh compute: the loads are affine once
        # inlined, so there is nothing to gain from realizing it even above
        # the size threshold
        def fn(a, b):
            return torch.nn.functional.gelu(a + b).view(-1, a.shape[-1]) * 2

        a = torch.randn(4, 8, 16, device=device)
        b = torch.randn(4, 8, 16, device=device)
        with config.patch(
            {
                "avoid_modular_indexing": None,
                "test_configs.raise_on_modular_indexing": True,
                "realize_modular_view_min_numel": 1,
            }
        ):
            if V.choices.use_modular_indexing(device, numel=512, kind="view_linear"):
                self.check(fn, a, b, kernel_count=1)
                self.assertEqual(metrics.ir_nodes_pre_fusion, 1)
            else:
                self.check(fn, a, b)

    def test_auto_mode_keeps_dynamic_flatten_inlined(self, device):
        # the merged dim's size is its own symbol, equal to the product of the
        # dims it merges only through the view's guard: still a row-major
        # merge, which stays inlined above the size threshold
        def fn(x, y):
            return (x + 1).view(y.shape) + y

        # five merged dims: the shape guard is not turned into a replacement
        x = torch.randn(2, 3, 4, 5, 8, device=device)
        y = torch.randn(960, device=device)
        for i in range(x.dim()):
            torch._dynamo.mark_dynamic(x, i)
        torch._dynamo.mark_dynamic(y, 0)
        with config.patch(
            {
                "avoid_modular_indexing": None,
                "test_configs.raise_on_modular_indexing": False,
                "realize_modular_view_min_numel": 1,
            }
        ):
            if V.choices.use_modular_indexing(device, numel=960, kind="view_linear"):
                self.check(fn, x, y, kernel_count=1)
                self.assertEqual(metrics.ir_nodes_pre_fusion, 1)
            else:
                self.check(fn, x, y)

    def test_auto_mode_row_major_reduction_keeps_flat_split(self, device):
        # reduced dims that are row-major contiguous in every operand keep
        # the flat split where the backend decides (the kernels are those of
        # the option being off); an operand broadcast over the last dim makes
        # the flat split index it with a FloorDiv, which the heuristic avoids
        def fn(x):
            return x.sum((1, 2))

        def fn_broadcast(x, y):
            return (x * y).sum((1, 2))

        x = torch.randn(4, 64, 4097, device=device)
        y = torch.randn(4, 64, 1, device=device)
        with config.patch(avoid_modular_indexing=None):
            if device == "cpu" or not V.choices.use_modular_indexing(
                device, kind="reduction_linear"
            ):
                self.check(fn, x)
                return
            codes = []
            for avoid in (False, None):
                torch._dynamo.reset()
                with config.patch(
                    {
                        "avoid_modular_indexing": avoid,
                        "test_configs.raise_on_modular_indexing": False,
                    }
                ):
                    code = run_and_get_triton_code(torch.compile(fn), x)
                codes.append(re.sub(r"# AOT ID: .*", "", code))
            self.assertEqual(*codes)
            torch._dynamo.reset()
            if not V.choices.use_modular_indexing(device, kind="reduction"):
                self.check(fn_broadcast, x, y, kernel_count=2)

    def test_auto_mode_sibling_reductions_split_alike(self, device):
        # x.sum keeps the flat split on its own (row-major operand) and the
        # sum with an operand broadcast over the last dim gets the
        # dim-aligned one; in one graph both follow the first one lowered,
        # so their first stages still fuse as they do with the option off
        def aligned_first(x, y):
            return (x * y).sum((1, 2)), x.sum((1, 2))

        def flat_first(x, y):
            return x.sum((1, 2)), (x * y).sum((1, 2))

        x = torch.randn(4, 64, 4097, device=device)
        y = torch.randn(4, 64, 1, device=device)
        for fn in (aligned_first, flat_first):
            kernel_counts = []
            for avoid in (False, None):
                torch._dynamo.reset()
                with config.patch(
                    {
                        "avoid_modular_indexing": avoid,
                        "test_configs.raise_on_modular_indexing": False,
                    }
                ):
                    self.check(fn, x, y)
                kernel_counts.append(metrics.generated_kernel_count)
            self.assertEqual(*kernel_counts)

    def test_avg_pool2d_backward_with_padding(self, device):
        # the window bounds are FloorDiv/Min of the output index and reach the
        # grad load through indirect_indexing
        def fn(x):
            return F.avg_pool2d(x, 3, 2, 1, count_include_pad=False).square().sum()

        x = torch.randn(2, 3, 17, 19, device=device, requires_grad=True)
        expected = torch.autograd.grad(fn(x), x)
        actual = torch.autograd.grad(torch.compile(fn)(x), x)
        self.assertEqual(actual, expected)


instantiate_device_type_tests(AvoidModularIndexingTest, globals(), allow_xpu=True)


class _SizeVarsGraph:
    """
    Enough of a graph for AlignedSplit.map_index to pick the mask's dtype and
    for Reduction._split_reduction_ranges to record its decisions.
    """

    sizevars = SizeVarAllocator()

    def __init__(self):
        self.reductions_keeping_flat_split = {}


class _IndexOps:
    """Enough of an ops handler for AlignedSplit.map_index to build its mask."""

    def index_expr(self, expr, dtype):
        return expr

    def lt(self, a, b):
        return sympy.Lt(a, b)


def _load_broadcast_operand(index, reduction_index):
    """
    The loader of an operand broadcast over the trailing reduction dims: the
    flat split indexes it with a FloorDiv of the flattened reduction index.
    """
    return ops.load("y", reduction_index[0])


class SplitReductionRangesTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def aligned_split(self, reduction_ranges, split, load=None, device="cpu"):
        with V.set_graph_handler(_SizeVarsGraph()):
            return ir.Reduction._split_reduction_ranges(
                torch.device(device),
                [load] if load is not None else [],
                [],
                reduction_ranges,
                split,
            )

    @parametrize(
        "reduction_ranges,split",
        [
            subtest(((1000, 4), 900), name="uneven_candidate_divides"),
            subtest(((10007, 2), 1181), name="prime_dim"),
            subtest(((8, 384, 512), 1181), name="chunk_inner_dim"),
            subtest(((32, 7, 7), 13), name="small_dims"),
            subtest(((64, 196, 512), 16), name="even_leading_dim"),
        ],
    )
    @config.patch(avoid_modular_indexing=True)
    def test_chunks_cover_boundary_dim(self, reduction_ranges, split):
        aligned = self.aligned_split(reduction_ranges, split)
        outer, inner = aligned.outer_ranges, aligned.inner_ranges
        k = len(outer) - 1
        self.assertEqual([int(s) for s in outer[:-1]], list(reduction_ranges[:k]))
        self.assertEqual([int(s) for s in inner[1:]], list(reduction_ranges[k + 1 :]))
        self.assertEqual(int(aligned.boundary_size), reduction_ranges[k])
        self.assertIsNone(aligned.perm)
        chunks, chunk = int(outer[-1]), int(inner[0])
        # the chunks cover the boundary dim and none of them is empty; the
        # aligned loader masks the tail exactly when chunks * chunk != size
        self.assertGreaterEqual(chunks * chunk, reduction_ranges[k])
        self.assertLess((chunks - 1) * chunk, reduction_ranges[k])
        self.assertEqual(aligned.need_mask, chunks * chunk != reduction_ranges[k])
        self.assertEqual(int(aligned.split), math.prod(reduction_ranges[:k]) * chunks)

    def test_map_index_permutation(self):
        # reduction dims (5, 11) with the dense dim 0 reduced innermost: the
        # permuted dims (11, 5) split into 4 chunks of 3 and the first stage
        # iterates [*ranges, 4] x [3, 5]; map_index hands the loader the
        # original dim order and masks the chunk tail past 11
        aligned = ir.AlignedSplit(
            [sympy.Integer(4)],
            [sympy.Integer(3), sympy.Integer(5)],
            sympy.Integer(11),
            [1, 0],
        )
        self.assertTrue(aligned.need_mask)
        self.assertEqual(int(aligned.split), 4)
        i0, o0, r0, r1 = sympy.symbols("i0 o0 r0 r1")
        with V.set_graph_handler(_SizeVarsGraph()), V.set_ops_handler(_IndexOps()):
            index, reduction, mask = aligned.map_index(1, [i0, o0], [r0, r1])
        self.assertEqual(index, [i0])
        self.assertEqual(reduction, [r1, 3 * o0 + r0])
        self.assertEqual(mask, sympy.Lt(3 * o0 + r0, 11))

    def test_disabled_without_option(self):
        with config.patch(avoid_modular_indexing=False):
            self.assertIsNone(self.aligned_split((1000, 4), 900))

    @config.patch(avoid_modular_indexing=None)
    def test_batch_invariant_keeps_flat_split(self):
        def aligned():
            return self.aligned_split((64, 4097), 33, _load_broadcast_operand, "cuda")

        self.assertIsNotNone(aligned())
        with config.patch(batch_invariant=True):
            self.assertIsNone(aligned())

    @config.patch(avoid_modular_indexing=True)
    def test_one_reduction_dim_keeps_flat_split(self):
        self.assertIsNone(self.aligned_split((100003,), 13))
        self.assertIsNone(self.aligned_split((1, 100003, 1), 13))

    @config.patch(avoid_modular_indexing=None)
    def test_row_major_reduction_keeps_flat_split(self):
        # reduced dims that are row-major contiguous in the operand: the flat
        # split leaves only the modulus of its masked tail, which Triton GPUs
        # keep and a forced option does not
        def load_row_major(index, reduction_index):
            return ops.load("x", 4097 * reduction_index[0] + reduction_index[1])

        self.assertIsNone(self.aligned_split((64, 4097), 33, load_row_major, "cuda"))
        with config.patch(avoid_modular_indexing=True):
            self.assertIsNotNone(
                self.aligned_split((64, 4097), 33, load_row_major, "cuda")
            )

    @config.patch(avoid_modular_indexing=None)
    def test_reductions_over_the_same_ranges_split_alike(self):
        # the first reduction of a graph decides for the later ones over the
        # same ranges that read one of its buffers, whose first stages could
        # not fuse with it otherwise
        cuda = torch.device("cuda")

        def split(load, reduction_ranges=(64, 4097), ranges=()):
            args = (cuda, [load], list(ranges), reduction_ranges, 33)
            return ir.Reduction._split_reduction_ranges(*args)

        def row_major(name, width=4097):
            def load(index, reduction_index):
                return ops.load(name, width * reduction_index[0] + reduction_index[1])

            return load

        def x_times_broadcast(index, reduction_index):
            y = _load_broadcast_operand(index, reduction_index)
            return ops.mul(row_major("x")(index, reduction_index), y)

        with V.set_graph_handler(_SizeVarsGraph()):
            self.assertIsNotNone(split(x_times_broadcast))
            self.assertIsNotNone(split(row_major("x")))
            # no common buffer, other reduction ranges, other ranges
            self.assertIsNone(split(row_major("z")))
            self.assertIsNone(split(row_major("x", 8194), (32, 8194)))
            self.assertIsNone(split(row_major("x"), ranges=[sympy.Integer(4)]))
        with V.set_graph_handler(_SizeVarsGraph()):
            self.assertIsNone(split(row_major("x")))
            self.assertIsNone(split(x_times_broadcast))
            # y is read by a reduction that kept the flat split, w by none
            self.assertIsNone(split(_load_broadcast_operand))
            self.assertIsNotNone(split(lambda index, rindex: ops.load("w", rindex[0])))


instantiate_parametrized_tests(SplitReductionRangesTest)

if __name__ == "__main__":
    if HAS_CPU or HAS_GPU:
        run_tests()
