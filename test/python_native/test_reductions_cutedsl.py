# Owner(s): ["module: dsl-native-ops"]
#
# Wiring tests for routing, fallback, and CUDA graph capture, plus numerics against ATen
# for the dtypes, dimension forms, and layouts the overrides serve.

import contextlib
import functools
import os
import subprocess
import sys
import unittest
from unittest import mock

import torch
from torch._native import cutedsl_utils as cu
from torch._native.ops.reductions import cutedsl_impl, overrides as ov
from torch._native.utils import capability as cap
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    ops,
)
from torch.testing._internal.common_methods_invocations import op_db
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    skipIfTorchDynamo,
    TestCase,
)


def _disabled():
    return torch.backends.python_native.cutedsl.disabled()


@contextlib.contextmanager
def _aot_masked():
    # Native-AOT-covered calls skip the overrides, so tests of the overrides mask AOT.
    from torch import _native

    enabled = _native.aot_enabled()
    _native.set_aot_enabled(False)
    try:
        yield
    finally:
        _native.set_aot_enabled(enabled)


_TOL = {
    torch.float16: {"atol": 1e-2, "rtol": 1e-2},
    torch.bfloat16: {"atol": 1e-2, "rtol": 1e-2},
    torch.float32: {"atol": 1e-4, "rtol": 1e-4},
}
_OVERRIDDEN = ("sum", "mean", "amax", "amin", "prod")


def _served(call):
    """Return call's result and how many override calls served it: each adds one replay
    entry for its metadata."""
    from torch._native.ops.reductions import kernel_general as kg

    kg._REPLAYS.clear()
    with _aot_masked():
        out = call()
    return out, len(kg._REPLAYS)


def _overrides_inactive():
    """Why the overrides serve nothing here, or None when they are active."""
    # `cu.register_op_override` drops every registration when the runtime is
    # missing, disabled, or not known-good, so these tests would find no overrides.
    if (
        not cu.runtime_available()
        or cu.check_native_jit_disabled()
        or not cu._version_is_ok()
    ):
        return "CuTeDSL runtime unavailable, disabled, or at an unsupported version"
    major = torch.cuda.get_device_capability()[0]
    if torch.version.hip or major not in ov._ARCH_MAJORS:
        return "the overrides serve SM90 and SM100-family CUDA GPUs only"
    return None


class TestCuTeDSLReductionWiring(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        reason = _overrides_inactive()
        if reason is not None:
            self.skipTest(reason)
        # The tests count served calls in replay entries, which sum and prod calls served
        # first by register_to_dispatch's inner-tree family do not add.
        if cutedsl_impl._INNER_TREE_ENABLED:
            self.skipTest("PYTORCH_SUM_INNER_TREE routes sum and prod elsewhere first")

    def _run(self, call):
        return _served(call)

    def _check(self, call, fired=1, **tol):
        got, fires = self._run(call)
        self.assertEqual(fires, fired)
        with _disabled():
            ref = call()
        self.assertEqual(got, ref, **tol)

    def test_per_overload_opt_out(self, device):
        """Disable every override by the overload names the overrides document."""
        x = torch.randn(128, 512, device=device)
        op_names = ("sum", "mean", "prod", "amax", "amin")
        out = torch.empty(128, device=device)
        calls = [functools.partial(getattr(torch, op), x, dim=-1) for op in op_names]
        calls += [functools.partial(c, out=out) for c in calls]
        names = ("sum.dim_IntList", "mean.dim", "prod.dim_int", "amax", "amin")
        names += ("sum.IntList_out", "mean.out", "prod.int_out", "amax.out", "amin.out")
        with torch.backends.python_native.operations_disabled(*names):
            self.assertEqual([self._run(call)[1] for call in calls], [0] * len(calls))
        self.assertEqual([self._run(call)[1] for call in calls], [1] * len(calls))

    def test_dsl_opt_out(self, device):
        """Serve nothing under cutedsl.disabled()."""
        x = torch.randn(128, 512, device=device)
        call = functools.partial(torch.sum, x, dim=-1)
        with _disabled():
            self.assertEqual(self._run(call)[1], 0)
        self.assertEqual(self._run(call)[1], 1)

    def test_unimportable_runtime_falls_back(self, device):
        """A CuTeDSL that fails to import declines served eager calls to ATen instead of
        raising. Registration checks only the package spec, so blocking cutlass.cute in
        a fresh process leaves the overrides installed."""
        script = """
import sys
import torch
sys.modules["cutlass.cute"] = None
from torch._native.ops.reductions import overrides as ov
x = torch.randn(128, 512, device="cuda")
ops = torch.backends.python_native.get_dsl_operations("cutedsl")
assert "sum.dim_IntList" in ops and ov._dtype_cond(x, -1), "the call would not be served"
got = torch.sum(x, dim=-1)
with torch.backends.python_native.cutedsl.disabled():
    want = torch.sum(x, dim=-1)
# The routed call, not the print below, ran the check.
print(torch.equal(got, want), ov._runtime_ok.cache_info().misses, ov._runtime_ok())
"""
        # PYTORCH_SUM_INNER_TREE registers without the runtime hook; keep both gates off.
        skip = ("PYTORCH_SUM_INNER_TREE", "PYTORCH_NATIVE_INNER_TREE")
        env = {k: v for k, v in os.environ.items() if k not in skip}
        env["TORCH_DISABLE_NATIVE_AOT"] = "1"
        cmd = [sys.executable, "-c", script]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.split()[-3:], ["True", "1", "False"])
        # The broad except must not hide a real import error here.
        self.assertTrue(ov._runtime_ok())

    def test_unsupported_dtype_falls_back(self, device):
        """Leave unsupported dtypes to ATen instead of entering a mismatched kernel."""
        xi = torch.randint(0, 9, (64, 64), device=device)
        self.assertEqual(self._run(lambda: torch.sum(xi, dim=-1))[1], 0)
        xd = torch.randn(64, 64, device=device, dtype=torch.float64)
        self.assertEqual(self._run(lambda: torch.sum(xd, dim=-1))[1], 0)

    def test_full_prod_falls_back(self, device):
        """Leave full prod, which has no override, to ATen."""
        x = torch.rand(64, 96, device=device) + 0.5
        self.assertEqual(self._run(lambda: torch.prod(x))[1], 0)

    @parametrize("op", _OVERRIDDEN)
    def test_out_overloads_are_served(self, device, op):
        """Serve the dim-taking out= overloads into contiguous, offset, strided, keepdim
        and empty outs, computing in out's dtype as ATen does."""
        fn = getattr(torch, op)
        x = torch.randn(64, 96, device=device) * 0.01 + 1.0
        outs = {
            "contiguous": lambda: torch.empty(64, device=device),
            "offset": lambda: torch.empty(65, device=device)[1:],
            "strided": lambda: torch.empty(64, 2, device=device)[:, 0],
            "empty": lambda: torch.empty(0, device=device),
        }
        for name, make in outs.items():
            with self.subTest(out=name):
                self._check(lambda: fn(x, 1, out=make()), **_TOL[torch.float32])
        keepdim = lambda: fn(x, 1, True, out=torch.empty(64, 1, device=device))  # noqa: E731
        self._check(keepdim, **_TOL[torch.float32])
        if op in ("amax", "amin"):
            self._check(lambda: fn(x, [], out=torch.empty((), device=device)))
            # ATen raises unless out keeps the input dtype.
            wide = torch.empty(64, device=device)
            with self.assertRaisesRegex(RuntimeError, "dtype"):
                self._run(lambda: fn(x.half(), 1, out=wide))
            return
        for xi, out_dtype in ((x.bfloat16(), torch.float32), (x, torch.float16)):
            with self.subTest(dtype=out_dtype):
                out = lambda: torch.empty(64, device=device, dtype=out_dtype)  # noqa: E731
                self._check(lambda: fn(xi, 1, out=out()), **_TOL[out_dtype])
        # ATen raises for a dtype= that differs from out's.
        out = torch.empty(64, device=device)
        with self.assertRaisesRegex(RuntimeError, "dtype"):
            self._run(lambda: fn(x, 1, dtype=torch.float16, out=out))

    def test_out_semantics_follow_aten(self, device):
        """Resize a mismatched out with ATen's warning, stage an out that is a view of
        the input, and leave internally overlapping and fp64 outs to ATen."""
        x = torch.randn(64, 96, device=device)
        resized = torch.empty(7, device=device)
        with self.assertWarnsRegex(UserWarning, "An output with one or more elements"):
            got, fires = self._run(lambda: torch.sum(x, 1, out=resized))
        self.assertEqual((fires, got.shape), (1, (64,)))
        with _disabled():
            want = torch.sum(x, 1)
        self.assertEqual(got, want, **_TOL[torch.float32])
        # A contiguous out in the input's storage is staged through a fresh result.
        y = x.clone()
        self.assertEqual(self._run(lambda: torch.sum(y, 0, out=y[0]))[1], 1)
        with _disabled():
            self.assertEqual(y[0], torch.sum(x, 0), **_TOL[torch.float32])
        # mean.dtype_out redispatches to mean.out.
        scalar = torch.empty((), device=device)
        self.assertEqual(self._run(lambda: torch.mean(x, out=scalar))[1], 1)
        expanded = lambda: torch.empty(1, device=device).expand(64)  # noqa: E731
        self._check(lambda: torch.sum(x, 1, out=expanded()), fired=0)
        wide = lambda: torch.empty(64, device=device, dtype=torch.float64)  # noqa: E731
        self._check(lambda: torch.sum(x, 1, out=wide()), fired=0)

    def test_sum_out_is_served(self, device):
        """Serve aten::sum.out, which routes through sum.default to sum.dim_IntList."""
        x = torch.randn(128, 512, device=device)
        out = torch.empty((), device=device)
        got, fires = self._run(lambda: torch.ops.aten.sum.out(x, out=out))
        self.assertEqual(fires, 1)
        with _disabled():
            ref = torch.sum(x)
        self.assertEqual(got, ref, **_TOL[torch.float32])

    @parametrize(
        "dim", [-1, 0, None], name_fn=lambda d: "all" if d is None else f"dim{d}"
    )
    def test_noncontiguous_is_served(self, device, dim):
        """Serve noncontiguous dimension and full reductions through indexed addressing."""
        xt = (torch.rand(64, 128, device=device) + 0.5).t()
        self._check(lambda: torch.sum(xt, dim=dim), **_TOL[torch.float32])

    def test_strided_layouts_are_served(self, device):
        """Serve sliced, permuted, and zero-stride inputs through the general decode."""
        base = torch.rand(8, 33, 64, device=device) + 0.5
        xp = base[:, 1:, ::2].permute(2, 0, 1)
        xe = (torch.rand(1, 512, device=device) + 0.5).expand(64, 512)
        calls = [
            lambda: torch.sum(xp, dim=1),
            lambda: torch.amax(xp, dim=(0, 2)),
            lambda: torch.mean(xp),
            lambda: torch.sum(xe, dim=0),
            lambda: torch.sum(xe, dim=-1),
            lambda: torch.amin(xe),
        ]
        for call in calls:
            self._check(call, **_TOL[torch.float32])

    def test_scalar_is_served(self, device):
        """Serve 0-d inputs, whose dims wrap as if they had one, through the catch-all."""
        s = torch.tensor(3.5, device=device)
        for call in (
            lambda: torch.sum(s),
            lambda: torch.mean(s, dim=0, keepdim=True),
            lambda: torch.amax(s, dim=-1),
            lambda: torch.prod(s, 0),
        ):
            self._check(call, atol=0, rtol=0)
        with self.assertRaisesRegex(IndexError, "Dimension out of range"):
            torch.sum(s, dim=1)

    def test_invalid_dim_defers_to_aten(self, device):
        """Preserve ATen validation for out-of-range and duplicate dimensions."""
        x = torch.randn(4, 5, 6, device=device)
        with self.assertRaisesRegex(IndexError, "Dimension out of range"):
            torch.sum(x, dim=3)
        with self.assertRaisesRegex(RuntimeError, "appears multiple times"):
            torch.sum(x, dim=(0, 0))

    def test_misaligned_and_empty_inputs_are_served(self, device):
        """Serve misaligned and empty inputs through the catch-all, leaving ATen's
        errors for empty amax and amin reductions."""
        flat = torch.rand(128 * 512 + 1, device=device, dtype=torch.float16)
        misaligned = flat[1:].view(128, 512)
        self.assertNotEqual(misaligned.data_ptr() % 16, 0)
        empty = torch.empty(0, 64, device=device)
        for call in (
            lambda: torch.sum(misaligned, dim=-1),
            lambda: torch.sum(empty, dim=0),
            lambda: torch.prod(empty, 0),
            lambda: torch.mean(empty, dim=0),
        ):
            self._check(call, **_TOL[torch.float16])
        self._check(lambda: torch.amin(misaligned, dim=0), atol=0, rtol=0)
        self._check(lambda: torch.amax(empty, dim=-1))
        with self.assertRaisesRegex(RuntimeError, "reduction dim to be specified"):
            torch.amax(empty)
        with self.assertRaisesRegex(
            IndexError, "reduction dim 0 to have non-zero size"
        ):
            torch.amin(empty, dim=0)

    def test_neg_view_declines(self, device):
        """Decline negative views in the condition; dispatch resolves them before CUDA."""
        xn = torch._neg_view(torch.rand(128, 512, device=device))
        self.assertFalse(ov._cond(xn, -1))
        # The Negative fallback clones the view, so the CUDA kernel serves the clone.
        self._check(lambda: torch.sum(xn, dim=-1), **_TOL[torch.float32])

    def test_cow_tensors_survive_the_conditions(self, device):
        """Serve copy-on-write inputs without materializing them."""
        base = torch.randn(128, 512, device=device) * 0.01 + 1.0
        if not torch._C._is_cow_tensor(torch._lazy_clone(base)):
            self.skipTest("allocator does not support COW sharing")
        for op in _OVERRIDDEN:
            x = torch._lazy_clone(base)
            data_ptr = x.const_data_ptr()
            with self.subTest(op=op):
                call = functools.partial(getattr(torch, op), x, dim=-1)
                self._check(call, **_TOL[torch.float32])
                self.assertTrue(torch._C._is_cow_tensor(x))
                self.assertEqual(x.const_data_ptr(), data_ptr)

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "needs >= 2 GPUs")
    def test_other_device_is_served(self, device):
        """Serve tensors on a non-current device under that device's guard."""
        if torch.cuda.get_device_capability(1)[0] not in ov._ARCH_MAJORS:
            self.skipTest("the overrides do not serve cuda:1's architecture")
        x = torch.randn(128, 512, device="cuda:1")
        self._check(lambda: torch.sum(x, dim=-1), **_TOL[torch.float32])

    @parametrize("op", ["sum", "mean", "prod", "amax", "amin"])
    @dtypes(torch.float16, torch.bfloat16, torch.float32)
    def test_matches_aten(self, device, dtype, op):
        """Match ATen across input dtypes, negative and unsorted keepdim dims, and full
        reductions; amax and amin exactly."""
        x = torch.rand(6, 33, 40, device=device, dtype=dtype) + 0.5
        if op == "prod":
            # Keep the products near 1 so atol=1e-2 does not swallow them.
            x = torch.randn(6, 33, 40, device=device, dtype=dtype) * 0.01 + 1.0
        exact = op in ("amax", "amin")
        tolerance = {"atol": 0, "rtol": 0} if exact else _TOL[dtype]
        fn = getattr(torch, op)
        calls = [
            lambda: fn(x, dim=1),
            lambda: fn(x, dim=1, keepdim=True),
            lambda: fn(x, dim=-1, keepdim=True),
        ]
        if op != "prod":
            # amax and amin spell reduce-all as an empty dim list, not None.
            all_dims = () if op in ("amax", "amin") else None
            calls += [
                lambda: fn(x, dim=(0, 2), keepdim=True),
                lambda: fn(x, dim=(2, 0), keepdim=True),
                lambda: fn(x),
                lambda: fn(x, dim=all_dims, keepdim=True),
            ]
        for call in calls:
            self._check(call, **tolerance)

    @parametrize("op", ["sum", "mean", "prod", "amax", "amin"])
    def test_keepdim_results_do_not_alias(self, device, op):
        """Return fresh keepdim results, as ATen does, below autograd (a custom_op
        forward), where reshape returns a view."""
        x = torch.randn(8, 64, device=device)
        fn = getattr(torch, op)
        calls = [lambda: fn(x, -1, keepdim=True)]
        if op != "prod":
            # prod.dim_int takes one dim; amax and amin spell reduce-all as ().
            all_dims = () if op in ("amax", "amin") else None
            calls.append(lambda: fn(x, dim=all_dims, keepdim=True))
        for call in calls:
            with torch._C._AutoDispatchBelowAutograd():
                out, fires = self._run(call)
            self.assertEqual(fires, 1)
            self.assertIsNone(out._base)

    @parametrize("op", ["amax", "amin"])
    def test_nan_propagates(self, device, op):
        """Propagate NaN through dimension and full reductions like ATen."""
        x = torch.rand(128, 512, device=device)
        x[3, 7] = float("nan")
        x[100, 500] = float("nan")
        fn = getattr(torch, op)
        for call in (lambda: fn(x, dim=-1), lambda: fn(x, dim=0), lambda: fn(x)):
            self._check(call, atol=0, rtol=0)

    @parametrize("op", ["sum", "mean", "prod"])
    def test_out_dtype_contract(self, device, op):
        """Serve every fp16, bf16 and fp32 request, rounding the input to a narrower
        requested dtype as ATen does, and leave fp64 requests to ATen."""
        fn = getattr(torch, op)
        x16 = torch.rand(64, 96, device=device, dtype=torch.float16) + 0.5
        if op == "prod":
            # Keep the 96-long products near 1 so atol=1e-2 does not swallow them.
            x16 = torch.randn(64, 96, device=device, dtype=torch.float16) * 0.01 + 1.0
        xb = x16.bfloat16()
        x32 = x16.float()
        # fp16's range ends below 7e4, so the cast input overflows to +-inf, from fp32
        # and from bf16.
        big = torch.tensor([[7e4, -7e4]] * 32, device=device)
        served = (
            (x16, torch.float32),
            (xb, torch.float32),
            (xb, torch.bfloat16),
            (big, torch.float16),
            (big.bfloat16(), torch.float16),
            (x16, torch.bfloat16),
            (xb, torch.float16),
            (x32, torch.bfloat16),
        )
        for x, out_dtype in served:
            call = functools.partial(fn, x, dim=1, dtype=out_dtype)
            self._check(call, **_TOL[out_dtype])
        self._check(functools.partial(fn, x32, dim=1, dtype=torch.float64), fired=0)

    def test_reduce_all_dtype(self, device):
        """Serve reduce-all requests that widen fp16 and bf16 to fp32 or narrow the
        input, with keepdim."""
        x16 = torch.rand(64, 96, device=device, dtype=torch.float16) + 0.5
        xb = x16.bfloat16()
        f32, bf16 = torch.float32, torch.bfloat16
        calls = (
            (f32, lambda: torch.sum(x16, dtype=f32)),
            (f32, lambda: torch.mean(xb, dim=None, dtype=f32)),
            (f32, lambda: torch.sum(xb, dim=None, keepdim=True, dtype=f32)),
            (f32, lambda: torch.mean(x16, dim=None, keepdim=True, dtype=f32)),
            (bf16, lambda: torch.sum(x16.float(), dtype=bf16)),
            (bf16, lambda: torch.mean(x16, dim=None, keepdim=True, dtype=bf16)),
        )
        for out_dtype, call in calls:
            self._check(call, **_TOL[out_dtype])

    def test_inner_tree_env_orders_served_calls(self, device):
        """Serve calls under PYTORCH_NATIVE_INNER_TREE in the inner-tree order."""
        import cutlass

        from torch._native.ops.reductions import (
            kernel_general as kg,
            kernel_rowtile as rt,
            traits as T,
        )

        # Order-sensitive values (test_sum_cutedsl's), so the two orders' bits differ.
        values = torch.arange(128 * 512, device=device, dtype=torch.float64)
        x = (((values % 29) - 14) / 29 + ((values % 7) - 3) / 13).float().view(128, 512)
        with mock.patch.dict(os.environ, {rt._INNER_TREE_ENV: "1"}):
            got, fires = self._run(lambda: torch.sum(x, dim=-1))
        self.assertEqual(fires, 1)
        trait = T.SumOps(acc=cutlass.Float32)
        want = kg.reduce_dim(trait, "ref", x, [1], torch.float32, order="inner_tree")
        self.assertEqual(got, want, atol=0, rtol=0)
        with _disabled():
            self.assertEqual(got, x.double().sum(-1).float(), **_TOL[torch.float32])
        with mock.patch.dict(os.environ, {rt._INNER_TREE_ENV: "0"}):
            unordered, fires = self._run(lambda: torch.sum(x, dim=-1))
        self.assertEqual(fires, 1)
        self.assertFalse(torch.equal(unordered, got))

    def test_graph_capturable(self, device):
        """Keep core reduction overrides capture-safe and reading live input on replay."""
        x = torch.randn(8192, 1024, device=device)
        f = lambda: torch.sum(x, dim=-1)  # noqa: E731
        self.assertEqual(self._run(f)[1], 1)
        with _aot_masked():
            for _ in range(2):
                f()
            torch.cuda.synchronize()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    f()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            # Capture replays the launches the first call recorded.
            with torch.cuda.graph(g):
                out = f()
        for _ in range(2):
            with _disabled():
                ref = f()
            g.replay()
            self.assertEqual(out, ref, **_TOL[torch.float32])
            x.copy_(torch.randn_like(x))
        # A shape first seen inside capture records its launches there.
        from torch._native.ops.reductions import kernel_general as kg

        y = torch.randn(4096, 768, device=device)
        recorded = len(kg._REPLAYS)
        g = torch.cuda.CUDAGraph()
        with _aot_masked(), torch.cuda.graph(g):
            out = torch.sum(y, dim=-1)
        self.assertEqual(len(kg._REPLAYS), recorded + 1)
        # _run started from no entries, so both are this test's recordings.
        self.assertNotIn(None, [replay for _, replay in kg._REPLAYS.items()])
        y.copy_(torch.randn_like(y))
        g.replay()
        with _disabled():
            ref = torch.sum(y, dim=-1)
        self.assertEqual(out, ref, **_TOL[torch.float32])


class TestCuTeDSLTracedInputs(TestCase):
    hw_classification = HardwareClassification.CUDA

    @parametrize("kind", ["meta", "fake", "functional_fake"])
    @skipIfTorchDynamo("host-side capability predicates need no dynamo compilation")
    def test_traced_inputs_decline(self, device, kind):
        """Decline tensors without launchable storage."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        reason = _overrides_inactive()
        if reason is not None:
            self.skipTest(reason)
        if kind == "meta":
            x = torch.empty(4, 128, device="meta")
        else:
            with FakeTensorMode():
                x = torch.empty(4, 128, device=device)
            if kind == "functional_fake":
                x = torch._to_functional_tensor(x)
        # On a served GPU only is_traced declines CUDA inputs; device_ok also declines
        # meta ones, so check is_traced directly.
        self.assertFalse(ov._cond(x, -1))
        self.assertFalse(ov._dtype_cond(x, -1))
        self.assertTrue(cap.is_traced(x))


class TestCuTeDSLReductionOpInfo(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        reason = _overrides_inactive()
        if reason is not None:
            self.skipTest(reason)

    @ops(
        [op for op in op_db if op.name in _OVERRIDDEN],
        allowed_dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    def test_samples_match_aten(self, device, dtype, op):
        """Match ATen on every OpInfo sample of the overridden operations: amax and amin
        exactly, prod to a relative tolerance, and sum and mean to _TOL. The override's
        condition must accept every sample, including 0-d, empty, tuple-dim and keepdim
        samples, except full prod, which is not registered; a sample must be served
        exactly when its condition accepts it."""
        tolerance = _TOL[dtype]
        if op.name in ("amax", "amin"):
            tolerance = {"atol": 0, "rtol": 0}
        elif op.name == "prod":
            tolerance = {"atol": 0, "rtol": tolerance["rtol"]}
        cond = ov._cond if op.name in ("amax", "amin") else ov._dtype_cond
        # Sum and prod calls served by the inner-tree family are not counted.
        counted = op.name not in ("sum", "prod") or not cutedsl_impl._INNER_TREE_ENABLED
        for i, sample in enumerate(op.sample_inputs(device, dtype)):
            x, args, kwargs = sample.input, sample.args, sample.kwargs
            full_prod = op.name == "prod" and not args and "dim" not in kwargs
            accepted = not full_prod and cond(x, *args, **kwargs)
            with self.subTest(sample=i, shape=tuple(x.shape), args=args, kwargs=kwargs):
                self.assertEqual(accepted, not full_prod)
                got, fires = _served(lambda: op(x, *args, **kwargs))
                if counted:
                    self.assertEqual(fires, int(accepted))
                with _disabled():
                    ref = op(x, *args, **kwargs)
                self.assertEqual(got, ref, **tolerance)


instantiate_device_type_tests(TestCuTeDSLReductionWiring, globals(), only_for="cuda")
instantiate_device_type_tests(TestCuTeDSLTracedInputs, globals(), only_for="cuda")
instantiate_device_type_tests(TestCuTeDSLReductionOpInfo, globals(), only_for="cuda")

if __name__ == "__main__":
    run_tests()
