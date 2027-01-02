# Owner(s): ["module: inductor"]

import contextlib
import copy
import os
import subprocess
import sys
import types
import unittest
from unittest import mock

import sympy

import torch
from torch import nn
from torch._dynamo.source import ConstantSource
from torch._dynamo.utils import counters, same
from torch._guards import compile_context, CompileContext, CompileId
from torch._inductor import config, metrics
from torch._inductor.compile_fx import compile_fx
from torch._inductor.decomposition import fast_random_decomps
from torch._inductor.fx_passes import reduced_atomic_contention
from torch._inductor.fx_passes.reduced_atomic_contention import (
    _accumulation_dtype,
    _commit,
    _compute_num_partitions,
    _evaluate_candidate,
    _guard_blocker,
    _merged_index_dtype,
    _partition_index,
    _runtime_index,
    _runtime_partitions,
    _scan_candidates,
    _sm100_or_later,
    _tuned_device_visible,
    _validate_memory,
    _widen_bytes,
    guard_cache_key,
    ScatterCandidate,
    ScatterMemoryState,
    ScatterPassContext,
)
from torch._inductor.runtime.benchmarking import benchmarker
from torch._inductor.test_case import TestCase
from torch._inductor.utils import (
    fresh_cache,
    needs_fallback_due_to_atomic_add_limitations,
    run_and_get_code,
)
from torch._inductor.virtualized import V
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import (
    DimDynamic,
    ShapeEnv,
    StatelessSymbolicContext,
)
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    runOnRocm,
    skipIfRocm,
    skipIfXpu,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv


aten = torch.ops.aten


def _double(arg):
    if isinstance(arg, torch.Tensor) and arg.is_floating_point():
        return arg.double()
    return arg


def _integer_values(*shape):
    """float32 integers in [-8, 8]. Every partial sum of up to 2**21 of them
    is an integer within 2**24, which float32 holds exactly, so a scatter of
    them has the same result in any order of its atomic adds."""
    return torch.randint(-8, 9, shape, dtype=torch.float32)


def _as_left_by_the_pass(node):
    """The target, arguments and meta of a post-grad node right after the
    pass. Later passes, reinplacing among them, change targets in place."""
    return types.SimpleNamespace(target=node.target, args=node.args, meta=node.meta)


@contextlib.contextmanager
def _tuning(cuda: bool):
    """The tuning of CUDA builds, or that of ROCm and other builds, on any
    build. The FX graph cache key holds the two partition counts and ratios,
    so it keeps the graphs of the two tunings apart."""
    with (
        mock.patch.object(reduced_atomic_contention, "_cuda_tuning", return_value=cuda),
        config.patch(
            partitioned_scatter_max_partitions=16 if cuda else 64,
            partitioned_scatter_min_contention_ratio=128.0 if cuda else 4.0,
        ),
    ):
        yield


def _buffer_cap(mib: int):
    return config.patch(partitioned_scatter_max_buffer_mib=mib)


@contextlib.contextmanager
def _unguarded(unguarded: bool = True):
    """With a recompile_limit of 1, the pass adds no guard on the sizes: it
    reads the gates at the size hints and picks the partitions per call. The
    FX graph cache key leaves out the size hints."""
    if not unguarded:
        yield
        return
    with (
        torch._dynamo.config.patch(recompile_limit=1),
        config.patch(force_disable_caches=True),
    ):
        yield


# Compiles and runs one scatter, prints the number of rewritten scatters and of
# those with run-time partitions, then runs it again with one out-of-range index
# that a write of partition 0 (index_put) or 1 (scatter_add: -1 from partition
# 0 is out of range of the whole buffer too) would put into the copy of another
# partition. usage: <case> <device>
_OUT_OF_RANGE_CHILD = """
import sys

import torch
from torch._dynamo.utils import counters
from torch._inductor import config


case, device = sys.argv[1], sys.argv[2]
torch.manual_seed(0)
n = 1 << 14
if case == "scatter_add":

    def f(rows, idx, src):
        return torch.zeros(rows, 8, device=device).scatter_add_(0, idx, src)

    idx = torch.randint(0, 64, (n, 8), device=device)
    src = torch.randn(n, 8, device=device)
    position, bad = 4 * 8, -1
else:

    def f(rows, idx, src):
        out = torch.zeros(rows, 32, device=device)
        return out.index_put_((idx,), src, accumulate=True)

    idx = torch.randint(0, 64, (n,), device=device)
    src = torch.randn(n, 32, device=device)
    position, bad = 0, 69

compiled = torch.compile(f, fullgraph=True, dynamic=case.endswith("_dynamic") or None)
patch = {"partitioned_scatter_enabled": True, "triton.autotune_pointwise": False}
with config.patch(patch), torch.no_grad():
    compiled(64, idx, src)
    getattr(torch, device).synchronize()
    applied = counters["inductor"]["partitioned_scatter_applied"]
    runtime = counters["inductor"]["partitioned_scatter_runtime_partitions"]
    print("applied", applied, "runtime", runtime, flush=True)
    idx.view(-1)[position] = bad
    compiled(64, idx, src)
    getattr(torch, device).synchronize()
"""

# set so that metrics appear
torch._logging.set_logs(inductor_metrics=True)

DO_PERF_TEST = os.environ.get("DO_PERF_TEST") == "1"


class TestScatterOpt(TestCase):
    def setUp(self):
        super().setUp()
        metrics.reset()
        counters.clear()

    def check_metric(self, val=1):
        self.assertEqual(val, metrics.num_matches_for_scatter_upon_const_tensor)

    def do_acc_test(self, f, *args):
        expect = f(*args)
        actual = torch.compile(f)(*args)
        self.assertTrue(
            same(expect, actual, tol=1e-3), lambda msg: f"{msg}\n{expect=}\n{actual=}\n"
        )

    def test_3d_tensor(self):
        L, M, N = 2, 1024, 2048

        def f(x):
            y = torch.full([L, M, N], 3.14, dtype=torch.float)
            y.scatter_(2, x.unsqueeze(2), 2.718)
            return y

        x = torch.randint(0, N, (L, M), dtype=torch.int64)
        self.do_acc_test(f, x)
        expected_num_bytes = (
            L * M * N * torch.float.itemsize + L * M * torch.int64.itemsize
        )
        self.assertEqual(metrics.num_bytes_accessed, expected_num_bytes)

    def test_non_last_dim(self):
        """
        Test the case that the scatter dimension is not the last one.
        """
        M, N = 1024, 2048

        def f(x):
            y = torch.full([M, N], 3.14, dtype=torch.float)
            y.scatter_(0, x.unsqueeze(0), 2.718)
            return y

        x = torch.randint(0, M, (N,), dtype=torch.int64)
        self.do_acc_test(f, x)
        expected_num_bytes = M * N * torch.float.itemsize + N * torch.int64.itemsize
        self.assertEqual(metrics.num_bytes_accessed, expected_num_bytes)

    def test_neg_scatter_dim(self):
        M, N = 1024, 2048

        def f(x):
            y = torch.full([M, N], 3.14, dtype=torch.float)
            y.scatter_(-1, x.unsqueeze(1), 2.718)
            return y

        x = torch.randint(0, N, (M,), dtype=torch.int64)
        self.do_acc_test(f, x)
        expected_num_bytes = M * N * torch.float.itemsize + M * torch.int64.itemsize
        self.assertEqual(metrics.num_bytes_accessed, expected_num_bytes)

    def test_shorter_index_tensor(self):
        M, N = 1024, 2048

        def f(x):
            y = torch.full([M, N], 3.14, dtype=torch.float)
            y.scatter_(1, x.unsqueeze(1), 2.718)
            return y

        x = torch.randint(0, N, (M // 2,), dtype=torch.int64)
        self.do_acc_test(f, x)

        # no match since the index tensor is shorter. May support it in future.
        self.assertEqual(0, counters["inductor"]["pattern_matcher_count"])

    def test_nonzero_const_tensor(self):
        M, N = 1024, 2048

        def f(x):
            y = torch.full([M, N], 3.14, dtype=torch.float)
            y.scatter_(1, x.unsqueeze(1), 2.718)
            return y

        x = torch.randint(0, N, (M,), dtype=torch.int64)
        self.do_acc_test(f, x)
        expected_num_bytes = M * N * torch.float.itemsize + M * torch.int64.itemsize
        self.assertEqual(metrics.num_bytes_accessed, expected_num_bytes)

    def test_can_not_optimize_due_to_dense(self):
        M, N = 1024, 2048

        def f(x):
            y = torch.full([M, N], 0, dtype=torch.float)
            y.scatter_(1, x, 0.618)
            return y

        x = torch.randint(0, N, (M, N // 2), dtype=torch.int64)
        self.do_acc_test(f, x)
        expected_num_bytes = M * N * torch.float.itemsize + M * (N // 2) * (
            torch.int64.itemsize + torch.float.itemsize
        )
        # Use assertGreaterEqual rather than assertEqual due to the issue related
        # to StarDep mentioned here: https://github.com/pytorch/pytorch/pull/129043#discussion_r1651699706
        self.assertGreaterEqual(metrics.num_bytes_accessed, expected_num_bytes)

    def test_can_not_optimize_due_to_non_const(self):
        M, N = 1024, 2048

        def f(x, y):
            y.scatter_(1, x, 0.618)
            return y

        x = torch.randint(0, N, (M, 1), dtype=torch.int64)
        y = torch.randn([M, N])
        self.do_acc_test(f, x, y)

        # The generated code is quite in-efficient.
        # There are 3 kernels
        # 1. copy from arg to buf
        # 2. scatter upon buf
        # 3. copy buf back to arg
        # Link to the wrapper: https://gist.github.com/shunting314/d43b74e680b3e5b514f7c28160c39f40
        expected_num_bytes = 4 * M * N * torch.float.itemsize + M * (
            torch.int64.itemsize + torch.float.itemsize
        )
        self.assertGreaterEqual(metrics.num_bytes_accessed, expected_num_bytes)

        # the second kernel and third kernel are both mutation kernel. So we
        # overestimated the memory accessed
        # Update the test once the overestimiation is fixed.
        over_estimate = M * torch.float.itemsize + M * N * torch.float.itemsize
        self.assertEqual(metrics.num_bytes_accessed, expected_num_bytes + over_estimate)

    def test_dtype_preserved(self):
        """
        The full+scatter -> pointwise rewrite must preserve the const tensor's
        dtype. torch.where with Python scalar branches promotes to the default
        float dtype (float32), so for a low-precision const tensor (e.g. f16)
        the rewrite previously produced a float32 result. This is exactly the
        pattern emitted by nll_loss_backward / cross_entropy backward on f16
        inputs.
        """
        M, N = 1024, 2048

        for dtype in (torch.float16, torch.bfloat16):
            metrics.reset()

            def f(x):
                y = torch.full([M, N], 3.14, dtype=dtype)
                y.scatter_(1, x.unsqueeze(1), 2.718)
                return y

            x = torch.randint(0, N, (M,), dtype=torch.int64)
            expect = f(x)
            actual = torch.compile(f)(x)
            self.assertEqual(expect.dtype, dtype)
            self.assertEqual(
                actual.dtype,
                dtype,
                lambda msg: f"{msg}\ndtype not preserved for {dtype}",
            )
            self.assertTrue(
                same(expect, actual, tol=1e-2),
                lambda msg: f"{msg}\n{expect=}\n{actual=}\n",
            )
            self.check_metric()

    def test_cross_entropy_loss(self):
        """
        Match full+scatter in CEL and replaces it with a pointwise.

        Perf data on an A100 GPU:
        Without the scatter optimization:
          ms=47.340, peak_mem=10.524 GB
        With the scatter optimization:
          ms=42.768, peak_mem=7.227 GB
        """
        B, T, D, V = 32, 1024, 768, 50257
        if not DO_PERF_TEST:
            # use a smaller V if not doing perf test to avoid OOM
            # in CI
            V = V // 100
        ref_model = nn.Linear(D, V).to(torch.bfloat16)
        opt_model = copy.deepcopy(ref_model)
        ce = nn.CrossEntropyLoss()

        def f(m, x, label):
            ce(m(x).view(-1, V), label.view(-1)).backward()

        opt_f = torch.compile(f)

        x = torch.randn(B, T, D).to(torch.bfloat16)
        label = torch.randint(0, V, (B, T)).to(torch.int64)

        f(ref_model, x, label)
        ref_grad = ref_model.weight.grad
        opt_f(opt_model, x, label)
        act_grad = opt_model.weight.grad
        if not torch.allclose(ref_grad, act_grad, atol=1e-3, rtol=1e-3):
            raise AssertionError(f"{ref_grad=}\n{act_grad=}")

        self.check_metric()

        if DO_PERF_TEST:
            if GPU_TYPE == "xpu":
                raise unittest.SkipTest(
                    "torch.xpu.reset_peak_memory_stats not implemented."
                )
            torch.accelerator.reset_peak_memory_stats()
            for _ in range(3):
                opt_f(opt_model, x, label)
            ms = benchmarker.benchmark_gpu(lambda: opt_f(opt_model, x, label))
            peak_mem = torch.accelerator.max_memory_allocated() / 10**9
            print(f"{ms=:.3f}, {peak_mem=:.3f} GB")

    @unittest.skipUnless(HAS_GPU, "tensor-src scatter rewrite runs on GPU only")
    def test_gather_backward(self):
        T, V = 64, 1000

        def f(x, label):
            return x.gather(-1, label.unsqueeze(-1))

        for dtype, bits_dtype in (
            (torch.float32, torch.int32),
            (torch.bfloat16, torch.int16),
        ):
            for dynamic in (False, True):
                with self.subTest(dtype=dtype, dynamic=dynamic), fresh_cache():
                    torch._dynamo.reset()
                    metrics.reset()
                    x = torch.randn(T, V, dtype=dtype, requires_grad=True)
                    label = torch.randint(0, V, (T,))
                    x_ref = x.detach().clone().requires_grad_()
                    # scatter_add adds each grad onto +0.0, so a -0.0 grad gives +0.0.
                    grad_out = torch.randn(T, 1, dtype=dtype)
                    grad_out[:5] = -0.0

                    torch.compile(f, dynamic=dynamic)(x, label).backward(grad_out)
                    f(x_ref, label).backward(grad_out)

                    self.assertEqual(
                        x.grad.view(bits_dtype), x_ref.grad.view(bits_dtype)
                    )
                    self.check_metric()

    def test_gather_backward_wide_index_not_matched(self):
        T, V = 64, 1000

        def f(x, label):
            return x.gather(-1, label).sum()

        x = torch.randn(T, V, requires_grad=True)
        # Multiple indices per row can repeat and accumulate, so must not match.
        label = torch.randint(0, V, (T, 4))
        x_ref = x.detach().clone().requires_grad_()

        torch.compile(f)(x, label).backward()
        f(x_ref, label).backward()

        self.assertEqual(x.grad, x_ref.grad)
        self.check_metric(0)

        # The check rejects the index count before comparing row counts, so it adds no
        # guard: 6 index rows, then T, reuse one graph.
        torch._dynamo.reset()
        counters.clear()
        compiled = torch.compile(f, dynamic=True)
        for rows in (6, T):
            compiled(x, label[:rows]).backward()
        self.assertEqual(counters["stats"]["unique_graphs"], 1)

    @unittest.skipUnless(HAS_GPU, "tensor-src scatter rewrite runs on GPU only")
    def test_scatter_src_and_nonzero_scatter_add(self):
        idx = torch.randint(0, 128, (64, 1))
        src = torch.randn(64, 1)

        with self.subTest(case="scatter_add_nonzero_background"), fresh_cache():
            torch._dynamo.reset()
            metrics.reset()

            def f_add(idx, src):
                return torch.full((64, 128), 1.5).scatter_add(-1, idx, src)

            self.assertEqual(torch.compile(f_add)(idx, src), f_add(idx, src))
            self.check_metric()

        with self.subTest(case="scatter_src_nonzero_background"), fresh_cache():
            torch._dynamo.reset()
            metrics.reset()

            def f_src(idx, src):
                return torch.full((64, 128), 2.5).scatter(-1, idx, src)

            self.assertEqual(torch.compile(f_src)(idx, src), f_src(idx, src))
            self.check_metric()

        # The dtype can't hold these values: eager rounds them, then adds.
        for dtype, value in (
            (torch.bfloat16, 0.1),
            (torch.bfloat16, 257),
            (torch.float16, 0.1),
            (torch.float16, 2049),
        ):
            with (
                self.subTest(case="value_rounding", dtype=dtype, value=value),
                fresh_cache(),
            ):
                torch._dynamo.reset()
                metrics.reset()

                def f_rounded(idx, src):
                    fill = torch.full((64, 128), value, dtype=dtype)
                    zeros = torch.zeros((64, 128), dtype=dtype)
                    return fill.scatter_add(-1, idx, src), zeros.scatter(
                        -1, idx, value
                    ) + 1

                lowp_src = torch.ones(64, 1, dtype=dtype)
                actual = torch.compile(f_rounded)(idx, lowp_src)

                expected = f_rounded(idx, lowp_src)
                self.assertEqual(actual, expected, atol=0, rtol=0)
                self.check_metric(2)

        with self.subTest(case="scatter_src_wider_src_not_matched"), fresh_cache():
            torch._dynamo.reset()
            metrics.reset()

            def f_wider(idx, wide_src):
                return torch.full((64, 128), 2.5).scatter(-1, idx, wide_src)

            wide_src = torch.randn(64, 4)
            self.assertEqual(
                torch.compile(f_wider)(idx, wide_src), f_wider(idx, wide_src)
            )
            self.check_metric(0)

    def test_0d_selector_not_matched(self):
        for idx in (torch.tensor(0), torch.tensor([0])):
            with self.subTest(op="gather_bwd", idx_dim=idx.dim()), fresh_cache():
                torch._dynamo.reset()
                metrics.reset()

                def f(x, idx):
                    return (x.gather(0, idx) * 3).sum()

                x = torch.randn((), requires_grad=True)
                x_ref = x.detach().clone().requires_grad_()

                torch.compile(f)(x, idx).backward()
                f(x_ref, idx).backward()

                self.assertEqual(x.grad, x_ref.grad)
                self.check_metric(0)

            with self.subTest(op="scatter_value", idx_dim=idx.dim()), fresh_cache():
                torch._dynamo.reset()
                metrics.reset()

                def g(idx):
                    return torch.zeros(()).scatter(0, idx, 2.0)

                self.assertEqual(torch.compile(g)(idx), g(idx))
                self.check_metric(0)

    @unittest.skipUnless(HAS_GPU, "tensor-src scatter rewrite runs on GPU only")
    def test_scatter_add_edge_cases(self):
        with self.subTest(case="bool_dtype"), fresh_cache():
            torch._dynamo.reset()
            metrics.reset()

            def f_bool(idx, src):
                return torch.full((4, 5), False, dtype=torch.bool).scatter_add(
                    1, idx, src
                )

            idx = torch.randint(0, 5, (4, 1))
            src = torch.tensor([[True], [False], [True], [True]])
            out = torch.compile(f_bool)(idx, src)
            ref = f_bool(idx, src)
            self.assertEqual(out.dtype, torch.bool)
            self.assertEqual(out, ref)
            self.check_metric()

        with self.subTest(case="neg_zero_background"), fresh_cache():
            torch._dynamo.reset()
            metrics.reset()

            def f_neg0(idx, src):
                fill = torch.full((4, 5), -0.0, device=idx.device)
                return fill.scatter_add(1, idx, src)

            idx = torch.randint(0, 5, (4, 1))
            src = torch.tensor([[1.0], [0.0], [-0.0], [2.0]])
            out = torch.compile(f_neg0)(idx, src)
            # CPU reference: eager on ROCm turns -0.0 + -0.0 into 0.0.
            ref = f_neg0(idx.cpu(), src.cpu())
            self.assertEqual(out.view(torch.int32), ref.view(torch.int32))
            self.check_metric()

        with self.subTest(case="scatter_src_neg_zero_background"), fresh_cache():
            torch._dynamo.reset()
            metrics.reset()

            def f_src_neg0(idx, src):
                return torch.full((4, 5), -0.0).scatter(1, idx, src)

            idx = torch.randint(0, 5, (4, 1))
            src = torch.tensor([[1.0], [0.0], [-0.0], [2.0]])
            out = torch.compile(f_src_neg0)(idx, src)
            ref = f_src_neg0(idx, src)
            self.assertEqual(out.view(torch.int32), ref.view(torch.int32))
            self.check_metric()

        with self.subTest(case="backed_dynamic_distinct_symbols"), fresh_cache():
            torch._dynamo.reset()
            metrics.reset()

            def f_dyn(x, idx):
                flat = x.reshape(-1, x.shape[-1])
                return flat.gather(-1, idx).sum()

            x = torch.randn(2, 4, 16, requires_grad=True)
            x_ref = x.detach().clone().requires_grad_()
            idx = torch.randint(0, 16, (8, 1))
            torch.compile(f_dyn, dynamic=True)(x, idx).backward()
            f_dyn(x_ref, idx).backward()
            self.assertEqual(x.grad, x_ref.grad)
            self.check_metric()

        for mark_side in ("x", "label"):
            with self.subTest(case=f"mark_dynamic_one_side_{mark_side}"), fresh_cache():
                torch._dynamo.reset()
                metrics.reset()

                def f_one_side(x, label):
                    return x.gather(-1, label.unsqueeze(-1)).sum()

                x = torch.randn(4, 8, requires_grad=True)
                x_ref = x.detach().clone().requires_grad_()
                label = torch.randint(0, 8, (4,))
                torch._dynamo.mark_dynamic(x if mark_side == "x" else label, 0)
                torch.compile(f_one_side)(x, label).backward()
                f_one_side(x_ref, label).backward()
                self.assertEqual(x.grad, x_ref.grad)
                self.check_metric(0)

        with self.subTest(case="out_of_bounds_check_in_triton"), fresh_cache():
            torch._dynamo.reset()
            metrics.reset()

            def f_oob(idx, src):
                return torch.zeros(4, 8).scatter_add(1, idx, src)

            idx = torch.randint(0, 8, (4, 1))
            src = torch.ones(4, 1)
            out, code = run_and_get_code(torch.compile(f_oob), idx, src)
            self.assertEqual(out, f_oob(idx, src))
            self.check_metric()
            self.assertIn("tl.device_assert", code[0])
            self.assertIn("index out of bounds", code[0])

        with self.subTest(case="cpu_not_matched"), fresh_cache():
            torch._dynamo.reset()
            metrics.reset()

            def f_cpu(idx, src):
                return torch.zeros(4, 8, device="cpu").scatter_add(1, idx, src)

            idx = torch.randint(0, 8, (4, 1), device="cpu")
            src = torch.randn(4, 1, device="cpu")
            self.assertEqual(torch.compile(f_cpu)(idx, src), f_cpu(idx, src))
            self.check_metric(0)

    def test_scatter_shape_check_edge_cases(self):
        # A zero-length dim has no output element to check the indices, so it must not
        # match: ATen raises. CPU for scatter.value; direct extra_check with GPU
        # fake tensors for tensor-src ops (a real GPU OOB assert aborts the process).
        with self.subTest(case="zero_length_dim", op="scatter"), fresh_cache():
            torch._dynamo.reset()
            metrics.reset()

            def f_empty(idx):
                return torch.zeros(4, 0, device=idx.device).scatter(1, idx, 1.0)

            idx = torch.zeros(4, 1, dtype=torch.int64, device="cpu")
            with self.assertRaisesRegex(RuntimeError, "out of bounds"):
                torch.compile(f_empty)(idx)
            self.check_metric(0)

        from torch._inductor.fx_passes.joint_graph import (
            scatter_upon_const_tensor_extra_check,
        )
        from torch._subclasses.fake_tensor import FakeTensorMode

        for op in (torch.ops.aten.scatter.src, torch.ops.aten.scatter_add.default):
            with self.subTest(case="zero_length_dim_gpu_check", op=op):
                graph = torch.fx.Graph()
                sel_node = graph.placeholder("selector")
                src_node = graph.placeholder("val")
                out_node = graph.call_function(op, (None, 1, sel_node, src_node))
                with FakeTensorMode():
                    sel_node.meta["val"] = torch.empty(
                        (4, 1), dtype=torch.int64, device=GPU_TYPE
                    )
                    src_node.meta["val"] = torch.empty(
                        (4, 1), dtype=torch.float32, device=GPU_TYPE
                    )
                fake_match = mock.Mock(
                    kwargs={
                        "shape": [4, 0],
                        "dim": 1,
                        "selector": sel_node,
                        "val": src_node,
                    }
                )
                fake_match.output_node.return_value = out_node
                self.assertFalse(scatter_upon_const_tensor_extra_check(fake_match))
                fake_match.kwargs["shape"] = [4, 8]
                self.assertTrue(scatter_upon_const_tensor_extra_check(fake_match))

        # Rows dynamic on one side only: matching would pin them, which raises under
        # mark_dynamic.
        for mark_side in ("output", "index"):
            with self.subTest(case=f"mark_dynamic_{mark_side}_rows"), fresh_cache():
                torch._dynamo.reset()
                metrics.reset()

                def one_hot(x, label):
                    return torch.zeros_like(x).scatter(1, label.unsqueeze(-1), 1.0)

                x = torch.randn(4, 8)
                label = torch.randint(0, 8, (4,))
                torch._dynamo.mark_dynamic(x if mark_side == "output" else label, 0)
                self.assertEqual(torch.compile(one_hot)(x, label), one_hot(x, label))
                self.check_metric(0)

        # An empty index may be wider than the output (eager skips its shape check).
        # The where would take the index's width.
        for op in ("scatter", "scatter_src", "scatter_add"):
            with self.subTest(case="empty_index_wider", op=op), fresh_cache():
                torch._dynamo.reset()
                metrics.reset()

                def f_wide(idx, src):
                    zeros = torch.zeros(0, 4, 5)
                    if op == "scatter":
                        return zeros.scatter(1, idx, 1.0)
                    if op == "scatter_src":
                        return zeros.scatter(1, idx, src)
                    return zeros.scatter_add(1, idx, src)

                idx = torch.zeros(0, 1, 10, dtype=torch.int64)
                src = torch.zeros(0, 1, 10)
                self.assertEqual(torch.compile(f_wide)(idx, src), f_wide(idx, src))
                self.check_metric(0)

    def test_scatter_add_unbacked_rows_not_matched(self):
        # Compare dynamic backed output rows (s0) against unbacked index rows (u0)
        # so the check reaches guard_or_false instead of rejecting on int-vs-SymInt.
        def f_add(x, mask, out_like):
            idx = x[mask].view(-1, 1)
            return torch.zeros_like(out_like).scatter_add(
                1, idx, torch.ones(idx.shape, device=x.device)
            )

        def f_val(x, mask, out_like):
            idx = x[mask].view(-1, 1)
            return torch.zeros_like(out_like).scatter(1, idx, 1.0)

        x = torch.randint(0, 16, (8,))
        mask = torch.tensor([True, False, True, True, False, False, True, False])
        out_like = torch.empty(8, 16)
        torch._dynamo.mark_dynamic(out_like, 0)
        with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
            self.assertEqual(
                torch.compile(f_add)(x, mask, out_like), f_add(x, mask, out_like)
            )
            self.check_metric(0)
            self.assertEqual(
                torch.compile(f_val)(x, mask, out_like), f_val(x, mask, out_like)
            )
            self.check_metric(0)

    def test_scatter_value_keeps_dtype_precision(self):
        for dtype, bg_val, sc_val in (
            (torch.float64, 0.1, 0.3),
            # A float value: fp32 can't hold the fill.
            (torch.int64, (1 << 40) + 1, 5.0),
        ):
            with self.subTest(dtype=dtype), fresh_cache():
                torch._dynamo.reset()
                metrics.reset()

                def f_prec(idx):
                    return torch.full((4, 8), bg_val, dtype=dtype).scatter(
                        1, idx, sc_val
                    )

                idx = torch.randint(0, 8, (4, 1))
                self.assertEqual(
                    torch.compile(f_prec)(idx), f_prec(idx), atol=0, rtol=0
                )
                self.check_metric()


class TestPartitionedScatterOpt(TestCase):
    """Tests for the partitioned scatter FX pass (reduced_atomic_contention.py)."""

    def setUp(self):
        super().setUp()
        metrics.reset()
        counters.clear()
        torch._dynamo.reset()
        self._saved_enabled = config.partitioned_scatter_enabled
        self._saved_force = config.partitioned_scatter_force
        config.partitioned_scatter_enabled = True

    def tearDown(self):
        config.partitioned_scatter_enabled = self._saved_enabled
        config.partitioned_scatter_force = self._saved_force
        super().tearDown()

    def _check_accuracy(self, f, args, *, atol=1e-1, rtol=1e-2, exact=False):
        """Run f eagerly and through Inductor, assert the results agree."""
        with torch.no_grad():
            expected = f(*args)
            compiled_f = torch.compile(f, backend="inductor", fullgraph=True)
            actual = compiled_f(*args)

        if isinstance(expected, (list, tuple)):
            outputs = list(zip(expected, actual))
        else:
            outputs = [(expected, actual)]
        for e, a in outputs:
            if exact:
                self.assertTrue(torch.equal(e, a), f"expected={e}\nactual={a}")
            else:
                self.assertTrue(
                    torch.allclose(e.float(), a.float(), atol=atol, rtol=rtol),
                    f"expected={e}\nactual={a}",
                )

    def _make_scatter_inputs(
        self, N, output_shape, dtype=torch.float32, index_high=None, dim=0
    ):
        """
        Create (out, idx, vals) for a 1-index scatter-add along `dim`.
        index_high controls contention: smaller = more writes per slot.
        """
        if index_high is None:
            index_high = output_shape[dim] // 2 or 1
        idx = torch.randint(0, index_high, (N,), dtype=torch.int64)
        val_shape = list(output_shape)
        val_shape[dim] = N
        if dtype in (torch.int32,):
            vals = torch.randint(0, 4, val_shape, dtype=dtype)
        else:
            vals = torch.randn(val_shape, dtype=dtype)
        out = torch.zeros(output_shape, dtype=dtype)
        return out, idx, vals

    def test_pr_reference_accuracy(self):
        """Scaled-down PR benchmark: three scatter-adds with high contention (4 slots)."""
        torch.manual_seed(42)
        N, D, n_small = 10_000, 10, 51

        def f(out0, out1, out2, idx0, idx1, idx2, vals):
            out0 = out0.index_put([idx0], vals, accumulate=True)
            out1 = out1.index_put([idx1], vals, accumulate=True)
            out2 = out2.index_put([idx2], vals, accumulate=True)
            return out0, out1, out2

        vals = torch.randn(N, D, dtype=torch.float32)
        out0 = torch.zeros(n_small, D, dtype=torch.float32)
        out1 = torch.zeros(n_small, D, dtype=torch.float32)
        out2 = torch.zeros(n_small, D, dtype=torch.float32)
        idx0 = torch.randint(0, 4, (N,), dtype=torch.int64)
        idx1 = torch.randint(0, 4, (N,), dtype=torch.int64)
        idx2 = torch.randint(0, 4, (N,), dtype=torch.int64)

        self._check_accuracy(
            f, (out0, out1, out2, idx0, idx1, idx2, vals), atol=1.0, rtol=1e-2
        )
        self.assertGreaterEqual(counters["inductor"]["partitioned_scatter_applied"], 3)

    @skipIfXpu(msg="embedding_dense_backward is not decomposed on XPU")
    def test_embedding_dense_backward(self):
        """Reaches the pass as _unsafe_masked_index_put_accumulate, not index_put."""
        torch.manual_seed(42)
        N, num_weights, dim, padding_idx = 8192, 24, 16, 3

        def f(grad, idx):
            return torch.ops.aten.embedding_dense_backward(
                grad, idx, num_weights, padding_idx, False
            )

        grad = torch.randn(N, dim)
        idx = torch.randint(0, num_weights, (N,), dtype=torch.int64)
        idx[::2] = 0  # contention on one row
        idx[::7] = padding_idx  # rows the mask must drop

        self._check_accuracy(f, (grad, idx))
        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 1)

    @skipIfXpu(msg="embedding_dense_backward is not decomposed on XPU")
    def test_embedding_dense_backward_scale_grad_by_freq(self):
        torch.manual_seed(42)
        B, T, num_weights, dim, padding_idx = 64, 128, 24, 16, 3

        def f(grad, idx):
            return torch.ops.aten.embedding_dense_backward(
                grad, idx, num_weights, padding_idx, True
            )

        grad = torch.randn(B, T, dim)
        idx = torch.randint(0, num_weights, (B, T), dtype=torch.int64)
        idx[::2] = 0
        idx[::7] = padding_idx

        self._check_accuracy(f, (grad, idx), atol=1e-2, rtol=1e-2)
        # counts accumulate is int64 and falls back; the grad accumulate is rewritten.
        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 1)

    def test_masked_accumulate_index_shaped_mask(self):
        """The embedding_dense_backward(scale_grad_by_freq=True) counts shape:
        1-D output, so values and mask are both index-shaped."""
        torch.manual_seed(3)
        n, A, B = 8, 64, 128

        def f(out, mask, idx, vals):
            return torch.ops.aten._unsafe_masked_index_put_accumulate(
                out, mask, [idx], vals
            )

        out = torch.zeros(n)
        idx = torch.randint(0, n, (A, B), dtype=torch.int64)
        mask = torch.ones(A, B, dtype=torch.bool)
        idx[0, 0] = -5
        mask[0, 0] = False
        vals = torch.randn(A, B)

        self._check_accuracy(f, (out, mask, idx, vals), atol=1e-3, rtol=1e-3)
        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 1)

    def test_masked_accumulate_broadcast_mask(self):
        """Direct callers may pass a mask that only broadcasts against values,
        which the decomposition never produces."""
        torch.manual_seed(3)
        n, A, B, D = 8, 64, 128, 4

        def f(out, mask, idx, vals):
            return torch.ops.aten._unsafe_masked_index_put_accumulate(
                out, mask, [idx], vals
            )

        out = torch.zeros(n, D)
        idx = torch.randint(0, n, (A, B), dtype=torch.int64)
        vals = torch.randn(A, B, D)
        for mask_shape in ((A, 1, 1), (B, 1), (D,)):
            counters.clear()
            torch._dynamo.reset()
            mask = torch.rand(mask_shape) > 0.3
            self._check_accuracy(f, (out, mask, idx, vals), atol=1e-3, rtol=1e-3)
            self.assertEqual(
                counters["inductor"]["partitioned_scatter_applied"], 1, str(mask_shape)
            )

    def test_scatter_reduce_sum(self):
        """The scatter_reduce family reaches the same atomic_add, with an
        explicit dim and a values-shaped index."""
        torch.manual_seed(42)
        N, n, D = 8192, 8, 4

        def f(out, idx, vals):
            return (
                out.scatter_add(0, idx, vals),
                out.scatter_reduce(0, idx, vals, reduce="sum"),
                out.clone().scatter_(0, idx, vals, reduce="add"),
                # Not an atomic_add, so it must be left alone.
                out.scatter_reduce(0, idx, vals, reduce="amax"),
            )

        out = torch.zeros(n, D, dtype=torch.float32)
        idx = torch.randint(0, 4, (N, D), dtype=torch.int64)
        vals = torch.randn(N, D, dtype=torch.float32)

        self._check_accuracy(f, (out, idx, vals), atol=1e-3, rtol=1e-3)
        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 3)

    def test_scatter_reduce_include_self_false_not_matched(self):
        torch.manual_seed(42)
        N, n, D = 8192, 8, 4
        idx = torch.randint(0, 4, (N, D), dtype=torch.int64)
        vals = torch.randn(N, D)
        out = torch.randn(n, D)

        def run(include_self):
            counters.clear()
            torch._dynamo.reset()

            def f(out, idx, vals):
                return out.scatter_reduce(
                    0, idx, vals, "sum", include_self=include_self
                )

            with torch.no_grad():
                expected = f(out, idx, vals)
                actual = torch.compile(f, backend="inductor", fullgraph=True)(
                    out, idx, vals
                )
            return (
                counters["inductor"]["partitioned_scatter_applied"],
                expected,
                actual,
            )

        applied, expected, actual = run(True)
        self.assertEqual(applied, 1)
        self.assertEqual(expected, actual, atol=1e-3, rtol=1e-3)
        applied, expected, actual = run(False)
        self.assertEqual(applied, 0)
        self.assertEqual(expected, actual, atol=1e-3, rtol=1e-3)

    def test_scatter_narrow_index_nonzero_dim(self):
        torch.manual_seed(1)
        n, D, N = 4, 8, 8192
        idx = torch.randint(0, D, (1, N), dtype=torch.int64)
        vals = torch.randn(1, N)
        out = torch.zeros(n, D)

        def f(out, idx, vals):
            return out.scatter_add(1, idx, vals), out.scatter_add(-1, idx, vals)

        self._check_accuracy(f, (out, idx, vals), atol=1e-3, rtol=1e-3)
        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 2)

    def test_scatter_reduce_int32_index(self):
        """An int32 index of scatter_add is legal. The merged index, each
        index plus the offset of its partition, is int32 where every offset
        into the expanded buffer fits int32, whatever the dtype of the index
        and the tuning, and int64 where one may not: under the CUDA tuning,
        for a dynamic output whose buffer cap lets its copies hold 2**31
        elements."""
        torch.manual_seed(42)
        N, n, D = 8192, 8, 4

        def f(rows, idx, vals):
            out = torch.zeros(rows, 4, dtype=vals.dtype, device=vals.device)
            return out.scatter_add(0, idx, vals)

        merged = []

        def capture(graph):
            for node in graph.nodes:
                if node.target is aten.scatter_add.default:
                    merged.append(node.args[2].meta["val"].dtype)
                elif node.target is aten._unsafe_index_put.default:
                    merged.append(node.args[1][0].meta["val"].dtype)

        vals = torch.randn(N, D, dtype=torch.float32)
        for index_dtype, dynamic, cap, cuda, dtype in (
            (torch.int32, None, 512, False, torch.int32),
            (torch.int64, None, 512, True, torch.int32),
            (torch.int32, True, 512, True, torch.int32),
            (torch.int32, True, 1 << 16, True, torch.int64),
        ):
            idx = torch.randint(0, 4, (N, D), dtype=index_dtype)
            with (
                self.subTest(
                    index_dtype=index_dtype, dynamic=dynamic, cap=cap, cuda=cuda
                ),
                _tuning(cuda=cuda),
                _buffer_cap(cap),
                config.patch(post_grad_custom_post_pass=capture),
            ):
                merged.clear()
                counters.clear()
                torch._dynamo.reset()
                with torch.no_grad():
                    expected = f(n, idx, vals)
                    compiled = torch.compile(f, fullgraph=True, dynamic=dynamic)
                    actual = compiled(n, idx, vals)
                self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 1)
                self.assertEqual(merged, [dtype])
                self.assertEqual(actual, expected, atol=1e-3, rtol=1e-3)

    @config.patch(partitioned_scatter_fp32_accumulation=True)
    def test_index_add_low_precision(self):
        """index_add reaches the pass directly where bf16 atomic add is not
        native, and as index_put everywhere else."""
        torch.manual_seed(42)
        B, N, n, D = 2, 8192, 8, 4

        def f(out, idx, vals):
            return (
                out.index_add(1, idx, vals),
                out.clone().index_add_(1, idx, vals),
                out.index_add(-2, idx, vals),
            )

        idx = torch.randint(0, 4, (N,), dtype=torch.int64)
        vals = torch.randn(B, N, D, dtype=torch.bfloat16)
        out = torch.zeros(B, n, D, dtype=torch.bfloat16)

        with torch.no_grad():
            # bf16 eager stagnates once a slot outgrows the addend's ulp, so it is
            # not a reference; compare against the same accumulation in fp32.
            expected = f(out.float(), idx, vals.float())
            actual = torch.compile(f, backend="inductor", fullgraph=True)(
                out, idx, vals
            )

        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 3)
        for e, a in zip(expected, actual):
            self.assertEqual(e, a.float(), atol=1e-1, rtol=1e-2)

    def test_inplace_index_and_scatter_add_graph_inputs(self):
        """Mutating a graph input is still covered: functionalization leaves the
        functional overload the pass matches."""
        torch.manual_seed(43)
        B, N, n, D = 2, 8192, 8, 4

        def f(index_out, scatter_out, idx, scatter_idx, vals):
            index_out.index_add_(1, idx, vals)
            scatter_out.scatter_add_(1, scatter_idx, vals)
            return index_out, scatter_out

        idx = torch.randint(0, 4, (N,), dtype=torch.int64)
        scatter_idx = idx.view(1, N, 1).expand(B, N, D)
        vals = torch.randn(B, N, D)
        outs = (torch.zeros(B, n, D), torch.zeros(B, n, D))

        with torch.no_grad():
            expected = f(*(out.clone() for out in outs), idx, scatter_idx, vals)
            actual = torch.compile(f, backend="inductor", fullgraph=True)(
                *(out.clone() for out in outs), idx, scatter_idx, vals
            )

        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 2)
        for e, a in zip(expected, actual):
            self.assertEqual(e, a, atol=1e-1, rtol=1e-2)

    def test_index_add_alpha_not_matched(self):
        """alpha scales the source, which the rewrite does not carry, so an
        aten.index_add holding one must not be picked up. Asserted on the scan:
        where the decomposition fires instead, alpha is folded into the source
        and the index_put left behind is matched legitimately."""
        N, n, D = 8192, 8, 4

        graph = torch.fx.Graph()
        out_node = graph.placeholder("out")
        idx_node = graph.placeholder("idx")
        vals_node = graph.placeholder("vals")
        plain = graph.call_function(
            torch.ops.aten.index_add.default, (out_node, 0, idx_node, vals_node)
        )
        scaled = graph.call_function(
            torch.ops.aten.index_add.default,
            (out_node, 0, idx_node, vals_node),
            {"alpha": 2},
        )

        out_node.meta["val"] = torch.empty(n, D, dtype=torch.bfloat16, device="meta")
        idx_node.meta["val"] = torch.empty(N, dtype=torch.int64, device="meta")
        vals_node.meta["val"] = torch.empty(N, D, dtype=torch.bfloat16, device="meta")

        ctx = ScatterPassContext()
        _scan_candidates(graph, ctx)
        self.assertIn(plain, ctx.candidates)
        self.assertNotIn(scaled, ctx.candidates)

    def test_atomic_fallback_checks_accumulation_dtype(self):
        """Where bf16 atomics fall back (sm<90, XPU) aten.index_add is only ever
        bf16, so the gate must look at the dtype the rewrite emits: fp32 partials
        are native atomics, bf16 partials would fall back onto a P-times buffer."""
        N, n, D = 8192, 8, 4

        graph = torch.fx.Graph()
        out_node = graph.placeholder("out")
        idx_node = graph.placeholder("idx")
        vals_node = graph.placeholder("vals")
        index_add = graph.call_function(
            torch.ops.aten.index_add.default, (out_node, 0, idx_node, vals_node)
        )
        out_node.meta["val"] = torch.empty(n, D, dtype=torch.bfloat16, device="meta")
        idx_node.meta["val"] = torch.empty(N, dtype=torch.int64, device="meta")
        vals_node.meta["val"] = torch.empty(N, D, dtype=torch.bfloat16, device="meta")

        def bf16_atomics_fall_back(dtype):
            return dtype in (torch.bfloat16, torch.int64, torch.bool)

        with mock.patch(
            "torch._inductor.utils.needs_fallback_due_to_atomic_add_limitations",
            bf16_atomics_fall_back,
        ):
            for fp32_acc in (True, False):
                ctx = ScatterPassContext()
                with config.patch(partitioned_scatter_fp32_accumulation=fp32_acc):
                    candidate = _evaluate_candidate(index_add, True, ctx)
                if fp32_acc:
                    self.assertIsNotNone(candidate)
                    self.assertEqual(candidate.acc_dtype, torch.float32)
                else:
                    self.assertIsNone(candidate)
                    self.assertEqual(ctx.skip_reasons["atomic_fallback"], 1)

    def test_partials_widened_only_when_flag_is_set(self):
        """The flag decides the partial buffers' dtype and nothing else, so
        either way the result must agree with the unpartitioned bf16 scatter."""
        torch.manual_seed(42)
        N, n, D = 8192, 64, 8

        def f(out, idx, vals):
            return out.index_put([idx], vals, accumulate=True)

        idx = torch.randint(0, n, (N,), dtype=torch.int64)
        vals = torch.randn(N, D, dtype=torch.bfloat16)
        out = torch.zeros(n, D, dtype=torch.bfloat16)
        bf16_falls_back = needs_fallback_due_to_atomic_add_limitations(torch.bfloat16)

        for fp32_acc in (True, False):
            counters.clear()
            torch._dynamo.reset()
            with (
                config.patch(partitioned_scatter_fp32_accumulation=fp32_acc),
                torch.no_grad(),
            ):
                expected = f(out, idx, vals)
                compiled = torch.compile(f, backend="inductor", fullgraph=True)
                actual, code = run_and_get_code(compiled, out, idx, vals)

            self.assertEqual(expected, actual, atol=5e-1, rtol=1e-2)
            if bf16_falls_back and not fp32_acc:
                # bf16 partials would hit the same fallback, so the pass skips.
                self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 0)
                self.assertEqual(
                    counters["inductor"]["partitioned_scatter_skipped_atomic_fallback"],
                    1,
                )
                continue
            self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 1)

            allocations = [
                ln for ln in "\n".join(code).splitlines() if "= empty_strided" in ln
            ]
            self.assertTrue(allocations)
            widened = [ln for ln in allocations if "torch.float32" in ln]
            self.assertEqual(bool(widened), fp32_acc, f"{fp32_acc=} {allocations=}")

    def test_accumulation_dtype_follows_config(self):
        """Only float dtypes narrower than fp32 are promoted, and only when the
        config flag is set."""
        narrow = (torch.bfloat16, torch.float16)
        unchanged = (torch.float32, torch.float64, torch.int32, torch.int64)

        with config.patch(partitioned_scatter_fp32_accumulation=True):
            for dtype in narrow:
                self.assertEqual(_accumulation_dtype(dtype), torch.float32, str(dtype))
            for dtype in unchanged:
                self.assertEqual(_accumulation_dtype(dtype), dtype, str(dtype))

        with config.patch(partitioned_scatter_fp32_accumulation=False):
            for dtype in narrow + unchanged:
                self.assertEqual(_accumulation_dtype(dtype), dtype, str(dtype))

    def test_fp32_accumulation_reduces_bf16_error(self):
        """fp32 partials fix the bf16 stagnation without widening the output."""
        torch.manual_seed(42)
        N, n, D = 200_000, 64, 8

        def f(out, idx, vals):
            return out.index_put([idx], vals, accumulate=True)

        # All writes hit row 0 and same-sign values never cancel, so partials stall.
        idx = torch.zeros(N, dtype=torch.int64)
        vals = torch.randn(N, D).abs()
        out = torch.zeros(n, D)

        with torch.no_grad():
            reference = f(out.double(), idx, vals.double())

        def rel_error(fp32_acc):
            counters.clear()
            torch._dynamo.reset()
            with (
                config.patch(partitioned_scatter_fp32_accumulation=fp32_acc),
                torch.no_grad(),
            ):
                actual = torch.compile(f, backend="inductor", fullgraph=True)(
                    out.bfloat16(), idx, vals.bfloat16()
                )
            self.assertEqual(actual.dtype, torch.bfloat16)
            return ((actual.double() - reference).norm() / reference.norm()).item()

        promoted = rel_error(True)
        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 1)
        self.assertLess(promoted, 1e-2)

        native = rel_error(False)
        if needs_fallback_due_to_atomic_add_limitations(torch.bfloat16):
            # Without native bf16 atomics there are no bf16 partials to compare.
            self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 0)
            self.assertEqual(
                counters["inductor"]["partitioned_scatter_skipped_atomic_fallback"], 1
            )
            return

        # What promotion buys depends on whether the backend accumulates bf16
        # natively: 6.2e-1 against 2.1e-3 on MI308X, nothing where the partials
        # are already computed wider. It must never cost accuracy.
        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 1)
        self.assertLessEqual(promoted, native)

    def test_accuracy_int32_exact(self):
        """Integer scatter-add must be bit-for-bit identical to eager (addition is associative)."""
        torch.manual_seed(4)
        N = 8192

        def f(out, idx, vals):
            return out.index_put([idx], vals, accumulate=True)

        out, idx, vals = self._make_scatter_inputs(N, (8,), torch.int32, index_high=8)
        self._check_accuracy(f, (out, idx, vals), exact=True)

    def test_accuracy_inplace_index_put(self):
        """index_put_ (in-place) is also matched and produces correct output."""
        torch.manual_seed(7)
        N, n, D = 8192, 8, 4

        def f(out, idx, vals):
            out.index_put_([idx], vals, accumulate=True)
            return out

        out = torch.zeros(n, D, dtype=torch.float32)
        idx = torch.randint(0, 4, (N,), dtype=torch.int64)
        vals = torch.randn(N, D, dtype=torch.float32)

        self._check_accuracy(f, (out, idx, vals), atol=1.0, rtol=1e-2)

    def test_unsorted_graph_from_earlier_pass(self):
        """post_grad only sorts the graph after this pass runs, so an earlier pass
        can leave a node positioned after one of its users. Both stages of this pass
        read the graph in list order, so it has to sort before it looks."""
        torch.manual_seed(42)
        N, n, D = 8192, 8, 4
        desorted = False

        def desort(graph):
            """Stand in for an earlier post_grad pass: clone a node just before its
            last user and redirect every use to the clone, leaving the first user
            reading a definition that now comes later in the list."""
            nonlocal desorted
            nodes = list(graph.nodes)
            position = {node: i for i, node in enumerate(nodes)}
            for node in nodes:
                if node.op != "call_function" or "val" not in node.meta:
                    continue
                users = sorted(
                    (u for u in node.users if u.op == "call_function"),
                    key=position.__getitem__,
                )
                if len(users) < 2 or position[users[-1]] - position[users[0]] < 2:
                    continue
                with graph.inserting_before(users[-1]):
                    clone = graph.call_function(node.target, node.args, node.kwargs)
                clone.meta.update(node.meta)
                node.replace_all_uses_with(
                    clone, delete_user_cb=lambda u: u is not clone
                )
                desorted = True
                return

        def f(out, idx, vals, x):
            # y has two users far enough apart for desort to have something to move.
            y = x.permute(1, 0)
            return (
                out.index_put([idx], vals, accumulate=True),
                (y * 2).sum(),
                torch.relu(y).sum(),
            )

        out = torch.zeros(n, D, dtype=torch.float32)
        idx = torch.randint(0, 4, (N,), dtype=torch.int64)
        vals = torch.randn(N, D, dtype=torch.float32)
        x = torch.randn(16, 32, dtype=torch.float32)

        with config.patch(post_grad_custom_pre_pass=desort):
            self._check_accuracy(f, (out, idx, vals, x), atol=1.0, rtol=1e-2)

        self.assertTrue(
            desorted,
            "desort found no node to move; the test no longer exercises the sort",
        )
        self.assertGreater(counters["inductor"]["partitioned_scatter_applied"], 0)

    @config.patch(partitioned_scatter_min_contention_ratio=4.0)
    def test_broadcast_values_multidim_index(self):
        """A multi-dimensional index makes the replacement flatten values against
        the index shape. index_put only requires values to broadcast, so operands
        that are merely broadcastable have to be skipped, not reshaped."""
        torch.manual_seed(42)
        rows, D, B, T = 512, 4, 16, 512

        def f(out, idx, vals):
            return out.index_put([idx], vals, accumulate=True)

        out = torch.zeros(rows, D, dtype=torch.float32)
        idx = torch.randint(0, 4, (B, T), dtype=torch.int64)

        # Fully materialized values: the flatten is valid, so the pass applies.
        self._check_accuracy(
            f, (out, idx, torch.randn(B, T, D, dtype=torch.float32)), atol=1.0
        )
        self.assertGreater(counters["inductor"]["partitioned_scatter_applied"], 0)

        for vals in (
            torch.randn(B, 1, D, dtype=torch.float32),
            torch.randn(D, dtype=torch.float32),
        ):
            counters.clear()
            torch._dynamo.reset()
            self._check_accuracy(f, (out, idx, vals), atol=1.0)
            self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 0)
            self.assertGreater(
                counters["inductor"]["partitioned_scatter_skipped_broadcast_operand"],
                0,
                "broadcast values must be rejected by a gate, not reshaped",
            )

    @config.patch(partitioned_scatter_min_contention_ratio=4.0)
    def test_broadcast_values_multidim_dynamic_index(self):
        """A symbolic index shape must not install a guard in the shape gate."""
        torch.manual_seed(42)
        rows, D, B, T = 512, 4, 16, 512

        def f(out, idx, vals):
            return out.index_put([idx], vals, accumulate=True)

        out = torch.zeros(rows, D, dtype=torch.float32)
        idx = torch.randint(0, 4, (B, T), dtype=torch.int64)
        vals = torch.randn(B, T, D, dtype=torch.float32)
        torch._dynamo.mark_dynamic(idx, 0)

        self._check_accuracy(f, (out, idx, vals), atol=1.0)
        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 0)
        self.assertGreater(
            counters["inductor"]["partitioned_scatter_skipped_broadcast_operand"],
            0,
        )

        counters.clear()
        torch._dynamo.reset()

        def f_matching_symbol(out, idx, seed):
            vals = seed.expand(idx.shape[0], idx.shape[1], -1)
            return out.index_put([idx], vals, accumulate=True)

        seed = torch.randn(1, 1, D, dtype=torch.float32)
        self._check_accuracy(f_matching_symbol, (out, idx, seed), atol=1.0)
        self.assertGreater(
            counters["inductor"]["partitioned_scatter_applied"],
            0,
            "equal symbolic index/value dimensions should remain optimizable",
        )

    def test_broadcast_values_multidim_nonzero_scatter_dim(self):
        """Only values without an explicit input prefix can use the leading flatten."""
        torch.manual_seed(42)
        config.partitioned_scatter_force = True

        def f(out, idx, vals):
            return torch.ops.aten.index_put.default(
                out, [None, idx], vals, accumulate=True
            )

        out = torch.zeros(3, 8, 4, dtype=torch.float32)
        idx = torch.randint(0, 4, (8, 8), dtype=torch.int64)

        # The input prefix is implicit, so flattening [8, 8] to [64] remains
        # broadcastable while preserving the replacement's trailing dimension.
        vals = torch.randn(8, 8, 4, dtype=torch.float32)
        self._check_accuracy(f, (out, idx, vals), atol=1.0)
        self.assertGreater(counters["inductor"]["partitioned_scatter_applied"], 0)

        counters.clear()
        torch._dynamo.reset()

        # An explicit input prefix is valid for index_put but the replacement
        # would flatten it into the wrong axis order, so it must be rejected.
        vals = torch.randn(3, 8, 8, 4, dtype=torch.float32)
        self._check_accuracy(f, (out, idx, vals), atol=1.0)
        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 0)
        self.assertGreater(
            counters["inductor"]["partitioned_scatter_skipped_broadcast_operand"],
            0,
        )

    @config.patch(partitioned_scatter_min_contention_ratio=4.0)
    def test_masked_accumulate_broadcast_values(self):
        """Same broadcast-operand gate as index_put, reading values from args[3].

        A multi-dim index flattens values against the index shape. Broadcast
        values, and values that carry an explicit input prefix when scatter_dim
        is nonzero, have to be skipped rather than reshaped.
        """
        torch.manual_seed(42)
        rows, D, B, T = 512, 4, 16, 512

        def f(out, mask, idx, vals):
            return torch.ops.aten._unsafe_masked_index_put_accumulate(
                out, mask, [idx], vals
            )

        out = torch.zeros(rows, D, dtype=torch.float32)
        idx = torch.randint(0, 4, (B, T), dtype=torch.int64)
        # Last-dim mask broadcasts against every values shape below, and never
        # has more dims than values, so a skip is broadcast_operand.
        mask = torch.ones(D, dtype=torch.bool)

        self._check_accuracy(
            f,
            (out, mask, idx, torch.randn(B, T, D, dtype=torch.float32)),
            atol=1.0,
        )
        self.assertGreater(counters["inductor"]["partitioned_scatter_applied"], 0)

        for vals in (
            torch.randn(B, 1, D, dtype=torch.float32),
            torch.randn(D, dtype=torch.float32),
        ):
            counters.clear()
            torch._dynamo.reset()
            self._check_accuracy(f, (out, mask, idx, vals), atol=1.0)
            self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 0)
            self.assertGreater(
                counters["inductor"]["partitioned_scatter_skipped_broadcast_operand"],
                0,
                "broadcast values must be rejected by a gate, not reshaped",
            )

        counters.clear()
        torch._dynamo.reset()
        config.partitioned_scatter_force = True

        def f_dim1(out, mask, idx, vals):
            return torch.ops.aten._unsafe_masked_index_put_accumulate(
                out, mask, [None, idx], vals
            )

        out = torch.zeros(3, 8, 4, dtype=torch.float32)
        idx = torch.randint(0, 4, (8, 8), dtype=torch.int64)
        mask = torch.ones(4, dtype=torch.bool)
        self._check_accuracy(
            f_dim1,
            (out, mask, idx, torch.randn(8, 8, 4, dtype=torch.float32)),
            atol=1.0,
        )
        self.assertGreater(counters["inductor"]["partitioned_scatter_applied"], 0)

        for vals in (
            torch.randn(4, dtype=torch.float32),
            torch.randn(3, 8, 8, 4, dtype=torch.float32),
        ):
            counters.clear()
            torch._dynamo.reset()
            self._check_accuracy(f_dim1, (out, mask, idx, vals), atol=1.0)
            self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 0)
            self.assertGreater(
                counters["inductor"]["partitioned_scatter_skipped_broadcast_operand"],
                0,
            )

    def test_skip_accumulate_false(self):
        """index_put with accumulate=False doesn't match the registered patterns."""
        n = 256

        def f(out, idx, vals):
            return out.index_put([idx], vals, accumulate=False)

        torch.manual_seed(10)
        out = torch.zeros(n, dtype=torch.float32)
        idx = torch.randperm(n, dtype=torch.int64)
        vals = torch.randn(n, dtype=torch.float32)

        self._check_accuracy(f, (out, idx, vals), exact=True)
        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 0)

    def test_pass_disabled(self):
        """When partitioned_scatter_enabled=False the pass is a no-op."""
        config.partitioned_scatter_enabled = False

        N, n = 8192, 8

        def f(out, idx, vals):
            return out.index_put([idx], vals, accumulate=True)

        out = torch.zeros(n, dtype=torch.float32)
        idx = torch.randint(0, 4, (N,), dtype=torch.int64)
        vals = torch.randn(N, dtype=torch.float32)

        with torch.no_grad():
            expected = f(out, idx, vals)
            actual = torch.compile(f, backend="inductor", fullgraph=True)(
                out, idx, vals
            )
        self.assertTrue(same(expected, actual, tol=1e-3))
        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 0)

    def test_force_mode_bypasses_heuristic_gates(self):
        """
        partitioned_scatter_force=True bypasses the min_index_size and
        min_contention_ratio gates while still enforcing correctness constraints.
        """

        def f(out_a, idx_a, vals_a, out_b, idx_b, vals_b):
            out_a = out_a.index_put([idx_a], vals_a, accumulate=True)
            out_b = out_b.index_put([idx_b], vals_b, accumulate=True)
            return out_a, out_b

        torch.manual_seed(15)
        # Op A: index_size=100 < min_index_size → normally skipped by gate 6
        out_a = torch.zeros(10, dtype=torch.float32)
        idx_a = torch.randint(0, 5, (100,), dtype=torch.int64)
        vals_a = torch.randn(100, dtype=torch.float32)

        # Op B: contention_ratio=0.25 < min_contention_ratio → normally skipped by gate 7
        out_b = torch.zeros(16384, dtype=torch.float32)
        idx_b = torch.randint(0, 16384, (4096,), dtype=torch.int64)
        vals_b = torch.randn(4096, dtype=torch.float32)

        args = (out_a, idx_a, vals_a, out_b, idx_b, vals_b)

        with torch.no_grad():
            expected = f(*args)
            torch.compile(f, backend="inductor", fullgraph=True)(*args)
        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 0)
        self.assertGreater(
            counters["inductor"]["partitioned_scatter_skipped_index_too_small"]
            + counters["inductor"]["partitioned_scatter_skipped_low_contention"],
            0,
        )

        counters.clear()
        torch._dynamo.reset()
        saved_force = config.partitioned_scatter_force
        try:
            config.partitioned_scatter_force = True
            with torch.no_grad():
                forced = torch.compile(f, backend="inductor", fullgraph=True)(*args)
        finally:
            config.partitioned_scatter_force = saved_force

        self.assertEqual(
            counters["inductor"]["partitioned_scatter_applied"],
            2,
            "force mode must apply to both ops regardless of heuristic gates",
        )
        for e, a in zip(expected, forced):
            self.assertTrue(
                torch.allclose(e, a, atol=1e-1, rtol=1e-2),
                f"force mode output mismatch: expected={e[:5]} actual={a[:5]}",
            )

    def test_skip_cpu_device(self):
        """CPU scatters are never rewritten, even with force enabled."""
        torch.manual_seed(21)
        N, n = 8192, 8

        def f(out, idx, vals):
            return out.index_put([idx], vals, accumulate=True)

        out = torch.zeros(n, dtype=torch.float32, device="cpu")
        idx = torch.randint(0, 4, (N,), dtype=torch.int64, device="cpu")
        vals = torch.randn(N, dtype=torch.float32, device="cpu")

        config.partitioned_scatter_force = True
        with torch.no_grad():
            expected = f(out, idx, vals)
            actual = torch.compile(f, backend="inductor", fullgraph=True)(
                out, idx, vals
            )

        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 0)
        self.assertGreater(
            counters["inductor"]["partitioned_scatter_skipped_cpu_device"],
            0,
            "CPU scatter should be skipped by the device gate",
        )
        self.assertTrue(torch.allclose(expected, actual, atol=1e-1, rtol=1e-2))

    def test_skip_atomic_fallback(self):
        torch.manual_seed(21)
        N, n, D = 8192, 8, 4

        def f(out, idx, vals):
            return out.scatter_add(0, idx, vals)

        idx = torch.randint(0, 4, (N, D), dtype=torch.int64)
        vals = torch.randint(0, 4, (N, D), dtype=torch.int64)
        out = torch.zeros(n, D, dtype=torch.int64)

        with torch.no_grad():
            expected = f(out, idx, vals)
            actual = torch.compile(f, backend="inductor", fullgraph=True)(
                out, idx, vals
            )
        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 0)
        self.assertGreater(
            counters["inductor"]["partitioned_scatter_skipped_atomic_fallback"], 0
        )
        self.assertEqual(expected, actual)

        counters.clear()
        torch._dynamo.reset()
        out = torch.zeros(n, D)
        vals = torch.randn(N, D)
        with DeterministicGuard(True), torch.no_grad():
            expected = f(out, idx, vals)
            actual = torch.compile(f, backend="inductor", fullgraph=True)(
                out, idx, vals
            )
        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 0)
        self.assertGreater(
            counters["inductor"]["partitioned_scatter_skipped_atomic_fallback"], 0
        )
        self.assertEqual(expected, actual, atol=1e-3, rtol=1e-3)

    def test_compute_num_partitions_tight_budget(self):
        """Memory constraint picks P=4: P=8 overhead (28 MB) exceeds 20 MB budget."""
        # P=4: overhead = 1M * 4 * 3 = 12 MB ≤ 20 MB
        # P=8: overhead = 1M * 4 * 7 = 28 MB > 20 MB
        result = _compute_num_partitions(20_000_000, 1_000_000, 4, min_p=2, max_p=128)
        self.assertEqual(result, 4)

    def test_widen_bytes_charged_outside_expanded_buffer(self):
        """fp32 partials also cost a widened copy of the values and the width the
        peak's own output copy cannot credit. Neither scales with num_partitions."""
        node = torch.fx.Graph().placeholder("x")

        def candidate(dtype, acc_dtype):
            return ScatterCandidate(
                output_node=node,
                index_node=node,
                scatter_dim=0,
                output_size=1_000_000,
                index_size=4_000_000,
                scatter_dim_size=1_000_000,
                values_numel=4_000_000,
                contention_ratio=4.0,
                writes_per_slot=4.0,
                dtype=dtype,
                acc_dtype=acc_dtype,
            )

        same = candidate(torch.float32, torch.float32)
        wider = candidate(torch.bfloat16, torch.float32)

        self.assertEqual(_widen_bytes(same), 0)
        # 4M values at fp32, plus the 2 bytes/element a bf16 output cannot cover.
        self.assertEqual(_widen_bytes(wider), 18_000_000)

    @config.patch(
        partitioned_scatter_min_index_size=1,
        partitioned_scatter_min_contention_ratio=0.0,
    )
    def test_scatter_widening_uses_full_source_size(self):
        """scatter permits src to be larger than index, and the rewrite widens
        all of it, so the charge cannot be derived from the index."""
        graph = torch.fx.Graph()
        input_node = graph.placeholder("input")
        index_node = graph.placeholder("index")
        values_node = graph.placeholder("values")
        output_node = graph.call_function(
            torch.ops.aten.scatter_add.default,
            (input_node, 0, index_node, values_node),
        )

        input_node.meta["val"] = torch.empty(4, 4, dtype=torch.bfloat16, device="meta")
        index_node.meta["val"] = torch.empty(2, 4, dtype=torch.int64, device="meta")
        values_node.meta["val"] = torch.empty(
            100, 4, dtype=torch.bfloat16, device="meta"
        )

        candidate = _evaluate_candidate(
            output_node, force=False, ctx=ScatterPassContext()
        )
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate.values_numel, values_node.meta["val"].numel())

    def test_compute_num_partitions_traffic_cap(self):
        """P <= writes_per_slot caps each buffer phase at the scatter's own
        traffic; min_p wins below that floor."""
        available = 10**12  # effectively unlimited

        # writes_per_slot=256 → cap=256, min(256, max_p=128) = 128
        result = _compute_num_partitions(
            available, 1024, 4, min_p=2, max_p=128, writes_per_slot=256
        )
        self.assertEqual(result, 128)

        # writes_per_slot=64 → cap=64
        result = _compute_num_partitions(
            available, 1024, 4, min_p=2, max_p=128, writes_per_slot=64
        )
        self.assertEqual(result, 64)

        # writes_per_slot=4 → cap=4
        result = _compute_num_partitions(
            available, 1024, 4, min_p=2, max_p=128, writes_per_slot=4
        )
        self.assertEqual(result, 4)

        # writes_per_slot=0.5 → cap=max(2, 1)=2
        result = _compute_num_partitions(
            available, 1024, 4, min_p=2, max_p=128, writes_per_slot=0.5
        )
        self.assertEqual(result, 2)

        # scatter index [1024, 1] into [16, 64] writes 1024 elements, not a full row.
        result = _compute_num_partitions(
            available, 16 * 64, 4, min_p=2, max_p=128, writes_per_slot=1024 / (16 * 64)
        )
        self.assertEqual(result, 2)

    @config.patch(partitioned_scatter_min_contention_ratio=4.0)
    def test_skip_low_contention_ratio_multidim(self):
        """
        Contention gate uses index_size / scatter_dim_size, not index_size / output_numel.

        For [vocab=4096, dim=64] with N=50000 indices:
          wrong: 50000 / (4096*64) = 0.19 → skip
          right: 50000 / 4096 = 12.2 → apply
        """
        vocab, dim, N = 4096, 64, 50_000

        def f(out, idx, vals):
            return out.index_put([idx], vals, accumulate=True)

        out = torch.zeros(vocab, dim, dtype=torch.float32)
        idx = torch.randint(0, vocab, (N,), dtype=torch.int64)
        vals = torch.randn(N, dim, dtype=torch.float32)

        with torch.no_grad():
            expected = f(out, idx, vals)
            actual = torch.compile(f, backend="inductor", fullgraph=True)(
                out.clone(), idx, vals
            )

        self.assertTrue(
            torch.allclose(expected, actual, atol=1e-1, rtol=1e-2),
            f"multidim scatter mismatch: {expected[:3]} vs {actual[:3]}",
        )
        self.assertGreater(
            counters["inductor"]["partitioned_scatter_applied"],
            0,
            "pass skipped for [vocab, dim] output — contention gate likely still uses "
            "output_numel instead of scatter_dim_size",
        )

    @unittest.skipUnless(HAS_GPU, "requires GPU for CUDA-aware memory tracking")
    @config.patch(partitioned_scatter_min_contention_ratio=1.0)
    def test_memory_aware_partition_count(self):
        """
        Verify that live tensor memory constrains num_partitions.

        The contention gate is pinned low so this exercises the memory budget
        in isolation (this graph's ratio is 11M/10M = 1.1).

        Graph: out(40 MB) + idx(88 MB) + vals(44 MB) + persistent(400 MB) inputs.
        The budget is sized off the peak at the index_put *allocation* point, where
        all four inputs plus the 40 MB output are live (612 MB) — idx/vals are only
        freed once the node completes. Headroom is derived from those sizes rather
        than hardcoded so it tracks any change to them.

        Sub-test 1: headroom fits P-1 extra output buffers → P=4 applied.
        Sub-test 2: floor = total_gpu → no headroom → pass skips.
        """
        torch.manual_seed(12)
        N = 11_000_000
        output_size = 10_000_000
        persist_n = 100_000_000

        def f(out, idx, vals, persistent):
            scattered = out.index_put([idx], vals, accumulate=True)
            return scattered + persistent.sum()

        out = torch.zeros(output_size, dtype=torch.float32, device=GPU_TYPE)
        idx = torch.randint(0, output_size, (N,), dtype=torch.int64, device=GPU_TYPE)
        vals = torch.randn(N, dtype=torch.float32, device=GPU_TYPE)
        persistent = torch.randn(persist_n, dtype=torch.float32, device=GPU_TYPE)

        with torch.no_grad():
            expected = f(out, idx, vals, persistent)

        _, total_gpu = (
            torch.xpu.mem_get_info() if GPU_TYPE == "xpu" else torch.cuda.mem_get_info()
        )

        out_bytes = output_size * 4
        baseline_peak = out_bytes + N * 8 + N * 4 + persist_n * 4 + out_bytes
        target_p = 4
        headroom = baseline_peak + (target_p - 1) * out_bytes

        saved_floor = config.partitioned_scatter_non_model_floor_bytes
        try:
            config.partitioned_scatter_non_model_floor_bytes = total_gpu - headroom
            with torch.no_grad():
                actual = torch.compile(f, backend="inductor", fullgraph=True)(
                    out, idx, vals, persistent
                )
        finally:
            config.partitioned_scatter_non_model_floor_bytes = saved_floor

        self.assertGreater(
            counters["inductor"]["partitioned_scatter_applied"],
            0,
            f"real memory pressure: pass should apply (headroom {headroom} bytes "
            f"leaves {(target_p - 1) * out_bytes} bytes for P={target_p})",
        )
        self.assertTrue(
            torch.allclose(expected, actual, atol=1e-2, rtol=1e-2),
            f"real memory pressure: output mismatch "
            f"expected[:5]={expected[:5]}\nactual[:5]={actual[:5]}",
        )

        counters.clear()
        torch._dynamo.reset()

        saved_floor = config.partitioned_scatter_non_model_floor_bytes
        try:
            config.partitioned_scatter_non_model_floor_bytes = total_gpu
            with torch.no_grad():
                actual_skipped = torch.compile(f, backend="inductor", fullgraph=True)(
                    out, idx, vals, persistent
                )
        finally:
            config.partitioned_scatter_non_model_floor_bytes = saved_floor

        self.assertEqual(
            counters["inductor"]["partitioned_scatter_applied"],
            0,
            "floor=total_gpu: no headroom, pass must skip",
        )
        self.assertGreater(
            counters["inductor"]["partitioned_scatter_skipped_memory_budget"],
            0,
        )
        self.assertTrue(
            torch.allclose(expected, actual_skipped, atol=1e-2, rtol=1e-2),
            "floor=total_gpu: output should still be correct (pass gracefully skips)",
        )

    @unittest.skipUnless(HAS_GPU, "requires GPU for CUDA-aware memory tracking")
    @config.patch(partitioned_scatter_min_contention_ratio=1.0)
    def test_memory_budget_shared_across_scatters(self):
        """
        Several scatters in one graph must share the budget, not each claim it.

        The memory profile describes the untransformed graph, so a candidate
        evaluated after an earlier rewrite has to be charged for that scatter's
        expanded buffer — otherwise N scatters each commit the full budget.

        Three 20 MB scatters here share room for one extra buffer, so exactly
        one may be rewritten.
        """
        torch.manual_seed(13)
        S = 5_000_000
        N = 20_000_000

        def f(out0, out1, out2, idx, vals):
            a = out0.index_put([idx], vals, accumulate=True)
            b = out1.index_put([idx], vals, accumulate=True)
            c = out2.index_put([idx], vals, accumulate=True)
            return a, b, c

        outs = [torch.zeros(S, dtype=torch.float32, device=GPU_TYPE) for _ in range(3)]
        idx = torch.randint(0, S, (N,), dtype=torch.int64, device=GPU_TYPE)
        vals = torch.randn(N, dtype=torch.float32, device=GPU_TYPE)
        args = (*outs, idx, vals)

        with torch.no_grad():
            expected = f(*args)

        _, total_gpu = (
            torch.xpu.mem_get_info() if GPU_TYPE == "xpu" else torch.cuda.mem_get_info()
        )

        # Each out dies right after its own scatter, so the peak at every
        # index_put is the three inputs plus that node's 20 MB output.
        out_bytes = S * 4
        baseline_peak = 3 * out_bytes + N * 8 + N * 4 + out_bytes
        # Room for a single P=2 buffer: one scatter fits, the other two must not.
        headroom = baseline_peak + out_bytes

        saved_floor = config.partitioned_scatter_non_model_floor_bytes
        try:
            config.partitioned_scatter_non_model_floor_bytes = total_gpu - headroom
            with torch.no_grad():
                actual = torch.compile(f, backend="inductor", fullgraph=True)(*args)
        finally:
            config.partitioned_scatter_non_model_floor_bytes = saved_floor

        applied = counters["inductor"]["partitioned_scatter_applied"]
        self.assertEqual(
            applied,
            1,
            f"budget fits one expanded buffer but {applied} scatters were "
            f"rewritten: the per-invocation budget is not shared",
        )
        for i, (e, a) in enumerate(zip(expected, actual)):
            self.assertTrue(
                torch.allclose(e, a, atol=1e-2, rtol=1e-2),
                f"output {i} mismatch: expected[:5]={e[:5]}\nactual[:5]={a[:5]}",
            )

    # ROCm only: the floor below was calibrated on MI300X, with the ROCm tuning.
    # Speedups on other GPUs vary (some NVIDIA CI hosts see ~1.35x).
    @runOnRocm
    @unittest.skipUnless(HAS_GPU, "requires GPU")
    def test_perf_atomic_contention(self):
        """
        Reproduce the PR benchmark: three index_put(accumulate=True) ops with
        moderate contention (8 slots). CI on ROCm MI300X delivers ≈1.8×, so the
        1.5× floor catches regressions with enough slack for hardware variance.
        """
        torch.manual_seed(42)
        N, D, n = 1_000_000, 100, 501
        MIN_SPEEDUP = 1.5

        def scatter_fn(out0, out1, out2, idx, vals):
            out0 = out0.index_put([idx], vals, accumulate=True)
            out1 = out1.index_put([idx], vals, accumulate=True)
            out2 = out2.index_put([idx], vals, accumulate=True)
            return out0, out1, out2

        vals = torch.randn(N, D, dtype=torch.float32, device=GPU_TYPE)
        out0 = torch.zeros(n, D, dtype=torch.float32, device=GPU_TYPE)
        out1 = torch.zeros(n, D, dtype=torch.float32, device=GPU_TYPE)
        out2 = torch.zeros(n, D, dtype=torch.float32, device=GPU_TYPE)
        idx = torch.randint(0, 8, (N,), dtype=torch.int64, device=GPU_TYPE)
        inputs = (out0, out1, out2, idx, vals)

        config.partitioned_scatter_enabled = False
        torch._dynamo.reset()
        baseline_fn = torch.compile(scatter_fn, backend="inductor", fullgraph=True)
        with torch.no_grad():
            for _ in range(3):
                baseline_fn(*inputs)
        baseline_ms = benchmarker.benchmark_gpu(lambda: baseline_fn(*inputs))

        config.partitioned_scatter_enabled = True
        torch._dynamo.reset()
        counters.clear()
        partitioned_fn = torch.compile(scatter_fn, backend="inductor", fullgraph=True)
        with torch.no_grad():
            for _ in range(3):
                partitioned_fn(*inputs)
        partitioned_ms = benchmarker.benchmark_gpu(lambda: partitioned_fn(*inputs))

        speedup = baseline_ms / partitioned_ms
        n_applied = counters["inductor"]["partitioned_scatter_applied"]

        print(
            f"\nbaseline={baseline_ms:.3f} ms  "
            f"partitioned={partitioned_ms:.3f} ms  "
            f"speedup={speedup:.2f}×  applied={n_applied}"
        )

        self.assertGreater(
            n_applied,
            0,
            "pass did not apply to any op — check gates/config",
        )
        self.assertGreater(
            speedup,
            MIN_SPEEDUP,
            f"expected ≥{MIN_SPEEDUP:.1f}× speedup (moderate contention, 8 slots), "
            f"got {speedup:.2f}×  "
            f"(baseline={baseline_ms:.3f} ms, partitioned={partitioned_ms:.3f} ms)",
        )

        config.partitioned_scatter_enabled = True


class TestPartitionedScatterHeuristics(TestCase):
    """The tuning of CUDA builds on every backend: block grouping, small
    outputs, the buffer cap, the unrolled partition sum, multi-index scatters
    and run-time partitions. Also the tuning that ROCm and other builds keep."""

    def setUp(self):
        super().setUp()
        counters.clear()
        torch._dynamo.reset()
        stack = contextlib.ExitStack()
        stack.enter_context(_tuning(cuda=True))
        stack.enter_context(config.patch(partitioned_scatter_enabled=True))
        self.addCleanup(stack.close)

    def _compile(self, f, *args, dynamic=None):
        counters.clear()
        torch._dynamo.reset()
        with torch.no_grad():
            return torch.compile(f, fullgraph=True, dynamic=dynamic)(*args)

    def _assert_matches_fp64(self, f, args, actual, rel=1e-5):
        """actual against f in float64, relative to the largest output."""
        with torch.no_grad():
            expected = f(*(_double(a) for a in args))
        scale = max(expected.abs().max().item(), 1.0)
        err = (actual.double() - expected).abs().max().item()
        self.assertLessEqual(err, rel * scale, f"{err=} {scale=}")
        return err / scale

    def _assert_exact(self, f, args, actual):
        """actual equals f in float64 exactly, for values from _integer_values."""
        with torch.no_grad():
            expected = f(*(_double(a) for a in args))
        self.assertEqual(actual.double(), expected, atol=0, rtol=0)

    def _applied(self, key="applied"):
        return counters["inductor"][f"partitioned_scatter_{key}"]

    def _post_grad_nodes(self, f, *args, dynamic=None):
        nodes = []

        def capture(graph):
            nodes.extend(map(_as_left_by_the_pass, graph.nodes))

        with config.patch(post_grad_custom_post_pass=capture):
            self._compile(f, *args, dynamic=dynamic)
        return nodes

    def _post_grad_targets(self, f, *args):
        return [node.target for node in self._post_grad_nodes(f, *args)]

    def _block_sizes(self, f, *args):
        return [
            node.args[1]
            for node in self._post_grad_nodes(f, *args)
            if node.target is aten.div.Scalar_mode
        ]

    def _buffer_shapes(self, f, *args):
        """The shapes of the buffers that the graph fills, the expanded one
        among them."""
        return [
            list(node.args[0])
            for node in self._post_grad_nodes(f, *args)
            if node.target is aten.full.default
        ]

    def test_block_grouping(self):
        """Writes i // 512 share a partition, rows i // 4. The tuning of ROCm
        and other builds keeps the interleaved op_id & (P - 1)."""
        torch.manual_seed(0)
        rows, n = 64, 1 << 16
        idx = torch.randint(0, rows, (n,))

        def f(idx, src):
            out = torch.zeros(rows, dtype=src.dtype, device=src.device)
            return out.index_add_(0, idx, src)

        def g(idx, src):
            out = torch.zeros(rows, 8, dtype=src.dtype, device=src.device)
            return out.index_put_((idx,), src, accumulate=True)

        for fn, src, block_size in (
            (f, torch.randn(n), 512),
            (g, torch.randn(n, 8), 4),
        ):
            with self.subTest(fn.__name__):
                self.assertEqual(self._block_sizes(fn, idx, src), [block_size])
                self.assertEqual(self._applied(), 1)
                self._assert_matches_fp64(fn, (idx, src), self._compile(fn, idx, src))
                with _tuning(cuda=False):
                    targets = self._post_grad_targets(fn, idx, src)
                    self.assertEqual(self._applied(), 1)
                    self.assertIn(aten.bitwise_and.Scalar, targets)
                    self.assertNotIn(aten.div.Scalar_mode, targets)
                    actual = self._compile(fn, idx, src)
                self._assert_matches_fp64(fn, (idx, src), actual)

    def test_block_size_follows_the_iteration(self):
        """A write is a row when its elements come after the indexed
        dimensions, innermost in the iteration. Along a later dimension it
        writes one element per row at a stride, so consecutive elements are
        consecutive writes, which take the one-element block size."""
        torch.manual_seed(0)
        n = 1 << 16
        idx, i8, j8 = (torch.randint(0, high, (n,)) for high in (64, 8, 8))

        def index_add_dim1(idx, src):
            out = torch.zeros(4, 64, dtype=src.dtype, device=src.device)
            return out.index_add_(1, idx, src)

        def histograms(idx, src):
            out = torch.zeros(4, 64, dtype=src.dtype, device=src.device)
            return out.scatter_add_(1, idx, src)

        def leading_slice(out, idx, jdx, src):
            return aten.index_put(out, [None, idx, jdx], src, True)

        def non_adjacent(out, idx, jdx, src):
            return aten.index_put(out, [idx, None, jdx], src, True)

        cases = (
            (index_add_dim1, (idx, torch.randn(4, n)), 512),
            (histograms, (torch.randint(0, 64, (4, n)), torch.randn(4, n)), 512),
            (leading_slice, (torch.zeros(4, 8, 8), i8, j8, torch.randn(4, n)), 512),
            (non_adjacent, (torch.zeros(8, 4, 8), i8, j8, torch.randn(n, 4)), 4),
        )
        for f, args, block_size in cases:
            with self.subTest(f.__name__):
                self.assertEqual(self._block_sizes(f, *args), [block_size])
                self.assertEqual(self._applied(), 1)
                self._assert_matches_fp64(f, args, self._compile(f, *args))

    def test_small_outputs_take_64_partitions(self):
        """Up to 32 KiB per copy, a static output takes 64 partitions; a
        larger one takes max_partitions (a dynamic output too, see
        test_dynamic_output_keeps_max_partitions)."""
        torch.manual_seed(0)
        n = 1 << 20

        def scatter(rows, cols):
            def f(idx, src):
                out = torch.zeros(rows, cols, dtype=src.dtype, device=src.device)
                return out.index_put_((idx,), src, accumulate=True)

            return f

        for rows, cols, partitions in ((64, 128, 64), (64, 129, 16), (8, 1, 64)):
            with self.subTest(rows=rows, cols=cols):
                idx = torch.randint(0, rows, (n,))
                src = _integer_values(n, cols)
                f = scatter(rows, cols)
                shapes = self._buffer_shapes(f, idx, src)
                self.assertIn([partitions * rows, cols], shapes)
                self.assertEqual(self._applied(), 1)
                self._assert_exact(f, (idx, src), self._compile(f, idx, src))

    def test_buffer_cap(self):
        """With a 1 MiB cap, 16 copies of a 128 KiB output need 2 MiB: 8 are
        left. A 2 MiB output fits no copy and is skipped."""
        torch.manual_seed(0)

        def scatter(rows):
            def f(idx, src):
                out = torch.zeros(rows, 64, dtype=src.dtype, device=src.device)
                return out.index_put_((idx,), src, accumulate=True)

            return f

        with _buffer_cap(1):
            idx = torch.randint(0, 512, (1 << 17,))
            src = torch.randn(1 << 17, 64)
            f = scatter(512)
            self.assertIn([4096, 64], self._buffer_shapes(f, idx, src))
            self.assertEqual(self._applied(), 1)
            self._assert_matches_fp64(f, (idx, src), self._compile(f, idx, src))

            idx = torch.randint(0, 8192, (1 << 20,))
            src = torch.randn(1 << 20, 64)
            f = scatter(8192)
            actual = self._compile(f, idx, src)
            self.assertEqual(self._applied(), 0)
            self.assertEqual(self._applied("skipped_memory_cap"), 1)
            self._assert_matches_fp64(f, (idx, src), actual)

    def test_unrolled_partition_sum(self):
        """Up to 32 copies add in one pointwise kernel, also with a dynamic
        number of writes. The 64 copies of a small static output, or of any
        output with max_partitions 64, keep the reduction, and so does the
        tuning of ROCm and other builds."""
        torch.manual_seed(0)
        n = 1 << 20

        def scatter(rows):
            def f(idx, src):
                out = torch.zeros(rows, 64, dtype=src.dtype, device=src.device)
                return out.index_put_((idx,), src, accumulate=True)

            return f

        # (rows, CUDA tuning, dynamic, max_partitions, copies added unrolled)
        cases = (
            (512, True, None, 16, 16),
            (512, True, True, 16, 16),
            (512, True, None, 32, 32),
            (512, True, None, 64, 0),
            (64, True, None, 16, 0),
            (512, False, None, 64, 0),
        )
        for rows, cuda, dynamic, max_partitions, unrolled in cases:
            for dtype in (torch.float32, torch.bfloat16):
                with (
                    self.subTest(
                        rows=rows,
                        cuda=cuda,
                        dynamic=dynamic,
                        P=max_partitions,
                        dtype=dtype,
                    ),
                    _tuning(cuda),
                    config.patch(partitioned_scatter_max_partitions=max_partitions),
                ):
                    f = scatter(rows)
                    idx = torch.randint(0, rows, (n,))
                    src = torch.randn(n, 64, dtype=dtype)
                    nodes = self._post_grad_nodes(f, idx, src, dynamic=dynamic)
                    targets = [node.target for node in nodes]
                    self.assertEqual(self._applied(), 1)
                    # The rows of the closure make the output dynamic too.
                    dynamic_output = int(bool(dynamic) and cuda)
                    self.assertEqual(self._applied("guarded"), dynamic_output)
                    runtime = self._applied("runtime_partitions")
                    self.assertEqual(runtime, dynamic_output)
                    self.assertEqual(aten.sum.dim_IntList in targets, not unrolled)
                    self.assertEqual(targets.count(aten.select.int), unrolled)
                    actual = self._compile(f, idx, src, dynamic=dynamic)
                    rel = 1e-5 if dtype == torch.float32 else 1e-2
                    self._assert_matches_fp64(f, (idx, src), actual, rel)

    def test_accuracy_against_eager(self):
        """fp32 matches float64 eager; with fp32 partials, fp16 and bf16 are no
        less accurate than the scatter without the pass."""
        torch.manual_seed(0)
        rows, n = 64, 1 << 17
        idx = torch.randint(0, rows, (n,))

        def index_put(idx, src):
            out = torch.zeros(rows, 32, dtype=src.dtype, device=src.device)
            return out.index_put_((idx,), src, accumulate=True)

        def index_add(idx, src):
            out = torch.zeros(rows, dtype=src.dtype, device=src.device)
            return out.index_add_(0, idx, src)

        def scatter_add(idx, src):
            out = torch.zeros(rows, 8, dtype=src.dtype, device=src.device)
            return out.scatter_add_(0, idx[:, None].expand(-1, 8), src)

        def embedding_backward(idx, grad):
            return aten.embedding_dense_backward(grad, idx, rows, -1, False)

        cases = [(index_put, (n, 32)), (index_add, (n,)), (scatter_add, (n, 8))]
        if GPU_TYPE != "xpu":
            # embedding_dense_backward is not decomposed on XPU.
            cases.append((embedding_backward, (n, 16)))
        for f, shape in cases:
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                with self.subTest(op=f.__name__, dtype=dtype):
                    src = torch.randn(shape, dtype=dtype)
                    actual = self._compile(f, idx, src)
                    self.assertEqual(self._applied(), 1)
                    self.assertEqual(actual.dtype, dtype)
                    if dtype == torch.float32:
                        self._assert_matches_fp64(f, (idx, src), actual)
                        continue
                    with config.patch(partitioned_scatter_enabled=False):
                        plain = self._compile(f, idx, src)
                    plain_err = self._assert_matches_fp64(f, (idx, src), plain, 1)
                    err = self._assert_matches_fp64(f, (idx, src), actual, 1e-2)
                    self.assertLessEqual(err, plain_err * 1.01 + 1e-3)

    def test_nonzero_destination(self):
        """The partial sums add to what the destination already holds."""
        torch.manual_seed(0)
        idx = torch.randint(0, 50, (1 << 16,))
        src = torch.randn(1 << 16, 60)

        def f(idx, src):
            out = torch.full((50, 60), 1.5, dtype=src.dtype, device=src.device)
            return out.index_put_((idx,), src, accumulate=True)

        actual = self._compile(f, idx, src)
        self.assertEqual(self._applied(), 1)
        self._assert_matches_fp64(f, (idx, src), actual)

    def test_two_scatters_share_a_source(self):
        torch.manual_seed(0)
        idx = torch.randint(0, 1 << 20, (1 << 16,))
        src = torch.randn(1 << 16, 64)

        def f(idx, src):
            a = torch.zeros(32, 64, dtype=src.dtype, device=src.device)
            b = torch.zeros(48, 64, dtype=src.dtype, device=src.device)
            a.index_put_((idx % 32,), src, accumulate=True)
            b.index_put_((idx % 48,), src * 3, accumulate=True)
            return a, b

        actual = self._compile(f, idx, src)
        self.assertEqual(self._applied(), 2)
        with torch.no_grad():
            expected = f(idx, src.double())
        for a, e in zip(actual, expected):
            self.assertEqual(a.double(), e, atol=1e-3, rtol=1e-5)

    def _dynamic_scatter(self, rows=64):
        def f(idx, src):
            out = torch.zeros(rows, dtype=src.dtype, device=src.device)
            return out.index_add_(0, idx, src)

        def inputs(n):
            return torch.randint(0, rows, (n,)), torch.randn(n)

        return f, inputs

    def _compile_dynamic(self, f, args, dynamic=None, enabled=True):
        """Compile with dim dynamic[i] of args[i] dynamic (default: dim 0 of all
        args). Returns the compiled function, the shape guards and the nodes of
        the post-grad graph."""
        shape_envs = []
        nodes = []

        def backend(gm, example_inputs):
            fake_mode = torch._guards.detect_fake_mode(example_inputs)
            shape_envs.append(fake_mode.shape_env)
            return compile_fx(gm, example_inputs)

        def capture(graph):
            nodes.extend(map(_as_left_by_the_pass, graph.nodes))

        counters.clear()
        torch._dynamo.reset()
        if dynamic is None:
            dynamic = dict.fromkeys(range(len(args)), 0)
        for i, dim in dynamic.items():
            torch._dynamo.mark_dynamic(args[i], dim)
        compiled = torch.compile(f, backend=backend, fullgraph=True)
        # The pass reads the size hints, which the FX graph cache key leaves out.
        with (
            config.patch(
                partitioned_scatter_enabled=enabled,
                force_disable_caches=True,
                post_grad_custom_post_pass=capture,
            ),
            torch.no_grad(),
        ):
            compiled(*args)
        (shape_env,) = shape_envs
        return compiled, [str(guard.expr) for guard in shape_env.guards], nodes

    def _symbolic_buffer_sizes(self, nodes):
        """The symbolic sizes of the buffers that the graph fills."""
        return [
            size
            for node in nodes
            if node.target is aten.full.default
            for size in node.meta["val"].shape
            if isinstance(size, torch.SymInt)
        ]

    def _run(self, f, compiled, calls, graphs=0, exact=False):
        """Runs compiled on the args of each call and checks it against f in
        float64. Dynamo compiles exactly graphs new graphs for them."""
        before = counters["stats"]["unique_graphs"]
        with config.patch(force_disable_caches=True), torch.no_grad():
            for args in calls:
                actual = compiled(*args)
                if exact:
                    self._assert_exact(f, args, actual)
                else:
                    self._assert_matches_fp64(f, args, actual)
        self.assertEqual(counters["stats"]["unique_graphs"] - before, graphs)

    def test_guarded_gates(self):
        """With a dynamic number of writes into a static output, one guard on
        the gates, at least 128 writes per row, decides the rewrite for every
        call of a graph: Dynamo compiles a graph for each side of it, once.
        The rewritten graph takes all 64 partitions of the small output with
        no run-time partition count, and the guard is the only one that the
        scatter without the pass does not have."""
        torch.manual_seed(0)
        f, inputs = self._dynamic_scatter()
        _, plain_guards, _ = self._compile_dynamic(f, inputs(1 << 17), enabled=False)
        compiled, guards, nodes = self._compile_dynamic(f, inputs(1 << 17))
        self.assertEqual(self._applied(), 1)
        self.assertEqual(self._applied("guarded"), 1)
        self.assertEqual(self._applied("runtime_partitions"), 0)
        self.assertEqual(self._symbolic_buffer_sizes(nodes), [])
        (mask,) = [
            node.args[1] for node in nodes if node.target is aten.bitwise_and.Scalar
        ]
        self.assertEqual(mask, 63)
        (guard,) = [guard for guard in guards if guard not in plain_guards]
        self.assertIn("8192", guard)

        self._run(f, compiled, [inputs(n) for n in (8192, 1 << 17, 1 << 20)])
        self._run(f, compiled, [inputs(8191)], graphs=1)
        self.assertEqual(self._applied("skipped_low_contention"), 1)
        sizes = (64, 4096, 8191, 8192, 1 << 17, 1 << 20)
        self._run(f, compiled, [inputs(n) for n in sizes])
        self.assertEqual(self._applied(), 1)

    def test_guard_at_the_hint(self):
        """A graph compiled below 128 writes per row keeps the plain scatter,
        with the guard that makes Dynamo compile the rewrite for a call at the
        threshold. A declared range below the threshold decides it with no
        guard."""
        torch.manual_seed(0)
        f, inputs = self._dynamic_scatter()
        for n, bounds in ((4096, {}), (8191, {}), (4096, {"min": 2, "max": 4096})):
            with self.subTest(n=n, **bounds):
                args = inputs(n)
                for arg in args:
                    torch._dynamo.mark_dynamic(arg, 0, **bounds)
                compiled, _, _ = self._compile_dynamic(f, args, dynamic={})
                self.assertEqual(self._applied(), 0)
                self.assertEqual(self._applied("skipped_low_contention"), 1)
                self.assertEqual(self._applied("guarded"), int(not bounds))
                if not bounds:
                    self._run(f, compiled, [inputs(1 << 17)], graphs=1)
                    self.assertEqual(self._applied(), 1)

    def _dynamic_output_scatter(self, cols=64):
        def f(base, idx, src):
            out = torch.zeros_like(base)
            return out.index_put_((idx,), src, accumulate=True)

        def inputs(rows, n):
            idx = torch.randint(0, rows, (n,))
            return torch.empty(rows, cols), idx, torch.randn(n, cols)

        return f, inputs

    def test_one_guard_for_both_conditions(self):
        """One guard holds the buffer cap and the gates of a dynamic output,
        so the calls that fail either share one graph with the plain scatter:
        with a 1 MiB cap, 4096 rows fit 1 copy, and 4096 writes into 64 rows
        are 64 per row."""
        torch.manual_seed(0)
        f, inputs = self._dynamic_output_scatter()
        with _buffer_cap(1):
            compiled, _, _ = self._compile_dynamic(f, inputs(512, 1 << 17))
            self.assertEqual(self._applied(), 1)
            self._run(f, compiled, [inputs(4096, 1 << 20)], graphs=1)
            self.assertEqual(self._applied("skipped_memory_cap"), 1)
            self._run(f, compiled, [inputs(64, 4096), inputs(1024, 1 << 17)])
        self.assertEqual(self._applied("guarded"), 2)

    def test_guard_from_the_backward(self):
        """The scatter of the backward of an indexing, into a dynamic number
        of rows, gets its guard while AOTAutograd compiles the backward with
        the forward, before Dynamo makes the guards of the frame. Dynamo then
        compiles both again for a call on the other side of the gates."""
        torch.manual_seed(0)
        n = 1 << 16

        def f(weight, idx, grad):
            return weight[idx] * grad

        compiled = torch.compile(f, dynamic=True, fullgraph=True)
        with config.patch(force_disable_caches=True):
            for rows, graphs in ((256, 1), (400, 0), (2048, 1), (300, 0), (4096, 0)):
                with self.subTest(rows=rows):
                    weight = torch.randn(rows, 64, requires_grad=True)
                    idx = torch.randint(0, rows, (n,))
                    grad = _integer_values(n, 64)
                    before = counters["stats"]["unique_graphs"]
                    compiled(weight, idx, grad).sum().backward()
                    added = counters["stats"]["unique_graphs"] - before
                    self.assertEqual(added, graphs)
                    expected = weight.detach().double().requires_grad_()
                    f(expected, idx, grad.double()).sum().backward()
                    self.assertEqual(
                        weight.grad.double(), expected.grad, atol=0, rtol=0
                    )
        self.assertEqual(self._applied(), 1)
        self.assertEqual(self._applied("guarded"), 2)

    @torch._dynamo.config.patch(recompile_limit=8)
    def test_guard_blockers(self):
        """The pass adds a guard on the sizes only where Dynamo recompiles the
        graph for the calls that fail it: not under AOTInductor, nor once the
        shape environment is frozen, on an unbacked size, outside a Dynamo
        frame, or in a frame that may not compile again: under
        error_on_recompile, or once it has compiled half of recompile_limit
        times (strict declared ranges: test_declared_ranges). The cache key
        holds the reason only where the pass may rewrite: by default, for a
        graph on a CUDA device with a visible device of compute capability
        10.0 or later (test_tuned_device_visible), and with True, for a graph
        on any device but the CPU."""
        shape_env = ShapeEnv()
        symbol = shape_env.create_symbol(
            1 << 17, ConstantSource("writes"), dynamic_dim=DimDynamic.DYNAMIC
        )
        condition = shape_env.create_symintnode(symbol, hint=1 << 17) >= 8192
        self.assertEqual(_guard_blocker(condition), "no_frame")
        for frame_compile_id, blocker in ((0, None), (3, None), (4, "recompiles")):
            compile_id = CompileId(frame_id=0, frame_compile_id=frame_compile_id)
            with (
                self.subTest(frame_compile_id=frame_compile_id),
                compile_context(CompileContext(compile_id)),
            ):
                self.assertEqual(_guard_blocker(condition), blocker)
                with V.set_aot_compilation(True):
                    self.assertEqual(_guard_blocker(condition), "aot")
                unbacked = shape_env.create_unbacked_symint() >= 8192
                self.assertEqual(_guard_blocker(unbacked), "unbacked")
        with (
            compile_context(CompileContext(CompileId(frame_id=0, frame_compile_id=0))),
            torch._dynamo.config.patch(error_on_recompile=True),
        ):
            self.assertEqual(_guard_blocker(condition), "recompiles")
            with torch._guards.tracing(
                torch._guards.TracingContext(FakeTensorMode(shape_env=shape_env))
            ):
                for enabled, visible, device, key in (
                    (None, True, "cuda", ("recompiles",)),
                    (None, False, "cuda", ()),
                    (None, True, "xpu", ()),
                    (True, False, "cuda", ("recompiles",)),
                    (True, True, "xpu", ("recompiles",)),
                    (True, True, "cpu", ()),
                ):
                    with (
                        self.subTest(enabled=enabled, visible=visible, device=device),
                        _tuning(cuda=True),
                        config.patch(partitioned_scatter_enabled=enabled),
                        mock.patch.object(
                            reduced_atomic_contention,
                            "_tuned_device_visible",
                            return_value=visible,
                        ),
                    ):
                        self.assertEqual(guard_cache_key(OrderedSet([device])), key)
        shape_env.freeze()
        self.assertEqual(_guard_blocker(condition), "frozen")

    def test_tuned_device_visible(self):
        """With no device the pass cannot rewrite by default. Before CUDA is
        initialized, a device may be of compute capability 10.0, and reading
        its capability would initialize CUDA. Once it is initialized, a device
        of compute capability 10.0 counts wherever it is in the device list."""
        for initialized, capabilities, visible in (
            (False, [], False),
            (False, [None], True),
            (True, [(9, 0), (9, 0)], False),
            (True, [(9, 0), (10, 0)], True),
        ):
            with (
                self.subTest(initialized=initialized, capabilities=capabilities),
                mock.patch.object(torch.version, "hip", None),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(
                    torch.cuda, "is_initialized", return_value=initialized
                ),
                mock.patch.object(
                    torch.cuda, "device_count", return_value=len(capabilities)
                ),
                mock.patch.object(
                    torch.cuda,
                    "get_device_capability",
                    side_effect=capabilities.__getitem__,
                ),
            ):
                self.assertEqual(_tuned_device_visible(), visible)

    def test_absent_device_is_not_tuned(self):
        """With no visible GPU, or for a fake cuda:N past the device count,
        the default skips the scatter instead of failing to read the
        capability."""
        for available, device in ((False, 0), (True, torch.device("cuda", 1))):
            with (
                self.subTest(available=available, device=device),
                mock.patch.object(torch.version, "hip", None),
                mock.patch.object(torch.cuda, "is_available", return_value=available),
                mock.patch.object(torch.cuda, "device_count", return_value=1),
                mock.patch.object(
                    torch.cuda, "get_device_capability", side_effect=AssertionError
                ),
            ):
                self.assertFalse(_sm100_or_later(device))

    def test_non_finite_contention_ratio(self):
        """A min_contention_ratio of inf skips every scatter as low
        contention, and nan none, as the float comparison of the gate does."""
        n = 1 << 18
        node = self._index_put_graph(
            torch.empty(64, device="meta"),
            [torch.empty(n, dtype=torch.int64, device="meta")],
            torch.empty(n, device="meta"),
        )
        for ratio, skips in ((float("inf"), {"low_contention": 1}), (float("nan"), {})):
            with (
                self.subTest(ratio=ratio),
                config.patch(partitioned_scatter_min_contention_ratio=ratio),
            ):
                candidate, reasons = self._skip_reasons(node)
                self.assertEqual(reasons, skips)
                self.assertEqual(candidate is None, bool(skips))

    def test_declared_ranges(self):
        """No guard may narrow a range declared with mark_dynamic(min=, max=).
        Across the gates, the graph reads them at the size hint, and picks the
        partitions per call for every size in the range, with no recompile.
        Within them, the range decides with no guard: with a 1 MiB cap, 2048
        rows of a dynamic output fit 2 copies, and 1024 rows fit 4, so its
        partition count still changes per call. Inductor bounds that count by
        16, so the expanded buffer needs no 32-bit indexing guard on the
        range either. A range from maybe_mark_dynamic only warns, and takes
        the guard."""
        torch.manual_seed(0)
        f, inputs = self._dynamic_scatter()
        for mark, unguarded in (
            (torch._dynamo.mark_dynamic, True),
            (torch._dynamo.maybe_mark_dynamic, False),
        ):
            with self.subTest(mark.__name__):
                args = inputs(1 << 17)
                for arg in args:
                    mark(arg, 0, min=2, max=1 << 20)
                compiled, _, _ = self._compile_dynamic(f, args, dynamic={})
                self.assertEqual(self._applied(), 1)
                self.assertEqual(self._applied("unguarded_strict_range"), unguarded)
                self.assertEqual(self._applied("guarded"), int(not unguarded))
                self.assertEqual(self._applied("runtime_partitions"), unguarded)
                sizes = (64, 8191, 8192, 1 << 20)
                self._run(f, compiled, [inputs(n) for n in sizes], graphs=1 - unguarded)

        f, inputs = self._dynamic_output_scatter()
        args = inputs(2048, 1 << 20)
        torch._dynamo.mark_dynamic(args[0], 0, min=2, max=2048)
        with _buffer_cap(1):
            compiled, _, _ = self._compile_dynamic(f, args, dynamic={})
            self.assertEqual(self._applied(), 1)
            self.assertEqual(self._applied("guarded"), 0)
            self.assertEqual(self._applied("runtime_partitions"), 1)
            sizes = (2048, 1000, 64, 2)
            self._run(f, compiled, [inputs(rows, 1 << 20) for rows in sizes])

    def test_declared_range_fixes_the_partition_count(self):
        """Where the declared range of a dynamic output fixes its partition
        count below num_partitions, the partition sum adds that many copies:
        with a 1 MiB cap, 1500 to 2048 rows of 64 fp32 columns fit 2 copies,
        and 600 to 1024 rows fit 4. A range from maybe_mark_dynamic fixes it
        too."""
        torch.manual_seed(0)
        f, inputs = self._dynamic_output_scatter()
        n = 1 << 18
        for mark, low, high, copies in (
            (torch._dynamo.mark_dynamic, 1500, 2048, 2),
            (torch._dynamo.maybe_mark_dynamic, 600, 1024, 4),
        ):
            with self.subTest(mark.__name__, low=low, high=high), _buffer_cap(1):
                args = inputs(high, n)
                mark(args[0], 0, min=low, max=high)
                compiled, _, nodes = self._compile_dynamic(f, args, dynamic={})
                self.assertEqual(self._applied(), 1)
                self.assertEqual(self._applied("runtime_partitions"), 0)
                targets = [node.target for node in nodes]
                self.assertEqual(targets.count(aten.select.int), copies)
                self._run(f, compiled, [inputs(rows, n) for rows in (low, high)])

    def test_declared_range_of_a_replaced_size(self):
        """a + b makes the sizes of a and b one symbol, which can replace the
        symbol of a size declared with mark_dynamic(min=, max=). A guard on
        it would narrow the declared range too, so the pass adds none,
        whichever of the two sizes is declared."""
        torch.manual_seed(0)

        # b holds integers, so the index is the same in float64.
        def f(a, b):
            src = a + b
            out = torch.zeros(64, dtype=src.dtype, device=src.device)
            return out.index_add_(0, b.long() % 64, src)

        def inputs(n):
            return torch.randn(n), torch.randint(0, 64, (n,)).float()

        for declared in (0, 1):
            with self.subTest(declared=declared):
                args = inputs(1 << 17)
                torch._dynamo.mark_dynamic(args[declared], 0, min=2, max=1 << 20)
                torch._dynamo.mark_dynamic(args[1 - declared], 0)
                compiled, _, _ = self._compile_dynamic(f, args, dynamic={})
                self.assertEqual(self._applied(), 1)
                self.assertEqual(self._applied("unguarded_strict_range"), 1)
                self._run(f, compiled, [inputs(n) for n in (64, 8191, 1 << 20)])

    def test_recompile_budget(self):
        """The pass adds guards while the frame has compiled fewer than half
        of recompile_limit times. Past that, a graph reads the gates at the
        size hints, with no guard, and serves every size from then on."""
        torch.manual_seed(0)
        f, inputs = self._dynamic_scatter()
        with torch._dynamo.config.patch(recompile_limit=2):
            compiled, _, _ = self._compile_dynamic(f, inputs(1 << 17))
            self.assertEqual(self._applied("guarded"), 1)
            self._run(f, compiled, [inputs(4096)], graphs=1)
            self.assertEqual(self._applied("unguarded_recompiles"), 1)
            self.assertEqual(self._applied("skipped_low_contention"), 1)
            self._run(f, compiled, [inputs(n) for n in (1 << 17, 64, 1 << 20)])
        self.assertEqual(self._applied(), 1)

    def test_no_guard_where_memory_rejects_the_scatter(self):
        """No guard for a scatter that the memory checks reject, so a call on
        the other side of the gates does not recompile the graph: a static
        output whose 2 copies never fit the cap (with a 1 MiB cap, 1024 rows
        of 129 fp32 columns), compiled where the size hints pass the gates or
        where they fail the contention ratio (4096 writes, 4 per row), and
        one whose memory budget fails at the size hints, which pass the
        gates."""
        torch.manual_seed(0)

        def scatter(cols):
            def f(idx, src):
                out = torch.zeros(1024, cols, dtype=src.dtype, device=src.device)
                return out.scatter_add_(0, idx, src)

            return f

        def inputs(n):
            return torch.randint(0, 1024, (n, 1)), torch.randn(n, 1)

        cases = (
            (129, 1 << 18, _buffer_cap(1), "memory_cap"),
            (129, 4096, _buffer_cap(1), "low_contention"),
            (
                64,
                1 << 18,
                config.patch(partitioned_scatter_non_model_floor_bytes=1 << 62),
                "memory_budget",
            ),
        )
        for cols, n, patch, reason in cases:
            with self.subTest(reason, writes=n), patch:
                f = scatter(cols)
                compiled, _, _ = self._compile_dynamic(f, inputs(n))
                self.assertEqual(self._applied(), 0)
                self.assertEqual(self._applied(f"skipped_{reason}"), 1)
                self.assertEqual(self._applied("guarded"), 0)
                self._run(f, compiled, [inputs(4096), inputs(1 << 18)])

    def test_guards_in_the_fx_graph_cache(self):
        """The FX graph cache keeps the guard of each graph and installs it
        again on a hit: after a reset, a call gets the graph of its side of
        the gates, and a call on the other side compiles the frame again, to
        the other graph. The buffer cap is part of the cache key."""
        torch.manual_seed(0)

        def run(f, compiled, args, graphs, hits):
            graphs_before = counters["stats"]["unique_graphs"]
            hits_before = counters["inductor"]["fxgraph_cache_hit"]
            with torch.no_grad():
                self._assert_matches_fp64(f, args, compiled(*args))
            self.assertEqual(counters["stats"]["unique_graphs"] - graphs_before, graphs)
            self.assertEqual(
                counters["inductor"]["fxgraph_cache_hit"] - hits_before, hits
            )

        def reset(f):
            counters.clear()
            torch._dynamo.reset()
            return torch.compile(f, fullgraph=True, dynamic=True)

        with (
            fresh_cache(),
            config.patch(
                fx_graph_cache=True,
                fx_graph_remote_cache=False,
                force_disable_caches=False,
            ),
            torch._functorch.config.patch(enable_autograd_cache=False),
        ):
            if config.force_disable_caches:
                self.skipTest("TORCHINDUCTOR_FORCE_DISABLE_CACHES disables the cache")
            f, inputs = self._dynamic_scatter()
            compiled = reset(f)
            run(f, compiled, inputs(1 << 17), graphs=1, hits=0)
            run(f, compiled, inputs(4096), graphs=1, hits=0)
            compiled = reset(f)
            run(f, compiled, inputs(1 << 17), graphs=1, hits=1)
            run(f, compiled, inputs(4096), graphs=1, hits=1)
            run(f, compiled, inputs(1 << 20), graphs=0, hits=0)

            # 4096 rows take 1 MiB per copy.
            f, inputs = self._dynamic_output_scatter()
            compiled = reset(f)
            run(f, compiled, inputs(4096, 1 << 20), graphs=1, hits=0)
            self.assertEqual(self._applied(), 1)
            with _buffer_cap(1):
                compiled = reset(f)
                run(f, compiled, inputs(4096, 1 << 20), graphs=1, hits=0)
                self.assertEqual(self._applied("skipped_memory_cap"), 1)

    def test_cache_key_holds_the_guard_blockers(self):
        """A hit on the FX graph cache or the AOTAutograd cache installs the
        guards of the cached graph again, so a graph cached with a guard
        serves no compile where the pass adds no guard: one with a strict
        declared range across the gates, which the guard would narrow, and
        one in a frame that may not compile again. Each compiles its own
        graph, with no guard, where the same compile again hits the cache."""
        torch.manual_seed(0)
        f, inputs = self._dynamic_scatter()

        def compile_and_run(**bounds):
            counters.clear()
            torch._dynamo.reset()
            args = inputs(1 << 17)
            for arg in args:
                torch._dynamo.mark_dynamic(arg, 0, **bounds)
            compiled = torch.compile(f, fullgraph=True)
            with torch.no_grad():
                self._assert_matches_fp64(f, args, compiled(*args))
            return compiled

        def hits():
            return (
                counters["inductor"]["fxgraph_cache_hit"]
                + counters["aot_autograd"]["autograd_cache_hit"]
            )

        with config.patch(
            fx_graph_cache=True, fx_graph_remote_cache=False, force_disable_caches=False
        ):
            if config.force_disable_caches:
                self.skipTest("TORCHINDUCTOR_FORCE_DISABLE_CACHES disables the cache")
            for autograd_cache, group, hit in (
                (False, "inductor", "fxgraph_cache_hit"),
                (True, "aot_autograd", "autograd_cache_hit"),
            ):
                with (
                    self.subTest(autograd_cache=autograd_cache),
                    fresh_cache(),
                    torch._functorch.config.patch(
                        enable_autograd_cache=autograd_cache,
                        enable_remote_autograd_cache=False,
                    ),
                ):
                    compile_and_run()
                    self.assertEqual(self._applied("guarded"), 1)
                    compile_and_run()
                    self.assertEqual(counters[group][hit], 1)

                    compiled = compile_and_run(min=2, max=1 << 20)
                    self.assertEqual(hits(), 0)
                    self.assertEqual(self._applied("unguarded_strict_range"), 1)
                    self._run(f, compiled, [inputs(n) for n in (64, 8191, 1 << 20)])

                    with torch._dynamo.config.patch(recompile_limit=1):
                        compile_and_run()
                    self.assertEqual(hits(), 0)
                    self.assertEqual(self._applied("unguarded_recompiles"), 1)
                    self.assertEqual(self._applied("guarded"), 0)

    @config.patch(fx_wrapper=True)
    def test_runtime_partitions_off_under_fx_wrapper(self):
        """The FX wrapper launches kernels through the Triton JIT, which turns
        a size of 1 into a constant that a run-time partition count in the
        kernel cannot take. The partition count stays fixed there, so an
        unbacked size of 1 runs. A dynamic output is not rewritten: its
        copies would have no bound once it outgrows its hint."""
        torch.manual_seed(0)
        f, inputs = self._dynamic_scatter()
        args = inputs(1 << 17)
        for arg in args:
            torch._dynamo.decorators.mark_unbacked(arg, 0)
        compiled = torch.compile(f, fullgraph=True)
        with config.patch(force_disable_caches=True), torch.no_grad():
            compiled(*args)
        self.assertEqual(self._applied(), 1)
        self.assertEqual(self._applied("runtime_partitions"), 0)
        with torch.compiler.set_stance("fail_on_recompile"), torch.no_grad():
            for n in (1, 2, 4096):
                args = inputs(n)
                self._assert_matches_fp64(f, args, compiled(*args))

        def g(rows, idx, src):
            out = torch.zeros(rows, dtype=src.dtype, device=src.device)
            return out.index_add_(0, idx, src)

        n = 1 << 17
        args = (64, torch.randint(0, 64, (n,)), _integer_values(n))
        actual = self._compile(g, *args, dynamic=True)
        self.assertEqual(self._applied(), 0)
        self.assertEqual(self._applied("skipped_dynamic_output"), 1)
        self._assert_exact(g, args, actual)

    def test_runtime_partitions_dynamic_destination(self):
        """A destination with n + 1 rows and a dynamic column count makes the
        guard and the partition count symbolic in both (the sign of each floor
        division of the count: test_runtime_partition_count). One graph serves
        the sizes that pass the gates, another the sizes that do not."""
        torch.manual_seed(0)

        def f(n, idx, src):
            out = torch.zeros(n + 1, src.shape[1], dtype=src.dtype, device=src.device)
            return out.index_put_((idx,), src, accumulate=True)

        def inputs(rows, n):
            return rows - 1, torch.randint(0, rows, (n,)), torch.randn(n, 64)

        compiled = torch.compile(f, dynamic=True, fullgraph=True)
        self._run(f, compiled, [inputs(50, 1 << 16)], graphs=1)
        self.assertEqual(self._applied("runtime_partitions"), 1)
        self._run(f, compiled, [inputs(50, 1 << 15), inputs(400, 1 << 16)])
        self._run(f, compiled, [inputs(50, 1 << 10)], graphs=1)
        self.assertEqual(self._applied("skipped_index_too_small"), 1)
        self._run(f, compiled, [inputs(4000, 1 << 16), inputs(400, 1 << 16)])

    def test_runtime_buffer_cap(self):
        """A dynamic output meets the cap on its actual size, with the largest
        power of 2 of copies that fits (test_runtime_partition_count): one
        graph serves the sizes where a 1 MiB cap holds 8, 16, 4 or 2 copies,
        and Dynamo compiles the plain scatter for the sizes where 2 do not
        fit. The scatter into those copies leaves the bounds check to
        _runtime_index, and the partition sum reads the copies past their
        count as zeros, in one pointwise kernel."""
        torch.manual_seed(0)

        def f(n, idx, src):
            out = torch.zeros(n + 1, 64, dtype=src.dtype, device=src.device)
            return out.index_put_((idx,), src, accumulate=True)

        nodes = []

        def capture(graph):
            nodes.extend(map(_as_left_by_the_pass, graph.nodes))

        n = 1 << 20
        src = _integer_values(n, 64)

        def inputs(rows):
            return rows - 1, torch.randint(0, rows, (n,)), src

        compiled = torch.compile(f, dynamic=True, fullgraph=True)
        with _buffer_cap(1), config.patch(post_grad_custom_post_pass=capture):
            self._run(f, compiled, [inputs(512)], graphs=1, exact=True)
            self.assertEqual(self._applied("runtime_partitions"), 1)
            targets = [node.target for node in nodes]
            self.assertIn(aten._unsafe_index_put.default, targets)
            self.assertIn(aten.constant_pad_nd.default, targets)
            self.assertEqual(targets.count(aten.select.int), 16)
            self.assertNotIn(aten.sum.dim_IntList, targets)
            self._run(f, compiled, [inputs(r) for r in (64, 1000, 2048)], exact=True)
            self._run(f, compiled, [inputs(8192)], graphs=1, exact=True)
            self.assertEqual(self._applied(), 1)
            self.assertEqual(self._applied("skipped_memory_cap"), 1)
            calls = [inputs(r) for r in (512, 4096, 2048)]
            self._run(f, compiled, calls, exact=True)

        # Compiled first where 2 copies do not fit, the graph keeps the plain
        # scatter until a call fits them.
        counters.clear()
        torch._dynamo.reset()
        compiled = torch.compile(f, dynamic=True, fullgraph=True)
        with _buffer_cap(1):
            self._run(f, compiled, [inputs(8192)], graphs=1, exact=True)
            self.assertEqual(self._applied(), 0)
            self.assertEqual(self._applied("skipped_memory_cap"), 1)
            self._run(f, compiled, [inputs(512)], graphs=1, exact=True)
            self.assertEqual(self._applied(), 1)

    def test_runtime_partition_count(self):
        """The partition count of a dynamic output. In a guarded graph every
        call passes the gates, and the count is the largest power of 2 of
        copies that fit the cap, 512 MiB, from min_partitions up: the guard
        keeps the calls where fewer fit out of the graph. Otherwise it is
        num_partitions while the sizes pass the gates, 1 below them, and no
        more than the copies that fit, or 1 when 2 copies do not fit. force
        skips the gates, not the cap. A num_partitions that is not a power of
        2 caps the count at the power of 2 below it. Inductor bounds each
        count by num_partitions, which keeps a 32-bit indexing guard on the
        expanded buffer off a declared range. The wrapper computes a floor
        division only when Inductor can prove its sign, and (n + 1) * 64 has
        none for an integer input n."""
        shape_env = ShapeEnv()
        symbols = {}

        def size(name, hint, positive=True):
            symbols[name] = shape_env.create_symbol(
                hint,
                ConstantSource(name),
                dynamic_dim=DimDynamic.DYNAMIC,
                positive=positive,
            )
            return shape_env.create_symintnode(symbols[name], hint=hint)

        writes = size("writes", 1 << 20)
        n = size("n", 511, positive=None)

        def count(guarded, num_partitions=16):
            candidate = types.SimpleNamespace(
                num_partitions=num_partitions,
                acc_dtype=torch.float32,
                guarded=guarded,
            )
            return _runtime_partitions(
                candidate, writes, slots=n + 1, output_numel=(n + 1) * 64
            ).node.expr

        def value(expr, rows, num_writes):
            values = {symbols["n"]: rows - 1, symbols["writes"]: num_writes}
            return int(expr.xreplace(values))

        # (1 MiB cap or the real one, num_partitions, rows, writes, partitions
        # with the gates, with force, and in a guarded graph)
        cases = (
            (True, 16, 64, 1 << 20, 16, 16, 16),
            (True, 16, 1000, 1 << 20, 4, 4, 4),
            (True, 16, 2048, 1 << 20, 2, 2, 2),
            (True, 16, 8192, 1 << 20, 1, 1, 2),
            (True, 16, 64, 4096, 1, 16, 16),
            (True, 24, 64, 1 << 20, 16, 16, 16),
            (True, 24, 1000, 1 << 20, 4, 4, 4),
            # 64 fp32 columns: 2^17 rows take 32 MiB per copy.
            (False, 16, 1 << 17, 1 << 28, 16, 16, 16),
            (False, 16, (1 << 17) + 1, 1 << 28, 8, 8, 8),
            (False, 16, 1 << 20, 1 << 28, 2, 2, 2),
            (False, 16, (1 << 20) + 1, 1 << 28, 1, 1, 2),
        )
        for guarded in (False, True):
            for force in (False, True):
                for small_cap, num_partitions, rows, num_writes, *partitions in cases:
                    with (
                        self.subTest(
                            guarded=guarded,
                            force=force,
                            small_cap=small_cap,
                            P=num_partitions,
                            rows=rows,
                        ),
                        _buffer_cap(1 if small_cap else 512),
                        config.patch(partitioned_scatter_force=force),
                    ):
                        expr = count(guarded, num_partitions)
                        for floor_division in sympy.expand(expr).atoms(FloorDiv):
                            bounds = shape_env.bound_sympy(floor_division)
                            self.assertGreaterEqual(bounds.lower, 0, floor_division)
                        bounds = shape_env.bound_sympy(expr)
                        self.assertLessEqual(bounds.upper, num_partitions)
                        self.assertGreaterEqual(bounds.lower, 2 if guarded else 1)
                        expected = partitions[2 if guarded else int(force)]
                        self.assertEqual(value(expr, rows, num_writes), expected)

        with _buffer_cap(1), config.patch(partitioned_scatter_min_partitions=4):
            expr = count(guarded=True)
            for rows, partitions in ((64, 16), (1000, 4), (2048, 4)):
                self.assertEqual(value(expr, rows, 1 << 20), partitions)

    def test_dynamic_output_keeps_max_partitions(self):
        """A dynamic output takes max_partitions, also where its copies at the
        hint are small enough for 64: its size at the hint does not bound its
        size when it runs. Up to 32 copies sum with masked loads, which also
        serve the calls with fewer copies (a 4 MiB cap holds 2 copies of the
        second size, 8 of the third), where a reduction tuned for more copies
        would run slowly."""
        torch.manual_seed(0)

        def f(rows, idx, src):
            out = torch.zeros(rows, 32, dtype=src.dtype, device=src.device)
            return out.index_put_((idx,), src, accumulate=True)

        def inputs(rows, n):
            return rows, torch.randint(0, rows, (n,)), torch.randn(n, 32)

        nodes = []

        def capture(graph):
            nodes.extend(map(_as_left_by_the_pass, graph.nodes))

        compiled = torch.compile(f, dynamic=True, fullgraph=True)
        with _buffer_cap(4), config.patch(post_grad_custom_post_pass=capture):
            self._run(f, compiled, [inputs(64, 1 << 18)], graphs=1)
            calls = [inputs(16384, 1 << 21), inputs(4096, 1 << 19)]
            self._run(f, compiled, calls)
        self.assertEqual(self._applied("runtime_partitions"), 1)
        targets = [node.target for node in nodes]
        self.assertIn(aten._unsafe_index_put.default, targets)
        self.assertEqual(targets.count(aten.select.int), 16)
        self.assertNotIn(aten.sum.dim_IntList, targets)

    @config.patch(partitioned_scatter_force=True)
    def test_force_keeps_the_runtime_buffer_cap(self):
        """force skips the gates, so a dynamic output with few writes is
        rewritten too, but its copies still meet the cap at run time."""
        torch.manual_seed(0)

        def f(n, idx, src):
            out = torch.zeros(n + 1, 64, dtype=src.dtype, device=src.device)
            return out.index_put_((idx,), src, accumulate=True)

        nodes = []

        def capture(graph):
            nodes.extend(map(_as_left_by_the_pass, graph.nodes))

        compiled = torch.compile(f, dynamic=True, fullgraph=True)
        with config.patch(post_grad_custom_post_pass=capture), torch.no_grad():
            for i, rows in enumerate((512, 64, 1 << 16)):
                idx = torch.randint(0, rows, (1 << 10,))
                src = torch.randn(1 << 10, 64)
                stance = "fail_on_recompile" if i else "default"
                with torch.compiler.set_stance(stance):
                    actual = compiled(rows - 1, idx, src)
                expected = f(rows - 1, idx, src.double())
                self.assertEqual(actual.double(), expected, atol=1e-3, rtol=1e-5)
        self.assertEqual(self._applied("runtime_partitions"), 1)
        self.assertIn(aten._unsafe_index_put.default, [node.target for node in nodes])

    def test_runtime_partitions_scatter_add(self):
        """scatter_add also caps its partitions by its traffic, index elements
        over output elements: a one-column index into a [64, 64] output takes
        2 partitions at 8192 writes, the gate, and doubles them up to 16 at
        65536, in one graph. A source larger than the index is read at the
        positions of the index."""
        torch.manual_seed(0)

        def f(idx, src):
            out = torch.zeros(64, 64, dtype=src.dtype, device=src.device)
            return out.scatter_add_(0, idx, src)

        def inputs(n, extra):
            return torch.randint(0, 64, (n, 1)), torch.randn(n + extra, 1)

        for extra in (0, 3):
            with self.subTest(extra=extra):
                compiled, _, _ = self._compile_dynamic(f, inputs(1 << 16, extra))
                self.assertEqual(self._applied("guarded"), 1)
                self.assertEqual(self._applied("runtime_partitions"), 1)
                sizes = (8192, 16384, 40000, 1 << 16, 1 << 17)
                self._run(f, compiled, [inputs(n, extra) for n in sizes])
                self._run(f, compiled, [inputs(100, extra)], graphs=1)

    def test_runtime_partitions_memory_planning(self):
        """Run-time partitions are only sizes, so memory_planning keeps them."""
        torch.manual_seed(0)

        def f(base, idx, src, w):
            out = torch.zeros_like(base)
            out.index_put_((idx,), src, accumulate=True)
            return out, out.sin() @ w

        def inputs(rows, n):
            idx = torch.randint(0, rows, (n,))
            return torch.empty(rows, 64), idx, torch.randn(n, 64)

        w = torch.randn(64, 64)
        with config.patch(memory_planning=True):
            compiled, _, _ = self._compile_dynamic(
                f, (*inputs(64, 1 << 16), w), dynamic={0: 0, 1: 0, 2: 0}
            )
            self.assertEqual(self._applied("runtime_partitions"), 1)
            for rows, n in ((64, 1 << 14), (128, 1 << 16), (64, 1 << 16)):
                base, idx, src = inputs(rows, n)
                with torch.compiler.set_stance("fail_on_recompile"), torch.no_grad():
                    out, product = compiled(base, idx, src, w)
                    expected = f(base.double(), idx, src.double(), w.double())
                self.assertEqual(out.double(), expected[0], atol=1e-3, rtol=1e-5)
                self.assertEqual(product.double(), expected[1], atol=1e-2, rtol=1e-3)

    @config.patch(cpp_wrapper=True)
    def test_runtime_partitions_cpp_wrapper(self):
        torch.manual_seed(0)

        def f(base, idx, src):
            out = torch.zeros_like(base)
            return out.index_put_((idx,), src, accumulate=True)

        def inputs(rows, n):
            idx = torch.randint(0, rows, (n,))
            return torch.empty(rows, 32), idx, torch.randn(n, 32)

        compiled, _, _ = self._compile_dynamic(f, inputs(64, 1 << 17))
        self.assertEqual(self._applied("runtime_partitions"), 1)
        self._run(f, compiled, [inputs(rows, 1 << 17) for rows in (64, 512, 1024)])
        self._run(f, compiled, [inputs(4096, 1 << 17)], graphs=1)

    def test_unbacked_sizes(self):
        """The wrapper computes no floor division of an unbacked size, so no
        partition count depends on one: a static output keeps P for every
        number of unbacked writes, and a dynamic output with an unbacked size
        is not rewritten. Its plain scatter adds up to 131072 writes into one
        row, so the values are integers, whose sums are exact in any order."""
        torch.manual_seed(0)
        n = 1 << 17

        def static_output(idx, src):
            out = torch.zeros(64, 32, dtype=src.dtype, device=src.device)
            return out.index_put_((idx,), src, accumulate=True)

        def dynamic_output(base, idx, src):
            out = torch.zeros_like(base)
            return out.index_put_((idx,), src, accumulate=True)

        def inputs(f, rows, num_writes):
            args = (
                torch.randint(0, rows, (num_writes,)),
                _integer_values(num_writes, 32),
            )
            if f is dynamic_output:
                args = (torch.empty(rows, 32), *args)
            return args

        # (function, unbacked rows, unbacked writes, rewritten, (rows, writes)
        # at compile time and then at run time)
        cases = (
            (static_output, False, True, True, ((64, n), (64, 0), (64, 1 << 20))),
            (dynamic_output, True, False, False, ((512, n), (1, n), (8192, n))),
            (dynamic_output, False, True, False, ((64, n), (2, 0), (8192, 1 << 20))),
        )
        for f, unbacked_rows, unbacked_writes, rewritten, sizes in cases:
            with self.subTest(
                f.__name__, unbacked_rows=unbacked_rows, unbacked_writes=unbacked_writes
            ):
                counters.clear()
                torch._dynamo.reset()
                (rows, num_writes), *run_sizes = sizes
                args = inputs(f, rows, num_writes)
                if f is dynamic_output:
                    if unbacked_rows:
                        torch._dynamo.decorators.mark_unbacked(
                            args[0], 0, hint_override=rows
                        )
                    else:
                        torch._dynamo.mark_dynamic(args[0], 0)
                if unbacked_writes:
                    for arg in args[-2:]:
                        torch._dynamo.decorators.mark_unbacked(
                            arg, 0, hint_override=num_writes
                        )
                compiled = torch.compile(f, fullgraph=True)
                with config.patch(force_disable_caches=True), torch.no_grad():
                    self._assert_exact(f, args, compiled(*args))
                self.assertEqual(self._applied(), int(rewritten))
                self.assertEqual(self._applied("runtime_partitions"), 0)
                self.assertEqual(
                    self._applied("skipped_dynamic_output"), int(not rewritten)
                )
                with torch.compiler.set_stance("fail_on_recompile"), torch.no_grad():
                    for rows, num_writes in run_sizes:
                        args = inputs(f, rows, num_writes)
                        self._assert_exact(f, args, compiled(*args))

    def test_partitions_not_a_power_of_2(self):
        """A max_partitions that is not a power of 2: a static output takes
        that many copies, of which the partition ids, op_id & (P - 1), use
        some. A dynamic output takes at most the power of 2 below it, so the
        partition sum adds every copy it fills."""
        torch.manual_seed(0)
        n = 1 << 20

        def f(rows, idx, src):
            out = torch.zeros(rows, 64, dtype=src.dtype, device=src.device)
            return out.index_put_((idx,), src, accumulate=True)

        for max_partitions in (24, 12):
            for dynamic in (False, True):
                with (
                    self.subTest(max_partitions=max_partitions, dynamic=dynamic),
                    config.patch(
                        partitioned_scatter_max_partitions=max_partitions,
                        force_disable_caches=True,
                    ),
                ):
                    counters.clear()
                    torch._dynamo.reset()
                    compiled = torch.compile(f, fullgraph=True, dynamic=dynamic)
                    for i, rows in enumerate((2048, 512, 8192) if dynamic else (2048,)):
                        args = (rows, torch.randint(0, rows, (n,)), torch.randn(n, 64))
                        stance = "fail_on_recompile" if i else "default"
                        with torch.compiler.set_stance(stance), torch.no_grad():
                            self._assert_matches_fp64(f, args, compiled(*args))
                    self.assertEqual(self._applied(), 1)
                    self.assertEqual(self._applied("runtime_partitions"), int(dynamic))

    def test_multi_index(self):
        """index_put with several index tensors, in each indexing layout."""
        torch.manual_seed(0)
        n = 1 << 18
        i8, j8 = torch.randint(0, 8, (n,)), torch.randint(0, 8, (n,))

        def index_put(indices):
            def f(out, src, *index_tensors):
                it = iter(index_tensors)
                full = [None if i is None else next(it) for i in indices]
                return aten.index_put(out, full, src, True)

            return f

        # (output shape, indices, values shape), each with >= 128 writes per slot
        cases = {
            "adjacent": ((8, 8), [i8, j8], (n,)),
            "leading slice": ((4, 8, 8), [None, i8, j8], (4, n)),
            "non-adjacent": ((8, 4, 8), [i8, None, j8], (n, 4)),
            "broadcast": ((16, 64), [i8[:4096, None], j8[None, :64]], (4096, 64)),
            "negative int32": ((8, 8), [(i8 - 8).int(), j8 - 4], (n,)),
            "trailing values": (
                (8, 8, 32),
                [i8[: n // 16], j8[: n // 16]],
                (n // 16, 32),
            ),
        }
        for name, (out_shape, index_list, src_shape) in cases.items():
            with self.subTest(name):
                tensors = [i for i in index_list if i is not None]
                f = index_put([None if i is None else 0 for i in index_list])
                args = (torch.zeros(out_shape), torch.randn(src_shape), *tensors)
                actual = self._compile(f, *args)
                self.assertEqual(self._applied("applied_multi_index"), 1)
                self._assert_matches_fp64(f, args, actual)

    def test_multi_index_masked(self):
        """The masked accumulate clamps the indices of masked-off writes."""
        torch.manual_seed(0)
        n = 1 << 18
        mask = torch.rand(n) > 0.3
        idx = torch.where(mask, torch.randint(0, 8, (n,)), 1000)
        jdx = torch.randint(0, 8, (n,))

        def f(out, mask, idx, jdx, src):
            return aten._unsafe_masked_index_put_accumulate(out, mask, [idx, jdx], src)

        args = (torch.zeros(8, 8), mask, idx, jdx, torch.randn(n))
        actual = self._compile(f, *args)
        self.assertEqual(self._applied("applied_multi_index"), 1)
        self._assert_matches_fp64(f, args, actual)

    def test_multi_index_masked_dynamic(self):
        """A masked accumulate with a leading slice and a dynamic number of
        writes, whose masked-off writes carry an out-of-range index: guarded,
        and with the partition count of each call where a declared range
        across the gates keeps the guard off."""
        torch.manual_seed(0)

        def f(out, ij, src):
            mask = ij[0] < 8
            indices = [None, ij[0], ij[1] % 8]
            return aten._unsafe_masked_index_put_accumulate(out, mask, indices, src)

        def inputs(n):
            return torch.zeros(4, 8, 8), torch.randint(0, 10, (2, n)), torch.randn(4, n)

        compiled, _, _ = self._compile_dynamic(f, inputs(1 << 16), dynamic={1: 1, 2: 1})
        self.assertEqual(self._applied("applied_multi_index"), 1)
        self.assertEqual(self._applied("guarded"), 1)
        self._run(f, compiled, [inputs(n) for n in (8192, 1 << 17)])
        self._run(f, compiled, [inputs(100)], graphs=1)

        args = inputs(1 << 16)
        for arg in args[1:]:
            torch._dynamo.mark_dynamic(arg, 1, min=2, max=1 << 20)
        compiled, _, _ = self._compile_dynamic(f, args, dynamic={})
        self.assertEqual(self._applied("unguarded_strict_range"), 1)
        self.assertEqual(self._applied("runtime_partitions"), 1)
        self._run(f, compiled, [inputs(n) for n in (100, 8192, 1 << 16)])

    def test_multi_index_low_precision_and_dynamic(self):
        torch.manual_seed(0)

        # Both indices come from one tensor, so their sizes are one symbol.
        def f(out, ij, src):
            return out.index_put((ij[0], ij[1]), src, accumulate=True)

        # 256 slots: partitioned from 32768 writes on.
        def inputs(n, dtype=torch.float32):
            return (
                torch.zeros(16, 16, dtype=dtype),
                torch.randint(0, 16, (2, n)),
                torch.randn(n, dtype=dtype),
            )

        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                args = inputs(1 << 18, dtype)
                actual = self._compile(f, *args)
                self.assertEqual(self._applied("applied_multi_index"), 1)
                self._assert_matches_fp64(f, args, actual, 1e-2)

        compiled, _, _ = self._compile_dynamic(f, inputs(1 << 20), dynamic={1: 1, 2: 0})
        self.assertEqual(self._applied("guarded"), 1)
        self._run(f, compiled, [inputs(n) for n in (32768, 1 << 20)])
        self._run(f, compiled, [inputs(4096)], graphs=1)

    def _index_put_graph(self, out, indices, values):
        """An index_put node over placeholders holding the given meta values."""
        graph = torch.fx.Graph()
        out_node = graph.placeholder("out")
        out_node.meta["val"] = out
        index_nodes = []
        for i, index in enumerate(indices):
            if index is None:
                index_nodes.append(None)
                continue
            node = graph.placeholder(f"index{i}")
            node.meta["val"] = index
            index_nodes.append(node)
        values_node = graph.placeholder("values")
        values_node.meta["val"] = values
        return graph.call_function(
            aten.index_put.default, (out_node, index_nodes, values_node, True)
        )

    def _skip_reasons(self, node):
        ctx = ScatterPassContext()
        candidate = _evaluate_candidate(node, False, ctx)
        return candidate, dict(ctx.skip_reasons)

    def test_multi_index_skips(self):
        """Mask indices, and index shapes that only broadcast under a guard,
        are skipped with their reason."""
        n = 1 << 18
        out = torch.empty(8, 8, device="meta")
        values = torch.empty(n, device="meta")
        index = torch.empty(n, dtype=torch.int64, device="meta")
        for dtype, reason in ((torch.uint8, "index_dtype"), (torch.bool, "bool_dtype")):
            mask = torch.empty(n, dtype=dtype, device="meta")
            node = self._index_put_graph(out, [mask, index], values)
            self.assertEqual(self._skip_reasons(node), (None, {reason: 1}))

        # Two index tensors with unrelated dynamic sizes.
        fake_mode = FakeTensorMode(shape_env=ShapeEnv())
        context = StatelessSymbolicContext(dynamic_sizes=[DimDynamic.DYNAMIC])
        index_a, index_b = (
            fake_mode.from_tensor(
                torch.empty(n, dtype=torch.int64, device="meta"),
                symbolic_context=context,
            )
            for _ in range(2)
        )
        node = self._index_put_graph(out, [index_a, index_b], values)
        self.assertEqual(self._skip_reasons(node), (None, {"index_broadcast": 1}))

    def test_only_cuda_devices_by_default(self):
        """partitioned_scatter_enabled=None rewrites CUDA scatters only, and
        does not even count those of other devices."""
        n = 1 << 18
        index = torch.empty(n, dtype=torch.int64, device="meta")
        node = self._index_put_graph(
            torch.empty(64, device="meta"), [index], torch.empty(n, device="meta")
        )
        for enabled, candidates in ((None, 0), (True, 1)):
            with config.patch(partitioned_scatter_enabled=enabled):
                ctx = ScatterPassContext()
                _scan_candidates(node.graph, ctx)
            self.assertEqual(ctx.n_candidates, candidates)
            self.assertEqual(len(ctx.candidates), candidates)
            self.assertEqual(dict(ctx.skip_reasons), {})

    @unittest.skipUnless(GPU_TYPE == "cuda", "checks CUDA compute capabilities")
    def test_default_needs_compute_capability_10(self):
        """partitioned_scatter_enabled=None rewrites the scatters of NVIDIA
        devices of compute capability 10.0 or later, where the CUDA tuning
        has its measurements. True rewrites those of the others too. ROCm
        reports the gfx version as the capability, (11, 0) on RDNA3, so None
        rewrites no scatter there. The capability is that of the device of
        the scatter, not of the current device."""
        n = 1 << 18
        with FakeTensorMode():
            node = self._index_put_graph(
                torch.empty(64, device=GPU_TYPE),
                [torch.empty(n, dtype=torch.int64, device=GPU_TYPE)],
                torch.empty(n, device=GPU_TYPE),
            )
        device = node.args[0].meta["val"].device
        for enabled, hip, capability, candidates in (
            (None, None, (9, 0), 0),
            (None, None, (10, 0), 1),
            (None, None, (12, 1), 1),
            (None, "7.0", (11, 0), 0),
            (True, None, (8, 0), 1),
        ):
            with (
                self.subTest(enabled=enabled, hip=hip, capability=capability),
                config.patch(partitioned_scatter_enabled=enabled),
                mock.patch.object(torch.version, "hip", hip),
                mock.patch.object(
                    torch.cuda,
                    "get_device_capability",
                    side_effect={device: capability}.__getitem__,
                ),
            ):
                ctx = ScatterPassContext()
                _scan_candidates(node.graph, ctx)
                self.assertEqual(ctx.n_candidates, candidates)
                self.assertEqual(len(ctx.candidates), candidates)

    def test_false_values_turn_the_pass_off(self):
        """Any false value but None turns the pass off, as False does."""
        torch.manual_seed(0)
        idx = torch.randint(0, 64, (1 << 17,))
        src = torch.randn(1 << 17, 32)

        def f(idx, src):
            out = torch.zeros(64, 32, dtype=src.dtype, device=src.device)
            return out.index_put_((idx,), src, accumulate=True)

        for enabled, applied in ((0, 0), ("", 0), (False, 0), (1, 1), (True, 1)):
            with (
                self.subTest(enabled=enabled),
                config.patch(
                    partitioned_scatter_enabled=enabled, force_disable_caches=True
                ),
            ):
                self._compile(f, idx, src)
                self.assertEqual(self._applied(), applied)

    @unittest.skipUnless(GPU_TYPE == "cuda", "rewrites CUDA devices only")
    @config.patch(partitioned_scatter_enabled=None, force_disable_caches=True)
    def test_cuda_scatters_rewritten_by_default(self):
        """A compile with partitioned_scatter_enabled=None rewrites the
        scatter where the pass sees an NVIDIA device of compute capability
        10.0 or later, and keeps it elsewhere. Only the checks of the pass
        see the mocked capability, so the kernels compile for the real
        device. The caches are off, so no cache key reads the mock."""
        torch.manual_seed(0)
        idx = torch.randint(0, 64, (1 << 17,))
        src = _integer_values(1 << 17, 128)

        def f(idx, src):
            out = torch.zeros(64, 128, dtype=src.dtype, device=src.device)
            return out.index_put_((idx,), src, accumulate=True)

        for tuned in (True, False):
            with (
                self.subTest(tuned=tuned),
                mock.patch.object(
                    reduced_atomic_contention, "_sm100_or_later", return_value=tuned
                ),
            ):
                actual = self._compile(f, idx, src)
                self.assertEqual(self._applied(), int(tuned))
                self._assert_exact(f, (idx, src), actual)

    def test_budget_charged_for_the_partitions_at_the_hint(self):
        """A dynamic output keeps num_partitions for the sizes where the cap
        allows them, but at its hint the cap binds: with a 1 MiB cap, 8 copies
        of [512, 64] fp32 fit, not 16. The memory budget is charged for the
        partitions at the hint."""
        n = 1 << 17
        fake_mode = FakeTensorMode(shape_env=ShapeEnv())
        out = fake_mode.from_tensor(
            torch.empty(512, 64, device="meta"),
            symbolic_context=StatelessSymbolicContext(
                dynamic_sizes=[DimDynamic.DYNAMIC, DimDynamic.STATIC]
            ),
        )
        node = self._index_put_graph(
            out,
            [torch.empty(n, dtype=torch.int64, device="meta")],
            torch.empty(n, 64, device="meta"),
        )
        ctx = ScatterPassContext()
        candidate = _evaluate_candidate(node, False, ctx)
        self.assertIsNotNone(candidate)
        ctx.candidates[node] = candidate
        ctx.memory = ScatterMemoryState(
            peak_mem_by_node=[0],
            node_to_idx={node: 0},
            allowed_peak_bytes=1 << 40,
            total_gpu_bytes=1 << 40,
            non_model_floor_bytes=0,
        )
        match = mock.Mock(output_node=mock.Mock(return_value=node))
        with _buffer_cap(1):
            self.assertTrue(_validate_memory(match, ctx, force=False))
        _commit(ctx, candidate)
        self.assertEqual(candidate.num_partitions, 16)
        self.assertEqual(ctx.memory.committed_overhead_bytes, 7 * 512 * 64 * 4)

    def test_merged_index_dtype(self):
        """The merged index is int32 only while every offset into the expanded
        buffer fits it, not just every index into scatter_dim: the kernel
        multiplies the index by the stride of scatter_dim. A static output
        gets the int32 index. So does a dynamic output, as the guard that 2
        copies fit the 512 MiB cap bounds its size, but not with a cap whose
        copies hold 2**31 elements."""
        candidate = mock.Mock(num_partitions=16)
        for shape, dtype in (
            ((1 << 20, 127), torch.int32),
            ((1 << 20, 128), torch.int64),
        ):
            with self.subTest(shape):
                out = torch.empty(shape, device="meta")
                self.assertEqual(_merged_index_dtype(candidate, out), dtype)

        torch.manual_seed(0)

        def f(rows, idx, src):
            out = torch.zeros(rows, 32, dtype=src.dtype, device=src.device)
            return out.index_put_((idx,), src, accumulate=True)

        idx = torch.randint(0, 64, (1 << 17,))
        src = torch.randn(1 << 17, 32)
        scatters = (aten.index_put.default, aten._unsafe_index_put.default)
        for dynamic, cap, dtype in (
            (False, 512, torch.int32),
            (True, 512, torch.int32),
            (True, 1 << 16, torch.int64),
        ):
            with self.subTest(dynamic=dynamic, cap=cap), _buffer_cap(cap):
                nodes = self._post_grad_nodes(f, 64, idx, src, dynamic=dynamic)
                (scatter,) = [node for node in nodes if node.target in scatters]
                self.assertEqual(scatter.args[1][0].meta["val"].dtype, dtype)
                actual = self._compile(f, 64, idx, src, dynamic=dynamic)
                self._assert_matches_fp64(f, (64, idx, src), actual)

    def test_partition_index_bounds(self):
        """The merged index of a static P: an index in range of the op goes to
        its row in the copy of its partition, one out of range past the
        expanded buffer, where the bounds check of the scatter fails, also
        when the cast to int32 would truncate it into range. The masked
        accumulate clamps it."""
        rows, partitions = 64, 4
        merged_size = partitions * rows
        values = [-rows - 1, -rows, -1, 0, rows - 1, rows, 69, (1 << 32) + 5]
        for index_dtype in (torch.int32, torch.int64):
            index = torch.tensor(
                [v for v in values if index_dtype == torch.int64 or v < 1 << 31],
                dtype=index_dtype,
                device="cpu",
            )
            partition_ids = torch.arange(len(index), dtype=torch.int32, device="cpu")
            partition_ids %= partitions
            offsets = [rows * p for p in partition_ids.tolist()]
            for mode, low, high in (("wrap", -rows, rows), ("nowrap", 0, rows)):
                with self.subTest(index_dtype=index_dtype, mode=mode):
                    actual = _partition_index(
                        index, partition_ids, rows, merged_size, mode, torch.int32
                    )
                    self.assertEqual(actual.dtype, torch.int32)
                    expected = [
                        value + offset if low <= value < high else merged_size
                        for value, offset in zip(index.tolist(), offsets)
                    ]
                    self.assertEqual(actual.tolist(), expected)
            with self.subTest(index_dtype=index_dtype, mode="clamp"):
                actual = _partition_index(
                    index, partition_ids, rows, merged_size, "clamp", torch.int32
                )
                expected = [
                    min(max(value, -rows), rows - 1) + offset
                    for value, offset in zip(index.tolist(), offsets)
                ]
                self.assertEqual(actual.tolist(), expected)

    def test_runtime_index_bounds(self):
        """The index of a run-time P: an index in range of the op is wrapped
        as the op wraps it, then offset into the copy of its partition. One
        out of range fails the bounds check of the output rows that it indexes
        (on CPU, an error; on a GPU, a device-side assert). The masked
        accumulate clamps it."""
        rows = 64
        values = [-rows - 1, -rows, -1, 0, rows - 1, rows, 69, (1 << 32) + 5]
        offsets = torch.tensor([2 * rows, rows], dtype=torch.int32, device="cpu")
        modes = (("wrap", -rows, rows), ("nowrap", 0, rows), ("clamp", None, None))
        for index_dtype in (torch.int32, torch.int64):
            for value in values:
                if index_dtype == torch.int32 and value >= 1 << 31:
                    continue
                index = torch.tensor([value, 3], dtype=index_dtype, device="cpu")
                wrapped = min(max(value, -rows), rows - 1) % rows
                for mode, low, high in modes:
                    with self.subTest(index_dtype=index_dtype, value=value, mode=mode):
                        if mode != "clamp" and not low <= value < high:
                            # The index goes to rows, past the end.
                            with self.assertRaisesRegex(
                                (IndexError, RuntimeError),
                                f"index {rows} is out of bounds for dimension 0 "
                                f"with size {rows}",
                            ):
                                _runtime_index(index, rows, mode, torch.int32, offsets)
                            continue
                        actual = _runtime_index(index, rows, mode, torch.int32, offsets)
                        self.assertEqual(actual.dtype, torch.int32)
                        self.assertEqual(
                            actual.tolist(), [wrapped + 2 * rows, 3 + rows]
                        )

        # scatter_add: an index shaped like its source, checked along dim.
        for dim in (0, 1):
            offsets = torch.tensor([2 * rows, rows], dtype=torch.int32, device="cpu")
            offsets = offsets.view([2, 1] if dim == 0 else [1, 2])
            for value in (-1, 0, rows - 1, rows):
                index = torch.tensor([[value, 3], [1, 2]], device="cpu")
                with self.subTest(dim=dim, value=value):
                    if not 0 <= value < rows:
                        with self.assertRaisesRegex(
                            RuntimeError,
                            f"index {rows} is out of bounds for dimension {dim} "
                            f"with size {rows}",
                        ):
                            _runtime_index(
                                index, rows, "nowrap", torch.int32, offsets, dim
                            )
                        continue
                    actual = _runtime_index(
                        index, rows, "nowrap", torch.int32, offsets, dim
                    )
                    self.assertEqual(actual.tolist(), (index + offsets).tolist())

    def test_range_check_follows_the_op(self):
        """index_put and a multi-index index_put wrap a negative index, so
        their range starts at -dim_size; an aten.index_add, left to its eager
        kernel, and scatter_add reject it, so their range starts at 0. A
        static output with a dynamic number of writes keeps the check, with
        the guard and with a partition count per call."""
        torch.manual_seed(0)
        n = 1 << 17

        def index_put(idx, src):
            out = torch.zeros(64, 32, dtype=src.dtype, device=src.device)
            return out.index_put_((idx,), src, accumulate=True)

        def multi_index(idx, src):
            out = torch.zeros(64, 8, dtype=src.dtype, device=src.device)
            return out.index_put_((idx, idx % 8), src, accumulate=True)

        def index_add(idx, src):
            out = torch.zeros(64, dtype=src.dtype, device=src.device)
            return out.index_add_(0, idx, src)

        def scatter_add(idx, src):
            out = torch.zeros(64, 8, dtype=src.dtype, device=src.device)
            return out.scatter_add_(0, idx[:, None].expand(-1, 8), src)

        idx = torch.randint(0, 64, (n,))
        cases = (
            (index_put, torch.randn(n, 32), -64, None),
            (index_put, torch.randn(n, 32), -64, True),
            (multi_index, torch.randn(n), -64, None),
            (index_add, torch.randn(n), 0, None),
            (scatter_add, torch.randn(n, 8), 0, True),
        )
        decompositions = fast_random_decomps()
        for f, src, lower, dynamic in cases:
            for unguarded in (False, True) if dynamic else (False,):
                with (
                    self.subTest(f.__name__, dynamic=dynamic, unguarded=unguarded),
                    mock.patch.dict(decompositions),
                    _unguarded(unguarded),
                ):
                    # As where atomic add of the output dtype is not native.
                    decompositions.pop(aten.index_add.default, None)
                    nodes = self._post_grad_nodes(f, idx, src, dynamic=dynamic)
                    self.assertEqual(self._applied(), 1)
                    runtime = self._applied("runtime_partitions")
                    self.assertEqual(runtime, int(unguarded))
                    lowers = [
                        node.args[1] for node in nodes if node.target is aten.ge.Scalar
                    ]
                    self.assertEqual(lowers, [lower])

    @skipIfRocm
    @unittest.skipUnless(GPU_TYPE == "cuda", "checks a CUDA device-side assert")
    def test_out_of_range_index_raises(self):
        """An out-of-range index fails the bounds check of the rewritten
        scatter, as it does without the rewrite, instead of landing in the
        copy of another partition: index_put and scatter_add with a static P,
        and index_put into copies of a dynamic output, whose scatter checks
        the index against the output. test_partition_index_bounds,
        test_runtime_index_bounds and test_range_check_follows_the_op cover
        the other paths without a GPU. A device-side assert leaves the CUDA
        context unusable, so each case runs in a child process of its own,
        one at a time: device-side asserts in several processes at once can
        hang the GPU."""
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(sys.path),
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
            "TORCHINDUCTOR_FORCE_DISABLE_CACHES": "1",
        }
        for case, runtime in (
            ("index_put", 0),
            ("scatter_add", 0),
            ("index_put_dynamic", 1),
        ):
            with self.subTest(case):
                child = subprocess.run(
                    [sys.executable, "-c", _OUT_OF_RANGE_CHILD, case, GPU_TYPE],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=600,
                )
                self.assertIn(
                    f"applied 1 runtime {runtime}", child.stdout, child.stderr[-3000:]
                )
                self.assertNotEqual(child.returncode, 0)
                self.assertIn("index out of bounds", child.stderr)

    def test_masked_out_of_range_index_clamps(self):
        """The masked accumulate clamps an out-of-range index into the size of
        its own dimension, also where the mask is set, as without the
        rewrite, instead of into the copy of another partition: with a static
        P, and with the copies of a dynamic output picked per call, from
        min_partitions under the guard, and from 1 without it."""
        torch.manual_seed(0)
        n = 1 << 17
        mask = torch.rand(n) > 0.3
        idx = torch.randint(0, 64, (n,))
        idx[:8192:5] = 1000
        idx[1:8192:5] = -1000
        jdx = torch.randint(0, 8, (n,))

        def single(out, mask, idx, src):
            return aten._unsafe_masked_index_put_accumulate(out, mask, [idx], src)

        def multi(out, mask, idx, jdx, src):
            return aten._unsafe_masked_index_put_accumulate(out, mask, [idx, jdx], src)

        cases = (
            (single, (torch.zeros(64, 32), mask[:, None], idx, torch.randn(n, 32))),
            (multi, (torch.zeros(64, 8), mask, idx, jdx, torch.randn(n))),
        )
        for f, args in cases:
            for dynamic, unguarded in ((False, False), (True, False), (True, True)):
                with (
                    self.subTest(f.__name__, dynamic=dynamic, unguarded=unguarded),
                    _unguarded(unguarded),
                ):
                    actual = self._compile(f, *args, dynamic=dynamic)
                    self.assertEqual(self._applied(), 1)
                    guarded = int(dynamic and not unguarded)
                    self.assertEqual(self._applied("guarded"), guarded)
                    runtime = self._applied("runtime_partitions")
                    self.assertEqual(runtime, int(dynamic))
                    self._assert_matches_fp64(f, args, actual)

    def test_in_range_negative_indices(self):
        """The bounds of the range of an index, -dim_size, -1, 0 and
        dim_size - 1, in int32 and int64, also from writes of partition 0,
        whose negative merged index wraps into the last copy: with a static P,
        and with the copies of a dynamic output picked per call, from
        min_partitions under the guard, and from 1 without it."""
        torch.manual_seed(0)
        rows, n = 64, 1 << 17

        def index_put(idx, src):
            out = torch.zeros(rows, 32, dtype=src.dtype, device=src.device)
            return out.index_put_((idx,), src, accumulate=True)

        def multi_index(idx, src):
            out = torch.zeros(rows, 8, dtype=src.dtype, device=src.device)
            return out.index_put_((idx, idx % 8 - 8), src, accumulate=True)

        def masked(idx, src):
            out = torch.zeros(rows, 32, dtype=src.dtype, device=src.device)
            mask = (idx < rows)[:, None]
            return aten._unsafe_masked_index_put_accumulate(out, mask, [idx], src)

        bounds = torch.tensor([-rows, -1, 0, rows - 1])
        idx = torch.randint(-rows, rows, (n,))
        # The first block of writes, 4 rows or 512 elements, is partition 0.
        idx[: 4 * len(bounds)] = bounds.repeat_interleave(4)
        idx[-len(bounds) :] = bounds
        cases = (
            (index_put, (n, 32), torch.int64, False),
            (index_put, (n, 32), torch.int32, True),
            (multi_index, (n,), torch.int32, False),
            (multi_index, (n,), torch.int64, True),
            (masked, (n, 32), torch.int64, False),
            (masked, (n, 32), torch.int32, True),
        )
        for f, shape, index_dtype, dynamic in cases:
            for unguarded in (False, True) if dynamic else (False,):
                with (
                    self.subTest(
                        f.__name__,
                        index_dtype=index_dtype,
                        dynamic=dynamic,
                        unguarded=unguarded,
                    ),
                    _unguarded(unguarded),
                ):
                    args = (idx.to(index_dtype), torch.randn(shape))
                    actual = self._compile(f, *args, dynamic=dynamic)
                    self.assertEqual(self._applied(), 1)
                    guarded = int(dynamic and not unguarded)
                    self.assertEqual(self._applied("guarded"), guarded)
                    # The rows of the closure make the output dynamic too.
                    runtime = self._applied("runtime_partitions")
                    self.assertEqual(runtime, int(dynamic))
                    self._assert_matches_fp64(f, args, actual)

    def test_platform_defaults(self):
        """CUDA builds take the CUDA tuning, with the pass on for the CUDA
        devices it is tuned for (test_default_needs_compute_capability_10),
        16 partitions and a contention ratio of 128. ROCm builds keep 64
        partitions and a ratio of 4 with the pass on, other builds with the
        pass off."""
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("TORCHINDUCTOR_PARTITIONED_SCATTER_")
        }
        with mock.patch.dict(os.environ, env, clear=True):
            for hip, cuda, enabled, cuda_tuning in (
                ("7.0", None, True, False),
                (None, "13.0", None, True),
                (None, None, False, False),
            ):
                with (
                    mock.patch.object(torch.version, "hip", hip),
                    mock.patch.object(torch.version, "cuda", cuda),
                ):
                    self.assertEqual(config._partitioned_scatter_cuda(), cuda_tuning)
                    self.assertEqual(
                        config._partitioned_scatter_enabled_default(), enabled
                    )
                    os.environ["TORCHINDUCTOR_PARTITIONED_SCATTER_ENABLED"] = "0"
                    self.assertIs(config._partitioned_scatter_enabled_default(), False)
                    del os.environ["TORCHINDUCTOR_PARTITIONED_SCATTER_ENABLED"]

        cuda_tuning = config._partitioned_scatter_cuda()
        defaults = {
            "partitioned_scatter_max_partitions": 16 if cuda_tuning else 64,
            "partitioned_scatter_min_contention_ratio": 128.0 if cuda_tuning else 4.0,
        }
        for name, value in defaults.items():
            self.assertEqual(config._config[name].default, value, name)

    def test_rocm_tuning_keeps_the_interleaved_rewrite(self):
        """The tuning of ROCm and other builds keeps the original rewrite:
        op_id & (P - 1), a reduction over the partitions, no buffer cap, one
        index tensor only, and P fixed at compile time."""
        torch.manual_seed(0)
        f, inputs = self._dynamic_scatter()
        idx, src = inputs(1 << 17)
        with _tuning(cuda=False), _buffer_cap(0):
            targets = self._post_grad_targets(f, idx, src)
            self.assertEqual(self._applied(), 1)
            self.assertIn(aten.bitwise_and.Scalar, targets)
            self.assertIn(aten.sum.dim_IntList, targets)
            for target in (
                aten.div.Scalar_mode,
                aten.select.int,
                aten._unsafe_index_put.default,
            ):
                self.assertNotIn(target, targets)

            compiled, _, nodes = self._compile_dynamic(f, (idx, src))
            self.assertEqual(self._applied(), 1)
            self.assertEqual(self._applied("runtime_partitions"), 0)
            self.assertEqual(self._symbolic_buffer_sizes(nodes), [])
            with torch.no_grad():
                args = inputs(1 << 18)
                self._assert_matches_fp64(f, args, compiled(*args))

            def multi(out, idx, jdx, src):
                return out.index_put((idx, jdx), src, accumulate=True)

            n = 1 << 18
            self._compile(
                multi,
                torch.zeros(8, 8),
                torch.randint(0, 8, (n,)),
                torch.randint(0, 8, (n,)),
                torch.randn(n),
            )
            self.assertEqual(self._applied("skipped_multi_index"), 1)


if HAS_GPU:
    torch.set_default_device(GPU_TYPE)

if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if HAS_GPU:
        run_tests()
