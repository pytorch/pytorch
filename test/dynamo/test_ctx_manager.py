# Owner(s): ["module: dynamo"]
import contextlib
import importlib
import inspect
import operator
import pathlib
import sys
import tempfile
import unittest
import uuid
from collections import defaultdict
from contextlib import contextmanager
from unittest import mock

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo.testing import (
    check_dynamic_shape_capture,
    EagerAndRecordGraphs,
    normalize_gm,
    same,
    skipIfNotPy312,
)
from torch._dynamo.utils import counters
from torch.nn import functional as F
from torch.testing._internal.common_cuda import PLATFORM_SUPPORTS_FLASH_ATTENTION
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyCUDA,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.triton_utils import requires_cuda_and_triton
from torch.utils.checkpoint import checkpoint


device_type = acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"

try:
    from . import test_functions
except ImportError:
    import test_functions


_variable = 0
_variable1 = 0
z_glb = 0
k_glb = 0
_autocast_ctx = None


class AutocastHolder:
    def __init__(self, ctx):
        self.ctx = ctx
        self.flag = True


def _autocast_state(device_type):
    return (
        torch.is_autocast_enabled(device_type),
        torch.get_autocast_dtype(device_type),
        torch.is_autocast_cache_enabled(),
        torch._dynamo.test_case._autocast_nesting(),
    )


@contextlib.contextmanager
def set_default_dtype(dtype):
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        yield
    finally:
        torch.set_default_dtype(old_dtype)


class Boom(Exception):
    pass


class CustomizedCtxManager:
    def __init__(self, mode):
        self.prev = torch.is_grad_enabled()
        self.mode = mode

    def __enter__(self):
        torch._C._set_grad_enabled(self.mode)

    def __exit__(self, exc_type, exc_value, traceback):
        torch._C._set_grad_enabled(self.prev)


@contextlib.contextmanager
def customized_ctx_manager(mode):
    prev = torch.is_grad_enabled()
    try:
        yield torch._C._set_grad_enabled(mode)
    finally:
        torch._C._set_grad_enabled(prev)


class CustomizedCtxManagerWithGraphBreak(CustomizedCtxManager):
    def __enter__(self):
        torch._dynamo.graph_break()
        super().__enter__()


@contextlib.contextmanager
def customized_ctx_manager_with_graph_break(mode):
    prev = torch.is_grad_enabled()
    try:
        torch._dynamo.graph_break()
        yield torch._C._set_grad_enabled(mode)
    finally:
        torch._C._set_grad_enabled(prev)


def _graph_break(x):
    torch._dynamo.graph_break()
    return x


class CtxManagerTests(torch._dynamo.test_case.TestCase):
    def test_no_grad(self):
        def fn1(a, b):
            x = a + 1
            # redundant no_grad should get ignored
            with torch.no_grad():
                x = x + b
            x = x + 2
            return x

        def fn2(a, b):
            x = a + 1
            with torch.set_grad_enabled(False):
                x = x + b
            x = x + 2
            return x

        def fn3(a, b):
            x = a + 1
            with torch.enable_grad():
                x = x + b
            x = x + 2
            return x

        def fn4(a, b):
            x = a + 1
            with torch.set_grad_enabled(True):
                if torch.is_grad_enabled():
                    x = x + b
            x = x + 2
            return x

        with torch.no_grad():
            torch._dynamo.testing.standard_test(
                self, fn=fn1, nargs=2, expected_ops=3
            )  # coalesced noop
            torch._dynamo.testing.standard_test(
                self, fn=fn2, nargs=2, expected_ops=3
            )  # coalesced noop
            torch._dynamo.testing.standard_test(self, fn=fn3, nargs=2, expected_ops=5)
            torch._dynamo.testing.standard_test(self, fn=fn4, nargs=2, expected_ops=5)
        with torch.enable_grad():
            torch._dynamo.testing.standard_test(self, fn=fn1, nargs=2, expected_ops=5)
            torch._dynamo.testing.standard_test(self, fn=fn2, nargs=2, expected_ops=5)
            torch._dynamo.testing.standard_test(
                self, fn=fn3, nargs=2, expected_ops=3
            )  # coalesced noop
            torch._dynamo.testing.standard_test(
                self, fn=fn4, nargs=2, expected_ops=3
            )  # coalesced noop

    def _check_filtered_comprehension(self, fn, args, requires_grad, result=None):
        # Compile fn, run it twice (compile and cache hit), and check that the
        # adds traced in its resume function ran under the restored context.
        expected = fn(*args)
        backend = EagerAndRecordGraphs()
        compiled = torch.compile(fn, backend=backend)
        before = torch.is_grad_enabled()
        num_graphs = []
        for _ in range(2):
            actual = compiled(*args)
            num_graphs.append(len(backend.graphs))
            self.assertEqual(actual, expected)
            out = actual if result is None else result(actual)
            self.assertEqual(out.requires_grad, requires_grad)
            self.assertEqual(torch.is_grad_enabled(), before)
        self.assertEqual(num_graphs[0], num_graphs[1])
        adds = [
            node
            for graph in backend.graphs
            for node in graph.graph.nodes
            if node.op == "call_function"
            and node.target is operator.add
            and "resume_in_fn" in node.meta.get("stack_trace", "")
        ]
        self.assertTrue(adds)
        for node in adds:
            self.assertEqual(node.meta["example_value"].requires_grad, requires_grad)

    # The profiling=True variants rely on record_function being traced as a
    # no-op; with capture on, a graph break inside it is unsupported.
    @parametrize("profiling", (False, True))
    @parametrize("none_filter", (False, True))
    @torch._dynamo.config.patch(capture_profiler_record_function=False)
    def test_filtered_comprehension_context_graph_break(self, profiling, none_filter):
        def fn(x, xs, flags):
            ctx = (
                torch.profiler.record_function("filtered_comprehension")
                if profiling
                else torch.no_grad()
            )
            with ctx:
                if none_filter:
                    idx = [i for i in range(len(xs)) if flags[i] is not None]
                else:
                    idx = [i for i in range(len(xs)) if i >= 1]
                ys = [xs[i] for i in idx]
                x = _graph_break(x) + sum(ys)
            return x

        x = torch.randn(4, requires_grad=True)
        xs = [torch.randn(4, requires_grad=True) for _ in range(3)]
        # Grad mode cannot show a lost scope for profiling=True. This variant
        # checks that the resume function runs: with the scope dropped it
        # raises TypeError from nullcontext.__init__.
        self._check_filtered_comprehension(fn, (x, xs, [None, True, None]), profiling)

    def test_filtered_comprehension_nested_context_graph_break(self):
        def fn(x, xs):
            with torch.no_grad():
                with torch.enable_grad():
                    idx = [i for i in range(len(xs)) if i >= 1]
                    ys = [xs[i] for i in idx]
                    return _graph_break(x) + sum(ys)

        x = torch.randn(4, requires_grad=True)
        xs = [torch.randn(4, requires_grad=True) for _ in range(3)]
        self._check_filtered_comprehension(fn, (x, xs), True)

    def test_filtered_comprehension_context_data_dependent_filter(self):
        # The data-dependent filter graph-breaks inside the comprehension, at
        # the restored jump. The elements must still be computed under no_grad.
        def fn(x, ts):
            with torch.no_grad():
                ys = [t * 2 for t in ts if t.sum() > 0]
                x = x + sum(ys)
            return x, ys

        x = torch.randn(4, requires_grad=True)
        ts = [torch.ones(4, requires_grad=True) * s for s in (1, -1, 2)]
        expected = fn(x, ts)
        compiled = torch.compile(fn, backend="eager")
        before = torch.is_grad_enabled()
        for _ in range(2):
            actual = compiled(x, ts)
            self.assertEqual(actual, expected)
            self.assertFalse(actual[0].requires_grad)
            self.assertEqual([y.requires_grad for y in actual[1]], [False, False])
            self.assertEqual(torch.is_grad_enabled(), before)

    def test_filtered_comprehension_context_exception(self):
        class Predicate:
            def __bool__(self):
                raise ValueError("filter failed")

        def fn(x, flags):
            # The comprehension's cleanup handler, whose entry the restored
            # jump gets, must restore the outer i before the ValueError
            # reaches the except.
            i = 7
            with torch.no_grad():
                try:
                    idx = [i for i in range(len(flags)) if flags[i]]
                except ValueError:
                    idx = [0]
                ys = [x for i in idx]
                torch._dynamo.graph_break()
                x = x + sum(ys)
            return x, i

        x = torch.randn(4, requires_grad=True)
        self._check_filtered_comprehension(
            fn, (x, [Predicate()]), False, result=lambda out: out[0]
        )

    def test_loop_trailing_if_nested_context_graph_break(self):
        def fn(x, xs):
            with torch.no_grad():
                with torch.enable_grad():
                    n = 0
                    for t in xs:
                        if t is not None:
                            n += 1
                    torch._dynamo.graph_break()
                    return x * n

        x = torch.randn(4, requires_grad=True)
        xs = [None, x, None, x]
        expected = fn(x, xs)
        backend = EagerAndRecordGraphs()
        actual = torch.compile(fn, backend=backend)(x, xs)
        self.assertEqual(actual, expected)
        self.assertTrue(actual.requires_grad)
        self.assertTrue(torch.is_grad_enabled())
        self.assertEqual(len(backend.graphs), 1)

    def test_comprehension_graph_break_under_context_keeps_capture(self):
        def gb(t):
            torch._dynamo.graph_break()
            return t

        def fn(x, xs):
            t = 42
            with torch.no_grad():
                keep = [gb(t) * x for t in xs]
                y = torch.sin(x)
            return keep, y, t

        x = torch.randn(4, requires_grad=True)
        xs = [torch.ones(4), 2 * torch.ones(4)]
        expected = fn(x, xs)
        backend = EagerAndRecordGraphs()
        actual = torch.compile(fn, backend=backend)(x, xs)
        self.assertEqual(actual, expected)
        self.assertEqual([t.requires_grad for t in actual[0]], [False, False])
        self.assertFalse(actual[1].requires_grad)
        self.assertEqual(actual[2], 42)
        self.assertTrue(
            any(
                node.target is torch.sin
                for graph in backend.graphs
                for node in graph.graph.nodes
            )
        )

    @torch._dynamo.config.patch(nested_graph_breaks=True)
    def test_filtered_comprehension_caller_context_nested_graph_break(self):
        def inner(x, xs):
            return [t * x for t in xs if t.sum() > 0]

        def fn(x, xs):
            with torch.no_grad():
                keep = inner(x, xs)
                w = x + 1
            return [w] + keep

        x = torch.randn(4, requires_grad=True)
        xs = [torch.ones(4), -torch.ones(4)]
        expected = fn(x, xs)
        actual = torch.compile(fn, backend="eager")(x, xs)
        self.assertEqual(actual, expected)
        self.assertEqual([t.requires_grad for t in actual], [False, False])

    def test_comprehension_graph_break_exception_restores_context(self):
        def check(t):
            torch._dynamo.graph_break()
            if t.sum() < 0:
                raise Boom("negative")
            return t

        def fn(x, xs):
            with torch.no_grad():
                return [check(t) * x for t in xs]

        x = torch.randn(4, requires_grad=True)
        compiled = torch.compile(fn, backend="eager")
        out = compiled(x, [torch.ones(4)])
        self.assertEqual([t.requires_grad for t in out], [False])
        with self.assertRaisesRegex(Boom, "negative"):
            compiled(x, [torch.ones(4), -torch.ones(4)])
        self.assertTrue(torch.is_grad_enabled())

    def test_filtered_comprehension_graph_break_in_try(self):
        def check(t):
            if t.numel() > 3:
                raise Boom("too big")
            return t

        def fn(x, xs):
            try:
                keep = [check(t) * x for t in xs if t.sum() > 0]
            except Boom:
                keep = []
            return keep

        x = torch.randn(4)
        xs = [torch.ones(4), -torch.ones(4)]
        self.assertEqual(torch.compile(fn, backend="eager")(x, xs), [])

    def test_filtered_comprehension_graph_break_try_in_context(self):
        def check(t):
            if t.numel() > 3:
                raise Boom("too big")
            return t

        def fn(x, xs):
            with torch.no_grad():
                try:
                    keep = [check(t) * x for t in xs if t.sum() > 0]
                except Boom:
                    keep = []
                y = x * 2
            return keep, y

        x = torch.randn(4, requires_grad=True)
        xs = [torch.ones(4), -torch.ones(4)]
        actual = torch.compile(fn, backend="eager")(x, xs)
        self.assertEqual(actual, fn(x, xs))
        self.assertFalse(actual[1].requires_grad)
        self.assertTrue(torch.is_grad_enabled())

    def test_grad_mode_guard(self):
        def fn(a, b):
            prev_grad = torch.is_grad_enabled()
            torch.set_grad_enabled(False)
            a = a + 1
            a.tolist()  # graph break
            ret = a + b
            torch.set_grad_enabled(prev_grad)
            return ret

        a = torch.randn([3, 4])
        b = torch.randn([3, 4])
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        for _ in range(10):
            opt_fn(a, b)
        self.assertEqual(cnts.frame_count, 2)

    def test_nested_grad_mode_graph_break(self):
        def fn(x):
            before = torch.is_grad_enabled()
            with torch.set_grad_enabled(False):
                torch._dynamo.graph_break()
                with torch.set_grad_enabled(True):
                    x = torch.mul(x, 5)
                    torch._dynamo.graph_break()
                    x = torch.sqrt(x)
                    assert torch.is_grad_enabled()  # noqa: S101
                assert not torch.is_grad_enabled()  # noqa: S101
            assert torch.is_grad_enabled() == before  # noqa: S101
            return x

        a = torch.randn([3, 4])
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)

        for _ in range(10):
            opt_fn(a)
        self.assertEqual(cnts.frame_count, 2)

    def test_torch_profiler(self):
        # wrap torch.profiler.* as NullContextVariable and do nothing
        def fn(x):
            y = x**2
            with torch.profiler.profile():
                y = y + 2
                with torch.profiler.record_function("my_function"):
                    z = y**3
                    z.tolist()  # graph break
                    z = z + 1
            return z

        x = torch.randn((2, 2), requires_grad=True)
        ref = fn(x)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res = opt_fn(x)
        self.assertTrue(same(ref, res))
        self.assertEqual(cnts.frame_count, 2)

    def test_autograd_profiler(self):
        # wrap torch.autograd.profiler.* as NullContextVariable and do nothing
        def fn(x):
            y = x**2
            with torch.autograd.profiler.profile():
                y = y + 2
                with torch.autograd.profiler.record_function("my_function"):
                    z = y**3
                    z.tolist()  # graph break
                    z = z + 1
            return z

        x = torch.randn((2, 2), requires_grad=True)
        ref = fn(x)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res = opt_fn(x)
        self.assertTrue(same(ref, res))
        self.assertEqual(cnts.frame_count, 2)

    def test_autograd_profiler_enabled(self):
        def fn(x):
            if torch.autograd._profiler_enabled():
                return x + 1
            else:
                return x - 1

        x = torch.randn((2, 2), requires_grad=True)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)

        if torch.autograd._profiler_enabled():
            torch.autograd._disable_profiler()
        if torch.autograd._profiler_enabled():
            raise AssertionError("Expected profiler to be disabled")
        ref = fn(x)
        res = opt_fn(x)
        self.assertTrue(same(ref, res))

        with torch.autograd.profiler.profile():
            if not torch.autograd._profiler_enabled():
                raise AssertionError("Expected profiler to be enabled")
            ref = fn(x)
            res = opt_fn(x)
            self.assertTrue(same(ref, res))

    def test_is_autocast_cpu_enabled(self):
        def fn(a_float32, b_float32):
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                c_float16 = torch.mm(a_float32, b_float32)
                if torch.is_autocast_cpu_enabled():
                    c_float16 = c_float16 + 1
            return c_float16

        a = torch.rand((8, 8))
        b = torch.rand((8, 8))
        ref = fn(a, b)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(a, b)
        self.assertTrue(same(ref, res))

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION,
        "Can't run fused SDPA on this platform",
    )
    def test_autocast_sdpa(self):
        class MyModule(torch.nn.Module):
            def forward(self, query, key, value):
                with torch.autocast("cpu"):
                    with torch.autocast(device_type, dtype=torch.float32):
                        out = F.scaled_dot_product_attention(
                            query, key, value, None, 0.0, True
                        )
                return out

        dtype = torch.float32
        seq_len_q = 1
        seq_len_k = 1
        head_dim = 8
        query = torch.ones(
            1,
            8,
            seq_len_q,
            head_dim,
            device=device_type,
            dtype=dtype,
            requires_grad=True,
        )
        key = torch.ones(
            1,
            8,
            seq_len_k,
            head_dim,
            device=device_type,
            dtype=dtype,
            requires_grad=True,
        )
        value = torch.ones(
            1,
            8,
            seq_len_k,
            head_dim,
            device=device_type,
            dtype=dtype,
            requires_grad=True,
        )

        module = MyModule()
        real = module(query, key, value)
        real_device = real.device
        real_dtype = real.dtype

        opt_mod = torch.compile(module, backend="inductor")
        compiled = opt_mod(query, key, value)

        self.assertEqual(compiled.device, real_device)
        self.assertEqual(compiled.dtype, real_dtype)

        self.assertEqual(compiled.device.type, device_type)
        self.assertEqual(compiled.device.index, 0)
        self.assertEqual(compiled.dtype, torch.float32)

    def test_autocast_ctor_signature_is_pinned(self):
        # builder.py and ctx_manager.py each hard-code this parameter list, in
        # attribute-name and parameter-name form respectively; a new or reordered
        # constructor parameter has to be reflected in both.
        self.assertEqual(
            list(inspect.signature(torch.amp.autocast_mode.autocast).parameters),
            ["device_type", "dtype", "enabled", "cache_enabled"],
        )

    def test_autocast_object_guarded_by_value_not_identity(self):
        # A user-held autocast object reaches the trace as four specialized
        # values (device, dtype, enabled, cache_enabled), so those are what the
        # graph depends on. Guarding the object by id() instead is both too
        # strong -- a second object configured identically cannot reuse the
        # graph -- and unserializable, which is what makes a precompiled
        # artifact drop the guard entirely.
        class MyModule(torch.nn.Module):
            def __init__(self, ctx):
                super().__init__()
                self.ctx = ctx
                # Unlike an nn.Linear weight, this tensor does not require grad, so
                # the autocast cache cannot retain a stale bf16 cast across tests.
                self.w = torch.randn(4, 4)

            def forward(self, x):
                with self.ctx:
                    return x @ self.w

        module = MyModule(torch.amp.autocast("cpu", dtype=torch.bfloat16))
        cnts = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(module, backend=cnts)
        x = torch.randn(4, 4)
        self.assertEqual(compiled(x).dtype, torch.bfloat16)
        self.assertEqual(cnts.frame_count, 1)

        # A DIFFERENT object with the same settings: same graph, no recompile.
        # An id() guard would miss here and recompile.
        module.ctx = torch.amp.autocast("cpu", dtype=torch.bfloat16)
        self.assertEqual(compiled(x).dtype, torch.bfloat16)
        self.assertEqual(cnts.frame_count, 1)

        # A different setting is a different graph.
        module.ctx = torch.amp.autocast("cpu", dtype=torch.float16)
        self.assertEqual(compiled(x).dtype, torch.float16)
        self.assertEqual(cnts.frame_count, 2)

        # Mutating in place must also invalidate the graph.
        module.ctx._enabled = False
        self.assertEqual(compiled(x).dtype, torch.float32)
        self.assertEqual(cnts.frame_count, 3)

    def test_autocast_object_from_constant_source(self):
        @torch._dynamo.assume_constant_result
        def get_ctx():
            return torch.amp.autocast("cpu", dtype=torch.bfloat16)

        weight = torch.randn(4, 4)

        @torch.compile(backend="eager")
        def fn(x):
            with get_ctx():
                return x @ weight

        self.assertEqual(fn(torch.randn(4, 4)).dtype, torch.bfloat16)

    def test_autocast_cpu(self):
        class MyModule(torch.nn.Module):
            def forward(self, x):
                a_float32 = torch.rand((8, 8), device="cpu")
                b_float32 = torch.rand((8, 8), device="cpu")
                d_float32 = torch.rand((8, 8), device="cpu")

                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    e_float16 = torch.mm(a_float32, b_float32)
                    f_float16 = torch.mm(d_float32, e_float16)
                return f_float16

        module = MyModule()
        real = module(torch.tensor([0.5]))
        real_device = real.device
        real_dtype = real.dtype

        graph, _ = torch._dynamo.export(module)(torch.tensor([[0.0, 0], [0, 0]]))
        exported = graph(torch.tensor([0.5]))
        self.assertEqual(exported.device, real_device)
        self.assertEqual(exported.dtype, real_dtype)

        self.assertEqual(exported.device.type, "cpu")
        self.assertEqual(exported.dtype, torch.bfloat16)

    def test_autocast_cpu_graph_break(self):
        class MyModule(torch.nn.Module):
            def forward(self, x):
                a_float32 = torch.rand((8, 8), device="cpu")
                b_float32 = torch.rand((8, 8), device="cpu")
                torch._dynamo.graph_break()
                d_float32 = torch.rand((8, 8), device="cpu")

                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    e_float16 = torch.mm(a_float32, b_float32)
                    torch._dynamo.graph_break()
                    f_float16 = torch.mm(d_float32, e_float16)
                return f_float16

        module = MyModule()
        real = module(torch.tensor([0.5]))
        real_device = real.device
        real_dtype = real.dtype

        opt = torch.compile(module, backend="eager")
        res = opt(torch.tensor([0.5]))
        self.assertEqual(res.device, real_device)
        self.assertEqual(res.dtype, real_dtype)

        self.assertEqual(res.device.type, "cpu")
        self.assertEqual(res.dtype, torch.bfloat16)

    def test_autocast_cpu_graph_break_2(self):
        # Regression for: https://github.com/pytorch/pytorch/issues/93890
        def fn(x):
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                x = torch.mm(x, x)
                torch._dynamo.graph_break()
                x = torch.relu(x)
            return x

        x = torch.rand([4, 4])
        self.assertEqual(x.dtype, torch.float32)
        res = fn(x)
        opt_fn = torch.compile(fn, backend="eager")
        opt_res = opt_fn(x)
        self.assertTrue(torch.allclose(res, opt_res))
        self.assertEqual(res.dtype, torch.bfloat16)
        self.assertEqual(opt_res.dtype, torch.bfloat16)

    def test_autocast_cpu_graph_break_inner_fn(self):
        class MyModule(torch.nn.Module):
            @staticmethod
            def mm_breaks(x, y):
                torch._dynamo.graph_break()
                return torch.mm(x, y)

            def forward(self, x):
                a_float32 = torch.rand((8, 8), device="cpu")
                b_float32 = torch.rand((8, 8), device="cpu")

                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    torch._dynamo.graph_break()
                    with torch.autocast(
                        device_type="cpu", dtype=torch.bfloat16, enabled=False
                    ):
                        torch._dynamo.graph_break()
                        g_float32 = torch.mm(a_float32, b_float32)
                        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                            # Check that nested with non-inlineable function with graph break
                            torch._dynamo.graph_break()
                            f_float16_1 = self.mm_breaks(a_float32, b_float32)
                    # We remember to exit the inner autocast correctly to outer
                    # even after graph breaks
                    f_float16 = self.mm_breaks(a_float32, b_float32)
                    assert f_float16.dtype == f_float16_1.dtype  # noqa: S101
                return f_float16, g_float32

        module = MyModule()
        real_16, real_32 = module(torch.tensor([0.5]))
        real_device_16 = real_16.device
        real_dtype_16 = real_16.dtype
        real_device_32 = real_32.device
        real_dtype_32 = real_32.dtype

        graph = torch.compile(module, backend="eager")
        out_16, out_32 = graph(torch.tensor([0.5]))
        self.assertEqual(out_16.device, real_device_16)
        self.assertEqual(out_16.dtype, real_dtype_16)
        self.assertEqual(out_32.device, real_device_32)
        self.assertEqual(out_32.dtype, real_dtype_32)

        self.assertEqual(out_16.device.type, "cpu")
        self.assertEqual(out_16.dtype, torch.bfloat16)
        self.assertEqual(out_32.device.type, "cpu")
        self.assertEqual(out_32.dtype, torch.float32)

    def test_autocast_graph_break_method(self):
        class MyModule(torch.nn.Module):
            def __init__(self, bias):
                super().__init__()
                self.bias = bias

            def mm_not_break(self, x, y):
                return torch.mm(x, y) + self.bias

            def mm_breaks(self, x, y):
                torch._dynamo.graph_break()
                return torch.mm(x, y) + self.bias

            def forward(self, x):
                a_float32 = torch.rand((8, 8), device="cpu")
                b_float32 = torch.rand((8, 8), device="cpu")

                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    with torch.autocast(
                        device_type="cpu", dtype=torch.bfloat16, enabled=False
                    ):
                        g_float32 = torch.mm(a_float32, b_float32)
                    f_float16 = self.mm_breaks(a_float32, b_float32)

                    assert (  # noqa: S101
                        f_float16[0][0] == self.mm_not_break(a_float32, b_float32)[0][0]
                    )
                return f_float16, g_float32

        module = MyModule(bias=torch.rand((8, 8), device="cpu", dtype=torch.bfloat16))

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            # Autocast doesn't work on addition, so we need the bias to be `bfloat16`
            res = torch.rand((8, 8), device="cpu", dtype=torch.float32) + torch.rand(
                (8, 8), device="cpu", dtype=torch.bfloat16
            )
            self.assertEqual(res.dtype, torch.float32)

        real_16, real_32 = module(torch.tensor([0.5]))
        real_device_16 = real_16.device
        real_dtype_16 = real_16.dtype
        real_device_32 = real_32.device
        real_dtype_32 = real_32.dtype

        graph = torch.compile(module, backend="eager")
        out_16, out_32 = graph(torch.tensor([0.5]))
        self.assertEqual(out_16.device, real_device_16)
        self.assertEqual(out_16.dtype, real_dtype_16)
        self.assertEqual(out_32.device, real_device_32)
        self.assertEqual(out_32.dtype, real_dtype_32)

        self.assertEqual(out_16.device.type, "cpu")
        self.assertEqual(out_16.dtype, torch.bfloat16)
        self.assertEqual(out_32.device.type, "cpu")
        self.assertEqual(out_32.dtype, torch.float32)

    def test__enter__exit_autocast(self):
        def f(x, y):
            m = torch.amp.autocast_mode._enter_autocast("cpu")
            x = x @ y
            torch.amp.autocast_mode._exit_autocast(m)
            return x

        eager = EagerAndRecordGraphs()
        opt_f = torch.compile(f, backend=eager, fullgraph=True)
        x = torch.randn(3, 3, dtype=torch.float32)
        y = torch.randn(3, 3, dtype=torch.float32)
        z = f(x, y)
        opt_z = opt_f(x, y)
        self.assertEqual(z, opt_z)
        self.assertEqual(z.dtype, opt_z.dtype)
        self.assertFalse(torch.is_autocast_enabled("cpu"))
        graph = eager.graphs[0]
        actual = normalize_gm(graph.print_readable(False))

        if check_dynamic_shape_capture():
            self.assertExpectedInline(
                actual,
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[s77, s77]", s77: "Sym(s77)", L_y_: "f32[s77, s77]"):
        l_x_ = L_x_
        l_y_ = L_y_

        _is_autocast_available = torch._C._is_autocast_available('cpu');  _is_autocast_available = None

        set_autocast_enabled = torch.set_autocast_enabled('cpu', True);  set_autocast_enabled = None
        set_autocast_dtype = torch.set_autocast_dtype('cpu', torch.bfloat16);  set_autocast_dtype = None
        autocast_increment_nesting = torch.autocast_increment_nesting();  autocast_increment_nesting = None
        set_autocast_cache_enabled = torch.set_autocast_cache_enabled(True);  set_autocast_cache_enabled = None

        matmul: "bf16[s77, s77]" = l_x_ @ l_y_;  l_x_ = l_y_ = None

        autocast_decrement_nesting = torch.autocast_decrement_nesting();  autocast_decrement_nesting = None

        clear_autocast_cache = torch.clear_autocast_cache();  clear_autocast_cache = None

        set_autocast_enabled_1 = torch.set_autocast_enabled('cpu', False);  set_autocast_enabled_1 = None
        set_autocast_dtype_1 = torch.set_autocast_dtype('cpu', torch.bfloat16);  set_autocast_dtype_1 = None
        set_autocast_cache_enabled_1 = torch.set_autocast_cache_enabled(True);  set_autocast_cache_enabled_1 = None
        return (matmul,)
""",
            )
        else:
            self.assertExpectedInline(
                actual,
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[3, 3]", L_y_: "f32[3, 3]"):
        l_x_ = L_x_
        l_y_ = L_y_

        _is_autocast_available = torch._C._is_autocast_available('cpu');  _is_autocast_available = None

        set_autocast_enabled = torch.set_autocast_enabled('cpu', True);  set_autocast_enabled = None
        set_autocast_dtype = torch.set_autocast_dtype('cpu', torch.bfloat16);  set_autocast_dtype = None
        autocast_increment_nesting = torch.autocast_increment_nesting();  autocast_increment_nesting = None
        set_autocast_cache_enabled = torch.set_autocast_cache_enabled(True);  set_autocast_cache_enabled = None

        matmul: "bf16[3, 3]" = l_x_ @ l_y_;  l_x_ = l_y_ = None

        autocast_decrement_nesting = torch.autocast_decrement_nesting();  autocast_decrement_nesting = None

        clear_autocast_cache = torch.clear_autocast_cache();  clear_autocast_cache = None

        set_autocast_enabled_1 = torch.set_autocast_enabled('cpu', False);  set_autocast_enabled_1 = None
        set_autocast_dtype_1 = torch.set_autocast_dtype('cpu', torch.bfloat16);  set_autocast_dtype_1 = None
        set_autocast_cache_enabled_1 = torch.set_autocast_cache_enabled(True);  set_autocast_cache_enabled_1 = None
        return (matmul,)
""",
            )

    def test__enter__exit_autocast_graph_break(self):
        def f(x, y, z):
            m = torch.amp.autocast_mode._enter_autocast("cpu")
            x = x @ y
            torch._dynamo.graph_break()
            x = x @ z
            # At this point m is wrapped as an AutocastModeVariable, which will graph break on the __exit__ call
            torch.amp.autocast_mode._exit_autocast(m)
            return x

        eager = EagerAndRecordGraphs()
        opt_f = torch.compile(f, backend=eager, fullgraph=False)
        x = torch.randn(3, 3, dtype=torch.float32)
        y = torch.randn(3, 3, dtype=torch.float32)
        z = torch.randn(3, 3, dtype=torch.float32)
        out = f(x, y, z)
        opt_out = opt_f(x, y, z)
        self.assertEqual(out, opt_out)
        self.assertEqual(out.dtype, opt_out.dtype)
        self.assertFalse(torch.is_autocast_enabled("cpu"))
        graph = eager.graphs[0]
        actual = normalize_gm(graph.print_readable(False))

        if check_dynamic_shape_capture():
            self.assertExpectedInline(
                actual,
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[s77, s77]", s77: "Sym(s77)", L_y_: "f32[s77, s77]"):
        l_x_ = L_x_
        l_y_ = L_y_

        _is_autocast_available = torch._C._is_autocast_available('cpu');  _is_autocast_available = None

        set_autocast_enabled = torch.set_autocast_enabled('cpu', True);  set_autocast_enabled = None
        set_autocast_dtype = torch.set_autocast_dtype('cpu', torch.bfloat16);  set_autocast_dtype = None
        autocast_increment_nesting = torch.autocast_increment_nesting();  autocast_increment_nesting = None
        set_autocast_cache_enabled = torch.set_autocast_cache_enabled(True);  set_autocast_cache_enabled = None

        matmul: "bf16[s77, s77]" = l_x_ @ l_y_;  l_x_ = l_y_ = None
        return (matmul,)
""",
            )
        else:
            self.assertExpectedInline(
                actual,
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[3, 3]", L_y_: "f32[3, 3]"):
        l_x_ = L_x_
        l_y_ = L_y_

        _is_autocast_available = torch._C._is_autocast_available('cpu');  _is_autocast_available = None

        set_autocast_enabled = torch.set_autocast_enabled('cpu', True);  set_autocast_enabled = None
        set_autocast_dtype = torch.set_autocast_dtype('cpu', torch.bfloat16);  set_autocast_dtype = None
        autocast_increment_nesting = torch.autocast_increment_nesting();  autocast_increment_nesting = None
        set_autocast_cache_enabled = torch.set_autocast_cache_enabled(True);  set_autocast_cache_enabled = None

        matmul: "bf16[3, 3]" = l_x_ @ l_y_;  l_x_ = l_y_ = None
        return (matmul,)
""",
            )

        # Doesn't include autocast functions, see comment above
        graph = eager.graphs[1]
        actual = normalize_gm(graph.print_readable(False))

        if check_dynamic_shape_capture():
            self.assertExpectedInline(
                actual,
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "bf16[s77, s77]", s77: "Sym(s77)", L_z_: "f32[s77, s77]"):
        l_x_ = L_x_
        l_z_ = L_z_

        matmul: "bf16[s77, s77]" = l_x_ @ l_z_;  l_x_ = l_z_ = None

        autocast_decrement_nesting = torch.autocast_decrement_nesting();  autocast_decrement_nesting = None

        clear_autocast_cache = torch.clear_autocast_cache();  clear_autocast_cache = None

        set_autocast_enabled = torch.set_autocast_enabled('cpu', False);  set_autocast_enabled = None
        set_autocast_dtype = torch.set_autocast_dtype('cpu', torch.bfloat16);  set_autocast_dtype = None
        set_autocast_cache_enabled = torch.set_autocast_cache_enabled(True);  set_autocast_cache_enabled = None
        return (matmul,)
""",
            )
        else:
            self.assertExpectedInline(
                actual,
                """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "bf16[3, 3]", L_z_: "f32[3, 3]"):
        l_x_ = L_x_
        l_z_ = L_z_

        matmul: "bf16[3, 3]" = l_x_ @ l_z_;  l_x_ = l_z_ = None

        autocast_decrement_nesting = torch.autocast_decrement_nesting();  autocast_decrement_nesting = None

        clear_autocast_cache = torch.clear_autocast_cache();  clear_autocast_cache = None

        set_autocast_enabled = torch.set_autocast_enabled('cpu', False);  set_autocast_enabled = None
        set_autocast_dtype = torch.set_autocast_dtype('cpu', torch.bfloat16);  set_autocast_dtype = None
        set_autocast_cache_enabled = torch.set_autocast_cache_enabled(True);  set_autocast_cache_enabled = None
        return (matmul,)
""",
            )

    def test__enter__exit_autocast_graph_break_explicit_dtype(self):
        def f(x):
            m = torch.amp.autocast_mode._enter_autocast(
                "cpu", torch.float16, True, True
            )
            x = x + 1
            torch._dynamo.graph_break()
            x = x + 2
            torch.amp.autocast_mode._exit_autocast(m)
            return x

        prev_enabled = torch.is_autocast_enabled("cpu")
        prev_dtype = torch.get_autocast_dtype("cpu")
        prev_cache = torch.is_autocast_cache_enabled()
        try:
            torch.set_autocast_enabled("cpu", False)
            torch.set_autocast_dtype("cpu", torch.bfloat16)
            torch.set_autocast_cache_enabled(True)

            opt_f = torch.compile(f, backend="eager", fullgraph=False)
            x = torch.randn(3, 3, dtype=torch.float32)
            out = f(x)
            self.assertFalse(torch.is_autocast_enabled("cpu"))
            self.assertEqual(torch.get_autocast_dtype("cpu"), torch.bfloat16)

            opt_out = opt_f(x)
            self.assertEqual(out, opt_out)
            self.assertFalse(torch.is_autocast_enabled("cpu"))
            self.assertEqual(torch.get_autocast_dtype("cpu"), torch.bfloat16)
            self.assertTrue(torch.is_autocast_cache_enabled())
        finally:
            torch.set_autocast_enabled("cpu", prev_enabled)
            torch.set_autocast_dtype("cpu", prev_dtype)
            torch.set_autocast_cache_enabled(prev_cache)

    def test_autocast_low_level_api(self):
        def f(x, y):
            torch.set_autocast_enabled("cpu", True)
            torch.set_autocast_dtype("cpu", torch.bfloat16)
            torch.set_autocast_cache_enabled(True)
            torch.autocast_increment_nesting()
            x = x @ y
            torch.autocast_decrement_nesting()
            torch.clear_autocast_cache()
            torch.set_autocast_enabled("cpu", False)
            return x

        prev_enabled = torch.is_autocast_enabled("cpu")
        prev_dtype = torch.get_autocast_dtype("cpu")
        prev_cache = torch.is_autocast_cache_enabled()
        nesting_before = torch.autocast_increment_nesting() - 1
        torch.autocast_decrement_nesting()

        try:
            opt_f = torch.compile(f, backend="eager", fullgraph=True)
            x = torch.randn(3, 3, dtype=torch.float32)
            y = torch.randn(3, 3, dtype=torch.float32)
            out = f(x, y)
            opt_out = opt_f(x, y)
            self.assertEqual(out, opt_out)
            self.assertEqual(out.dtype, opt_out.dtype)
            self.assertFalse(torch.is_autocast_enabled("cpu"))
            nesting_after = torch.autocast_increment_nesting() - 1
            torch.autocast_decrement_nesting()
            self.assertEqual(nesting_after, nesting_before)
        finally:
            torch.set_autocast_enabled("cpu", prev_enabled)
            torch.set_autocast_dtype("cpu", prev_dtype)
            torch.set_autocast_cache_enabled(prev_cache)

    def test__enter__exit_autocast_function_mode(self):
        class FunctionCount(torch.overrides.TorchFunctionMode):
            def __init__(self):
                self.counts = defaultdict(int)

            def __torch_function__(self, func, types, args, kwargs=None):
                self.counts[func] += 1
                return func(*args, **(kwargs or {}))

        def f(x, y):
            m = torch.amp.autocast_mode._enter_autocast("cpu")
            x = x @ y
            torch.amp.autocast_mode._exit_autocast(m)
            return x

        opt_f = torch.compile(f, backend="eager", fullgraph=True)
        x = torch.randn(3, 3, dtype=torch.float32)
        y = torch.randn(3, 3, dtype=torch.float32)
        with FunctionCount() as fc:
            z = f(x, y)
            self.assertEqual(fc.counts[torch.amp.autocast_mode._enter_autocast], 1)
            self.assertEqual(fc.counts[torch.amp.autocast_mode._exit_autocast], 1)
        with FunctionCount() as fc:
            opt_z = opt_f(x, y)
            self.assertEqual(fc.counts[torch.amp.autocast_mode._enter_autocast], 1)
            self.assertEqual(fc.counts[torch.amp.autocast_mode._exit_autocast], 1)
        self.assertEqual(z, opt_z)
        self.assertEqual(z.dtype, opt_z.dtype)
        self.assertFalse(torch.is_autocast_enabled("cpu"))

    def test__enter__exit_autocast_non_idempotent(self):
        # Recompile trick doesn't work with dynamic shapes
        if check_dynamic_shape_capture():
            return

        def f(x, y):
            with torch.amp.autocast("cpu"):
                x = x @ y
            return x

        eager = EagerAndRecordGraphs()
        opt_f = torch.compile(f, backend=eager, fullgraph=False)
        x = torch.randn(3, 3, dtype=torch.float32)
        y = torch.randn(3, 3, dtype=torch.float32)
        out = f(x, y)
        opt_out = opt_f(x, y)
        self.assertEqual(out, opt_out)
        self.assertEqual(out.dtype, opt_out.dtype)
        self.assertFalse(torch.is_autocast_enabled("cpu"))
        graph = eager.graphs[0]
        actual = normalize_gm(graph.print_readable(False))
        self.assertExpectedInline(
            actual,
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[3, 3]", L_y_: "f32[3, 3]"):
        l_x_ = L_x_
        l_y_ = L_y_

        _enter_autocast = torch.amp.autocast_mode._enter_autocast('cpu', None, True, None)

        matmul: "bf16[3, 3]" = l_x_ @ l_y_;  l_x_ = l_y_ = None

        _exit_autocast = torch.amp.autocast_mode._exit_autocast(_enter_autocast);  _enter_autocast = _exit_autocast = None
        return (matmul,)
""",
        )

        # Recompiling will decompose the _enter_autocast and _exit_autocast calls to lower level autocast functions
        eager = EagerAndRecordGraphs()
        d = {}
        exec(actual, globals(), d)
        retraced = torch.compile(d["GraphModule"], backend=eager, fullgraph=True)
        retraced_out = retraced()(x, y)[0]
        self.assertEqual(out, retraced_out)
        self.assertEqual(out.dtype, retraced_out.dtype)
        self.assertFalse(torch.is_autocast_enabled("cpu"))

        graph = eager.graphs[0]
        actual = normalize_gm(graph.print_readable(False))
        self.assertExpectedInline(
            actual,
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_L_x_: "f32[3, 3]", L_L_y_: "f32[3, 3]"):
        l_l_x_ = L_L_x_
        l_l_y_ = L_L_y_

        _is_autocast_available = torch._C._is_autocast_available('cpu');  _is_autocast_available = None

        set_autocast_enabled = torch.set_autocast_enabled('cpu', True);  set_autocast_enabled = None
        set_autocast_dtype = torch.set_autocast_dtype('cpu', torch.bfloat16);  set_autocast_dtype = None
        autocast_increment_nesting = torch.autocast_increment_nesting();  autocast_increment_nesting = None
        set_autocast_cache_enabled = torch.set_autocast_cache_enabled(True);  set_autocast_cache_enabled = None
        matmul: "bf16[3, 3]" = l_l_x_ @ l_l_y_;  l_l_x_ = l_l_y_ = None
        autocast_decrement_nesting = torch.autocast_decrement_nesting();  autocast_decrement_nesting = None

        clear_autocast_cache = torch.clear_autocast_cache();  clear_autocast_cache = None

        set_autocast_enabled_1 = torch.set_autocast_enabled('cpu', False);  set_autocast_enabled_1 = None
        set_autocast_dtype_1 = torch.set_autocast_dtype('cpu', torch.bfloat16);  set_autocast_dtype_1 = None
        set_autocast_cache_enabled_1 = torch.set_autocast_cache_enabled(True);  set_autocast_cache_enabled_1 = None
        return (matmul,)
""",
        )

    def test_retrace_inference_mode(self):
        # Recompile trick doesn't work with dynamic shapes
        if check_dynamic_shape_capture():
            return

        def f(x):
            with torch.inference_mode():
                y = x + 1
            return y

        x = torch.randn(2, 2)
        eager = EagerAndRecordGraphs()
        opt_f = torch.compile(f, backend=eager, fullgraph=True)
        out = f(x)
        opt_out = opt_f(x)
        self.assertEqual(out, opt_out)
        self.assertFalse(torch.is_inference_mode_enabled())

        first_graph = normalize_gm(eager.graphs[0].print_readable(False))
        self.assertIn(
            "torch.autograd.grad_mode._enter_inference_mode(True)", first_graph
        )
        self.assertIn("torch.autograd.grad_mode._exit_inference_mode", first_graph)

        d = {}
        exec(first_graph, globals(), d)
        eager = EagerAndRecordGraphs()
        retraced = torch.compile(d["GraphModule"], backend=eager, fullgraph=True)
        retraced_out = retraced()(x)[0]
        self.assertEqual(out, retraced_out)
        self.assertFalse(torch.is_inference_mode_enabled())

    @torch._dynamo.config.patch(canonicalize_output_graph_node_order=True)
    def test_inference_mode_canonicalize_node_order(self):
        # https://github.com/pytorch/pytorch/issues/195418
        # Canonicalization must not move compute out of the region between
        # _enter_inference_mode and _exit_inference_mode.
        def f(x):
            with torch.inference_mode():
                return x + 1

        x = torch.tensor(1.0, requires_grad=True)
        ref = f(x)
        res = torch.compile(f, backend="eager", fullgraph=True)(x)
        self.assertEqual(ref, res)
        self.assertFalse(res.requires_grad)
        self.assertTrue(torch.is_inference(res))

    @parametrize(
        "Ctx",
        [CustomizedCtxManagerWithGraphBreak, customized_ctx_manager_with_graph_break],
        name_fn=lambda x: x.__name__,
    )
    def test_generic_ctx_manager_with_graph_break(self, Ctx):
        def fn(x):
            with Ctx(False):
                # body runs on eager
                if torch.is_grad_enabled():
                    z = x + 1000
                else:
                    y = x * 2
                    z = y.sin() + 3
            return z

        self.assertTrue(torch.is_grad_enabled())
        x = torch.randn(2, 3, requires_grad=True)
        expected = fn(x)
        got = torch.compile(backend="eager", fullgraph=False)(fn)(x)
        self.assertEqual(expected, got)
        self.assertTrue(torch.is_grad_enabled())
        self.assertFalse(got.requires_grad)  # since it was run under torch.no_grad.

    def test_return_context_manager(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            cm = CustomizedCtxManager(False)
            with cm:
                pass
            return cm

        x = torch.randn(2, 3)
        cm = f(x)
        self.assertFalse(cm.mode)

    def test_return_context_manager_with_graph_break(self):
        @torch.compile(backend="eager", fullgraph=False)
        def f(x):
            cm = CustomizedCtxManager(False)
            torch._dynamo.graph_break()
            with cm:
                pass
            return cm

        x = torch.randn(2, 3)
        cm = f(x)
        self.assertFalse(cm.mode)

    @torch._dynamo.config.patch(enable_trace_contextlib=True)
    @parametrize(
        "Ctx",
        [CustomizedCtxManager, customized_ctx_manager],
        name_fn=lambda x: x.__name__,
    )
    def test_generic_context_manager(self, Ctx):
        def fn(x):
            with Ctx(True):
                x = x + 1
                if torch.is_grad_enabled():
                    x = x * 2
                x = torch.relu(x)
            return x - 1

        x = torch.rand(2, 3)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(backend=cnts, fullgraph=True)(fn)

        with torch.no_grad():
            ref = fn(x)
            res = opt_fn(x)
            self.assertTrue(same(ref, res))
            self.assertEqual(cnts.frame_count, 1)
            self.assertEqual(cnts.op_count, 6)

        with torch.enable_grad():
            ref = fn(x)
            res = opt_fn(x)
            self.assertTrue(same(ref, res))
            self.assertEqual(cnts.frame_count, 2)
            self.assertEqual(cnts.op_count, 12)

    @torch._dynamo.config.patch(enable_trace_contextlib=True)
    @parametrize(
        "Ctx",
        [CustomizedCtxManager, customized_ctx_manager],
        name_fn=lambda x: x.__name__,
    )
    def test_nested_generic_context_manager(self, Ctx):
        def fn(x):
            with Ctx(True):
                x = x + 1
                if torch.is_grad_enabled():
                    x = x * 2
                with Ctx(False):
                    if torch.is_grad_enabled():
                        x = x - 3
                    x = x * 1.5
                x = torch.relu(x)
            return x - 1

        x = torch.rand(2, 3)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(backend=cnts, fullgraph=True)(fn)

        with torch.no_grad():
            ref = fn(x)
            res = opt_fn(x)
            self.assertTrue(same(ref, res))
            self.assertEqual(cnts.frame_count, 1)
            self.assertEqual(cnts.op_count, 9)

        with torch.enable_grad():
            ref = fn(x)
            res = opt_fn(x)
            self.assertTrue(same(ref, res))
            self.assertEqual(cnts.frame_count, 2)
            self.assertEqual(cnts.op_count, 18)

    @torch._dynamo.config.patch(enable_trace_contextlib=True)
    @parametrize(
        "Ctx",
        [CustomizedCtxManager, customized_ctx_manager],
        name_fn=lambda x: x.__name__,
    )
    def test_generic_context_manager_with_graph_break(self, Ctx):
        def fn(x):
            with Ctx(True):
                x = x + 1
                if torch.is_grad_enabled():
                    x = x * 2
                torch._dynamo.graph_break()
                x = torch.relu(x)
            return x - 1

        x = torch.rand(2, 3)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(backend=cnts, fullgraph=False)(fn)

        with torch.no_grad():
            ref = fn(x)
            res = opt_fn(x)
            self.assertTrue(same(ref, res))
            if Ctx is CustomizedCtxManager:
                self.assertEqual(cnts.frame_count, 2)
                self.assertEqual(cnts.op_count, 2)

        with torch.enable_grad():
            ref = fn(x)
            res = opt_fn(x)
            self.assertTrue(same(ref, res))
            if Ctx is CustomizedCtxManager:
                self.assertEqual(cnts.frame_count, 4)
                self.assertEqual(cnts.op_count, 4)

    @torch._dynamo.config.patch(enable_trace_contextlib=True)
    @parametrize(
        "Ctx",
        [CustomizedCtxManager, customized_ctx_manager],
        name_fn=lambda x: x.__name__,
    )
    def test_nested_generic_context_manager_with_graph_break(self, Ctx):
        def fn(x):
            with Ctx(True):
                x = x + 1
                if torch.is_grad_enabled():
                    x = x * 2
                with Ctx(False):
                    if torch.is_grad_enabled():
                        x = x - 3
                    torch._dynamo.graph_break()
                    x = x * 1.5
                x = torch.relu(x)
            return x - 1

        x = torch.rand(2, 3)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(backend=cnts, fullgraph=False)(fn)

        with torch.no_grad():
            ref = fn(x)
            res = opt_fn(x)
            self.assertTrue(same(ref, res))
            if Ctx is CustomizedCtxManager:
                self.assertEqual(cnts.frame_count, 4)
                self.assertEqual(cnts.op_count, 4)

        torch._dynamo.reset()
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=False)

        with torch.enable_grad():
            ref = fn(x)
            res = opt_fn(x)
            self.assertTrue(same(ref, res))
            if Ctx is CustomizedCtxManager:
                self.assertEqual(cnts.frame_count, 4)
                self.assertEqual(cnts.op_count, 4)

    def test_graph_break_inlining_grad(self):
        def gn(z):
            with torch.no_grad():
                torch._dynamo.graph_break()
                return torch.sin(z)

        def fn(x, y, z):
            a = torch.mm(x, y)
            z = gn(z)
            return a

        torch._dynamo.reset()
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=False)
        x = torch.randn(4, 4, requires_grad=True)
        y = torch.randn(4, 4, requires_grad=True)
        z = torch.randn(4)
        opt_fn(x, y, z).sum().backward()

        self.assertEqual(cnts.frame_count, 2)

    def _graph_break_inlining_autocast_test_helper(self, device):
        def gn(x, y):
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                z = torch.mm(x, y)
                torch._dynamo.graph_break()
                return torch.sin(z)

        def fn(x, y):
            z = torch.mm(x, y)
            z = z + gn(x, y)
            return z

        x = torch.rand(3, 3).to(device)
        y = torch.rand(3, 3).to(device)
        opt_fn = torch.compile(backend="eager")(fn)
        ref = fn(x, y)
        res = opt_fn(x, y)
        self.assertEqual(ref, res)

    def test_graph_break_inlining_autocast(self):
        for device in ["cuda", "cpu", "xpu"]:
            if device == "cuda" and not (
                torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            ):
                continue
            if device == "xpu" and not (
                torch.xpu.is_available() and torch.xpu.is_bf16_supported()
            ):
                continue
            self._graph_break_inlining_autocast_test_helper(device)

    def test_disable_saved_tensors_hooks(self):
        def fn(z):
            @torch.autograd.graph.disable_saved_tensors_hooks("This is not supported")
            def f(x, y):
                return x + y

            x, y = (
                torch.ones(
                    1,
                ),
                torch.zeros(
                    1,
                ),
            )
            return f(x, y)

        eager = EagerAndRecordGraphs()
        torch.compile(fn, backend=eager, fullgraph=True)(torch.randn(()))

        graph = eager.graphs[0]
        actual = normalize_gm(graph.print_readable(False))

        self.assertExpectedInline(
            actual,
            """\
class GraphModule(torch.nn.Module):
    def forward(self):
        _saved_tensors_hooks_disable = torch._C._autograd._saved_tensors_hooks_disable('This is not supported');  _saved_tensors_hooks_disable = None

        ones: "f32[1]" = torch.ones(1)

        zeros: "f32[1]" = torch.zeros(1)

        add: "f32[1]" = ones + zeros;  ones = zeros = None

        _saved_tensors_hooks_enable = torch._C._autograd._saved_tensors_hooks_enable();  _saved_tensors_hooks_enable = None
        return (add,)
""",
        )

    def test_disable_saved_tensors_hooks_prev_disabled(self):
        def fn(z):
            @torch.autograd.graph.disable_saved_tensors_hooks("This is not supported")
            def f(x, y):
                return x + y

            x, y = (
                torch.ones(
                    1,
                ),
                torch.zeros(
                    1,
                ),
            )
            return f(x, y)

        eager = EagerAndRecordGraphs()
        with torch.autograd.graph.disable_saved_tensors_hooks(
            "Previously disabled message"
        ):
            torch.compile(fn, backend=eager, fullgraph=True)(torch.randn(()))

        graph = eager.graphs[0]
        actual = normalize_gm(graph.print_readable(False))

        self.assertExpectedInline(
            actual,
            """\
class GraphModule(torch.nn.Module):
    def forward(self):
        _saved_tensors_hooks_disable = torch._C._autograd._saved_tensors_hooks_disable('This is not supported');  _saved_tensors_hooks_disable = None

        ones: "f32[1]" = torch.ones(1)

        zeros: "f32[1]" = torch.zeros(1)

        add: "f32[1]" = ones + zeros;  ones = zeros = None

        _saved_tensors_hooks_disable_1 = torch._C._autograd._saved_tensors_hooks_disable('Previously disabled message');  _saved_tensors_hooks_disable_1 = None
        return (add,)
""",
        )

    def test_disable_saved_tensors_hooks_prev_disabled_nested(self):
        def fn(z):
            @torch.autograd.graph.disable_saved_tensors_hooks("This is not supported")
            def f(x, y):
                @torch.autograd.graph.disable_saved_tensors_hooks(
                    "This is not supported inner"
                )
                def inner_fn(x, y):
                    return x + y

                return inner_fn(x, y) + x

            x, y = (
                torch.ones(
                    1,
                ),
                torch.zeros(
                    1,
                ),
            )
            return f(x, y)

        eager = EagerAndRecordGraphs()
        with torch.autograd.graph.disable_saved_tensors_hooks(
            "Previously disabled message"
        ):
            torch.compile(fn, backend=eager, fullgraph=True)(torch.randn(()))

        graph = eager.graphs[0]
        actual = normalize_gm(graph.print_readable(False))

        self.assertExpectedInline(
            actual,
            """\
class GraphModule(torch.nn.Module):
    def forward(self):
        _saved_tensors_hooks_disable = torch._C._autograd._saved_tensors_hooks_disable('This is not supported');  _saved_tensors_hooks_disable = None

        ones: "f32[1]" = torch.ones(1)

        zeros: "f32[1]" = torch.zeros(1)

        _saved_tensors_hooks_disable_1 = torch._C._autograd._saved_tensors_hooks_disable('This is not supported inner');  _saved_tensors_hooks_disable_1 = None

        add: "f32[1]" = ones + zeros;  zeros = None

        _saved_tensors_hooks_disable_2 = torch._C._autograd._saved_tensors_hooks_disable('This is not supported');  _saved_tensors_hooks_disable_2 = None

        add_1: "f32[1]" = add + ones;  add = ones = None

        _saved_tensors_hooks_disable_3 = torch._C._autograd._saved_tensors_hooks_disable('Previously disabled message');  _saved_tensors_hooks_disable_3 = None
        return (add_1,)
""",
        )

    def test_disable_saved_tensors_hooks_graph_break(self):
        def fn(x):
            with torch.autograd.graph.disable_saved_tensors_hooks(
                "This is not supported"
            ):
                y = x + 1
                torch._dynamo.graph_break()
                return y * 2

        eager = EagerAndRecordGraphs()
        torch.compile(fn, backend=eager, fullgraph=False)(torch.randn(()))

        def check_graph(actual, expected):
            self.assertExpectedInline(actual, expected)

        graph = eager.graphs[0]
        actual = normalize_gm(graph.print_readable(False))
        self.assertExpectedInline(
            actual,
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[]"):
        l_x_ = L_x_

        _saved_tensors_hooks_disable = torch._C._autograd._saved_tensors_hooks_disable('This is not supported');  _saved_tensors_hooks_disable = None

        add: "f32[]" = l_x_ + 1;  l_x_ = None

        _saved_tensors_hooks_enable = torch._C._autograd._saved_tensors_hooks_enable();  _saved_tensors_hooks_enable = None
        return (add,)
""",
        )

        graph = eager.graphs[1]
        actual = normalize_gm(graph.print_readable(False))
        self.assertExpectedInline(
            actual,
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_y_: "f32[]"):
        l_y_ = L_y_

        _saved_tensors_hooks_disable = torch._C._autograd._saved_tensors_hooks_disable('This is not supported');  _saved_tensors_hooks_disable = None

        mul: "f32[]" = l_y_ * 2;  l_y_ = None

        _saved_tensors_hooks_enable = torch._C._autograd._saved_tensors_hooks_enable();  _saved_tensors_hooks_enable = None
        return (mul,)
""",
        )

    def test__saved_tensors_hooks_disable(self):
        def fn(x):
            y = x + 1
            torch._C._autograd._saved_tensors_hooks_disable("This is not supported")
            y *= 2
            torch._C._autograd._saved_tensors_hooks_enable()
            return y

        eager = EagerAndRecordGraphs()
        torch.compile(fn, backend=eager, fullgraph=True)(torch.randn(()))
        graph = eager.graphs[0]
        actual = normalize_gm(graph.print_readable(False))
        self.assertExpectedInline(
            actual,
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[]"):
        l_x_ = L_x_

        add: "f32[]" = l_x_ + 1;  l_x_ = None

        _saved_tensors_hooks_disable = torch._C._autograd._saved_tensors_hooks_disable('This is not supported');  _saved_tensors_hooks_disable = None

        add *= 2;  imul: "f32[]" = add;  add = None

        _saved_tensors_hooks_enable = torch._C._autograd._saved_tensors_hooks_enable();  _saved_tensors_hooks_enable = None
        return (imul,)
""",
        )

    def test_context_wrapping_grad_mode_decorator(self):
        ctx_wrappers = [(torch.enable_grad, True), (torch.no_grad, False)]
        for call in [True, False]:
            for i in range(2):
                torch._dynamo.reset()

                ctx_wrapper, _ = ctx_wrappers[i]
                ctx_wrapper_inverse, mode_inverse = ctx_wrappers[(i + 1) % 2]

                def fn(x):
                    def inner_func(x):
                        return x.sin()

                    with ctx_wrapper_inverse():
                        if call:
                            inner_func = ctx_wrapper()(inner_func)
                        else:
                            inner_func = ctx_wrapper(inner_func)

                        # Calling no_grad or enabled_grad should not mutate global state
                        assert torch.is_grad_enabled() == mode_inverse  # noqa: S101

                    with ctx_wrapper_inverse():
                        return inner_func(x)

                x = torch.zeros(10, requires_grad=True)
                opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
                self.assertEqual(fn(x), opt_fn(x))
                self.assertEqual(fn(x).requires_grad, opt_fn(x).requires_grad)

    def test_context_wrapping_grad_mode_nested_function_decorator(self):
        ctx_wrappers = [(torch.enable_grad, True), (torch.no_grad, False)]

        for call in [True, False]:
            for i in range(2):
                torch._dynamo.reset()

                ctx_wrapper, _ = ctx_wrappers[i]
                ctx_wrapper_inverse, mode_inverse = ctx_wrappers[(i + 1) % 2]

                def fn(x):
                    with ctx_wrapper_inverse():
                        if call:

                            @ctx_wrapper()
                            def inner_func(x):
                                return x.sin()

                        else:

                            @ctx_wrapper
                            def inner_func(x):
                                return x.sin()

                        # Calling no_grad or enabled_grad should not mutate global state
                        assert torch.is_grad_enabled() == mode_inverse  # noqa: S101

                    with ctx_wrapper_inverse():
                        return inner_func(x)

                x = torch.zeros(10, requires_grad=True)
                opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
                self.assertEqual(fn(x), opt_fn(x))
                self.assertEqual(fn(x).requires_grad, opt_fn(x).requires_grad)

    def test_context_wrapping_set_grad_enabled_nested_function(self):
        modes = [True, False]
        for decorator in [True, False]:
            for i in range(2):
                torch._dynamo.reset()

                mode = modes[i]
                mode_inverse = modes[(i + 1) % 2]

                def fn(x):
                    with torch.set_grad_enabled(mode_inverse):
                        if decorator:

                            @torch.set_grad_enabled(mode)
                            def inner_func(x):
                                return x.sin()

                        else:

                            def inner_func(x):
                                return x.sin()

                            inner_func = torch.set_grad_enabled(mode)(inner_func)

                        # Consuming set_grad_enabled by calling it on a function
                        # should not mutate global state
                        assert torch.is_grad_enabled() == mode_inverse  # noqa: S101

                    with torch.set_grad_enabled(mode_inverse):
                        return inner_func(x)

            x = torch.zeros(10, requires_grad=True)
            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(fn(x), opt_fn(x))
            self.assertEqual(fn(x).requires_grad, opt_fn(x).requires_grad)

    def test_inactive_context_graph_break_local(self):
        def fn(x):
            x = x + 1
            ctx = torch.set_grad_enabled(True)
            torch._dynamo.graph_break()
            with ctx:
                x = x + 1
            return x

        x = torch.zeros(10, requires_grad=False)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        self.assertEqual(fn(x), opt_fn(x))
        self.assertEqual(fn(x).requires_grad, opt_fn(x).requires_grad)
        self.assertEqual(cnts.frame_count, 2)

    def test_inactive_context_graph_break_local_nullctx(self):
        import contextlib

        # test with context manager that results in None target_values
        def fn(x):
            x = x + 1
            ctx = contextlib.nullcontext()
            torch._dynamo.graph_break()
            with ctx:
                x = x + 1
            return x

        x = torch.zeros(10, requires_grad=False)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        self.assertEqual(fn(x), opt_fn(x))
        self.assertEqual(fn(x).requires_grad, opt_fn(x).requires_grad)
        self.assertEqual(cnts.frame_count, 2)

    def test_inactive_context_graph_break_local_nullctx2(self):
        import contextlib

        # test with nullcontext where graph break happens
        # in an inlined function that returns something
        def gn():
            torch._dynamo.graph_break()
            return [0, 1, 2]

        def fn(x):
            x = x + 1
            ctx = contextlib.nullcontext()
            lst = gn()
            with ctx:
                x = x + lst[1]
            return x

        x = torch.zeros(10, requires_grad=False)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        self.assertEqual(fn(x), opt_fn(x))
        self.assertEqual(fn(x).requires_grad, opt_fn(x).requires_grad)
        self.assertEqual(cnts.frame_count, 2)

    def test_inactive_context_graph_break_stack(self):
        def gn(ctx):
            torch._dynamo.graph_break()
            return ctx

        def fn(x):
            x = x + 1
            ctx = gn(torch.set_grad_enabled(True))
            # we expect a graph break on next line as well
            with ctx:
                x = x + 1
            return x

        x = torch.zeros(10, requires_grad=False)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        self.assertEqual(fn(x), opt_fn(x))
        self.assertEqual(fn(x).requires_grad, opt_fn(x).requires_grad)

    def test_inactive_context_graph_break_stack2(self):
        def gn(x, ctx, y, z, dummy):
            with ctx:
                return x * y * z

        def fn(x):
            x = x + 1
            x = gn(x, torch.set_grad_enabled(True), 2, 3, torch._dynamo.graph_break())
            return x

        x = torch.zeros(10, requires_grad=False)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        self.assertEqual(fn(x), opt_fn(x))
        self.assertEqual(fn(x).requires_grad, opt_fn(x).requires_grad)
        self.assertEqual(cnts.frame_count, 2)

    def test_sdpa_kernel_ctx_manager1(self):
        modified_backend_state = [torch.nn.attention.SDPBackend.MATH]

        @torch._dynamo.allow_in_graph
        def check_backend_state_is_modified():
            self.assertEqual(
                torch.nn.attention._cur_sdpa_kernel_backends(), modified_backend_state
            )

        def f(x):
            with torch.nn.attention.sdpa_kernel(
                # pyre-fixme[16]: Module `torch.nn.attention` has no attribute `SDPBackend`.
                [torch.nn.attention.SDPBackend.MATH]
            ):
                output = torch.nn.functional.scaled_dot_product_attention(x, x, x).to(
                    torch.float32
                )
                check_backend_state_is_modified()

            return output

        opt_f = torch.compile(f, backend="eager", fullgraph=True)
        opt_f(torch.randn(2, 2, 2, 2).to(dtype=torch.float16))

    def test_sdpa_kernel_ctx_manager2(self):
        original_backend_state = set(torch.nn.attention._cur_sdpa_kernel_backends())
        modified_backend_state = [torch.nn.attention.SDPBackend.MATH]

        @torch._dynamo.allow_in_graph
        def check_backend_state_is_original():
            self.assertEqual(
                set(torch.nn.attention._cur_sdpa_kernel_backends()),
                original_backend_state,
            )

        @torch._dynamo.allow_in_graph
        def check_backend_state_is_modified():
            self.assertEqual(
                torch.nn.attention._cur_sdpa_kernel_backends(), modified_backend_state
            )

        def g(x):
            torch._dynamo.graph_break()
            output = torch.nn.functional.scaled_dot_product_attention(x, x, x).to(
                torch.float32
            )
            check_backend_state_is_modified()
            return output

        def f(x):
            check_backend_state_is_original()
            with torch.nn.attention.sdpa_kernel(
                # pyre-fixme[16]: Module `torch.nn.attention` has no attribute `SDPBackend`.
                [torch.nn.attention.SDPBackend.MATH]
            ):
                output1 = torch.nn.functional.scaled_dot_product_attention(x, x, x).to(
                    torch.float32
                )
                check_backend_state_is_modified()

                # graph break
                output2 = g(x)

                output3 = torch.nn.functional.scaled_dot_product_attention(x, x, x).to(
                    torch.float32
                )
                check_backend_state_is_modified()

            check_backend_state_is_original()

            return output1 + output2 + output3

        cnts = torch._dynamo.testing.CompileCounter()
        opt_f = torch.compile(f, backend=cnts)
        opt_f(torch.randn(2, 2, 2, 2).to(dtype=torch.float16))
        self.assertEqual(cnts.frame_count, 2)

    # test sdpa_kernel graph break with 2 arguments
    def test_sdpa_kernel_ctx_manager3(self):
        modified_backend_state = {
            torch.nn.attention.SDPBackend.MATH,
            torch.nn.attention.SDPBackend.FLASH_ATTENTION,
        }

        @torch._dynamo.allow_in_graph
        def check_backend_state_is_modified():
            self.assertEqual(
                set(torch.nn.attention._cur_sdpa_kernel_backends()),
                modified_backend_state,
            )

        def f(x):
            with torch.nn.attention.sdpa_kernel(
                # pyre-fixme[16]: Module `torch.nn.attention` has no attribute `SDPBackend`.
                [
                    torch.nn.attention.SDPBackend.MATH,
                    torch.nn.attention.SDPBackend.FLASH_ATTENTION,
                ]
            ):
                # FLASH_ATTENTION may not be supported, but we're not actually
                # doing any sdpa
                x = x + 1
                torch._dynamo.graph_break()
                check_backend_state_is_modified()
                x = x + 1

            return x

        opt_f = torch.compile(f, backend="eager")
        opt_f(torch.randn(2, 2))

    # Regression test to make sure dynamo won't crash on these kwargs.
    def test_sdpa_kernel_ctx_manager_kwargs(self):
        backends = [torch.nn.attention.SDPBackend.MATH]

        @torch._dynamo.allow_in_graph
        def check_backend_state_is_modified():
            self.assertEqual(
                set(torch.nn.attention._cur_sdpa_kernel_backends()),
                set(backends),
            )

        def f(x):
            with torch.nn.attention.sdpa_kernel(backends=backends, set_priority=True):
                x = x + 1
                check_backend_state_is_modified()
                x = x + 1

            return x

        opt_f = torch.compile(f, backend="eager")
        opt_f(torch.randn(2, 2))

    # Regression test to make sure dynamo won't graph break on calling functions
    # decorated with special context manager.
    def test_sdpa_kernel_ctx_manager_as_decorator(self):
        SDPA_BACKEND_PRIORITY = [
            torch.nn.attention.SDPBackend.MATH,
            torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
            torch.nn.attention.SDPBackend.FLASH_ATTENTION,
        ]

        @torch.nn.attention.sdpa_kernel(
            backends=SDPA_BACKEND_PRIORITY, set_priority=True
        )
        def scaled_dot_product_attention(q, k, v, *args, **kwargs):
            return torch.nn.functional.scaled_dot_product_attention(
                q, k, v, *args, **kwargs
            )

        def f(x):
            return scaled_dot_product_attention(x, x, x)

        opt_f = torch.compile(f, backend="eager", fullgraph=True)
        x = torch.rand(16, 16, 64, 256, dtype=torch.float16)
        ref = f(x)
        res = opt_f(x)

        self.assertEqual(ref, res)

    # Regression test to make sure the value of set_priority is used correctly.
    def test_sdpa_kernel_ctx_manager_set_priority(self):
        backends = [torch.nn.attention.SDPBackend.MATH]
        default_priority = torch._C._get_sdp_priority_order()

        @torch._dynamo.allow_in_graph
        def check_backend_priority(changed: bool):
            self.assertEqual(
                changed,
                torch._C._get_sdp_priority_order() != default_priority,
            )

        def f(x):
            with torch.nn.attention.sdpa_kernel(backends=backends, set_priority=True):
                x = x + 1
                check_backend_priority(changed=True)
                x = x + 1

            with torch.nn.attention.sdpa_kernel(backends=backends, set_priority=False):
                x = x + 1
                check_backend_priority(changed=False)
                x = x + 1

            return x

        opt_f = torch.compile(f, backend="eager")
        opt_f(torch.randn(2, 2))

    def test_torch_profiler_use_after_with_block(self):
        counters.clear()

        def fn(x):
            with torch.profiler.profile() as p:
                pass
            p.profiler.kineto_results.experimental_event_tree()
            return x + 1

        opt_fn = torch.compile(fn, backend="eager")
        x = torch.ones(1)
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(len(counters["graph_break"]), 1)

    def test_311_resume_block_keyerror(self):
        # https://github.com/pytorch/pytorch/issues/162313
        flag = True

        def fn(x):
            x = x + 1
            torch._dynamo.graph_break()
            x = x + 2
            if flag:
                with torch.no_grad():
                    torch._dynamo.graph_break()
                x = x + 4
            else:
                with torch.no_grad():
                    torch._dynamo.graph_break()
                x = x + 8
            return x + 16

        inp = torch.ones(3)
        opt_fn = torch.compile(fn, backend="eager")
        self.assertEqual(fn(inp), opt_fn(inp))
        flag = False
        self.assertEqual(fn(inp), opt_fn(inp))

    def test_311_resume_block_keyerror2(self):
        # https://github.com/pytorch/pytorch/issues/166176
        def fn(x):
            torch._dynamo.graph_break()
            with torch.no_grad():
                with torch.no_grad():
                    torch._dynamo.graph_break()
            return x + 1

        inp = torch.ones(3)
        opt_fn = torch.compile(fn, backend="eager")
        self.assertEqual(fn(inp), opt_fn(inp))

    def test_store_attr_on_function(self):
        # setattr on a function object is traced as a generic attribute
        # mutation and replayed at runtime -- no graph break.
        def dummy():
            pass

        def fn(x):
            x = x + 2
            with torch.no_grad():
                dummy.attr1 = x
            return x + 4

        inp = torch.ones(3)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        # Check the compiled run applied the mutation before the eager run
        # below overwrites dummy.attr1.
        compiled_res = opt_fn(inp)
        self.assertEqual(dummy.attr1, inp + 2)
        self.assertEqual(fn(inp), compiled_res)

    @parametrize("gb", (True, False))
    def test_functorch_low_level(self, gb):
        def f(x, gb):
            level = torch._C._functorch._grad_increment_nesting()
            torch._C._functorch.set_inplace_requires_grad_allowed(True)
            torch._functorch.eager_transforms._set_tensor_requires_grad(x)
            if gb:
                torch._dynamo.graph_break()
            torch._C._functorch.set_inplace_requires_grad_allowed(False)
            torch._C._functorch._grad_decrement_nesting()
            return x + level

        prev_inplace = torch._C._functorch.get_inplace_requires_grad_allowed()
        prev_level = torch._C._functorch.maybe_current_level()
        opt_f = torch.compile(f, fullgraph=not gb, backend="eager")
        x = torch.randn(3, 3, requires_grad=False)
        opt_y = opt_f(x, gb)
        self.assertTrue(x.requires_grad)
        y = f(x, gb)
        self.assertEqual(y, opt_y)
        self.assertEqual(torch._C._functorch.maybe_current_level(), prev_level)
        self.assertEqual(
            torch._C._functorch.get_inplace_requires_grad_allowed(), prev_inplace
        )

    @parametrize("gb", (True, False))
    def test_functorch_low_level_jvp(self, gb):
        def f(x, gb):
            level = torch._functorch.predispatch._jvp_increment_nesting()
            if gb:
                torch._dynamo.graph_break()
            depth = torch._C._functorch.get_dynamic_layer_stack_depth()
            torch._functorch.predispatch._jvp_decrement_nesting()
            return x + level + depth

        prev_level = torch._C._functorch.maybe_current_level()
        opt_f = torch.compile(f, fullgraph=not gb, backend="eager")
        x = torch.randn(3, 3)
        opt_y = opt_f(x, gb)
        y = f(x, gb)
        self.assertEqual(y, opt_y)
        self.assertEqual(torch._C._functorch.maybe_current_level(), prev_level)

    def test_retrace_grad(self):
        # Recompile trick doesn't work with dynamic shapes
        if check_dynamic_shape_capture():
            return

        def fn(x):
            return x.sin().sum()

        def wrapper_fn(x):
            return torch.func.grad(fn)(x)

        x = torch.randn(3, 3)
        eager = EagerAndRecordGraphs()
        opt_f = torch.compile(wrapper_fn, backend=eager, fullgraph=True)
        y = wrapper_fn(x)
        opt_y = opt_f(x)
        self.assertEqual(y, opt_y)
        first_graph = normalize_gm(eager.graphs[0].print_readable(False))

        d = {}
        exec(first_graph, globals(), d)
        retraced = torch.compile(d["GraphModule"], backend=eager, fullgraph=True)
        retraced_out = retraced()(x)[0]
        self.assertEqual(y, retraced_out)
        retraced_graph = normalize_gm(eager.graphs[0].print_readable(False))
        self.assertEqual(first_graph, retraced_graph)

    def test_functorch_get_dynamic_layer_stack_depth(self):
        def f(x=None):
            l = torch._C._functorch.get_dynamic_layer_stack_depth()
            if x is not None:
                return x + l
            else:
                return l

        prev_dynamic_layer_stack_depth = (
            torch._C._functorch.get_dynamic_layer_stack_depth()
        )
        opt_f = torch.compile(f, backend="eager", fullgraph=True)
        N = 3
        x = torch.randn(3, 3)
        try:
            for _ in range(N):
                out = f()
                opt_out = opt_f()
                self.assertEqual(out, opt_out)

                out = f(x)
                opt_out = opt_f(x)
                self.assertEqual(out, opt_out)
                torch._C._functorch._grad_increment_nesting()
        finally:
            torch._C._functorch.pop_dynamic_layer_stack_and_undo_to_depth(
                prev_dynamic_layer_stack_depth
            )

    def test_retrace_hessian(self):
        # Recompile trick doesn't work with dynamic shapes
        if check_dynamic_shape_capture():
            return

        def fn(x):
            return x.sin().sum()

        def wrapper_fn(x):
            return torch.func.hessian(fn)(x)

        x = torch.randn(3, 3)
        eager = EagerAndRecordGraphs()
        opt_f = torch.compile(wrapper_fn, backend=eager, fullgraph=True)
        y = wrapper_fn(x)
        opt_y = opt_f(x)
        self.assertEqual(y, opt_y)
        first_graph = normalize_gm(eager.graphs[0].print_readable(False))

        d = {}
        exec(first_graph, globals(), d)
        retraced = torch.compile(d["GraphModule"], backend=eager, fullgraph=True)
        retraced_out = retraced()(x)[0]
        self.assertEqual(y, retraced_out)
        retraced_graph = normalize_gm(eager.graphs[0].print_readable(False))
        self.assertEqual(first_graph, retraced_graph)

    def test_retrace_vmap(self):
        # Recompile trick doesn't work with dynamic shapes
        if check_dynamic_shape_capture():
            return

        def fn(x):
            return x.sin()

        def wrapper_fn(x):
            return torch.func.vmap(fn)(x)

        x = torch.randn(3, 3)
        eager = EagerAndRecordGraphs()
        opt_f = torch.compile(wrapper_fn, backend=eager, fullgraph=True)
        y = wrapper_fn(x)
        opt_y = opt_f(x)
        self.assertEqual(y, opt_y)
        first_graph = normalize_gm(eager.graphs[0].print_readable(False))

        d = {}
        exec(first_graph, globals(), d)
        retraced = torch.compile(d["GraphModule"], backend=eager, fullgraph=True)
        retraced_out = retraced()(x)[0]
        self.assertEqual(y, retraced_out)
        retraced_graph = normalize_gm(eager.graphs[0].print_readable(False))
        self.assertEqual(first_graph, retraced_graph)

    def test_retrace_vjp(self):
        # Recompile trick doesn't work with dynamic shapes
        if check_dynamic_shape_capture():
            return

        def fn(x):
            return x.sin()

        def wrapper_fn(x):
            return torch.func.vjp(fn, x)

        x = torch.randn(3, 3)
        eager = EagerAndRecordGraphs()
        opt_f = torch.compile(wrapper_fn, backend=eager, fullgraph=True)
        y, _ = wrapper_fn(x)
        opt_y, _ = opt_f(x)
        self.assertEqual(y, opt_y)
        first_graph = normalize_gm(eager.graphs[0].print_readable(False))

        d = {}
        exec(first_graph, globals(), d)
        retraced = torch.compile(d["GraphModule"], backend=eager, fullgraph=True)
        retraced_out = retraced()(x)[0]
        self.assertEqual(y, retraced_out)
        retraced_graph = normalize_gm(eager.graphs[0].print_readable(False))
        self.assertEqual(first_graph, retraced_graph)

    def test_retrace_jvp(self):
        # Recompile trick doesn't work with dynamic shapes
        if check_dynamic_shape_capture():
            return

        def fn(x):
            return x.sin()

        def wrapper_fn(x):
            return torch.func.jvp(fn, (x,), (x,))

        x = torch.randn([])
        eager = EagerAndRecordGraphs()
        opt_f = torch.compile(wrapper_fn, backend=eager, fullgraph=True)
        y, _ = wrapper_fn(x)
        opt_y, _ = opt_f(x)
        self.assertEqual(y, opt_y)
        first_graph = normalize_gm(eager.graphs[0].print_readable(False))

        d = {}
        exec(first_graph, globals(), d)
        retraced = torch.compile(d["GraphModule"], backend=eager, fullgraph=True)
        retraced_out = retraced()(x)[0]
        self.assertEqual(y, retraced_out)
        retraced_graph = normalize_gm(eager.graphs[0].print_readable(False))
        self.assertEqual(first_graph, retraced_graph)

    def test_retrace_jacrev(self):
        # Recompile trick doesn't work with dynamic shapes
        if check_dynamic_shape_capture():
            return

        def fn(x):
            return x.sin()

        def wrapper_fn(x):
            return torch.func.jacrev(fn)(x)

        x = torch.randn(3, 3)
        eager = EagerAndRecordGraphs()
        opt_f = torch.compile(wrapper_fn, backend=eager, fullgraph=True)
        y = wrapper_fn(x)
        opt_y = opt_f(x)
        self.assertEqual(y, opt_y)
        first_graph = normalize_gm(eager.graphs[0].print_readable(False))

        d = {}
        exec(first_graph, globals(), d)
        retraced = torch.compile(d["GraphModule"], backend=eager, fullgraph=True)
        retraced_out = retraced()(x)[0]
        self.assertEqual(y, retraced_out)
        retraced_graph = normalize_gm(eager.graphs[0].print_readable(False))
        self.assertEqual(first_graph, retraced_graph)

    def test_retrace_jacfwd(self):
        # Recompile trick doesn't work with dynamic shapes
        if check_dynamic_shape_capture():
            return

        def fn(x):
            return x.sin()

        def wrapper_fn(x):
            return torch.func.jacfwd(fn)(x)

        x = torch.randn(3, 3)
        eager = EagerAndRecordGraphs()
        opt_f = torch.compile(wrapper_fn, backend=eager, fullgraph=True)
        y = wrapper_fn(x)
        opt_y = opt_f(x)
        self.assertEqual(y, opt_y)
        first_graph = normalize_gm(eager.graphs[0].print_readable(False))

        d = {}
        exec(first_graph, globals(), d)
        retraced = torch.compile(d["GraphModule"], backend=eager, fullgraph=True)
        retraced_out = retraced()(x)[0]
        self.assertEqual(y, retraced_out)
        retraced_graph = normalize_gm(eager.graphs[0].print_readable(False))
        self.assertEqual(first_graph, retraced_graph)

    def test_context_wrapping_variable_rejects_dict_target_values(self):
        # target_values must be None or a Sequence; a dict silently iterates
        # only its keys, which is the bug pattern we want to catch early.
        from torch._dynamo.variables.ctx_manager import ContextWrappingVariable

        with self.assertRaisesRegex(
            TypeError,
            "ContextWrappingVariable.target_values must be None or a Sequence",
        ):
            ContextWrappingVariable(target_values={"key": "val"})


class CUDACtxManagerTests(torch._dynamo.test_case.TestCase):
    def test_cuda_use_mem_pool_fx_cse_preserves_distinct_contexts(self):
        from torch._functorch.compile_utils import fx_graph_cse

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        add_a = graph.call_function(torch.ops.aten.add.Tensor, (x, 1))
        add_a.meta["custom"] = {"mempool": 0, "mempool_device": 0}
        add_b = graph.call_function(torch.ops.aten.add.Tensor, (x, 1))
        add_b.meta["custom"] = {"mempool": 1, "mempool_device": 0}
        graph.output((add_a, add_b))

        cse_graph = fx_graph_cse(graph)
        add_nodes = [
            node
            for node in cse_graph.nodes
            if node.op == "call_function" and node.target == torch.ops.aten.add.Tensor
        ]
        self.assertEqual(len(add_nodes), 2)

    def _check_cuda_use_mem_pool(self, backend=None):
        torch.cuda.empty_cache()

        def fn(pool):
            with torch.cuda.use_mem_pool(pool):
                return torch.ones(16, device="cuda") + 1

        pool = torch.cuda.MemPool()
        opt_fn = (
            torch.compile(fn, backend=backend, fullgraph=True)
            if backend is not None
            else torch.compile(fn, backend="inductor", fullgraph=True)
        )
        res = opt_fn(pool)
        torch.cuda.synchronize()
        self.assertEqual(res, torch.full((16,), 2.0, device="cuda"))
        self.assertGreater(len(torch.cuda.memory.memory_snapshot(pool.id)), 0)
        self.assertEqual(pool.use_count(), 1)

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_cuda_use_mem_pool_context_manager(self):
        self._check_cuda_use_mem_pool(backend="eager")

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_cuda_use_mem_pool_decorator(self):
        torch.cuda.empty_cache()
        pool = torch.cuda.MemPool()

        @torch.cuda.use_mem_pool(pool)
        def alloc():
            return torch.ones(16, device="cuda") + 1

        res = torch.compile(lambda: alloc(), backend="eager", fullgraph=True)()
        torch.cuda.synchronize()
        self.assertEqual(res, torch.full((16,), 2.0, device="cuda"))
        self.assertGreater(len(torch.cuda.memory.memory_snapshot(pool.id)), 0)
        self.assertEqual(pool.use_count(), 1)

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_cuda_mem_pool_id(self):
        def fn(pool):
            return pool.id

        pool = torch.cuda.MemPool()
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(pool), pool.id)

    @requires_cuda_and_triton
    def test_cuda_use_mem_pool_context_manager_inductor(self):
        self._check_cuda_use_mem_pool()

    @requires_cuda_and_triton
    def test_cuda_use_mem_pool_cpp_wrapper_unsupported(self):
        def fn(pool):
            with torch.cuda.use_mem_pool(pool):
                return torch.ones(16, device="cuda")

        pool = torch.cuda.MemPool()
        with (
            torch._inductor.config.patch(
                {
                    "cpp_wrapper": True,
                    "triton.autotune_at_compile_time": True,
                    "triton.autotune_with_sample_inputs": True,
                }
            ),
            self.assertRaisesRegex(
                torch._dynamo.exc.BackendCompilerFailed,
                "torch.cuda.use_mem_pool is not supported with C\\+\\+ wrapper codegen",
            ),
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(pool)

    @requires_cuda_and_triton
    def test_cuda_use_mem_pool_realize_at_boundary_inductor(self):
        torch.cuda.empty_cache()

        def fn(pool, inp):
            with torch.cuda.use_mem_pool(pool):
                x = inp + 1
            return x + 1

        pool = torch.cuda.MemPool()
        inp = torch.ones(16, device="cuda")
        res = torch.compile(fn, backend="inductor", fullgraph=True)(pool, inp)
        torch.cuda.synchronize()
        self.assertEqual(res, torch.full((16,), 3.0, device="cuda"))
        self.assertGreater(len(torch.cuda.memory.memory_snapshot(pool.id)), 0)
        self.assertEqual(pool.use_count(), 1)

    @requires_cuda_and_triton
    def test_cuda_use_mem_pool_fallback_alloc_inductor(self):
        torch.cuda.empty_cache()

        def fn(pool, inp):
            with torch.cuda.use_mem_pool(pool):
                return torch.histc(inp, bins=4, min=0, max=4)

        pool = torch.cuda.MemPool()
        inp = torch.arange(16, device="cuda", dtype=torch.float32) % 4
        res = torch.compile(fn, backend="inductor", fullgraph=True)(pool, inp)
        torch.cuda.synchronize()
        self.assertEqual(res, torch.full((4,), 4.0, device="cuda"))
        self.assertGreater(len(torch.cuda.memory.memory_snapshot(pool.id)), 0)
        self.assertEqual(pool.use_count(), 1)

    @requires_cuda_and_triton
    def test_cuda_use_mem_pool_foreach_alloc_inductor(self):
        torch.cuda.empty_cache()

        def fn(pool, xs):
            with torch.cuda.use_mem_pool(pool):
                return torch._foreach_add(xs, 1.0)

        pool = torch.cuda.MemPool()
        xs = [
            torch.ones(64, device="cuda"),
            torch.full((64,), 2.0, device="cuda"),
        ]
        res = torch.compile(fn, backend="inductor", fullgraph=True)(pool, xs)
        torch.cuda.synchronize()
        self.assertEqual(res[0], torch.full((64,), 2.0, device="cuda"))
        self.assertEqual(res[1], torch.full((64,), 3.0, device="cuda"))
        self.assertGreater(len(torch.cuda.memory.memory_snapshot(pool.id)), 0)
        self.assertEqual(pool.use_count(), 1)

    @requires_cuda_and_triton
    def test_cuda_use_mem_pool_forced_extern_multi_template_inductor(self):
        torch.cuda.empty_cache()

        def fn(pool, x, y):
            with torch.cuda.use_mem_pool(pool):
                return x @ y

        pool = torch.cuda.MemPool()
        x = torch.randn(32, 32, device="cuda")
        y = torch.randn(32, 32, device="cuda")
        with torch._inductor.config.patch(
            {
                "test_configs.force_extern_kernel_in_multi_template": True,
                "triton.native_matmul": False,
            }
        ):
            res = torch.compile(
                fn,
                backend="inductor",
                mode="max-autotune-no-cudagraphs",
                fullgraph=True,
            )(pool, x, y)
        torch.cuda.synchronize()
        self.assertEqual(res, x @ y, atol=1e-4, rtol=1e-4)
        self.assertGreater(len(torch.cuda.memory.memory_snapshot(pool.id)), 0)
        self.assertEqual(pool.use_count(), 1)

    @requires_cuda_and_triton
    def test_cuda_use_mem_pool_nested_inductor(self):
        torch.cuda.empty_cache()

        def fn(outer_pool, inner_pool, inp):
            with torch.cuda.use_mem_pool(outer_pool):
                outer = inp + 1
                with torch.cuda.use_mem_pool(inner_pool):
                    inner = inp + 2
                outer = outer + 3
            return outer, inner

        outer_pool = torch.cuda.MemPool()
        inner_pool = torch.cuda.MemPool()
        inp = torch.ones(16, device="cuda")
        outer, inner = torch.compile(fn, backend="inductor", fullgraph=True)(
            outer_pool, inner_pool, inp
        )
        torch.cuda.synchronize()
        self.assertEqual(outer, torch.full((16,), 5.0, device="cuda"))
        self.assertEqual(inner, torch.full((16,), 3.0, device="cuda"))
        self.assertGreater(len(torch.cuda.memory.memory_snapshot(outer_pool.id)), 0)
        self.assertGreater(len(torch.cuda.memory.memory_snapshot(inner_pool.id)), 0)
        self.assertEqual(outer_pool.use_count(), 1)
        self.assertEqual(inner_pool.use_count(), 1)

    @requires_cuda_and_triton
    def test_cuda_use_mem_pool_distinct_pools_not_cse_inductor(self):
        torch.cuda.empty_cache()

        def fn(pool_a, pool_b, inp):
            with torch.cuda.use_mem_pool(pool_a):
                a = inp + 1
            with torch.cuda.use_mem_pool(pool_b):
                b = inp + 1
            return a + b

        pool_a = torch.cuda.MemPool()
        pool_b = torch.cuda.MemPool()
        inp = torch.ones(16, device="cuda")
        res = torch.compile(fn, backend="inductor", fullgraph=True)(pool_a, pool_b, inp)
        torch.cuda.synchronize()
        self.assertEqual(res, torch.full((16,), 4.0, device="cuda"))
        self.assertGreater(len(torch.cuda.memory.memory_snapshot(pool_a.id)), 0)
        self.assertGreater(len(torch.cuda.memory.memory_snapshot(pool_b.id)), 0)
        self.assertEqual(pool_a.use_count(), 1)
        self.assertEqual(pool_b.use_count(), 1)

    @requires_cuda_and_triton
    def test_cuda_use_mem_pool_reduce_overhead_cudagraph_asserts_inductor(self):
        torch.cuda.empty_cache()

        def fn(pool, x, w):
            with torch.cuda.use_mem_pool(pool):
                return (x @ w).relu()

        pool = torch.cuda.MemPool()
        x = torch.randn(64, 64, device="cuda")
        w = torch.randn(64, 64, device="cuda")
        with torch._inductor.config.patch({"triton.slow_path_cudagraph_asserts": True}):
            opt_fn = torch.compile(
                fn, backend="inductor", mode="reduce-overhead", fullgraph=True
            )
            res = opt_fn(pool, x, w)
            res_second = opt_fn(pool, x, w)
        torch.cuda.synchronize()
        self.assertEqual(res, (x @ w).relu(), atol=1e-4, rtol=1e-4)
        self.assertEqual(res_second, res)
        self.assertGreater(len(torch.cuda.memory.memory_snapshot(pool.id)), 0)
        self.assertEqual(pool.use_count(), 1)

    @requires_cuda_and_triton
    def test_cuda_use_mem_pool_stream_order_inductor(self):
        from torch._inductor.utils import run_and_get_code

        torch.cuda.empty_cache()

        def pool_outer(pool, stream, inp):
            with torch.cuda.use_mem_pool(pool):
                with torch.cuda.stream(stream):
                    return inp + 1

        def stream_outer(pool, stream, inp):
            with torch.cuda.stream(stream):
                with torch.cuda.use_mem_pool(pool):
                    return inp + 2

        inp = torch.ones(16, device="cuda")
        stream = torch.cuda.Stream()
        for fn in (pool_outer, stream_outer):
            with self.subTest(fn=fn.__name__):
                pool = torch.cuda.MemPool()
                expected = fn(pool, stream, inp)
                actual, source_codes = run_and_get_code(
                    torch.compile(fn, backend="inductor", fullgraph=True),
                    pool,
                    stream,
                    inp,
                )
                torch.cuda.synchronize()
                self.assertEqual(actual, expected)
                self.assertGreater(len(torch.cuda.memory.memory_snapshot(pool.id)), 0)
                self.assertEqual(pool.use_count(), 1)

                source = "\n".join(source_codes)
                # The compiled wrapper deliberately normalizes to pool-outer,
                # stream-inner ordering so allocators with set_context/pop_context
                # side effects see a consistent pool lifetime.
                mempool_enter = source.index("with torch.cuda.use_mem_pool(")
                stream_enter = source.index("with stream")
                self.assertLess(mempool_enter, stream_enter)

    @requires_cuda_and_triton
    @unittest.skipIf(torch.cuda.device_count() < 2, "requires multiple cuda devices")
    def test_cuda_use_mem_pool_device_none_resolves_at_entry_inductor(self):
        torch.cuda.empty_cache()

        def fn(pool):
            with torch.cuda.use_mem_pool(pool):
                return torch.ones(16, device="cuda:0")

        with torch.cuda.device(1):
            pool = torch.cuda.MemPool()
            res = torch.compile(fn, backend="inductor", fullgraph=True)(pool)
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        self.assertEqual(res, torch.ones(16, device="cuda:0"))
        self.assertEqual(len(torch.cuda.memory.memory_snapshot(pool.id)), 0)
        self.assertEqual(pool.use_count(), 1)

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_cuda_use_mem_pool_invalid_signatures(self):
        pool = torch.cuda.MemPool()

        def missing(_pool):
            with torch.cuda.use_mem_pool():
                return torch.ones(1, device="cuda")

        def too_many(pool):
            with torch.cuda.use_mem_pool(pool, None, None):
                return torch.ones(1, device="cuda")

        def unexpected_kwarg(pool):
            with torch.cuda.use_mem_pool(pool, foo=None):
                return torch.ones(1, device="cuda")

        def duplicate_pool(pool):
            with torch.cuda.use_mem_pool(pool, pool=pool):
                return torch.ones(1, device="cuda")

        def duplicate_device(pool):
            with torch.cuda.use_mem_pool(pool, None, device=None):
                return torch.ones(1, device="cuda")

        cases = [
            (missing, "missing 1 required positional argument: 'pool'"),
            (
                too_many,
                "takes from 1 to 2 positional arguments but 3 were given",
            ),
            (unexpected_kwarg, "unexpected keyword argument 'foo'"),
            (duplicate_pool, "multiple values for argument 'pool'"),
            (duplicate_device, "multiple values for argument 'device'"),
        ]
        for fn, msg in cases:
            with (
                self.subTest(msg=msg),
                self.assertRaisesRegex(torch._dynamo.exc.Unsupported, msg),
            ):
                torch.compile(fn, backend="eager", fullgraph=True)(pool)

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_cuda_stream_context_manager1(self):
        def fn(x):
            s = torch.cuda.Stream()
            x = torch.mul(x, 5)
            x = torch.add(x, 2)
            current_stream = torch.cuda.current_stream()
            s.wait_stream(current_stream)
            with torch.cuda.stream(s):
                x = torch.relu(x)
            current_stream.wait_stream(s)
            x = torch.add(x, 1)
            x = torch.cos(x)
            return x

        x = torch.randn((2, 2), device="cuda")
        ref = fn(x)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 1)
        self.assertExpectedInline(str(cnts.op_count), """9""")

    @unittest.expectedFailure  # https://github.com/pytorch/pytorch/issues/118204
    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_cuda_stream_across_graph_break(self):
        def fn(x):
            s = torch.cuda.Stream()
            x = torch.mul(x, 5)
            x = torch.add(x, 2)

            print("foo")

            tcs = torch.cuda.stream(s)
            current_stream = torch.cuda.current_stream()
            s.wait_stream(current_stream)

            with tcs:
                x = torch.relu(x)

            current_stream.wait_stream(s)
            x = torch.add(x, 1)
            x = torch.cos(x)
            return x

        x = torch.randn((2, 2), device="cuda")
        ref = fn(x)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 9)

    @unittest.expectedFailure  # https://github.com/pytorch/pytorch/issues/118204
    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_cuda_stream_context_manager2(self):
        def fn(x, s):
            x = torch.mul(x, 5)
            x = torch.add(x, 2)

            current_stream = torch.cuda.current_stream()
            s.wait_stream(current_stream)

            with torch.cuda.stream(s):
                x = torch.relu(x)

            current_stream.wait_stream(s)
            with torch.cuda.stream(current_stream):
                x = torch.relu(x)

            s2 = torch.cuda.Stream()
            s2.wait_stream(current_stream)
            with torch.cuda.stream(s2):
                x = torch.relu(x)

            current_stream.wait_stream(s2)
            x = torch.add(x, 1)
            x = torch.cos(x)
            return x

        x = torch.randn((2, 2), device="cuda")
        s = torch.cuda.Stream()
        ref = fn(x, s)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        res = opt_fn(x, s)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 18)

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_cuda_stream_method(self):
        def fn(x):
            x = torch.mul(x, 1)
            x = torch.add(x, 2)

            new_stream = torch.cuda.Stream()
            cur_stream = torch.cuda.current_stream()
            new_stream.wait_stream(cur_stream)

            with torch.cuda.stream(new_stream):
                x = torch.sin(x)
                x = torch.add(x, 3)

            cur_stream.wait_stream(new_stream)

            x = torch.add(x, 4)
            cur_stream.query()
            cur_stream.synchronize()

            with torch.cuda.stream(new_stream):
                x = torch.add(x, 5)
            new_stream.synchronize()

            x = torch.relu(x)
            x = torch.cos(x)
            return x

        x = torch.randn((2, 2), device="cuda")
        ref = fn(x)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 1)
        self.assertExpectedInline(str(cnts.op_count), """15""")

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_cuda_stream_compared_with_constant(self):
        def fn(x):
            x = torch.mul(x, 1)
            x = torch.add(x, 2)

            cur_stream = torch.cuda.current_stream()
            if cur_stream is not None:
                return x + 1
            return x - 1

        def fn2(x):
            x = torch.mul(x, 1)
            x = torch.add(x, 2)

            cur_stream = torch.cuda.current_stream()
            if cur_stream != "const_str":
                return x + 1
            return x - 1

        x = torch.randn((2, 2), device="cuda")
        ref = fn(x)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        opt_fn2 = torch.compile(fn2, backend=cnts, fullgraph=True)
        res = opt_fn(x)
        res2 = opt_fn2(x)
        self.assertEqual(ref, res)
        self.assertEqual(ref, res2)

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_cuda_stream_compared_with_stream(self):
        def fn(x, s0, s1):
            if s0 == s1:
                return x + 1
            else:
                return x - 1

        s0 = torch.cuda.Stream()
        s1 = torch.cuda.Stream()
        x = torch.randn(2, 2)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)

        ref0 = fn(x, s0, s1)
        res0 = opt_fn(x, s0, s1)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(ref0, res0)

        ref1 = fn(x, s1, s1)
        res1 = opt_fn(x, s1, s1)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(ref1, res1)

        torch._dynamo.reset()
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)

        ref1 = fn(x, s1, s1)
        res1 = opt_fn(x, s1, s1)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(ref1, res1)

        ref0 = fn(x, s0, s1)
        res0 = opt_fn(x, s0, s1)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(ref0, res0)

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    @unittest.skip(
        "Will not support external events for now: https://github.com/pytorch/pytorch/issues/167257"
    )
    def test_cuda_event_reconstruct(self):
        def fn(x):
            e = torch.cuda.Event()
            x = torch.mul(x, 5)
            x = torch.add(x, 2)
            return x, e

        x = torch.randn((2, 2), device="cuda")
        ref = fn(x)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res = opt_fn(x)
        self.assertEqual(ref[0], res[0])
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 3)

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    @unittest.skip(
        "Will not support external events for now: https://github.com/pytorch/pytorch/issues/167257"
    )
    def test_cuda_event_across_graph_break(self):
        def fn(x):
            e = torch.cuda.Event()
            e.record()
            x = torch.mul(x, 5)
            x = torch.add(x, 2)

            print("foo")

            torch.cuda.current_stream().wait_event(e)
            x = torch.add(x, 1)
            x = torch.cos(x)
            return x, e

        x = torch.randn((2, 2), device="cuda")
        ref = fn(x)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res = opt_fn(x)
        self.assertEqual(ref[0], res[0])
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 10)

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    @unittest.skip(
        "Will not support external events for now: https://github.com/pytorch/pytorch/issues/167257"
    )
    def test_cuda_event_created_outside_of_graph(self):
        user_stream = torch.cuda.Stream()
        event = torch.cuda.Event()
        foo = torch.empty((2, 2), device="cuda")

        def func(foo):
            event.wait()
            return foo + 1, event

        x = torch.randn((1024, 1024), device="cuda")
        cnts = torch._dynamo.testing.CompileCounter()

        def run_iters(fn, compile=False):
            if compile:
                fn = torch.compile(fn, backend=cnts)
            for _ in range(10):
                with torch.cuda.stream(user_stream):
                    torch.mm(x, x, out=foo)
                    event.record()
                out = fn(foo)
                torch.cuda.current_stream().synchronize()
            return out

        ref = run_iters(func, compile=False)
        res = run_iters(func, compile=True)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 4)

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    @unittest.skip(
        "Will not support external events for now: https://github.com/pytorch/pytorch/issues/167257"
    )
    def test_cuda_event_method_create_stream_outside_of_compile(self):
        def fn(x, cur_stream, new_stream):
            x = torch.mul(x, 1)
            x = torch.add(x, 2)

            x = torch.add(x, 3)

            event = cur_stream.record_event()
            event.query()

            new_stream.wait_event(event)
            with torch.cuda.stream(new_stream):
                x = torch.add(x, 4)

            new_event = torch.cuda.Event()
            new_event.record(new_stream)

            new_event.wait(cur_stream)
            x = torch.add(x, 5)

            new_event.synchronize()

            x = torch.relu(x)
            x = torch.cos(x)
            return x

        x = torch.randn((2, 2), device="cuda")
        cur_stream = torch.cuda.current_stream()
        new_stream = torch.cuda.Stream()
        ref = fn(x, cur_stream, new_stream)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        res = opt_fn(x, cur_stream, new_stream)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 1)
        self.assertExpectedInline(str(cnts.op_count), """16""")

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_cuda_event_method(self):
        def fn(x):
            x = torch.mul(x, 1)
            x = torch.add(x, 2)

            cur_stream = torch.cuda.current_stream()
            new_stream = torch.cuda.Stream()

            x = torch.add(x, 3)

            event = cur_stream.record_event()
            event.query()

            new_stream.wait_event(event)
            with torch.cuda.stream(new_stream):
                x = torch.add(x, 4)

            new_event = torch.Event()
            new_event.record(new_stream)

            new_event.wait(cur_stream)
            x = torch.add(x, 5)

            new_event.synchronize()

            x = torch.relu(x)
            x = torch.cos(x)
            return x

        x = torch.randn((2, 2), device="cuda")
        ref = fn(x)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 1)
        self.assertExpectedInline(str(cnts.op_count), """17""")

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_cuda_device(self):
        def fn(x):
            with torch.cuda.device(x.device.index - 1):
                x = torch.sin(x + 1)
            return x

        x = torch.randn((2, 2), device="cuda")
        ref = fn(x)
        opt_fn = torch.compile(backend="eager", fullgraph=True)(fn)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_cuda__exchange_device_args(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(args, kwargs):
            torch.cuda._exchange_device(*args, **kwargs)

        initial_dev = torch.cuda.current_device()
        for args, kwargs in (((), ()), ((0, 0), ()), ((), ("kwarg",))):
            self.assertRaises(torch._dynamo.exc.Unsupported, fn, args, kwargs)
            self.assertEqual(torch.cuda.current_device(), initial_dev)

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_autocast(self):
        if not torch.cuda.is_bf16_supported():
            raise unittest.SkipTest("requires bf16")

        class MyModule(torch.nn.Module):
            def forward(self, x):
                a_float32 = torch.rand((8, 8), device="cuda")
                b_float32 = torch.rand((8, 8), device="cuda")
                d_float32 = torch.rand((8, 8), device="cuda")

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    e_float16 = torch.mm(a_float32, b_float32)
                    f_float16 = torch.mm(d_float32, e_float16)
                return f_float16

        module = MyModule()
        real = module(torch.tensor([0.5]))
        real_device = real.device
        real_dtype = real.dtype

        graph, _ = torch._dynamo.export(module)(torch.tensor([[0.0, 0], [0, 0]]))
        exported = graph(torch.tensor([0.5]))
        self.assertEqual(exported.device, real_device)
        self.assertEqual(exported.dtype, real_dtype)

        self.assertEqual(exported.device.type, "cuda")
        self.assertEqual(exported.device.index, 0)
        self.assertEqual(exported.dtype, torch.bfloat16)

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_cuda_amp_autocast(self):
        class MyModule(torch.nn.Module):
            def forward(self, x):
                a_float32 = torch.rand((8, 8), device="cuda")
                b_float32 = torch.rand((8, 8), device="cuda")

                with torch.autocast(device_type="cuda", dtype=torch.float64):
                    c_float64 = torch.mm(a_float32, b_float32)
                return c_float64

        module = MyModule()
        real = module(torch.tensor([0.5]))
        real_device = real.device
        real_dtype = real.dtype

        graph, _ = torch._dynamo.export(module)(torch.tensor([[0.0, 0], [0, 0]]))
        exported = graph(torch.tensor([0.5]))
        self.assertEqual(exported.device, real_device)
        self.assertEqual(exported.dtype, real_dtype)

        self.assertEqual(exported.device.type, "cuda")
        self.assertEqual(exported.device.index, 0)
        self.assertEqual(exported.dtype, torch.float64)

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_autocast_float64(self):
        class MyModule(torch.nn.Module):
            def forward(self, x):
                a_float32 = torch.rand((8, 8), device="cuda")
                b_float32 = torch.rand((8, 8), device="cuda")
                d_float32 = torch.rand((8, 8), device="cuda")

                with torch.autocast(device_type="cuda", dtype=torch.float64):
                    e_float64 = torch.mm(a_float32, b_float32)
                    f_float64 = torch.mm(d_float32, e_float64)
                return f_float64

        module = MyModule()
        real = module(torch.tensor([0.5]))
        real_device = real.device
        real_dtype = real.dtype

        graph, _ = torch._dynamo.export(module)(torch.tensor([[0.0, 0], [0, 0]]))
        exported = graph(torch.tensor([0.5]))
        self.assertEqual(exported.device, real_device)
        self.assertEqual(exported.dtype, real_dtype)

        self.assertEqual(exported.device.index, 0)
        self.assertEqual(exported.dtype, torch.float64)

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_autocast_device(self):
        class MyModule(torch.nn.Module):
            def forward(self, x):
                a_float32 = torch.rand((8, 8), device="cuda")
                b_float32 = torch.rand((8, 8), device="cuda")
                d_float32 = torch.rand((8, 8), device="cuda")

                with torch.autocast("cuda"):
                    e_float64 = torch.mm(a_float32, b_float32)
                    f_float64 = torch.mm(d_float32, e_float64)
                return f_float64

        module = MyModule()
        real = module(torch.tensor([0.5]))
        real_device = real.device
        real_dtype = real.dtype

        graph, _ = torch._dynamo.export(module)(torch.tensor([[0.0, 0], [0, 0]]))
        exported = graph(torch.tensor([0.5]))
        self.assertEqual(exported.device, real_device)
        self.assertEqual(exported.dtype, real_dtype)

        self.assertEqual(exported.device.index, 0)
        self.assertEqual(exported.dtype, torch.float16)

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_autocast_arguments_binding(self):
        def f1(x):
            with torch.autocast(device_type="cuda", enabled=False):
                x = torch.sin(x + 1)
            return x

        def f2(x):
            with torch.autocast(device_type="cpu", enabled=False):
                x = torch.cos(x + 1)
            return x

        x = torch.rand([2, 3])
        ref1 = f1(x)
        ref2 = f2(x)
        opt_f1 = torch.compile(backend="eager")(f1)
        opt_f2 = torch.compile(backend="eager")(f2)
        res1 = opt_f1(x)
        res2 = opt_f2(x)
        self.assertTrue(same(ref1, res1))
        self.assertTrue(same(ref2, res2))

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_autocast_decorator(self):
        def autocast_func(orig_func):
            @torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            def new_fwd(*args, **kwargs):
                return orig_func(*args, **kwargs)

            return new_fwd

        def autocast_func_cuda(orig_func):
            @torch.autocast(device_type="cuda", dtype=torch.float16)
            def new_fwd(*args, **kwargs):
                return orig_func(*args, **kwargs)

            return new_fwd

        def autocast_func_cpu(orig_func):
            @torch.autocast(device_type="cpu", dtype=torch.float16)
            def new_fwd(*args, **kwargs):
                return orig_func(*args, **kwargs)

            return new_fwd

        def mm(a, b):
            return torch.mm(a, b)

        mm_float16 = autocast_func(mm)
        mm_float16_cuda = autocast_func_cuda(mm)
        mm_float16_cpu = autocast_func_cpu(mm)

        def fn(a, b):
            return mm_float16(a, b), mm_float16_cuda(a, b), mm_float16_cpu(a, b)

        a_float32 = torch.rand((8, 8), device="cuda")
        b_float32 = torch.rand((8, 8), device="cuda")

        ref = fn(a_float32, b_float32)
        opt_fn = torch.compile(backend="eager", fullgraph=True)(fn)
        res = opt_fn(a_float32, b_float32)
        self.assertTrue(same(ref, res))
        self.assertTrue(res[0].dtype == torch.float16)
        self.assertTrue(res[1].dtype == torch.float16)


@skipIfNotPy312
class ComprehensionGeneratorTests(torch._dynamo.test_case.TestCase):
    @parametrize("nested", [False, True])
    @parametrize("lifecycle", ["created", "suspended"])
    def test_comprehension_generator_releases_objects(self, device, nested, lifecycle):
        class Keeper:
            def __init__(self, events):
                self.events = events

            def __del__(self):
                events = getattr(self, "events", None)
                if events is not None:
                    events.append("deleted")

        def delayed(x, events):
            _keeper = Keeper(events)
            yield x

        def unstarted(x, keeper):
            yield x

        def fn(x, xs, events):
            if lifecycle == "created":
                gen = unstarted(x, Keeper(events))
                first = x
            else:
                gen = delayed(x, events)
                first = next(gen)
            del gen
            ys = [t * 2 if t.sum() > 0 else t for t in xs]
            return first.sin() + sum(ys)

        x = torch.ones(4, device=device, dtype=torch.float64, requires_grad=True)
        xs = [torch.ones_like(x), -torch.ones_like(x)]
        backend = EagerAndRecordGraphs()
        compiled = torch.compile(fn, backend=backend)
        with torch._dynamo.config.patch(nested_graph_breaks=nested):
            for _ in range(2):
                expected_events, events = [], []
                expected = fn(x, xs, expected_events)
                actual = compiled(x, xs, events)
                self.assertEqual(actual, expected)
                self.assertEqual(events, expected_events)
                self.assertEqual(events, ["deleted"])
                self.assertTrue(actual.requires_grad)
                self.assertTrue(torch.is_grad_enabled())
        self.assertEqual(len(backend.graphs), 0)

    @parametrize("nested", [False, True])
    def test_dead_comprehension_generator_keeps_capture(self, device, nested):
        def delayed(x, events):
            events.append("yield")
            yield x
            events.append("unreachable")
            yield x + 1

        def fn(x, xs, events):
            gen = delayed(x, events)
            first = next(gen)
            del gen
            ys = [t * 2 if t.sum() > 0 else t for t in xs]
            return first.sin() + sum(ys), torch.is_grad_enabled()

        x = torch.ones(4, device=device, dtype=torch.float64, requires_grad=True)
        xs = [torch.ones_like(x), -torch.ones_like(x)]
        backend = EagerAndRecordGraphs()
        compiled = torch.compile(fn, backend=backend)
        counts = []
        with torch._dynamo.config.patch(nested_graph_breaks=nested):
            for _ in range(2):
                expected_events = []
                expected = fn(x, xs, expected_events)
                events = []
                actual = compiled(x, xs, events)
                self.assertEqual(actual, expected)
                self.assertEqual(events, expected_events)
                self.assertEqual(events, ["yield"])
                self.assertTrue(actual[0].requires_grad)
                self.assertTrue(torch.is_grad_enabled())
                counts.append(len(backend.graphs))
        self.assertGreater(counts[0], 0)
        self.assertEqual(counts[0], counts[1])

    @parametrize("nested", [False, True])
    @parametrize("delegated", [False, True])
    def test_comprehension_generator_exit_handler(self, device, nested, delegated):
        def on_close(state):
            state["count"] += 1
            state["ctx"] = torch.no_grad()
            state["alias"] = state["ctx"]

        def delayed(x, state):
            try:
                yield x
            except GeneratorExit:
                on_close(state)

        def delegate(x, state):
            yield from delayed(x, state)

        def fn(x, xs, state):
            gen = delegate(x, state) if delegated else delayed(x, state)
            first = next(gen)
            del gen
            ys = [t * 2 if t.sum() > 0 else t for t in xs]
            return first.sin() + sum(ys) + state["count"]

        x = torch.ones(4, device=device, dtype=torch.float64, requires_grad=True)
        xs = [torch.ones_like(x), -torch.ones_like(x)]
        backend = EagerAndRecordGraphs()
        compiled = torch.compile(fn, backend=backend)
        previous = None
        with torch._dynamo.config.patch(nested_graph_breaks=nested):
            for _ in range(2):
                expected_state = {"count": 0}
                expected = fn(x, xs, expected_state)
                state = {"count": 0}
                self.assertEqual(compiled(x, xs, state), expected)
                self.assertEqual(state["count"], 1)
                self.assertIsInstance(state["ctx"], torch.no_grad)
                self.assertIs(state["ctx"], state["alias"])
                self.assertIsNot(state["ctx"], previous)
                self.assertTrue(torch.is_grad_enabled())
                previous = state["ctx"]
        self.assertEqual(len(backend.graphs), 0)

    @torch._dynamo.config.patch(nested_graph_breaks=True)
    @parametrize("caller", [False, True])
    @parametrize("retained", [False, True])
    @parametrize("effect", ["constant", "context"])
    def test_finalizer_order(self, device, caller, retained, effect):
        def delayed(state, events):
            try:
                events.append("yield")
                yield 1
            finally:
                events.append("finalize")
                state["flag"] = 7
                if effect == "context":
                    ctx = torch.no_grad()
                    state["ctx"] = ctx
                    state["alias"] = ctx

        def inner(x, xs, state, events):
            events.append("prefix")
            prefix = x.sin()
            ys = [t * x + state["flag"] for t in xs if t.sum() > 0]
            tail = x.cos()
            events.append("tail")
            return prefix, ys, tail, state["flag"], torch.is_grad_enabled()

        def fn(x, xs, state, events):
            gen = delayed(state, events)
            next(gen)
            if retained:
                state["gen"] = gen
                state["gen_alias"] = gen
            if caller:
                result = inner(x, xs, state, events)
            else:
                events.append("prefix")
                prefix = x.sin()
                ys = [t * x + state["flag"] for t in xs if t.sum() > 0]
                tail = x.cos()
                events.append("tail")
                result = prefix, ys, tail, state["flag"], torch.is_grad_enabled()
            return result

        backend = EagerAndRecordGraphs()
        compiled = torch.compile(fn, backend=backend)
        previous_ctx = None
        warm_graphs = None
        xs = [torch.ones(4, device=device), -torch.ones(4, device=device)]
        for value in (1.0, 2.0):
            x = torch.full((4,), value, device=device, dtype=torch.float64)
            x.requires_grad_()
            eager_x = x.detach().clone().requires_grad_()
            expected_state = {"flag": 0}
            expected_events = []
            expected = fn(eager_x, xs, expected_state, expected_events)
            state = {"flag": 0}
            events = []
            actual = compiled(x, xs, state, events)
            if retained:
                expected_state["gen"].close()
                state["gen"].close()
                self.assertEqual(type(state["gen"]).__name__, "generator")
                self.assertIs(state["gen"], state["gen_alias"])
            self.assertEqual(actual, expected)
            self.assertEqual(events, ["yield", "prefix", "tail", "finalize"])
            self.assertEqual(events, expected_events)
            self.assertEqual(state["flag"], expected_state["flag"])
            self.assertEqual(actual[3], 0)
            self.assertTrue(actual[4])
            self.assertTrue(torch.is_grad_enabled())
            sum(t.sum() for t in [expected[0], *expected[1], expected[2]]).backward()
            sum(t.sum() for t in [actual[0], *actual[1], actual[2]]).backward()
            self.assertEqual(x.grad, eager_x.grad)
            if effect == "context":
                self.assertIsInstance(state["ctx"], torch.no_grad)
                self.assertIs(state["ctx"], state["alias"])
                self.assertIsNot(state["ctx"], previous_ctx)
                previous_ctx = state["ctx"]
            if warm_graphs is None:
                warm_graphs = len(backend.graphs)
            else:
                self.assertEqual(len(backend.graphs), warm_graphs)
        if not caller:
            self.assertEqual(len(backend.graphs), 0)

    @torch._dynamo.config.patch(nested_graph_breaks=True)
    @parametrize("lifecycle", ["created", "exhausted", "closed"])
    def test_finished_generator_keeps_capture(self, device, lifecycle):
        def delayed(state):
            try:
                yield 1
            finally:
                state["flag"] = 7

        def fn(x, xs, state):
            gen = delayed(state)
            if lifecycle != "created":
                next(gen)
                if lifecycle == "closed":
                    gen.close()
                else:
                    next(gen, None)
            prefix = x.sin()
            ys = [t * x + state["flag"] for t in xs if t.sum() > 0]
            return prefix, ys, x.cos(), state["flag"]

        backend = EagerAndRecordGraphs()
        compiled = torch.compile(fn, backend=backend)
        xs = [torch.ones(4, device=device), -torch.ones(4, device=device)]
        warm_graphs = None
        for value in (1.0, 2.0):
            x = torch.full((4,), value, device=device, dtype=torch.float64)
            x.requires_grad_()
            expected_state = {"flag": 0}
            expected = fn(x, xs, expected_state)
            state = {"flag": 0}
            actual = compiled(x, xs, state)
            self.assertEqual(actual, expected)
            self.assertEqual(state, expected_state)
            self.assertTrue(torch.is_grad_enabled())
            if warm_graphs is None:
                warm_graphs = len(backend.graphs)
            else:
                self.assertEqual(len(backend.graphs), warm_graphs)
        targets = {n.target for gm in backend.graphs for n in gm.graph.nodes}
        self.assertIn("sin", targets)
        self.assertIn("cos", targets)

    @torch._dynamo.config.patch(nested_graph_breaks=True)
    @parametrize("retained", [False, True])
    def test_raising_finalizer_dispatch(self, device, retained):
        def delayed(state):
            try:
                yield 1
            finally:
                state["flag"] += 1
                raise Boom("finalizer")

        def fn(x, xs, state):
            gen = delayed(state)
            next(gen)
            if retained:
                state["gen"] = gen
            prefix = x.sin()
            ys = [t * x + state["flag"] for t in xs if t.sum() > 0]
            return prefix, ys, state["flag"]

        x = torch.ones(4, device=device)
        xs = [x]
        backend = EagerAndRecordGraphs()
        compiled = torch.compile(fn, backend=backend)
        unraisable = []

        def collect(error):
            unraisable.append((error.exc_type, str(error.exc_value)))

        with mock.patch.object(sys, "unraisablehook", collect):
            for call in (fn, compiled):
                state = {"flag": 0}
                result = call(x, xs, state)
                self.assertEqual(result[1], [x])
                self.assertEqual(result[2], 0)
                if retained:
                    with self.assertRaisesRegex(Boom, "finalizer"):
                        state["gen"].close()
                self.assertEqual(state["flag"], 1)
        self.assertEqual(unraisable, [] if retained else [(Boom, "finalizer")] * 2)
        self.assertEqual(len(backend.graphs), 0)

    @torch._dynamo.config.patch(nested_graph_breaks=True)
    @parametrize("fullgraph", [False, True])
    def test_traceable_comprehension_generator_keeps_capture(self, device, fullgraph):
        def delayed(state):
            try:
                yield 1
            finally:
                state["flag"] += 1

        def fn(x, xs, state):
            gen = delayed(state)
            next(gen)
            prefix = x.sin()
            ys = [t * x for t in xs]
            return prefix, ys, x.cos(), state["flag"]

        x = torch.ones(4, device=device, dtype=torch.float64, requires_grad=True)
        expected_state = {"flag": 0}
        expected = fn(x, [x], expected_state)
        state = {"flag": 0}
        backend = EagerAndRecordGraphs()
        actual = torch.compile(fn, backend=backend, fullgraph=fullgraph)(x, [x], state)
        self.assertEqual(actual, expected)
        self.assertEqual(state, expected_state)
        self.assertEqual(state["flag"], 1)
        targets = {n.target for gm in backend.graphs for n in gm.graph.nodes}
        self.assertIn("sin", targets)
        self.assertIn("cos", targets)
        self.assertTrue(torch.is_grad_enabled())

    @torch._dynamo.config.patch(nested_graph_breaks=True)
    def test_fullgraph_does_not_replay_finalizer(self, device):
        def delayed(state):
            try:
                yield 1
            finally:
                state["flag"] = 7

        def fn(x, xs, state):
            gen = delayed(state)
            next(gen)
            prefix = x.sin()
            ys = [t * x for t in xs if t.sum() > 0]
            return prefix, ys

        x = torch.ones(4, device=device)
        state = {"flag": 0}
        backend = EagerAndRecordGraphs()
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Data-dependent branching"
        ):
            torch.compile(fn, backend=backend, fullgraph=True)(x, [x], state)
        self.assertEqual(state, {"flag": 0})
        self.assertEqual(len(backend.graphs), 0)


class ExecutingBackend(EagerAndRecordGraphs):
    def __init__(self):
        super().__init__()
        self.executions = 0

    def __call__(self, gm, example_inputs):
        super().__call__(gm, example_inputs)

        def execute(*args):
            self.executions += 1
            return gm.forward(*args)

        return execute


class AutocastContextTests(torch._dynamo.test_case.TestCase):
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_constant_getter_package_owner(self, device):
        device_type = torch.device(device).type
        if device_type == "cuda" and not torch.cuda.is_bf16_supported():
            self.skipTest("requires bfloat16 support")
        directory = self.enterContext(tempfile.TemporaryDirectory())
        name = f"autocast_context_{uuid.uuid4().hex}"
        package = pathlib.Path(directory) / name
        package.mkdir()
        (package / "__init__.py").write_text(
            "import torch\n"
            f"ROOT_CTX = torch.autocast({device_type!r}, dtype=torch.float16)\n"
        )
        (package / "provider.py").write_text(
            "import torch\n"
            f"ROOT_CTX = torch.autocast({device_type!r}, dtype=torch.bfloat16)\n"
            "@torch.compiler.assume_constant_result\n"
            "def get_context():\n"
            "    return ROOT_CTX\n"
        )
        sys.path.insert(0, directory)
        self.addCleanup(sys.path.remove, directory)
        self.addCleanup(sys.modules.pop, name, None)
        self.addCleanup(sys.modules.pop, name + ".provider", None)
        module = importlib.import_module(name + ".provider")
        parent = sys.modules[name].ROOT_CTX
        parent_state = vars(parent).copy()
        self.assertIs(module.get_context.__globals__, vars(module))
        self.assertIsNot(module.ROOT_CTX, parent)

        def fn(value):
            ctx = module.get_context()
            with ctx:
                result = value @ value.T
            return result, ctx

        value = torch.arange(1, 13, device=device, dtype=torch.float32).reshape(3, 4)
        value = (value / 8).requires_grad_()
        reference = value.detach().double().requires_grad_(True)
        expected = reference @ reference.T
        gradient = torch.autograd.grad(expected.sum(), reference)[0].to(value)
        eager = fn(value)[0]
        self.assertEqual(eager, expected.to(eager))
        self.assertEqual(torch.autograd.grad(eager.sum(), value)[0], gradient)
        before = vars(module.ROOT_CTX).copy()
        ambient = _autocast_state(device_type)
        backend = ExecutingBackend()
        compiled = torch.compile(fn, backend=backend, fullgraph=True)
        for _ in range(2):
            actual, ctx = compiled(value)
            self.assertIs(actual.dtype, torch.bfloat16)
            self.assertEqual(actual, expected.to(actual))
            self.assertEqual(torch.autograd.grad(actual.sum(), value)[0], gradient)
            self.assertIs(ctx, module.ROOT_CTX)
            self.assertEqual(vars(ctx), before)
            self.assertEqual(vars(parent), parent_state)
            self.assertEqual(_autocast_state(device_type), ambient)
        self.assertEqual(len(backend.graphs), 1)


class ComprehensionContextTests(torch._dynamo.test_case.TestCase):
    @skipIfNotPy312
    @parametrize("nested", [False, True])
    @parametrize(
        "context", ["nullcontext", "autocast", "cpu_autocast", "cuda_autocast"]
    )
    def test_comprehension_sourced_context(self, device, nested, context):
        device_type = torch.device(device).type

        def body(x, ctx, xs):
            alias = ctx
            t = ctx
            ys = [t * 2 if t.sum() > 0 else t for t in xs]
            with alias as entered:
                if context == "cpu_autocast":
                    matches = isinstance(entered, torch.cpu.amp.autocast)
                elif context == "cuda_autocast":
                    matches = isinstance(entered, torch.cuda.amp.autocast)
                else:
                    matches = isinstance(entered, torch.autocast)
                state = (
                    ()
                    if context == "nullcontext"
                    else (ctx.prev, ctx.prev_fastdtype, ctx.prev_cache_enabled)
                )
                return (
                    x.sin() + sum(ys),
                    ctx,
                    alias,
                    t,
                    entered,
                    state,
                    torch.is_autocast_enabled(device_type),
                    type(entered),
                    matches,
                )

        def fn(x, ctx, xs):
            return body(x, ctx, xs)

        def make_context():
            if context == "nullcontext":
                return contextlib.nullcontext()
            if context == "autocast":
                return torch.autocast(device_type=device_type)
            autocast = (
                torch.cpu.amp.autocast
                if context == "cpu_autocast"
                else torch.cuda.amp.autocast
            )
            with self.assertWarns(FutureWarning):
                return autocast(enabled=False)

        x = torch.ones(4, device=device, dtype=torch.float64, requires_grad=True)
        xs = [torch.ones_like(x), -torch.ones_like(x)]
        contexts = [make_context(), make_context()]
        backend = EagerAndRecordGraphs()
        compiled = torch.compile(fn if nested else body, backend=backend)
        before = torch.is_autocast_enabled(device_type)
        counts = []
        with torch._dynamo.config.patch(nested_graph_breaks=nested):
            for ctx in (contexts[0], contexts[0], contexts[1]):
                expected_ctx = make_context()
                expected = body(x, expected_ctx, xs)
                actual = compiled(x, ctx, xs)
                self.assertEqual(actual[0], expected[0])
                self.assertEqual(actual[5:], expected[5:])
                for value in actual[1:4]:
                    self.assertIs(value, ctx)
                self.assertIs(actual[4], None if context == "nullcontext" else ctx)
                if context != "nullcontext":
                    self.assertEqual(
                        (ctx.prev, ctx.prev_fastdtype, ctx.prev_cache_enabled),
                        actual[5],
                    )
                    self.assertEqual(list(vars(ctx)), list(vars(expected_ctx)))
                expected_grad = torch.autograd.grad(expected[0].sum(), x)[0]
                actual_grad = torch.autograd.grad(actual[0].sum(), x)[0]
                self.assertEqual(actual_grad, expected_grad)
                self.assertEqual(torch.is_autocast_enabled(device_type), before)
                self.assertTrue(torch.is_grad_enabled())
                counts.append(len(backend.graphs))
        self.assertGreater(counts[0], 0)
        self.assertEqual(counts, [counts[0]] * 3)

    @skipIfNotPy312
    @parametrize("active", [False, True])
    @torch._dynamo.config.patch(nested_graph_breaks=True)
    def test_comprehension_autocast_source_state(self, device, active):
        device_type = torch.device(device).type

        def mode():
            return (
                torch.is_autocast_enabled(device_type),
                torch.get_autocast_dtype(device_type),
                torch.is_autocast_cache_enabled(),
            )

        if active:

            def fn(x, ctx, xs):
                with ctx as entered:
                    state = ctx.prev, ctx.prev_fastdtype, ctx.prev_cache_enabled
                    ys = [t * 2 if t.sum() > 0 else t for t in xs]
                    matrix = x @ x
                    inside = mode()
                return matrix, matrix + sum(ys), entered, ctx, state, inside, mode()

        else:

            def fn(x, ctx, xs):
                ys = [t * 2 if t.sum() > 0 else t for t in xs]
                with ctx as entered:
                    state = ctx.prev, ctx.prev_fastdtype, ctx.prev_cache_enabled
                    matrix = x @ x
                    inside = mode()
                return matrix, matrix + sum(ys), entered, ctx, state, inside, mode()

        x = torch.ones(4, 4, device=device, requires_grad=True)
        xs = [torch.ones_like(x), -torch.ones_like(x)]
        backend = EagerAndRecordGraphs()
        compiled = torch.compile(fn, backend=backend)
        initial = mode()
        counts = []
        for enabled, dtype, cache in (
            (False, torch.bfloat16, True),
            (False, torch.float16, True),
            (True, torch.bfloat16, True),
            (True, torch.float16, True),
            (True, torch.float16, False),
            (False, torch.bfloat16, True),
        ):
            ctx = torch.autocast(device_type, dtype=torch.bfloat16, cache_enabled=True)
            expected_ctx = torch.autocast(
                device_type, dtype=torch.bfloat16, cache_enabled=True
            )
            with torch.autocast(
                device_type, enabled=enabled, dtype=dtype, cache_enabled=cache
            ):
                before = mode()
                expected = fn(x, expected_ctx, xs)
                reference = fn(
                    x.double(),
                    torch.autocast(device_type, dtype=torch.bfloat16),
                    [t.double() for t in xs],
                )
                actual = compiled(x, ctx, xs)
                self.assertEqual(actual[:2], expected[:2])
                self.assertEqual(actual[0].double(), reference[0])
                self.assertEqual(expected[0].double(), reference[0])
                self.assertIs(actual[2], ctx)
                self.assertIs(actual[3], ctx)
                self.assertEqual(actual[4:], expected[4:])
                self.assertEqual(actual[4], before)
                self.assertEqual(
                    (ctx.prev, ctx.prev_fastdtype, ctx.prev_cache_enabled), before
                )
                self.assertEqual(mode(), before)
                actual_grad = torch.autograd.grad(actual[1].sum(), x)[0]
                expected_grad = torch.autograd.grad(expected[1].sum(), x)[0]
                self.assertEqual(actual_grad, expected_grad)
                counts.append(len(backend.graphs))
            self.assertEqual(mode(), initial)
        if active:
            self.assertEqual(counts, [0] * 6)
        else:
            self.assertGreater(counts[0], 0)
            for index in range(1, 5):
                self.assertGreater(counts[index], counts[index - 1])
            self.assertEqual(counts[4], counts[5])

    @skipIfNotPy312
    @parametrize("nested", [False, True])
    @parametrize("field", ["prev_cache_enabled", "prev_fastdtype", "prev"])
    def test_comprehension_autocast_saved_state_mutation(self, device, nested, field):
        device_type = torch.device(device).type
        value = {
            "prev_cache_enabled": False,
            "prev_fastdtype": torch.float16,
            "prev": True,
        }[field]

        def mode():
            return (
                torch.is_autocast_enabled(device_type),
                torch.get_autocast_dtype(device_type),
                torch.is_autocast_cache_enabled(),
            )

        def write(ctx, value):
            setattr(ctx, field, value)

        def fn(x, ctx, xs, mutate):
            write(ctx, value)
            prefix = x.sin()
            ys = [t * 2 if t.sum() > 0 else t for t in xs]
            with ctx as entered:
                saved = ctx.prev, ctx.prev_fastdtype, ctx.prev_cache_enabled
                alias = ctx
                write(alias, value if mutate else getattr(alias, field))
                result = prefix + sum(ys)
            after = mode()
            write(ctx, value)
            return result, ctx, entered, saved, after

        x = torch.ones(4, device=device, dtype=torch.float64, requires_grad=True)
        xs = [torch.ones_like(x), -torch.ones_like(x)]
        backend = EagerAndRecordGraphs()
        compiled = torch.compile(fn, backend=backend)
        counts = []
        with torch._dynamo.config.patch(nested_graph_breaks=nested):
            for mutate in (True, False, False):
                ctx = torch.autocast(device_type, enabled=False, cache_enabled=True)
                expected_ctx = torch.autocast(
                    device_type, enabled=False, cache_enabled=True
                )
                with torch.autocast(device_type, enabled=False, cache_enabled=True):
                    expected = fn(x, expected_ctx, xs, mutate)
                    expected_mode = mode()
                with torch.autocast(device_type, enabled=False, cache_enabled=True):
                    actual = compiled(x, ctx, xs, mutate)
                    self.assertEqual(mode()[1:], expected_mode[1:])
                self.assertEqual(actual[0], expected[0])
                self.assertIs(actual[1], ctx)
                self.assertIs(actual[2], ctx)
                self.assertEqual(actual[3:], expected[3:])
                self.assertEqual(getattr(ctx, field), value)
                actual_grad = torch.autograd.grad(actual[0].sum(), x)[0]
                expected_grad = torch.autograd.grad(expected[0].sum(), x)[0]
                self.assertEqual(actual_grad, expected_grad)
                counts.append(len(backend.graphs))
        self.assertGreater(counts[0], 0)
        self.assertGreater(counts[1], counts[0])
        self.assertEqual(counts[1], counts[2])

    @skipIfNotPy312
    @parametrize("nested", [False, True])
    @parametrize("active", [False, True])
    def test_comprehension_autocast_saved_state_break(self, device, nested, active):
        device_type = torch.device(device).type

        def fn(x, ctx, xs):
            if not active:
                ys = [t * 2 if t.sum() > 0 else t for t in xs]
            with ctx as entered:
                if active:
                    ys = [t * 2 if t.sum() > 0 else t for t in xs]
                ctx.prev_cache_enabled = False
                result = x.sin() + sum(ys)
                if not active:
                    torch._dynamo.graph_break()
                    result = result.cos()
            return result, ctx, entered, torch.is_autocast_cache_enabled()

        x = torch.ones(4, device=device, dtype=torch.float64, requires_grad=True)
        xs = [torch.ones_like(x), -torch.ones_like(x)]
        backend = EagerAndRecordGraphs()
        compiled = torch.compile(fn, backend=backend)
        with torch._dynamo.config.patch(nested_graph_breaks=nested):
            for _ in range(2):
                ctx = torch.autocast(device_type, enabled=False)
                expected_ctx = torch.autocast(device_type, enabled=False)
                with torch.autocast(device_type, enabled=False, cache_enabled=True):
                    expected = fn(x, expected_ctx, xs)
                with torch.autocast(device_type, enabled=False, cache_enabled=True):
                    actual = compiled(x, ctx, xs)
                    self.assertFalse(torch.is_autocast_cache_enabled())
                self.assertEqual(actual[0], expected[0])
                self.assertIs(actual[1], ctx)
                self.assertIs(actual[2], ctx)
                self.assertEqual(actual[3], expected[3])
                self.assertFalse(ctx.prev_cache_enabled)
                actual_grad = torch.autograd.grad(actual[0].sum(), x)[0]
                expected_grad = torch.autograd.grad(expected[0].sum(), x)[0]
                self.assertEqual(actual_grad, expected_grad)
        self.assertEqual(len(backend.graphs), 0)

    @parametrize("fullgraph", [False, True])
    def test_autocast_saved_state_fallback(self, device, fullgraph):
        device_type = torch.device(device).type

        def fn(x, ctx, mutate):
            with ctx as entered:
                ctx.prev_cache_enabled = False if mutate else ctx.prev_cache_enabled
                result = x.sin()
            return result, entered, torch.is_autocast_cache_enabled()

        x = torch.ones(4, device=device, requires_grad=True)
        backend = EagerAndRecordGraphs()
        compiled = torch.compile(fn, backend=backend, fullgraph=fullgraph)
        ctx = torch.autocast(device_type, enabled=False)
        with torch.autocast(device_type, enabled=False, cache_enabled=True):
            if fullgraph:
                with self.assertRaisesRegex(
                    torch._dynamo.exc.Unsupported, "saved autocast state"
                ):
                    compiled(x, ctx, True)
                self.assertTrue(torch.is_autocast_cache_enabled())
            else:
                actual = compiled(x, ctx, True)
                self.assertEqual(actual[0], x.sin())
                self.assertIs(actual[1], ctx)
                self.assertFalse(actual[2])
                self.assertFalse(torch.is_autocast_cache_enabled())
        self.assertEqual(len(backend.graphs), 0)
        for _ in range(2):
            ctx = torch.autocast(device_type, enabled=False)
            with torch.autocast(device_type, enabled=False, cache_enabled=True):
                actual = compiled(x, ctx, False)
                self.assertEqual(actual[0], x.sin())
                self.assertIs(actual[1], ctx)
                self.assertTrue(actual[2])
                self.assertTrue(torch.is_autocast_cache_enabled())
            self.assertEqual(ctx.prev_cache_enabled, True)
        self.assertEqual(len(backend.graphs), 1)

    @parametrize(
        "hop,fullgraph,source",
        [
            ("cond", False, "global"),
            ("cond", True, "local"),
            ("checkpoint", False, "local"),
            ("checkpoint", True, "constant"),
        ],
    )
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_autocast_saved_state_hop_alias(self, device, hop, fullgraph, source):
        device_type = torch.device(device).type
        if device_type == "cuda" and not torch.cuda.is_bf16_supported():
            self.skipTest("requires bfloat16 support")
        with torch.autocast(
            device_type, dtype=torch.bfloat16, enabled=False, cache_enabled=True
        ):
            ctx = torch.autocast(device_type, dtype=torch.bfloat16, cache_enabled=False)
            with ctx:
                pass
            holder = AutocastHolder(ctx)
            initial = vars(ctx).copy()
            holder_state = initial
            ambient = _autocast_state(device_type)

            @torch.compiler.assume_constant_result
            def get_ctx():
                return ctx

            def fn(ctx, holder, value):
                if source == "global":
                    primed = _autocast_ctx
                elif source == "constant":
                    primed = get_ctx()
                else:
                    primed = ctx
                dtype = primed.fast_dtype

                def body(value):
                    with holder.ctx:
                        return value @ value

                if hop == "cond":
                    result = torch.cond(value.sum() > 0, body, body, (value,))
                else:
                    result = checkpoint(body, value, use_reentrant=False)
                return result, dtype, holder.ctx

            value = torch.arange(16, device=device, dtype=torch.float32).reshape(4, 4)
            value = (value / 8).requires_grad_()
            reference = value.detach().double().requires_grad_(True)
            expected = reference @ reference
            gradient = torch.autograd.grad(expected.sum(), reference)[0].to(value)
            backend = ExecutingBackend()
            compiled = torch.compile(fn, backend=backend, fullgraph=fullgraph)

            def check():
                actual, dtype, escaped = compiled(ctx, holder, value)
                self.assertIs(actual.dtype, holder.ctx.fast_dtype)
                self.assertEqual(actual, expected.to(actual))
                self.assertEqual(torch.autograd.grad(actual.sum(), value)[0], gradient)
                self.assertIs(dtype, ctx.fast_dtype)
                self.assertIs(escaped, holder.ctx)
                self.assertEqual(vars(ctx), initial)
                self.assertEqual(vars(holder.ctx), holder_state)
                self.assertEqual(_autocast_state(device_type), ambient)

            with mock.patch(__name__ + "._autocast_ctx", ctx):
                eager = fn(ctx, holder, value)[0]
                self.assertEqual(eager, expected.to(eager))
                self.assertEqual(torch.autograd.grad(eager.sum(), value)[0], gradient)
                check()
                check()
                self.assertEqual(len(backend.graphs), 1)
                holder.ctx = torch.autocast(
                    device_type, dtype=torch.float16, cache_enabled=False
                )
                with holder.ctx:
                    pass
                holder_state = vars(holder.ctx).copy()
                check()
                self.assertEqual(len(backend.graphs), 2)
                self.assertEqual(backend.executions, 3)

    @parametrize(
        "field,change",
        [
            ("prev_cache_enabled", "type"),
            ("prev", "missing"),
            ("prev_fastdtype", "different"),
            (None, "post"),
        ],
    )
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_nested_autocast_saved_state_guard(self, device, field, change):
        device_type = torch.device(device).type
        with torch.autocast(device_type, enabled=False, cache_enabled=True):
            ctx = torch.autocast(device_type, enabled=False)
            with ctx:
                pass
            holder = AutocastHolder(ctx)
            initial = vars(ctx).copy()
            ambient = _autocast_state(device_type)

            def inner(value):
                with ctx:
                    return value.sin()

            def body(value):
                holder.flag = False
                result = checkpoint(inner, value, use_reentrant=False)
                holder.flag = change != "post"
                with ctx:
                    return result + 1

            def fn(value):
                return torch.cond(value.sum() > 0, body, body, (value,))

            backend = ExecutingBackend()
            compiled = torch.compile(fn, backend=backend, fullgraph=True)
            value = torch.ones(
                4, device=device, dtype=torch.float64, requires_grad=True
            )
            if field is not None:
                for _ in range(2):
                    actual = compiled(value)
                    self.assertEqual(actual, value.sin() + 1)
                    self.assertEqual(
                        torch.autograd.grad(actual.sum(), value)[0], value.cos()
                    )
                    self.assertEqual(vars(ctx), initial)
                    self.assertIs(holder.flag, True)
                    self.assertEqual(_autocast_state(device_type), ambient)
                self.assertEqual(len(backend.graphs), 1)
                if change == "missing":
                    delattr(ctx, field)
                else:
                    setattr(ctx, field, 1 if change == "type" else torch.float64)
            changed = vars(ctx).copy()
            with self.assertRaisesRegex(
                (
                    torch._dynamo.exc.Unsupported,
                    torch._dynamo.exc.UncapturedHigherOrderOpError,
                ),
                "HOP: (Unsafe|Non-nullified) side effect",
            ):
                compiled(value)
            self.assertEqual(vars(ctx), changed)
            self.assertIs(holder.flag, True)
            self.assertEqual(backend.executions, 2 if field is not None else 0)
            self.assertEqual(_autocast_state(device_type), ambient)

    @parametrize("change", ["pending", "type", "same"])
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_autocast_pending_saved_state_hop(self, device, change):
        device_type = torch.device(device).type
        with torch.autocast(device_type, enabled=False, cache_enabled=True):
            ctx = torch.autocast(device_type, enabled=False)
            with ctx:
                pass
            holder = AutocastHolder(ctx)
            initial = vars(ctx).copy()
            ambient = _autocast_state(device_type)

            @torch.compiler.assume_constant_result
            def get_ctx():
                return ctx

            def fn(value):
                if change == "pending":
                    get_ctx().prev_cache_enabled = False

                def body(value):
                    holder.flag = 1 if change == "type" else True
                    with holder.ctx:
                        return value.sin()

                return checkpoint(body, value, use_reentrant=False)

            backend = ExecutingBackend()
            compiled = torch.compile(fn, backend=backend, fullgraph=True)
            value = torch.ones(4, device=device, dtype=torch.float64)
            if change == "same":
                self.assertEqual(compiled(value), value.sin())
                self.assertEqual(backend.executions, 1)
            else:
                with self.assertRaisesRegex(
                    torch._dynamo.exc.Unsupported, "HOP: Non-nullified side effect"
                ):
                    compiled(value)
                self.assertEqual(backend.executions, 0)
            self.assertIs(holder.flag, True)
            self.assertEqual(vars(ctx), initial)
            self.assertEqual(_autocast_state(device_type), ambient)

    def test_autocast_hop_region(self, device):
        device_type = torch.device(device).type
        if device_type == "cuda" and not torch.cuda.is_bf16_supported():
            self.skipTest("requires bfloat16 support")
        with torch.autocast(device_type, dtype=torch.bfloat16, enabled=False):
            left = AutocastHolder(torch.autocast(device_type, dtype=torch.bfloat16))
            right = AutocastHolder(torch.autocast(device_type, dtype=torch.float16))
            for holder in (left, right):
                with holder.ctx:
                    pass
            ambient = _autocast_state(device_type)

            @torch.compiler.nested_compile_region
            def region(holder, value):
                def body(value):
                    with holder.ctx:
                        return value @ value

                return checkpoint(body, value, use_reentrant=False)

            def fn(value, left, right):
                return region(left, value), region(right, value)

            value = torch.arange(16, device=device, dtype=torch.float32).reshape(4, 4)
            value = value / 8
            expected = value.double() @ value.double()
            backend = ExecutingBackend()
            compiled = torch.compile(fn, backend=backend, fullgraph=True)
            for _ in range(2):
                actual = compiled(value, left, right)
                for output, dtype in zip(actual, (torch.bfloat16, torch.float16)):
                    self.assertIs(output.dtype, dtype)
                    self.assertEqual(output, expected.to(output))
            self.assertEqual(len(backend.graphs), 1)
            right.ctx.fast_dtype = torch.bfloat16
            actual = compiled(value, left, right)
            for output in actual:
                self.assertIs(output.dtype, torch.bfloat16)
                self.assertEqual(output, expected.to(output))
            self.assertEqual(len(backend.graphs), 2)
            self.assertEqual(backend.executions, 3)
            self.assertIs(left.ctx.prev_fastdtype, torch.bfloat16)
            self.assertIs(right.ctx.prev_fastdtype, torch.bfloat16)
            self.assertEqual(_autocast_state(device_type), ambient)

    @parametrize("hop", ["cond", "checkpoint"])
    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_autocast_hop_exception(self, device, hop):
        device_type = torch.device(device).type
        before = _autocast_state(device_type)
        with (
            torch.autocast(
                device_type, dtype=torch.bfloat16, enabled=False, cache_enabled=True
            ),
            torch.autocast(device_type, enabled=False, cache_enabled=True),
        ):
            ctx = torch.autocast(device_type, dtype=torch.float16, cache_enabled=False)
            with ctx:
                pass
            initial = vars(ctx).copy()
            ambient = _autocast_state(device_type)

            def body(value):
                with ctx:
                    return torch.linalg.inv(value)

            def fn(value):
                if hop == "cond":
                    return torch.cond(value.sum() > 0, body, body, (value,))
                return checkpoint(body, value, use_reentrant=False)

            good = torch.tensor([[2.0, 0.0], [0.0, 1.0]], device=device)
            singular = torch.tensor([[1.0, 2.0], [2.0, 4.0]], device=device)
            backend = ExecutingBackend()
            compiled = torch.compile(fn, backend=backend)
            for sign in (1, -1):
                value = (good * sign).requires_grad_()
                reference = value.detach().double().requires_grad_(True)
                expected = torch.linalg.inv(reference)
                gradient = torch.autograd.grad(expected.sum(), reference)[0].to(value)
                actual = compiled(value)
                self.assertEqual(actual, expected.to(actual))
                self.assertEqual(torch.autograd.grad(actual.sum(), value)[0], gradient)
                self.assertEqual(_autocast_state(device_type), ambient)
                with self.assertRaisesRegex(torch.linalg.LinAlgError, "singular"):
                    compiled((singular * sign).requires_grad_())
                self.assertEqual(_autocast_state(device_type), ambient)
                self.assertEqual(vars(ctx), initial)
            self.assertEqual(len(backend.graphs), 1)
            self.assertEqual(backend.executions, 4)
        self.assertEqual(_autocast_state(device_type), before)

    def test_autocast_checkpoint_effect_only_region(self, device):
        device_type = torch.device(device).type
        with torch.autocast(device_type, enabled=False):
            ctx = torch.autocast(device_type)
            with ctx:
                pass

            def body(value):
                with ctx:
                    value.add_(1)
                return value.sin()

            def fn(value):
                return checkpoint(body, value, use_reentrant=False)

            original = torch.arange(4, device=device, dtype=torch.float32)
            expected = (original.double() + 1).sin().to(original.dtype)
            backend = ExecutingBackend()
            compiled = torch.compile(fn, backend=backend, fullgraph=True)
            for _ in range(2):
                value = original.clone()
                self.assertEqual(compiled(value), expected)
                self.assertEqual(value, original + 1)
            self.assertEqual(len(backend.graphs), 1)
            self.assertEqual(backend.executions, 2)

    @skipIfNotPy312
    @parametrize("nested", [False, True])
    def test_comprehension_autocast_device_write(self, device, nested):
        device_type = torch.device(device).type
        other = "cuda" if device_type == "cpu" else "cpu"

        def mode():
            return (
                torch.is_autocast_enabled(device_type),
                torch.get_autocast_dtype(device_type),
                torch.is_autocast_enabled(other),
                torch.get_autocast_dtype(other),
                torch.is_autocast_cache_enabled(),
            )

        def fn(x, ctx, xs, mutate):
            prefix = x.sin()
            ys = [t * 2 if t.sum() > 0 else t for t in xs]
            with ctx as entered:
                ctx.device = other if mutate else ctx.device
                result = prefix + sum(ys)
            return result, ctx, entered, ctx.device, mode()

        def invoke(fn, x, xs, mutate):
            with torch.autocast(other, enabled=False, dtype=torch.float16):
                with torch.autocast(device_type, enabled=False, dtype=torch.bfloat16):
                    ctx = torch.autocast(
                        device_type, enabled=False, dtype=torch.bfloat16
                    )
                    actual = fn(x, ctx, xs, mutate)
                    self.assertIs(actual[1], ctx)
                    self.assertIs(actual[2], ctx)
                    self.assertEqual(actual[4], mode())
                    return actual

        x = torch.ones(4, device=device, dtype=torch.float64, requires_grad=True)
        xs = [torch.ones_like(x), -torch.ones_like(x)]
        backend = ExecutingBackend()
        compiled = torch.compile(fn, backend=backend)
        counts = []
        with torch._dynamo.config.patch(nested_graph_breaks=nested):
            for mutate in (True, False, False):
                expected = invoke(fn, x, xs, mutate)
                before = backend.executions
                actual = invoke(compiled, x, xs, mutate)
                self.assertEqual(actual[0], expected[0])
                self.assertEqual(actual[3:], expected[3:])
                self.assertEqual(
                    torch.autograd.grad(actual[0].sum(), x)[0],
                    torch.autograd.grad(expected[0].sum(), x)[0],
                )
                self.assertGreater(backend.executions, before)
                counts.append(len(backend.graphs))
        self.assertGreater(counts[0], 0)
        self.assertGreater(counts[1], counts[0])
        self.assertEqual(counts[1], counts[2])

    @skipIfNotPy312
    @parametrize("nested", [False, True])
    def test_comprehension_autocast_reentrant_source(self, device, nested):
        device_type = torch.device(device).type

        def fn(x, xs, outer, inner):
            prefix = x.sin()
            ys = [t * 2 if t.sum() > 0 else t for t in xs]
            with outer as entered_outer:
                a = x.cos()
                with inner as entered_inner:
                    b = x.sin()
                inside = torch.is_autocast_enabled(device_type)
            return (
                prefix + a + b + sum(ys),
                entered_outer,
                entered_inner,
                inside,
                torch.is_autocast_enabled(device_type),
                outer.prev,
                inner.prev,
            )

        x = torch.ones(4, device=device, dtype=torch.float64, requires_grad=True)
        xs = [torch.ones_like(x), -torch.ones_like(x)]
        backend = ExecutingBackend()
        compiled = torch.compile(fn, backend=backend)
        counts = []
        with torch._dynamo.config.patch(nested_graph_breaks=nested):
            for alias in (True, False, False, True):
                outer = torch.autocast(device_type)
                inner = outer if alias else torch.autocast(device_type)
                expected_outer = torch.autocast(device_type)
                expected_inner = (
                    expected_outer if alias else torch.autocast(device_type)
                )
                with torch.autocast(device_type, enabled=False):
                    expected = fn(x, xs, expected_outer, expected_inner)
                before = backend.executions
                with torch.autocast(device_type, enabled=False):
                    actual = compiled(x, xs, outer, inner)
                self.assertEqual(actual[0], expected[0])
                self.assertEqual(actual[3:], expected[3:])
                self.assertIs(actual[1], outer)
                self.assertIs(actual[2], inner)
                self.assertEqual(
                    torch.autograd.grad(actual[0].sum(), x)[0],
                    torch.autograd.grad(expected[0].sum(), x)[0],
                )
                self.assertGreater(backend.executions, before)
                counts.append(len(backend.graphs))
        self.assertGreater(counts[0], 0)
        self.assertGreater(counts[1], counts[0])
        self.assertEqual(counts[1], counts[2])
        self.assertEqual(counts[2], counts[3])

    @skipIfNotPy312
    @parametrize("nested", [False, True])
    @parametrize("setter", ["instance_dict", "object_setattr"])
    def test_comprehension_autocast_setter_boundary(self, device, nested, setter):
        device_type = torch.device(device).type

        def fn(x, ctx, xs, mutate):
            prefix = x.sin()
            ys = [t * 2 if t.sum() > 0 else t for t in xs]
            with ctx as entered:
                if mutate:
                    if setter == "instance_dict":
                        ctx.__dict__["prev_cache_enabled"] = False
                    else:
                        object.__setattr__(ctx, "prev_cache_enabled", False)
                else:
                    ctx.prev_cache_enabled = ctx.prev_cache_enabled
                result = prefix + sum(ys)
            return result, ctx, entered, torch.is_autocast_cache_enabled()

        x = torch.ones(4, device=device, dtype=torch.float64, requires_grad=True)
        xs = [torch.ones_like(x), -torch.ones_like(x)]
        backend = ExecutingBackend()
        compiled = torch.compile(fn, backend=backend)
        counts = []
        with torch._dynamo.config.patch(nested_graph_breaks=nested):
            for mutate in (True, False, False):
                expected_ctx = torch.autocast(device_type, enabled=False)
                ctx = torch.autocast(device_type, enabled=False)
                with torch.autocast(device_type, enabled=False, cache_enabled=True):
                    expected = fn(x, expected_ctx, xs, mutate)
                before = backend.executions
                with torch.autocast(device_type, enabled=False, cache_enabled=True):
                    actual = compiled(x, ctx, xs, mutate)
                    self.assertEqual(torch.is_autocast_cache_enabled(), not mutate)
                self.assertEqual(actual[0], expected[0])
                self.assertEqual(actual[3], expected[3])
                self.assertIs(actual[1], ctx)
                self.assertIs(actual[2], ctx)
                self.assertEqual(
                    ctx.prev_cache_enabled, expected_ctx.prev_cache_enabled
                )
                self.assertEqual(
                    torch.autograd.grad(actual[0].sum(), x)[0],
                    torch.autograd.grad(expected[0].sum(), x)[0],
                )
                self.assertGreater(backend.executions, before)
                counts.append(len(backend.graphs))
        self.assertGreater(counts[0], 0)
        self.assertGreater(counts[1], counts[0])
        self.assertEqual(counts[1], counts[2])

    @parametrize("constant_position", ["inner", "outer"])
    def test_autocast_constant_source_fullgraph(self, device, constant_position):
        device_type = torch.device(device).type
        fixed = torch.autocast(device_type)
        eager_fixed = torch.autocast(device_type)

        @torch._dynamo.assume_constant_result
        def constant_context():
            return fixed

        def body(x, incoming, constant):
            outer, inner = (
                (incoming, constant)
                if constant_position == "inner"
                else (constant, incoming)
            )
            with outer as entered_outer:
                with inner as entered_inner:
                    result = x.sin() + x.cos()
            return result, entered_outer, entered_inner, outer.prev, inner.prev

        def fn(x, incoming):
            return body(x, incoming, constant_context())

        x = torch.ones(4, device=device, dtype=torch.float64, requires_grad=True)
        backend = ExecutingBackend()
        compiled = torch.compile(fn, backend=backend, fullgraph=True)
        for alias in (False, False, True, False):
            incoming = fixed if alias else torch.autocast(device_type)
            with torch.autocast(device_type, enabled=False):
                if alias:
                    with self.assertRaisesRegex(
                        torch._dynamo.exc.Unsupported, "Reentrant sourced autocast"
                    ):
                        compiled(x, incoming)
                else:
                    expected = body(x, torch.autocast(device_type), eager_fixed)
                    actual = compiled(x, incoming)
                    self.assertEqual(actual[0], expected[0])
                    self.assertEqual(actual[3:], expected[3:])
                    outer, inner = (
                        (incoming, fixed)
                        if constant_position == "inner"
                        else (fixed, incoming)
                    )
                    self.assertIs(actual[1], outer)
                    self.assertIs(actual[2], inner)
                    self.assertEqual(
                        torch.autograd.grad(actual[0].sum(), x)[0],
                        torch.autograd.grad(expected[0].sum(), x)[0],
                    )
                self.assertFalse(torch.is_autocast_enabled(device_type))
        self.assertEqual(len(backend.graphs), 1)
        self.assertEqual(backend.executions, 3)

    def test_autocast_distinct_source_fullgraph(self, device):
        device_type = torch.device(device).type

        def fn(x, outer, inner):
            with outer as entered_outer:
                with inner as entered_inner:
                    result = x.sin() + x.cos()
            return result, entered_outer, entered_inner, outer.prev, inner.prev

        x = torch.ones(4, device=device, dtype=torch.float64, requires_grad=True)
        backend = ExecutingBackend()
        compiled = torch.compile(fn, backend=backend, fullgraph=True)
        for alias in (False, False, True, False):
            outer = torch.autocast(device_type)
            inner = outer if alias else torch.autocast(device_type)
            with torch.autocast(device_type, enabled=False):
                if alias:
                    with self.assertRaisesRegex(
                        torch._dynamo.exc.Unsupported, "Reentrant sourced autocast"
                    ):
                        compiled(x, outer, inner)
                else:
                    actual = compiled(x, outer, inner)
                    self.assertEqual(actual[0], x.sin() + x.cos())
                    self.assertIs(actual[1], outer)
                    self.assertIs(actual[2], inner)
                    self.assertEqual(actual[3:], (False, True))
                self.assertFalse(torch.is_autocast_enabled(device_type))
        self.assertEqual(len(backend.graphs), 1)
        self.assertEqual(backend.executions, 3)

    @parametrize("fullgraph", [False, True])
    def test_autocast_source_graph_break_scope(self, device, fullgraph):
        device_type = torch.device(device).type

        def fn(x, ctx, do_break):
            with ctx as entered:
                result = x.sin()
                if do_break:
                    torch._dynamo.graph_break()
            return result, entered, torch.is_autocast_enabled(device_type)

        x = torch.ones(4, device=device, requires_grad=True)
        backend = ExecutingBackend()
        compiled = torch.compile(fn, backend=backend, fullgraph=fullgraph)
        ctx = torch.autocast(device_type, enabled=False)
        before = torch.is_autocast_enabled(device_type)
        if fullgraph:
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported,
                r"Call to `torch\._dynamo\.graph_break\(\)`",
            ):
                compiled(x, ctx, True)
        else:
            actual = compiled(x, ctx, True)
            self.assertEqual(actual[0], x.sin())
            self.assertIs(actual[1], ctx)
            self.assertEqual(actual[2], before)
        self.assertEqual(torch.is_autocast_enabled(device_type), before)
        self.assertEqual(len(backend.graphs), 0)
        self.assertEqual(backend.executions, 0)
        for _ in range(2):
            ctx = torch.autocast(device_type, enabled=False)
            actual = compiled(x, ctx, False)
            self.assertEqual(actual[0], x.sin())
            self.assertIs(actual[1], ctx)
            self.assertEqual(actual[2], before)
            self.assertEqual(torch.is_autocast_enabled(device_type), before)
        self.assertEqual(len(backend.graphs), 1)
        self.assertEqual(backend.executions, 2)

    @skipIfNotPy312
    @parametrize("nested", [False, True])
    @parametrize("direct", [False, True])
    def test_comprehension_autocast_pending_source(self, device, nested, direct):
        device_type = torch.device(device).type

        def fn(x, ctx, xs):
            ys = [t * 2 if t.sum() > 0 else t for t in xs]
            ctx._enabled = False
            if direct:
                entered = ctx.__enter__()
                matrix = x @ x
                enabled = torch.is_autocast_enabled(device_type)
                exited = ctx.__exit__(None, None, None)
            else:
                with ctx as entered:
                    matrix = x @ x
                    enabled = torch.is_autocast_enabled(device_type)
                exited = False
            return matrix, matrix + sum(ys), entered, ctx, ctx._enabled, enabled, exited

        x = torch.ones(4, 4, device=device, requires_grad=True)
        xs = [torch.ones_like(x), -torch.ones_like(x)]
        backend = EagerAndRecordGraphs()
        compiled = torch.compile(fn, backend=backend)
        before = torch.is_autocast_enabled(device_type)
        counts = []
        with torch._dynamo.config.patch(nested_graph_breaks=nested):
            for _ in range(2):
                ctx = torch.autocast(device_type, dtype=torch.bfloat16)
                expected_ctx = torch.autocast(device_type, dtype=torch.bfloat16)
                expected = fn(x, expected_ctx, xs)
                actual = compiled(x, ctx, xs)
                self.assertEqual(actual[:2], expected[:2])
                self.assertEqual(actual[0].dtype, torch.float32)
                self.assertIs(actual[2], ctx)
                self.assertIs(actual[3], ctx)
                self.assertEqual(actual[4:], expected[4:])
                self.assertFalse(ctx._enabled)
                self.assertEqual(torch.is_autocast_enabled(device_type), before)
                actual_grad = torch.autograd.grad(actual[1].sum(), x)[0]
                expected_grad = torch.autograd.grad(expected[1].sum(), x)[0]
                self.assertEqual(actual_grad, expected_grad)
                counts.append(len(backend.graphs))
        self.assertGreater(counts[0], 0)
        self.assertEqual(counts[0], counts[1])

    @parametrize("nested", [False, True])
    @parametrize("context", ["nullcontext", "autocast"])
    @parametrize("stack", [False, True])
    def test_graph_break_sourced_context_identity(self, device, nested, context, stack):
        def broken(x):
            torch._dynamo.graph_break()
            return x.cos()

        def body(x, ctx):
            alias = ctx
            if stack:
                stack_ctx, result, stack_alias = ctx, x.sin() + broken(x), alias
                with stack_alias:
                    return result, stack_ctx, stack_alias
            prefix = x.sin()
            torch._dynamo.graph_break()
            with alias:
                return prefix + x.cos(), ctx, alias

        def fn(x, ctx):
            return body(x, ctx)

        x = torch.ones(4, device=device, dtype=torch.float64, requires_grad=True)
        contexts = [
            contextlib.nullcontext()
            if context == "nullcontext"
            else torch.autocast(device_type=device)
            for _ in range(2)
        ]
        backend = EagerAndRecordGraphs()
        compiled = torch.compile(fn if nested else body, backend=backend)
        before = torch.is_autocast_enabled(device)
        counts = []
        with torch._dynamo.config.patch(nested_graph_breaks=nested):
            for ctx in (contexts[0], contexts[0], contexts[1]):
                expected = body(x, ctx)
                actual = compiled(x, ctx)
                self.assertEqual(actual[0], expected[0])
                self.assertIs(actual[1], ctx)
                self.assertIs(actual[2], ctx)
                self.assertEqual(torch.is_autocast_enabled(device), before)
                counts.append(len(backend.graphs))
        self.assertGreater(counts[0], 0)
        self.assertEqual(counts, [counts[0]] * 3)

    @skipIfNotPy312
    @parametrize("nested", [False, True])
    @parametrize("active", [False, True])
    def test_comprehension_autocast_subclass_effects(self, device, nested, active):
        class CountingAutocast(torch.autocast):
            def __init__(self):
                super().__init__(device, enabled=False)
                self.enters = 0
                self.exits = 0

            def __enter__(self):
                self.enters += 1
                return super().__enter__()

            def __exit__(self, *args):
                self.exits += 1
                return super().__exit__(*args)

        if active:

            def fn(x, ctx, xs, fail):
                with ctx:
                    ys = [t * 2 if t.sum() > 0 else t for t in xs]
                    if fail:
                        raise Boom("body")
                    return x.sin() + sum(ys), ctx
        else:

            def fn(x, ctx, xs, fail):
                ys = [t * 2 if t.sum() > 0 else t for t in xs]
                with ctx:
                    if fail:
                        raise Boom("body")
                    return x.sin() + sum(ys), ctx

        x = torch.ones(4, device=device, dtype=torch.float64, requires_grad=True)
        xs = [torch.ones_like(x), -torch.ones_like(x)]
        expected_ctx, ctx = CountingAutocast(), CountingAutocast()
        compiled = torch.compile(fn, backend="eager")
        before = torch.is_autocast_enabled(device)
        with torch._dynamo.config.patch(nested_graph_breaks=nested):
            for count, fail in enumerate((False, True, False), 1):
                if fail:
                    with self.assertRaisesRegex(Boom, "body"):
                        fn(x, expected_ctx, xs, fail)
                    with self.assertRaisesRegex(Boom, "body"):
                        compiled(x, ctx, xs, fail)
                else:
                    expected = fn(x, expected_ctx, xs, fail)
                    actual = compiled(x, ctx, xs, fail)
                    self.assertEqual(actual[0], expected[0])
                    self.assertIs(actual[1], ctx)
                self.assertEqual((ctx.enters, ctx.exits), (count, count))
                self.assertEqual(
                    (ctx.enters, ctx.exits), (expected_ctx.enters, expected_ctx.exits)
                )
                self.assertEqual(torch.is_autocast_enabled(device), before)
                self.assertTrue(torch.is_grad_enabled())

    @skipIfNotPy312
    @parametrize("nested", [False, True])
    @parametrize("payload_kind", ["none", "object", "list"])
    def test_comprehension_unused_input_guards(self, device, nested, payload_kind):
        def fn(x, xs, payload):
            prefix = x.sin()
            ys = [t * 2 if t.sum() > 0 else t for t in xs]
            return prefix + sum(ys), payload

        x = torch.ones(4, device=device, dtype=torch.float64)
        xs = [torch.ones_like(x), -torch.ones_like(x)]
        payload = {"none": None, "object": object(), "list": []}[payload_kind]
        backend = EagerAndRecordGraphs()
        compiled = torch.compile(fn, backend=backend)
        with torch._dynamo.config.patch(nested_graph_breaks=nested):
            for arg in (1, payload, payload):
                actual = compiled(x, xs, arg)
                self.assertEqual(actual[0], fn(x, xs, arg)[0])
                self.assertIs(actual[1], arg)
        prefix_graphs = [
            gm
            for gm in backend.graphs
            if any(node.target == "sin" for node in gm.graph.nodes)
        ]
        self.assertEqual(len(prefix_graphs), 1)

    @skipIfNotPy312
    @parametrize("nested", [False, True])
    def test_comprehension_dead_context(self, device, nested):
        class Holder:
            pass

        def fn(x, xs):
            holder = Holder()
            holder.ctx = torch.no_grad()
            del holder
            ys = [t * 2 if t.sum() > 0 else t for t in xs]
            return x.sin() + sum(ys), torch.is_grad_enabled()

        x = torch.ones(4, device=device, dtype=torch.float64, requires_grad=True)
        xs = [torch.ones_like(x), -torch.ones_like(x)]
        expected = fn(x, xs)
        backend = EagerAndRecordGraphs()
        compiled = torch.compile(fn, backend=backend)
        counts = []
        with torch._dynamo.config.patch(nested_graph_breaks=nested):
            for _ in range(2):
                actual = compiled(x, xs)
                self.assertEqual(actual, expected)
                self.assertTrue(actual[0].requires_grad)
                self.assertTrue(torch.is_grad_enabled())
                counts.append(len(backend.graphs))
        self.assertGreater(counts[0], 0)
        self.assertEqual(counts[0], counts[1])

    @skipIfNotPy312
    @parametrize("nested", [False, True])
    def test_comprehension_context_skip_is_invocation_scoped(self, device, nested):
        def fn(x, xs, unsafe):
            ctx = torch.set_grad_enabled(False) if unsafe else None
            ys = [t * 2 if t.sum() > 0 else t for t in xs]
            result = x.sin() + sum(ys), torch.is_grad_enabled()
            if ctx is not None:
                ctx.__exit__(None, None, None)
            return result

        x = torch.ones(4, device=device, dtype=torch.float64, requires_grad=True)
        xs = [torch.ones_like(x), -torch.ones_like(x)]
        backend = EagerAndRecordGraphs()
        compiled = torch.compile(fn, backend=backend)
        counts = []
        with torch._dynamo.config.patch(nested_graph_breaks=nested):
            for unsafe in (True, False, False):
                actual = compiled(x, xs, unsafe)
                self.assertEqual(actual, fn(x, xs, unsafe))
                self.assertEqual(actual[0].requires_grad, not unsafe)
                self.assertEqual(actual[1], not unsafe)
                self.assertTrue(torch.is_grad_enabled())
                counts.append(len(backend.graphs))
        self.assertEqual(counts[0], 0)
        self.assertGreater(counts[1], 0)
        self.assertEqual(counts[1], counts[2])


class CtxManagerTestsDevice(torch._dynamo.test_case.TestCase):
    def test_stream_context_manager1(self, device):
        def fn(x):
            s = torch.Stream(device=device)
            x = torch.mul(x, 5)
            x = torch.add(x, 2)
            current_stream = torch.accelerator.current_stream()
            s.wait_stream(current_stream)
            with s:
                x = torch.relu(x)
            current_stream.wait_stream(s)
            x = torch.add(x, 1)
            x = torch.cos(x)
            return x

        x = torch.randn((2, 2), device=device)
        ref = fn(x)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 1)
        self.assertExpectedInline(str(cnts.op_count), """9""")

    @unittest.expectedFailure  # https://github.com/pytorch/pytorch/issues/118204
    def test_stream_across_graph_break(self, device):
        def fn(x):
            s = torch.Stream(device=device)
            x = torch.mul(x, 5)
            x = torch.add(x, 2)

            print("foo")

            current_stream = torch.accelerator.current_stream()
            s.wait_stream(current_stream)

            with s:
                x = torch.relu(x)

            current_stream.wait_stream(s)
            x = torch.add(x, 1)
            x = torch.cos(x)
            return x

        x = torch.randn((2, 2), device=device)
        ref = fn(x)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 9)

    @unittest.expectedFailure  # https://github.com/pytorch/pytorch/issues/118204
    def test_stream_context_manager2(self, device):
        def fn(x, s):
            x = torch.mul(x, 5)
            x = torch.add(x, 2)

            current_stream = torch.accelerator.current_stream()
            s.wait_stream(current_stream)

            with s:
                x = torch.relu(x)

            current_stream.wait_stream(s)
            with current_stream:
                x = torch.relu(x)

            s2 = torch.Stream(device=device)
            s2.wait_stream(current_stream)
            with s2:
                x = torch.relu(x)

            current_stream.wait_stream(s2)
            x = torch.add(x, 1)
            x = torch.cos(x)
            return x

        x = torch.randn((2, 2), device=device)
        s = torch.Stream(device=device)
        ref = fn(x, s)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        res = opt_fn(x, s)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 18)

    def test_stream_method(self, device):
        def fn(x):
            x = torch.mul(x, 1)
            x = torch.add(x, 2)

            new_stream = torch.Stream(device=device)
            cur_stream = torch.accelerator.current_stream()
            new_stream.wait_stream(cur_stream)

            with new_stream:
                x = torch.sin(x)
                x = torch.add(x, 3)

            cur_stream.wait_stream(new_stream)

            x = torch.add(x, 4)
            cur_stream.query()
            cur_stream.synchronize()

            with new_stream:
                x = torch.add(x, 5)
            new_stream.synchronize()

            x = torch.relu(x)
            x = torch.cos(x)
            return x

        x = torch.randn((2, 2), device=device)
        ref = fn(x)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 1)
        self.assertExpectedInline(str(cnts.op_count), """15""")

    def test_stream_compared_with_constant(self, device):
        def fn(x):
            x = torch.mul(x, 1)
            x = torch.add(x, 2)

            cur_stream = torch.accelerator.current_stream()
            if cur_stream is not None:
                return x + 1
            return x - 1

        def fn2(x):
            x = torch.mul(x, 1)
            x = torch.add(x, 2)

            cur_stream = torch.accelerator.current_stream()
            if cur_stream != "const_str":
                return x + 1
            return x - 1

        x = torch.randn((2, 2), device=device)
        ref = fn(x)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        opt_fn2 = torch.compile(fn2, backend=cnts, fullgraph=True)
        res = opt_fn(x)
        res2 = opt_fn2(x)
        self.assertEqual(ref, res)
        self.assertEqual(ref, res2)

    def test_stream_compared_with_stream(self, device):
        def fn(x, s0, s1):
            if s0 == s1:
                return x + 1
            else:
                return x - 1

        s0 = torch.Stream(device=device)
        s1 = torch.Stream(device=device)
        x = torch.randn(2, 2)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)

        ref0 = fn(x, s0, s1)
        res0 = opt_fn(x, s0, s1)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(ref0, res0)

        ref1 = fn(x, s1, s1)
        res1 = opt_fn(x, s1, s1)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(ref1, res1)

        torch._dynamo.reset()
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)

        ref1 = fn(x, s1, s1)
        res1 = opt_fn(x, s1, s1)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(ref1, res1)

        ref0 = fn(x, s0, s1)
        res0 = opt_fn(x, s0, s1)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(ref0, res0)

    @unittest.skip(
        "Will not support external events for now: https://github.com/pytorch/pytorch/issues/167257"
    )
    def test_event_reconstruct(self, device):
        def fn(x):
            e = torch.Event(device=device)
            x = torch.mul(x, 5)
            x = torch.add(x, 2)
            return x, e

        x = torch.randn((2, 2), device=device)
        ref = fn(x)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res = opt_fn(x)
        self.assertEqual(ref[0], res[0])
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 3)

    @unittest.skip(
        "Will not support external events for now: https://github.com/pytorch/pytorch/issues/167257"
    )
    def test_event_across_graph_break(self, device):
        def fn(x):
            e = torch.Event(device=device)
            e.record()
            x = torch.mul(x, 5)
            x = torch.add(x, 2)

            print("foo")

            torch.accelerator.current_stream().wait_event(e)
            x = torch.add(x, 1)
            x = torch.cos(x)
            return x, e

        x = torch.randn((2, 2), device=device)
        ref = fn(x)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        res = opt_fn(x)
        self.assertEqual(ref[0], res[0])
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 10)

    @unittest.skip(
        "Will not support external events for now: https://github.com/pytorch/pytorch/issues/167257"
    )
    def test_event_created_outside_of_graph(self, device):
        user_stream = torch.Stream(device=device)
        event = torch.Event(device=device)
        foo = torch.empty((2, 2), device=device)

        def func(foo):
            event.wait()
            return foo + 1, event

        x = torch.randn((1024, 1024), device=device)
        cnts = torch._dynamo.testing.CompileCounter()

        def run_iters(fn, compile=False):
            if compile:
                fn = torch.compile(fn, backend=cnts)
            for _ in range(10):
                with user_stream:
                    torch.mm(x, x, out=foo)
                    event.record()
                out = fn(foo)
                torch.accelerator.current_stream().synchronize()
            return out

        ref = run_iters(func, compile=False)
        res = run_iters(func, compile=True)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 4)

    @unittest.skip(
        "Will not support external events for now: https://github.com/pytorch/pytorch/issues/167257"
    )
    def test_event_method_create_stream_outside_of_compile(self, device):
        def fn(x, cur_stream, new_stream):
            x = torch.mul(x, 1)
            x = torch.add(x, 2)

            x = torch.add(x, 3)

            event = cur_stream.record_event()
            event.query()

            new_stream.wait_event(event)
            with new_stream:
                x = torch.add(x, 4)

            new_event = torch.Event(device=device)
            new_event.record(new_stream)

            new_event.wait(cur_stream)
            x = torch.add(x, 5)

            new_event.synchronize()

            x = torch.relu(x)
            x = torch.cos(x)
            return x

        x = torch.randn((2, 2), device=device)
        cur_stream = torch.accelerator.current_stream()
        new_stream = torch.Stream(device=device)
        ref = fn(x, cur_stream, new_stream)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        res = opt_fn(x, cur_stream, new_stream)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 1)
        self.assertExpectedInline(str(cnts.op_count), """16""")

    def test_event_method(self, device):
        def fn(x):
            x = torch.mul(x, 1)
            x = torch.add(x, 2)

            cur_stream = torch.accelerator.current_stream()
            new_stream = torch.Stream(device=device)

            x = torch.add(x, 3)

            event = cur_stream.record_event()
            event.query()

            new_stream.wait_event(event)
            with new_stream:
                x = torch.add(x, 4)

            new_event = torch.Event()
            new_event.record(new_stream)

            new_event.wait(cur_stream)
            x = torch.add(x, 5)

            new_event.synchronize()

            x = torch.relu(x)
            x = torch.cos(x)
            return x

        x = torch.randn((2, 2), device=device)
        ref = fn(x)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 1)
        self.assertExpectedInline(str(cnts.op_count), """17""")

    def test_device_context(self, device):
        device_mod = torch.get_device_module(device)

        def fn(x):
            with device_mod.device(x.device.index - 1):
                x = torch.sin(x + 1)
            return x

        x = torch.randn((2, 2), device=device)
        ref = fn(x)
        opt_fn = torch.compile(backend="eager", fullgraph=True)(fn)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    @onlyCUDA
    def test_autocast_bf16(self, device):
        if not torch.cuda.is_bf16_supported():
            raise unittest.SkipTest("requires bf16")

        device_type = torch.device(device).type

        class MyModule(torch.nn.Module):
            def forward(self, x):
                a_float32 = torch.rand((8, 8), device=device)
                b_float32 = torch.rand((8, 8), device=device)
                d_float32 = torch.rand((8, 8), device=device)

                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    e_float16 = torch.mm(a_float32, b_float32)
                    f_float16 = torch.mm(d_float32, e_float16)
                return f_float16

        module = MyModule()
        real = module(torch.tensor([0.5]))
        real_device = real.device
        real_dtype = real.dtype

        graph, _ = torch._dynamo.export(module)(torch.tensor([[0.0, 0], [0, 0]]))
        exported = graph(torch.tensor([0.5]))
        self.assertEqual(exported.device, real_device)
        self.assertEqual(exported.dtype, real_dtype)

        self.assertEqual(exported.device.type, device_type)
        self.assertEqual(exported.device.index, 0)
        self.assertEqual(exported.dtype, torch.bfloat16)

    # autocast with float64 not support on XPU
    @onlyCUDA
    def test_amp_autocast(self, device):
        device_type = torch.device(device).type

        class MyModule(torch.nn.Module):
            def forward(self, x):
                a_float32 = torch.rand((8, 8), device=device)
                b_float32 = torch.rand((8, 8), device=device)

                with torch.autocast(device_type=device_type, dtype=torch.float64):
                    c_float64 = torch.mm(a_float32, b_float32)
                return c_float64

        module = MyModule()
        real = module(torch.tensor([0.5]))
        real_device = real.device
        real_dtype = real.dtype

        graph, _ = torch._dynamo.export(module)(torch.tensor([[0.0, 0], [0, 0]]))
        exported = graph(torch.tensor([0.5]))
        self.assertEqual(exported.device, real_device)
        self.assertEqual(exported.dtype, real_dtype)

        self.assertEqual(exported.device.type, device_type)
        self.assertEqual(exported.device.index, 0)
        self.assertEqual(exported.dtype, torch.float64)

    @onlyCUDA
    def test_autocast_float64(self, device):
        device_type = torch.device(device).type

        class MyModule(torch.nn.Module):
            def forward(self, x):
                a_float32 = torch.rand((8, 8), device=device)
                b_float32 = torch.rand((8, 8), device=device)
                d_float32 = torch.rand((8, 8), device=device)

                with torch.autocast(device_type=device_type, dtype=torch.float64):
                    e_float64 = torch.mm(a_float32, b_float32)
                    f_float64 = torch.mm(d_float32, e_float64)
                return f_float64

        module = MyModule()
        real = module(torch.tensor([0.5]))
        real_device = real.device
        real_dtype = real.dtype

        graph, _ = torch._dynamo.export(module)(torch.tensor([[0.0, 0], [0, 0]]))
        exported = graph(torch.tensor([0.5]))
        self.assertEqual(exported.device, real_device)
        self.assertEqual(exported.dtype, real_dtype)

        self.assertEqual(exported.device.index, 0)
        self.assertEqual(exported.dtype, torch.float64)

    def test_autocast_device_context(self, device):
        device_type = torch.device(device).type

        class MyModule(torch.nn.Module):
            def forward(self, x):
                a_float32 = torch.rand((8, 8), device=device)
                b_float32 = torch.rand((8, 8), device=device)
                d_float32 = torch.rand((8, 8), device=device)

                with torch.autocast(device_type):
                    e_float64 = torch.mm(a_float32, b_float32)
                    f_float64 = torch.mm(d_float32, e_float64)
                return f_float64

        module = MyModule()
        real = module(torch.tensor([0.5]))
        real_device = real.device
        real_dtype = real.dtype

        graph, _ = torch._dynamo.export(module)(torch.tensor([[0.0, 0], [0, 0]]))
        exported = graph(torch.tensor([0.5]))
        self.assertEqual(exported.device, real_device)
        self.assertEqual(exported.dtype, real_dtype)

        self.assertEqual(exported.device.index, 0)

    def test_autocast_arguments_binding(self, device):
        device_type = torch.device(device).type

        def f1(x):
            with torch.autocast(device_type=device_type, enabled=False):
                x = torch.sin(x + 1)
            return x

        def f2(x):
            with torch.autocast(device_type="cpu", enabled=False):
                x = torch.cos(x + 1)
            return x

        x = torch.rand([2, 3])
        ref1 = f1(x)
        ref2 = f2(x)
        opt_f1 = torch.compile(backend="eager")(f1)
        opt_f2 = torch.compile(backend="eager")(f2)
        res1 = opt_f1(x)
        res2 = opt_f2(x)
        self.assertTrue(same(ref1, res1))
        self.assertTrue(same(ref2, res2))

    def test_autocast_decorator(self, device):
        device_type = torch.device(device).type

        def autocast_func(orig_func):
            @torch.amp.autocast(device_type=device_type, dtype=torch.float16)
            def new_fwd(*args, **kwargs):
                return orig_func(*args, **kwargs)

            return new_fwd

        def autocast_func_device(orig_func):
            @torch.autocast(device_type=device_type, dtype=torch.float16)
            def new_fwd(*args, **kwargs):
                return orig_func(*args, **kwargs)

            return new_fwd

        def autocast_func_cpu(orig_func):
            @torch.autocast(device_type="cpu", dtype=torch.float16)
            def new_fwd(*args, **kwargs):
                return orig_func(*args, **kwargs)

            return new_fwd

        def mm(a, b):
            return torch.mm(a, b)

        mm_float16 = autocast_func(mm)
        mm_float16_device = autocast_func_device(mm)
        mm_float16_cpu = autocast_func_cpu(mm)

        def fn(a, b):
            return mm_float16(a, b), mm_float16_device(a, b), mm_float16_cpu(a, b)

        a_float32 = torch.rand((8, 8), device=device)
        b_float32 = torch.rand((8, 8), device=device)

        ref = fn(a_float32, b_float32)
        opt_fn = torch.compile(backend="eager", fullgraph=True)(fn)
        res = opt_fn(a_float32, b_float32)
        self.assertTrue(same(ref, res))
        self.assertTrue(res[0].dtype == torch.float16)
        self.assertTrue(res[1].dtype == torch.float16)


class ContextlibContextManagerTests(torch._dynamo.test_case.TestCase):
    def setUp(self):
        super().setUp()
        self._prev = torch._dynamo.config.enable_trace_contextlib
        self._u_prev = torch._dynamo.config.enable_trace_unittest
        torch._dynamo.config.enable_trace_contextlib = True
        torch._dynamo.config.enable_trace_unittest = True

    def tearDown(self):
        super().tearDown()
        torch._dynamo.config.enable_trace_contextlib = self._prev
        torch._dynamo.config.enable_trace_unittest = self._u_prev

    def test_ctx_basic0(self):
        @contextlib.contextmanager
        def set_default_dtype(dtype):
            old_dtype = torch.get_default_dtype()
            try:
                torch.set_default_dtype(dtype)
                yield
            finally:
                torch.set_default_dtype(old_dtype)

        eager = EagerAndRecordGraphs()

        @torch.compile(backend=eager, fullgraph=True)
        def fn():
            with set_default_dtype(torch.float64):
                x = torch.tensor([3.0, 3.0 + 5.0j])
            return x

        y = fn()
        self.assertEqual(y.dtype, torch.complex128)
        graph = eager.graphs[0]
        actual = normalize_gm(graph.print_readable(False))

        self.assertExpectedInline(
            actual,
            """\
class GraphModule(torch.nn.Module):
    def forward(self):
        set_default_dtype = torch.set_default_dtype(torch.float64);  set_default_dtype = None

        tensor: "c128[2]" = torch.tensor([3.0, (3+5j)])

        set_default_dtype_1 = torch.set_default_dtype(torch.float32);  set_default_dtype_1 = None
        return (tensor,)
""",
        )

    def test_ctx_basic1(self):
        @contextlib.contextmanager
        def compute_sin(x):
            try:
                yield x.sin()
            finally:
                pass

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            with compute_sin(x) as y:
                return y.cos()

        x = torch.tensor([1.0])
        y = fn(x)
        self.assertEqual(y, x.sin().cos())

    def test_change_parent_nonlocal_0(self):
        # test if a nonlocal actually gets propagated
        z = 0
        k = 0

        def create_ctx():
            @contextmanager
            def ctx(x):
                nonlocal z
                nonlocal k
                try:
                    k = 100
                    yield x.sin()
                finally:
                    pass

            return ctx

        def run_ctx(ctx, x):
            nonlocal z
            with ctx(x) as y:
                z = k
                return y.cos()

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            ctx = create_ctx()
            return run_ctx(ctx, x)

        x = torch.tensor([1.0])
        y = fn(x)
        self.assertEqual(y, x.sin().cos())
        self.assertEqual(z, 100)
        self.assertEqual(k, 100)

    def test_change_parent_nonlocal_1(self):
        # test if finally is executed and it is reading the correct variable
        z = 1
        k = 2

        def create_ctx():
            @contextmanager
            def ctx(x):
                nonlocal z
                nonlocal k
                try:
                    yield x.sin()
                finally:
                    k = z

            return ctx

        def run_ctx(ctx, x):
            nonlocal z
            z = 100
            with ctx(x) as y:
                return y.cos()

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            ctx = create_ctx()
            return run_ctx(ctx, x)

        x = torch.tensor([1.0])
        y = fn(x)
        self.assertEqual(y, x.sin().cos())
        self.assertEqual(z, 100)
        self.assertEqual(k, 100)

    def test_globals_change_in_other_file(self):
        @contextmanager
        def update_global_ctx():
            global _variable, _variable1
            try:
                _variable += 1
                _variable1 += 1
                yield
            finally:
                pass

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            with update_global_ctx():
                pass

            with test_functions.update_global_ctx(x) as a:
                # Ensure that the updated global values are read
                test_functions.constant3(2, 3)
                return x * a * (_variable + _variable1 + test_functions._variable)

        res = fn(torch.ones(10))
        self.assertEqual(_variable, 1)
        self.assertEqual(_variable1, 1)
        # Ensure that the reconstructed bytecode updates the global value in the
        # other file.
        self.assertEqual(test_functions._variable, 1)
        self.assertEqual(res, 3 * torch.ones(10))

    def test_change_parent_global_0(self):
        # test if a global actually gets propagated
        global z_glb, k_glb
        z_glb, k_glb = 0, 0

        def create_ctx():
            @contextmanager
            def ctx(x):
                global k_glb
                try:
                    k_glb = 100
                    yield x.sin()
                finally:
                    pass

            return ctx

        def run_ctx(ctx, x):
            global z_glb
            with ctx(x) as y:
                z_glb = k_glb
                return y.cos()

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            ctx = create_ctx()
            return run_ctx(ctx, x)

        x = torch.tensor([1.0])
        y = fn(x)
        self.assertEqual(y, x.sin().cos())
        self.assertEqual(z_glb, 100)
        self.assertEqual(k_glb, 100)

    def test_change_parent_global_1(self):
        # test if finally is executed and it is reading the correct variable
        global z_glb, k_glb
        z_glb, k_glb = 0, 0

        def create_ctx():
            @contextmanager
            def ctx(x):
                global z_glb, k_glb
                try:
                    yield x.sin()
                finally:
                    k_glb = z_glb

            return ctx

        def run_ctx(ctx, x):
            global z_glb
            z_glb = 100
            with ctx(x) as y:
                return y.cos()

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            ctx = create_ctx()
            return run_ctx(ctx, x)

        x = torch.tensor([1.0])
        y = fn(x)
        self.assertEqual(y, x.sin().cos())
        self.assertEqual(z_glb, 100)
        self.assertEqual(k_glb, 100)

    def test_change_parent_0(self):
        def create_ctx():
            @contextlib.contextmanager
            def ctx(x):
                try:
                    yield x.sin()
                finally:
                    pass

            return ctx

        def run_ctx(ctx, x):
            with ctx(x) as y:
                return y.cos()

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            ctx = create_ctx()
            return run_ctx(ctx, x)

        x = torch.tensor([1.0])
        y = fn(x)
        self.assertEqual(y, x.sin().cos())

    def test_change_parent_1(self):
        def create_ctx(x):
            @contextlib.contextmanager
            def ctx():
                try:
                    yield x.sin()
                finally:
                    pass

            return ctx

        def run_ctx(ctx):
            with ctx() as y:
                return y.cos()

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            ctx = create_ctx(x)
            return run_ctx(ctx)

        x = torch.tensor([1.0])
        y = fn(x)
        self.assertEqual(y, x.sin().cos())

    def test_graph_break_inside_ctx(self):
        @contextlib.contextmanager
        def whoo(x):
            y = x.tan()
            try:
                torch._dynamo.graph_break()
                yield y
            finally:
                pass

        def f(x):
            y = x.sin()
            with whoo(x) as z:
                y += z.neg()
            y += x.cos()
            return y

        x = torch.randn(2)
        expected = f(x)
        eager = EagerAndRecordGraphs()
        out = torch.compile(backend=eager, fullgraph=False)(f)(x)
        self.assertEqual(expected, out)
        # no graph will be generated as we will skip all frames due to the graph break
        self.assertEqual(len(eager.graphs), 0)

    def test_graph_break_inside_ctx_with_side_effects(self):
        L = []

        @contextlib.contextmanager
        def whoo(x):
            y = x.tan()
            try:
                L.append(x.sin())
                torch._dynamo.graph_break()
                yield y
            finally:
                L.append(x.cos())

        def f(x):
            y = x.sin()
            with whoo(x) as z:
                y += z.neg()
            y += x.cos()
            return y

        x = torch.randn(2)
        eager = EagerAndRecordGraphs()
        y = torch.compile(backend=eager, fullgraph=False)(f)(x)
        self.assertEqual(y, x.sin() + x.tan().neg() + x.cos())
        self.assertEqual(L, [x.sin(), x.cos()])
        # no graph will be generated as we will skip all frames due to the graph break
        self.assertEqual(len(eager.graphs), 0)

    def test_graph_break_inside_ctx_1(self):
        @contextlib.contextmanager
        def whoo(x):
            y = x.tan()
            try:
                torch._dynamo.graph_break()
                yield y
            finally:
                pass

        def bar(x):
            with whoo(x) as z:
                return z.neg()

        def f(x):
            return x.sin() + bar(x) + x.cos()

        x = torch.randn(2)
        expected = f(x)
        eager = EagerAndRecordGraphs()
        out = torch.compile(backend=eager, fullgraph=False)(f)(x)
        self.assertEqual(expected, out)
        self.assertEqual(len(eager.graphs), 2)
        self.assertExpectedInline(
            normalize_gm(eager.graphs[0].print_readable(False)),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[2]"):
        l_x_ = L_x_

        sin: "f32[2]" = l_x_.sin();  l_x_ = None
        return (sin,)
""",
        )
        self.assertExpectedInline(
            normalize_gm(eager.graphs[1].print_readable(False)),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_stack0_: "f32[2]", L_stack1_: "f32[2]", L_x_: "f32[2]"):
        l_stack0_ = L_stack0_
        l_stack1_ = L_stack1_
        l_x_ = L_x_

        add: "f32[2]" = l_stack0_ + l_stack1_;  l_stack0_ = l_stack1_ = None
        cos: "f32[2]" = l_x_.cos();  l_x_ = None
        add_1: "f32[2]" = add + cos;  add = cos = None
        return (add_1,)
""",
        )

    def test_graph_break_inside_ctx_2(self):
        @contextlib.contextmanager
        def whoo(x):
            try:
                torch._dynamo.graph_break()
                yield x.cos()
            finally:
                pass

        def g(x):
            return x.neg() + x.acos()

        def f(x):
            y = x.sin()
            with whoo(x) as z:
                y += g(z)
            y += y.tan()
            return y

        x = torch.randn(2)
        expected = f(x)
        eager = EagerAndRecordGraphs()
        out = torch.compile(backend=eager, fullgraph=False)(f)(x)
        self.assertEqual(expected, out)
        self.assertEqual(len(eager.graphs), 1)

    def test_graph_break_before___enter__(self):
        @contextlib.contextmanager
        def whoo(x):
            try:
                yield x + 1
            finally:
                pass

        def fn(x):
            ctx = whoo(x)
            torch._dynamo.graph_break()
            y = ctx.__enter__()
            ctx.__exit__(None, None, None)
            return y

        x = torch.tensor([1.0])
        expected = fn(x)
        result = torch.compile(fn, backend="eager", fullgraph=False)(x)
        self.assertEqual(expected, result)

    def test_graph_break_in_finally(self):
        z = []

        @contextlib.contextmanager
        def whoo(x):
            nonlocal z
            try:
                z.append(x)
                yield x.sin()
            finally:
                torch._dynamo.graph_break()
                z.append(x.cos())

        def fn(x):
            ctx = whoo(x)
            y = ctx.__enter__()
            ctx.__exit__(None, None, None)
            return y

        x = torch.tensor([1.0])
        eager = EagerAndRecordGraphs()
        out = torch.compile(backend=eager, fullgraph=False)(fn)(x)
        self.assertEqual(out, x.sin())
        self.assertEqual(z, [x, x.cos()])
        self.assertEqual(len(eager.graphs), 0)

    def test_graph_break_inside___enter__(self):
        @contextlib.contextmanager
        def whoo(x):
            try:
                torch._dynamo.graph_break()
                yield x + 1
            finally:
                pass

        def fn(x):
            ctx = whoo(x)
            y = ctx.__enter__()
            ctx.__exit__(None, None, None)
            return y

        x = torch.tensor([1.0])
        expected = fn(x)

        eager = EagerAndRecordGraphs()
        out = torch.compile(backend=eager, fullgraph=False)(fn)(x)
        self.assertEqual(expected, out)
        self.assertEqual(len(eager.graphs), 0)

    def test_graph_break_after___enter__(self):
        @contextlib.contextmanager
        def whoo(x):
            try:
                yield x + 1
            finally:
                pass

        def fn(x):
            ctx = whoo(x)
            try:
                y = ctx.__enter__()
                torch._dynamo.graph_break()
            finally:
                ctx.__exit__(None, None, None)
            return y

        x = torch.tensor([1.0])
        expected = fn(x)

        eager = EagerAndRecordGraphs()
        out = torch.compile(backend=eager, fullgraph=False)(fn)(x)
        self.assertEqual(expected, out)
        self.assertEqual(len(eager.graphs), 0)

    def test_graph_break_before_and_after___enter__(self):
        @contextlib.contextmanager
        def whoo(x):
            try:
                yield x + 1
            finally:
                pass

        def fn(x):
            ctx = whoo(x)
            try:
                torch._dynamo.graph_break()
                y = ctx.__enter__()
                torch._dynamo.graph_break()
            finally:
                ctx.__exit__(None, None, None)
            return y

        x = torch.tensor([1.0])
        expected = fn(x)

        eager = EagerAndRecordGraphs()
        out = torch.compile(backend=eager, fullgraph=False)(fn)(x)
        self.assertEqual(expected, out)
        self.assertEqual(len(eager.graphs), 0)

    def test_graph_break_before___enter___and_disable___exit__(self):
        @contextlib.contextmanager
        def whoo(x):
            try:
                yield x + 1
            finally:
                pass

        def fn(x):
            ctx = whoo(x)
            try:
                torch._dynamo.graph_break()
                y = ctx.__enter__()
            finally:

                @torch._dynamo.disable
                def g():
                    ctx.__exit__(None, None, None)

                g()
            return y

        x = torch.tensor([1.0])
        expected = fn(x)

        eager = EagerAndRecordGraphs()
        out = torch.compile(backend=eager, fullgraph=False)(fn)(x)
        self.assertEqual(expected, out)
        self.assertEqual(len(eager.graphs), 0)

    def test_disable___enter__(self):
        def h(x):
            return x.cos()

        @contextlib.contextmanager
        def whoo(x):
            try:
                yield h(x) + 1
            finally:
                pass

        def fn(x):
            ctx = whoo(x)

            @torch._dynamo.disable
            def g():
                return ctx.__enter__()

            y = g()
            ctx.__exit__(None, None, None)
            return y

        x = torch.tensor([1.0])
        expected = fn(x)
        result = torch.compile(fn, backend="eager", fullgraph=False)(x)
        self.assertEqual(expected, result)

    def test_disable___exit__(self):
        def h(x):
            return x.cos()

        @contextlib.contextmanager
        def whoo(x):
            try:
                yield h(x) + 1
            finally:
                pass

        def fn(x):
            ctx = whoo(x)
            y = ctx.__enter__()

            @torch._dynamo.disable
            def g():
                ctx.__exit__(None, None, None)

            g()

            return y

        x = torch.tensor([1.0])
        expected = fn(x)
        result = torch.compile(fn, backend="eager", fullgraph=False)(x)
        self.assertEqual(expected, result)

    def test_contextmanager_as_argument(self):
        def h(x):
            return x.cos()

        @contextlib.contextmanager
        def whoo(x):
            try:
                yield h(x) + 1
            finally:
                pass

        def fn(x, ctx):
            y = ctx.__enter__()
            ctx.__exit__(None, None, None)
            return x + y

        x = torch.tensor([1.0])
        expected = fn(x, whoo(x))

        eager = EagerAndRecordGraphs()
        out = torch.compile(backend=eager, fullgraph=False)(fn)(x, whoo(x))
        self.assertEqual(expected, out)
        self.assertEqual(len(eager.graphs), 2)

    def test_return_new_contextmanager(self):
        L = []

        def h(x):
            return x.cos()

        @contextlib.contextmanager
        def whoo(x):
            try:
                L.append(x.sin())
                yield h(x) + 1
            finally:
                L.append(x.cos())

        def fn(x):
            ctx = whoo(x)
            return x + 1, ctx

        x = torch.tensor([1.0])
        expected = fn(x)
        result = torch.compile(fn, backend="eager", fullgraph=False)(x)
        self.assertEqual(expected[0], result[0])
        self.assertEqual(type(expected[1]).__name__, type(result[1]).__name__)

    def test_return_advanced_contextmanager(self):
        L = []

        def h(x):
            return x.cos()

        @contextlib.contextmanager
        def whoo(x):
            try:
                L.append(x.sin())
                yield h(x) + 1
            finally:
                L.append(x.cos())

        def fn(x):
            ctx = whoo(x)
            y = ctx.__enter__()
            return x + y, ctx

        x = torch.tensor([1.0])
        expected = fn(x)
        result = torch.compile(fn, backend="eager", fullgraph=False)(x)
        self.assertEqual(expected[0], result[0])
        self.assertEqual(type(expected[1]).__name__, type(result[1]).__name__)

    def test_contextmanager_as_argument_only___enter__(self):
        L = []

        def h(x):
            return x.cos()

        @contextlib.contextmanager
        def whoo(x):
            try:
                L.append(x.sin())
                yield h(x) + 1
            finally:
                L.append(x.cos())

        def fn(x, ctx):
            y = ctx.__enter__()
            return x + y

        x = torch.tensor([1.0])
        ctx = whoo(x)
        eager = EagerAndRecordGraphs()
        y = torch.compile(backend=eager, fullgraph=False)(fn)(x, ctx)
        self.assertEqual(y, x + x.cos() + 1)
        self.assertEqual(L, [x.sin()])  # we should only have one item in L

        ctx.__exit__(None, None, None)
        self.assertEqual(L, [x.sin(), x.cos()])  # Two items now

        self.assertEqual(len(eager.graphs), 2)

    def test_contextmanager_as_argument_only___exit__(self):
        L = []

        def h(x):
            return x.cos()

        @contextlib.contextmanager
        def whoo(x):
            try:
                L.append(x.sin())
                yield h(x) + 1
            finally:
                L.append(x.cos())

        def fn(x, ctx):
            ctx.__exit__(None, None, None)
            return x.sin()

        x = torch.tensor([1.0])
        ctx = whoo(x)
        ctx.__enter__()
        self.assertEqual(L, [x.sin()])

        eager = EagerAndRecordGraphs()
        y = torch.compile(backend=eager, fullgraph=False)(fn)(x, ctx)
        self.assertEqual(y, x.sin())
        self.assertEqual(L, [x.sin(), x.cos()])
        self.assertEqual(len(eager.graphs), 1)

    def test_advanced_contextmanager_as_argument(self):
        def h(x):
            return x.cos()

        @contextlib.contextmanager
        def whoo(x):
            try:
                yield h(x) + 1
            finally:
                pass

        def fn(x, ctx):
            ctx.__exit__(None, None, None)
            return x + 1

        x = torch.tensor([1.0])
        ctx = whoo(x)
        y = ctx.__enter__()
        self.assertEqual(y, x.cos() + 1)
        z = torch.compile(backend="eager", fullgraph=False)(fn)(x, ctx)
        self.assertEqual(z, x + 1)

    def test_advanced_contextmanager_as_argument_error(self):
        def h(x):
            return x.cos()

        @contextlib.contextmanager
        def whoo(x):
            try:
                yield h(x) + 1
            finally:
                pass

        def fn(x, ctx):
            y = ctx.__enter__()
            ctx.__exit__(None, None, None)
            return y

        x = torch.tensor([1.0])
        ctx = whoo(x)
        y = ctx.__enter__()
        self.assertEqual(y, x.cos() + 1)

        with self.assertRaisesRegex(AttributeError, "args"):
            torch.compile(backend="eager", fullgraph=False)(fn)(x, ctx)

    def test_disable_ctx_manager(self):
        @contextlib.contextmanager
        def whoo(x):
            try:
                yield x + 1
            finally:
                pass

        @torch._dynamo.disable
        def g(x):
            with whoo(x) as y:
                return y

        def fn(x):
            return g(x)

        x = torch.tensor([1.0])
        expected = fn(x)

        eager = EagerAndRecordGraphs()
        out = torch.compile(backend=eager, fullgraph=False)(fn)(x)
        self.assertEqual(expected, out)
        self.assertEqual(len(eager.graphs), 0)

    def test_graph_break_and_disable___enter__(self):
        @contextlib.contextmanager
        def whoo(x):
            try:
                yield x + 1
            finally:
                pass

        def fn(x):
            ctx = whoo(x)
            try:
                torch._dynamo.graph_break()

                @torch._dynamo.disable
                def g():
                    return ctx.__enter__()

                y = g()
            finally:
                ctx.__exit__(None, None, None)
            return y

        x = torch.tensor([1.0])
        expected = fn(x)

        eager = EagerAndRecordGraphs()
        out = torch.compile(backend=eager, fullgraph=False)(fn)(x)
        self.assertEqual(expected, out)
        self.assertEqual(len(eager.graphs), 0)

    def test_dynamo_disable_ctx(self):
        @contextlib.contextmanager
        def whoo(x):
            try:
                yield x + 1
            finally:
                pass

        @torch._dynamo.disable
        def g(x):
            with whoo(x) as y:
                return y

        def fn(x):
            return g(x)

        x = torch.tensor([1.0])
        expected = fn(x)

        eager = EagerAndRecordGraphs()
        out = torch.compile(backend=eager, fullgraph=False)(fn)(x)
        self.assertEqual(expected, out)
        self.assertEqual(len(eager.graphs), 0)

    @torch._dynamo.config.patch(enable_trace_contextlib=False)
    def test_disable_trace_contextmanager(self):
        @contextlib.contextmanager
        def whoo(x):
            try:
                yield x.cos()
            finally:
                pass

        def g(x):
            return x.neg() + x.acos()

        def f(x):
            y = x.sin()
            with whoo(x) as z:
                y += g(z)
            y += y.tan()
            return y

        x = torch.randn(2)
        expected = f(x)
        eager = EagerAndRecordGraphs()
        out = torch.compile(backend=eager, fullgraph=False, dynamic=False)(f)(x)
        self.assertEqual(expected, out)
        self.assertEqual(len(eager.graphs), 2)

    @parametrize("name", ("stdout", "stderr"))
    def test_contextlib_suppress(self, name):
        counters.clear()
        eager = EagerAndRecordGraphs()

        def fn(t):
            y = t.sin()
            # ensure we graph break on the suppress call below
            if name == "stdout":
                ctx = contextlib.redirect_stdout(sys.stderr)
            else:
                ctx = contextlib.redirect_stderr(sys.stdout)

            with ctx:
                y += t.cos()
            return y.tan()

        t = torch.randn(2)
        expected = fn(t)
        got = torch.compile(backend=eager, fullgraph=False)(fn)(t)
        self.assertEqual(expected, got)
        self.assertEqual(len(counters["graph_break"]), 1)
        name = f"redirect_{name}" if name in ("stdout", "stderr") else name
        self.assertRegex(
            next(iter(counters["graph_break"])),
            f"<class 'contextlib.{name}'> not supported",
        )

    def test_contextlib_nullcontext(self):
        counters.clear()

        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            with contextlib.nullcontext():
                return t.sin()

        t = torch.randn(2)
        y = fn(t)
        # nullcontext is correctly handled in dynamo
        self.assertEqual(len(counters["graph_break"]), 0)
        self.assertEqual(y, t.sin())

    @unittest.skipIf(sys.version_info < (3, 11), "Python 3.11+")
    def test_WITH_EXCEPT_START(self):
        @contextmanager
        def ctx():
            try:
                yield
            finally:
                pass

        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            try:
                with ctx():
                    raise ValueError
            except ValueError:
                return t.sin()

        t = torch.randn(2)
        y = fn(t)
        self.assertEqual(y, t.sin())


instantiate_parametrized_tests(CtxManagerTests)
instantiate_parametrized_tests(ContextlibContextManagerTests)
instantiate_device_type_tests(AutocastContextTests, globals(), allow_xpu=True)
instantiate_device_type_tests(ComprehensionGeneratorTests, globals(), allow_xpu=True)
instantiate_device_type_tests(ComprehensionContextTests, globals(), allow_xpu=True)
instantiate_device_type_tests(
    CtxManagerTestsDevice, globals(), except_for=("cpu",), allow_xpu=True
)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
