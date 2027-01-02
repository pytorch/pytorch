# Owner(s): ["module: dynamo"]
import operator

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo.testing import EagerAndRecordGraphs
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class Boom(Exception):
    pass


def _graph_break(x):
    torch._dynamo.graph_break()
    return x


class CtxManagerGraphBreakTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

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


instantiate_parametrized_tests(CtxManagerGraphBreakTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
