# Owner(s): ["module: dynamo"]
import abc
import contextlib
import copy
import dis
import itertools
import operator
import types
import unittest
import unittest.mock

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
import torch.utils._pytree as python_pytree
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    requires_xpu,
)


try:
    from . import _test_nested_graph_breaks_helper
except ImportError:
    import _test_nested_graph_breaks_helper


# for use in test_side_effects_globals
global1, global2, global3, global4 = (torch.zeros(3),) * 4


class CustomizedCtxManager:
    def __init__(self, x):
        self.x = x
        torch._dynamo.graph_break()

    def __enter__(self):
        pass

    def __exit__(self, exc_type, exc_value, traceback):
        pass


class GraphBreakingIterator:
    def __init__(self, value):
        self.value = value
        self.exhausted = False

    def __iter__(self):
        return self

    def __next__(self):
        if self.exhausted:
            raise StopIteration
        self.exhausted = True
        value = self.value + 1
        torch._dynamo.graph_break()
        return value + 1


class GraphBreakingIterable:
    def __init__(self, value):
        self.value = value

    def __iter__(self):
        value = self.value + 1
        torch._dynamo.graph_break()
        return iter((value + 1,))


class GraphBreakingInt(int):
    def __add__(self, other):
        torch._dynamo.graph_break()
        return GraphBreakingInt(int(self) + other)


@instantiate_parametrized_tests
class NestedGraphBreakTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("extra_constants", [0, 256])
    def test_eager_nested_resume_retries_when_input_becomes_traceable(
        self, extra_constants
    ):
        sparse = True

        @torch.compiler.disable
        def make_input(x):
            return x.to_sparse() if sparse else x

        def child(x):
            return torch.relu(make_input(x.sin())).to_dense()

        def fn(x):
            with contextlib.nullcontext():
                return child(x)

        # With 256 extra constants, new resume constants require EXTENDED_ARG.
        code = fn.__code__
        fn.__code__ = code.replace(
            co_consts=code.co_consts + tuple(range(1000, 1000 + extra_constants))
        )

        recorder = torch._dynamo.testing.EagerAndRecordGraphs()
        compiled = torch.compile(fn, backend=recorder)
        x = torch.linspace(-1, 1, 5)
        with torch.no_grad():
            self.assertEqual(compiled(x), fn(x))
            before = len(recorder.graphs)
            self.assertEqual(compiled(x), fn(x))
            self.assertEqual(len(recorder.graphs), before)

            sparse = False
            self.assertEqual(compiled(x), fn(x))
            self.assertTrue(
                any(
                    node.target is torch.relu
                    for gm in recorder.graphs[before:]
                    for node in gm.graph.nodes
                )
            )
            after = len(recorder.graphs)
            sparse = True
            self.assertEqual(compiled(x), fn(x))
            self.assertEqual(len(recorder.graphs), after)

    @parametrize("depth", [1, 4, 8])
    @parametrize("tensor_branch", [False, True])
    @parametrize("container,dead_cell", [(False, False), (True, False), (True, True)])
    def test_unreconstructable_dict_iterator_does_not_retry_helpers(
        self, depth, tensor_branch, container, dead_cell
    ):
        def leaf(x, events):
            if tensor_branch:
                if x.sum() < 0:
                    return x.sin()
            else:
                torch._dynamo.graph_break()
            events.append("leaf")
            return x.cos()

        child = leaf
        for _ in range(depth):

            def wrap(inner):
                def helper(x, events):
                    return inner(x + 1, events) * 2

                return helper

            child = wrap(child)

        def owner(x, events):
            iterator = (iter({1: x}),) if container else iter({1: x})
            events.append("owner")
            x.add_(0.25)
            y = child(x, events)
            return y + next(iterator[0] if container else iterator)

        def fn(x, events):
            if dead_cell:
                ghost = iter({0: x})

                def consume():
                    return next(ghost)

                consume()
            return owner(x.sin(), events).cos()

        attempts = []
        recorder = torch._dynamo.testing.EagerAndRecordGraphs()

        def backend(gm, inputs):
            attempts.append(torch._guards.CompileContext.get().attempt + 1)
            return recorder(gm, inputs)

        x = torch.linspace(0.1, 0.8, 4)
        events = []
        eager_events = []
        expected = fn(x.clone(), eager_events)
        compiled = torch.compile(fn, backend=backend)
        self.assertEqual(compiled(x, events), expected)
        self.assertEqual(events, eager_events)
        # Recovery inspects pre-call states on one fresh tracing attempt.
        self.assertEqual(attempts[0], 3 if tensor_branch else 4)
        branch_ops = ["sum", operator.lt] if tensor_branch else []
        graphs = [
            [n.target for n in gm.graph.nodes if n.op.startswith("call")]
            for gm in recorder.graphs
        ]
        self.assertEqual(
            graphs,
            [
                ["sin"],
                [operator.add] * depth + branch_ops,
                ["cos"] + [operator.mul] * depth,
                ["cos"],
            ],
        )
        count = len(attempts)
        events.clear()
        self.assertEqual(compiled(x, events), expected)
        self.assertEqual(events, eager_events)
        self.assertEqual(len(attempts), count)

    @torch._dynamo.config.patch(trace_autograd_ops=False)
    def test_requires_grad_restart_before_backward(self):
        def helper(x):
            leaf = x.sin().cos().requires_grad_()
            leaf.square().sum().backward()
            return leaf.grad

        def fn(x):
            return helper(x + 1) + 2

        torch._dynamo.utils.clear_compilation_metrics()
        torch.compile(fn, backend="eager")(torch.ones(3))
        metrics = torch._dynamo.utils.get_compilation_metrics()
        reasons = metrics[0].restart_reasons
        self.assertIn(
            "source-less requires_grad_() intermediate leaked as output", reasons
        )
        self.assertFalse(
            any(
                reason.startswith("Unsupported Tensor.backward() call")
                for reason in reasons
            )
        )

    def test_single_graph_break(self):
        # NOTE marking f1, f2, f3 as global
        # prevents them from being freevars
        global f1, f2, f3

        def f1(x1):
            x1 = x1 + 1
            torch._dynamo.graph_break()
            return x1 + 2

        def f2(x2):
            return f1(x2 + 4) + 8

        def f3(x3):
            return f2(x3 + 16) + 32

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 6)

    def test_single_graph_break_repeat(self):
        global f1, f2, f3

        def f1(x1):
            x1 = x1 + 1
            torch._dynamo.graph_break()
            return x1 + 2

        def f2(x2):
            tmp1 = f1(x2 + 4)
            tmp2 = f1(x2 + 8) << 4
            return tmp1 + tmp2

        def f3(x3):
            return f2(x3 + 256) + 512

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3, dtype=torch.long)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 3)
        self.assertEqual(cnts.op_count, 10)

    def test_doubly_nested_graph_break(self):
        global f1, f2, f3

        def f1(x1):
            x1 = x1 + 1
            torch._dynamo.graph_break()
            return x1 + 2

        def f2(x2):
            x2 = x2 + 4
            torch._dynamo.graph_break()
            return f1(x2 + 8) + 16

        def f3(x3):
            return f2(x3 + 32) + 64

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 3)
        self.assertEqual(cnts.op_count, 7)

    def test_differing_arg_nums(self):
        global f1, f2, f3, f4

        def f1(x1, x2):
            x = x1 + x2
            torch._dynamo.graph_break()
            return x + 1

        def f2(x3, x4, x5, x6):
            return f1(x3 + x4, x5 + x6) + 2

        def f3(x7, x8):
            return f2(x7, x7 + 4, x8, x8 + 8) + 16

        def f4(x9):
            return f3(x9, x9 + 32) + 64

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f4)
        x = torch.zeros(3)
        res = f4(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 10)

    def test_differing_locals_nums(self):
        global f1, f2, f3

        def f1(x1):
            loc1 = x1 + 1
            torch._dynamo.graph_break()
            return loc1 + 2

        def f2(x2):
            loc1 = x2 + 4
            loc2 = x2 + 8
            return f1(x2) + loc1 + loc2

        def f3(x3):
            loc1 = x3 + 16
            loc2 = x3 + 32
            loc3 = x3 + 64
            loc4 = x3 + 128
            return f2(x3) + loc1 + loc2 + loc3 + loc4

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 14)

    def test_counters(self):
        global f1, f2, f3, f4

        def f1(x):
            x = x + 1
            torch._dynamo.graph_break()
            return x + 2

        def f2(x):
            return f1(x + 4) + 8

        def f3(x):
            x = x + 16
            for _ in range(1):
                x = f2(x)
            return x + 32

        @torch.compile(backend="eager")
        def f4(x):
            return f3(x + 64) + 128

        self.assertEqual(f4(torch.zeros(3)), torch.zeros(3) + 255)
        self.assertEqual(len(torch._dynamo.utils.counters["graph_break"]), 2)

    def test_supported_ctx_manager(self):
        global check, check_disabled, f1, f2, f3

        @torch._dynamo.disable
        def check_disabled(value):
            assert torch.is_grad_enabled() == value  # noqa: S101

        def check(value):
            assert torch.is_grad_enabled() == value  # noqa: S101

        def f1(x):
            with torch.no_grad():
                x = x + 1
                check(False)
                check_disabled(False)
                check(False)
                return x + 2

        def f2(x):
            with torch.enable_grad():
                x = x + 4
                check(True)
                check_disabled(True)
                check(True)
                return f1(x) + 8

        def f3(x):
            with torch.no_grad():
                x = x + 16
                check(False)
                check_disabled(False)
                check(False)
                return f2(x) + 32

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 4)
        # includes set_grad_enabled ops
        self.assertEqual(cnts.op_count, 14)

    def test_inactive_ctx_manager(self):
        global check, f1, f2, f3

        def check(value):
            assert torch.is_grad_enabled() == value  # noqa: S101

        def f1(x, ctx1):
            x = x + 1
            ctx2 = torch.no_grad()
            # torch.no_grad() is a stack value at the time of graph break
            ctx3 = (torch.no_grad(), torch._dynamo.graph_break())[0]
            x = x + 64
            torch._dynamo.graph_break()
            with ctx1:
                check(False)
            with ctx2:
                check(False)
            with ctx3:
                check(False)
            return x + 2

        def f2(x, ctx1):
            x = x + 4
            ctx2 = torch.no_grad()
            x = f1(x, torch.no_grad())
            with ctx1:
                check(False)
            with ctx2:
                check(False)
            return x + 8

        def f3(x):
            x = x + 16
            ctx = torch.no_grad()
            x = f2(x, torch.no_grad())
            with ctx:
                check(False)
            return x + 32

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 3)
        self.assertEqual(cnts.op_count, 7)

    def test_ctx_manager_nested_step_graph_break(self):
        global f1, f2

        def f1(x):
            x = x + 1
            torch._dynamo.step_unsupported()
            return x + 2

        def f2(x):
            x = x + 4
            with torch.no_grad():
                x = f1(x)
            return x + 8

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f2)
        x = torch.zeros(3)
        res = f2(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 5)

    def test_ctx_manager_active_in_nested_call(self):
        @torch._dynamo.disable()
        def f1(x):
            assert not torch.is_grad_enabled()  # noqa: S101
            return x + 1

        def f2(x):
            # order matters! should cancel out the enable_grad
            with torch.no_grad():
                return f1(x + 2) + 4

        def f3(x):
            with torch.enable_grad():
                return f2(x + 8) + 16

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 8)

    def test_ctx_manager_active_in_nested_step_graph_break(self):
        def f1(x):
            torch._dynamo.step_unsupported()
            assert not torch.is_grad_enabled()  # noqa: S101
            return x + 1

        def f2(x):
            return f1(x + 2) + 4

        def f3(x):
            with torch.no_grad():
                return f2(x + 8) + 16

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 8)

    @torch._dynamo.config.patch(recompile_limit=1, fail_on_recompile_limit_hit=True)
    def test_no_recompiles(self):
        global f1, f2, f3

        def f1(x):
            x = x + 1
            torch._dynamo.graph_break()
            return x + 2

        def f2(x):
            x = x + 4
            x = f1(x)
            torch._dynamo.graph_break()
            return x + 8

        def f3(x):
            x = x + 16
            return f2(x) + 32

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 3)

    def test_cells(self):
        def f1(x1):
            cell1 = x1 + 1
            cell2 = x1 + 2

            def f2(x2, x3):
                nonlocal cell1
                cell3 = x2 + x3 + 4
                cell1 += 8

                def f3(x4):
                    nonlocal cell2, cell3
                    cell2 += 16
                    cell3 += 32
                    torch._dynamo.graph_break()
                    return x4 + cell1 + cell2 + cell3

                return f3(x2 + x3), cell3

            return f2(x1 + 64, x1 + 128) + (cell1, cell2)

        def outer(x):
            return f1(x)

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(outer)
        x = torch.zeros(3)
        res = outer(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 13)

    def test_dead_nested_cells(self):
        global f1, f2, f3

        def f3(x, cell1):
            cell1 += 2
            x = x + cell1
            torch._dynamo.graph_break()
            return x + cell1

        def f1(cell1=0):
            def inner(x):
                x += 4
                x = f3(x, cell1)
                return x + 8

            return inner

        def f2(x):
            return f1()(x + 16) + 32

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f2)
        x = torch.zeros(3)
        res = f2(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        # If we don't handle dead cells in nested functions correctly,
        # frame_count will increase since we also
        # graph break when we attempt to codegen inner.
        # The exact issue was that side_effects was failing to codegen inner's cell's creation.
        # So when we try to codegen cells for resume functions, we end up trying to codegen
        # a CellVariable without a source, which leads to a graph break we can't resume from.
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 6)

    def test_cells_double_graph_break(self):
        def f1(x1):
            cell1 = x1 + 1

            def f2(x2):
                nonlocal cell1
                cell1 += 2
                torch._dynamo.graph_break()
                torch._dynamo.graph_break()
                return x2 + cell1

            return f2(x1 + 4), cell1

        def outer(x):
            return f1(x)

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(outer)
        x = torch.zeros(3)
        res = outer(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 4)

    def test_side_effects_cells(self):
        cell1, cell2, cell3, cell4 = (torch.zeros(3),) * 4

        def f1():
            nonlocal cell1
            cell1 += 1
            torch._dynamo.graph_break()
            return cell1 + cell2

        def f2():
            nonlocal cell3
            cell3 += 2
            return f1() + cell3 + cell4

        def f3():
            return f2()

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)

        cell1 = torch.zeros(3)
        cell2 = torch.zeros(3) + 4
        cell3 = torch.zeros(3)
        cell4 = torch.zeros(3) + 8
        res = f3()
        res = (res,) + tuple(x.clone() for x in (cell1, cell2, cell3, cell4))

        cell1 = torch.zeros(3)
        cell2 = torch.zeros(3) + 4
        cell3 = torch.zeros(3)
        cell4 = torch.zeros(3) + 8
        ref = opt_fn()
        ref = (ref,) + tuple(x.clone() for x in (cell1, cell2, cell3, cell4))

        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 5)

    def test_side_effects_globals(self):
        global f1, f2, f3
        global global1, global2, global3, global4

        def f1():
            global global1
            global1 += 1
            torch._dynamo.graph_break()
            return global1 + global2

        def f2():
            global global3
            global3 += 2
            return f1() + global3 + global4

        def f3(x):
            return x + f2()

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.ones(3)

        global1 = torch.zeros(3)
        global2 = torch.zeros(3) + 4
        global3 = torch.zeros(3)
        global4 = torch.zeros(3) + 8
        res = (f3(x), global1.clone(), global2, global3.clone(), global4)

        global1 = torch.zeros(3)
        global2 = torch.zeros(3) + 4
        global3 = torch.zeros(3)
        global4 = torch.zeros(3) + 8
        ref = (opt_fn(x), global1.clone(), global2, global3.clone(), global4)

        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 6)

    def test_side_effects_globals_different_module(self):
        global f1, f2

        def f1(x):
            x = x + 1
            torch._dynamo.graph_break()
            return x + 1

        def f2(x):
            x = x + 1
            x = _test_nested_graph_breaks_helper.fn(x, f1)
            return x + 1

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f2)

        _test_nested_graph_breaks_helper.reset_state()
        x = torch.zeros(3)
        res = (f2(x), _test_nested_graph_breaks_helper.global1.clone())

        _test_nested_graph_breaks_helper.reset_state()
        ref = (opt_fn(x), _test_nested_graph_breaks_helper.global1.clone())

        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 7)

    def test_nested_graph_break_in_loop(self):
        global f1, f2, f3, f4, f5

        def f1(x, i):
            x = x + 1
            if i == 5:
                torch._dynamo.graph_break()
            return x + 1

        def f2(x, i):
            x = x + 1
            x = f1(x, i)
            return x + 1

        def f3(x):
            for i in range(8):
                x = f2(x, i)
            return x

        def f4(x):
            x = x + 1
            x = f3(x)
            return x + 1

        def f5(x):
            x = x + 1
            x = f4(x)
            return x + 1

        cnts = torch._dynamo.testing.CompileCounter()
        # dynamic=True to prevent unnecessary recompiles
        opt_fn = torch._dynamo.optimize(backend=cnts, dynamic=True)(f5)
        x = torch.zeros(3)
        res = f5(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        # skip frame due to nested graph break in for loop
        # 2 frames from f5+f4, 2 frames from f2+f1 (i == 5), 1 frame from f2+f1 (i != 5)
        self.assertEqual(cnts.frame_count, 5)
        # 4 additions from f5+f4, 2 x 4 additions from f2+f1 (i == 5, i != 5)
        self.assertEqual(cnts.op_count, 12)
        self.assertEqual(torch._dynamo.utils.counters["frames"]["total"], 6)

    @torch._dynamo.config.patch(fail_on_recompile_limit_hit=True)
    @parametrize("num_iters", [12, 24])
    @parametrize("caller_above_loop", [False, True])
    def test_nested_step_graph_break_in_loop(self, num_iters, caller_above_loop):
        def step(x):
            y = x + 1
            positive = torch.all(y > 0)
            try:
                if positive:
                    return y * 2
            except ValueError:
                return x
            return y

        def loop(x, n):
            for _ in range(n):
                x = step(x)
            return x

        def outer(x, n):
            return loop(x + 2, n) + 3

        fn = outer if caller_above_loop else loop
        cnts = torch._dynamo.testing.CompileCounter()
        counters = torch._dynamo.utils.counters
        opt_fn = torch.compile(fn, backend=cnts, dynamic=True)
        x = torch.zeros(3)
        caller_frames = 2 if caller_above_loop else 0
        for n in (num_iters, num_iters, 2 * num_iters, 2 * num_iters):
            self.assertEqual(opt_fn(x, n), fn(x, n))
            # loop is skipped; step compiles its add, comparison, and all once.
            # outer contributes one addition before loop and one after it.
            self.assertEqual(cnts.frame_count, 1 + caller_frames)
            self.assertEqual(cnts.op_count, 3 + caller_frames)
            # The total also includes the skipped loop frame.
            self.assertEqual(counters["frames"]["total"], 2 + caller_frames)
            self.assertTrue(
                any("graph break in loop" in msg for msg in counters["unimplemented"])
            )

    @torch._dynamo.config.patch(fail_on_recompile_limit_hit=True)
    @parametrize("num_iters", [12, 24])
    def test_step_unsupported_in_caller_loop(self, num_iters):
        def step(x):
            y = (x + 1).relu()
            torch._dynamo.step_unsupported()
            return y * 2

        def loop(x, n):
            for _ in range(n):
                x = step(x)
            return x

        cnts = torch._dynamo.testing.CompileCounter()
        counters = torch._dynamo.utils.counters
        opt_fn = torch.compile(loop, backend=cnts, dynamic=True)
        x = torch.zeros(3)
        for n in (num_iters, num_iters, 2 * num_iters, 2 * num_iters):
            self.assertEqual(opt_fn(x, n), loop(x, n))
            # Only step's add and relu compile; loop and step's remainder run eager.
            self.assertEqual(cnts.frame_count, 1)
            self.assertEqual(cnts.op_count, 2)
            self.assertEqual(counters["frames"]["total"], 2)
            self.assertTrue(
                any(
                    "Call to `torch._dynamo.step_unsupported()`" in msg
                    and "graph break in loop" in msg
                    for msg in counters["unimplemented"]
                )
            )

    @torch._dynamo.config.patch(fail_on_recompile_limit_hit=True)
    @parametrize("num_iters", [12, 24])
    def test_nested_step_graph_break_in_leaf_loop(self, num_iters):
        def helper(x, n):
            x = (x + 1).relu()
            for _ in range(n):
                y = x + 1
                positive = torch.all(y > 0)
                try:
                    if positive:
                        x = y * 2
                except ValueError:
                    pass
            return x

        def caller(x, n):
            return helper(x + 2, n) + 3

        cnts = torch._dynamo.testing.CompileCounter()
        counters = torch._dynamo.utils.counters
        opt_fn = torch.compile(caller, backend=cnts, dynamic=True)
        x = torch.ones(3)
        for n in (num_iters, num_iters, 2 * num_iters, 2 * num_iters):
            self.assertEqual(opt_fn(x, n), caller(x, n))
            # The caller+helper prefix has three ops; the caller continuation has one.
            self.assertEqual(cnts.frame_count, 2)
            self.assertEqual(cnts.op_count, 4)
            self.assertEqual(counters["frames"]["total"], 2)
            self.assertFalse(
                any("graph break in loop" in msg for msg in counters["unimplemented"])
            )

    def test_nested_graph_break_in_try_block(self):
        # NOTE: this also tests nested step_graph_break
        global f1, f2, f3, f4, f5

        def f1(x):
            x = x + 1
            torch._dynamo.graph_break()
            return x + 1

        def f2(x):
            x = x + 1
            x = f1(x)
            return x + 1

        def f3(x):
            x = x + 1
            try:
                x = x + 1
                x = f2(x)
                x = x + 1
            finally:
                pass
            return x + 1

        def f4(x):
            x = x + 1
            x = f3(x)
            return x + 1

        def f5(x):
            x = x + 1
            x = f4(x)
            return x + 1

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f5)
        x = torch.zeros(3)
        res = f5(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        # skip frame due to graph break in try block
        # 2 frames from f5+f4+(first part of f3), 2 frames from f2+f1
        self.assertEqual(cnts.frame_count, 4)
        # 5 additions from f5+f4+(first part of f3), 4 additions from f2+f1
        self.assertEqual(cnts.op_count, 9)
        self.assertEqual(torch._dynamo.utils.counters["frames"]["total"], 4)

    def test_nested_step_unsupported(self):
        global f1, f2, f3

        def f1(x):
            return x + 1

        def f2(x):
            x = x + 2
            torch._dynamo.step_unsupported()
            return f1(x) + 4

        def f3(x):
            x = x + 8
            return f2(x) + 16

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        # 1 frame from start of f3 + start of f2, 1 frame from f1, 1 frame from the end of f3
        self.assertEqual(cnts.frame_count, 3)
        # all ops except + 4
        self.assertEqual(cnts.op_count, 4)
        self.assertEqual(torch._dynamo.utils.counters["frames"]["total"], 3)

    def test_nested_step_graph_break_diff_args(self):
        global inner, outer

        def inner(x1, x2):
            torch._dynamo.step_unsupported()
            return x1 + x2

        class Foo:
            def __init__(self):
                self.attr = 1

        def outer(x):
            z = Foo()
            y = inner(x + 1, x + 2)
            y = y + z.attr
            return y

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(outer)
        x = torch.zeros(3)
        res = outer(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 3)

    def test_generator_nested_graph_break(self):
        def gen(x):
            yield x + 1
            torch._dynamo.graph_break()
            yield x + 2

        def fn(x):
            x = x + 4
            return list(gen(x))

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(fn)
        x = torch.zeros(3)
        res = fn(x)
        # NOTE: if we enable nested graph breaks on inlined generators, we expect
        # some sort of internal dynamo failure
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        # fn should be skipped
        self.assertEqual(cnts.frame_count, 0)

        def outer(x):
            x = x + 8
            return fn(x)[0] + 16

        cnts.clear()
        torch.compiler.reset()

        opt_fn = torch._dynamo.optimize(backend=cnts)(outer)
        x = torch.zeros(3)
        res = outer(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        # only outer should be traced
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 2)

    def test_return_after_graph_break_nested(self):
        # With improper implementation, returning immediately after a nested graph
        # break may skip the rest of the top-level frame.
        def f2(inner, x):
            x += 2
            return inner(x)

        @torch.compile(backend="eager")
        def f3(inner, x):
            result = f2(inner, x)
            x += 4
            if result is not None:
                x += result
            return x

        # test normal graph break
        x = torch.zeros(3)

        def inner1(x):
            x += 1
            return torch._dynamo.graph_break()

        ref = f3(inner1, x)
        self.assertEqual(ref, torch.zeros(3) + 7)

        # test step graph break
        x = torch.zeros(3)

        def inner2(x):
            x += 1
            return torch._dynamo.step_unsupported()

        ref = f3(inner2, x)
        self.assertEqual(ref, torch.zeros(3) + 7)

        # test store attr graph break
        # NOTE: we do this manual bytecode generation hack since the only RETURN_*
        # instruction that can follow STORE_ATTR is RETURN_CONST, which was removed in 3.14+.

        # make sure inner3's code options are compatible with the instructions below
        global y

        # y must cause a graph break on STORE_ATTR. A torch-internal class
        # (UDCV with __module__ starting with "torch.") declines mutation.
        class y:
            __module__ = "torch._dynamo._test_marker"

        def inner3(x):
            x.attr = 1000
            y.attr = 2000

        new_inst = torch._dynamo.bytecode_transformation.create_instruction
        insts = [
            new_inst("LOAD_CONST", argval=1000),
            new_inst("LOAD_CONST", argval=2000),
            new_inst("LOAD_GLOBAL", argval="y"),
            # NOTE: this should cause a graph break - change y if it doesn't work!
            new_inst("STORE_ATTR", argval="attr"),
            new_inst("RETURN_VALUE"),
        ]
        insts = [new_inst("RESUME", arg=0)] + insts
        code_keys = torch._dynamo.bytecode_transformation.get_code_keys()
        code_options = {k: getattr(inner3.__code__, k) for k in code_keys}
        _, inner3_code = (
            torch._dynamo.bytecode_transformation.clean_and_assemble_instructions(
                insts, code_keys, code_options
            )
        )
        inner3.__code__ = inner3_code

        torch._dynamo.utils.counters.clear()
        x = torch.zeros(3)
        ref = f3(inner3, x)
        self.assertEqual(ref, torch.zeros(3) + 1006)
        # make sure we're actually STORE_ATTR graph breaking
        self.assertEqual(len(torch._dynamo.utils.counters["graph_break"]), 1)

        # dynamic branching is harder to test - the other tests should be enough cover

        # test every function returning
        @torch.compiler.disable
        def inner5(x):
            x += 8
            return x

        def inner4(x):
            x += 1
            return inner5(x)

        @torch.compile(backend="eager")
        def f4(x):
            x += 4
            return f2(inner4, x)

        x = torch.zeros(3)
        ref = f4(x)
        self.assertEqual(ref, torch.zeros(3) + 15)

    def test_return_after_graph_break_deep_nested(self):
        @torch.compiler.disable
        def f1(x):
            return x + 1

        def f2(x):
            return f1(x + 2)

        def f3(x):
            return f2(x + 4)

        def f4(x):
            x = f3(x + 8)
            return x + 16

        def f5(x):
            return f4(x + 32)

        def f6(x):
            return f5(x + 64)

        def f7(x):
            x = f6(x + 128)
            return x + 256

        @torch.compile(backend="eager")
        def f8(x):
            return f7(x + 512)

        x = torch.zeros(3)
        ref = f8(x)
        self.assertEqual(ref, torch.zeros(3) + 1023)

        # check that only 2 resume functions are created
        self.assertEqual(len(torch._dynamo.utils.counters["resumes"]), 2)
        for name in ("resume_in_f4", "resume_in_f7"):
            self.assertTrue(
                any(name in key for key in torch._dynamo.utils.counters["resumes"])
            )

    @torch._dynamo.config.patch(nested_graph_breaks=True)
    def test_return_after_graph_break_nested_no_swap_1(self):
        # CPython never emits SWAP 1 and asserts oparg >= 2 on it.
        @torch.compiler.disable
        def f1(x):
            return x + 1

        def f2(x):
            return f1(x * 2)

        def f3(x):
            y = f2(x)
            return y - 3

        codes = []

        def hook(old_code, new_code):
            codes.extend((old_code, new_code))

        def swap_args(code):
            for inst in dis.get_instructions(code):
                if inst.opname == "SWAP":
                    yield inst.arg
            for const in code.co_consts:
                if isinstance(const, types.CodeType):
                    yield from swap_args(const)

        handle = torch._dynamo.convert_frame.register_bytecode_hook(hook)
        self.addCleanup(handle.remove)
        opt_fn = torch.compile(f3, backend="eager")
        x = torch.ones(4)
        for _ in range(2):
            self.assertEqual(opt_fn(x), f3(x))
        resumes = torch._dynamo.utils.counters["resumes"]
        self.assertTrue(any("resume_in_f3" in key for key in resumes))
        self.assertTrue(codes)
        self.assertNotIn(1, [arg for code in codes for arg in swap_args(code)])

    def test_disable_nested_graph_breaks(self):
        global f1, f2, f3, f4, f5

        def f1(x):
            x = x + 1
            torch._dynamo.graph_break()
            return x + 2

        def f2(x):
            return f1(x + 4) + 8

        # NOTE since the disable_nested_graph_breaks decorator is implemented as a
        # context manager, we don't need to separately test context manager usage.
        @torch._dynamo.disable_nested_graph_breaks
        def f3(x):
            return f2(x + 16) + 32

        def f4(x):
            return f3(x + 64) + 128

        def f5(x):
            return f4(x + 256) + 512

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f5)
        x = torch.zeros(3)
        res = f5(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        # 2 frames from each of f5+f4, f3, f2, f1
        self.assertEqual(cnts.frame_count, 8)
        self.assertEqual(cnts.op_count, 10)

    def test_disable_nested_graph_breaks_context_manager(self):
        """disable_nested_graph_breaks as a context manager."""
        global f1, f2, f3

        def f1(x):
            x = x + 1
            torch._dynamo.graph_break()
            return x + 2

        def f2(x):
            return f1(x + 4) + 8

        def f3(x):
            with torch._dynamo.disable_nested_graph_breaks():
                x = f2(x + 16) + 32
            return x + 64

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 6)

    def test_recursive_compiled_fn_with_graph_break(self):
        """Recursive compiled functions should not disable NGB on self-calls.

        When a compiled function recursively calls itself, the inner call
        should NOT be treated as a nested torch.compile (which would disable
        NGB). Only calls to a *different* torch.compile wrapper should.
        """

        def fn(x, n):
            if n <= 0:
                return x
            torch._dynamo.graph_break()
            return fn(x + 1, n - 1)

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(fn)
        x = torch.zeros(3)
        ref = fn(x, 3)
        res = opt_fn(x, 3)
        self.assertEqual(ref, res)

    def test_nested_store_attr_graph_break(self):
        class Foo:
            def __setattr__(self, name, value):
                torch._dynamo.graph_break()
                if not torch.compiler.is_compiling():
                    raise RuntimeError("Expected this to be traced")
                super().__setattr__(name, value + 1)

        def fn(foo, x):
            foo.attr = x + 2
            return x + 4

        foo = Foo()

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(fn)
        x = torch.zeros(3)
        ref = opt_fn(foo, x)
        self.assertEqual(ref, x + 4)
        self.assertEqual(foo.attr, x + 3)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 3)

    def test_nested_store_subscr_graph_break(self):
        class Foo:
            def __setitem__(self, name, value):
                torch._dynamo.graph_break()
                if not torch.compiler.is_compiling():
                    raise RuntimeError("Expected this to be traced")
                super().__setattr__(name, value + 1)

        def fn(foo, x):
            foo["attr"] = x + 2
            return x + 4

        foo = Foo()

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(fn)
        x = torch.zeros(3)
        ref = opt_fn(foo, x)
        self.assertEqual(ref, x + 4)
        self.assertEqual(foo.attr, x + 3)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 3)

    def test_functorch_with_nested_graph_break(self):
        def f1(x):
            x = x * 2
            torch._dynamo.graph_break()
            return x * 4

        def f2(x):
            return (f1(x * 8) * 16).sum()

        def f3(x):
            return torch.func.grad(f2)(x * 32) * 64

        def f4(x):
            return f3(x * 128) * 256

        cnts = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
        x = torch.randn(3)
        actual = f4(x)
        expected = torch.compile(f4, backend=cnts, fullgraph=False)(x)
        self.assertEqual(actual, expected)
        self.assertEqual(len(torch._dynamo.utils.counters["graph_break"]), 1)
        # f4 + f3, f3 end + f4 end
        self.assertEqual(cnts.frame_count, 2)
        # multiplication by 32, 64, 128, 256
        self.assertEqual(cnts.op_count, 4)

    def test_resume_closure_different_module_globals(self):
        # Tests that resume functions with freevars (closures) from inlined
        # frames get the correct f_globals. Without the factory fix,
        # MAKE_FUNCTION inherits the root frame's globals, so the resume
        # function for `inner` would not find HELPER_CONSTANT.
        def outer(x):
            return _test_nested_graph_breaks_helper.closure_with_graph_break(x) + 2

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(outer)
        x = torch.zeros(3)
        res = outer(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)

    def test_error_on_graph_break_nested(self):
        # error_on_graph_break in a nested frame
        cnts = torch._dynamo.testing.CompileCounter()

        @torch._dynamo.error_on_graph_break(False)
        def inner_f5(x):
            x = x + 2
            torch._dynamo.graph_break()
            return x + 4

        @torch._dynamo.error_on_graph_break(True)
        @torch.compile(backend=cnts)
        def f5(x):
            x = x + 1
            return inner_f5(x)

        inp = torch.ones(3)
        self.assertEqual(f5(inp), inp + 7)
        self.assertEqual(cnts.frame_count, 2)

        def inner_f6(x):
            x = x + 2
            with torch._dynamo.error_on_graph_break(False):
                torch._dynamo.graph_break()
            return x + 4

        @torch._dynamo.error_on_graph_break(True)
        @torch.compile(backend=cnts)
        def f6(x):
            x = x + 1
            return inner_f6(x)

        cnts.clear()
        self.assertEqual(f6(inp), inp + 7)
        self.assertEqual(cnts.frame_count, 2)

        def inner_f7(x):
            x = x + 2
            with torch._dynamo.error_on_graph_break(True):
                torch._dynamo.graph_break()
            return x + 4

        @torch._dynamo.error_on_graph_break(False)
        @torch.compile(backend=cnts)
        def f7(x):
            x = x + 1
            return inner_f7(x)

        with self.assertRaises(torch._dynamo.exc.Unsupported):
            f7(inp)

        def inner_f8(x):
            x = x + 2
            with torch._dynamo.error_on_graph_break(True):
                torch._dynamo.graph_break()
            return x + 4

        @torch._dynamo.error_on_graph_break(True)
        @torch.compile(backend=cnts)
        def f8(x):
            x = x + 1
            return inner_f7(x)

        with self.assertRaises(torch._dynamo.exc.Unsupported):
            f8(inp)

    def test_graph_break_in_wrapped_user_function(self):
        def fn(x):
            x = x + 1
            torch._dynamo.graph_break()
            assert torch.compiler.is_compiling()  # noqa: S101
            assert not torch.is_grad_enabled()  # noqa: S101
            return x + 2

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def gn(x):
            x = torch.no_grad()(fn)(x)
            assert torch.compiler.is_compiling()  # noqa: S101
            assert torch.is_grad_enabled()  # noqa: S101
            return x

        inp = torch.randn(3)
        self.assertEqual(gn(inp), inp + 3)
        self.assertEqual(cnts.frame_count, 2)

    def test_graph_break_in_nested_wrapped_user_function(self):
        # no_grad wraps enable_grad wraps no_grad wraps fn
        def fn(x):
            x = x + 1
            torch._dynamo.graph_break()
            assert torch.compiler.is_compiling()  # noqa: S101
            assert not torch.is_grad_enabled()  # noqa: S101
            return x + 2

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def gn(x):
            wrapped = torch.no_grad()(torch.enable_grad()(torch.no_grad()(fn)))
            x = wrapped(x)
            assert torch.compiler.is_compiling()  # noqa: S101
            assert torch.is_grad_enabled()  # noqa: S101
            return x

        inp = torch.randn(3)
        self.assertEqual(gn(inp), inp + 3)
        self.assertEqual(cnts.frame_count, 2)

    def test_graph_break_in_wrapped_user_function_with_multiple_breaks(self):
        def fn(x):
            x = x + 1
            torch._dynamo.graph_break()
            assert torch.compiler.is_compiling()  # noqa: S101
            assert not torch.is_grad_enabled()  # noqa: S101
            x = x + 2
            torch._dynamo.graph_break()
            assert torch.compiler.is_compiling()  # noqa: S101
            assert not torch.is_grad_enabled()  # noqa: S101
            return x + 3

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def gn(x):
            x = torch.no_grad()(fn)(x)
            assert torch.compiler.is_compiling()  # noqa: S101
            assert torch.is_grad_enabled()  # noqa: S101
            return x

        inp = torch.randn(3)
        self.assertEqual(gn(inp), inp + 6)
        self.assertEqual(cnts.frame_count, 3)

    def test_graph_break_in_sequential_wrapped_user_functions(self):
        def fn1(x):
            x = x + 1
            torch._dynamo.graph_break()
            assert torch.compiler.is_compiling()  # noqa: S101
            assert not torch.is_grad_enabled()  # noqa: S101
            return x + 2

        def fn2(x):
            x = x + 3
            torch._dynamo.graph_break()
            assert torch.compiler.is_compiling()  # noqa: S101
            assert not torch.is_grad_enabled()  # noqa: S101
            return x + 4

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def gn(x):
            x = torch.no_grad()(fn1)(x)
            assert torch.compiler.is_compiling()  # noqa: S101
            assert torch.is_grad_enabled()  # noqa: S101
            x = torch.no_grad()(fn2)(x)
            assert torch.compiler.is_compiling()  # noqa: S101
            assert torch.is_grad_enabled()  # noqa: S101
            return x

        inp = torch.randn(3)
        self.assertEqual(gn(inp), inp + 10)
        # 3 frames: before fn1's break, after fn1's break through fn2's break,
        # after fn2's break to end
        self.assertEqual(cnts.frame_count, 3)

    def test_graph_break_in_wrapped_enable_grad(self):
        @torch.no_grad()
        def fn(x):
            x = x + 1
            # enable_grad inside no_grad
            x = torch.enable_grad()(lambda y: y + 2)(x)
            torch._dynamo.graph_break()
            assert torch.compiler.is_compiling()  # noqa: S101
            assert not torch.is_grad_enabled()  # noqa: S101
            return x + 3

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def gn(x):
            return fn(x)

        inp = torch.randn(3)
        self.assertEqual(gn(inp), inp + 6)

    def test_graph_break_in_wrapped_user_method(self):
        class Foo:
            def __init__(self):
                self.a = 1
                self.b = 2

            def fn(self, x):
                x = x + self.a
                torch._dynamo.graph_break()
                assert torch.compiler.is_compiling()  # noqa: S101
                assert not torch.is_grad_enabled()  # noqa: S101
                return x + self.b

        obj = Foo()

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def gn(x):
            obj.fn = torch.no_grad()(obj.fn)
            x = obj.fn(x)
            assert torch.compiler.is_compiling()  # noqa: S101
            assert torch.is_grad_enabled()  # noqa: S101
            return x

        inp = torch.randn(3)
        self.assertEqual(gn(inp), inp + 3)
        self.assertEqual(cnts.frame_count, 2)

    def test_graph_break_in_wrapped_nested_function(self):
        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def gn(x):
            a = 1
            b = 2

            @torch.no_grad()
            def fn(x):
                x = x + a
                torch._dynamo.graph_break()
                assert torch.compiler.is_compiling()  # noqa: S101
                assert not torch.is_grad_enabled()  # noqa: S101
                return x + b

            x = fn(x)
            assert torch.compiler.is_compiling()  # noqa: S101
            assert torch.is_grad_enabled()  # noqa: S101
            return x

        inp = torch.randn(3)
        self.assertEqual(gn(inp), inp + 3)
        self.assertEqual(cnts.frame_count, 2)

    def test_graph_break_in_wrapped_skipped_function(self):
        from torch._dynamo.testing import _skipped_function_for_test_reconstruct

        def fn(x):
            x = x + 1
            torch._dynamo.graph_break()
            assert torch.compiler.is_compiling()  # noqa: S101
            assert not torch.is_grad_enabled()  # noqa: S101
            return x + 2

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def gn(x):
            x = torch.no_grad()(_skipped_function_for_test_reconstruct)(fn, x)
            assert torch.compiler.is_compiling()  # noqa: S101
            assert torch.is_grad_enabled()  # noqa: S101
            return x + 1

        inp = torch.randn(3)
        self.assertEqual(gn(inp), inp + 4)
        self.assertEqual(cnts.frame_count, 3)

    def test_step_graph_break_frame_values_not_corrupted(self):
        """Bytecode generation bug in step_graph_break corrupted parent frame
        locals when the parent had a non-empty operand stack (num_stack > 0).
        """

        def inner(x):
            x = x + 1
            x = x + 1
            torch._dynamo.step_unsupported()
            return x

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def fn(x):
            x = x + 1
            y = (x, inner(x))
            return x, y

        x = torch.tensor([1.0, 2.0])
        result = fn(x)
        self.assertEqual(result[0], torch.tensor([2.0, 3.0]))
        self.assertEqual(
            result[1], (torch.tensor([2.0, 3.0]), torch.tensor([4.0, 5.0]))
        )
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 3)

    def test_contextmanager_graph_break_in_init(self):
        """Graph break in _GeneratorContextManager.__init__ when the generator
        function is @torch._disable_dynamo (the DDP pattern)."""
        from contextlib import contextmanager

        @contextmanager
        @torch._disable_dynamo(recursive=False)
        def my_ctx():
            yield

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def fn(x):
            x = x + 1
            with my_ctx():
                x = x + 2
            return x + 3

        inp = torch.randn(3)
        self.assertEqual(fn(inp), inp + 6)
        # `x + 1` compiles before the break in the ctx manager construction;
        # the resume reconstructs the ctx manager (now enterable, see
        # VariableBuilder.wrap_user_defined) and compiles the with-body `x + 2`
        # plus `x + 3`, giving a second frame.
        self.assertEqual(cnts.frame_count, 2)

    def test_graph_break_during_module_init(self):
        """Graph break during nn.Module.__init__ should not prevent the caller
        from compiling the rest of the function."""

        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                torch._dynamo.graph_break()
                self.linear = torch.nn.Linear(10, 10)

            def forward(self, x):
                return self.linear(x)

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def f(x):
            m = MyModule()
            return m(x)

        x = torch.randn(10)
        result = f(x)
        self.assertEqual(result.shape, torch.Size([10]))
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 1)

    def test_graph_break_during_user_class_init(self):
        """Graph break during user class __init__ via instantiate_user_defined_class_object.

        The polyfill does cls.__new__ then obj.__init__. If nested graph breaks
        were allowed in the polyfill, the resume would have a half-initialized
        object (created by __new__ but __init__ not yet complete), and accessing
        attributes set after the graph break would fail with AttributeError.
        """

        class Config:
            def __init__(self, scale):
                torch._dynamo.graph_break()
                self.scale = scale

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def f(x):
            cfg = Config(2)
            return x * cfg.scale

        x = torch.randn(10)
        result = f(x)
        self.assertEqual(result, x * 2)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 1)

    def test_graph_break_during_user_class_new(self):
        """Graph break during __new__ via instantiate_user_defined_class_object.

        The polyfill calls cls.__new__ first. If nested graph breaks were
        allowed, the resume would not yet have the object on the stack at all
        (since __new__ creates it), so the subsequent __init__ call and any
        attribute access would operate on garbage.
        """

        class Wrapper:
            def __new__(cls, val):
                torch._dynamo.graph_break()
                obj = super().__new__(cls)
                obj.val = val
                return obj

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def f(x):
            w = Wrapper(3)
            return x + w.val

        x = torch.randn(10)
        result = f(x)
        self.assertEqual(result, x + 3)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 1)

    def test_graph_break_in_copy_deepcopy(self):
        """copy.deepcopy is a BUILTIN_INLINE_WHEN_CALLED function that contains
        loops and graph-breaks internally. If nested graph breaks were allowed,
        deepcopy's internal loop would trigger raise_loop_graph_break which
        poisons the parent frame, and deepcopy's graph-breaks would produce
        unusable resume functions for stdlib frames."""
        import copy

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def f(x):
            y = x + 1
            m = torch.nn.Linear(10, 10)
            m2 = copy.deepcopy(m)
            return m2(y)

        x = torch.randn(10)
        result = f(x)
        self.assertEqual(result.shape, torch.Size([10]))
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 2)

    def test_inlined_function_globals_across_graph_break(self):
        """Module-level globals in inlined functions survive graph breaks.

        When a function from another module is inlined and hits a graph break,
        the resume function must use that module's globals (not the caller's).
        This is handled by install_resume_function_global().
        """
        fn_with_module_global = _test_nested_graph_breaks_helper.fn_with_module_global

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def fn(x):
            return fn_with_module_global(x)

        inp = torch.randn(3)
        self.assertEqual(fn(inp), inp + 3)
        self.assertEqual(cnts.frame_count, 2)

    @unittest.expectedFailure
    def test_nested_decorated_function(self):
        # decorator must call ContextWrappingVariable.cleanup_assert to trigger this test
        def f(x):
            @torch.autocast("cpu")
            def inner(y):
                y = y + 1
                torch._dynamo.graph_break()
                return y + 1

            return inner(x)

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f)
        x = torch.zeros(3)
        res = f(x)
        ref = opt_fn(x)
        print(ref, res)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 6)

    def test_nested_graph_break_in_custom_ctx_manager_init(self):
        def f(x):
            with CustomizedCtxManager(x):
                return x + 1

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f)
        x = torch.zeros(3)
        res = f(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        # The graph break happens inside __init__, i.e. before the context
        # manager is entered, so the pre-break graph is empty (not compiled).
        # Only the resume (enter + `x + 1` + exit) is compiled: 1 frame, 1 op.
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 1)

    def test_ctx_manager_passed_as_sourced_arg(self):
        # A ctx manager passed in as an argument is sourced, so it is wrapped
        # by VariableBuilder.wrap_user_defined -- which now produces a
        # GenericContextWrappingVariable for any type with __enter__/__exit__.
        # It must behave like eager both when entered in a `with` and when
        # merely used as a plain object (attribute access, never entered).
        class Ctx:
            def __init__(self, x):
                self.x = x

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def f_with(cm, x):
            with cm:
                return x + cm.x

        def f_plain(cm, x):
            return x + cm.x

        cm = Ctx(torch.ones(3))
        x = torch.zeros(3)
        for fn in (f_with, f_plain):
            cnts = torch._dynamo.testing.CompileCounter()
            res = torch.compile(fn, backend=cnts, fullgraph=True)(cm, x)
            self.assertEqual(res, fn(cm, x))
            self.assertEqual(cnts.frame_count, 1)

    def test_ctx_manager_c_level_enter_graph_breaks(self):
        # A sourced context manager whose __enter__/__exit__ are not plain
        # bound-method functions (no `.__func__`) must cleanly graph-break to
        # eager when entered, NOT be wrapped as a GenericContextWrappingVariable
        # (whose enter/exit take `.__func__`) which would raise
        # InternalTorchDynamoError. Covers C-level builtins (threading locks)
        # and a staticmethod-defined dunder.
        import threading

        class StaticCtx:
            @staticmethod
            def __enter__():
                return None

            @staticmethod
            def __exit__(*args):
                return False

        def f(cm, x):
            with cm:
                return x + 1

        x = torch.ones(3)
        # sourced (VariableBuilder.wrap_user_defined path)
        for cm in (threading.Lock(), threading.RLock(), StaticCtx()):
            cnts = torch._dynamo.testing.CompileCounter()
            res = torch.compile(f, backend=cnts)(cm, x)
            self.assertEqual(res, x + 1)
            self.assertEqual(cnts.frame_count, 0)  # skipped to eager, no crash

        # constructed in-trace (SideEffects.get_variable_cls path)
        def g(x):
            with StaticCtx():
                return x + 1

        cnts = torch._dynamo.testing.CompileCounter()
        self.assertEqual(torch.compile(g, backend=cnts)(x), x + 1)

    def test_ngb_suppressed_for_inline_module(self):
        """NGB should be suppressed for functions in NGB_SUPPRESS_MODULES."""
        from unittest.mock import patch

        def inner(x):
            x = x + 1
            torch._dynamo.graph_break()
            return x + 2

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def outer(x):
            return inner(x) + 3

        inp = torch.randn(3)
        inner_file = inner.__code__.co_filename
        with patch(
            "torch._dynamo.trace_rules.is_ngb_suppressed_module",
            side_effect=lambda f: f == inner_file,
        ):
            self.assertEqual(outer(inp), inp + 6)

        # NGB normally handles an inlined graph break in 2 frames.
        # With suppression, the break propagates to the parent, producing more.
        self.assertGreater(cnts.frame_count, 2)

    def test_ngb_suppressed_for_inline_module_on_cpu(self):
        """Regression: device-scoped suppression keys on the inlined module.

        The suppression decision must come from the module being inlined (its
        parameters/buffers), not from the frame's graph inputs, which may be
        on unrelated devices (e.g. a CPU tensor or a dynamic float touched
        before the module call).
        """
        cpu_mapping = {"cpu": {"torch.ao.nn.intrinsic.qat.modules.conv_fused"}}
        xpu_mapping = {"xpu": {"torch.ao.nn.intrinsic.qat.modules.conv_fused"}}

        # Baseline: no mapping entry for cpu, so the ConvBn body is compiled
        # as its own frame and the break stays nested.
        baseline, _, _ = _compile_qat_conv_counts("cpu", mapping={})
        self.assertGreater(baseline[0], 1)
        # A non-matching device entry leaves CPU behavior unchanged.
        self.assertEqual(
            _compile_qat_conv_counts("cpu", mapping=xpu_mapping)[0], baseline
        )

        # With a cpu entry, the break propagates to the top-level frame and
        # the ConvBn body runs eagerly, so fewer frames and ops are compiled.
        suppressed, expected, actual = _compile_qat_conv_counts("cpu", cpu_mapping)
        self.assertLess(suppressed[0], baseline[0])
        self.assertLess(suppressed[1], baseline[1])
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    def test_ngb_device_scoped_suppression_keys_on_module_device(self):
        """Regression: the decision follows the module, not the graph inputs.

        The module is on the ``meta`` device while every traced tensor input is
        on ``cpu``. An implementation that reads the device from the graph
        inputs skips meta tensors and picks ``cpu``, which has no mapping
        entry, so the ConvBn body stays compiled and this test fails. The
        module-derived decision reads ``meta`` and suppresses.
        """
        meta_mapping = {"meta": {"torch.ao.nn.intrinsic.qat.modules.conv_fused"}}

        # Baseline: no matching entry, the ConvBn body is compiled.
        baseline, _, _ = _compile_qat_conv_counts("meta", mapping={})
        self.assertGreater(baseline[0], 1)

        # A meta entry suppresses even though all traced inputs are on cpu.
        suppressed, expected, actual = _compile_qat_conv_counts("meta", meta_mapping)
        self.assertLess(suppressed[0], baseline[0])
        self.assertLess(suppressed[1], baseline[1])
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    def test_ngb_device_scoped_suppression_ignores_cpu_flag(self):
        """A CPU tensor touched before the module must not flip the decision.

        With a CPU tensor arg traced before the module call, the cpu entry
        still suppresses the module (the decision does not follow the tensor
        the frame happens to touch first): one extra eager op runs before the
        module call, and the module body runs eager instead of being compiled.
        """
        cpu_mapping = {"cpu": {"torch.ao.nn.intrinsic.qat.modules.conv_fused"}}

        baseline, _, _ = _compile_qat_conv_counts("cpu", mapping={}, with_flag=True)
        self.assertGreater(baseline[0], 1)
        suppressed, expected, actual = _compile_qat_conv_counts(
            "cpu", mapping=cpu_mapping, with_flag=True
        )
        # The flag only adds one op before the module call; the structural
        # difference is that the ConvBn body is no longer compiled as its own
        # frame, visible in the number of compiled ops.
        self.assertLess(suppressed[1], baseline[1])
        self.assertLessEqual(suppressed[0], baseline[0])
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    def test_ngb_with_unhashable_qualname(self):
        class UnhashableQualname(str):
            __slots__ = ()
            __hash__ = None

        events = []

        def inner(x):
            events.append("before")
            result = x.sin()
            torch._dynamo.graph_break()
            events.append("after")
            return result.cos()

        inner.__module__ = "torch._prims_common.wrappers"
        inner.__qualname__ = UnhashableQualname("inner")

        def outer(x):
            return inner(x + 1) + 2

        backend = torch._dynamo.testing.EagerAndRecordGraphs()
        compiled = torch.compile(outer, backend=backend)
        x = torch.arange(3, dtype=torch.float64)
        for _ in range(2):
            events.clear()
            self.assertEqual(compiled(x), (x + 1).sin().cos() + 2)
            self.assertEqual(events, ["before", "after"])
        self.assertEqual(
            [
                [node.target for node in graph.graph.nodes if node.op == "call_method"]
                for graph in backend.graphs
            ],
            [["sin"], ["cos"]],
        )

    @parametrize("dynamic", [False, True])
    def test_ngb_suppressed_for_resize_out(self, dynamic):
        from torch._prims_common.wrappers import _maybe_resize_out

        def fn(x, out):
            result = x.sin()
            return _maybe_resize_out(out, result.shape).copy_(result)

        torch._dynamo.utils.clear_compilation_metrics()
        backend = torch._dynamo.testing.EagerAndRecordGraphs()
        x = torch.arange(3, dtype=torch.float64)
        out = torch.empty(2, dtype=x.dtype)
        with self.assertWarns(UserWarning):
            actual = torch.compile(fn, backend=backend, dynamic=dynamic)(x, out)
        self.assertIs(actual, out)
        self.assertEqual(actual, x.sin())
        targets = [
            node.target
            for graph in backend.graphs
            for node in graph.graph.nodes
            if node.op == "call_method"
        ]
        self.assertIn("sin", targets)
        self.assertIn("copy_", targets)
        metrics = torch._dynamo.utils.get_compilation_metrics()
        self.assertTrue(
            all(metric.graph_op_count for metric in metrics),
            [(metric.co_name, metric.graph_op_count) for metric in metrics],
        )

    def test_ngb_allowed_in_testing_callback(self):
        from torch.testing._internal.common_utils import outs_and_grads

        events = []

        def callback(x):
            events.append("before")
            result = x.sin()
            torch._dynamo.graph_break()
            events.append("after")
            return result.cos()

        def fn(x):
            result, _ = outs_and_grads(callback, (x + 1,), ())
            return result + 2

        backend = torch._dynamo.testing.EagerAndRecordGraphs()
        compiled = torch.compile(fn, backend=backend)
        x = torch.arange(3, dtype=torch.float64)
        for _ in range(2):
            events.clear()
            self.assertEqual(compiled(x), (x + 1).sin().cos() + 2)
            self.assertEqual(events, ["before", "after"])
        self.assertEqual(
            [
                [node.target for node in graph.graph.nodes if node.op == "call_method"]
                for graph in backend.graphs
            ],
            [["sin"], ["cos"]],
        )

    def test_complex_nan_constant_across_graph_break(self):
        """Graph break with complex constants containing nan/inf imaginary parts.

        Regression test: repr(complex(x, nan)) produces "(x+nanj)" which Python
        parses as a single identifier, not nan*1j. The FX codegen must use the
        complex() constructor form for non-finite components.
        """
        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def fn(x):
            vals = [
                complex(1.0, float("nan")),
                complex(float("inf"), 2.0),
                complex(float("nan"), float("nan")),
            ]
            total = x
            for v in vals:
                torch._dynamo.graph_break()
                total = total + v
            return total

        inp = torch.tensor(0.0 + 0j)
        result = fn(inp)
        self.assertTrue(result.isnan())

    def test_fstring_graph_break_in_custom_str(self):
        """f-string formatting of an object whose __str__ causes a graph break.

        Regression test: when generic_str inlines __str__ and compile_subgraph
        is called (setting should_exit=True) but fails with Unsupported,
        _format_value must re-raise rather than silently swallowing the error.
        """
        import inspect

        def target_fn(x: list[int]) -> int:
            return sum(x)

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def fn(x):
            sig = inspect.signature(target_fn)
            f"{sig}"
            return x + 1

        inp = torch.randn(3)
        self.assertEqual(fn(inp), inp + 1)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 1)

    def test_fstring_with_spec_graph_break_in_custom_str(self):
        """Exercise an explicit empty format spec when __str__ graph-breaks."""
        import inspect

        def target_fn(x: list[int]) -> int:
            return sum(x)

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def fn(x):
            sig = inspect.signature(target_fn)
            f"{sig:}"
            return x + 1

        inp = torch.randn(3)
        self.assertEqual(fn(inp), inp + 1)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 1)

    def test_exhausted_generator_across_graph_break(self):
        """Reconstruct an exhausted generator after a graph break.

        Regression test: LocalGeneratorObjectVariable.reconstruct() crashed
        with AttributeError on 'remaining_items' when the generator was
        exhausted, because the field was only set inside a conditional.
        The generator must be fully consumed (exhausted) and still in locals
        when a graph break occurs inside a nested inlined function -- the NGB
        stack reconstruction includes outer locals, so the exhausted generator
        gets reconstruct()'d.
        """
        cnts = torch._dynamo.testing.CompileCounter()

        def my_generator(n):
            for i in range(n):  # noqa: UP028
                yield i

        def inner(x, val):
            torch._dynamo.graph_break()
            return x + val

        @torch.compile(backend=cnts)
        def fn(x):
            gen = my_generator(3)
            total = 0
            for val in gen:
                total += val
            result = inner(x, total)
            # Reference gen after the graph break to keep it live in locals
            # during NGB stack reconstruction.
            type(gen)
            return result

        inp = torch.tensor(10.0)
        result = fn(inp)
        self.assertEqual(result, inp + 3)

    def test_generator_star_unpack_with_graph_break(self):
        """Generator unpacked as *args must survive two-pass codegen.

        reconstruct() is called twice during compile_subgraph (pass1 for use
        counting, pass2 for actual codegen). The remaining items from the
        generator must be cached so the second call doesn't see an empty
        generator. CALL_FUNCTION_EX with *generator + **kwargs triggers a
        graph break, putting the unconsumed generator on the stack.
        """

        def my_generator(n):
            for i in range(n):
                yield i + 1

        @torch.compile(backend="eager")
        def fn():
            shape = my_generator(2)
            return torch.randn(*shape, requires_grad=True)

        result = fn()
        self.assertEqual(result.shape, torch.Size([1, 2]))

    def test_load_attr_method_variant_nested_graph_break(self):
        """Resume-into-resume with LOAD_ATTR method variant.

        Two graph breaks inside a method called via obj.method(x) test that the
        resume prefix correctly pushes NULL/self for the method call stack layout.
        """

        class Foo:
            def method(self, x):
                torch._dynamo.graph_break()
                y = x + 1
                torch._dynamo.graph_break()
                return y + 1

        obj = Foo()
        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def fn(x):
            return obj.method(x)

        x = torch.randn(3)
        result = fn(x)
        self.assertEqual(result, x + 2)
        self.assertEqual(cnts.frame_count, 2)

    def test_load_method_getattr_nested_graph_break(self):
        class Wrapper:
            def __getattr__(self, name):
                torch._dynamo.graph_break()
                return torch.sin

        wrapper = Wrapper()
        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def fn(x):
            x = x + 1
            return wrapper.sin(x) + 2

        x = torch.randn(3)
        expected = torch.sin(x + 1) + 2
        self.assertEqual(fn(x), expected)
        self.assertEqual(fn(x), expected)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 3)

    def test_getattr_nested_graph_break_instance_shadow(self):
        class Wrapper:
            def __getattr__(self, name):
                torch._dynamo.graph_break()
                return torch.sin

        wrapper = Wrapper()
        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def fn(x):
            x = x + 1
            bound = wrapper.method
            return bound(x) + 2

        x = torch.randn(3)
        self.assertNotIn("method", wrapper.__dict__)
        self.assertEqual(fn(x), torch.sin(x + 1) + 2)
        self.assertEqual(cnts.frame_count, 2)
        wrapper.method = torch.cos
        self.assertEqual(fn(x), torch.cos(x + 1) + 2)
        self.assertEqual(fn(x), torch.cos(x + 1) + 2)
        self.assertEqual(cnts.frame_count, 3)

    @parametrize("owner", ("class", "base"))
    @parametrize("metaclass", (type, abc.ABCMeta))
    def test_getattr_nested_graph_break_class_shadow(self, owner, metaclass):
        class Base(metaclass=metaclass):
            pass

        class Wrapper(Base):
            def __getattr__(self, name):
                torch._dynamo.graph_break()
                return torch.sin

        wrapper = Wrapper()
        target = Wrapper if owner == "class" else Base
        self.assertNotIn("method", target.__dict__)
        cnts = torch._dynamo.testing.CompileCounter()

        def fn(x):
            x = x + 1
            bound = wrapper.method
            return bound(x) + 2

        opt_fn = torch.compile(fn, backend=cnts)
        x = torch.arange(3, dtype=torch.float64)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(cnts.frame_count, 2)
        target.method = torch.cos
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(cnts.frame_count, 3)

    def test_getattr_pybind11_metaclass(self):
        class MyFut(torch.futures.Future):
            def foo(self, x):
                return x * 2

        f = MyFut()
        cnts = torch._dynamo.testing.CompileCounter()
        fn = torch.compile(lambda x: f.foo(x), backend=cnts, fullgraph=True)
        self.assertEqual(fn(torch.ones(2)), torch.tensor([2.0, 2.0]))
        self.assertEqual(cnts.frame_count, 1)

    @parametrize("native_mro", (False, True))
    @parametrize("cache_first", (False, True))
    def test_getattr_metaclass_metadata(self, native_mro, cache_first):
        class Meta(type):
            @property
            def __mro__(cls):
                return type.__dict__["__mro__"].__get__(cls, type(cls))

        class NativeMeta(Meta):
            __mro__ = type.__dict__["__mro__"]

        class Base(metaclass=Meta):
            pass

        calls = []

        class Wrapper(Base, metaclass=NativeMeta if native_mro else Meta):
            def __getattr__(self, name):
                if name != "method":
                    raise AttributeError(name)
                if not native_mro:
                    calls.append(name)
                return torch.sin

        class Safe(Wrapper, metaclass=NativeMeta):
            pass

        safe = Safe()
        wrapper = Wrapper()
        cnts = torch._dynamo.testing.CompileCounter()

        def fn(x):
            if cache_first:
                safe.method(x)
            return wrapper.method(x)

        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        x = torch.arange(3, dtype=torch.float64)
        if not native_mro:
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported,
                "Custom metaclass metadata access",
            ):
                opt_fn(x)
            self.assertEqual(cnts.frame_count, 0)
            self.assertEqual(calls, [])
            opt_fn = torch.compile(fn, backend=cnts)

        expected = torch.sin(x)
        self.assertEqual(opt_fn(x), expected)
        self.assertEqual(opt_fn(x), expected)
        self.assertEqual(cnts.frame_count, 1 if native_mro else 0)
        if native_mro:
            Base.method = torch.cos
            expected = torch.cos(x)
            self.assertEqual(opt_fn(x), expected)
            self.assertEqual(opt_fn(x), expected)
            self.assertEqual(cnts.frame_count, 2)
        else:
            self.assertEqual(calls, ["method"] * (4 if cache_first else 2))

    @parametrize("metadata", ("__dict__", "__mro__"))
    def test_property_metaclass_metadata(self, metadata):
        calls = []

        def accessor(cls):
            calls.append(metadata)
            return type.__dict__[metadata].__get__(cls, type(cls))

        Meta = type("Meta", (type,), {metadata: property(accessor)})

        class Base:
            @property
            def method(self):
                return torch.sin

        class Wrapper(Base, metaclass=Meta):
            pass

        wrapper = Wrapper()

        def fn(x):
            return wrapper.method(x + 1) + 2

        x = torch.arange(3, dtype=torch.float64)
        expected = fn(x)
        self.assertEqual(calls, [])
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Custom metaclass metadata access"
        ):
            opt_fn(x)
        self.assertEqual(cnts.frame_count, 0)
        # Opaque type classification reads __mro__ once before source construction.
        expected_calls = [metadata] if metadata == "__mro__" else []
        self.assertEqual(calls, expected_calls)
        calls.clear()
        opt_fn = torch.compile(fn, backend=cnts)
        self.assertEqual(opt_fn(x), expected)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(calls, expected_calls)

    @parametrize("owner", ("class", "base"))
    def test_getattr_nn_module_class_shadow(self, owner):
        class Base(torch.nn.Module):
            pass

        class Wrapper(Base):
            pass

        wrapper = Wrapper()
        wrapper.register_buffer("value", torch.tensor(1.0))
        target = Wrapper if owner == "class" else Base

        def fn(x):
            return x + wrapper.value

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        x = torch.arange(3, dtype=torch.float64)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(cnts.frame_count, 1)
        target.value = torch.tensor(2.0)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(cnts.frame_count, 2)

    def test_getattr_omitted_receiver_dict(self):
        class Carrier:
            def __getattr__(self, name):
                if name != "method":
                    raise AttributeError(name)
                return torch.sin

        class Meta(type):
            @property
            def __dict__(cls):
                return type.__dict__["__dict__"].__get__(cls, type(cls))

        class Receiver(Carrier, metaclass=Meta):
            pass

        Meta.mro = lambda cls: [Carrier, object]
        Receiver.__bases__ = (Carrier,)
        self.assertEqual(Receiver.__mro__, (Carrier, object))
        receiver = Receiver()
        cnts = torch._dynamo.testing.CompileCounter()

        def fn(x):
            return receiver.method(x)

        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        x = torch.arange(3, dtype=torch.float64)
        self.assertEqual(opt_fn(x), torch.sin(x))
        self.assertEqual(opt_fn(x), torch.sin(x))
        self.assertEqual(cnts.frame_count, 1)
        Carrier.method = torch.cos
        self.assertEqual(opt_fn(x), torch.cos(x))
        self.assertEqual(opt_fn(x), torch.cos(x))
        self.assertEqual(cnts.frame_count, 2)

    def test_getattr_constant_source(self):
        class Wrapper:
            def __getattr__(self, name):
                if name != "method":
                    raise AttributeError(name)
                return torch.sin

        wrapper = Wrapper()

        @torch._dynamo.assume_constant_result
        def factory():
            return wrapper

        def fn(x):
            bound = factory().method
            return bound(x + 1) + 2

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        x = torch.arange(3, dtype=torch.float64)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(cnts.frame_count, 1)

    def test_map_callback_graph_break_preserves_iteration(self):
        def transform(x):
            torch._dynamo.graph_break()
            return x + 1

        def fn(xs):
            return tuple(map(transform, xs))

        xs = (torch.tensor(1), torch.tensor(2))
        self.assertEqual(torch.compile(fn, backend="eager")(xs), fn(xs))

    def test_filter_tensor_predicate_preserves_iteration(self):
        def predicate(x):
            return x > 0

        def fn(xs):
            return tuple(filter(predicate, xs))

        xs = (torch.tensor(-1), torch.tensor(2))
        self.assertEqual(torch.compile(fn, backend="eager")(xs), fn(xs))

    def test_map_input_iterator_graph_break_preserves_continuation(self):
        def transform(y):
            return y + 1

        def fn(x):
            return next(map(transform, GraphBreakingIterator(x)))

        x = torch.tensor(1)
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    def test_map_dunder_next_graph_break_preserves_continuation(self):
        def transform(y):
            return y + 1

        def fn(x):
            return map(transform, GraphBreakingIterator(x)).__next__()

        x = torch.tensor(1)
        expected = torch.tensor(4)
        self.assertEqual(fn(x), expected)
        self.assertEqual(torch.compile(fn, backend="eager")(x), expected)

    def test_filter_input_iterator_graph_break_preserves_continuation(self):
        def fn(x):
            return next(filter(lambda _: True, GraphBreakingIterator(x)))

        x = torch.tensor(1)
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    def test_chain_input_iterator_graph_break_preserves_continuation(self):
        def fn(x):
            return list(itertools.chain(GraphBreakingIterator(x)))

        x = torch.tensor(1)
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    def test_product_input_iterator_graph_break_preserves_construction(self):
        def fn(x):
            return itertools.product(GraphBreakingIterator(x))

        x = torch.tensor(1)
        actual = list(torch.compile(fn, backend="eager")(x))
        expected = list(fn(x))
        self.assertEqual(actual, expected)

    def test_groupby_input_iterator_graph_break_preserves_construction(self):
        def fn(x):
            return itertools.groupby(GraphBreakingIterator(x))

        def materialize(groups):
            return [(key, list(group)) for key, group in groups]

        x = torch.tensor(1)
        actual = materialize(torch.compile(fn, backend="eager")(x))
        expected = materialize(fn(x))
        self.assertEqual(actual, expected)

    def test_groupby_key_graph_break_uses_constructor_boundary(self):
        def fn(x):
            def key(value):
                y = x + value
                torch._dynamo.graph_break()
                _ = y + 1
                return value

            groups = [
                (group_key, tuple(group))
                for group_key, group in itertools.groupby((1, 1, 2), key=key)
            ]
            return x + groups[0][0] + len(groups)

        x = torch.tensor(1)
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))
        self.assertFalse(
            any(
                "Unexpected failure during itertools.groupby() iteration" in reason
                for reason in torch._dynamo.utils.counters["graph_break"]
            )
        )

    def test_groupby_key_user_error_is_not_reclassified(self):
        def fn(x):
            def key(value):
                torch._dynamo.override_optimization_hint(x, 1)
                return value

            return tuple(itertools.groupby((1,), key=key))

        with self.assertRaisesRegex(
            torch._dynamo.exc.UserError,
            "override_optimization_hint expects a SymInt or int argument",
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(1))

    def test_count_add_graph_break_preserves_current_item(self):
        def fn(x):
            return x + next(itertools.count(GraphBreakingInt(1)))

        x = torch.tensor(1)
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    def test_zip_input_iterator_graph_break_preserves_continuation(self):
        def fn(x):
            return next(zip(GraphBreakingIterator(x)))

        x = torch.tensor(1)
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    def test_zip_longest_input_iterator_graph_break_preserves_continuation(self):
        def fn(x):
            return next(itertools.zip_longest(GraphBreakingIterator(x)))

        x = torch.tensor(1)
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    def test_user_iterator_next_keeps_nested_graph_breaks(self):
        def fn(x):
            return GraphBreakingIterator(x).__next__() + 1

        x = torch.tensor(1)
        cnts = torch._dynamo.testing.CompileCounter()
        self.assertEqual(torch.compile(fn, backend=cnts)(x), fn(x))
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 3)

    def test_user_iterator_graph_break_preserves_list_materialization(self):
        def fn(x):
            return list(GraphBreakingIterator(x))

        x = torch.tensor(1)
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    def test_user_iter_graph_break_preserves_builtin_construction(self):
        def fn(x):
            return next(map(lambda y: y + 1, GraphBreakingIterable(x)))  # noqa: C417

        x = torch.tensor(1)
        cnts = torch._dynamo.testing.CompileCounter()
        self.assertEqual(torch.compile(fn, backend=cnts)(x), fn(x))
        self.assertEqual(cnts.frame_count, 3)
        self.assertEqual(cnts.op_count, 3)

    def test_tree_map_graph_break_preserves_structure(self):
        from torch.utils._pytree import tree_map

        def fn():
            inps = [torch.randn(3)]
            return tree_map(lambda x: torch.zeros_like(x, requires_grad=True), inps)

        cnts = torch._dynamo.testing.CompileCounter()
        result = torch.compile(fn, backend=cnts)()
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], torch.Tensor)
        self.assertEqual(result[0].shape, (3,))
        self.assertTrue(result[0].requires_grad)

    def test_tree_map_graph_break_nested_structure(self):
        from torch.utils._pytree import tree_map

        def fn():
            inps = {"a": [torch.randn(3)], "b": (torch.randn(2), torch.randn(4))}
            return tree_map(lambda x: torch.zeros_like(x, requires_grad=True), inps)

        result = torch.compile(fn, backend="eager")()
        self.assertIsInstance(result, dict)
        self.assertIsInstance(result["a"], list)
        self.assertEqual(len(result["a"]), 1)
        self.assertIsInstance(result["b"], tuple)
        self.assertEqual(len(result["b"]), 2)
        self.assertEqual(result["b"][0].shape, (2,))
        self.assertEqual(result["b"][1].shape, (4,))

    def test_tree_map_with_path_graph_break_preserves_structure(self):
        from torch.utils._pytree import tree_map_with_path

        def fn():
            inps = [torch.randn(3), torch.randn(2)]
            return tree_map_with_path(
                lambda path, x: torch.zeros_like(x, requires_grad=True), inps
            )

        result = torch.compile(fn, backend="eager")()
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].shape, (3,))
        self.assertEqual(result[1].shape, (2,))
        self.assertTrue(result[0].requires_grad)

    def test_tree_map_only_graph_break_preserves_structure(self):
        from torch.utils._pytree import tree_map_only

        def map_fn(x):
            torch._dynamo.graph_break()
            return x + 1

        def fn(x, y):
            return tree_map_only(torch.Tensor, map_fn, [x, y])

        x, y = torch.randn(3), torch.randn(2)
        result = torch.compile(fn, backend="eager")(x, y)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], x + 1)
        self.assertEqual(result[1], y + 1)

    def test_tree_map_functools_partial_graph_break_preserves_structure(self):
        import functools

        from torch.utils._pytree import tree_map

        def add_bias(bias, x):
            torch._dynamo.graph_break()
            return x + bias

        def fn(x, y):
            return tree_map(functools.partial(add_bias, 1), [x, y])

        x, y = torch.randn(3), torch.randn(2)
        result = torch.compile(fn, backend="eager")(x, y)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], x + 1)
        self.assertEqual(result[1], y + 1)

    def test_tree_map_no_grad_wrapped_graph_break_preserves_structure(self):
        from torch.utils._pytree import tree_map

        def map_fn(x):
            torch._dynamo.graph_break()
            return x + 1

        def fn(x, y):
            return tree_map(torch.no_grad()(map_fn), [x, y])

        x, y = torch.randn(3), torch.randn(2)
        result = torch.compile(fn, backend="eager")(x, y)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], x + 1)
        self.assertEqual(result[1], y + 1)

    def test_tree_map_no_grad_nested_fn_graph_break_preserves_structure(self):
        from torch.utils._pytree import tree_map

        def fn(x, y):
            def map_fn(t):
                torch._dynamo.graph_break()
                return t + 1

            return tree_map(torch.no_grad()(map_fn), [x, y])

        x, y = torch.randn(3), torch.randn(2)
        result = torch.compile(fn, backend="eager")(x, y)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], x + 1)
        self.assertEqual(result[1], y + 1)

    def test_tree_map_graph_break_in_inlined_function(self):
        """NGB should work on the caller frame after tree_map suppression restores config."""
        from torch.utils._pytree import tree_map

        def map_fn(t):
            torch._dynamo.graph_break()
            return t + 1

        def inner(x, y):
            a = x + 1
            result = tree_map(map_fn, [a, y])
            return result[0] + 2

        def fn(x, y):
            a = x * 2
            result = inner(a, y)
            return result * 3

        x, y = torch.randn(3), torch.randn(2)
        backend = torch._dynamo.testing.EagerAndRecordGraphs()
        result = torch.compile(fn, backend=backend)(x, y)
        self.assertEqual(result, (x * 2 + 1 + 1 + 2) * 3)
        # With NGB on the caller frame, fn's ops merge with inner's ops into
        # shared partial graphs (4 graphs). Without NGB, inner would run as a
        # separate frame and produce 6 isolated single-op graphs.
        self.assertEqual(len(backend.graphs), 4)

    @unittest.skipIf(not python_pytree._cxx_pytree_exists, "missing optree package")
    def test_cxx_pytree_treespec_leaf_namespace(self):
        import torch.utils._cxx_pytree as cxx_pytree

        def fn():
            values, treespec = cxx_pytree.tree_flatten(1)
            leaf = cxx_pytree.treespec_leaf()
            torch._dynamo.graph_break()
            return values, treespec == leaf

        cnts = torch._dynamo.testing.CompileCounter()
        values, specs_equal = torch.compile(fn, backend=cnts)()
        self.assertEqual(values, [1])
        self.assertTrue(specs_equal)


# Module-level so they are traced as plain functions rather than closures.
def _break(x):
    x = x + 1
    torch._dynamo.graph_break()
    return x + 2


def _call_break(x):
    return _break(x + 4) + 8


def _call_call_break(x):
    return _call_break(x + 16) + 32


def _report_grad(x, graph_break):
    x = x + 1
    if graph_break:
        torch._dynamo.graph_break()
    return x + 2, torch.is_grad_enabled()


class _BreakModule(torch.nn.Module):
    def forward(self, x):
        return _break(x)


class _CallBreakModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = _BreakModule()

    def forward(self, x):
        return self.inner(x + 4) + 8


class _ReportGrad:
    def method(self, x, graph_break):
        return _report_grad(x, graph_break)


_report_grad_obj = _ReportGrad()


def _no_grad_function(x, graph_break):
    x, inner_grad = torch.no_grad()(_report_grad)(x + 4, graph_break)
    return x + 8, inner_grad, torch.is_grad_enabled()


def _no_grad_closure(x, graph_break):
    def inner(y):
        return _report_grad(y, graph_break)

    x, inner_grad = torch.no_grad()(inner)(x + 4)
    return x + 8, inner_grad, torch.is_grad_enabled()


def _no_grad_method(x, graph_break):
    x, inner_grad = torch.no_grad()(_report_grad_obj.method)(x + 4, graph_break)
    return x + 8, inner_grad, torch.is_grad_enabled()


def _call_break_under_no_grad(x):
    with torch.no_grad():
        x, inner_grad = _report_grad(x + 4, True)
    return x + 8, inner_grad, torch.is_grad_enabled()


def _data_dependent(x):
    x = x + 1
    if x.sum() > 0:
        return x + 2
    return x - 2


def _call_data_dependent(x):
    return _data_dependent(x + 4) + 8


def _call_break_in_try(x):
    try:
        x = _break(x + 1)
    finally:
        pass
    return x + 2


def _call_call_break_in_try(x):
    return _call_break_in_try(x + 4) + 8


def _call_qat_conv(mod, inp):
    # A second user level so the graph break inside the module happens in a
    # nested inlined frame, which is where nested graph breaks differ from
    # propagation to the top-level frame.
    return mod(inp) + 1


def _compile_qat_conv_counts(device, mapping=None, with_flag=False):
    """Compile a QAT fused ConvBn call under NGB and return (frames, ops).

    By default the module-level ``NGB_SUPPRESS_MODULES_BY_DEVICE`` mapping
    applies; pass ``mapping`` to replace it (``{}`` clears it, restoring the
    unsuppressed baseline).
    """
    from torch.ao.nn.intrinsic.qat.modules.conv_fused import ConvBnReLU2d
    from torch.ao.quantization import get_default_qat_qconfig

    torch.manual_seed(0)
    conv = (
        ConvBnReLU2d(4, 4, 3, padding=1, qconfig=get_default_qat_qconfig("fbgemm"))
        .eval()
        .to(device)
    )
    x = torch.randn(1, 4, 8, 8, device=device)
    flag = torch.ones(1) if with_flag else None

    def fn(mod, inp, flag=None):
        # Touching a non-module tensor before the module call must not affect
        # the suppression decision, which keys on the module's device.
        if flag is not None:
            flag = flag + 1
        return _call_qat_conv(mod, inp) * 2

    cnts = torch._dynamo.testing.CompileCounter()
    torch._dynamo.reset()
    try:
        if mapping is not None:
            cm = unittest.mock.patch.dict(
                "torch._dynamo.trace_rules.NGB_SUPPRESS_MODULES_BY_DEVICE",
                mapping,
                clear=True,
            )
        else:
            cm = contextlib.nullcontext()
        with cm, torch._dynamo.config.patch(nested_graph_breaks=True):
            torch._dynamo.trace_rules.clear_lru_cache()
            opt_fn = torch.compile(fn, backend=cnts)
            expected = fn(conv, x, flag)
            actual = opt_fn(conv, x, flag)
    finally:
        torch._dynamo.reset()
        torch._dynamo.trace_rules.clear_lru_cache()
    return (cnts.frame_count, cnts.op_count), expected, actual


@instantiate_parametrized_tests
class NestedGraphBreakSmokeTests(torch._dynamo.test_case.TestCase):
    """Runs nested graph breaks with nested_graph_breaks on and off.

    The rest of the suite runs with nested graph breaks on, so these tests are
    the main coverage for the legacy behavior, where the graph break moves to
    each caller's call site and the callee is compiled as its own frame.
    """

    hw_classification = HardwareClassification.GENERIC

    def _check(self, fn, nested, frame_count, op_count, *args):
        x = torch.ones(3)
        cnts = torch._dynamo.testing.CompileCounter()
        with torch._dynamo.config.patch(nested_graph_breaks=nested):
            expected = fn(x, *args)
            opt_fn = torch.compile(fn, backend=cnts)
            self.assertEqual(opt_fn(x, *args), expected)
            self.assertEqual(cnts.frame_count, frame_count)
            self.assertEqual(cnts.op_count, op_count)
            # Re-running must reuse the compiled frames and resume functions.
            self.assertEqual(opt_fn(x, *args), expected)
        self.assertEqual(cnts.frame_count, frame_count)
        self.assertEqual(cnts.op_count, op_count)

    @parametrize("nested", [True, False])
    def test_doubly_nested_break(self, nested):
        self._check(_call_call_break, nested, 2 if nested else 6, 6)

    @parametrize("nested", [True, False])
    def test_break_in_submodule_forward(self, nested):
        self._check(_CallBreakModule(), nested, 2 if nested else 4, 4)

    @parametrize("graph_break", [True, False])
    @parametrize(
        "fn",
        [_no_grad_function, _no_grad_closure, _no_grad_method],
        name_fn=lambda fn: fn.__name__.lstrip("_"),
    )
    @parametrize("nested", [True, False])
    def test_ctx_manager_decorated_callee(self, nested, fn, graph_break):
        # Without a graph break the callee is inlined under the context
        # manager, and each mode enters it through a different code path.
        if graph_break:
            frame_count = 2 if nested else 4
            op_count = 8 if nested else 4
        else:
            frame_count = 1
            op_count = 6
        self._check(fn, nested, frame_count, op_count, graph_break)

    @parametrize("nested", [True, False])
    def test_break_with_ctx_manager_active_in_caller(self, nested):
        self._check(
            _call_break_under_no_grad, nested, 2 if nested else 4, 8 if nested else 6
        )

    @parametrize("nested", [True, False])
    def test_break_mutating_cells(self, nested):
        def fn(x):
            a = x + 1
            b = x + 2

            def inner():
                nonlocal a
                a = a + 4
                torch._dynamo.graph_break()
                return a + b

            return inner() + a

        self._check(fn, nested, 2 if nested else 4, 5)

    @parametrize("nested", [True, False])
    def test_data_dependent_branch_in_callee(self, nested):
        cnts = torch._dynamo.testing.CompileCounter()
        with torch._dynamo.config.patch(nested_graph_breaks=nested):
            opt_fn = torch.compile(_call_data_dependent, backend=cnts)
            frame_count = 2 if nested else 4
            op_count = 6
            # The negative branch adds one frame, then both branches reuse it.
            for sign in (1, 1, -10, -10, 1, -10):
                x = torch.ones(3) * sign
                if sign < 0:
                    frame_count = 3 if nested else 5
                    op_count = 8 if nested else 7
                self.assertEqual(opt_fn(x), _call_data_dependent(x))
                self.assertEqual(cnts.frame_count, frame_count)
                self.assertEqual(cnts.op_count, op_count)

    @parametrize("nested", [True, False])
    def test_break_in_try_block_falls_back(self, nested):
        # Nested resumption cannot cross a try block, so both modes break at
        # the call site.
        self._check(_call_call_break_in_try, nested, 4, 4)


@requires_xpu
class NestedGraphBreakXpuTests(torch._dynamo.test_case.TestCase):
    """XPU-only coverage for the device-scoped QAT ConvBn NGB suppression.

    TODO(intel/torch-xpu-ops#6755): remove together with
    NGB_SUPPRESS_MODULES_BY_DEVICE once XPU Inductor numerics match eager.
    """

    hw_classification = HardwareClassification.XPU

    @torch._dynamo.config.patch(nested_graph_breaks=True)
    def test_qat_fused_conv_suppressed_on_xpu(self):
        """Regression: the default XPU mapping keeps the ConvBn body eager."""
        (frame_count, _), expected, actual = _compile_qat_conv_counts("xpu")
        self.assertEqual(frame_count, 1)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    @torch._dynamo.config.patch(nested_graph_breaks=True)
    def test_qat_fused_conv_compiled_on_xpu(self):
        """Baseline: without the XPU mapping, the ConvBn body is compiled."""
        (frame_count, _), _, _ = _compile_qat_conv_counts("xpu", mapping={})
        self.assertGreater(frame_count, 1)

    @torch._dynamo.config.patch(nested_graph_breaks=True)
    def test_qat_fused_conv_suppressed_with_cpu_flag_on_xpu(self):
        """A CPU tensor arg must not flip the device-scoped decision on XPU.

        Regression against reading the device from the frame's graph inputs:
        a CPU tensor touched before the module call would make such an
        implementation read ``cpu``, which has no mapping entry, so the
        ConvBn body would be compiled. The module-derived decision reads
        ``xpu`` and keeps the body eager.
        """
        (frame_count, op_count), expected, actual = _compile_qat_conv_counts(
            "xpu", with_flag=True
        )
        (_, baseline_op_count), _, _ = _compile_qat_conv_counts(
            "xpu", mapping={}, with_flag=True
        )
        # The break inside the module propagates to the top-level frame, so
        # the frame may split, but the ConvBn body itself must not be compiled
        # as its own subgraph (fewer compiled ops than the baseline) and the
        # result must be bitwise equal to eager.
        self.assertLess(op_count, baseline_op_count)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    @torch._dynamo.config.patch(nested_graph_breaks=True)
    def test_qat_fused_conv_accuracy_on_xpu(self):
        """QAT fused ConvBn output must match eager under NGB on XPU."""
        from torch.ao.nn.intrinsic.qat.modules.conv_fused import ConvBnReLU2d
        from torch.ao.quantization import get_default_qat_qconfig

        torch.manual_seed(0)
        conv = (
            ConvBnReLU2d(
                64,
                64,
                3,
                padding=1,
                bias=False,
                qconfig=get_default_qat_qconfig("fbgemm"),
            )
            .eval()
            .to("xpu")
        )
        x = torch.randn(8, 64, 56, 56, device="xpu")

        def fn(mod, inp):
            with torch.autocast("xpu", dtype=torch.float16):
                return mod(inp)

        compiled_conv = copy.deepcopy(conv)
        eager = fn(conv, x)
        compiled = torch.compile(fn, backend="inductor")(compiled_conv, x)

        # With the suppression, the ConvBn body runs through the exact eager
        # kernels inside the compiled frame, so the results must be bitwise
        # equal. Any difference means the body was compiled, which is the
        # failure mode this suppression exists to prevent.
        torch.testing.assert_close(compiled, eager, rtol=0.0, atol=0.0)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
