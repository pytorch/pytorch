# Owner(s): ["module: dynamo"]
import dataclasses
import types
import unittest
import unittest.mock

import torch
import torch._dynamo.testing
import torch._inductor.test_case
from torch._dynamo.source import LocalSource
from torch._dynamo.testing import same
from torch.testing._internal.common_utils import HardwareClassification


class GuardTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_tensor_guard_after_split_base_mutation(self):
        def fn(x):
            return x + 1

        cnt = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=cnt, fullgraph=True)
        base = torch.arange(4.0, requires_grad=True) * 2
        view, _ = base.split(2)
        single = base[:2]
        with torch.no_grad():
            self.assertEqual(compiled(view), fn(view))
            base.add_(1)
            # Reading grad_fn would raise for the split and run a node
            # creation hook for the slice. Guard checks must do neither.
            nodes = []
            with torch.autograd.graph.node_creation_hook(nodes.append):
                self.assertEqual(compiled(view), fn(view))
                self.assertEqual(compiled(single), fn(single))
            self.assertEqual(nodes, [])
        self.assertEqual(cnt.frame_count, 1)

    def test_identity_matched_leaf_parameters(self):
        def fn(param, state):
            return param + next(iter(state))

        param = torch.nn.Parameter(torch.ones(2))
        key = torch.nn.Parameter(torch.ones(2))
        torch._dynamo.mark_static_address(param, guard=True)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(param, {key: None}), param + key)
        # Nested graph breaks can wrap fn and change the frame's local names.
        (entry,) = torch._dynamo.eval_frame._debug_get_cache_entry_list(
            compiled._torchdynamo_orig_callable
        )
        guards = str(entry.guard_manager)
        self.assertNotIn("TENSOR_MATCH", guards)
        self.assertNotIn("_get_output_grad_dtype", guards)

        other = torch.nn.Parameter(torch.ones(2))
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(compiled(param, {key: None}), param + key)
            with self.assertRaisesRegex(RuntimeError, "Detected recompile"):
                compiled(other, {key: None})
            with self.assertRaisesRegex(RuntimeError, "Detected recompile"):
                compiled(param, {other: None})

    def test_guard_failure_fn(self):
        def fn(x, y, k):
            x = x + 1
            y = y + 1
            return x * y * k

        x = torch.tensor([0.5, 0.5])
        y = torch.tensor([1.0, 1.0])

        guard_failure = None

        def guard_failures(failure):
            nonlocal guard_failure
            guard_failure = failure

        opt_fn = torch._dynamo.optimize(
            "eager", nopython=True, guard_fail_fn=guard_failures
        )(fn)

        x2 = torch.tensor([0.5, 0.5, 1.0])
        y2 = torch.tensor([0.5, 0.5, 0.5])

        opt_fn(x, y, 3)
        opt_fn(x2, y2, 5)

        if (
            not torch._dynamo.config.specialize_int
            and not torch._dynamo.config.assume_static_by_default
        ):
            # we didn't actually test guard_failure_fn here but whatever,
            # nice to see no guard failure on the test
            self.assertTrue(guard_failure is None)
        else:
            self.assertTrue(guard_failure is not None)

    def test_guard_failure_fn_shape_control(self):
        def fn(x, y):
            if x.shape[0] < 4:
                if y.shape[0] < 3:
                    return x * y
                else:
                    return x + y
            else:
                return -1

        x = torch.randn([2, 2])
        y = torch.randn([2, 2])

        guard_failure = None

        def guard_failures(failure):
            nonlocal guard_failure
            guard_failure = failure

        opt_fn = torch._dynamo.optimize(
            "eager", nopython=True, guard_fail_fn=guard_failures
        )(fn)

        x2 = torch.randn([5, 5])
        y2 = torch.randn([5, 5])

        opt_fn(x, y)
        opt_fn(x2, y2)

        self.assertTrue(guard_failure is not None)
        first_guard_failure = guard_failure[0].partition("\n")[0]
        self.assertIn(
            """tensor 'x' size mismatch at index 0. expected 2, actual 5""",
            first_guard_failure,
        )

    def test_guard_failure_fn2(self):
        def fn(x, y):
            x = x + 1
            y = y + 1
            return x * y

        x = torch.tensor([0.5, 0.5])
        y = torch.tensor([1.0, 1.0])

        guard_failure = None

        def guard_failures(failure):
            nonlocal guard_failure
            guard_failure = failure

        opt_fn = torch._dynamo.optimize(
            "eager", nopython=True, guard_fail_fn=guard_failures
        )(fn)

        x2 = torch.tensor([0.5, 0.5, 1.0])
        y2 = torch.tensor([0.5, 0.5, 0.5])

        opt_fn(x, y)
        opt_fn(x2, y2)

        if torch._dynamo.config.assume_static_by_default:
            self.assertIn(
                """tensor 'x' size mismatch at index 0. expected 2, actual 3""",
                guard_failure[0],
            )
        else:
            self.assertTrue(guard_failure is None)

    def test_guard_failure_fn_tensor_iter(self):
        def fn(x):
            for y in x:
                y.add_(1.0)
            return y

        guard_failure = None

        def guard_failures(failure):
            nonlocal guard_failure
            guard_failure = failure

        opt_fn = torch._dynamo.optimize(
            "eager", nopython=True, guard_fail_fn=guard_failures
        )(fn)

        args1 = torch.randn(10, 10)
        out = fn(args1)
        opt_out = opt_fn(args1)
        self.assertTrue(same(out, opt_out))

        args2 = torch.randn(9, 10)
        out = fn(args2)
        opt_out = opt_fn(args2)
        self.assertTrue(same(out, opt_out))

        # guard is expected for both static and dynamic shapes
        self.assertTrue(guard_failure is not None)
        self.assertIn(
            """size mismatch at index 0. expected 10, actual 9""",
            guard_failure[0],
        )

    def test_no_guard_for_unused_sym_node_fstring(self):
        def fn(x):
            y = x.sin()
            f"{x.shape[0]}"
            return y

        guard_failure = None

        def guard_failures(failure):
            nonlocal guard_failure
            guard_failure = failure

        opt_fn = torch._dynamo.optimize(
            "eager", guard_fail_fn=guard_failures, dynamic=True
        )(fn)
        args1 = torch.randn(10, 11)
        out = fn(args1)
        opt_out = opt_fn(args1)
        self.assertEqual(out, opt_out)

        # We change x.shape[0] to test whether it's guarded
        args2 = torch.randn(9, 11)
        out = fn(args2)
        opt_out = opt_fn(args2)
        self.assertEqual(out, opt_out)
        self.assertEqual(guard_failure, None)

    def test_no_guard_for_unused_input(self):
        def fn(x, y):
            return x + 1

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, dynamic=False)
        opt_fn(torch.randn(3), torch.randn(3))
        opt_fn(torch.randn(3), torch.randn(5))
        opt_fn(torch.randn(3), 42)
        self.assertEqual(cnt.frame_count, 1)

    def test_no_guard_for_unused_scalar_input(self):
        def fn(x, n):
            return x + 1

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, dynamic=False)
        opt_fn(torch.randn(3), 5)
        opt_fn(torch.randn(3), 99)
        opt_fn(torch.randn(3), "hello")
        self.assertEqual(cnt.frame_count, 1)

    def test_no_guard_for_unused_input_when_locals_called(self):
        # locals() is handled at trace time by _call_frame_locals_snapshot, which
        # adds pruned locals back from tx.f_locals and installs guards on them.
        # So y still causes a recompile when its shape changes.
        def fn(x, y):
            return locals()["x"] + 1

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, dynamic=False)
        opt_fn(torch.randn(3), torch.randn(3))
        opt_fn(torch.randn(3), torch.randn(5))
        self.assertEqual(cnt.frame_count, 2)

    def test_locals_dict_access_of_unused_param_works(self):
        def fn(x, y):
            return locals()["y"] + x

        opt_fn = torch.compile(fn, backend="eager")
        x, y = torch.randn(3), torch.randn(3)
        self.assertEqual(opt_fn(x, y), fn(x, y))

    def test_locals_alias_access_of_unused_param_works(self):
        # locals() called via an alias (locals2 = locals in global scope) must
        # still expose pruned locals; _call_frame_locals_snapshot adds them back.
        locals2 = locals

        def fn(x, y):
            return locals2()["y"] + x

        opt_fn = torch.compile(fn, backend="eager")
        x, y = torch.randn(3), torch.randn(3)
        self.assertEqual(opt_fn(x, y), fn(x, y))

    def test_no_guard_for_unused_input_varargs(self):
        def fn(x, *args, **kwargs):
            return x + 1

        opt_fn = torch.compile(fn, backend="eager")
        x = torch.randn(3)
        result = opt_fn(x, torch.randn(2), extra=torch.randn(1))
        self.assertEqual(result, fn(x))

    def test_no_guard_for_unused_input_still_recompiles_on_used(self):
        def fn(x, y):
            return x + 1

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, dynamic=False)
        opt_fn(torch.randn(3), torch.randn(3))
        opt_fn(torch.randn(3), torch.randn(5))
        self.assertEqual(cnt.frame_count, 1)
        opt_fn(torch.randn(4), torch.randn(3))
        self.assertEqual(cnt.frame_count, 2)

    def test_no_guard_for_unused_input_with_graph_break(self):
        def fn(x, y):
            z = x + 1
            torch._dynamo.graph_break()
            return z + 2

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, dynamic=False)
        opt_fn(torch.randn(3), torch.randn(3))
        after_first = cnt.frame_count
        opt_fn(torch.randn(3), torch.randn(5))
        self.assertEqual(cnt.frame_count, after_first)

    def test_no_guard_for_input_unused_before_graph_break(self):
        # y is not read before the break, so the first subgraph must not
        # guard on it. Only the resume function (which reads y) should guard.
        def fn(x, y):
            z = x + 1
            torch._dynamo.graph_break()
            return z + y.sum()

        recompiled_names = []

        def guard_failures(failure):
            recompiled_names.append(failure.orig_code.co_name)

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(
            cnt, nopython=False, guard_fail_fn=guard_failures
        )(fn)

        x = torch.randn(3)
        y1, y2, y3 = torch.randn(3), torch.randn(5), torch.randn(9)
        self.assertEqual(opt_fn(x, y1), fn(x, y1))

        self.assertEqual(opt_fn(x, y2), fn(x, y2))
        self.assertEqual(opt_fn(x, y3), fn(x, y3))
        # Resume function recompiled (y's shape changed), base frame did not.
        self.assertTrue(recompiled_names)
        self.assertNotIn(fn.__code__.co_name, recompiled_names)

    def test_guard_sym_node_fstring_when_used(self):
        def fn(x):
            # assign fstring to a variable causes the fstring to be used,
            # which realizes the variable tracker.
            f_str = f"{x.shape[0]}"
            return x.sin(), f_str

        guard_failure = None

        def guard_failures(failure):
            nonlocal guard_failure
            guard_failure = failure

        opt_fn = torch._dynamo.optimize(
            "eager", guard_fail_fn=guard_failures, dynamic=True
        )(fn)
        args1 = torch.randn(10, 11)
        out = fn(args1)
        opt_out = opt_fn(args1)
        self.assertEqual(out, opt_out)

        # We change x.shape[0] to test whether it's guarded
        args2 = torch.randn(9, 11)
        out = fn(args2)
        opt_out = opt_fn(args2)
        self.assertEqual(out, opt_out)
        self.assertTrue(guard_failure is not None)
        self.assertIn("""tensor 'x' size mismatch at index 0""", guard_failure[0])

    def test_guards_strip_function_call(self):
        from torch._dynamo.guards import strip_function_call

        test_case = [
            ("___odict_getitem(a, 1)", "a"),
            ("a.layers[slice(2)][0]._xyz", "a"),
            ("getattr(a.layers[slice(2)][0]._abc, '0')", "a"),
            ("getattr(getattr(a.x[3], '0'), '3')", "a"),
            ("a.layers[slice(None, -1, None)][0]._xyz", "a"),
            ("a.layers[func('offset', -1, None)][0]._xyz", "a"),
        ]
        # strip_function_call should extract the object from the string.
        for name, expect_obj in test_case:
            self.assertEqual(strip_function_call(name), expect_obj)

    @dataclasses.dataclass
    class CSETestCase:
        expr: str
        preface: list[str] = dataclasses.field(default_factory=list)
        expected: str | None = None

    def test_guards_cse_pass_single(self):
        from torch._dynamo._guard_codegen import PyExprCSEPass

        testcase = self.CSETestCase
        testcases = [
            # Nothing gets CSE-d, since the only repeated sub-expression is 'x'.
            # i.e. not a node type we are interested on.
            testcase(expr="x[0].a"),
            testcase(expr="x[1].a"),
            testcase(expr="x[2].a"),
            # 'a.b.c' gets CSE-d, since it's a sub-expression used more than 'PyExprCSEPass.USE_THRESHOLD'.
            testcase(
                expr="a.b.c[0].d.e",
                preface=["_var0 = a.b", "_var1 = _var0.c"],
                expected="_var1[0].d.e",
            ),
            testcase(expr="a.b.c[1].d.e", expected="_var1[1].d.e"),
            testcase(expr="a.b.c[2].d.e", expected="_var1[2].d.e"),
            # 'm.n[0]' gets CSE-d, since it is a sub-expression used more than 'PyExprCSEPass.USE_THRESHOLD'.
            testcase(
                expr="f(m.n[0], '0').x.y.z",
                preface=["_var2 = m.n", "_var3 = _var2[0]"],
                expected="f(_var3, '0').x.y.z",
            ),
            testcase(expr="f(m.n[0], '1').x.y.z", expected="f(_var3, '1').x.y.z"),
            testcase(expr="f(m.n[0], '2').x.y.z", expected="f(_var3, '2').x.y.z"),
            # The whole expression gets CSE-d, as well as all of its sub-expressions.
            testcase(
                expr="self.g(a, b).k",
                preface=["_var4 = self.g", "_var5 = _var4(a, b)", "_var6 = _var5.k"],
                expected="_var6",
            ),
            testcase(expr="self.g(a, b).k", expected="_var6"),
            testcase(expr="self.g(a, b).k", expected="_var6"),
        ]
        csepass = PyExprCSEPass()
        csepass.count([t.expr for t in testcases])

        for t in testcases:
            preface, expr = csepass.replace(t.expr)
            self.assertEqual(preface, t.preface)
            expected = t.expected if t.expected is not None else t.expr
            self.assertEqual(expr, expected)

    def test_guards_cse_pass_multiple(self):
        from torch._dynamo._guard_codegen import PyExprCSEPass

        testcase = self.CSETestCase
        testcases = [
            testcase(
                expr="x[0].a < x[1].a * (3 - x[2].a)",
                expected="x[0].a < x[1].a * (3 - x[2].a)",
            ),
            testcase(
                expr="a.b.c[0].d.e + a.b.c[1].d.e * a.b.c[2].d.e > 0",
                preface=["_var0 = a.b", "_var1 = _var0.c"],
                expected="_var1[0].d.e + _var1[1].d.e * _var1[2].d.e > 0",
            ),
            testcase(
                expr="f(m.n[0], '0').x.y.z * f(m.n[0], '1').x.y.z * f(m.n[0], '2').x.y.z < 512",
                preface=["_var2 = m.n", "_var3 = _var2[0]"],
                expected="f(_var3, '0').x.y.z * f(_var3, '1').x.y.z * f(_var3, '2').x.y.z < 512",
            ),
            testcase(
                expr="self.g(a, b).k + (1 - self.g(a, b).k) <= m[0].a + self.g(a, b).k",
                preface=["_var4 = self.g", "_var5 = _var4(a, b)", "_var6 = _var5.k"],
                expected="_var6 + (1 - _var6) <= m[0].a + _var6",
            ),
        ]

        csepass = PyExprCSEPass()
        csepass.count([t.expr for t in testcases])

        for t in testcases:
            preface, expr = csepass.replace(t.expr)
            self.assertEqual(preface, t.preface)
            expected = t.expected
            expected = expected if expected is not None else t.expr
            self.assertEqual(expr, expected)

    def test_guard_function_builder_with_cse(self):
        from torch._dynamo._guard_codegen import build_guard_function

        exprs = [
            "x[0].a < x[1].a * (3 - x[2].a)",
            "a.b.c[0].d.e + a.b.c[1].d.e * a.b.c[2].d.e > 0",
            "f(m.n[0], '0').x.y.z * f(m.n[0], '1').x.y.z * f(m.n[0], '2').x.y.z < 512",
            "self.g(a, b).k + (1 - self.g(a, b).k) <= m[0].a + self.g(a, b).k",
        ]

        _, pycode = build_guard_function(exprs, "")
        expected = """\
def ___make_guard_fn():
    def guard(L):
        if not (x[0].a < x[1].a * (3 - x[2].a)):
            return False
        _var0 = a.b
        _var1 = _var0.c
        if not (_var1[0].d.e + _var1[1].d.e * _var1[2].d.e > 0):
            return False
        _var2 = m.n
        _var3 = _var2[0]
        if not (f(_var3, '0').x.y.z * f(_var3, '1').x.y.z * f(_var3, '2').x.y.z < 512):
            return False
        _var4 = self.g
        _var5 = _var4(a, b)
        _var6 = _var5.k
        if not (_var6 + (1 - _var6) <= m[0].a + _var6):
            return False
        return True
    return guard
"""

        self.assertEqual(expected, pycode)

    def test_guard_filter_entry_snapshots_the_guard_code(self):
        # entry.code_parts is populated from orig_guard.code_list at inspection
        # time and owned by the entry: a later build_guards rebinds that
        # attribute (to None, then to a fresh list), so an entry that read it
        # through orig_guard would see the later build, not the one inspected.
        from torch._dynamo.guards import make_guard_filter_entry
        from torch._guards import Guard

        guard = Guard(LocalSource("x"), lambda *a: None)
        guard.code_list = ["___check_type_id(L['x'], 1)"]
        builder = types.SimpleNamespace(get=lambda g: 1)
        entry = make_guard_filter_entry(guard, builder)
        self.assertEqual(entry.code_parts, ("___check_type_id(L['x'], 1)",))
        # Stricter than production, which never mutates the list in place:
        # keeps the tuple() copy from being replaced by the list reference.
        guard.code_list.clear()
        guard.code_list.append("something else")
        self.assertEqual(entry.code_parts, ("___check_type_id(L['x'], 1)",))
        guard.code_list = None
        self.assertEqual(entry.code_parts, ("___check_type_id(L['x'], 1)",))
        self.assertEqual(make_guard_filter_entry(guard, builder).code_parts, ())

    def test_guard_filter_fn_by_id(self):
        def guard_filter_fn(entries):
            return [entry.guard_type != "ID_MATCH" for entry in entries]

        @torch.compile(
            fullgraph=True,
            options={"guard_filter_fn": guard_filter_fn},
            backend="eager",
        )
        def fn(x):
            return id(x)

        inputs = (torch.randn(3, 2),)
        fn(*inputs)

        inputs_1 = (torch.randn(3, 2),)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(fn(*inputs_1), id(inputs[0]))

    def test_guard_filter_fn_by_is_global(self):
        def guard_filter_fn(entries):
            return [not entry.is_global for entry in entries]

        global GLOBAL_INT

        @torch.compile(
            fullgraph=True,
            options={"guard_filter_fn": guard_filter_fn},
            backend="eager",
        )
        def fn(x):
            return x + GLOBAL_INT

        GLOBAL_INT = 1
        fn(torch.randn(3, 2))

        GLOBAL_INT = 2
        inputs = (torch.randn(3, 2),)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(fn(*inputs), inputs[0] + 1)

    def test_guard_filter_fn_by_name_and_value(self):
        def guard_filter_fn(entries):
            return [
                not (entry.name == "y" and entry.value is None) for entry in entries
            ]

        @torch.compile(
            fullgraph=True,
            options={"guard_filter_fn": guard_filter_fn},
            backend="eager",
        )
        def fn(x, y):
            if y is not None:
                x += y
            return x

        fn(torch.randn(3, 2), None)

        inputs = (torch.randn(3, 2), torch.tensor(1))
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(fn(*inputs), inputs[0])

    def test_guard_filter_inbuilt_nn_modules(self):
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = torch.nn.LayerNorm(8)

            def forward(self, x):
                return self.norm(x)

        mod = Mod()
        opt_mod = torch.compile(
            mod,
            backend="eager",
            options={
                "guard_filter_fn": torch.compiler.skip_guard_on_inbuilt_nn_modules_unsafe
            },
        )

        x = torch.rand(4, 8)
        opt_mod(x)

        mod.norm.eps = 1e-02
        # Since the guards are skipped on inbuilt nn modules, we should not recompile
        with unittest.mock.patch("torch._dynamo.config.error_on_recompile", True):
            opt_mod(x)

    def test_guard_filter_nn_modules(self):
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.c = 2
                self.norm = torch.nn.LayerNorm(8)

            def forward(self, x):
                return self.norm(x) + self.c

        mod = Mod()
        opt_mod = torch.compile(
            mod,
            backend="eager",
            options={
                "guard_filter_fn": torch.compiler.skip_guard_on_all_nn_modules_unsafe
            },
        )

        x = torch.rand(4, 8)
        opt_mod(x)

        mod.c = 3
        # Since the guards are skipped on all nn modules, we should not recompile
        with unittest.mock.patch("torch._dynamo.config.error_on_recompile", True):
            opt_mod(x)

    def test_guard_filter_tensors(self):
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.c = 2.0
                self.norm = torch.nn.LayerNorm(8)

            def forward(self, x):
                return self.norm(x) + self.c

        mod = Mod()
        opt_mod = torch.compile(
            mod,
            backend="eager",
            options={
                "guard_filter_fn": torch.compiler.keep_tensor_guards_unsafe,
            },
        )

        x = torch.rand(4, 8)
        opt_mod(x)

        mod.c = 3.0
        # Since the guards are skipped on all tensors
        with unittest.mock.patch("torch._dynamo.config.error_on_recompile", True):
            opt_mod(x)

    def test_guard_filter_globals(self):
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.c = 2
                self.norm = torch.nn.LayerNorm(8)

            def forward(self, x):
                return self.norm(x) + self.c + GLOBAL_INT

        mod = Mod()
        opt_mod = torch.compile(
            mod,
            backend="eager",
            options={
                "guard_filter_fn": torch.compiler.skip_guard_on_globals_unsafe,
            },
        )

        global GLOBAL_INT
        GLOBAL_INT = 1
        x = torch.rand(4, 8)
        opt_mod(x)

        GLOBAL_INT = 2
        # Since the guards are skipped on globals, we should not recompile
        with unittest.mock.patch("torch._dynamo.config.error_on_recompile", True):
            opt_mod(x)

    def test_guard_string_escaped(self):
        d = {frozenset({0}): {frozenset({0}): 1}}

        @torch.compile(backend="eager")
        def f(x):
            return x + d[frozenset({0})][frozenset({0})]

        x = torch.ones(3)
        self.assertEqual(x + 1, f(x))


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
