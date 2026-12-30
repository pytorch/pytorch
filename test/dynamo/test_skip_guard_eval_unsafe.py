# Owner(s): ["module: dynamo"]

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch.testing._internal.common_utils import HardwareClassification


def my_custom_function(x):
    return x + 1


class RunDiffGuardTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_bool_recompile(self):
        def fn(x, y, c):
            if c:
                return x * y
            else:
                return x + y

        opt_fn = torch.compile(fn, backend="inductor")
        x = 2 * torch.ones(4)
        y = 3 * torch.ones(4)

        ref1 = opt_fn(x, y, True)
        ref2 = opt_fn(x, y, False)

        with torch.compiler.set_stance(skip_guard_eval_unsafe=True):
            res2 = opt_fn(x, y, False)
            res1 = opt_fn(x, y, True)

        self.assertEqual(ref1, res1)
        self.assertEqual(ref2, res2)

    def test_tensor_recompile(self):
        def fn(x, y):
            return x * y

        opt_fn = torch.compile(fn, backend="eager")
        x = torch.randn(4, dtype=torch.float32)
        y = torch.randn(4, dtype=torch.float32)

        ref1 = opt_fn(x, y)

        x64 = torch.randn(4, dtype=torch.float64)
        y64 = torch.randn(4, dtype=torch.float64)
        ref2 = opt_fn(x64, y64)

        with torch.compiler.set_stance(skip_guard_eval_unsafe=True):
            res1 = opt_fn(x, y)
            res2 = opt_fn(x64, y64)

        self.assertEqual(ref1, res1)
        self.assertEqual(ref2, res2)

    def test_post_recompile(self):
        class Foo:
            def __init__(self):
                self.a = 4
                self.b = 5

        foo = Foo()

        def fn(x):
            return x + foo.a + foo.b

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)

        x = torch.randn(4)
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 1)

        foo.a = 11
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)

        with torch.compiler.set_stance(skip_guard_eval_unsafe=True):
            # Set it back to original value
            foo.a = 4
            ref = fn(x)
            res = opt_fn(x)
            self.assertEqual(ref, res)

            foo.a = 11
            ref = fn(x)
            res = opt_fn(x)
            self.assertEqual(ref, res)

        # Check that we are back to original behavior
        foo.b = 8
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 3)

    def test_fail_on_tensor_shape_change(self):
        def fn(dt):
            return dt["x"] + 1

        x = torch.randn(4)
        dt = {}
        dt["x"] = x
        opt_fn = torch.compile(fn, backend="eager")
        opt_fn(dt)

        with self.assertRaisesRegex(
            RuntimeError, "Recompilation triggered with skip_guard_eval_unsafe stance"
        ):
            with torch.compiler.set_stance(skip_guard_eval_unsafe=True):
                x = torch.randn(4, 4)
                dt["x"] = x
                opt_fn(dt)

    def test_cache_line_pickup(self):
        def fn(x, a=None, b=None):
            x = x * 3
            if a:
                x = x * 5
            if b:
                x = x * 7
            return x

        opt_fn = torch.compile(fn, backend="eager")
        x = torch.ones(4)

        ref1 = opt_fn(x, a=None, b=None)
        ref2 = opt_fn(x, a=1, b=None)
        ref3 = opt_fn(x, a=1, b=1)

        with torch.compiler.set_stance(skip_guard_eval_unsafe=True):
            res1 = opt_fn(x, a=None, b=None)
            res2 = opt_fn(x, a=1, b=None)
            res3 = opt_fn(x, a=1, b=1)

        self.assertEqual(ref1, res1)
        self.assertEqual(ref2, res2)
        self.assertEqual(ref3, res3)

    def test_skip_all_guards_single_cache_entry(self):
        def fn(x):
            return x + 1

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(
            fn,
            backend=cnts,
            options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
        )

        x = torch.randn(4)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(cnts.frame_count, 1)

        entries = torch._dynamo.eval_frame._debug_get_cache_entry_list(fn)
        self.assertEqual(len(entries), 1)
        root = entries[0].guard_manager.root
        self.assertEqual(len(root.get_leaf_guards()), 0)
        self.assertEqual(len(root.get_accessors()), 0)
        self.assertEqual(len(root.get_epilogue_lambda_guards()), 0)

        with torch.compiler.set_stance(skip_guard_eval_unsafe=True):
            y = torch.randn(4, 4)
            self.assertEqual(opt_fn(y), fn(y))

        self.assertEqual(cnts.frame_count, 1)

    def test_parameter_only_module(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(4), requires_grad=True)
                self.scale = 2

            def forward(self):
                return self.weight.sin() * self.scale + 1

        model = Model().eval()
        cnts = torch._dynamo.testing.CompileCounter()
        opt_model = torch.compile(model, backend=cnts, fullgraph=True)

        with torch.no_grad():
            expected = model()
            self.assertEqual(opt_model(), expected)
            self.assertEqual(cnts.frame_count, 1)

            entries = torch._dynamo.eval_frame._debug_get_cache_entry_list(
                Model.forward.__code__
            )
            self.assertEqual(len(entries), 1)
            diff_root = entries[0].guard_manager.diff_guard_root
            self.assertIsNotNone(diff_root)
            self.assertEqual(len(diff_root.get_accessors()), 0)

            # Non-diff module attribute guards are still skipped.
            model.scale = 3
            with torch.compiler.set_stance(skip_guard_eval_unsafe=True):
                self.assertEqual(opt_model(), expected)

        # Root-level GlobalStateGuard is preserved (matching regular tensor inputs).
        with self.assertRaisesRegex(
            RuntimeError, "Recompilation triggered with skip_guard_eval_unsafe stance"
        ):
            with torch.compiler.set_stance(skip_guard_eval_unsafe=True):
                with torch.enable_grad():
                    opt_model()

        self.assertEqual(cnts.frame_count, 1)

    def test_scalar_only_function(self):
        def fn(a=1):
            return torch.ones(4) + a

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)

        expected = fn(1)
        self.assertEqual(opt_fn(1), expected)
        self.assertEqual(cnts.frame_count, 1)

        with torch.compiler.set_stance(skip_guard_eval_unsafe=True):
            self.assertEqual(opt_fn(1), expected)

        self.assertEqual(cnts.frame_count, 1)

        # After recompiling on a new scalar value, both entries stay distinguishable.
        expected2 = fn(2)
        self.assertEqual(opt_fn(2), expected2)
        self.assertEqual(cnts.frame_count, 2)

        with torch.compiler.set_stance(skip_guard_eval_unsafe=True):
            self.assertEqual(opt_fn(1), expected)
            self.assertEqual(opt_fn(2), expected2)

        self.assertEqual(cnts.frame_count, 2)

    def test_direct_parameter_input(self):
        def fn(w):
            return w.sin() + 1

        param = torch.nn.Parameter(torch.ones(4), requires_grad=False)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)

        expected = fn(param)
        self.assertEqual(opt_fn(param), expected)
        self.assertEqual(cnts.frame_count, 1)

        with torch.compiler.set_stance(skip_guard_eval_unsafe=True):
            self.assertEqual(opt_fn(param), expected)

        self.assertEqual(cnts.frame_count, 1)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
