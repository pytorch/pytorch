# Owner(s): ["module: dynamo"]
import torch
import torch._dynamo.testing
import torch._inductor.test_case
from torch._dynamo.testing import CompileCounter
from torch.testing._internal.common_utils import HardwareClassification


GLOBAL_INT = 1


# Module-level function used as a torch._check message (UserFunctionVariable,
# as opposed to a nested closure defined inside the compiled region).
def global_check_message():
    return "global check message"


class TorchCheckTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_cond_runtime_assert_generation(self):
        def fn(x):
            y = x.nonzero()  # unbacked binding u0
            torch._check(y.shape[0] % 4 == 0)

            return torch.randn(y.shape[0])

        @torch.compile(dynamic=True, backend="aot_eager")
        def foo(x):
            b = torch.cond(
                pred=(x.shape[0] % 4 == 0),
                true_fn=lambda: fn(x),
                false_fn=lambda: fn(x),
            )

            return b

        foo(torch.randn(4, 4))
        with self.assertRaisesRegex(
            RuntimeError, "Runtime assertion failed for expression Eq(Mod(u1, 4), 0)*"
        ):
            foo(torch.randn(5, 5))

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_bound_shape_checks(self):
        def f1(x, y):
            b = x.item()
            torch._check(b >= 0)
            torch._check(b < y.shape[0])
            return y[:b]

        fn1 = torch.compile(f1, fullgraph=True, backend="eager")
        fn1(torch.tensor(4), torch.ones(10))

        def f2(x, index):
            idx = index.item()
            torch._check(idx >= 0)
            torch._check(idx < x.size(0))
            return x[idx]

        A = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        index = torch.tensor(1, dtype=torch.int64)
        fn2 = torch.compile(f2, fullgraph=True, backend="eager")
        fn2(A, index)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_torch_check(self):
        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts, fullgraph=True)
        def f(x):
            y = x.item()
            torch._check(y >= 0)
            return torch.arange(0, y)

        f(torch.tensor([3]))
        f(torch.tensor([4]))
        self.assertEqual(cnts.frame_count, 1)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_torch_check_symbolic_shape_rel(self):
        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts, fullgraph=True)
        def f(x):
            y = x.item()
            torch._check(x.shape[0] == 1)
            torch._check(x.shape[0] != 2)
            torch._check(x.shape[0] >= 0)
            torch._check(x.shape[0] > 0)
            torch._check(x.shape[0] < 4)
            torch._check(x.shape[0] <= 3)
            return torch.arange(0, y)

        f(torch.tensor([3]))
        f(torch.tensor([4]))
        self.assertEqual(cnts.frame_count, 1)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    # Translation validation changes the exception type, don't run with it
    @torch.fx.experimental._config.patch(translation_validation=False)
    def test_torch_check_nonnegative(self):
        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts, fullgraph=True)
        def f(x):
            y = x.item()
            torch._check(y >= 0)
            # Cannot conditional on unbacked SymInt
            if y == 0:
                assert False  # noqa: B011, S101
            else:
                return torch.arange(0, y)

        self.assertRaises(torch._dynamo.exc.UserError, lambda: f(torch.tensor([3])))

    def test_check_compiles_when_predicate_true_and_message_has_no_closure(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3, lambda: "Shape is not greater than 3")
            return x + 1

        x = torch.randn(4)
        torch._dynamo.maybe_mark_dynamic(x, 0)

        y = f(x)
        self.assertEqual(y.shape, x.shape)

    def test_check_compiles_when_predicate_true_constant_and_message_has_no_closure(
        self,
    ):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3, lambda: "Shape is not greater than 3")
            return x + 1

        x = torch.randn(4)

        y = f(x)
        self.assertEqual(y.shape, x.shape)

    def test_check_constant_true_ignores_message_closure(self):
        def f(x):
            torch._check(x.ndim == 2, lambda: f"Expected matrix, got {x.shape}")
            return x.sin() + 1

        x = torch.randn(2, 3)
        compiled = torch.compile(f, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), f(x))

    def test_check_compiles_when_predicate_true_and_message_string(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3, "Shape is not greater than 3")
            return x + 1

        x = torch.randn(4)
        torch._dynamo.maybe_mark_dynamic(x, 0)

        y = f(x)
        self.assertEqual(y.shape, x.shape)

    def test_check_raises_at_runtime_when_predicate_false_and_message_string(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3, "Shape is not greater than 3")
            return x + 1

        x = torch.randn(3)
        torch._dynamo.maybe_mark_dynamic(x, 0)

        with self.assertRaisesRegex(RuntimeError, "Shape is not greater than 3"):
            f(x)

    def test_check_compiles_when_predicate_true_constant_and_message_None(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3)
            return x + 1

        x = torch.randn(4)

        y = f(x)
        self.assertEqual(y.shape, x.shape)

    def test_check_compiles_when_predicate_true_and_message_None(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3)
            return x + 1

        x = torch.randn(4)
        torch._dynamo.maybe_mark_dynamic(x, 0)

        y = f(x)
        self.assertEqual(y.shape, x.shape)

    def test_check_compiles_when_predicate_true_and_message_has_global(self):
        global GLOBAL_INT
        GLOBAL_INT = 1

        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3, lambda: f"{GLOBAL_INT} is not greater than 3")
            return x + 1

        x = torch.randn(4)
        torch._dynamo.maybe_mark_dynamic(x, 0)

        y = f(x)
        self.assertEqual(y.shape, x.shape)

    def test_check_raises_at_runtime_when_predicate_false_and_message_has_global(self):
        global GLOBAL_INT
        GLOBAL_INT = 1

        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3, lambda: f"{GLOBAL_INT} is not greater than 3")
            return x + 1

        x = torch.randn(3)
        torch._dynamo.maybe_mark_dynamic(x, 0)

        with self.assertRaisesRegex(
            RuntimeError, f"{GLOBAL_INT} is not greater than 3"
        ):
            f(x)

    def test_check_compiles_when_predicate_true_and_message_module_level_fn(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3, global_check_message)
            return x + 1

        x = torch.randn(4)
        torch._dynamo.maybe_mark_dynamic(x, 0)

        y = f(x)
        self.assertEqual(y.shape, x.shape)

    def test_check_raises_at_runtime_when_predicate_false_and_message_module_level_fn(
        self,
    ):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3, global_check_message)
            return x + 1

        x = torch.randn(3)
        torch._dynamo.maybe_mark_dynamic(x, 0)

        with self.assertRaisesRegex(RuntimeError, "global check message"):
            f(x)

    def test_check_compiles_when_predicate_true_and_message_non_str_constant(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3, 12345)
            return x + 1

        x = torch.randn(4)
        torch._dynamo.maybe_mark_dynamic(x, 0)

        y = f(x)
        self.assertEqual(y.shape, x.shape)

    def test_check_raises_at_runtime_when_predicate_false_and_message_non_str_constant(
        self,
    ):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3, 12345)
            return x + 1

        x = torch.randn(3)
        torch._dynamo.maybe_mark_dynamic(x, 0)

        with self.assertRaisesRegex(RuntimeError, "12345"):
            f(x)

    def test_check_graph_breaks_when_message_is_unsupported_type(self):
        # A tensor message is neither a constant nor a function.
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3, x)
            return x + 1

        x = torch.randn(4)
        torch._dynamo.maybe_mark_dynamic(x, 0)

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Can't extract message from torch._check"
        ):
            f(x)

    def test_check_graph_breaks_when_message_is_bound_method(self):
        # A bound method is a function-VT subclass whose reconstructed function
        # drops the receiver, so it is rejected rather than mis-evaluated.
        class M:
            def msg(self):
                return "bound method message"

            def forward(self, x):
                torch._check(x.shape[0] > 3, self.msg)
                return x + 1

        x = torch.randn(4)
        torch._dynamo.maybe_mark_dynamic(x, 0)

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Can't extract message from torch._check"
        ):
            torch.compile(M().forward, backend="eager", fullgraph=True)(x)

    def test_check_raises_at_runtime_when_predicate_false_and_message_None(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3)
            return x + 1

        x = torch.randn(3)
        torch._dynamo.maybe_mark_dynamic(x, 0)

        with self.assertRaisesRegex(RuntimeError, None):
            f(x)

    def test_check_raises_at_runtime_when_predicate_false_constant_and_message_None(
        self,
    ):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3)
            return x + 1

        x = torch.randn(3)

        with self.assertRaisesRegex(RuntimeError, None):
            f(x)

    def test_check_raises_at_runtime_when_predicate_false_and_message_has_no_closure(
        self,
    ):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3, lambda: "Shape is not greater than 3")
            return x + 1

        x = torch.randn(3)
        torch._dynamo.maybe_mark_dynamic(x, 0)

        with self.assertRaisesRegex(RuntimeError, "Shape is not greater than 3"):
            f(x)

    def test_check_raises_at_runtime_when_predicate_false_constant_and_message_has_no_closure(
        self,
    ):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3, lambda: "Shape is not greater than 3")
            return x + 1

        x = torch.randn(3)

        with self.assertRaisesRegex(RuntimeError, "Shape is not greater than 3"):
            f(x)

    def test_check_assert_error_at_runtime_when_predicate_false_and_message_has_closure(
        self,
    ):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3, lambda: f"{x.shape[0]} is not greater than 3")
            return x + 1

        x = torch.randn(3)
        torch._dynamo.maybe_mark_dynamic(x, 0)

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Can't .* torch._check"
        ):
            f(x)

    def test_check_assert_error_at_runtime_when_predicate_true_and_message_has_closure(
        self,
    ):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check(x.shape[0] > 3, lambda: f"{x.shape[0]} is not greater than 3")
            return x + 1

        x = torch.randn(4)
        torch._dynamo.maybe_mark_dynamic(x, 0)

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Can't .* torch._check"
        ):
            f(x)

    def test_check_with_constant_true(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check_with(ValueError, x.shape[0] > 3, lambda: "bad shape")
            return x + 1

        x = torch.randn(4)
        self.assertEqual(f(x), x + 1)

    def test_check_with_constant_false_raises(self):
        @torch.compile(backend="eager")
        def f(x):
            torch._check_with(ValueError, x.shape[0] > 3, lambda: "bad shape")
            return x + 1

        with self.assertRaises((ValueError, RuntimeError)):
            f(torch.randn(3))

    def test_check_with_try_except(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            try:
                torch._check_with(ValueError, False, lambda: "expected")
            except ValueError:
                pass
            return x + 1

        x = torch.randn(4)
        self.assertEqual(f(x), x + 1)

    def test_check_value(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check_value(x.shape[0] > 3, lambda: "bad value")
            return x + 1

        x = torch.randn(4)
        self.assertEqual(f(x), x + 1)

        @torch.compile(backend="eager")
        def f_fail(x):
            torch._check_value(x.shape[0] > 3, lambda: "bad value")
            return x + 1

        # RuntimeError because graph lowers to torch._check
        with self.assertRaises((ValueError, RuntimeError)):
            f_fail(torch.randn(3))

    def test_check_index(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check_index(x.shape[0] > 3, lambda: "bad index")
            return x + 1

        x = torch.randn(4)
        self.assertEqual(f(x), x + 1)

        @torch.compile(backend="eager")
        def f_fail(x):
            torch._check_index(x.shape[0] > 3, lambda: "bad index")
            return x + 1

        with self.assertRaises((IndexError, RuntimeError)):
            f_fail(torch.randn(3))

    def test_check_type(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check_type(x.shape[0] > 3, lambda: "bad type")
            return x + 1

        x = torch.randn(4)
        self.assertEqual(f(x), x + 1)

        @torch.compile(backend="eager")
        def f_fail(x):
            torch._check_type(x.shape[0] > 3, lambda: "bad type")
            return x + 1

        with self.assertRaises((TypeError, RuntimeError)):
            f_fail(torch.randn(3))

    def test_check_not_implemented(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check_not_implemented(x.shape[0] > 3, lambda: "not impl")
            return x + 1

        x = torch.randn(4)
        self.assertEqual(f(x), x + 1)

        @torch.compile(backend="eager")
        def f_fail(x):
            torch._check_not_implemented(x.shape[0] > 3, lambda: "not impl")
            return x + 1

        with self.assertRaises((NotImplementedError, RuntimeError)):
            f_fail(torch.randn(3))

    def test_check_tensor_all(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check_tensor_all(x > 0, lambda: "all must be positive")
            return x + 1

        x = torch.tensor([1.0, 2.0, 3.0])
        self.assertEqual(f(x), x + 1)

    def test_check_tensor_all_with(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            torch._check_tensor_all_with(
                ValueError, x > 0, lambda: "all must be positive"
            )
            return x + 1

        x = torch.tensor([1.0, 2.0, 3.0])
        self.assertEqual(f(x), x + 1)

    def test_check_tensor_predicate_raises_clear_error(self):
        @torch.compile(backend="eager")
        def f(x):
            torch._check(x > 0)
            return torch.log(x)

        with self.assertRaisesRegex(
            TypeError, r"cond must be a bool.*torch[.]_check_tensor_all"
        ) as cm:
            f(torch.rand(1))

        self.assertNotIn("FakeTensor", str(cm.exception))

    def test_check_with_closure_constant(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            msg = "shape check failed"
            torch._check_with(ValueError, x.shape[0] > 3, lambda: msg)
            return x + 1

        x = torch.randn(4)
        self.assertEqual(f(x), x + 1)

    def test_assert(self):
        @torch.compile(backend="eager")
        def fn1(x):
            assert x.shape != x.shape  # noqa: S101

        with self.assertRaises(AssertionError):
            a = torch.randn(10)
            fn1(a)

        def fn2(x):
            assert x.shape == x.shape  # noqa: S101
            return x.abs()

        torch._dynamo.testing.standard_test(self, fn=fn2, nargs=1, expected_ops=1)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_runtime_assert_replacement(self):
        @torch.compile(backend="eager")
        def fn(x, y):
            z = y.item()
            torch._check(z == 3)
            return x + z

        fn(torch.randn(4), torch.tensor([3]))
        self.assertRaises(RuntimeError, lambda: fn(torch.randn(4), torch.tensor([4])))

    def test_str_format_assert1(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(img):
            x = torch.sin(img)
            val = x.shape[-2:]
            torch._assert(len(val) == 2, f"shape {img.shape}")
            return img + x

        img1 = torch.randn(1, 1, 8, 8)
        res = fn(img1)
        self.assertEqual(res, img1 + torch.sin(img1))

    def test_str_format_assert2(self):
        cnt = CompileCounter()

        @torch.compile(backend=cnt)
        def fn(img):
            x = torch.sin(img)
            torch._assert(
                img.shape[-2] == 8 and img.shape[-1] == 16, f"shape {img.shape}"
            )
            return img + x

        img1 = torch.randn(1, 3, 8, 16)
        res = fn(img1)
        self.assertEqual(res, img1 + torch.sin(img1))
        self.assertEqual(cnt.frame_count, 1)

        # trigger a recompile and graph break
        img2 = torch.randn(1, 3, 8, 15)
        self.assertRaises(AssertionError, lambda: fn(img2))

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_check_simplification(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            u0, u1 = x.tolist()
            torch._check((2 * u0) // (u0 + u1) != 0)
            if (2 * u0) // (u0 + u1) == 0:
                return torch.tensor(True)
            else:
                return torch.tensor(False)

        fn(torch.tensor([3, 3]))


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
