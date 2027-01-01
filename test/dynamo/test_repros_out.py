# Owner(s): ["module: dynamo"]
import contextlib
import warnings

import torch
import torch._dynamo.test_case
import torch.library
from torch._dynamo.testing import CompileCounter, same
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class ReproOutTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self) -> None:
        super().setUp()
        try:
            from .utils import install_guard_manager_testing_hook
        except ImportError:
            from utils import install_guard_manager_testing_hook

        self.exit_stack = contextlib.ExitStack()
        self.exit_stack.enter_context(
            install_guard_manager_testing_hook(self.guard_manager_clone_hook_fn)
        )

    def tearDown(self) -> None:
        self.exit_stack.close()
        super().tearDown()

    def guard_manager_clone_hook_fn(self, guard_manager_wrapper, f_locals, builder):
        root = guard_manager_wrapper.root
        cloned_root = root.clone_manager(lambda x: True)
        cloned_wrapper = torch._dynamo.guards.GuardManagerWrapper(cloned_root)
        self.assertEqual(str(guard_manager_wrapper), str(cloned_wrapper))
        self.assertTrue(cloned_root.check(f_locals))
        if guard_manager_wrapper.diff_guard_root:
            self.assertTrue(guard_manager_wrapper.diff_guard_root.check(f_locals))

    # https://github.com/pytorch/pytorch/issues/113010
    def test_out_overload_non_contiguous(self):
        def f(x, y):
            return torch.abs(x, out=y.T)

        f_compiled = torch.compile(f, backend="aot_eager")

        x_ref = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        y_ref = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        x_test = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        y_test = torch.arange(4, dtype=torch.float32).reshape(2, 2)

        out_ref = f(x_ref, y_ref)
        out_test = f_compiled(x_test, y_test)
        self.assertEqual(out_ref, out_test)
        self.assertEqual(y_ref, y_test)

    # https://github.com/pytorch/pytorch/issues/164555
    def test_out_overload_channels_last(self):
        def fn():
            x = torch.ones(2, 2, 2, 3, dtype=torch.bfloat16).to(
                memory_format=torch.channels_last
            )
            out = torch.empty_like(x)

            torch.add(x, x, out=out)
            return out

        eager_out = fn()
        for backend in ("eager", "aot_eager"):
            compiled_fn = torch.compile(fn, backend=backend, fullgraph=True)
            compiled_out = compiled_fn()

            self.assertEqual(eager_out, compiled_out)
            self.assertEqual(eager_out.stride(), compiled_out.stride())
            self.assertTrue(
                compiled_out.is_contiguous(memory_format=torch.channels_last)
            )

    def test_sort_out(self):
        dtype = torch.float32
        device = "cpu"

        def fn():
            tensor = torch.randn((3, 5), dtype=dtype, device=device)[:, 0]
            values1 = torch.tensor(0, dtype=dtype, device=device)
            indices1 = torch.tensor(0, dtype=torch.long, device=device)
            torch.sort(tensor, out=(values1, indices1))
            self.assertEqual(values1.stride(), (1,))
            self.assertEqual(indices1.stride(), (1,))

        fn()
        opt_fn = torch.compile(fn, backend="eager")
        opt_fn()

    def test_sort_out2(self):
        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.sorted = torch.nn.Buffer(torch.ones(4, 4))
                self.indices = torch.nn.Buffer(torch.ones(4, 4, dtype=torch.long))

            def forward(self, x):
                torch.sort(x, out=(self.sorted, self.indices))
                return (x + 1, self.sorted, self.indices)

        x = torch.randn(4, 4)
        m = MyModule()
        ref = m(x)
        opt_m = torch.compile(m, backend="eager")
        res = opt_m(x)
        self.assertTrue(same(ref, res))

    def test_sigmoid_out(self):
        dtype = torch.float32
        device = "cpu"

        def fn():
            inp = torch.randn((3, 5), dtype=dtype, device=device)
            out1 = torch.tensor(0, dtype=dtype, device=device)
            torch.sigmoid(inp, out=out1)
            self.assertEqual(out1.numel(), 15)

        fn()
        opt_fn = torch.compile(fn, backend="eager")
        opt_fn()

    def test_sigmoid_out2(self):
        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.base = torch.nn.Buffer(torch.ones(4, 4))

            def forward(self, x):
                torch.sigmoid(x, out=self.base)
                return x + self.base

        x = torch.randn(4, 4)
        m = MyModule()
        ref = m(x)
        opt_m = torch.compile(m, backend="eager")
        res = opt_m(x)
        self.assertTrue(same(ref, res))

    def test_out_root_cell_shape_change(self):
        @torch.compile(backend="eager")
        def fn():
            out = torch.empty(0)

            def run():
                x = torch.zeros(3, 5)
                torch.sigmoid(x, out=out)
                return out.size()

            return run()

        res = fn()
        self.assertEqual((3, 5), res)

    def test_out_nested_cell_shape_change(self):
        @torch.compile(backend="eager")
        def fn():
            def run():
                x = torch.zeros(3, 5)
                out = torch.empty(0)

                def capture():
                    return out  # Force `out` to be a nested cell

                torch.sigmoid(x, out=out)
                return out.size()

            return run()

        res = fn()
        self.assertEqual((3, 5), res)

    def test_out_root_cell_tuple_shape_change(self):
        @torch.compile(backend="eager")
        def fn():
            out1 = torch.empty(0)
            out2 = torch.empty(0, dtype=torch.long)

            def run():
                x = torch.zeros(3, 5)
                torch.sort(x, out=(out1, out2))
                return out1.size(), out2.size()

            return run()

        res = fn()
        self.assertEqual(((3, 5), (3, 5)), res)

    def test_out_nested_cell_tuple_shape_change(self):
        @torch.compile(backend="eager")
        def fn():
            def run():
                x = torch.zeros(3, 5)
                out1 = torch.empty(0)
                out2 = torch.empty(0, dtype=torch.long)

                def capture():
                    # Force `out1` and `out2` to be nested cells
                    return out1, out2

                torch.sort(x, out=(out1, out2))
                return out1.size(), out2.size()

            return run()

        res = fn()
        self.assertEqual(((3, 5), (3, 5)), res)

    def _check_named_out_args_shape_change_before_nested_graph_break(
        self, explicit_overload, dynamic=False, changed_output=None
    ):
        op = torch.ops.aten.topk.values if explicit_overload else torch.ops.aten.topk

        def inspect_shapes(*tensors):
            shapes = tuple(tensor.shape for tensor in tensors)
            torch._dynamo.graph_break()
            return shapes

        def fn(x):
            values_shape = (3, 2) if changed_output == "indices" else (0,)
            indices_shape = (3, 2) if changed_output == "values" else (0,)
            values = torch.empty(values_shape)
            indices = torch.empty(indices_shape, dtype=torch.int64)
            op(x, 2, values=values, indices=indices)
            return inspect_shapes(values, indices)

        result = torch.compile(fn, backend="eager", dynamic=dynamic)(torch.randn(3, 4))
        self.assertEqual(result, ((3, 2), (3, 2)))

    def test_named_out_args_shape_change_before_nested_graph_break(self):
        self._check_named_out_args_shape_change_before_nested_graph_break(False)

    @parametrize("explicit_overload", [False, True])
    @parametrize("dynamic", [False, True])
    @parametrize("changed_output", ["values", "indices"])
    def test_named_out_args_shape_change_variants(
        self, explicit_overload, dynamic, changed_output
    ):
        self._check_named_out_args_shape_change_before_nested_graph_break(
            explicit_overload, dynamic, changed_output
        )

    @parametrize("explicit_overload", [False, True])
    def test_untagged_out_shape_change(self, explicit_overload):
        namespace = "test_dynamo_untagged_out"
        with torch.library._scoped_library(namespace, "FRAGMENT") as lib:
            lib.define("fill_out(Tensor x, *, Tensor(a!) out) -> ()")

            def fill_impl(x, *, out):
                out.resize_(x.shape)
                out.copy_(x * 2)

            def fill_fake(x, *, out):
                out.resize_(x.shape)

            lib.impl("fill_out", fill_impl, "CompositeExplicitAutograd")
            torch.library.register_fake(f"{namespace}::fill_out", fill_fake, lib=lib)
            packet = getattr(torch.ops, namespace).fill_out
            op = packet.default if explicit_overload else packet
            self.assertNotIn(torch.Tag.out, packet.default.tags)

            def fn(x, out):
                op(x, out=out)
                return out + 1

            counter = CompileCounter()
            compiled = torch.compile(fn, backend=counter)
            frame_count = 0
            for n in (3, 5, 7, 4, 9):
                x = torch.arange(n)
                expected_out = torch.empty(0)
                expected = fn(x, expected_out)
                out = torch.empty(0)
                self.assertEqual(compiled(x, out), expected)
                self.assertEqual(out, expected_out)
                if n == 5:
                    frame_count = counter.frame_count
            self.assertEqual(counter.frame_count, frame_count)

            torch._dynamo.reset()
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported,
                "Shape mismatch when calling .* with `out=`",
            ):
                torch.compile(fn, backend="eager", fullgraph=True)(
                    torch.arange(3), torch.empty(0)
                )

    def test_packet_overload_mutating_kwarg_resolution(self):
        namespace = "test_dynamo_mutating_kwarg_resolution"
        with torch.library._scoped_library(namespace, "FRAGMENT") as lib:
            torch.library.define(
                f"{namespace}::foo.write",
                "(Tensor x, *, Tensor(a!) dst) -> Tensor(a!)",
                lib=lib,
            )
            torch.library.define(
                f"{namespace}::foo.read",
                "(int n, *, Tensor dst) -> Tensor",
                lib=lib,
            )
            torch.library.impl(
                f"{namespace}::foo.read",
                "CompositeImplicitAutograd",
                lambda n, *, dst: dst + n,
                lib=lib,
            )
            packet = getattr(torch.ops, namespace).foo

            def fn(dst):
                return packet(1, dst=dst)

            dst = torch.arange(12).reshape(3, 4)[:, ::2]
            self.assertFalse(dst.is_contiguous())
            expected = fn(dst)
            actual = torch.compile(fn, backend="eager", fullgraph=True)(dst)
            self.assertEqual(actual, expected)

    def test_non_out_mutating_kwarg_non_contiguous(self):
        namespace = "test_dynamo_non_out_mutating_kwarg"
        with torch.library._scoped_library(namespace, "FRAGMENT") as lib:
            torch.library.define(
                f"{namespace}::fill_",
                "(Tensor x, *, Tensor(a!) buf) -> ()",
                lib=lib,
            )

            def fill_impl(x, *, buf):
                buf.add_(x.sum())

            torch.library.impl(
                f"{namespace}::fill_",
                "CompositeExplicitAutograd",
                fill_impl,
                lib=lib,
            )
            torch.library.register_fake(
                f"{namespace}::fill_", lambda x, *, buf: None, lib=lib
            )
            op = getattr(torch.ops, namespace).fill_

            def fn(x, buf):
                op(x, buf=buf)
                return buf + 1

            buf = torch.zeros(4, 4)[:, ::2]
            result = torch.compile(fn, backend="eager", fullgraph=True)(
                torch.ones(3), buf
            )
            self.assertEqual(buf, torch.full_like(buf, 3))
            self.assertEqual(result, torch.full_like(buf, 4))

    def test_out_none(self):
        # https://github.com/pytorch/pytorch/issues/92814
        def fn(input):
            return torch.nn.functional.normalize(input, dim=0, out=None)

        x = torch.rand([1])
        self.assertEqual(fn(x), torch.compile(fn, backend="eager")(x))

    def test_randint_out_dynamic(self):
        def randint_fn(high, size, out):
            return torch.randint(high, size, out=out)

        opt_model = torch.compile(randint_fn, backend="eager")

        out1 = torch.empty(10, dtype=torch.int32)
        opt_model(17, (10,), out1)

        out2 = torch.empty(12, dtype=torch.int32)
        opt_model(17, (12,), out2)

    def test_kwargs_out_list_variable(self):
        class Repro(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, param):
                z = torch.frexp(**param)
                return z

        model = Repro()
        params = {"input": torch.tensor([[0.0, 1, 2, 4]])}
        params["out"] = [
            torch.empty(0, dtype=torch.float32),  # mantissa
            torch.empty(0, dtype=torch.int32),  # exponent
        ]

        model = torch.compile(model, backend="eager")
        mantissa, exponent = model(params)
        ref_mantissa = torch.tensor([[0.0000, 0.5000, 0.5000, 0.5000]])
        ref_exponent = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
        self.assertEqual(ref_mantissa, mantissa)
        self.assertEqual(ref_exponent, exponent)

    def test_add_sub_alpha_out(self):
        test_cases = (
            (torch.randn(2, 3, 4), 1, 2, torch.zeros(2, 3, 4)),
            (2, 1.1, 0.4, torch.tensor(0.0)),
        )
        for op in [torch.add, torch.sub]:
            for inp, other, alpha, out in test_cases:
                compiled_fn = torch.compile(op, dynamic=True, backend="eager")
                eager_out = out.clone()
                compiled_out = out.clone()
                op(inp, other, alpha=alpha, out=eager_out)
                compiled_fn(inp, other, alpha=alpha, out=compiled_out)
                self.assertTrue(same(eager_out, compiled_out))

    def test_addr_alpha_beta_out(self):
        inp = torch.randn(2, 3)
        vec1 = torch.randn(2)
        vec2 = torch.randn(3)
        alpha = 2
        beta = 5

        out = torch.zeros(2, 3)
        compile_out = torch.zeros(2, 3)

        torch.addr(inp, vec1, vec2, alpha=alpha, beta=beta, out=out)
        compiled_fn = torch.compile(torch.addr, dynamic=True, backend="eager")
        compiled_fn(inp, vec1, vec2, alpha=alpha, beta=beta, out=compile_out)
        self.assertTrue(same(out, compile_out))

    def test_ones_out_dynamic(self):
        def ones_fn(size, out):
            return torch.ones(size, out=out)

        opt_model = torch.compile(ones_fn, backend="eager")

        out1 = torch.empty(2, 3)
        opt_model((2, 3), out1)

        out2 = torch.empty(3, 4)
        opt_model((3, 4), out2)

    def test_zeros_out_dynamic(self):
        def zeros_fn(size, out):
            return torch.zeros(size, out=out)

        opt_model = torch.compile(zeros_fn, backend="eager")

        out1 = torch.empty(2, 3)
        opt_model((2, 3), out1)

        out2 = torch.empty(3, 4)
        opt_model((3, 4), out2)

    def test_empty_out_dynamic(self):
        def empty_fn(size, out):
            return torch.empty(size, out=out)

        opt_model = torch.compile(empty_fn, backend="eager")

        out1 = torch.empty(2, 3)
        opt_model((2, 3), out1)

        out2 = torch.empty(3, 4)
        opt_model((3, 4), out2)

    def test_nanmean_out(self):
        def f(x, out):
            torch.nanmean(x, out=out)

        x = torch.randn(4)
        out_ref = torch.tensor(0.0)
        out_res = torch.tensor(0.0)

        f(x, out_ref)
        torch.compile(f, backend="eager", fullgraph=True)(x, out_res)
        self.assertEqual(out_ref, out_res)

    def test_gather_out_dynamic_shapes(self):
        def f(x, index, out):
            torch.gather(x, 1, index, sparse_grad=False, out=out)
            return out

        opt_f = torch.compile(f, backend="eager", fullgraph=True, dynamic=True)
        for width in (2, 3):
            x = torch.randn(1, width)
            index = torch.randint(width, (1, 1))
            out_ref = torch.empty(1, 1)
            out_res = torch.empty(1, 1)

            f(x, index, out_ref)
            res = opt_f(x, index, out_res)
            self.assertEqual(out_ref, out_res)
            self.assertEqual(out_ref, res)

    def test_unbind_copy_out(self):
        def f(eye, out):
            torch.unbind_copy(eye, out=out)

        eye = torch.eye(3)
        out_ref = (torch.zeros(3), torch.zeros(3), torch.zeros(3))
        out_res = (torch.zeros(3), torch.zeros(3), torch.zeros(3))

        f(eye, out_ref)
        torch.compile(f, backend="eager", fullgraph=True)(eye, out_res)
        self.assertEqual(out_ref, out_res)

    def test_empty_out_shape_mismatch_dynamic(self):
        def f(size, out):
            return torch.empty(size, out=out, dtype=torch.float32)

        size = [2, 3]

        # Mismatched out shape should be resized to match requested size
        out_wrong = torch.empty([1])
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            eager_result = f(size, out_wrong.clone())

        cf = torch.compile(f, dynamic=True)  # noqa: UNSPECIFIED_BACKEND
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            compiled_result = cf(size, out_wrong.clone())

        self.assertEqual(compiled_result.shape, eager_result.shape)

        # Compatible out should pass through unchanged
        compiled_ok = cf(size, torch.empty([2, 3]))
        self.assertEqual(compiled_ok.shape, torch.Size([2, 3]))

        # Zero-element out should be resized
        compiled_zero = cf(size, torch.empty([0]))
        self.assertEqual(compiled_zero.shape, torch.Size([2, 3]))


instantiate_parametrized_tests(ReproOutTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
