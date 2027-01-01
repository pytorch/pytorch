# Owner(s): ["module: dynamo"]
import contextlib

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
import torch._dynamo.utils
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class ReproMutationTests(torch._dynamo.test_case.TestCase):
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

    def test_output_aliases_intermediate(self):
        def f(x):
            intermediate = x.mul(2)
            return intermediate.view(-1), intermediate

        opt_f = torch.compile(f, backend="aot_eager")

        for b in [True, False]:
            x = torch.randn(4, requires_grad=b)
            out = f(x)
            out_test = opt_f(x)
            self.assertEqual(out[0], out_test[0])
            self.assertEqual(out[1], out_test[1])
            self.assertEqual(out[0].requires_grad, out_test[0].requires_grad)
            self.assertEqual(out[1].requires_grad, out_test[1].requires_grad)
            # test that the aliasing relationship of outputs is preserved
            out[0].mul_(2)
            out_test[0].mul_(2)
            self.assertEqual(out[0], out_test[0])
            self.assertEqual(out[1], out_test[1])

    @parametrize("alias", ["contiguous", "to_dtype", "to_device", "type", "mul_"])
    @parametrize("call", ["method", "function"])
    def test_inplace_view_on_noop_alias_of_input(self, alias, call):
        # Each alias is x itself, so the in-place view must graph break like x.unsqueeze_(0).
        make_alias = {
            "contiguous": lambda x: x.contiguous(),
            "to_dtype": lambda x: x.to(x.dtype),
            "to_device": lambda x: x.to(x.device),
            "type": lambda x: x.type(x.dtype),
            "mul_": lambda x: x.mul_(1),
        }[alias]

        def fn(x):
            v = make_alias(x)
            if call == "method":
                v.unsqueeze_(0)
            else:
                torch.Tensor.unsqueeze_(v, 0)
            return x

        x = torch.arange(24).reshape(4, 6)
        # fullgraph first: a failed compile caches nothing, so the next call traces again.
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "inplace view"):
            torch.compile(fn, backend="eager", fullgraph=True)(x.clone())
        ref_x, opt_x = x.clone(), x.clone()
        self.assertEqual(torch.compile(fn, backend="eager")(opt_x), fn(ref_x))
        self.assertEqual(opt_x.shape, ref_x.shape)

    def test_inplace_view_on_copy_of_input(self):
        def fn(x):
            v = x.clone()
            v.unsqueeze_(0)
            return v

        x = torch.arange(24).reshape(4, 6)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_inplace_view_on_subclass_alias_of_input(self):
        class Subclass(torch.Tensor):
            pass

        def fn(x):
            v = x.contiguous().as_subclass(Subclass)
            v.unsqueeze_(0)
            return x, v

        ref_x, ref_v = fn(torch.ones(2, 3))
        x, v = torch.compile(fn, backend="eager")(torch.ones(2, 3))
        self.assertEqual(x.shape, ref_x.shape)
        self.assertEqual(v.shape, ref_v.shape)
        self.assertIsInstance(v, Subclass)

    def test_inplace_unsqueeze_input(self):
        def backend(gm, example_inputs):
            tensor_inputs = [x for x in example_inputs if isinstance(x, torch.Tensor)]
            self.assertEqual(tensor_inputs[-1].size(), torch.Size([1, 3, 4]))
            return gm

        @torch.compile(backend=backend)
        def fn(x):
            x.unsqueeze_(0)
            return x + 1

        inputs = [torch.randn(3, 4)]
        self.assertEqual(fn(*inputs).size(), torch.Size([1, 3, 4]))
        self.assertEqual(inputs[0].size(), torch.Size([1, 3, 4]))

    @torch._dynamo.config.patch(log_compilation_metrics=True)
    def test_many_views_with_mutation(self):
        # When symbolic storage offsets were added in #113734, tensors_definitely_do_not_overlap
        # began adding shape guards - a quadratic amount relative to the number of inputs.
        # Test this configuration, and test that a reasonable number of guards are added.
        # Note, when dynamic shapes are turned on, this test fails and we still get quadratic guards.
        def fn(x):
            x[0].relu_()
            return torch.cat(x).sum()

        AMT = 32
        src = torch.rand(16 * (AMT + 1))

        x = [src.as_strided((4, 4), (4, 1), 3 + 16 * i) for i in range(AMT)]

        torch._dynamo.reset()
        torch._dynamo.utils.clear_compilation_metrics()

        torch.compile(fn, backend="aot_eager")(x)

        all_metrics = torch._dynamo.utils.get_compilation_metrics()

        total_guards = sum(metric.guard_count for metric in all_metrics)
        self.assertLess(total_guards, AMT * 8)

        total_shape_env_guards = sum(
            metric.shape_env_guard_count for metric in all_metrics
        )
        self.assertLess(total_shape_env_guards, AMT * 8)

    @parametrize(
        "backend",
        ["eager", "aot_eager", "inductor"],
    )
    @parametrize(
        "func_name",
        ["func1", "func2", "func3"],
    )
    def test_tensor_set_data(self, backend, func_name):
        # https://github.com/pytorch/pytorch/issues/113030
        def func1(x, y):
            x.data = y
            x.add_(1)
            return x

        def func2(x, y):
            x.data = y
            y.data = torch.zeros([0])
            return x

        def func3(x, y):
            z = x
            x.data = y
            y.data = torch.zeros([0])
            return torch.tensor(x is z)

        funcs = {"func1": func1, "func2": func2, "func3": func3}
        func = funcs[func_name]

        if backend != "eager" and func is func1:
            # add_ not working w/ aot_autograd?
            return

        torch._dynamo.reset()
        cnt = torch._dynamo.testing.CompileCounterWithBackend(backend)

        requires_grad = func is not func1
        compiled_fn = torch.compile(func, backend=cnt, fullgraph=not requires_grad)
        for _ in range(5):
            # Inputs
            eager_a = torch.ones([6], requires_grad=requires_grad)
            compiled_a = torch.ones([6], requires_grad=requires_grad)

            eager_b = torch.ones([6], requires_grad=requires_grad)
            compiled_b = torch.ones([6], requires_grad=requires_grad)

            # Eager
            out_eager = func(eager_a, eager_b)
            # Compiled
            out_compiled = compiled_fn(compiled_a, compiled_b)
            self.assertEqual(eager_a, compiled_a)
            self.assertEqual(eager_b, compiled_b)
            self.assertTrue(torch.equal(out_eager, out_compiled))

            # func1 hits a leaf Variable that requires grad is being used in an in-place operation
            if requires_grad:
                bwd_inp_eager = torch.randn([6])
                bwd_inp_compiled = torch.clone(bwd_inp_eager)
                eager_a.backward(bwd_inp_eager)
                compiled_a.backward(bwd_inp_compiled)
                self.assertEqual(eager_a.grad, compiled_a.grad)

        # Prove guarding works - we run the compiled_fn 5 times
        # frame_count should remain stable after the first run.
        self.assertEqual(cnt.frame_count, 2 if func is func3 else 1)
        if requires_grad:
            graph_break_reasons = "\n".join(
                torch._dynamo.utils.counters["graph_break"].keys()
            )
            self.assertIn(
                "setattr() on Tensor.data with different shape", graph_break_reasons
            )

    def test_tensor_set_data_mismatched_dtype(self):
        def func(x, y):
            x.data = y.to(dtype=torch.bfloat16)

        x1 = torch.tensor([], dtype=torch.float32)
        x2 = torch.tensor([], dtype=torch.float32)
        y1 = torch.tensor([1, 2, 3], dtype=torch.float32)
        y2 = torch.tensor([1, 2, 3], dtype=torch.float32)
        func(x1, y1)
        torch.compile(func, backend="eager")(x2, y2)
        self.assertEqual(x1, x2)
        self.assertEqual(x1.data, x2.data)
        self.assertEqual(y1, y2)

    def test_overlapping_inputs_with_dynamic_shapes_error(self):
        @torch.compile(backend="aot_eager")
        def fn(a, b, c, d, e, f):
            a.mul_(2)
            b.mul_(2)
            c.mul_(2)
            d.mul_(2)
            e.mul_(2)
            f.mul_(2)

            base = torch.ones(2, 20)
            a = base[:, 0:2]
            b = base[:, 2:4]
            c = base[:, 4:6]
            d = base[:, 6:8]
            e = base[:, 8:10]
            f = base[:, 10:12]
            f2 = base[:, 10:14]
            fn(a, b, c, d, e, f)
            with self.assertRaisesRegex(
                AssertionError, "is being compiled with dynamic shapes"
            ):
                fn(a, b, c, d, e, f2)

    def test_many_overlapping_inputs_does_not_explode_guards(self):
        from torch._dynamo.backends.common import aot_autograd

        # Before, this was (9702, 0)
        num_shape_guards = None
        num_aot_guards = None
        num_compiles = 0

        def guard_count_backend(gm, *args):
            nonlocal num_shape_guards
            nonlocal num_aot_guards
            nonlocal num_compiles
            num_shape_guards = len(
                torch._guards.TracingContext.try_get().fake_mode.shape_env.guards
            )
            num_aot_guards = len(
                torch._guards.TracingContext.try_get().guards_context.aotautograd_guards
            )
            num_compiles += 1
            return gm

        aot_guard_counter = aot_autograd(fw_compiler=guard_count_backend)

        @torch.compile(backend=aot_guard_counter, dynamic=True)
        def f(*args):
            for a in args:
                a.add_(1)

        x = torch.ones(1000, requires_grad=True)
        args = x.split(10)

        with torch.no_grad():
            f(*args)
        # In this example, there were 4950 guards (roughly (# tensors) ^ 2 // 2),
        # because every pair of aliased inputs needs a guard.
        self.assertTrue(num_aot_guards < 5000)
        # But there are no dynamic shape guards.
        self.assertEqual(num_shape_guards, 0)
        # don't recompile
        with torch.no_grad():
            f(*args)
        self.assertEqual(num_compiles, 1)

    # https://github.com/pytorch/pytorch/issues/104505
    def test_as_strided_on_base_with_mutation_works(self):
        def foo(a):
            f = a.as_strided((2,), (1,), 0)
            f.add_(1.0)
            return a

        a = torch.randn(2, 4)
        a_ref = a.clone()
        out_ref = foo(a_ref)
        f_compiled = torch.compile(foo, backend="aot_eager")
        out = f_compiled(a)
        self.assertEqual(out_ref, out)
        self.assertEqual(a_ref, a)

    # https://github.com/pytorch/pytorch/issues/104505
    def test_as_strided_on_existing_view_banned(self):
        def foo(a):
            e = a.diagonal()
            f = e.as_strided((2,), (1,), 0)
            f.add_(1.0)
            return a

        a = torch.randn(2, 4)
        a_ref = a.clone()
        foo(a_ref)
        f_compiled = torch.compile(foo, backend="aot_eager")
        with self.assertRaisesRegex(
            RuntimeError,
            "encountered a mutation on a view chain of length 2, where view 1 was an as_strided",
        ):
            f_compiled(a)
        # See https://github.com/pytorch/pytorch/issues/161010

    # https://github.com/pytorch/pytorch/issues/185888
    @parametrize("backend", ["eager", "inductor"])
    def test_as_strided_inplace_internal_tensor_metadata(self, backend):
        def fn():
            x = torch.arange(4.0)
            y = x.as_strided_((2, 2), (2, 1))
            observer = torch.max(y)
            return (
                y,
                x.size(),
                x.shape,
                x.dim(),
                y.size(),
                x.stride(),
                y.stride(),
                observer,
            )

        eager = fn()
        compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=True)
        actual = compiled()

        self.assertEqual(actual[0], eager[0])
        self.assertEqual(tuple(actual[1]), tuple(eager[1]))
        self.assertEqual(tuple(actual[2]), tuple(eager[2]))
        self.assertEqual(actual[3], eager[3])
        self.assertEqual(tuple(actual[4]), tuple(eager[4]))
        self.assertEqual(tuple(actual[5]), tuple(eager[5]))
        self.assertEqual(tuple(actual[6]), tuple(eager[6]))
        self.assertEqual(actual[7], eager[7])

    # https://github.com/pytorch/pytorch/issues/185888
    @parametrize("backend", ["eager", "inductor"])
    def test_as_strided_inplace_internal_tensor_symbolic_metadata(self, backend):
        def fn(inp):
            x = torch.arange(16.0)
            n = inp.size(0)
            y = x.as_strided_((n,), (2,))
            return (
                x.size(),
                y.size(),
                x.stride(),
                y.stride(),
                x.is_contiguous(),
                y.is_contiguous(),
            )

        inp = torch.empty(5)
        eager = fn(inp)
        compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=True)
        actual = compiled(inp)

        self.assertEqual(tuple(actual[0]), tuple(eager[0]))
        self.assertEqual(tuple(actual[1]), tuple(eager[1]))
        self.assertEqual(tuple(actual[2]), tuple(eager[2]))
        self.assertEqual(tuple(actual[3]), tuple(eager[3]))
        self.assertEqual(actual[4], eager[4])
        self.assertEqual(actual[5], eager[5])

    def test_vc_bumped_in_inference_graph(self):
        @torch.compile(backend="eager")
        def f(x):
            return x.mul_(2)

        x = torch.randn(4)
        vc_before = x._version
        f(x)
        vc_after = x._version
        self.assertTrue(vc_after > vc_before)

    def test_data_attr_mutation_after_saved_for_bw(self):
        def f(x):
            out = x.sin()
            x.data.mul_(2)
            return out

        x = torch.randn(4, requires_grad=True)
        x_test = x.detach().clone().requires_grad_(True)

        out = f(x)
        out_test = torch.compile(f, backend="aot_eager")(x_test)
        self.assertEqual(out, out_test)

        out.sum().backward()
        out_test.sum().backward()
        self.assertEqual(x.grad, x_test.grad)

    # https://github.com/pytorch/pytorch/issues/132200
    def test_partitioner_cse_respects_mutation_boundaries(self):
        set_available = hasattr(torch.ops, "fsdp") and hasattr(torch.ops.fsdp, "set_")
        if not set_available:
            return

        @torch.compile(backend="aot_eager_decomp_partition")
        def f(x, l):
            # z0 and z1 can be CSEd
            z0 = x.sin()
            z1 = x.sin()
            y = x + 1
            torch.ops.fsdp.copy_.default(x, y)
            # z3 and z3 can be CSEd with each other,
            # but *not* with z0/z1 (they cross a mutation boundary)
            z2 = x.sin()
            z3 = x.sin()
            return z0, z1, z2, z3, l**2

        x = torch.randn(3)
        x_clone = x.clone()
        l = torch.randn(3, requires_grad=True)
        z0, z1, z2, z3, _ = f(x, l)

        # the partitioner runs CSE. We expect that of the 4 sin() ops above:
        # - the first 2 are CSE'd
        # - the last 2 are CSE'd
        # - the set_() op in the middle is a mutation barrier, preventing CSE
        self.assertEqual(z0, (x_clone).sin())
        self.assertEqual(z1, (x_clone).sin())
        self.assertEqual(z2, (x_clone + 1).sin())
        self.assertEqual(z3, (x_clone + 1).sin())

    # https://github.com/pytorch/pytorch/issues/132197
    def test_fsdp_set_input_mutation_applied_when_input_gets_no_gradients(self):
        set_available = hasattr(torch.ops, "fsdp") and hasattr(torch.ops.fsdp, "set_")
        if not set_available:
            return

        @torch.compile(backend="aot_eager_decomp_partition")
        def f(x, l):
            z = x.sin()  # noqa: F841
            y = x + 1
            # graph input has its storage mutated
            torch.ops.fsdp.copy_.default(x, y)
            z2 = x.sin()
            return z2, l**2

        x = torch.randn(3)
        x_test = x.clone()
        l = torch.randn(3, requires_grad=True)
        result, _ = f(x, l)
        result_test, _ = torch.compile(f, backend="aot_eager_decomp_partition")(
            x_test, l
        )

        self.assertEqual(result, result_test)
        self.assertEqual(x, x_test)

    @parametrize(
        "tensor_kind",
        ["tensor", "parameter", "parameter_subclass", "tensor_subclass"],
    )
    @parametrize("dynamic", [False, True])
    def test_tensor_data_different_shape_graph_breaks(self, tensor_kind, dynamic):
        class ParameterSubclass(torch.nn.Parameter):
            pass

        class TensorSubclass(torch.Tensor):
            @staticmethod
            def __new__(cls, data):
                return torch.Tensor._make_subclass(cls, data, data.requires_grad)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                if tensor_kind == "tensor":
                    self.tensor = torch.randn(3, requires_grad=True)
                elif tensor_kind == "parameter_subclass":
                    self.tensor = ParameterSubclass(torch.randn(3))
                elif tensor_kind == "tensor_subclass":
                    self.tensor = torch.nn.Parameter(TensorSubclass(torch.randn(3)))
                else:
                    self.tensor = torch.nn.Parameter(torch.randn(3))

            def forward(self, x):
                self.tensor.data = x
                return (self.tensor * x).sum()

        x = torch.randn(5)

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "Tensor.data with different shape",
        ):
            torch.compile(
                Model(), backend="aot_eager", dynamic=dynamic, fullgraph=True
            )(x)

        model = Model()
        counter = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
        actual = torch.compile(model, backend=counter, dynamic=dynamic)(x)

        self.assertEqual(actual, (x * x).sum())
        actual.backward()
        self.assertEqual(model.tensor.grad, x)
        self.assertGreater(counter.op_count, 0)

    def test_parameter_data_unproven_same_shape_graph_breaks(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.param = torch.nn.Parameter(torch.randn(3))

            def forward(self, x):
                self.param.data = x
                return self.param.sin()

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "Tensor.data with different shape",
        ):
            torch.compile(Model(), backend="aot_eager", dynamic=True, fullgraph=True)(
                torch.randn(3)
            )

    @torch._dynamo.config.patch(force_parameter_static_shapes=False)
    def test_parameter_data_same_shape_dynamic_fullgraph(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.param = torch.nn.Parameter(torch.randn(3))

            def forward(self):
                self.param.data = self.param.data.clone()
                return self.param.sin().sum()

        model = Model()
        torch._dynamo.mark_dynamic(model.param, 0)
        counter = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
        compiled = torch.compile(model, backend=counter, dynamic=True, fullgraph=True)

        expected = model.param.sin().sum()
        self.assertEqual(compiled(), expected)
        self.assertEqual(counter.frame_count, 1)

        model.param.data = torch.randn(5)
        expected = model.param.sin().sum()
        self.assertEqual(compiled(), expected)
        self.assertEqual(counter.frame_count, 1)
        self.assertGreater(counter.op_count, 0)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_parameter_data_unbacked_shape_graph_breaks(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.param = torch.nn.Parameter(torch.randn(3))

            def forward(self, x, length):
                self.param.data = x[: length.item()]
                return self.param.sum()

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "Tensor.data with different shape",
        ):
            torch.compile(Model(), backend="aot_eager", fullgraph=True)(
                torch.randn(5), torch.tensor(4)
            )

    def test_parameter_data_different_shape_local_no_grad_graph_breaks(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.param = torch.nn.Parameter(torch.randn(3))

            def forward(self, x):
                with torch.no_grad():
                    self.param.data = x
                return (self.param * x).sum()

        x = torch.randn(5)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "Tensor.data with different shape",
        ):
            torch.compile(Model(), backend="aot_eager", fullgraph=True)(x)

        model = Model()
        actual = torch.compile(model, backend="aot_eager")(x)
        self.assertEqual(actual, (x * x).sum())
        actual.backward()
        self.assertEqual(model.param.grad, x)

    # https://github.com/pytorch/pytorch/issues/88813
    def test_return_value_duplication_tensor(self) -> None:
        def fn(val: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return val * 2, val * 2

        x = torch.randn(2, requires_grad=True)

        expect = fn(x)
        self.assertNotEqual(
            expect[0].untyped_storage().data_ptr(),
            expect[1].untyped_storage().data_ptr(),
        )

        actual = torch.compile(fn, backend="aot_eager")(x)
        self.assertNotEqual(
            actual[0].untyped_storage().data_ptr(),
            actual[1].untyped_storage().data_ptr(),
        )

    # https://github.com/pytorch/pytorch/issues/114344
    def test_return_value_duplication_mixed_grad(self) -> None:
        def fn(val: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            with torch.no_grad():
                out0 = val + 1
            out1 = val + 1
            return out0, out1

        x = torch.randn(2, requires_grad=True)

        with torch.enable_grad():
            expect = fn(x)
            actual = torch.compile(fn, backend="aot_eager")(x)

            self.assertEqual(expect[0].requires_grad, actual[0].requires_grad)
            self.assertEqual(expect[1].requires_grad, actual[1].requires_grad)

    # https://github.com/pytorch/pytorch/pull/134726#discussion_r1738774371
    def test_return_value_duplication_scalar(self) -> None:
        def fn(val: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            x, y = val * 2, val * 2
            return x[0], y[0]

        x = torch.randn(2, requires_grad=True)

        expect = fn(x)
        self.assertNotEqual(
            expect[0].untyped_storage().data_ptr(),
            expect[1].untyped_storage().data_ptr(),
        )

        actual = torch.compile(fn, backend="aot_eager")(x)
        self.assertNotEqual(
            actual[0].untyped_storage().data_ptr(),
            actual[1].untyped_storage().data_ptr(),
        )


instantiate_parametrized_tests(ReproMutationTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
