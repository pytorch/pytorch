# Owner(s): ["module: dynamo"]
import torch
import torch._dynamo
import torch._dynamo.config
import torch._dynamo.test_case
import torch._dynamo.testing
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class RecompileHintWorkaroundTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._exit_stack.enter_context(
            torch._dynamo.config.patch(
                recompile_limit=8, fail_on_recompile_limit_hit=True
            )
        )

    def _check_compilations(self, fn, x, values, expected_frames, hint=None, **kwargs):
        # Config changes do not invalidate cached graphs from the previous phase.
        torch._dynamo.reset()
        counter = torch._dynamo.testing.CompileCounter()
        reasons = []
        compiled = torch._dynamo.optimize(
            counter,
            guard_fail_fn=lambda failure: reasons.append(failure.reason),
            **kwargs,
        )(fn)
        for i, value in enumerate(values):
            self.assertEqual(compiled(x, value), fn(x, value))
            if i == 0:
                self.assertEqual(counter.frame_count, 1)
        self.assertEqual(counter.frame_count, expected_frames)
        if hint is None:
            self.assertEqual(reasons, [])
        else:
            self.assertTrue(reasons)
            self.assertIn(hint, reasons[0])

    @torch._dynamo.config.patch(specialize_int=True)
    def test_dynamic_sources_override_int_specialization(self):
        def fn(x, n):
            return x + n

        x = torch.randn(3)
        values = (2, 3, 4)
        self._check_compilations(
            fn, x, values, len(values), hint="dynamic_sources", dynamic=False
        )
        with torch.compiler.config.patch(dynamic_sources="L['n']"):
            self._check_compilations(fn, x, values, 1, dynamic=False)

    @torch._dynamo.config.patch(specialize_int=True)
    def test_dynamic_shapes_intvar_overrides_int_specialization(self):
        from torch.fx.experimental.dynamic_spec import (
            IntVar,
            ShapeVar,
            STATIC,
            TensorSpec,
        )

        def fn(x, n):
            return x + n

        x = torch.randn(4, 3)
        values = (2, 3, 4)
        self._check_compilations(
            fn, x, values, len(values), hint="IntVar/SymInt", dynamic=False
        )
        self._check_compilations(
            fn,
            x,
            values,
            1,
            dynamic_shapes={
                "x": TensorSpec([ShapeVar("batch"), STATIC]),
                "n": IntVar("size"),
            },
        )

    @torch._dynamo.config.patch(specialize_int=True)
    def test_tensor_scalar_avoids_int_specialization(self):
        def fn(x, n):
            return x + n

        x = torch.randn(3)
        values = (2, 3, 4)
        self._check_compilations(
            fn, x, values, len(values), hint="tensor", dynamic=False
        )
        self._check_compilations(fn, x, [torch.tensor(n) for n in values], 1)

    @torch._dynamo.config.patch(specialize_float=False)
    def test_dynamic_true_avoids_float_specialization(self):
        def fn(x, scale):
            return x * scale

        x = torch.randn(3)
        values = (2.0, 3.0, 4.0)
        self._check_compilations(
            fn, x, values, len(values), hint="dynamic=True", dynamic=False
        )
        self._check_compilations(fn, x, values, 1, dynamic=True)

    @torch._dynamo.config.patch(specialize_float=True)
    def test_tensor_spec_avoids_float_specialization(self):
        from torch.fx.experimental.dynamic_spec import TensorSpec

        def fn(x, scale):
            return x * scale

        x = torch.randn(3)
        values = (2.0, 3.0, 4.0)
        self._check_compilations(
            fn, x, values, len(values), hint="TensorSpec([])", dynamic=False
        )
        self._check_compilations(
            fn,
            x,
            [torch.tensor(scale) for scale in values],
            1,
            dynamic_shapes={"scale": TensorSpec([])},
        )

    @torch._dynamo.config.patch(specialize_float=False)
    def test_nonfinite_tensor_scalar_avoids_float_specialization(self):
        from torch.fx.experimental.dynamic_spec import TensorSpec

        def fn(x, scale):
            return x * scale

        x = torch.randn(3)
        values = (float("nan"), float("inf"))
        self._check_compilations(
            fn, x, values, len(values), hint="NaN/Infinity", dynamic=True
        )
        self._check_compilations(
            fn,
            x,
            [torch.tensor(scale) for scale in values],
            1,
            dynamic_shapes={"scale": TensorSpec([])},
        )

    @parametrize("specialize", [False, True])
    @parametrize(
        "remedy",
        [
            "dynamic_true",
            "dynamic_sources",
            "unbacked_sources",
            "IntVar",
            "tensor",
            "TensorSpec",
        ],
    )
    def test_integer_hint_suggestions(self, specialize, remedy):
        from torch.fx.experimental.dynamic_spec import IntVar, TensorSpec

        def fn(x, n):
            return x + n

        x = torch.randn(3)
        values = (2, 3, 4)
        with torch._dynamo.config.patch(specialize_int=specialize):
            self._check_compilations(
                fn, x, values, len(values), hint="Dynamo specialized", dynamic=False
            )
            if remedy == "dynamic_true":
                # dynamic=True cannot override specialize_int=True.
                with torch._dynamo.config.patch(specialize_int=False):
                    self._check_compilations(fn, x, values, 1, dynamic=True)
            elif remedy in ("dynamic_sources", "unbacked_sources"):
                with torch.compiler.config.patch({remedy: "L['n']"}):
                    self._check_compilations(fn, x, values, 1, dynamic=False)
            elif remedy == "IntVar":
                spec = IntVar("size")
                self._check_compilations(fn, x, values, 1, dynamic_shapes={"n": spec})
            else:
                kwargs = (
                    {"dynamic_shapes": {"n": TensorSpec([])}}
                    if remedy == "TensorSpec"
                    else {}
                )
                self._check_compilations(
                    fn, x, [torch.tensor(n) for n in values], 1, **kwargs
                )

    @parametrize("source_list", ["dynamic_sources", "unbacked_sources"])
    @torch._dynamo.config.patch(specialize_int=False)
    def test_static_source_hint_workaround(self, source_list):
        def fn(x, n):
            return x + n

        x = torch.randn(3)
        values = (2, 3, 4)
        with torch.compiler.config.patch(
            {"static_sources": "L['n']", source_list: "L['n']"}
        ):
            self._check_compilations(
                fn, x, values, len(values), hint="entry and use", dynamic=False
            )
            with torch.compiler.config.patch(static_sources=""):
                self._check_compilations(fn, x, values, 1, dynamic=False)

    @parametrize("remedy", ["IntVar", "TensorSpec"])
    def test_explicit_static_spec_hint_workarounds(self, remedy):
        from torch.fx.experimental.dynamic_spec import IntVar, TensorSpec

        def fn(x, n):
            return x + n

        torch._dynamo.reset()
        reasons = []
        compiled = torch._dynamo.optimize(
            "eager",
            dynamic_shapes={"n": 2},
            guard_fail_fn=lambda failure: reasons.append(failure.reason),
        )(fn)
        x = torch.randn(3)
        self.assertEqual(compiled(x, 2), fn(x, 2))
        with self.assertRaisesRegex(
            torch._dynamo.exc.InternalTorchDynamoError, "declared.*as static"
        ):
            compiled(x, 3)
        self.assertIn("raises an error", reasons[0])
        values = (2, 3, 4)
        if remedy == "TensorSpec":
            spec = TensorSpec([])
            values = [torch.tensor(n) for n in values]
        else:
            spec = IntVar("size")
        self._check_compilations(fn, x, values, 1, dynamic_shapes={"n": spec})

    @parametrize("closure", [False, True])
    def test_noninput_integer_hint_workaround(self, closure):
        from torch.fx.experimental.dynamic_spec import IntVar, TensorSpec

        n = 2
        namespace = {"n": n}
        if closure:

            def fn(x):
                return x + n
        else:
            exec("def fn(x): return x + n", namespace)
            fn = namespace["fn"]
        torch._dynamo.reset()
        counter = torch._dynamo.testing.CompileCounter()
        reasons = []
        compiled = torch._dynamo.optimize(
            counter,
            dynamic_shapes={"x": TensorSpec([3])},
            guard_fail_fn=lambda failure: reasons.append(failure.reason),
        )(fn)
        x = torch.randn(3)
        self.assertEqual(compiled(x), x + 2)
        n = namespace["n"] = 3
        self.assertEqual(compiled(x), x + 3)
        self.assertEqual(counter.frame_count, 2)
        self.assertIn("pass the value as an input first", reasons[0])

        def fn_with_integer_input(x, n):
            return x + n

        self._check_compilations(
            fn_with_integer_input,
            x,
            (2, 3, 4),
            1,
            dynamic_shapes={"x": TensorSpec([3]), "n": IntVar("size")},
        )

    @torch._dynamo.config.patch(specialize_int=False)
    def test_module_integer_hint_workarounds(self):
        from torch.fx.experimental.dynamic_spec import ObjectSpec, TensorSpec

        class Module(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.n = 2

            def forward(self, x):
                return x + self.n

        def fn(x, module):
            return module(x)

        def modules(tensor=False):
            module = Module()
            for n in (2, 3, 4):
                module.n = torch.tensor(n) if tensor else n
                yield module

        x = torch.randn(3)
        with torch._dynamo.config.patch(allow_unspec_int_on_nn_module=False):
            self._check_compilations(
                fn,
                x,
                modules(),
                3,
                hint="torch._dynamo.config.allow_unspec_int_on_nn_module=True",
                dynamic=True,
            )
        with torch._dynamo.config.patch(allow_unspec_int_on_nn_module=True):
            with torch._dynamo.config.patch(specialize_int=True):
                self._check_compilations(
                    fn,
                    x,
                    modules(),
                    3,
                    hint="torch._dynamo.config.specialize_int=True",
                    dynamic=True,
                )
            self._check_compilations(fn, x, modules(), 1, dynamic=True)
            self._check_compilations(
                fn, x, modules(), 3, hint="static by default", dynamic=False
            )
            self._check_compilations(
                fn,
                x,
                modules(),
                2,
                hint="Automatic dynamic shapes can promote",
            )
        with torch._dynamo.config.patch(allow_unspec_int_on_nn_module=False):
            self._check_compilations(fn, x, modules(tensor=True), 1)
            self._check_compilations(
                fn,
                x,
                modules(tensor=True),
                1,
                dynamic_shapes={"module": ObjectSpec({"n": TensorSpec([])})},
            )

    @torch._dynamo.config.patch(specialize_float=False)
    def test_stable_float_avoids_grad_tracking_specialization(self):
        def fn(x, scale):
            return (x * scale).sum()

        grad_fn = torch.func.grad(fn)
        x = torch.ones(3)
        self._check_compilations(
            grad_fn,
            x,
            (2.0, 3.0, 4.0),
            3,
            hint="torch.func grad tracking",
            dynamic=True,
        )
        self._check_compilations(grad_fn, x, (2.0, 2.0, 2.0), 1, dynamic=True)

    @torch._dynamo.config.patch(specialize_float=False)
    def test_tensor_scalar_avoids_grad_tracking_float_specialization(self):
        from torch.fx.experimental.dynamic_spec import TensorSpec

        def fn(x, scale):
            return (x * scale).sum()

        grad_fn = torch.func.grad(fn)
        x = torch.ones(3)
        values = (2.0, 3.0, 4.0)
        self._check_compilations(
            grad_fn,
            x,
            values,
            len(values),
            hint="torch.func grad tracking",
            dynamic=True,
        )
        tensors = [torch.tensor(scale) for scale in values]
        self._check_compilations(grad_fn, x, tensors, 1, dynamic=True)
        self._check_compilations(
            grad_fn, x, tensors, 1, dynamic_shapes={"scale": TensorSpec([])}
        )

    @torch._dynamo.config.patch(specialize_float=False)
    def test_moving_float_outside_grad_tracking_avoids_specialization(self):
        def fn(x, scale):
            return (x * scale).sum()

        grad_fn = torch.func.grad(fn)

        def grad_with_scale_outside(x, scale):
            return torch.func.grad(lambda t: t.sum())(x) * scale

        x = torch.ones(3)
        values = (2.0, 3.0, 4.0)
        self._check_compilations(
            grad_fn,
            x,
            values,
            len(values),
            hint="torch.func grad tracking",
            dynamic=True,
        )
        for scale in values:
            self.assertEqual(grad_with_scale_outside(x, scale), grad_fn(x, scale))
        self._check_compilations(grad_with_scale_outside, x, values, 1, dynamic=True)

    def test_specialize_float_false_enables_symbolic_values(self):
        def fn(x, scale):
            return x * scale

        x = torch.randn(3)
        values = (2.0, 3.0, 4.0)
        with torch._dynamo.config.patch(specialize_float=True):
            self._check_compilations(
                fn, x, values, len(values), hint="specialize_float", dynamic=True
            )
        with torch._dynamo.config.patch(specialize_float=False):
            self._check_compilations(fn, x, values, 1, dynamic=True)

    @torch._dynamo.config.patch(specialize_float=False)
    def test_cudagraphs_preserve_float_specialization(self):
        from torch.fx.experimental.dynamic_spec import TensorSpec

        def fn(x, scale):
            return x * scale

        x = torch.randn(3)
        values = (2.0, 3.0, 4.0)
        with torch._inductor.config.patch("triton.cudagraphs", True):
            self._check_compilations(
                fn, x, values, len(values), hint="cudagraphs", dynamic=True
            )
            self._check_compilations(
                fn,
                x,
                [torch.tensor(scale) for scale in values],
                1,
                dynamic_shapes={"scale": TensorSpec([])},
            )
        with torch._inductor.config.patch("triton.cudagraphs", False):
            self._check_compilations(fn, x, values, 1, dynamic=True)

    @torch._dynamo.config.patch(specialize_float=False)
    def test_source_lists_do_not_unspecialize_python_floats(self):
        def fn(x, scale):
            return x * scale

        x = torch.randn(3)
        values = (2.0, 3.0, 4.0)
        for source_list in ("dynamic_sources", "unbacked_sources"):
            with self.subTest(source_list=source_list):
                with torch.compiler.config.patch({source_list: "L['scale']"}):
                    self._check_compilations(
                        fn, x, values, len(values), hint="do not apply", dynamic=False
                    )
                    self._check_compilations(fn, x, values, 1, dynamic=True)

    @torch._dynamo.config.patch(specialize_float=False, automatic_dynamic_shapes=False)
    def test_dynamic_shapes_do_not_unspecialize_python_floats(self):
        from torch.fx.experimental.dynamic_spec import IntVar, TensorSpec

        def fn(x, scale):
            return x * scale

        x = torch.randn(3)
        values = (2.0, 3.0, 4.0)
        for spec in (IntVar("scale"), TensorSpec([])):
            with self.subTest(spec_type=type(spec).__name__):
                self._check_compilations(
                    fn,
                    x,
                    values,
                    len(values),
                    hint="static on this path",
                    dynamic_shapes={"scale": spec},
                )
        self._check_compilations(
            fn,
            x,
            [torch.tensor(scale) for scale in values],
            1,
            dynamic_shapes={"scale": TensorSpec([])},
        )

    @parametrize("specialize", [False, True])
    def test_derived_symint_spec_avoids_int_specialization(self, specialize):
        from torch.fx.experimental.dynamic_spec import IntVar, SeqSpec

        def fn(x, n):
            return x + n[0] + n[1] * 0

        x = torch.randn(3)
        values = ((4, 3), (5, 4), (6, 5))
        with torch._dynamo.config.patch(specialize_int=specialize):
            self._check_compilations(
                fn, x, values, len(values), hint="Dynamo specialized", dynamic=False
            )
            base = IntVar("base")
            self._check_compilations(
                fn, x, values, 1, dynamic_shapes={"n": SeqSpec([base + 1, base])}
            )

    @torch._dynamo.config.patch(specialize_int=True)
    def test_torch_size_hint_workarounds(self):
        def fn(x, size):
            return x + size[0]

        x = torch.randn(3)
        values = [torch.Size([n, 3]) for n in (2, 3, 4)]
        self._check_compilations(fn, x, values, len(values), hint="whole-Size guard")
        with torch._dynamo.config.patch(specialize_int=False):
            self._check_compilations(
                fn, x, values, len(values), hint="static by default", dynamic=False
            )
            self._check_compilations(fn, x, values, 1, dynamic=True)
            lengths = [torch.Size([n] * n) for n in (2, 3, 4)]
            self._check_compilations(
                fn, x, lengths, len(lengths), hint="positional layout", dynamic=True
            )


instantiate_parametrized_tests(RecompileHintWorkaroundTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
