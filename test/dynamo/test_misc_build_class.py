# Owner(s): ["module: dynamo"]
import enum
import types
import unittest

import torch
import torch._dynamo.testing
import torch._inductor.test_case
from torch._dynamo.testing import CompileCounter, expectedFailureDynamic
from torch.testing._internal.common_utils import HardwareClassification


class BuildClassTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @torch._dynamo.config.patch(enable_trace_load_build_class=True)
    def test___build_class__(self):
        @torch.compile(fullgraph=True, backend="eager")
        def fn(t):
            class NonTensor:
                def __init__(self, t):
                    self.t = t

                def compute(self):
                    return self.t.sin()

            obj = NonTensor(t)
            return obj.compute()

        t = torch.randn(2)
        res = fn(t)
        self.assertEqual(res, t.sin())

    @torch._dynamo.config.patch(enable_trace_load_build_class=True)
    def test_build_class_metaclass_property(self):
        def fn(x):
            @enum.unique
            class Color(enum.Enum):
                RED = 1
                GREEN = 2

            return x + 1, [(k, v.value) for k, v in Color.__members__.items()]

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @torch._dynamo.config.patch(enable_trace_load_build_class=True)
    def test_build_class_closure_shared_mutation(self):
        def fn(t, wrap_in_tuple):
            state = ([],) if wrap_in_tuple else []

            class C:
                def first(self):
                    target = state[0] if wrap_in_tuple else state
                    target.append(1)

                def second(self):
                    target = state[0] if wrap_in_tuple else state
                    target.append(2)

            obj = C()
            obj.first()
            obj.second()
            target = state[0] if wrap_in_tuple else state
            return t + len(target), tuple(target)

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        t = torch.tensor(0.0)

        for wrap_in_tuple in (False, True):
            with self.subTest(wrap_in_tuple=wrap_in_tuple):
                expected = (t + 2, (1, 2))
                self.assertEqual(fn(t, wrap_in_tuple), expected)
                self.assertEqual(compiled_fn(t, wrap_in_tuple), expected)

    @torch._dynamo.config.patch(enable_trace_load_build_class=True)
    def test_build_class_closure_rebinding(self):
        def fn(t):
            state = []

            class C:
                def replace(self):
                    nonlocal state
                    state = [1]

            C().replace()
            return t + len(state), tuple(state)

        t = torch.tensor(0.0)
        expected = (t + 1, (1,))
        self.assertEqual(fn(t), expected)
        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)

        # Rebinding the materialized sourceless cell remains unsupported.
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Write to immutable cell"
        ):
            compiled_fn(t)

    @torch._dynamo.config.patch(enable_trace_load_build_class=True)
    def test_return___build_class__(self):
        @torch.compile(fullgraph=True, backend="eager")
        def fn(t):
            class NonTensor:
                def __init__(self, t):
                    self.t = t

                def compute(self):
                    return self.t.sin()

            return NonTensor, t.sin()

        t = torch.randn(2)
        cls, res = fn(t)
        self.assertEqual(res, t.sin())
        self.assertEqual(cls.__name__, "NonTensor")

    @unittest.expectedFailure
    @torch._dynamo.config.patch(enable_trace_load_build_class=True)
    def test_build_class_closure_body_rebinding(self):
        def fn(t):
            state = []

            class C:
                nonlocal state
                state = [1]

                def get(self):
                    return tuple(state)

            return t + 1, C().get(), tuple(state)

        t = torch.tensor(0.0)
        expected = (t + 1, (1,), (1,))
        self.assertEqual(fn(t), expected)

        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Invalid call to __build_class__"
        ):
            compiled_fn(t)

        torch._dynamo.reset()
        compiled_fn = torch.compile(fn, backend="eager", fullgraph=False)
        self.assertEqual(compiled_fn(t), expected)

    @unittest.expectedFailure
    @torch._dynamo.config.patch(enable_trace_load_build_class=True)
    def test_return_obj___build_class__(self):
        @torch.compile(fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
        def fn(t):
            # class is created with an EphemeralSource and
            # UserDefinedClassVariable has no `reconstruct` method
            class NonTensor:
                def __init__(self, t):
                    self.t = t

                def compute(self):
                    return self.t.sin()

            return NonTensor(t)

        t = torch.randn(2)
        obj = fn(t)
        self.assertEqual(obj.compute(), t.sin())

    @torch._dynamo.config.patch(enable_trace_load_build_class=False)
    def test___build_class___disabled(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            class NonTensor:
                def __init__(self, t):
                    self.t = t

                def compute(self):
                    return self.t.sin()

            obj = NonTensor(t)
            return obj.compute()

        t = torch.randn(2)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            fn(t)

    @torch._dynamo.config.patch(enable_trace_load_build_class=True)
    def test_dynamically_created_class_object_escape_unimplemented(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            class DynamicClass:
                def __init__(self, tensor):
                    self.tensor = tensor

                def compute(self):
                    return self.tensor.sin()

            obj = DynamicClass(t)
            # The object escapes the compiled region (implicitly by being returned)
            return obj

        t = torch.randn(2)
        # Should raise Unsupported with the unimplemented error about
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "Reconstruct user defined class without a source",
        ):
            fn(t)

    @expectedFailureDynamic
    @torch._dynamo.config.patch(enable_trace_load_build_class=True)
    def test_build_class_closure_over_nonconstant(self):
        class Outer:
            def __init__(self):
                self.scale = 3

        outer = Outer()

        cnt = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnt, fullgraph=True)
        def fn(t):
            class Wrapper:
                def __init__(self, t):
                    self.t = t

                def compute(self):
                    return self.t.sin() * outer.scale

            obj = Wrapper(t)
            return obj.compute()

        t = torch.randn(2)
        self.assertEqual(fn(t), t.sin() * outer.scale)
        # Same value: the EQUALS_MATCH guard on outer.scale holds, no recompile.
        self.assertEqual(fn(t), t.sin() * outer.scale)
        self.assertEqual(cnt.frame_count, 1)
        # Mutating the closed-over non-constant trips the guard -> recompile with
        # the new value (proves scale is guarded, not baked in as a constant).
        outer.scale = 5
        self.assertEqual(fn(t), t.sin() * outer.scale)
        self.assertEqual(cnt.frame_count, 2)

    @expectedFailureDynamic
    @torch._dynamo.config.patch(enable_trace_load_build_class=True)
    def test_build_class_closure_over_nonconstant_method(self):
        class Outer:
            def __init__(self):
                self.scale = 2

            def get_scale(self):
                return self.scale

        outer = Outer()

        cnt = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnt, fullgraph=True)
        def fn(t):
            class Wrapper:
                def keys(self):
                    return outer.get_scale()

            return Wrapper().keys() + t.sum()

        t = torch.randn(2)
        self.assertEqual(fn(t), outer.get_scale() + t.sum())
        self.assertEqual(fn(t), outer.get_scale() + t.sum())
        self.assertEqual(cnt.frame_count, 1)
        # Mutating the closed-over value re-guards and recompiles.
        outer.scale = 7
        self.assertEqual(fn(t), outer.get_scale() + t.sum())
        self.assertEqual(cnt.frame_count, 2)

    def test_type_prepare(self):
        def fn(x):
            ns = type.__prepare__("C", ())
            ns["a"] = 1
            meta, ns2, kwds = types.prepare_class("D", (int,), {"metaclass": type})
            return x + 1, ns, meta, ns2, kwds, int.__prepare__("E", (), k=1)

        x = torch.tensor(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @torch._dynamo.config.patch(enable_trace_load_build_class=True)
    def test_type_three_args(self):
        def fn(x):
            C = type("C", (), {"a": 1})
            D = type("D", (C,), {"b": 2})
            E = types.new_class("E", (D,))
            try:
                type("F", (1,), {})
            except TypeError as e:
                err = str(e)
            out = (C.__name__, C.__module__, D.__mro__[1] is C, issubclass(E, C), err)
            return x + D.a + D().b, out

        x = torch.tensor(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_compiled_class_graph_break(self):
        counter = CompileCounter()

        @torch.compile(backend=counter, fullgraph=False)
        def f(x):
            x += 1

            class C:
                pass

            return x.sin()

        x = torch.randn(3)
        f(x)
        self.assertEqual(counter.frame_count, 2)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
