# Owner(s): ["module: dynamo"]
import functools
import sys
import types
import unittest

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo.exc import Unsupported
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


try:
    from .utils import make_test
except ImportError:
    from utils import make_test


clip01 = functools.partial(torch.clip, min=0.0, max=1.0)


def capture_args(*args, **kwargs):
    return args, kwargs


global_partial_capture_args = functools.partial(capture_args, "asdf")


class FunctionPartialTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @make_test
    def test_functools_partial(a, b):
        return clip01(a + b)

    def test_functools_partial_from_unregistered_module(self):
        module_name = "test_dynamo_unregistered_module"
        self.assertNotIn(module_name, sys.modules)
        module = types.ModuleType(module_name)
        exec(
            """
import functools
import torch

def helper(x, scale):
    return torch.nn.functional.normalize(x, dim=-1) * scale

def fn(x, scale):
    return helper(x, scale)

partial_fn = functools.partial(fn, scale=2)
""",
            module.__dict__,
        )

        x = torch.randn(4, 4)
        compiled_fn = torch.compile(module.partial_fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled_fn(x), module.partial_fn(x))

    def test_functools_partial_nested_flattened(self):
        # functools.partial(partial(f, *a, **k), ...) is flattened into a
        # single partial of f, as in CPython's partial_new.
        def fn(x):
            p = functools.partial(functools.partial(capture_args, "asdf"), bar=True)
            return p.func is capture_args, p.args, p.keywords, p(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(1), fn(1))
        self.assertEqual(
            opt_fn(1),
            (True, ("asdf",), {"bar": True}, (("asdf", 1), {"bar": True})),
        )

    def test_functools_partial_nested_global_flattened(self):
        def fn(x):
            p = functools.partial(global_partial_capture_args, bar=True)
            return p.func is capture_args, p.args, p.keywords, p(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(1), fn(1))
        self.assertTrue(opt_fn(1)[0])
        # Guarding must not create the inner partial's __dict__, which would
        # stop eager from flattening it.
        self.assertIsNone(global_partial_capture_args.__reduce__()[2][3])

    def test_functools_partial_nested_with_attribute_not_flattened(self):
        # A partial with an instance __dict__ is wrapped, not flattened.
        def fn(inner, x):
            p = functools.partial(inner, bar=True)
            return p.func is inner, p.args, p.keywords, p(x.sin())

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.randn(3)
        inner = functools.partial(capture_args, "asdf")
        self.assertEqual(opt_fn(inner, x), fn(inner, x))
        self.assertFalse(opt_fn(inner, x)[0])
        self.assertEqual(cnt.frame_count, 1)

        inner.attr = "spam"
        self.assertEqual(opt_fn(inner, x), fn(inner, x))
        self.assertTrue(opt_fn(inner, x)[0])
        self.assertEqual(cnt.frame_count, 2)

    def test_functools_partial_nested_with_attribute_then_without(self):
        # The flatten decision is guarded both ways: code compiled for an inner
        # partial with an instance dict is not reused for one without.
        def fn(inner, x):
            p = functools.partial(inner, bar=True)
            return p.func is inner, p.args, p.keywords, p(x.sin())

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.randn(3)
        inner = functools.partial(capture_args, "asdf")
        inner.attr = "spam"
        self.assertEqual(opt_fn(inner, x), fn(inner, x))
        self.assertTrue(opt_fn(inner, x)[0])
        self.assertEqual(cnt.frame_count, 1)

        fresh = functools.partial(capture_args, "asdf")
        self.assertEqual(opt_fn(fresh, x), fn(fresh, x))
        self.assertFalse(opt_fn(fresh, x)[0])
        self.assertEqual(cnt.frame_count, 2)

        other = functools.partial(capture_args, "asdf")
        other.attr = "eggs"
        self.assertEqual(opt_fn(other, x), fn(other, x))
        self.assertEqual(cnt.frame_count, 2)

    def test_functools_partial_nested_subclass_flattened(self):
        # CPython also flattens a partial subclass instance without an instance
        # dict; before 3.13 only if the subclass keeps partial's __call__.
        class PartialSubclass(functools.partial):
            pass

        class PartialSubclassWithCall(functools.partial):
            def __call__(self, *args, **kwargs):
                return super().__call__(*args, **kwargs)

        class PartialSubclassWithReduce(functools.partial):
            def __reduce__(self):
                return (PartialSubclassWithReduce, (capture_args,))

        def fn(inner, x):
            p = functools.partial(inner, "b")
            return p.func is capture_args, p.args, x.sin()

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(3)
        for cls in (
            PartialSubclass,
            PartialSubclassWithCall,
            PartialSubclassWithReduce,
        ):
            inner = cls(capture_args, "a")
            self.assertEqual(opt_fn(inner, x), fn(inner, x))
        self.assertTrue(opt_fn(PartialSubclass(capture_args, "a"), x)[0])

    @unittest.skipIf(sys.version_info < (3, 14), "functools.Placeholder is 3.14+")
    def test_functools_partial_nested_placeholder_not_flattened(self):
        # CPython fills the inner partial's Placeholder slots with the outer
        # args. Dynamo does not model Placeholder, so the inner partial is left
        # wrapped instead of being merged into (Placeholder, 1, 2).
        def fn(inner, x):
            p = functools.partial(inner, 2)
            return p.func is inner, p.args, x.sin()

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        inner = functools.partial(capture_args, functools.Placeholder, 1)
        res = opt_fn(inner, torch.randn(3))
        self.assertTrue(res[0])
        self.assertEqual(res[1], (2,))

    def test_functools_partial_nested_merge_order(self):
        # Inner args come before outer args; outer keywords override inner ones.
        def fn(x):
            p = functools.partial(functools.partial(capture_args, "a"), "b")
            q = functools.partial(functools.partial(capture_args, k=1), k=2)
            return p.args, q.keywords, p(x), q(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(1), fn(1))
        self.assertEqual(opt_fn(1)[:2], (("a", "b"), {"k": 2}))

    def test_functools_partial_nested_flattened_returned(self):
        # Reconstructing a flattened partial gives the same object shape as eager.
        def fn(x):
            return functools.partial(
                functools.partial(capture_args, "a", k=1), "b", k=2
            ), x.sin()

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(3)
        ref, _ = fn(x)
        res, _ = opt_fn(x)
        self.assertIs(ref.func, capture_args)
        self.assertIs(res.func, capture_args)
        self.assertEqual(res.args, ref.args)
        self.assertEqual(res.keywords, ref.keywords)
        self.assertEqual(res(1), ref(1))

    def test_functools_partial_nested_instance_reduce_ignored(self):
        # The dict state is read through partial's own __reduce__, so an
        # instance __reduce__ (which itself creates the dict) cannot hide it.
        def fn(inner, x):
            p = functools.partial(inner)
            return p.func is capture_args, p.args, x.sin()

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.randn(3)
        inner = functools.partial(capture_args, "a")
        saved = functools.partial.__reduce__(inner)
        self.assertEqual(opt_fn(inner, x), fn(inner, x))
        self.assertTrue(opt_fn(inner, x)[0])

        inner.__reduce__ = lambda: saved
        self.assertEqual(opt_fn(inner, x), fn(inner, x))
        self.assertFalse(opt_fn(inner, x)[0])
        self.assertEqual(cnt.frame_count, 2)

    @parametrize(
        "case",
        [
            "sourced_vars",
            "sourced_dict",
            "sourced_getattr",
            "sourced_hasattr",
            "created_vars",
            "created_hasattr",
        ],
    )
    def test_functools_partial_nested_vars_not_flattened(self, case):
        created = case.startswith("created")
        access = case.split("_")[1]

        def fn(inner, x):
            # Two ops establish a resumable checkpoint for LOAD_ATTR.
            y = x.sin().cos()
            if created:
                inner = functools.partial(capture_args, "held", mode=1)
            if access == "vars":
                state = vars(inner)
            elif access == "dict":
                state = inner.__dict__
            elif access == "getattr":
                state = getattr(inner, "__dict__")  # noqa: B009
            else:
                state = hasattr(inner, "__dict__")
            outer = functools.partial(inner, "outside", mode=2)
            metadata = outer.func is inner, outer.args, outer.keywords
            return inner, state, outer, metadata, y.cos()

        calls = []

        def backend(gm, inputs):
            index = len(calls)
            calls.append(0)

            def run(*args):
                calls[index] += 1
                return gm.forward(*args)

            return run

        opt_fn = torch.compile(fn, backend=backend)
        inner = None if created else functools.partial(capture_args, "held", mode=1)
        x = torch.randn(3)
        results = []
        expected_call = (("held", "outside", "later"), {"mode": 2, "extra": 3})
        for _ in range(2):
            result = opt_fn(inner, x)
            results.append(result)
            actual_inner, state, outer = result[:3]
            if not created:
                self.assertIs(actual_inner, inner)
            self.assertEqual(result[3], (True, ("outside",), {"mode": 2}))
            self.assertIs(outer.func, actual_inner)
            self.assertEqual(outer.args, ("outside",))
            self.assertEqual(outer("later", extra=3), expected_call)
            native_dict = functools.partial.__reduce__(actual_inner)[2][3]
            self.assertEqual(native_dict, {})
            if access == "hasattr":
                self.assertTrue(state)
            else:
                self.assertIs(state, native_dict)
        # LOAD_ATTR uses step-level fallback, leaving the tail eager.
        self.assertEqual(calls, [2] if access == "dict" else [2, 2])
        first_dict = functools.partial.__reduce__(results[0][0])[2][3]
        second_dict = functools.partial.__reduce__(results[1][0])[2][3]
        first_dict["marker"] = 3
        self.assertEqual(second_dict, {} if created else {"marker": 3})
        if access != "hasattr":
            self.assertEqual(results[0][1], {"marker": 3})

        strict_fn = torch.compile(fn, backend="eager", fullgraph=True)
        msg = "functools.partial instance dictionary"
        with self.assertRaisesRegex(Unsupported, msg):
            strict_fn(inner, x)

    def test_functools_partial_nested_vars_survives_resume(self):
        def fn(inner, x):
            vars(inner)
            y = x.sin()
            torch._dynamo.graph_break()
            outer = functools.partial(inner, "outside", mode=2)
            return outer, outer.func is inner, outer.args, outer.keywords, y.cos()

        calls = []

        def backend(gm, inputs):
            index = len(calls)
            calls.append(0)

            def run(*args):
                calls[index] += 1
                return gm.forward(*args)

            return run

        inner = functools.partial(capture_args, "held", mode=1)
        self.assertIsNone(functools.partial.__reduce__(inner)[2][3])
        opt_fn = torch.compile(fn, backend=backend)
        x = torch.randn(3)
        results = []
        expected_call = (("held", "outside", "later"), {"mode": 2, "extra": 3})
        for _ in range(2):
            result = opt_fn(inner, x)
            results.append(result)
            self.assertEqual(result[1:4], (True, ("outside",), {"mode": 2}))
            self.assertIs(result[0].func, inner)
            self.assertEqual(result[0].args, ("outside",))
            self.assertEqual(result[0]("later", extra=3), expected_call)
            self.assertEqual(functools.partial.__reduce__(inner)[2][3], {})
        self.assertEqual(calls, [2, 2])
        self.assertIs(results[0][0].func, results[1][0].func)

    def test_functools_partial_nested_subclass_func_property_not_flattened(self):
        # CPython merges the native fields, not a subclass's func property.
        # Dynamo models the property, so such a subclass is left wrapped, and
        # the returned partial still calls the stored function.
        def visible(*args, **kwargs):
            return "visible"

        class PartialWithFuncProperty(functools.partial):
            @property
            def func(self):
                return visible

        def fn(inner, x):
            return functools.partial(inner, "b"), x.sin()

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(3)
        inner = PartialWithFuncProperty(capture_args, "a")
        ref, _ = fn(inner, x)
        res, _ = opt_fn(inner, x)
        self.assertEqual(res(1), ref(1))

    @parametrize("field", ("func", "args", "keywords"))
    def test_functools_partial_nested_native_fields(self, field):
        def stored(*args, **kwargs):
            return "stored", args, kwargs

        def changed(*args, **kwargs):
            return "changed", args, kwargs

        def visible(*args, **kwargs):
            return "visible", args, kwargs

        public = {
            "func": visible,
            "args": ("public",),
            "keywords": {"native": "public", "shared": "public"},
        }

        class Partial(functools.partial):
            def __getattribute__(self, name):
                if name in public:
                    return public[name]
                return super().__getattribute__(name)

            def __reduce__(self):
                raise AssertionError("The subclass reducer must not run")

        def fn(inner, x):
            p = functools.partial(inner, "outside", shared="outside")
            projections = inner.func is visible, inner.args, inner.keywords
            assumptions = (
                p.func is stored,
                p.args[0] == "inside",
                p.keywords["native"] == "before",
                "added" in p.keywords,
            )
            # Use the merged values, so they are value-guarded instead of kept
            # as lazy pass-through constants that never recompile.
            return p, projections, assumptions, x.sin() + sum(assumptions)

        graphs, runs, escaped = [], [], []

        def backend(gm, inputs):
            graphs.append(gm)

            def execute(*args):
                runs.append(1)
                return gm.forward(*args)

            return execute

        inner = Partial(stored, "inside", native="before", shared="inside")
        x = torch.ones(3)
        compiled = torch.compile(fn, backend=backend, fullgraph=True)
        stages = 3 if field == "keywords" else 2
        for stage in range(stages):
            if stage == 1:
                func, args, keywords, _ = functools.partial.__reduce__(inner)[2]
                if field == "func":
                    new_state = changed, args, keywords, None
                    functools.partial.__setstate__(inner, new_state)
                elif field == "args":
                    new_state = func, ("changed",), keywords, None
                    functools.partial.__setstate__(inner, new_state)
                else:
                    keywords["native"] = "after"
            elif stage == 2:
                functools.partial.__reduce__(inner)[2][2]["added"] = "new"

            for _ in range(2):
                ref, ref_public, ref_assumptions, _ = fn(inner, x)
                res, res_public, res_assumptions, _ = compiled(inner, x)
                self.assertIs(res.func, ref.func)
                self.assertEqual(res.args, ref.args)
                self.assertEqual(res.keywords, ref.keywords)
                self.assertEqual(res_public, ref_public)
                self.assertEqual(res_assumptions, ref_assumptions)
                if escaped:
                    self.assertIsNot(res, escaped[-1][0])
                escaped.append((res, ref()))
                self.assertIsNone(functools.partial.__reduce__(inner)[2][3])
            self.assertEqual((len(graphs), len(runs)), (stage + 1, 2 * (stage + 1)))

        for partial, result in escaped:
            self.assertEqual(partial(), result)

    def test_functools_partial_traced_setattr_not_flattened(self):
        # setattr creates the instance dict of a partial built while tracing,
        # so like CPython the outer partial must wrap it, not flatten it.
        def fn(x):
            inner = functools.partial(capture_args, "a")
            inner.attr = "spam"
            p = functools.partial(inner, bar=True)
            return (p.func is inner, p.func.attr, p.args, p.keywords), p(x.sin())

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(3)
        ref = fn(x)
        self.assertEqual(ref[0], (True, "spam", (), {"bar": True}))
        self.assertEqual(opt_fn(x), ref)

    def test_classmethod_of_nameless_callable(self):
        # The bound method of classmethod(<callable without __name__>), e.g.
        # a partial, raises AttributeError on .__name__.
        class Callable:
            def __call__(self, *args, **kwargs):
                return args, kwargs

        class A:
            cmeth = classmethod(functools.partial(capture_args, 1))

        def fn(x):
            return x + 1, A.cmeth(2, b=3)

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

        # On a class built in the graph the bound method may be sourceless;
        # __func__ can have no __name__ or one naming a different attribute
        # (str here).
        def fn_nameless(x):
            class B:
                cmeth = classmethod(Callable())

            (cls, *args), kwargs = B.cmeth(2, b=3)
            return x + 1, cls.__name__, args, kwargs

        def fn_misnamed(x):
            class B:
                cmeth = classmethod(str)

            return x + 1, B.cmeth().endswith(".B'>")

        for f in (fn_nameless, fn_misnamed):
            self.assertEqual(torch.compile(f, backend="eager")(x), f(x))

    @make_test
    def test_partials_torch_op_kwarg(x):
        par_mul = functools.partial(torch.mul, other=torch.ones(10, 10))
        return par_mul(x)

    @make_test
    def test_partials_torch_op_arg(x):
        par_mul = functools.partial(torch.mul, torch.ones(10, 10))
        return par_mul(x)

    def test_partialmethod(self):
        def capture(*args, **kwargs):
            return len(args) + 10 * len(kwargs)

        class A:
            def method(self, a, b):
                return a * 10 + b

            positional = functools.partialmethod(method, 1)
            nested = functools.partialmethod(positional, 5)
            over_partial = functools.partialmethod(functools.partial(capture, c=6), 7)

        obj = A()

        def fn(t):
            return (
                t + obj.positional(2),
                A.positional(obj, 3),
                obj.nested(),
                obj.over_partial(),
            )

        t = torch.randn(3)
        self.assertEqual(torch.compile(fn, fullgraph=True, backend="eager")(t), fn(t))

    def test_partial_across_graph_break_uninvoked(self):
        from functools import partial

        def bar(x, **kwargs):
            return x + x

        @torch.compile(backend="eager", dynamic=True)
        def foo(x, i):
            def inner():
                print("this is a graph_break")
                return op(x)

            op = partial(bar, dim=10)
            x = inner()
            op = partial(bar, other=10)
            return inner() + x

        foo(torch.rand(1), 10)


instantiate_parametrized_tests(FunctionPartialTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
