# Owner(s): ["module: dynamo"]
import dataclasses
import functools
import types
from unittest.mock import patch

import torch
import torch._dynamo.testing
import torch._inductor.test_case
from torch._dynamo.testing import same
from torch.testing._internal.common_utils import HardwareClassification


@torch.fx.wrap
def set_tensor_test_attr(value, attr_value):
    setattr(value, "_dynamo_test_attr", attr_value)  # noqa: B010


class UserDefineSetAttr:
    setup = False

    def __setattr__(self, key, value):
        assert torch.compiler.is_dynamo_compiling() or UserDefineSetAttr.setup  # noqa: S101
        super().__setattr__(f"pfx_{key}", value)

    def __getattr__(self, key, c=1):
        assert torch.compiler.is_dynamo_compiling() or UserDefineSetAttr.setup  # noqa: S101
        # c is added to force a guard on __defaults__ and checks the source for __getattr__
        if c:
            return self.__dict__[f"pfx_{key}"]
        else:
            return None


class SetattrTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_user_defined_setattr1(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(obj):
            obj.y = obj.x + 1

        obj = UserDefineSetAttr()
        with patch.object(UserDefineSetAttr, "setup", True):
            obj.x = torch.randn(8)
        fn(obj)
        with patch.object(UserDefineSetAttr, "setup", True):
            self.assertEqual(obj.y, obj.x + 1)
        self.assertEqual(obj.__dict__.keys(), {"pfx_x", "pfx_y"})

    def test_user_defined_setattr2(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            obj = UserDefineSetAttr()
            obj.x = x
            obj.y = obj.x + 1
            return obj

        x = torch.randn(8)
        obj = fn(x)
        with patch.object(UserDefineSetAttr, "setup", True):
            self.assertIs(obj.x, x)
            self.assertEqual(obj.y, x + 1)
        self.assertEqual(obj.__dict__.keys(), {"pfx_x", "pfx_y"})

    def test_tensor_setattr_getset_descriptor(self):
        # Tensor attribute `real` has special getter/setter for complex dtype.
        def f(x):
            x.real = 10
            return x + 1

        opt_f = torch.compile(f, backend="eager", fullgraph=False)
        x = torch.ones(5, dtype=torch.cfloat)

        res = opt_f(x)
        ref = f(x)
        self.assertEqual(res, ref)

    def test_newly_constructed_tensor_attr_mutation(self):
        def f(x):
            y = x + 10
            y.grad = x
            y.foo = 42
            return y

        opt_f = torch.compile(f, backend="eager", fullgraph=True)
        x = torch.ones(5)

        res = opt_f(x)
        ref = f(x)
        self.assertEqual(res, ref)
        self.assertEqual(res.grad, ref.grad)
        self.assertEqual(res.foo, ref.foo)

    def test_input_tensor_custom_attr_mutation(self):
        def f(x, flag):
            x.offloading_activation = flag
            return x + 1

        opt_f = torch.compile(f, backend="eager", fullgraph=True)
        x = torch.ones(5)

        res = opt_f(x, True)
        self.assertEqual(res, torch.ones(5) + 1)
        self.assertTrue(x.offloading_activation)

    def test_intermediate_tensor_custom_attr_mutation(self):
        def f(x, flag):
            y = x + 1
            y.offloading_activation = flag
            return y

        opt_f = torch.compile(f, backend="eager", fullgraph=True)
        x = torch.ones(5)

        res = opt_f(x, True)
        self.assertEqual(res, torch.ones(5) + 1)
        self.assertTrue(res.offloading_activation)

    def test_tensor_setattr_on_split_outputs(self):
        def fn(x, attr_input):
            values = torch.split(x, 2)
            attr_values = torch.split(attr_input, 2)
            for value, attr_value in zip(values, attr_values):
                set_tensor_test_attr(value, attr_value)
            return values, attr_values, tuple(value * 2 for value in values)

        x = torch.randn(4)
        attr_input = torch.randn(4)
        values, attr_values, result = torch.compile(
            fn, backend="eager", fullgraph=True
        )(x, attr_input)
        self.assertEqual(result, tuple(value * 2 for value in values))
        for value, attr_value in zip(values, attr_values):
            self.assertIs(value._dynamo_test_attr, attr_value)

    def test_tensor_setattr_on_repeated_tensor_object_graph_breaks(self):
        def fn(x, attr_value):
            values = torch.broadcast_tensors(x, x)
            set_tensor_test_attr(values[0], attr_value)
            return hasattr(values[1], "_dynamo_test_attr")

        self.assertTrue(fn(torch.randn(4), torch.randn(4)))

        x = torch.randn(4)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "setattr\\(\\) on unsupported type"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(x, torch.randn(4))
        self.assertFalse(hasattr(x, "_dynamo_test_attr"))

    def test_tensor_setattr_on_input_tensor_object_output_graph_breaks(self):
        # Misclassifying the input object as new would hide its existing grad.
        def read_existing_grad_through_output(x):
            return torch.broadcast_tensors(x)[0].grad

        def fn(x, attr_value):
            value = torch.broadcast_tensors(x)[0]
            set_tensor_test_attr(value, attr_value)
            return value

        x = torch.randn(4, requires_grad=True)
        x.grad = torch.randn(4)
        self.assertIs(
            torch.compile(
                read_existing_grad_through_output, backend="eager", fullgraph=True
            )(x),
            x.grad,
        )
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "setattr\\(\\) on unsupported type"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(x, torch.randn(4))
        self.assertFalse(hasattr(x, "_dynamo_test_attr"))

    def test_tensor_setattr_on_nested_repeated_tensor_object_graph_breaks(self):
        @torch.compiler.allow_in_graph
        def nested_repeated_output(x):
            value = x + 1
            return value, (value,)

        def fn(x, attr_value):
            values = nested_repeated_output(x)
            set_tensor_test_attr(values[0], attr_value)
            return hasattr(values[1][0], "_dynamo_test_attr")

        self.assertTrue(fn(torch.randn(4), torch.randn(4)))
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "setattr\\(\\) on unsupported type"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(
                torch.randn(4), torch.randn(4)
            )

    def test_setattr_readonly_function_closure(self):
        def make_f():
            a = 12

            def f():
                return a

            return f

        def try_readonly(f):
            results = []
            try:
                f.__closure__ = f.__closure__
            except AttributeError:
                results.append("set")
            try:
                del f.__closure__
            except AttributeError:
                results.append("del")
            try:
                f.__globals__ = {}
            except AttributeError:
                results.append("globals")
            try:
                f.__builtins__ = {}
            except AttributeError:
                results.append("builtins")
            return results

        def nested(x):
            return x + 1, try_readonly(make_f())

        def sourced(x, f):
            return x + 1, try_readonly(f)

        x = torch.ones(1)
        for fn, args in ((nested, (x,)), (sourced, (x, make_f()))):
            ref = fn(*args)
            res = torch.compile(fn, backend="eager", fullgraph=True)(*args)
            self.assertEqual(ref, res)
            self.assertEqual(res[1], ["set", "del", "globals", "builtins"])

    def test_setattr_writable_function_attributes(self):
        def make_g():
            def g():
                pass

            return g

        def fn(x, g):
            g.foo = 1
            g.__annotations__ = {"x": int}
            return x + g.foo

        x = torch.ones(1)
        g_ref, g_res = make_g(), make_g()
        ref = fn(x, g_ref)
        res = torch.compile(fn, backend="eager", fullgraph=True)(x, g_res)
        self.assertEqual(ref, res)
        self.assertEqual(g_res.foo, 1)
        self.assertEqual(g_res.__annotations__, {"x": int})

    def test_setattr_readonly_names_on_lru_cache_wrapper(self):
        @functools.lru_cache
        def g():
            return 1

        def fn(x):
            try:
                g.__closure__ = None
                ok = True
            except AttributeError:
                ok = False
            return x + 1, ok

        # The lru_cache wrapper is not a FunctionType, so eager allows the write.
        # Replaying it onto the wrapper's __dict__ is tracked in #202350.
        x = torch.ones(1)
        ref = fn(x)
        res = torch.compile(fn, backend="eager")(x)
        self.assertEqual(ref, res)
        self.assertTrue(res[1])

    def test_setattr_mutation1(self):
        class MyObj:
            def __init__(self, a, b):
                self.a = a
                self.b = b

        def fn(obj):
            obj.c = obj.a * obj.b + 1
            obj.b = obj.a * obj.c + 2
            obj.a = obj.b * obj.c + 3
            obj.c = obj.a * obj.b + 4
            obj.b = obj.a * obj.c + 5
            obj.a = obj.b * obj.c + 6
            return obj

        x1 = torch.randn(10)
        x2 = torch.randn(10)
        obj1 = MyObj(x1, x2)
        obj2 = MyObj(x1, x2)
        fn(obj2)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        self.assertIs(opt_fn(obj1), obj1)
        self.assertTrue(same(obj1.a, obj2.a))
        self.assertTrue(same(obj1.b, obj2.b))
        self.assertTrue(same(obj1.c, obj2.c))
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 12)

    def test_setattr_mutation2(self):
        class MyObj:
            def __init__(self, x):
                self.a = x + 1
                self.b = x + 2

        def fn(x):
            x = x / 3.0
            obj = MyObj(x)
            obj.c = obj.a * obj.b + 1
            obj.b = obj.a * obj.c + 2
            obj.a = obj.b * obj.c + 3
            return obj

        x1 = torch.randn(10)
        obj2 = fn(x1)

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        obj1 = opt_fn(x1)
        self.assertTrue(same(obj1.a, obj2.a))
        self.assertTrue(same(obj1.b, obj2.b))
        self.assertTrue(same(obj1.c, obj2.c))
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 9)

    def test_setattr_mutation3(self):
        # TODO(jansel): dead code eliminate the object creation
        class MyObj:
            def __init__(self, x):
                super().__init__()
                self.a = x + 1
                self.b = x + 2

        def fn(x):
            x = x / 3.0
            obj = MyObj(x)
            obj.c = obj.a * obj.b + 1
            obj.b = obj.a * obj.c + 2
            obj.a = obj.b * obj.c + 3
            return obj.a, obj.b, obj.c

        x1 = torch.randn(10)
        obj2 = fn(x1)

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        obj1 = opt_fn(x1)
        self.assertTrue(same(obj1, obj2))
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 9)

    def test_object_setattr(self):
        @dataclasses.dataclass
        class A:
            x: torch.Tensor

        def fn1(x) -> None:
            a = A(x)
            object.__setattr__(a, "x", x + 2)
            return a

        x1 = torch.randn(10)
        obj11 = fn1(x1.clone())

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn1 = torch.compile(fn1, backend=cnts, fullgraph=True)
        obj12 = opt_fn1(x1.clone())
        self.assertTrue(same(obj11.x, x1 + 2))
        self.assertTrue(same(obj12.x, x1 + 2))
        self.assertTrue(same(obj11.x, obj12.x))
        self.assertEqual(cnts.frame_count, 1)

        @dataclasses.dataclass(frozen=True)
        class B:
            x: torch.Tensor

        def fn2(x) -> None:
            b = B(x)
            return b

        x2 = torch.randn(10)
        obj21 = fn2(x2.clone())

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn2 = torch.compile(fn2, backend=cnts, fullgraph=True)
        obj22 = opt_fn2(x2.clone())
        self.assertTrue(same(obj21.x, x2))
        self.assertTrue(same(obj22.x, x2))
        self.assertTrue(same(obj21.x, obj22.x))
        self.assertEqual(cnts.frame_count, 0)

        @dataclasses.dataclass(frozen=True)
        class C:
            x: torch.Tensor

        def fn3(x) -> None:
            c = C(x)
            object.__setattr__(c, "x", x + 2)
            return c

        x3 = torch.randn(10)
        obj31 = fn3(x3.clone())

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn3 = torch.compile(fn3, backend=cnts, fullgraph=True)
        obj32 = opt_fn3(x3.clone())
        self.assertTrue(same(obj31.x, x3 + 2))
        self.assertTrue(same(obj32.x, x3 + 2))
        self.assertTrue(same(obj31.x, obj32.x))
        self.assertEqual(cnts.frame_count, 1)

        @dataclasses.dataclass(frozen=True)
        class D:
            x: torch.Tensor

            def __post_init__(self):
                object.__setattr__(self, "y", self.x + 2)

        def fn4(x) -> None:
            d = D(x)
            return d

        x4 = torch.randn(10)
        obj41 = fn4(x4.clone())

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn4 = torch.compile(fn4, backend=cnts, fullgraph=True)
        obj42 = opt_fn4(x4.clone())
        self.assertTrue(same(obj41.x, x4))
        self.assertTrue(same(obj42.x, x4))
        self.assertTrue(same(obj41.x, obj42.x))
        self.assertTrue(same(obj41.y, x4 + 2))
        self.assertTrue(same(obj42.y, x4 + 2))
        self.assertTrue(same(obj41.y, obj42.y))
        self.assertEqual(cnts.frame_count, 1)

    def test_thread_local_setattr(self):
        from threading import local

        loc = local()

        @torch.compile(fullgraph=True, backend="eager")
        def fn(x, l):
            l.x = x
            return x + 1

        x = torch.ones(2, 2)
        fn(x, loc)

        self.assertTrue(loc.x is x)

    def test_setattr_wrong_args_raises(self):
        # setattr() with wrong arg count should raise TypeError during tracing,
        # not silently graph-break (a graph break would just defer the same
        # failure to eager execution).
        @torch.compile(backend="eager")
        def fn(x):
            setattr(x, "foo")
            return x

        with self.assertRaises(TypeError):
            fn(torch.randn(4))

    def test_instance_dunder_dict(self):
        # An instance's writable __dict__ under compile.
        class Foo:
            def __init__(self):
                self.a = 1
                self.b = 2

        def fn(x):
            obj = Foo()
            return x + 1, dict(obj.__dict__)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))

    def test_dict_getitem_after_attr_write(self):
        class Foo:
            def __init__(self, x):
                self.x = x

        def fn(x):
            obj = Foo(x)
            obj.y = 5
            return obj.__dict__["y"]

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))

    def test_dict_len_and_keys_after_attr_write(self):
        class Foo:
            def __init__(self, x):
                self.x = x

        def fn(x):
            obj = Foo(x)
            obj.y = 5
            return len(obj.__dict__), sorted(obj.__dict__)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))

    def test_dict_contains_after_attr_write(self):
        class Foo:
            def __init__(self, x):
                self.x = x

        def fn(x):
            obj = Foo(x)
            obj.y = 5
            return "y" in obj.__dict__, "x" in obj.__dict__

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))

    def test_attr_read_after_dict_write(self):
        class Foo:
            def __init__(self, x):
                self.x = x

        def fn(x):
            obj = Foo(x)
            obj.__dict__["y"] = 5
            return obj.y

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))

    def test_simple_namespace_repr_after_write(self):
        # SimpleNamespace is backed by its __dict__, so repr() reads it too.
        def fn(x):
            ns = types.SimpleNamespace()
            ns.a = 1
            return repr(ns), sorted(ns.__dict__)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))

    def test_dict_view_on_graph_input_object(self):
        # Same view, on an object that enters as an input rather than being built
        # in the region. Each call gets its own object so the eager run does not
        # pre-populate the one the compiled run sees.
        class Foo:
            def __init__(self, x):
                self.x = x

        def fn(x, obj):
            obj.y = 5
            return sorted(obj.__dict__)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x, Foo(x)), opt_fn(x, Foo(x)))

    def test_class_object_dunder_dict(self):
        # A class object's __dict__ is a read-only mappingproxy, not an instance
        # dict; both membership (which installs a dict guard) and item read must
        # not route through the instance-dict machinery.
        class Foo:
            x = 5

        def fn(t):
            has_x = "x" in Foo.__dict__
            return t + 1, has_x, Foo.__dict__["x"]

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        t = torch.randn(4)
        self.assertEqual(fn(t), opt_fn(t))

    def test_hasattr_dunder_dict_no_dict_type(self):
        # Types without an instance __dict__ (builtins, __slots__-only classes)
        # must report hasattr(obj, "__dict__") == False under compile, while
        # types that do have one report True.
        class Slots:
            __slots__ = ("a",)

            def __init__(self):
                self.a = 1

        class Plain:
            def __init__(self):
                self.a = 1

        def fn(x):
            return (
                x + 1,
                hasattr(Slots(), "__dict__"),
                hasattr([1, 2], "__dict__"),
                hasattr(5, "__dict__"),
                hasattr(Plain(), "__dict__"),
            )

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
