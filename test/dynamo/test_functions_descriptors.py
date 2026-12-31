# Owner(s): ["module: dynamo"]
import types
from unittest.mock import patch

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo.exc import Unsupported
from torch._dynamo.variables.functions import WrappedMethodDescriptorVariable
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class FunctionDescriptorTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_wrapped_method_descriptor_call(self):
        target = str.join

        def fn(x):
            value = x + 1
            wrapped = torch.no_grad()(target)
            other = torch.no_grad()(target)
            nested = torch.no_grad()(wrapped)
            result = wrapped("-", ("a", "b"))
            missing = None
            try:
                wrapped.__missing_attribute__
            except AttributeError as exc:
                missing = exc.args, exc.name, exc.obj is wrapped
            try:
                wrapped(1, ())
            except TypeError:
                return (
                    value,
                    result,
                    nested("-", ("a", "b")),
                    missing,
                    torch.is_grad_enabled(),
                    (
                        wrapped.__wrapped__ is target,
                        wrapped is target,
                        wrapped is other,
                        nested.__wrapped__ is wrapped,
                    ),
                )

        x = torch.ones(1, requires_grad=True)
        with patch.object(
            WrappedMethodDescriptorVariable,
            "call_function",
            autospec=True,
            side_effect=WrappedMethodDescriptorVariable.call_function,
        ) as call_function:
            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(fn(x), opt_fn(x))
            self.assertEqual(fn(x + 1), opt_fn(x + 1))
        call_function.assert_called()

    def test_property_descriptor_on_instance(self):
        class Foo:
            def __init__(self, x):
                self._x = x

            @property
            def x(self):
                return self._x + 1

        @torch.compile(backend="eager", fullgraph=True)
        def fn(obj):
            return obj.x

        self.assertEqual(fn(Foo(torch.tensor(5))), torch.tensor(6))

    def test_property_descriptor_on_class(self):
        class Foo:
            @property
            def x(self):
                return 42

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            return isinstance(Foo.x, property)

        self.assertTrue(fn())

    @torch._dynamo.config.patch(enable_trace_load_build_class=True)
    def test_dynamic_class_attribute_raw_descriptor(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            class C:
                def foo(self):
                    return 1

                foo.__isabstractmethod__ = True
                foo = types.DynamicClassAttribute(foo)

            descriptor = C.__dict__["foo"]
            return descriptor.__isabstractmethod__, x + 1

        is_abstract, out = fn(torch.tensor(1))
        self.assertTrue(is_abstract)
        self.assertEqual(out, torch.tensor(2))

    def test_tuplegetter_on_instance(self):
        from collections import namedtuple

        Point = namedtuple("Point", ["x", "y"])

        @torch.compile(backend="eager", fullgraph=True)
        def fn(p):
            return p.x + p.y

        p = Point(torch.tensor(3), torch.tensor(4))
        self.assertEqual(fn(p), torch.tensor(7))

    def test_tuplegetter_doc_on_class(self):
        from collections import namedtuple

        Point = namedtuple("Point", ["x", "y"])

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            return Point.x.__doc__

        self.assertIn("Alias", fn())

    def test_getset_descriptor_on_instance(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(obj):
            return obj.__class__

        self.assertEqual(fn(42), int)
        self.assertEqual(fn("hello"), str)

    def test_type_getset_descriptor_metaclass_shadow(self):
        class Meta(type):
            @property
            def __dict__(cls):
                return {"shadow": 1}

            @property
            def __mro__(cls):
                return ("shadow",)

        class Foo(metaclass=Meta):
            marker = 7

        @torch.compile(backend="eager", fullgraph=True)
        def normal_lookup(x):
            return x + Foo.__dict__["shadow"] + len(Foo.__mro__)

        @torch.compile(backend="eager", fullgraph=True)
        def direct_descriptor_call(x):
            cls_dict = type.__dict__["__dict__"].__get__(Foo)
            cls_mro = type.__dict__["__mro__"].__get__(Foo)
            return x + cls_dict["marker"] + len(cls_mro)

        x = torch.tensor(1.0)
        self.assertEqual(normal_lookup(x), torch.tensor(3.0))
        self.assertEqual(direct_descriptor_call(x), torch.tensor(10.0))

    def test_member_descriptor_isinstance_on_class(self):
        class A:
            __slots__ = ("x",)

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            return isinstance(A.x, types.MemberDescriptorType)

        self.assertTrue(fn())

    def test_bound_builtin_method_getset(self):
        class D(dict):
            pass

        d = D(a=torch.ones(1))
        s = {1}
        bounds = (d.get, s.add, (1,).count, dict.fromkeys, tuple.__new__)

        def fn(x):
            out = [x + 1, bounds[0].__self__ is d, bounds[1].__self__ is s]
            for b in bounds:
                out += [b.__name__, b.__qualname__, b.__doc__, b.__text_signature__]
            return out

        x = torch.ones(1)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))

    def test_classmethod_descriptor_instance_attribute(self):
        class DictSubclass(dict):
            @classmethod
            def fromkeys(cls, *args, **kwargs):
                raise AssertionError("subclass override must not run")

        class Holder:
            def __init__(self):
                self._orig = dict.__dict__["fromkeys"]

        holder = Holder()

        def fn(x):
            bound = holder._orig.__get__(None, DictSubclass)
            exact = holder._orig.__get__(None, dict)
            inferred = holder._orig.__get__({}, None)
            return (
                exact(("a",), x)["a"] + inferred(("b",), x)["b"],
                bound.__name__,
                bound.__qualname__,
                bound.__self__ is DictSubclass,
            )

        x = torch.ones(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))

        def escape_bound(x):
            bound = holder._orig.__get__(None, dict)
            x = x + 1
            torch._dynamo.graph_break()
            d = bound(["a"], x)
            return d["a"], bound.__name__, bound.__qualname__, bound.__self__

        opt_escape_bound = torch.compile(escape_bound, backend="eager")
        self.assertEqual(opt_escape_bound(x), escape_bound(x))

        calls = []

        class Meta(type):
            @property
            def __name__(cls):
                calls.append(cls)
                return "SideEffect"

        class BadOwner(metaclass=Meta):
            pass

        def invalid_owner(x):
            try:
                holder._orig.__get__(None, BadOwner)
            except TypeError as e:
                return x + 1, type(e).__name__
            raise AssertionError("expected descriptor binding to fail")

        expected = invalid_owner(x)
        opt_invalid_owner = torch.compile(
            invalid_owner, backend="eager", fullgraph=True
        )
        self.assertEqual(opt_invalid_owner(x), expected)

        def dynamic_owner(owner):
            try:
                holder._orig.__get__(None, owner)
            except TypeError as e:
                return type(e).__name__
            raise AssertionError("expected descriptor binding to fail")

        opt_dynamic_owner = torch.compile(
            dynamic_owner, backend="eager", fullgraph=True
        )
        self.assertEqual(opt_dynamic_owner(x), dynamic_owner(x))

    def test_classmethod_descriptor_bound_to_subclass(self):
        # Explicit form of super().fromkeys, which graph-breaks on the super()
        # attribute.
        raw = dict.__dict__["fromkeys"]

        class Mid(dict):
            pass

        class D(Mid):
            pass

        def fn(x):
            result = raw.__get__(None, D)((1,), x)
            return result[1] + 1

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize("kind", ("getset", "method"))
    def test_assume_constant_result_tensor_descriptor(self, kind):
        @torch._dynamo.assume_constant_result
        def target():
            if kind == "getset":
                return torch.Tensor.shape.__get__
            return torch.Tensor.numel

        def fn(x):
            return x + 1, target()(x)

        x = torch.ones(2, 3)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(opt_fn(x + 2), fn(x + 2))

    @parametrize(
        "method", (torch.Tensor.dim, torch.Tensor.is_complex, torch.Tensor.sum)
    )
    def test_tensor_method_descriptor_guard(self, method):
        def fn(x, method):
            return x + 1, method(x)

        x = torch.randn(2, 3)
        counter = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        for target in (torch.Tensor.numel, method, torch.Tensor.numel, method):
            self.assertEqual(opt_fn(x, target), fn(x, target))
        self.assertEqual(counter.frame_count, 2)

    @parametrize("attribute", ("dtype", "device"))
    def test_tensor_getter_wrapper_guard(self, attribute):
        def fn(x, getter):
            return x + 1, getter(x)

        descriptors = (torch.Tensor.shape, getattr(torch.Tensor, attribute))
        x = torch.randn(2, 3)
        counter = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        for descriptor in descriptors * 2:
            getter = descriptor.__get__
            self.assertEqual(opt_fn(x, getter), fn(x, getter))
        self.assertEqual(counter.frame_count, 2)

    def test_member_getter_wrapper_guard(self):
        class Holder:
            __slots__ = ("first", "second")

        holder = Holder()
        holder.first, holder.second = 3, 7

        def fn(x, getter):
            return x + getter(holder)

        x = torch.randn(2, 3)
        counter = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        for descriptor in (Holder.first, Holder.second) * 2:
            getter = descriptor.__get__
            self.assertEqual(opt_fn(x, getter), fn(x, getter))
        self.assertEqual(counter.frame_count, 2)

    def test_member_wrapper_operation_guard(self):
        class Holder:
            __slots__ = ("value",)

        def fn(x, wrapper):
            return x + 1, wrapper.__name__

        x = torch.randn(2, 3)
        counter = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        for name in ("__get__", "__delete__") * 2:
            wrapper = getattr(Holder.value, name)
            self.assertEqual(opt_fn(x, wrapper), fn(x, wrapper))
        self.assertEqual(counter.frame_count, 2)

    def test_unbound_method_descriptor_call(self):
        # list.count read off the type inside the frame is a method_descriptor;
        # calling it runs the C method even when the receiver's class overrides
        # the name, and plain receivers dispatch through their own tp_methods.
        class L(list):
            def count(self, value):
                return 99

        obj = L([1, 1])
        list_count = list.count

        def fn(x):
            acc = []
            list.append(acc, x)
            return (
                x + list.count(obj, 1),
                x + list.count([1, 1, 1], 1),
                x + list_count([1, 1, 1], 1),
                list.index([5, 6], 6),
                tuple.count((1, 1), 1),
                acc,
            )

        x = torch.ones(1)
        expected = fn(x)
        self.assertEqual(expected[0], x + 2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), expected)

    def test_method_descriptor_list_count_tensor_equality(self):
        def fn(x):
            try:
                count = list.count([torch.tensor([1, 2])], torch.tensor([1, 2]))
            except RuntimeError as exc:
                return x + 10, type(exc).__name__
            return x + count, type(count).__name__

        x = torch.tensor(1)
        self.assertEqual(fn(x), (x + 10, "RuntimeError"))
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_builtin_type_dict_mappingproxy_identity(self):
        def fn(x):
            first = list.__dict__
            second = list.__dict__
            alias = first
            return (
                x + 1,
                first is second,
                first is alias,
                first == second,
                first["count"] is list.count,
            )

        x = torch.tensor(1)
        expected = (x + 1, False, True, True, True)
        self.assertEqual(fn(x), expected)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), expected)
        self.assertEqual(opt_fn(x), expected)

        def across_graph_break(x):
            proxy = list.__dict__
            x = x + 1
            torch._dynamo.graph_break()
            return x, proxy["count"] is list.count, proxy is list.__dict__

        expected_break = (x + 1, True, False)
        self.assertEqual(across_graph_break(x), expected_break)
        opt_break = torch.compile(across_graph_break, backend="eager")
        self.assertEqual(opt_break(x), expected_break)
        self.assertEqual(opt_break(x), expected_break)

    def test_method_descriptor_preserves_polyfill_trace_rule(self):
        class C:
            def __init__(self, value):
                self.value = value

        descriptor = object.__reduce_ex__

        def fn(obj):
            reduction = descriptor(obj, 4)
            return reduction[2]["value"] + 1

        obj = C(torch.ones(1))
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(obj), fn(obj)
        )

    def test_classmethod_descriptor_mro_sources(self):
        class Direct(dict):
            fromkeys = dict.__dict__["fromkeys"]

        class Inherited(dict):
            pass

        class Meta(type):
            pass

        class WithMeta(metaclass=Meta):
            pass

        def fn(x):
            return (
                x + 1,
                Direct.fromkeys.__name__,
                Inherited.fromkeys.__name__,
                WithMeta.__prepare__.__self__ is Meta,
            )

        x = torch.ones(1)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x),
            (x + 1, "fromkeys", "fromkeys", True),
        )

    @parametrize("descriptor_kind", ("classmethod", "method"))
    def test_descriptor_source_from_type_dict(self, descriptor_kind):
        if descriptor_kind == "classmethod":
            descriptor = dict.__dict__["fromkeys"]
            replacement = int.__dict__["from_bytes"]
        else:
            descriptor = list.count
            replacement = list.index

        class D:
            target = descriptor

        def fn(x):
            return x + 1, D.__dict__["target"].__name__

        x = torch.ones(1)
        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(cnt.frame_count, 1)
        D.target = replacement
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(cnt.frame_count, 2)

    @parametrize(
        "case, error",
        (
            ("keywords", r"dict\.fromkeys\(\) takes no keyword arguments"),
            ("missing", "fromkeys expected at least 1 argument, got 0"),
            ("extra", "fromkeys expected at most 2 arguments, got 3"),
        ),
    )
    def test_classmethod_descriptor_fromkeys_errors(self, case, error):
        bound = dict.fromkeys

        def invalid():
            if case == "keywords":
                return bound([], value=None)
            if case == "missing":
                return bound()
            return bound([], None, None)

        with self.assertRaisesRegex(TypeError, error):
            invalid()

        def caught(x):
            try:
                invalid()
            except TypeError as exc:
                return x + 1, type(exc).__name__
            raise AssertionError("expected fromkeys to raise TypeError")

        x = torch.ones(1)
        self.assertEqual(
            torch.compile(caught, backend="eager", fullgraph=True)(x), caught(x)
        )

    @parametrize("descriptor_kind", ("classmethod", "method"))
    @parametrize("metaclass_hook", ("dict_property", "getattribute"))
    def test_descriptor_source_rejects_metaclass_dict(
        self, descriptor_kind, metaclass_hook
    ):
        descriptor = (
            dict.__dict__["fromkeys"]
            if descriptor_kind == "classmethod"
            else list.count
        )
        calls = []

        class DictPropertyMeta(type):
            @property
            def __dict__(cls):
                calls.append(cls)
                return {"target": descriptor}

        class GetattributeMeta(type):
            def __getattribute__(cls, name):
                if name == "__dict__":
                    calls.append(cls)
                    return {"target": descriptor}
                return type.__getattribute__(cls, name)

        meta = (
            DictPropertyMeta if metaclass_hook == "dict_property" else GetattributeMeta
        )

        class D(metaclass=meta):
            pass

        def fn(x):
            raw = D.__dict__["target"]
            if descriptor_kind == "classmethod":
                return x + 1, raw.__name__
            return x + raw.__get__([1, 1], list)(1)

        x = torch.ones(1)
        with self.assertRaisesRegex(Unsupported, "custom metaclass __dict__"):
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(calls, [D])

    def test_prebound_classmethod_descriptor_avoids_metaclass_hooks(self):
        calls = []

        class Meta(type):
            def __getattribute__(cls, name):
                if name in ("__module__", "__mro__", "__dict__"):
                    calls.append(name)
                    raise AssertionError(f"unexpected metaclass lookup: {name}")
                return type.__getattribute__(cls, name)

        class D(dict, metaclass=Meta):
            pass

        bound = D.fromkeys

        def fn(x):
            return x + len(bound(("a", "b")))

        x = torch.ones(1)
        with self.assertRaisesRegex(
            Unsupported, "Bound builtin classmethod with custom metaclass"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        torch._dynamo.reset()
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))
        self.assertEqual(calls, [])


instantiate_parametrized_tests(FunctionDescriptorTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
