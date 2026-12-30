# Owner(s): ["module: dynamo"]
import abc
import collections
import collections.abc
import typing

import torch
import torch._dynamo.testing
import torch._inductor.test_case
from torch._dynamo.exc import Unsupported
from torch._dynamo.testing import CompileCounter, same
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class IsinstanceTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_builtin_isinstance(self):
        def fn(x):
            t = torch.arange(1, 3)
            a = isinstance(x, torch.Tensor)
            b = isinstance(t, torch.Tensor)
            c = isinstance(x, int)
            d = isinstance(3, int)
            e = isinstance([1, 2, 3], list)
            f = isinstance({"foo": 1, "bar": 2}, dict)
            res = [a, b, c, d, e, f]
            # Can't run yet due to other unimplemented instructions
            # res += [isinstance(torch.nn.LazyLinear(2, 3), torch.nn.Linear)]
            return res

        torch._dynamo.testing.standard_test(self, fn, 1, expected_ops=1)

    def test_mro_type_tensor_no_source(self):
        @torch.compile(fullgraph=True, backend="eager")
        def fn(x):
            z = []
            input_type = type(torch.ones(2, 2))
            for cls in input_type.__mro__:
                z.append(cls.__name__)

            return x, input_type, z

        inp = torch.ones(2, 2)
        fn(inp)

    def test_class_duner_mro(self):
        class ModuleA(torch.nn.Module):
            pass

        class ModuleB(ModuleA):
            pass

        def fn(x, mod):
            if ModuleA in type(mod).__mro__:
                return x + 1
            else:
                return x - 1

        x = torch.rand(2, 3)
        mod = ModuleB()
        opt_fn = torch.compile(backend="eager", fullgraph=True)(fn)
        ref = fn(x, mod)
        res = opt_fn(x, mod)
        self.assertTrue(same(ref, res))

    def test_type_mro_method(self):
        class Foo:
            pass

        class Bar(Foo):
            pass

        class Baz:
            pass

        counter = CompileCounter()

        @torch.compile(backend=counter, fullgraph=True)
        def fn(cls, x):
            return cls.mro(), x + 1

        x = torch.ones(1)
        self.assertEqual(fn(Bar, x)[0], [Bar, Foo, object])
        self.assertEqual(fn(Baz, x)[0], [Baz, object])
        self.assertEqual(fn(Bar, x)[0], [Bar, Foo, object])
        self.assertEqual(counter.frame_count, 2)

    def test_type_mro_method_returns_new_list(self):
        class Foo:
            pass

        @torch.compile(backend="eager", fullgraph=True)
        def fn(cls):
            mro = cls.mro()
            mro.append(1)
            return mro, cls.mro()

        self.assertEqual(fn(Foo), ([Foo, object, 1], [Foo, object]))

    def test_type_mro_method_metaclass_and_builtin(self):
        class Meta(type):
            pass

        class Foo(metaclass=Meta):
            pass

        class Bar(Foo):
            pass

        def fn(cls, x):
            return cls.mro(), int.mro(), bool.mro(), x + 1

        x = torch.ones(1)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(Bar, x), fn(Bar, x))
        # The guard on the metaclass sees the new override.
        Meta.mro = lambda cls: [cls, object]
        self.assertEqual(torch.compile(fn, backend="eager")(Bar, x), fn(Bar, x))

    def test_type_mro_method_not_cached_mro(self):
        class Base:
            pass

        class Meta(type):
            def mro(cls):
                return [cls, object]

        class Foo(Base, metaclass=Meta):
            pass

        del Meta.mro

        @torch.compile(backend="eager")
        def fn(cls, x):
            return cls.mro(), x + 1

        self.assertEqual(Foo.__mro__, (Foo, object))
        self.assertEqual(fn(Foo, torch.ones(1))[0], [Foo, Base, object])

    @parametrize("on_base", [False, True])
    def test_type_mro_method_overridden_after_compile(self, on_base):
        class Base:
            pass

        class Foo(Base):
            pass

        @torch.compile(backend="eager", fullgraph=True)
        def fn(cls):
            return cls.mro()

        self.assertEqual(fn(Foo), [Foo, Base, object])
        # The override must run exactly once, in the recompiled frame, and
        # never inside a guard.
        results = [[Foo, object], [Foo, object]]
        (Base if on_base else Foo).mro = staticmethod(results.pop)
        self.assertEqual(fn(Foo), [Foo, object])
        self.assertEqual(len(results), 1)

    def test_type_mro_method_after_bases_assignment(self):
        class A:
            pass

        class B(A):
            pass

        class C(A):
            pass

        def fn(cls, base, x):
            cls.__bases__ = (base,)
            return x + len(cls.__mro__) + len(cls.mro())

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Write to unmodeled getset/member attribute"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(C, B, torch.ones(1))
        opt_fn = torch.compile(fn, backend="eager")
        self.assertEqual(opt_fn(C, B, torch.ones(1)), torch.full((1,), 9.0))

    def test_type_mro_method_shared_base_after_bases_assignment(self):
        class Base:
            pass

        class A(Base):
            pass

        class B(Base):
            pass

        class Other:
            @classmethod
            def mro(cls):
                return [cls]

        @torch.compile(backend="eager", fullgraph=True)
        def fn(a, b, x):
            return x + 1, len(a.mro()), len(b.mro())

        x = torch.zeros(1)
        self.assertEqual(fn(A, B, x), (x + 1, 3, 3))
        # Base is in both MROs, but only B's changes.
        B.__bases__ = (Other,)
        self.assertEqual(fn(A, B, x), (x + 1, 3, 1))

    def test_type_mro_method_static_base_moves(self):
        class Mixin:
            pass

        class A(Mixin, dict):
            pass

        @torch.compile(backend="eager", fullgraph=True)
        def fn(cls, x):
            return x + len(cls.mro())

        x = torch.zeros(1)
        self.assertEqual(fn(A, x), x + 4)
        # dict, a static type, moves into Mixin's slot, and Mixin now defines
        # mro. The MRO length is unchanged, so only the per-slot guards notice.
        A.__bases__ = (dict, Mixin)
        Mixin.mro = staticmethod(lambda: [Mixin])
        self.assertEqual(fn(A, x), x + 1)

    def test_type_mro_method_pending_base_override(self):
        class Base:
            pass

        class Child(Base):
            pass

        def shadow():
            return [Base]

        @torch.compile(backend="eager", fullgraph=True)
        def fn(cls, base, x):
            base.mro = shadow
            return x + len(cls.mro())

        self.assertEqual(fn(Child, Base, torch.ones(1)), torch.full((1,), 2.0))

    def test_type_mro_method_pending_own_override(self):
        class Foo:
            pass

        def shadow():
            return [Foo]

        @torch.compile(backend="eager", fullgraph=True)
        def fn(cls, x):
            cls.mro = staticmethod(shadow)
            return x + len(cls.mro())

        self.assertEqual(fn(Foo, torch.ones(1)), torch.full((1,), 2.0))

    def test_torch_nn_parameter_isinstance(self):
        def fn(x):
            a = torch.nn.Parameter(torch.rand(2, 3))
            if isinstance(a, torch.Tensor):
                return x + 1
            else:
                return x - 1

        x = torch.tensor([2.5])
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager")
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_typing_variable_isinstance(self):
        def fn(x, m):
            if isinstance(m, typing.Mapping):
                return x + 1
            else:
                return x - 1

        x = torch.randn(2, 3)
        m = {"x": torch.randn(3)}
        ref = fn(x, m)
        opt_fn = torch.compile(fn, backend="eager")
        res = opt_fn(x, m)
        self.assertTrue(torch.allclose(ref, res))

    def test_class_has_instancecheck_method(self):
        class A:
            pass

        class ExampleMeta(type):
            def __instancecheck__(cls, instance):
                return True

        class B(metaclass=ExampleMeta):
            pass

        def fn(x, obj):
            if isinstance(obj, B):
                return x + 1
            else:
                return x - 1

        x = torch.rand(4)
        obj = A()
        ref = fn(x, obj)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x, obj)
        self.assertTrue(same(ref, res))

    @torch._dynamo.config.patch(specialize_int=False, assume_static_by_default=False)
    def test_isinstance_protocol_with_unspecialized_int(self):
        # An unspecialized int is a SymNodeVariable with no wrapped object, but
        # attribute lookup on an int cannot depend on its value, so the Protocol
        # answer is fixed by the type and needs no graph break.
        @typing.runtime_checkable
        class HasReal(typing.Protocol):
            real: int

        @typing.runtime_checkable
        class HasPorts(typing.Protocol):
            ports: tuple[int, ...]

        def matches(x, n):
            return x + 1 if isinstance(n, HasPorts | HasReal) else x - 1

        def misses(x, n):
            return x + 1 if isinstance(n, HasPorts) else x - 1

        x = torch.ones(3)
        for fn in (matches, misses):
            torch._dynamo.reset()
            cnt = CompileCounter()
            opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
            for n in (3, 5):
                self.assertEqual(opt_fn(x, n), fn(x, n), msg=repr(n))
            # The int stayed symbolic, so the two values share one graph.
            self.assertEqual(cnt.frame_count, 1)

    def test_isinstance_protocol_member_order_effects(self):
        @typing.runtime_checkable
        class HasPorts(typing.Protocol):
            ports: tuple[int, ...]

        @typing.runtime_checkable
        class HasReal(typing.Protocol):
            real: int

        # A plain member matching first answers without the wrapped object, so
        # the Protocol member is never reached and there is no graph break.
        def plain_member_matches_first(x):
            return x + 1 if isinstance([x], (list, HasPorts)) else x - 1

        x = torch.ones(3)
        opt_fn = torch.compile(
            plain_member_matches_first, backend="eager", fullgraph=True
        )
        self.assertEqual(opt_fn(x), plain_member_matches_first(x))

        # A str cannot carry the attribute the Protocol reads, so the answer
        # comes from the type in either member order and the lazy constant keeps
        # its type-only guard. Neither spelling may specialize on the value.
        def plain_first(x, v):
            return x + 1 if isinstance(v, (str, HasReal)) else x - 1

        def hooked_first(x, v):
            return x + 1 if isinstance(v, (HasReal, str)) else x - 1

        for fn in (plain_first, hooked_first):
            torch._dynamo.reset()
            cnt = CompileCounter()
            opt_fn = torch.compile(fn, backend=cnt)
            for value in ("hello", "world"):
                self.assertEqual(opt_fn(x, value), fn(x, value))
            self.assertEqual(cnt.frame_count, 1, msg=fn.__name__)

    def test_isinstance_protocol_without_issubclass_graph_breaks(self):
        @typing.runtime_checkable
        class HasPorts(typing.Protocol):
            ports: tuple[int, ...]

        def fn(x):
            def inner():
                return x

            # A function is built during tracing, so Dynamo has no Python object
            # to run the Protocol's __instancecheck__ on, and unlike a list a
            # function carries a __dict__, so its type does not answer either.
            # main answered False here by comparing class identity, which
            # happens to match eager for this case and contradicts it whenever
            # the attribute is present. Breaking is the honest answer.
            return x + 1 if isinstance(inner, HasPorts) else x - 1

        x = torch.ones(3)
        with self.assertRaisesRegex(Unsupported, "does not support issubclass"):
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        torch._dynamo.reset()
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    def test_isinstance_value_reading_instancecheck_on_traced_list(self):
        # This hook reads the instance, not its attributes, so answering it from
        # a representative empty list would be wrong (here it raises IndexError).
        # The traced list is reconstructible, so the real object answers.
        class IndexMeta(type):
            def __subclasscheck__(cls, subclass):
                raise TypeError("nope")

            def __instancecheck__(cls, instance):
                return instance[0] == 1

        class First1(metaclass=IndexMeta):
            pass

        def fn(x):
            lst = [1, 2, 3]
            return x + 1 if isinstance(lst, First1) else x - 1

        x = torch.ones(3)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))

    def test_isinstance_protocol_on_nn_module(self):
        @typing.runtime_checkable
        class HasWeight(typing.Protocol):
            weight: torch.Tensor

        @typing.runtime_checkable
        class HasPorts(typing.Protocol):
            ports: tuple[int, ...]

        def fn(x, mod):
            return x + 1 if isinstance(mod, HasPorts | HasWeight) else x - 1

        x = torch.ones(3)
        mod = torch.nn.Linear(3, 3)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x, mod), fn(x, mod))

    def test_isinstance_does_not_specialize_value_independent_constant(self):
        # Neither hook can see anything about a str that its type does not
        # already fix, so the answer must not realize the constant and guard
        # its value. Both spellings used to recompile once per value.
        @typing.runtime_checkable
        class HasReal(typing.Protocol):
            real: int

        def protocol_member(t, v):
            return t + 1 if isinstance(v, HasReal) else t - 1

        def abc_member(t, v):
            return t + 1 if isinstance(v, collections.abc.Sequence) else t - 1

        t = torch.randn(3)
        for fn in (protocol_member, abc_member):
            torch._dynamo.reset()
            cnt = CompileCounter()
            opt_fn = torch.compile(fn, backend=cnt)
            for v in ("a", "b", "c", "d"):
                self.assertEqual(opt_fn(t, v), fn(t, v), msg=v)
            self.assertEqual(cnt.frame_count, 1, msg=fn.__name__)

    def test_isinstance_instancecheck_raises_non_str_args(self):
        # Exception args are not all strings; a raw int used to reach the
        # variable-tracker machinery and fail with an internal AttributeError.
        class NonStrMeta(type):
            def __subclasscheck__(cls, subclass):
                raise TypeError("msg", 42)

            def __instancecheck__(cls, instance):
                raise TypeError("msg", 42)

        class C(metaclass=NonStrMeta):
            pass

        class Obj:
            pass

        def fn(x, o):
            try:
                isinstance(o, C)
            except TypeError:
                return x + 1
            return x - 1

        x, o = torch.ones(3), Obj()
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x, o), fn(x, o))

    def test_isinstance_non_runtime_checkable_protocol_raises(self):
        class NotRuntime(typing.Protocol):
            ports: tuple[int, ...]

        @typing.runtime_checkable
        class HasFoo(typing.Protocol):
            def foo(self) -> int: ...

        class Obj:
            ports = (1, 2)

        def fn(x, o):
            try:
                isinstance(o, NotRuntime | HasFoo)
            except TypeError:
                return x + 1
            return x - 1

        x = torch.ones(3)
        o = Obj()
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x, o), fn(x, o))

    def test_isinstance_tuple_short_circuits_before_invalid_member(self):
        # CPython validates tuple members lazily, left to right, so a match
        # before an invalid member returns True instead of raising.
        @typing.runtime_checkable
        class HasPorts(typing.Protocol):
            ports: tuple[int, ...]

        class Obj:
            ports = (1, 2)

        class Other:
            pass

        class MyError(Exception):
            pass

        def fn(x, o):
            try:
                hit = isinstance(o, (HasPorts, 1))
            except TypeError:
                return x - 1
            return x + 1 if hit else x

        def fn_exc_class(x):
            return x + 1 if isinstance(MyError, (type, 1)) else x - 1

        x = torch.ones(3)
        for o in (Obj(), Other(), 3):
            torch._dynamo.reset()
            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(opt_fn(x, o), fn(x, o), msg=repr(o))
        torch._dynamo.reset()
        opt_fn = torch.compile(fn_exc_class, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn_exc_class(x))

    def test_tensor_isinstance_supported_tensor_types_no_graph_break(self):
        class ParameterSubclass(torch.nn.Parameter):
            pass

        class BufferSubclass(torch.nn.Buffer):
            pass

        def fn(x, p, b):
            return (
                isinstance(x, torch.FloatTensor),
                isinstance(p, torch.nn.Parameter),
                isinstance(p, ParameterSubclass),
                isinstance(b, torch.nn.Buffer),
                isinstance(b, BufferSubclass),
                isinstance(x, collections.abc.Sequence),
                isinstance(x, abc.ABC),
            )

        x = torch.randn(2, 3)
        p = ParameterSubclass(torch.randn(2, 3))
        b = BufferSubclass(torch.randn(2, 3))
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x, p, b), fn(x, p, b))

    def test_custom_instancecheck_does_not_cause_extra_init(self):
        # When __new__ returns an object whose type is not a subclass of cls,
        # CPython's type.__call__ skips __init__. The polyfill
        # instantiate_user_defined_class_object must match this behavior even
        # when the metaclass defines a custom __instancecheck__ that would
        # return True for isinstance().
        class Meta(type):
            def __instancecheck__(cls, instance):
                return isinstance(instance, Base) and instance.tag == cls._tag

        class Base:
            def __init__(self, tag="default"):
                self.tag = tag

        class Child(Base, metaclass=Meta):
            _tag = "child"

            def __new__(cls):
                # Returns a Base (not a Child), like ByteStorage.__new__
                return Base(tag="child")

        def fn():
            obj = Child()
            return obj.tag

        ref = fn()
        self.assertEqual(ref, "child")

        opt_fn = torch.compile(fn, backend="eager")
        res = opt_fn()
        self.assertEqual(res, "child")

    def test_custom_instancecheck_init_not_called(self):
        class AlwaysTrueMeta(type):
            def __instancecheck__(cls, instance):
                return True

        class Child(metaclass=AlwaysTrueMeta):
            def __new__(cls):
                return object()

            def __init__(self):
                raise AssertionError("should NOT be called")

        def fn():
            return Child()

        ref = fn()
        self.assertIsInstance(ref, object)

        opt_fn = torch.compile(fn, backend="eager")
        res = opt_fn()
        self.assertIsInstance(res, object)

    def test_type_subclasscheck_non_class_raises_type_error(self):
        def fn(x):
            try:
                return x + 1, type.__subclasscheck__(int, True)
            except TypeError as exc:
                return x + 1, str(exc)

        x = torch.tensor(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))


instantiate_parametrized_tests(IsinstanceTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
