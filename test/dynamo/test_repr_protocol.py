# Owner(s): ["module: dynamo"]
"""Tests for tp_repr / generic_repr: repr() via PyObject_Repr in Dynamo."""

import collections
import enum
import sys
import types
import typing
import unittest

import torch
import torch._dynamo.testing
from torch._dynamo.test_case import run_tests, TestCase
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    make_dynamo_test,
    parametrize,
)


class _Color(enum.Enum):
    RED = 1
    BLUE = 2


class _OpaqueReprDescriptorObject:
    __repr__ = str.upper


class _Slotted:
    __slots__ = ("a",)

    class Nested:
        __slots__ = ("b",)


class _SetSubclass(set):
    pass


class _FrozenSetSubclass(frozenset):
    pass


class _ListSubclass(list):
    pass


class _DictSubclass(dict):
    pass


class _CustomReprDict(dict):
    def __repr__(self):
        return "custom repr"

    def __str__(self):
        return "custom str"


_global_dict = {"a": 1}


@instantiate_parametrized_tests
class TpReprTests(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @make_dynamo_test
    def test_int_repr(self):
        assert repr(3) == "3"  # noqa: S101

    @make_dynamo_test
    def test_int_dunder_repr(self):
        assert (3).__repr__() == "3"  # noqa: S101

    @make_dynamo_test
    def test_list_repr(self):
        assert repr([1, 2, 3]) == "[1, 2, 3]"  # noqa: S101

    @make_dynamo_test
    def test_list_dunder_repr(self):
        assert list.__repr__([1, 2, 3]) == "[1, 2, 3]"  # noqa: S101

    @make_dynamo_test
    def test_set_repr(self):
        assert repr({1, 2, 3}) == "{1, 2, 3}"  # noqa: S101

    def test_counter_repr(self):
        def fn(x):
            return repr(collections.Counter("aba"))

        x = torch.randn(4)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), compiled(x))

    @make_dynamo_test
    def test_enum_member_repr(self):
        assert repr(_Color.RED) == "<_Color.RED: 1>"  # noqa: S101

    def test_user_defined_repr(self):
        class MyObj:
            def __init__(self, value):
                self.value = value

            def __repr__(self):
                return f"MyObj({self.value!r})"

        def fn(x, obj):
            return repr(obj)

        obj = MyObj("value")
        x = torch.randn(4)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x, obj), compiled(x, obj))

    def test_user_defined_dunder_repr(self):
        class MyObj:
            def __init__(self, value):
                self.value = value

            def __repr__(self):
                return f"MyObj({self.value!r})"

        def fn(x, obj):
            return obj.__repr__()

        obj = MyObj("value")
        x = torch.randn(4)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x, obj), compiled(x, obj))

    def test_user_defined_default_object_repr(self):
        # object_repr's address is a placeholder under Dynamo.
        class Plain:
            pass

        def fn(x, obj):
            return repr(obj)

        obj = Plain()
        x = torch.randn(4)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(
            compiled(x, obj), f"<{__name__}.{Plain.__qualname__} object at 0x...>"
        )

    def test_object_dunder_repr_on_plain_instance(self):
        class Plain:
            pass

        def fn(x, obj):
            return object.__repr__(obj)

        obj = Plain()
        x = torch.randn(4)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(
            compiled(x, obj), f"<{__name__}.{Plain.__qualname__} object at 0x...>"
        )

    def test_repr_returning_non_string_raises(self):
        class BadRepr:
            def __repr__(self):
                return 3

        def fn(x, obj):
            try:
                return repr(obj)
            except TypeError as e:
                return str(e)

        x = torch.randn(4)
        obj = BadRepr()
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        out = compiled(x, obj)
        self.assertTrue(type(out) is str)
        self.assertEqual(fn(x, obj), out)

    def test_dunder_repr_returning_non_string_raises(self):
        class BadRepr:
            def __repr__(self):
                return 3

        def fn(x, obj):
            return obj.__repr__()

        x = torch.randn(4)
        obj = BadRepr()
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        out = compiled(x, obj)
        self.assertEqual(fn(x, obj), out)
        self.assertEqual(out, 3)

    # __repr__ = str.upper is an opaque C method descriptor with no traceable
    # body, so Dynamo graph breaks instead of reproducing eager's TypeError.
    @unittest.expectedFailure
    def test_user_defined_opaque_repr_descriptor_raises_type_error(self):
        def fn(x, obj):
            try:
                return repr(obj)
            except TypeError as e:
                return str(e)

        x = torch.randn(4)
        eager_result = fn(x, _OpaqueReprDescriptorObject())
        self.assertIn(
            "descriptor 'upper' for 'str' objects doesn't apply",
            eager_result,
        )

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(eager_result, compiled(x, _OpaqueReprDescriptorObject()))

    def test_metaclass_repr(self):
        class Meta(type):
            def __repr__(cls):
                return f"<Meta {cls.__name__}>"

        class MyClass(metaclass=Meta):
            pass

        def fn(x):
            return repr(MyClass)

        x = torch.randn(4)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), compiled(x))

    def test_type_dunder_repr_on_class(self):
        class Meta(type):
            def __repr__(cls):
                return f"<Meta {cls.__name__}>"

        class MyClass(metaclass=Meta):
            pass

        def fn(x):
            return type.__repr__(MyClass)

        x = torch.randn(4)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), compiled(x))
        self.assertEqual(compiled(x), type.__repr__(MyClass))

    def test_exception_repr(self):
        def fn(x):
            return repr(ValueError("oops"))

        x = torch.randn(4)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), compiled(x))

    def test_user_function_repr(self):
        def helper(y):
            return y + 1

        def fn(x):
            return repr(helper)

        x = torch.randn(4)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), compiled(x))

    def test_tensor_repr_graph_breaks(self):
        def fn(x):
            return repr(x)

        x = torch.randn(4)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            torch.compile(fn, backend="eager", fullgraph=True)(x)

        compiled = torch.compile(fn, backend="eager")
        self.assertEqual(compiled(x), repr(x))

    def test_tensor_dunder_repr_graph_breaks(self):
        def fn(x):
            return x.__repr__()

        x = torch.randn(4)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            torch.compile(fn, backend="eager", fullgraph=True)(x)

        compiled = torch.compile(fn, backend="eager")
        self.assertEqual(compiled(x), repr(x))

    def test_list_repr_with_tensor_graph_breaks(self):
        def fn(x):
            return repr([x])

        x = torch.randn(4)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            torch.compile(fn, backend="eager", fullgraph=True)(x)

        compiled = torch.compile(fn, backend="eager")
        self.assertEqual(compiled(x), repr([x]))

    def test_list_repr_tracks_user_defined_object_mutations(self):
        class Obj:
            def __init__(self, val):
                self.val = val

            def __repr__(self):
                return f"Obj({self.val})"

        def fn(x, obj):
            y = x + 1
            s1 = repr([obj])
            obj.val.append(0)
            s2 = repr([obj])
            return y, s1, s2

        x = torch.randn(4)
        eager_result = fn(x, Obj([1, 2]))
        compiled_result = torch.compile(fn, backend="eager", fullgraph=True)(
            x, Obj([1, 2])
        )
        self.assertEqual(eager_result[0], compiled_result[0])
        self.assertEqual(eager_result[1:], compiled_result[1:])

    def test_dict_repr_with_tensor_graph_breaks(self):
        def fn(x):
            return repr({"x": x})

        x = torch.randn(4)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            torch.compile(fn, backend="eager", fullgraph=True)(x)

        compiled = torch.compile(fn, backend="eager")
        self.assertEqual(compiled(x), repr({"x": x}))

    @parametrize("stringify", (repr, str), name_fn=lambda fn: fn.__name__)
    def test_mappingproxy_repr_and_str(self, stringify):
        d = {"descriptor": object.__dict__["__class__"]}
        proxy = types.MappingProxyType(d)

        def fn(x):
            return x + 1, stringify(proxy)

        cnt = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(compiled(x), fn(x))
        self.assertEqual(compiled(x), fn(x))
        self.assertEqual(cnt.frame_count, 1)

        d["descriptor"] = type.__dict__["__dict__"]
        self.assertEqual(compiled(x), fn(x))

        proxy = types.MappingProxyType(collections.OrderedDict(a=1))
        self.assertEqual(compiled(x), fn(x))

    def test_mappingproxy_after_dict_mutation(self):
        d = {"a": 1}
        proxy = types.MappingProxyType(d)

        def fn(x):
            d["b"] = 2
            return x + 1, repr(proxy)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        got = compiled(x)
        del d["b"]
        self.assertEqual(got, fn(x))

    def test_mappingproxy_cyclic_repr(self):
        def fn(x):
            d = {}
            proxy = types.MappingProxyType(d)
            d["proxy"] = proxy
            return x + 1, repr(proxy), repr(d)

        x = torch.randn(4)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), fn(x))

    def test_class_dict_repr_after_class_rename(self):
        class C:
            pass

        def fn(x):
            return x + 1, repr(C.__dict__)

        cnt = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(compiled(x), fn(x))
        C.__name__ = "D"
        self.assertEqual(compiled(x), fn(x))
        # 3.15 shares one __dict__/__weakref__ descriptor across types, so the
        # repr no longer names the class and the rename does not recompile.
        expected_frames = 1 if sys.version_info >= (3, 15) else 2
        self.assertEqual(cnt.frame_count, expected_frames)

    @parametrize("stringify", (repr, str), name_fn=lambda fn: fn.__name__)
    @parametrize(
        "make_mapping",
        (
            lambda: collections.OrderedDict(a=1),
            lambda: collections.defaultdict(int, a=1),
            lambda: _CustomReprDict(a=1),
            lambda: types.MappingProxyType({"a": 1}),
        ),
        name_fn=lambda fn: type(fn()).__name__,
    )
    def test_mappingproxy_of_mapping_subclass(self, stringify, make_mapping):
        proxy = types.MappingProxyType(make_mapping())

        def fn(x):
            return x + 1, stringify(proxy)

        x = torch.randn(4)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize("stringify", (repr, str), name_fn=lambda fn: fn.__name__)
    @parametrize(
        "captured", (False, True), name_fn=lambda c: "captured" if c else "attr"
    )
    def test_class_dict_after_class_setattr(self, stringify, captured):
        class C:
            y = 1

        proxy = C.__dict__

        def fn(x):
            C.z = 3
            return x + 1, stringify(proxy if captured else C.__dict__)

        x = torch.randn(4)
        got = torch.compile(fn, backend="eager")(x)
        del C.z
        self.assertEqual(got, fn(x))

    def test_mappingproxy_of_global_dict_passed_as_input(self):
        def fn(x, proxy):
            return x + 1, _global_dict["a"], repr(proxy)

        cnt = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=cnt)
        x = torch.randn(4)
        proxy = types.MappingProxyType(_global_dict)
        self.assertEqual(compiled(x, proxy), fn(x, proxy))
        self.assertEqual(compiled(x, proxy), fn(x, proxy))
        self.assertEqual(cnt.frame_count, 1)

        other = types.MappingProxyType({"a": 5})
        self.assertEqual(compiled(x, other), fn(x, other))

    @parametrize("stringify", (repr, str), name_fn=lambda fn: fn.__name__)
    def test_dict_keys_mapping_repr(self, stringify):
        def fn(x, keys):
            return x + 1, stringify(keys.mapping)

        cnt = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=cnt)
        x = torch.randn(4)
        self.assertEqual(compiled(x, {"a": 1}.keys()), fn(x, {"a": 1}.keys()))
        self.assertEqual(compiled(x, {"a": 1}.keys()), fn(x, {"a": 1}.keys()))
        self.assertEqual(cnt.frame_count, 1)

        for keys in ({"a": 2}.keys(), collections.defaultdict(int, a=2).keys()):
            self.assertEqual(compiled(x, keys), fn(x, keys))

    def test_nn_module_repr(self):
        mod = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.Linear(4, 4))

        def fn(x):
            return repr(mod)

        x = torch.randn(4)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), compiled(x))

    def test_dict_view_repr(self):
        def fn(x):
            return repr({"a": 1, "b": 2}.keys())

        x = torch.randn(4)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), compiled(x))

    @parametrize("view_name", ["keys", "values", "items"])
    def test_dict_view_repr_snapshots_before_callbacks(self, view_name):
        class ClearsDict:
            def __init__(self, owner):
                self.owner = owner

            def __repr__(self):
                self.owner.clear()
                return "cleared"

        def fn(x):
            mapping = {}
            mutator = ClearsDict(mapping)
            if view_name == "values":
                mapping["head"] = mutator
            else:
                mapping[mutator] = 1
            mapping["tail"] = 2
            view = getattr(mapping, view_name)()
            return repr(view), len(view), x + 1

        x = torch.ones(1)
        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        self.assertEqual(compiled(x), fn(x))
        self.assertEqual(counter.frame_count, 1)

    def test_dict_view_repr_with_tensor(self):
        def fn(x):
            return repr({"x": x}.keys())

        x = torch.randn(4)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), "dict_keys(['x'])")

    def test_defaultdict_repr(self):
        def fn(x):
            return repr(collections.defaultdict(int, {"a": 1}))

        x = torch.randn(4)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), compiled(x))

    def test_defaultdict_repr_with_nested_function_factory_unsupported(self):
        def fn(x):
            def factory():
                return x

            return repr(collections.defaultdict(factory, {"a": 1}))

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            r"repr\(\) on nested function with non-constructible closure",
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(torch.randn(4))

    def test_defaultdict_repr_uses_factory_repr(self):
        class Factory:
            def __call__(self):
                return 0

            def __repr__(self):
                return "Factory()"

        def fn(x, factory):
            return repr(collections.defaultdict(factory, {"a": 1}))

        x = torch.randn(4)
        factory = Factory()
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x, factory), compiled(x, factory))

    def test_user_defined_dict_subclass_repr(self):
        class MyDict(dict):
            pass

        def fn(x, obj):
            return repr(obj)

        x = torch.randn(4)
        obj = MyDict({"a": 1})
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x, obj), compiled(x, obj))

    def test_ordereddict_and_namedtuple_repr_track_nested_repr(self):
        class Obj:
            def __init__(self, val):
                self.val = val

            def __repr__(self):
                return f"Obj({self.val})"

        class Named(typing.NamedTuple):
            obj: object

        def fn(x, obj):
            ordered = collections.OrderedDict([("obj", obj)])
            named = Named(obj)
            y = x + 1
            s1 = (repr(ordered), repr(named))
            obj.val.append(0)
            s2 = (repr(ordered), repr(named))
            return y, s1, s2

        x = torch.randn(4)
        eager_result = fn(x, Obj([1, 2]))
        compiled_result = torch.compile(fn, backend="eager", fullgraph=True)(
            x, Obj([1, 2])
        )
        self.assertEqual(eager_result[0], compiled_result[0])
        self.assertEqual(eager_result[1:], compiled_result[1:])

    def test_structseq_repr_with_tensor_graph_breaks(self):
        def fn(x):
            return repr(torch.max(x, dim=0))

        x = torch.randn(3, 2)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            torch.compile(fn, backend="eager", fullgraph=True)(x)

        compiled = torch.compile(fn, backend="eager")
        self.assertEqual(compiled(x), repr(torch.max(x, dim=0)))

    def test_nested_function_repr_with_tensor_closure_unsupported(self):
        def fn(x):
            def inner():
                return x + 1

            return repr(inner)

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            r"repr\(\) on nested function with non-constructible closure",
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(torch.randn(4))

    def test_self_ref_list_repr(self):
        def fn():
            l = [1, 2, 3]
            l[0] = l
            return repr(l)

        compiled = torch.compile(fn, backend="eager", fullgraph=False)
        self.assertEqual(compiled(), fn())

    def test_self_ref_dict_repr(self):
        def fn():
            d = {}
            d["self"] = d
            return repr(d)

        compiled = torch.compile(fn, backend="eager", fullgraph=False)
        self.assertEqual(compiled(), fn())

    @parametrize(
        "container_type",
        (_ListSubclass, _DictSubclass, collections.deque, collections.OrderedDict),
        name_fn=lambda t: t.__name__.lstrip("_"),
    )
    def test_self_ref_container_subclass_repr(self, container_type):
        # Each container's tp_repr writes its own cycle placeholder, so a
        # subclass reprs like its base ("[[...]]", not "[...]").
        def fn(x):
            c = container_type()
            if isinstance(c, dict):
                c["k"] = c
            else:
                c.append(c)
            return x + 1, repr(c)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(compiled(x)[1], fn(x)[1])

    def test_self_ref_userlist_repr(self):
        def fn():
            l = collections.UserList([1, 2])
            l.append(l)
            return repr(l)

        # fullgraph=True: a graph break would run repr() eagerly and hide a wrong result.
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(), fn())

    def test_self_ref_userdict_repr(self):
        def fn():
            d = collections.UserDict()
            d["self"] = d
            return repr(d)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(), fn())

    def test_mutual_ref_repr(self):
        def fn():
            a = [1]
            b = [2]
            a.append(b)
            b.append(a)
            return repr(a)

        compiled = torch.compile(fn, backend="eager", fullgraph=False)
        self.assertEqual(compiled(), fn())

    @parametrize(
        "set_type",
        (set, frozenset, _SetSubclass, _FrozenSetSubclass),
        name_fn=lambda t: t.__name__.lstrip("_"),
    )
    def test_self_ref_set_repr(self, set_type):
        class Wrapper:
            def __repr__(self):
                return repr(self.value)

        def fn():
            w = Wrapper()
            s = set_type([w])
            w.value = s
            return repr(s)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(), fn())

    def test_str_of_id_of_compile_time_object(self):
        # id() on a sourceless object minted inside the region yields a
        # FakeIdVariable (int-typed); str()/repr() must mirror int.__repr__
        # and produce a decimal string with stable compile-time identity.
        class Obj:
            pass

        def fn(x):
            a = Obj()
            b = Obj()
            sa = str(id(a))
            same = sa == str(id(a))
            distinct = sa != str(id(b))
            return x + 1, sa.isdigit(), same, distinct

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        _, is_digit, same, distinct = compiled(torch.randn(4))
        self.assertTrue(is_digit)
        self.assertTrue(same)
        self.assertTrue(distinct)

    @parametrize("singleton", [lambda x: x.dtype, lambda x: ()])
    def test_singleton_id_strings_compare_and_hash(self, singleton):
        def fn(x):
            first, second = str(id(singleton(x))), str(id(singleton(x)))
            other = str(id(x.layout))
            return x + len({first, second, other}), first, second, first == second

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), fn(x))
        self.assertEqual(compiled(x), fn(x))

    def test_literal_id_strings_compare_and_hash(self):
        def first():
            return 1001

        def fn(x):
            a, b = str(id(first())), str(id(1002))
            return x + len({a, b}), a == b

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_escaping_str_of_id_of_compile_time_object(self):
        class Obj:
            pass

        def fn(x):
            obj = Obj()
            return x + 1, obj, str(id(obj))

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        first, second = compiled(x), compiled(x)
        self.assertIsNot(first[1], second[1])
        for _, obj, text in (first, second):
            self.assertEqual(text, str(id(obj)))

    @parametrize(
        "consume",
        [lambda h: range(997)[h % 997], lambda h: slice(h % 997).indices(997)[1]],
    )
    @parametrize("custom_hash", [False, True])
    def test_computed_object_hash_as_index(self, consume, custom_hash):
        class Default:
            pass

        class Custom:
            def __hash__(self):
                return id(self)

        cls = Custom if custom_hash else Default

        def fn(x):
            obj = cls()
            return x + 1, obj, consume(hash(obj))

        x = torch.ones(1)
        _, obj, index = torch.compile(fn, backend="eager")(x)
        self.assertEqual(index, consume(hash(obj)))
        torch._dynamo.reset()
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "compile-time-only hash value"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(x)

    def test_sourced_default_object_hash(self):
        class Obj:
            pass

        def fn(x, obj):
            return x + 1, hash(obj)

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager")
        first, second = Obj(), Obj()
        for obj in (first, second, first):
            self.assertEqual(compiled(x, obj), fn(x, obj))

    def test_fresh_object_hash_as_internal_key(self):
        class Obj:
            pass

        def fn(x):
            a, b = Obj(), Obj()
            values = {hash(a): 1, hash(b): 2}
            return x + values[hash(b)], hash(a) in {hash(a)}

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_repr_of_hash_of_compile_time_object(self):
        class Obj:
            def __hash__(self):
                return id(self)

        def fn(x):
            obj = Obj()
            return x + 1, obj, repr(hash(obj))

        x = torch.ones(1)
        _, obj, digits = torch.compile(fn, backend="eager")(x)
        self.assertEqual(digits, repr(hash(obj)))
        torch._dynamo.reset()
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "compile-time-only hash"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(x)

    def test_object_repr_placeholder_address(self):
        # Sourced and compile-time objects both get the placeholder address,
        # so a new instance neither recompiles nor graph breaks.
        class Plain:
            pass

        def fn(x, obj):
            return x + 1, repr(obj), str(obj), repr(Plain())

        expected = f"<{__name__}.{Plain.__qualname__} object at 0x...>"
        cnt = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.randn(4)
        for obj in (Plain(), Plain()):
            self.assertEqual(compiled(x, obj)[1:], (expected,) * 3)
        self.assertEqual(cnt.frame_count, 1)

    def test_object_str_uses_tp_repr(self):
        class ReprOnly:
            def __repr__(self):
                return "ReprOnly!"

        def fn(x, obj):
            return x + 1, str(obj)

        obj = ReprOnly()
        x = torch.randn(4)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x, obj)[1], compiled(x, obj)[1])

    @parametrize(
        "descr",
        [
            dict.__dict__["fromkeys"],
            collections.deque.append,
            int.__add__,
            type(len).__dict__["__name__"],
            type.__dict__["__dictoffset__"],
            _Slotted.a,
            _Slotted.Nested.b,
            _OpaqueReprDescriptorObject.__dict__["__dict__"],
            _OpaqueReprDescriptorObject.__dict__["__weakref__"],
        ],
        name_fn=lambda d: f"{type(d).__name__}_{d.__name__}",
    )
    def test_descriptor_repr(self, descr):
        def fn(x):
            return x + 1, repr(descr)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(compiled(x)[1], fn(x)[1])


if __name__ == "__main__":
    run_tests()
