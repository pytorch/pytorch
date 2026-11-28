# Owner(s): ["module: dynamo"]

"""Regression tests for TorchDynamo property subclass support."""

import sys
import unittest

import torch
import torch._dynamo
import torch._dynamo.test_case
from torch._dynamo.test_case import run_tests
from torch._dynamo.testing import CompileCounter
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class PropertySub(property):
    """This is a subclass of property"""


@instantiate_parametrized_tests
class PropertySubclassTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @unittest.skipIf(
        sys.flags.optimize >= 2, "Docstrings are omitted with -O2 and above"
    )
    def test_issue41287(self):
        def fn():
            cls_doc = PropertySub.__doc__
            inst_doc = PropertySub(
                None, None, None, "issue 41287 is fixed"
            ).__doc__
            return cls_doc, inst_doc

        expected_cls_doc = "This is a subclass of property"
        expected_inst_doc = (
            expected_cls_doc
            if sys.version_info < (3, 12)
            else "issue 41287 is fixed"
        )

        expected = (expected_cls_doc, expected_inst_doc)
        self.assertEqual(fn(), expected)

        opt_fn = torch.compile(
            fn, backend="eager", fullgraph=True
        )
        self.assertEqual(opt_fn(), expected)

    @unittest.skipIf(
        sys.version_info < (3, 12), "Requires Python 3.12 property semantics"
    )
    def test_property_with_slots_no_docstring(self):
        class slotted_prop(property):
            __slots__ = ("foo",)

        def fn():
            p = slotted_prop(lambda self: 1)
            return getattr(p, "__doc__", None)

        self.assertIsNone(fn())
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertIsNone(opt_fn())

    @unittest.skipIf(
        sys.flags.optimize >= 2, "Docstrings are omitted with -O2 and above"
    )
    def test_property_with_slots_docstring_silently_dropped(self):
        class slotted_prop(property):
            __slots__ = ("foo",)

        def fn():
            p = slotted_prop(doc="what's up")
            return p.__doc__

        self.assertIsNone(fn())
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertIsNone(opt_fn())

    @unittest.skipIf(
        sys.flags.optimize >= 2, "Docstrings are omitted with -O2 and above"
    )
    @unittest.skipIf(
        sys.version_info < (3, 13), "Requires Python 3.13 property semantics"
    )
    def test_property_with_slots_and_doc_slot_docstring_present(self):
        class slotted_prop(property):
            __slots__ = ("foo", "__doc__")

        def fn_kwarg():
            p = slotted_prop(doc="what's up")
            return p.__doc__

        self.assertEqual(fn_kwarg(), "what's up")
        opt_fn = torch.compile(fn_kwarg, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(), "what's up")

        def documented_getter():
            """what's up getter doc?"""
            return 4

        def fn_getter():
            p = slotted_prop(documented_getter)
            return p.__doc__

        self.assertEqual(fn_getter(), "what's up getter doc?")
        opt_fn2 = torch.compile(fn_getter, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn2(), "what's up getter doc?")

    def test_property_subclass_getter_chaining(self):
        class Sub(property):
            pass

        def fn():
            p = Sub(lambda self: 1)
            p2 = p.getter(lambda self: 2)
            return type(p2).__name__, p2.fget(None)

        name, val = fn()
        self.assertEqual(name, "Sub")
        self.assertEqual(val, 2)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        name2, val2 = opt_fn()
        self.assertEqual(name2, "Sub")
        self.assertEqual(val2, 2)

    def test_property_subclass_setter_chaining(self):
        class Sub(property):
            pass

        def fn():
            p = Sub(lambda self: 1)

            def setter(self, v):
                return v + 1

            p2 = p.setter(setter)
            return (
                type(p2).__name__,
                p2.fget is p.fget,
                p2.fset is setter,
                p2.fset(None, 2),
            )

        self.assertEqual(fn(), ("Sub", True, True, 3))
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(), fn())

    def test_property_subclass_deleter_chaining(self):
        class Sub(property):
            pass

        def fn():
            p = Sub(lambda self: 1)

            def deleter(self):
                return 3

            p2 = p.deleter(deleter)
            return (
                type(p2).__name__,
                p2.fget is p.fget,
                p2.fdel is deleter,
                p2.fdel(None),
            )

        self.assertEqual(fn(), ("Sub", True, True, 3))
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(), fn())

    def test_property_subclass_instance_dict_attr(self):
        class Tagged(property):
            pass

        def fn():
            p = Tagged(lambda self: 99)
            p.tag = "mytag"
            return p.tag

        self.assertEqual(fn(), "mytag")
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(), "mytag")

    def test_property_doc_write_base(self):
        def fn():
            p = property(lambda self: 1)
            p.__doc__ = "new doc"
            return p.__doc__

        self.assertEqual(fn(), "new doc")
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(), "new doc")

    def test_property_subclass_doc_write_with_dict(self):
        class Sub(property):
            pass

        def fn():
            p = Sub(lambda self: 1)
            p.__doc__ = "written"
            return p.__doc__

        self.assertEqual(fn(), "written")
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(), "written")

    def test_property_subclass_doc_write_readonly(self):
        class slotted_prop(property):
            __slots__ = ("foo",)

        def fn():
            p = slotted_prop()
            try:
                p.__doc__ = "nope"
            except AttributeError as exc:
                return str(exc)
            return None

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertIsNotNone(fn())
        self.assertEqual(opt_fn(), fn())

    @parametrize("construct", [False, True])
    def test_descriptor_override(self, construct):
        class Sub(property):
            def __get__(self, obj, owner=None):
                return obj + 2

        prop = Sub(lambda obj: obj + 1)

        def fn(x):
            p = Sub(lambda obj: obj + 1) if construct else prop
            return p.__get__(x)

        x = torch.ones(2)
        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertGreater(counter.frame_count, 0)

    def test_descriptor_override_attribute_access(self):
        class Sub(property):
            def __get__(self, obj, owner=None):
                if obj is None:
                    return self
                return super().__get__(obj, owner) + 2

            def __set__(self, obj, value):
                super().__set__(obj, value + 3)

        class Holder:
            def __init__(self, value):
                self.value = value

            @Sub
            def item(self):
                return self.value

            @item.setter
            def item(self, value):
                self.value = value

        def fn(x):
            obj = Holder(x)
            obj.item = x + 1
            return obj.item

        x = torch.ones(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(opt_fn(x + 1), fn(x + 1))
    def test_descriptor_override_delete(self):
        class Sub(property):
            def __delete__(self, obj):
                obj.value = obj.value + 2
                super().__delete__(obj)

        class Holder:
            def __init__(self, value):
                self.value = value

            @Sub
            def item(self):
                return self.value

            @item.deleter
            def item(self):
                self.value = self.value * 3

        def fn(x):
            obj = Holder(x)
            del obj.item
            return obj.value

        x = torch.ones(2)
        opt_fn = torch.compile(
            fn, backend="eager", fullgraph=True
        )
        self.assertEqual(fn(x), (x + 2) * 3)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(opt_fn(x + 1), fn(x + 1))

    def test_multilevel_property_subclass(self):
        class Parent(property):
            def __get__(self, obj, owner=None):
                if obj is None:
                    return self
                return super().__get__(obj, owner) + 2

        class Child(Parent):
            pass

        class Holder:
            def __init__(self, value):
                self.value = value

            @Child
            def item(self):
                return self.value

        def fn(x):
            obj = Holder(x)
            return obj.item

        x = torch.ones(2)
        counter = CompileCounter()
        opt_fn = torch.compile(
            fn, backend=counter, fullgraph=True
        )

        self.assertEqual(fn(x), x + 2)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(opt_fn(x + 1), fn(x + 1))
        self.assertEqual(counter.frame_count, 1)

    def test_return_subclass_with_custom_init(self):
        class Sub(property):
            def __init__(self, getter, events):
                events.append("init")
                super().__init__(getter)
                self.tag = 7

        def fn(x, events):
            prop = Sub(lambda obj: obj + x, events)
            return x + 1, prop

        x = torch.ones(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        previous = None
        for _ in range(2):
            events = []
            result, prop = opt_fn(x, events)
            self.assertEqual(result, x + 1)
            self.assertIs(type(prop), Sub)
            self.assertIsNot(prop, previous)
            self.assertEqual(prop.tag, 7)
            self.assertEqual(prop.__get__(x), x + x)
            self.assertEqual(events, ["init"])
            previous = prop

    def test_closure_rebinding(self):
        def fn(x):
            value = 1

            def getter(obj):
                return obj + value

            prop = PropertySub(getter)
            value = 2
            return prop.__get__(x), prop.fget is getter

        x = torch.ones(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))

    @parametrize("cls", [property, PropertySub])
    def test_return_property(self, cls):
        def fn(x):
            prop = cls(lambda obj: obj + x)
            return x + 1, prop

        x = torch.ones(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        first_result, first = opt_fn(x)
        second_result, second = opt_fn(x)
        self.assertEqual(first_result, x + 1)
        self.assertEqual(second_result, x + 1)
        self.assertIsInstance(first, cls)
        self.assertIsInstance(second, cls)
        self.assertIsNot(first, second)
        self.assertEqual(first.fget(x), x + x)
        self.assertEqual(second.fget(x), x + x)

    @parametrize("cls", [property, PropertySub])
    def test_new_only_allocates(self, cls):
        def fn(x):
            prop = property.__new__(cls, lambda obj: obj)
            return x + 1, prop.fget, prop.fset, prop.fdel

        x = torch.ones(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))

    def test_subclass_constructor_side_effects(self):
        class Sub(property):
            def __new__(cls, getter, events):
                events.append("new")
                return property.__new__(cls)

            def __init__(self, getter, events):
                events.append("init")
                super().__init__(getter)

        def fn(x, events):
            prop = Sub(lambda obj: obj + 1, events)
            return prop.__get__(x)

        x = torch.ones(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        for _ in range(2):
            events = []
            self.assertEqual(opt_fn(x, events), x + 1)
            self.assertEqual(events, ["new", "init"])

    @parametrize("cls", [property, PropertySub])
    def test_undocumented_getter_doc(self, cls):
        def getter(obj):
            return obj

        def fn():
            return cls(getter).__doc__

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertIsNone(fn())
        self.assertEqual(opt_fn(), fn())

    @parametrize("cls", [property, PropertySub])
    def test_doc_write_then_replace_undocumented_getter(self, cls):
        def getter(obj):
            return obj

        def replacement(obj):
            """replacement doc"""
            return obj

        def fn():
            prop = cls(getter)
            prop.__doc__ = "updated doc"
            return prop.getter(replacement).__doc__

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(), fn())

    @parametrize("cls", [property, PropertySub])
    def test_doc_write_then_getter(self, cls):
        def getter(obj):
            """original getter"""
            return obj + 1

        def replacement(obj):
            """replacement getter"""
            return obj + 2

        def fn(x):
            prop = cls(getter, doc="explicit doc")
            prop.__doc__ = "updated doc"
            copied = prop.getter(replacement)
            return copied.__get__(x), copied.__doc__

        x = torch.ones(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))

    def test_non_property_spoofing_class(self):
        class FakeProperty:
            def __init__(self):
                self.offset = 3

            @property
            def __class__(self):
                return property

        obj = FakeProperty()

        self.assertIsInstance(obj, property)
        self.assertIs(type(obj), FakeProperty)

        def fn(x, obj):
            return x + obj.offset, obj

        x = torch.ones(2)
        counter = CompileCounter()

        opt_fn = torch.compile(
            fn, backend=counter, fullgraph=True
        )

        result, returned_obj = opt_fn(x, obj)

        self.assertEqual(result, x + 3)
        self.assertIs(returned_obj, obj)
        self.assertEqual(counter.frame_count, 1)

    def test_property_subclass_graph_break(self):
        class Sub(property):
            def __init__(self, getter, events):
                super().__init__(getter)
                events.append("init")
                self.tag = 7

        def fn(x, events):
            p = Sub(lambda obj: obj + 2, events)
            alias = p
            before = p.__get__(x)

            torch._dynamo.graph_break()

            after = p.__get__(x)
            return before, after, p, alias

        x = torch.ones(2)
        events = []
        counter = CompileCounter()

        opt_fn = torch.compile(
            fn, backend=counter, fullgraph=False
        )

        before, after, p, alias = opt_fn(x, events)

        self.assertEqual(before, x + 2)
        self.assertEqual(after, x + 2)
        self.assertIs(type(p), Sub)
        self.assertIs(p, alias)
        self.assertEqual(p.tag, 7)
        self.assertEqual(events, ["init"])
        self.assertGreaterEqual(counter.frame_count, 2)


if __name__ == "__main__":
    run_tests()
