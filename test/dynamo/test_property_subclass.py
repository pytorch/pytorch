# Owner(s): ["module: dynamo"]

"""Regression tests for TorchDynamo property subclass support."""

import sys
import unittest

import torch
import torch._dynamo
import torch._dynamo.test_case
from torch._dynamo.test_case import run_tests
from torch._dynamo.testing import CompileCounter
from torch.testing._internal.common_device_type import instantiate_device_type_tests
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
            inst_doc = PropertySub(None, None, None, "issue 41287 is fixed").__doc__
            return cls_doc, inst_doc

        expected_cls_doc = "This is a subclass of property"
        expected_inst_doc = (
            expected_cls_doc if sys.version_info < (3, 12) else "issue 41287 is fixed"
        )

        expected = (expected_cls_doc, expected_inst_doc)
        self.assertEqual(fn(), expected)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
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
        sys.version_info < (3, 12), "Requires Python 3.12 property semantics"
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
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), (x + 2) * 3)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(opt_fn(x + 1), fn(x + 1))

    def test_property_new_nonconstant_class(self):
        def fn(x):
            return property.__new__(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "property.__new__ with non-constant class argument",
        ):
            opt_fn(torch.ones(2))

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
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)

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

        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)

        result, returned_obj = opt_fn(x, obj)

        self.assertEqual(result, x + 3)
        self.assertIs(returned_obj, obj)
        self.assertEqual(counter.frame_count, 1)

    @parametrize("skip_init", [False, True])
    def test_copy_uninitialized_property_subclass(self, skip_init):
        class Sub(property):
            def __init__(self, *args, **kwargs):
                if not skip_init:
                    super().__init__(*args, **kwargs)

        def replacement(obj):
            """replacement doc"""
            return obj + 2

        def fn(x):
            prop = Sub() if skip_init else property.__new__(Sub)
            copied = prop.getter(replacement)
            return (
                x + 1,
                type(copied) is Sub,
                copied.fget is replacement,
                copied.fset,
                copied.fdel,
                copied.__doc__,
            )

        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        for value in (1.0, 2.0):
            x = torch.full((2,), value)
            self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(counter.frame_count, 1)

    @parametrize("construct", [False, True])
    def test_property_subclass_context_manager_priority(self, construct):
        class Sub(property):
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

        class Holder:
            def __init__(self, value):
                self.value = value

            @Sub
            def item(self):
                return self.value + 2

        def fn(x):
            if construct:
                prop = Sub(lambda obj: obj + 2)
                return prop.__get__(x)
            return Holder(x).item

        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        for value in (1.0, 2.0):
            x = torch.full((2,), value)
            self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(counter.frame_count, 1)

    @unittest.skipIf(sys.flags.optimize >= 2, "Requires docstrings")
    @parametrize("escape", [False, True])
    def test_property_custom_setattr_fallback(self, escape):
        events = []

        class Sub(property):
            def __setattr__(self, name, value):
                if name == "__doc__":
                    events.append((name, value))
                    value = "changed: " + value
                super().__setattr__(name, value)

        def getter(obj):
            """getter doc"""
            return obj + 2

        def fn(x):
            prop = Sub(getter)
            return x + 1, prop.__doc__, prop if escape else None

        x = torch.ones(2)
        expected_result, expected_doc, _ = fn(x)
        expected_events = list(events)
        self.assertEqual(expected_events, [("__doc__", "getter doc")])
        self.assertEqual(expected_doc, "changed: getter doc")
        events.clear()

        opt_fn = torch.compile(fn, backend="eager", fullgraph=False)
        for _ in range(2):
            result, doc, prop = opt_fn(x)
            self.assertEqual(result, expected_result)
            self.assertEqual(doc, expected_doc)
            self.assertEqual(events, expected_events)
            if escape:
                self.assertIs(type(prop), Sub)
                self.assertEqual(prop.__doc__, expected_doc)
                self.assertEqual(prop.__get__(x), x + 2)
            else:
                self.assertIsNone(prop)
            events.clear()

    def test_property_custom_setattr_fullgraph(self):
        events = []

        class Sub(property):
            def __setattr__(self, name, value):
                events.append(name)
                super().__setattr__(name, value)

        def getter(obj):
            """getter doc"""
            return obj

        def fn(x):
            prop = Sub(getter)
            return x + 1, prop

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "property subclass with custom __setattr__"
        ):
            opt_fn(torch.ones(2))
        self.assertEqual(events, [])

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
        counter = CompileCounter()

        opt_fn = torch.compile(fn, backend=counter, fullgraph=False)

        previous = None
        for _ in range(2):
            expected_events = []
            expected_before, expected_after, _, _ = fn(x, expected_events)
            events = []
            before, after, p, alias = opt_fn(x, events)

            self.assertEqual(before, expected_before)
            self.assertEqual(after, expected_after)
            self.assertIs(type(p), Sub)
            self.assertIs(p, alias)
            self.assertIsNot(p, previous)
            self.assertEqual(p.tag, 7)
            self.assertEqual(p.__get__(x), x + 2)
            self.assertEqual(events, expected_events)
            self.assertEqual(events, ["init"])
            self.assertEqual(counter.frame_count, 2)
            previous = p


class PropertySubclassDispatchTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("cls", [property, PropertySub])
    @parametrize(
        "args,kwargs",
        [
            ((), {"x": None}),
            ((), {"fgett": None}),
            ((), {"fget": None, "fset": None, "fdel": None, "doc": None, "x": None}),
            ((None,) * 5, {}),
            ((None,) * 4, {"x": None}),
            ((None,), {"fget": None}),
            ((None,), {"x": None, "fget": None}),
            ((None,), {"fget": None, "x": None}),
            ((None, None), {"fset": None, "fget": None}),
        ],
    )
    def test_constructor_argument_errors(self, device, cls, args, kwargs):
        def fn(x):
            try:
                cls(*args, **kwargs)
            except TypeError as exc:
                return x + 1, type(exc), str(exc)
            return x + 1, None, None

        x = torch.ones(2, device=device)
        expected = fn(x)
        self.assertIs(expected[1], TypeError)
        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        self.assertEqual(opt_fn(x), expected)
        self.assertEqual(opt_fn(x), expected)
        self.assertEqual(counter.frame_count, 1)

    @parametrize("cls", [property, PropertySub])
    @parametrize("positional_count", [0, 1, 2, 3, 4])
    def test_constructor_argument_binding(self, device, cls, positional_count):
        def getter(obj):
            return obj + 2

        def setter(obj, value):
            pass

        def deleter(obj):
            pass

        values = (getter, setter, deleter, "explicit doc")
        names = ("fget", "fset", "fdel", "doc")
        args = values[:positional_count]
        kwargs = dict(zip(names[positional_count:], values[positional_count:]))

        def fn(x):
            prop = cls(*args, **kwargs)
            return prop.__get__(x), prop.fget, prop.fset, prop.fdel, prop.__doc__

        x = torch.ones(2, device=device)
        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(counter.frame_count, 1)

    @parametrize("cls", [property, PropertySub])
    @parametrize("method", ["getter", "setter", "deleter"])
    def test_existing_property_copy_fallback(self, device, cls, method):
        def getter(obj):
            return obj + 2

        def replacement(obj):
            return obj + 3

        def fn(x, prop):
            copied = getattr(prop, method)(replacement)
            return x + 1, copied

        x = torch.ones(2, device=device)
        prop = cls(getter)
        expected, expected_prop = fn(x, prop)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Copying an existing property"
        ) as error:
            opt_fn(x, prop)
        message = str(error.exception)
        self.assertIn(f"property.{method} on an existing property", message)
        self.assertIn("gb3143.html", message)

        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=False)
        for _ in range(2):
            result, copied = opt_fn(x, prop)
            self.assertEqual(result, expected)
            self.assertIs(type(copied), cls)
            self.assertIs(copied.fget, expected_prop.fget)
            self.assertIs(copied.fset, expected_prop.fset)
            self.assertIs(copied.fdel, expected_prop.fdel)
            self.assertEqual(copied.__doc__, expected_prop.__doc__)
        self.assertEqual(counter.frame_count, 1)

    @parametrize("explicit_init", [False, True])
    def test_multilevel_initialization(self, device, explicit_init):
        class Parent(property):
            def __new__(cls, getter, events):
                events.append("new")
                return super().__new__(cls)

            def __init__(self, getter, events):
                events.append("parent init")
                if explicit_init:
                    property.__init__(self, getter)
                else:
                    super().__init__(getter)

        class Child(Parent):
            def __init__(self, getter, events):
                events.append("child init")
                super().__init__(getter, events)

        def fn(x, events):
            prop = Child(lambda obj: obj + 2, events)
            return prop.__get__(x), prop

        x = torch.ones(2, device=device)
        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        for _ in range(2):
            expected_events = []
            expected, _ = fn(x, expected_events)
            events = []
            result, prop = opt_fn(x, events)
            self.assertEqual(result, expected)
            self.assertEqual(events, expected_events)
            self.assertEqual(events, ["new", "child init", "parent init"])
            self.assertIs(type(prop), Child)
            self.assertEqual(prop.__get__(x), expected)
        self.assertEqual(counter.frame_count, 1)

    @parametrize("explicit_getter", [False, True])
    def test_overridden_getter(self, device, explicit_getter):
        class Sub(property):
            def getter(self, fn):
                return super().getter(lambda obj: fn(obj) + 3)

        def replacement(obj):
            return obj + 2

        def fn(x):
            prop = Sub(lambda obj: obj)
            if explicit_getter:
                prop = property.getter(prop, replacement)
            else:
                prop = prop.getter(replacement)
            return prop.__get__(x), prop

        x = torch.ones(2, device=device)
        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        for _ in range(2):
            expected, _ = fn(x)
            result, prop = opt_fn(x)
            self.assertEqual(result, expected)
            self.assertIs(type(prop), Sub)
            self.assertEqual(prop.__get__(x), expected)
        self.assertEqual(counter.frame_count, 1)

    def test_member_override_invalidation(self, device):
        class Sub(property):
            pass

        def getter(obj):
            return obj + 2

        def replacement(obj):
            return obj + 3

        class Override:
            def __get__(self, obj, owner=None):
                return replacement

        def fn(x, prop):
            return prop.fget(x)

        x = torch.ones(2, device=device)
        prop = Sub(getter)
        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        self.assertEqual(opt_fn(x, prop), fn(x, prop))
        self.assertEqual(opt_fn(x, prop), fn(x, prop))
        self.assertEqual(counter.frame_count, 1)
        Sub.fget = Override()
        self.assertEqual(opt_fn(x, prop), fn(x, prop))
        self.assertEqual(opt_fn(x, prop), fn(x, prop))
        self.assertEqual(counter.frame_count, 2)
        del Sub.fget
        self.assertEqual(opt_fn(x, prop), fn(x, prop))
        self.assertEqual(counter.frame_count, 2)


class PropertyContextManagerTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("construct", [False, True])
    @parametrize("descriptor", [False, True])
    def test_property_context_manager(self, device, construct, descriptor):
        class Sub(property):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fn(x, prop):
            if construct:
                prop = Sub(getter)
            with prop as entered:
                return entered.__get__(x) if descriptor else x + 2

        def getter(obj):
            return obj + 2

        prop = Sub(getter)
        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        for value in (1.0, 2.0):
            x = torch.full((2,), value, device=device)
            self.assertEqual(opt_fn(x, prop), fn(x, prop))
        self.assertEqual(counter.frame_count, 1)

    @parametrize(
        "construct,copy_property", [(False, False), (True, False), (True, True)]
    )
    def test_property_context_manager_side_effects(
        self, device, construct, copy_property
    ):
        class Sub(property):
            def __init__(self, *args):
                super().__init__(*args)
                self.active = False

            def __enter__(self):
                self.events.append("enter")
                self.active = True
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                self.events.append(("exit", exc_type))
                self.active = False
                return False

        def getter(obj):
            return obj + 2

        def replacement(obj):
            return obj + 3

        def fn(x, prop, events):
            if construct:
                prop = Sub(getter)
            if copy_property:
                prop = prop.getter(replacement)
            prop.events = events
            with prop as entered:
                events.append(("body", entered.active))
                result = entered.__get__(x)
            return result, prop, entered

        prop = Sub(getter)
        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        for value in (1.0, 2.0):
            x = torch.full((2,), value, device=device)
            expected_events = []
            expected, expected_prop, _ = fn(x, Sub(getter), expected_events)
            events = []
            result, returned, alias = opt_fn(x, prop, events)
            self.assertEqual(result, expected)
            self.assertEqual(events, expected_events)
            self.assertEqual(events, ["enter", ("body", True), ("exit", None)])
            self.assertIs(type(returned), Sub)
            self.assertIs(returned, alias)
            self.assertIs(returned.events, events)
            self.assertEqual(returned.active, expected_prop.active)
            self.assertEqual(returned.__get__(x), expected_prop.__get__(x))
            if not construct and not copy_property:
                self.assertIs(returned, prop)
        self.assertEqual(counter.frame_count, 1)

    @parametrize("suppress", [False, True])
    def test_property_context_manager_exception(self, device, suppress):
        class Sub(property):
            def __enter__(self):
                self.events.append("enter")
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                self.events.append(("exit", exc_type is ValueError, str(exc_value)))
                return suppress

        def fn(x, events):
            prop = Sub(lambda obj: obj + 2)
            prop.events = events
            try:
                with prop as entered:
                    x = entered.__get__(x)
                    raise ValueError("body error")
            except ValueError:
                events.append("caught")
                x = x + 3
            return x

        x = torch.ones(2, device=device)
        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        for _ in range(2):
            expected_events = []
            expected = fn(x, expected_events)
            events = []
            self.assertEqual(opt_fn(x, events), expected)
            self.assertEqual(events, expected_events)
        self.assertEqual(counter.frame_count, 1)

    @parametrize("construct", [False, True])
    @parametrize("where", ["before", "body", "enter", "exit"])
    def test_property_context_manager_graph_break(self, device, construct, where):
        class Sub(property):
            def __enter__(self):
                self.events.append("enter")
                if where == "enter":
                    torch._dynamo.graph_break()
                return self

            def __exit__(self, *args):
                self.events.append("exit")
                if where == "exit":
                    torch._dynamo.graph_break()
                return False

        def getter(obj):
            return obj + 2

        def fn(x, prop, events):
            if construct:
                prop = Sub(getter)
            prop.events = events
            x = x + 1
            if where == "before":
                torch._dynamo.graph_break()
            with prop as entered:
                x = entered.__get__(x)
                if where == "body":
                    torch._dynamo.graph_break()
                events.append("body")
                x = x + 3
            return x, prop

        x = torch.ones(2, device=device)
        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=False)
        for _ in range(2):
            expected_events = []
            expected, _ = fn(x, Sub(getter), expected_events)
            events = []
            prop = Sub(getter)
            result, returned = opt_fn(x, prop, events)
            self.assertEqual(result, expected)
            self.assertEqual(events, expected_events)
            self.assertEqual(events, ["enter", "body", "exit"])
            self.assertIs(type(returned), Sub)
            self.assertIs(returned.events, events)
            self.assertEqual(returned.__get__(x), getter(x))
            if not construct:
                self.assertIs(returned, prop)
        if where == "before":
            self.assertEqual(counter.frame_count, 2)

    @parametrize("construct", [False, True])
    def test_property_context_manager_unsupported_methods(self, device, construct):
        events = []

        class Sub(property):
            @staticmethod
            def __enter__():
                events.append("enter")
                return 2

            @staticmethod
            def __exit__(*args):
                events.append("exit")
                return False

        def fn(x, prop):
            if construct:
                prop = Sub()
            with prop as value:
                return x + value

        x = torch.ones(2, device=device)
        prop = Sub()
        expected = fn(x, prop)
        expected_events = list(events)
        events.clear()
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Unsupported context manager"
        ):
            opt_fn(x, prop)
        self.assertEqual(events, [])
        opt_fn = torch.compile(fn, backend="eager", fullgraph=False)
        for _ in range(2):
            self.assertEqual(opt_fn(x, prop), expected)
            self.assertEqual(events, expected_events)
            events.clear()

    @parametrize("construct", [False, True])
    def test_property_context_manager_class_spoof(self, device, construct):
        class Sub(property):
            @property
            def __class__(self):
                return property

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def getter(obj):
            return obj + 2

        def fn(x, prop):
            if construct:
                prop = Sub(getter)
            with prop as entered:
                return entered.__get__(x), type(entered) is Sub

        x = torch.ones(2, device=device)
        prop = Sub(getter)
        counter = CompileCounter()
        opt_fn = torch.compile(fn, backend=counter, fullgraph=True)
        self.assertEqual(opt_fn(x, prop), fn(x, prop))
        self.assertEqual(counter.frame_count, 1)

    def test_property_context_manager_sourceless(self, device):
        class Sub(property):
            def __enter__(self):
                self.entered += 1
                return self

            def __exit__(self, *args):
                self.exited += 1
                return False

        def make_method(prop):
            def method(self, x):
                with prop as entered:
                    return entered.__get__(x)

            return method

        prop = Sub(lambda obj: obj + 2)
        prop.entered = prop.exited = 0

        class Holder:
            method = make_method(prop)

        def fn(x):
            return Holder().method(x)

        x = torch.ones(2, device=device)
        expected = fn(x)
        self.assertEqual((prop.entered, prop.exited), (1, 1))
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Unsupported context manager"
        ):
            opt_fn(x)
        self.assertEqual((prop.entered, prop.exited), (1, 1))
        opt_fn = torch.compile(fn, backend="eager", fullgraph=False)
        for count in (2, 3):
            self.assertEqual(opt_fn(x), expected)
            self.assertEqual((prop.entered, prop.exited), (count, count))


instantiate_device_type_tests(PropertySubclassDispatchTests, globals())
instantiate_device_type_tests(PropertyContextManagerTests, globals())


if __name__ == "__main__":
    run_tests()
