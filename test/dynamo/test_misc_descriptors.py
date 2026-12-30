# Owner(s): ["module: dynamo"]
import collections
import collections.abc

import torch
import torch._dynamo.testing
import torch._inductor.test_case
from torch._dynamo.exc import Unsupported
from torch._dynamo.testing import same
from torch.testing._internal.common_utils import HardwareClassification


class DescriptorTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_user_getattr1(self):
        class MyConfig(dict):
            def __getattr__(self, name):
                return self[name]

        def fn(cfg, x, y):
            return x + y + cfg.offset

        x = torch.randn(10)
        cfg = MyConfig(offset=5)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        self.assertTrue(same(opt_fn(cfg, x, x), 2 * x + 5))
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 2)

    def test_user_getattr2(self):
        class MyConfig:
            defined_on_class = 1

            def __init__(self) -> None:
                self.defined_on_object = 2

            def __getattr__(self, name):
                return 3

        def fn(cfg, x):
            return x + cfg.defined_on_class - cfg.defined_on_object + cfg.not_defined

        x = torch.randn(10)
        cfg = MyConfig()
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        self.assertTrue(same(opt_fn(cfg, x), x + 1 - 2 + 3))
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 3)

    def test_set_descriptor(self):
        class Field:
            def __set__(self, obj, value):
                obj.__dict__["field"] += value * 2

        class Foo:
            field = Field()

            def __init__(self):
                self.__dict__["field"] = 0

        def fn(x, foo):
            foo.field = 10
            return x + foo.field

        opt_fn = torch.compile(fn, fullgraph=True, backend="eager")
        x = torch.zeros(2)
        foo1, foo2 = Foo(), Foo()

        ref = fn(x, foo1)
        res = opt_fn(x, foo2)
        self.assertEqual(ref, res)
        self.assertEqual(foo1.field, foo2.field)

    def test_member_descriptor_set_delete_slot(self):
        # member_descriptor (a __slots__ field) exposes __set__/__delete__ via
        # the shared tp_descr_set slot; explicit calls should trace.
        class Slotted:
            __slots__ = ("a",)

        def set_fn(x):
            o = Slotted()
            type(o).a.__set__(o, 9)
            return x + o.a

        def del_fn(x):
            o = Slotted()
            o.a = 4
            type(o).a.__delete__(o)
            return x + (0 if hasattr(o, "a") else 100)

        for fn in (set_fn, del_fn):
            opt_fn = torch.compile(fn, fullgraph=True, backend="eager")
            self.assertEqual(opt_fn(torch.zeros(2)), fn(torch.zeros(2)))

    def test_member_descriptor_delete_c_member(self):
        # OSError.strerror is a T_OBJECT member: del clears it, reads give None.
        def fn():
            e = OSError(1, "x")
            OSError.__dict__["strerror"].__delete__(e)
            return e

        with self.assertRaisesRegex(Unsupported, "Delete of an unmodeled C member"):
            torch.compile(fn, backend="eager", fullgraph=True)()
        self.assertIsNone(torch.compile(fn, backend="eager")().strerror)

    def test_property_without_name_no_setter(self):
        class C:
            pass

        C.x = property()

        def fn(t):
            try:
                C().x = 1
            except AttributeError as e:
                return t + 1, str(e)

        t = torch.zeros(1)
        res = torch.compile(fn, backend="eager", fullgraph=True)(t)
        self.assertEqual(res, fn(t))

    def test_tuplegetter_readonly_slot(self):
        # namedtuple field accessors are read-only; __set__/__delete__ raise
        # AttributeError through the tp_descr_set slot.
        P = collections.namedtuple("P", ["x", "y"])

        def fn(t):
            p = P(1, 2)
            try:
                type(p).x.__set__(p, 5)
                return t + 1
            except AttributeError as e:
                return t, str(e)

        opt_fn = torch.compile(fn, fullgraph=True, backend="eager")
        self.assertEqual(opt_fn(torch.zeros(2)), fn(torch.zeros(2)))

    def test_dict_with_descriptor(self):
        class MyDescriptor:
            def __get__(self, obj, objtype=None):
                if obj is None:
                    return self
                return obj.__dict__.get("_value", 0)

            def __set__(self, obj, value):
                obj.__dict__["_value"] = value

        class MyClass:
            prop = MyDescriptor()

            def __init__(self):
                self.prop = 42

        def fn(obj):
            obj.__dict__["extra"] = 99
            return obj.prop + obj.__dict__["extra"]

        opt_fn = torch.compile(fn, fullgraph=True, backend="eager")
        obj = MyClass()
        res = fn(obj)

        obj2 = MyClass()
        out = opt_fn(obj2)
        self.assertEqual(res, out)
        self.assertEqual(obj2.__dict__["_value"], 42)
        self.assertEqual(obj2.__dict__["extra"], 99)

    def test_dict_with_slots(self):
        class SlottedClass:
            __slots__ = ("x",)

            def __init__(self, x):
                self.x = x

        def fn(obj):
            # SlottedClass doesn't have __dict__, so this should fail or be handled
            return obj.x * 2

        opt_fn = torch.compile(fn, fullgraph=True, backend="eager")
        obj = SlottedClass(5)
        res = fn(obj)
        out = opt_fn(obj)
        self.assertEqual(res, out)

    def test_dict_with_slots_and_dict(self):
        class SlottedWithDict:
            __slots__ = ("x", "__dict__")

            def __init__(self, x):
                self.x = x

        def fn(obj):
            obj.__dict__["custom"] = 100
            return obj.x + obj.__dict__["custom"]

        opt_fn = torch.compile(fn, fullgraph=True, backend="eager")
        obj = SlottedWithDict(7)
        res = fn(obj)

        obj2 = SlottedWithDict(7)
        out = opt_fn(obj2)
        self.assertEqual(res, out)
        self.assertEqual(obj2.__dict__["custom"], 100)

    def test_dict_descriptor_interaction(self):
        class DescriptorWithDict:
            def __get__(self, obj, objtype=None):
                if obj is None:
                    return self
                return obj.__dict__.get("_internal", "default")

            def __set__(self, obj, value):
                obj.__dict__["_internal"] = f"desc_{value}"

        class MyClass:
            desc = DescriptorWithDict()

            def __init__(self):
                pass

        def fn(obj):
            obj.desc = "hello"
            obj.__dict__["_internal"] = "direct"
            return obj.desc

        opt_fn = torch.compile(fn, fullgraph=True, backend="eager")
        obj = MyClass()
        ref = fn(obj)

        obj2 = MyClass()
        out = opt_fn(obj2)
        self.assertEqual(ref, out)
        self.assertEqual(out, "direct")

    def test_get_attr_function(self):
        def fn(g, x):
            return g(x)

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        g = torch.Tensor.shape.__get__

        res = opt_fn(g, torch.ones(2, 2))
        exp_res = fn(g, torch.ones(2, 2))
        self.assertEqual(res, exp_res)

    def test_user_getattribute(self):
        class MyObject:
            def __init__(self) -> None:
                self.custom_dict = {"a": torch.rand((2, 2))}
                self.my_number = 42

            def __getattribute__(self, name):
                custom_dict = super().__getattribute__("custom_dict")
                if name in custom_dict:
                    return custom_dict[name]
                return super().__getattribute__(name)

            def run(self, x):
                return self.my_number * x + self.a * x

        def fn(obj, x):
            return obj.run(x)

        obj = MyObject()
        x = torch.rand((2, 2))
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        self.assertTrue(same(opt_fn(obj, x), fn(obj, x)))

    def test_constant_getattr(self):
        # https://github.com/pytorch/pytorch/issues/97480
        def fn():
            return getattr(None, "arg", 3)

        cnt = torch._dynamo.testing.CompileCounter()
        optimized_fn = torch.compile(fn, backend=cnt)
        res = optimized_fn()
        self.assertTrue(same(res, 3))

    def test_user_property(self):
        class MyConfig:
            @property
            def prop5(self):
                return 5

        def fn(cfg, x, y):
            return x + y + cfg.prop5

        x = torch.randn(10)
        cfg = MyConfig()
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        self.assertTrue(same(opt_fn(cfg, x, x), 2 * x + 5))
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 2)

    def test_class_hasattr_sourceless_descriptor(self):
        """Test that hasattr on sourceless UserDefinedClassVariable does not graph break."""

        class FlagDescriptor:
            def __get__(self, instance, owner):
                if hasattr(owner, "flag"):
                    return 1
                return 0

        class WithFlag:
            flag = True
            prop = FlagDescriptor()

        class WithoutFlag:
            prop = FlagDescriptor()

        def fn(x, obj):
            return x + obj.prop

        compiled_fn = torch.compile(backend="eager", fullgraph=True)(fn)
        x = torch.randn(3)
        self.assertEqual(fn(x, WithFlag()), compiled_fn(x, WithFlag()))
        self.assertEqual(fn(x, WithoutFlag()), compiled_fn(x, WithoutFlag()))

    def test_descriptor(self):
        class lazy_property:
            def __init__(self, wrapped):
                self.wrapped = wrapped

            def __get__(self, instance, obj_type=None):
                value = self.wrapped(instance)
                setattr(instance, self.wrapped.__name__, value)
                return value

        class UserDefined:
            def __init__(self) -> None:
                self.a = 3

            @lazy_property
            def length(self):
                return 3

            def run(self, x):
                return x * self.length

        obj = UserDefined()

        def fn(x):
            return obj.run(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        # Opt_fn is deliberately called first to trigger the __get__ function.
        # Otherwise, the setattr removes the lazy property.
        ref = opt_fn(x)
        res = fn(x)
        self.assertEqual(ref, res)
        ref = opt_fn(x)
        res = fn(x)
        self.assertEqual(ref, res)

    def test_descriptor_side_effect(self):
        # This pattern (readonly descriptor but writable value in `__dict__`) is
        # from scipy `_make_tuple_bunch`:
        # https://github.com/scipy/scipy/blob/maintenance/1.9.x/scipy/_lib/_bunch.py#L32-L226
        def fget(obj):
            return obj.__dict__["field"]

        class MyClass:
            def __init__(self, n):
                self.__dict__["field"] = n

            field = property(fget)

        def fn(x):
            obj = MyClass(42)
            return x + obj.field, obj

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        ref_t, ref_obj = fn(x)
        res_t, res_obj = opt_fn(x)
        self.assertEqual(ref_t, res_t)
        self.assertEqual(ref_obj.field, res_obj.field)

    def test_data_descriptor_priority_over_instance_dict(self):
        # CPython: data descriptors on the type take priority over instance
        # dict values. Verify Dynamo follows this ordering.
        class Foo:
            @property
            def x(self):
                return 10

        foo = Foo()
        # Manually put a different value in the instance dict.
        # The property (data descriptor) should still win.
        foo.__dict__["x"] = 999

        def fn(t):
            return t + foo.x

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        t = torch.randn(4)
        ref = fn(t)
        res = opt_fn(t)
        self.assertEqual(ref, res)
        self.assertEqual(ref, t + 10)

    def test_instance_dict_priority_over_non_data_descriptor(self):
        # CPython: instance dict values take priority over non-data
        # descriptors (those with only __get__, no __set__/__delete__).
        class Desc:
            def __init__(self, val):
                self.val = val

            def __get__(self, obj, cls):
                return self.val * 100

        class Foo:
            x = Desc(7)

        foo = Foo()
        # Instance dict value should shadow the non-data descriptor.
        foo.__dict__["x"] = 10

        def fn(t):
            return t + foo.x

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        t = torch.randn(4)
        ref = fn(t)
        res = opt_fn(t)
        self.assertEqual(ref, res)
        # CPython: instance dict wins → foo.x is 10, not 700
        self.assertEqual(ref, t + 10)

    def test_user_defined_data_descriptor(self):
        # A user-defined data descriptor (has __get__ + __set__) on the type
        # should be invoked even when the same name exists in the instance dict.
        class ValidatedAttr:
            def __set_name__(self, owner, name):
                self.storage_name = "_" + name

            def __get__(self, obj, cls):
                if obj is None:
                    return self
                return getattr(obj, self.storage_name)

            def __set__(self, obj, value):
                setattr(obj, self.storage_name, value)

        class Foo:
            x = ValidatedAttr()

            def __init__(self, x):
                self.x = x

        foo = Foo(10)

        def fn(t):
            return t + foo.x

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        t = torch.randn(4)
        ref = fn(t)
        res = opt_fn(t)
        self.assertEqual(ref, res)
        self.assertEqual(ref, t + 10)

    def test_property_setter(self):
        class Box:
            def __init__(self, value):
                self._value = torch.tensor([value], dtype=torch.float32)

            @property
            def value(self):
                return self._value + 1

            @value.setter
            def value(self, new_value):
                self._value = new_value * 2

        def fn(b):
            b.value = 5
            return b.value

        b = Box(0)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        ref = fn(Box(0))
        res = opt_fn(b)
        self.assertEqual(ref, res)

    def test_property_setter_in_init(self):
        class Clamped:
            def __init__(self, val):
                self.val = val

            @property
            def val(self):
                return self._val

            @val.setter
            def val(self, v):
                self._val = torch.clamp(v, 0, 100)

        def fn(x):
            obj = Clamped(x)
            return obj.val

        x = torch.tensor([200.0])
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_property_isabstractmethod_raises(self):
        class NotBool:
            def __bool__(self):
                raise ValueError("truth-test failure")

        def accessor(*args):
            pass

        accessor.__isabstractmethod__ = NotBool()

        def fn(t, prop):
            try:
                prop.__isabstractmethod__
            except ValueError:
                return t + 1
            return t - 1

        for accessor_index in range(3):
            with self.subTest(accessor_index=accessor_index):
                accessors = [None, None, None]
                accessors[accessor_index] = accessor
                prop = property(*accessors)
                compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)

                for value in (0.0, 2.0):
                    t = torch.tensor(value)
                    self.assertEqual(fn(t, prop), t + 1)
                    self.assertEqual(compiled_fn(t, prop), t + 1)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
