# Owner(s): ["module: dynamo"]
import contextlib
import importlib
import unittest

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch.testing._internal.common_utils import HardwareClassification


HAS_MSGSPEC = importlib.util.find_spec("msgspec")
if HAS_MSGSPEC:
    import msgspec


class IncByOne:
    def __init__(self, x):
        self.x = x + 1


class IncByTwo:
    def __init__(self, x):
        self.x = x + 2


class ReproClassTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self) -> None:
        super().setUp()
        try:
            from .utils import install_guard_manager_testing_hook
        except ImportError:
            from utils import install_guard_manager_testing_hook

        self.exit_stack = contextlib.ExitStack()
        self.exit_stack.enter_context(
            install_guard_manager_testing_hook(self.guard_manager_clone_hook_fn)
        )

    def tearDown(self) -> None:
        self.exit_stack.close()
        super().tearDown()

    def guard_manager_clone_hook_fn(self, guard_manager_wrapper, f_locals, builder):
        root = guard_manager_wrapper.root
        cloned_root = root.clone_manager(lambda x: True)
        cloned_wrapper = torch._dynamo.guards.GuardManagerWrapper(cloned_root)
        self.assertEqual(str(guard_manager_wrapper), str(cloned_wrapper))
        self.assertTrue(cloned_root.check(f_locals))
        if guard_manager_wrapper.diff_guard_root:
            self.assertTrue(guard_manager_wrapper.diff_guard_root.check(f_locals))

    def test_metaclass_descriptor(self):
        class Meta(type):
            def __neg__(cls):
                return 999

        class Base(metaclass=Meta):
            # Alias int's unary __neg__ slot wrapper into this class's dict under a
            # different name. __objclass__ == int, __name__ == '__neg__', but looked
            # up on Base, whose metaclass separately defines __neg__.
            sneaky = int.__neg__

        def fn(x):
            if Base.sneaky.__objclass__ is not int:
                raise AssertionError("Base.sneaky.__objclass__ is not int")

            n = x.size(0)  # symint under dynamic shapes -> NOT a compile-time constant
            # CPython: Base.sneaky is the unbound int.__neg__ wrapper_descriptor,
            # so this is int.__neg__(n) == -n.
            r = Base.sneaky(n)
            return x + r

        x = torch.zeros(7)
        opt = torch.compile(fn, backend="eager", fullgraph=True, dynamic=True)
        self.assertEqual(opt(x)[0].item(), -7)

    def test_issue111522(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x, y):
            return x + y.a

        class A:
            a = 2

        self.assertEqual(f(torch.zeros(2), A()), torch.full([2], 2.0))

        del A.a

        # graph break on missing attr
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            f(torch.zeros(2), A())

    def test_delattr(self):
        class MyObj:
            def __init__(self, a, b):
                self.a = a
                self.b = b

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x, obj):
            del obj.a
            obj.c = x + 1
            del obj.c
            tmp = MyObj(x + 2, x + 3)
            del tmp.b
            if hasattr(obj, "a"):
                return x + 1
            return tmp

        x = torch.zeros([])
        obj1 = MyObj(x, x)
        obj2 = fn(x, obj1)
        self.assertFalse(hasattr(obj1, "a"))
        self.assertFalse(hasattr(obj1, "c"))
        self.assertFalse(hasattr(obj2, "b"))
        self.assertEqual(obj1.b.item(), 0)
        self.assertEqual(obj2.a.item(), 2)

    def test_delattr_return(self):
        class MyObject:
            def __init__(self, val):
                self.val = val
                self.deletion_attempted = False

            def __delattr__(self, attr):
                if attr == "val":
                    self.deletion_attempted = True
                else:
                    super().__delattr__(attr)

        @torch.compile(fullgraph=True, backend="eager")
        def test_delattr(input_tensor):
            instance_a = MyObject(1)
            instance_b = MyObject(2)
            del instance_a.val
            del instance_b.val
            exists_a = hasattr(instance_a, "val")
            exists_b = hasattr(instance_b, "val")
            deletion_attempted_a = instance_a.deletion_attempted
            deletion_attempted_b = instance_b.deletion_attempted
            return (
                input_tensor + 1,
                exists_a,
                exists_b,
                deletion_attempted_a,
                deletion_attempted_b,
            )

        result = test_delattr(torch.ones(1))
        self.assertEqual(result[0], torch.tensor([2.0]))
        self.assertEqual(result[1:], (True, True, True, True))

    def test_delattr_raises(self):
        class MyObj:
            def __init__(self, a, b):
                self.a = a
                self.b = b

        @torch.compile(backend="eager")
        def fn(x, obj):
            del obj.a
            x = x + 1
            obj.a  # will raise
            return x

        x = torch.zeros([])
        obj1 = MyObj(x, x)
        self.assertRaises(AttributeError, lambda: fn(x, obj1))

    def test_user_defined_object_callable(self):
        # https://github.com/pytorch/pytorch/issues/114019
        class MyCallable:
            def __call__(self, x):
                return x + 1

        def fn(x):
            # Create in graph - will not have source
            return MyCallable()(x)

        fn_opt = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn_opt(torch.zeros(1)), fn(torch.zeros(1)))

    def test_udf_classes_reconstruction(self):
        def fn(x):
            o = T(5)
            return o.x + x

        opt_fn = torch.compile(fn, backend="eager")
        T = IncByOne

        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))

        # This should recompile
        T = IncByTwo
        self.assertEqual(fn(x), opt_fn(x))

    def test_super_in_staticmethod(self):
        class A:
            @staticmethod
            def foo():
                return super().__init__()

        def fn(obj):
            return obj.foo()

        obj = A()

        with self.assertRaisesRegex(RuntimeError, r"super\(\)"):
            fn(obj)

        with self.assertRaisesRegex(RuntimeError, r"super\(\)"):
            torch.compile(backend="eager")(fn)(obj)

    def test_super_staticmethod(self):
        class Parent:
            @staticmethod
            def greet():
                return 5

        class Child(Parent):
            @staticmethod
            def greet(x):
                return x * super(Child, Child).greet()

        child = Child()

        def fn(x):
            return child.greet(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(4)
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_super_classmethod(self):
        class Parent:
            @classmethod
            def greet(cls):
                if cls == Parent:
                    return 4
                if cls == Child:
                    return 3
                if cls == GrandChild:
                    return 5
                return 2

        class Child(Parent):
            def greet(self, x):
                return x * super().greet()

        class GrandChild(Child):
            pass

        grand_child = GrandChild()

        def fn(x):
            return grand_child.greet(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(4)
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_super_classmethod_inheritance(self):
        class GrandParent:
            @classmethod
            def greet(cls, x):
                return cls.A * x

        class Parent(GrandParent):
            @classmethod
            def greet(cls, x):
                return super().greet(x)

        class Child(Parent):
            A = 5

            @classmethod
            def greet(cls, x):
                return super().greet(x)

        child = Child()

        def fn(x):
            return child.greet(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(4)
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_super_classmethod_from_instance_created_in_graph(self):
        # super().cm() from an instance method, on an object built in the
        # graph: the classmethod resolved through super() has no source.
        class Parent:
            @classmethod
            def cm(cls, x):
                return cls.__name__, x + 1

        class Child(Parent):
            def cm(self, x):
                return super().cm(x)

        def fn(x):
            return Child().cm(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(4)
        self.assertEqual(opt_fn(x), fn(x))

    def test_super_missing_attribute_raises(self):
        class Parent:
            pass

        class Child(Parent):
            # super() starts after Child, so this does not satisfy super().msg.
            msg = "child"

            def read(self):
                try:
                    return super().msg
                except AttributeError as e:
                    return str(e), e.name

        def fn(x, c):
            return x + 1, c.read()

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.ones(1)
        self.assertEqual(opt_fn(x, Child()), fn(x, Child()))
        Parent.msg = "parent"
        self.assertEqual(opt_fn(x, Child()), (x + 1, "parent"))
        self.assertEqual(cnt.frame_count, 2)

    def test_super_falsy_attribute(self):
        # A base class attribute that is falsy is still found by the MRO walk.
        class Parent:
            flag = 0
            empty = None

        class Child(Parent):
            def read(self):
                return super().flag, super().empty

        def fn(x, c):
            return x + 1, c.read(), Child().read()

        args = (torch.ones(1), Child())
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(*args), fn(*args))

    def test_super_classmethod_plain_function(self):
        class Parent:
            def greet(*args):
                return len(args)

        class Child(Parent):
            @classmethod
            def greet(cls, x):
                return x + super().greet()

        def fn(x):
            return Child.greet(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(4)
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_super_metaclass_method(self):
        class MetaBase(type):
            def plain(*args):
                return len(args)

            @staticmethod
            def static(*args):
                return len(args)

        class Meta(MetaBase):
            def plain(cls):
                return super().plain()

            def static(cls):
                return super().static()

        class A(metaclass=Meta):
            pass

        def fn(x):
            return x + A.plain() * 10 + A.static()

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(4)
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_super_diamond(self):
        class A:
            def __init__(self):
                super().__init__()
                self.a = 5

        class Nothing:
            pass

        class B(Nothing, A):
            def __init__(self):
                super().__init__()
                self.b = 10

            def run(self, x):
                return self.a * self.b * x

        def fn(x):
            b = B()
            return b.run(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_classmethod_with_slots(self):
        class Mock:
            __slots__ = ("_a",)

            def __init__(self):
                self._a = 2

            @classmethod
            def _m(cls):
                return 3

            def run(self, x):
                return torch.sin(x) * self._a * self._m()

        def fn(x):
            mock = Mock()
            return mock.run(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))

    def test_hasattr_builtin(self):
        class MyClass:
            foo: int = 1

        def func(x, m):
            if getattr(type(m), "foo", 0):
                return x + MyClass.foo
            return x

        opt_func = torch.compile(func, backend="eager", fullgraph=True)
        m = MyClass()
        x = torch.zeros(())
        self.assertEqual(func(x, m), opt_func(x, m))
        self.assertEqual(func(x, 0), opt_func(x, 0))

    def test_staticmethod_allow_in_graph(self):
        class MyClass:
            i = 3

            @staticmethod
            def foo_inner(x):
                return torch.mul(x, MyClass.i)

            # if dynamo inlines with fullgraph, will error
            # verify that dynamo doesn't inline
            @staticmethod
            @torch._dynamo.allow_in_graph
            def foo1(x):
                torch._dynamo.graph_break()
                return MyClass.foo_inner(x)

        @torch.compile(backend="eager", fullgraph=True)
        def f_bad(x):
            return MyClass.foo1(x)

        f_bad(torch.ones(2, 2))

    @unittest.skipIf(not HAS_MSGSPEC, "missing msgspec package")
    def test_c_defined_metaclass(self):
        class User(msgspec.Struct):
            """A new type describing a User"""

            name: str
            value: int

        def fn(x):
            u = User("alice", 10)
            return x * u.value

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager")
        self.assertEqual(fn(x), opt_fn(x))

    def test_property_setter_with_dict_get_176608(self):
        """
        Test that property setters work correctly with __dict__.get() in compiled functions.
        Regression test for https://github.com/pytorch/pytorch/issues/176608
        """
        from torch.compiler import disable

        class Container:
            def __init__(self):
                self._len_value = 0

            @property
            def _len(self):
                # Using __dict__.get instead of self._len_value triggers the bug
                return self.__dict__.get("_len_value", 0)

            @_len.setter
            def _len(self, value):
                self._len_value = value

            def add(self, n):
                self._len = self._len + n

            @disable()
            def __len__(self):
                return self._len

        c = Container()

        @torch.compile(backend="eager")
        def f(x):
            c.add(x.shape[0])  # mutates c._len_value via property setter
            return len(c)  # reads c._len via property getter -> __dict__.get

        result = f(torch.randn(5))
        self.assertEqual(result, 5)

    @unittest.expectedFailure
    def test_method_dunder_dict_setitem(self):
        # Reproducer for: getattr(obj, method_name).__dict__['key'] = value
        # method.__dict__ is handled specially by CPython at C level (no
        # tp_dictoffset, no Python-visible descriptor), which caused
        # object.__getattribute__(method, "__dict__") to raise AttributeError.

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            getattr(self, self._testMethodName).__dict__["slow_test"] = True
            return x.sin()

        x = torch.randn(2)
        _ = fn(x)
        self.assertTrue(getattr(self, self._testMethodName).__dict__.get("slow_test"))

    def test_udf_class_source(self):
        class Foo:
            pass

        def fn(x):
            foo = Foo()
            bar = type(foo)()  # noqa: F841
            return torch.cos(x)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
