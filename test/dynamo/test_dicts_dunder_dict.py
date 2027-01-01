# Owner(s): ["module: dynamo"]

import threading

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
import torch.nn
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class DunderDictTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_instance_dict_repr_uses_proxy(self):
        class Box:
            def __init__(self):
                self.a = "first"
                self.b = "second"

        def fn(x, obj):
            return x + 1, repr(obj.__dict__)

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        obj, x = Box(), torch.ones(1)
        for value in ("second", "third"):
            obj.b = value
            self.assertEqual(compiled(x, obj), fn(x, obj))
        self.assertEqual(counter.frame_count, 2)

    def test_dunder_dict_pop_deleted_key_in_hop(self):
        class Obj:
            def __init__(self):
                self.a = 1
                self.b = 2

        def fn(x, obj):
            del obj.a

            def body(x):
                return x + obj.__dict__.pop("a", 2)

            return torch.cond(x.sum() > 0, body, body, (x,))

        x = torch.ones(2)
        obj = Obj()
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, obj), x + 2
        )
        self.assertNotIn("a", obj.__dict__)

    def test_contains_dunder_dict(self):
        class UserDefined:
            def __init__(self) -> None:
                self.a = 3
                self.b = 5

            def run(self, x):
                if "a" in self.__dict__:
                    x = x * self.a
                if "b" in self.__dict__:
                    x = x * self.b
                self.c = 7
                if "c" in self.__dict__:
                    x = x * self.c
                return x * self.__dict__.get("a") * self.__dict__.get("z", 2)

        obj = UserDefined()

        def fn(x):
            return obj.run(x)

        x = torch.randn(4)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref, res)

    def test_len_dunder_dict_after_delete(self):
        # After deleting an attribute during tracing, len(obj.__dict__) must
        # reflect the deletion. The bug: SideEffectsProxyDict.__len__ returned
        # len(item_dict) + len(side_effects_table), double-counting deleted
        # entries and keys mutated from item_dict.
        class UserDefined:
            def __init__(self) -> None:
                self.a = 3
                self.b = 5

            def run(self, x):
                del self.a
                # len should be 1 (only b remains), not 3 (item_dict=2 + mutations=1)
                return x * len(self.__dict__)

        obj1 = UserDefined()
        obj2 = UserDefined()

        def fn(x, obj):
            return obj.run(x)

        x = torch.ones(2)
        ref = fn(x, obj1)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x, obj2)
        self.assertEqual(ref, res)

    def test_contains_module_dunder_dict(self):
        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.foo = 1
                self.bar = 2
                self.baz = 3

            def forward(self, x):
                if "foo" in self.__dict__:
                    return x * self.bar
                return x * self.baz

        mod = MyModule()
        x = torch.randn(10)
        opt_mod = torch.compile(mod, backend="eager", fullgraph=True)
        self.assertEqual(mod(x), opt_mod(x))

    def test_update_dunder_dict(self):
        class UserDefined:
            def run(self, x):
                self.__dict__["a"] = 10
                return x * self.a + self.__dict__["a"]

        obj1 = UserDefined()
        obj2 = UserDefined()

        def fn(x, obj):
            return obj.run(x)

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        ref = fn(x, obj1)
        res = opt_fn(x, obj2)
        self.assertEqual(ref, res)
        # Make sure only `a` is updated.
        self.assertEqual(obj1.__dict__, obj2.__dict__)

    def test_update_module_dunder_dict(self):
        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                self.__dict__["a"] = 10
                return x * self.a + self.__dict__["a"]

        mod = MyModule()
        x = torch.randn(10)
        opt_mod = torch.compile(mod, backend="eager", fullgraph=True)
        self.assertEqual(mod(x), opt_mod(x))

    def test_property_backed_by_dunder_dict(self):
        class Obj:
            def __init__(self, x):
                self.__dict__["x"] = x

            @property
            def x(self):
                return self.__dict__["x"]

        def fn(obj):
            return obj.x

        obj = Obj(3)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(obj), opt_fn(obj))

    def test_property_backed_by_dunder_dict_mutated(self):
        class Obj:
            def __init__(self, x):
                self.__dict__["x"] = x

            @property
            def x(self):
                return self.__dict__["x"]

            @x.setter
            def x(self, value):
                self.__dict__["x"] = value

        def fn(obj):
            a = obj.x
            obj.x = a + 1
            return obj.x

        obj = Obj(3)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(Obj(3)), opt_fn(obj))

    def test_property_backed_by_dunder_dict_pending_side_effects(self):
        class Obj:
            def __init__(self, x):
                self.__dict__["x"] = x

            @property
            def x(self):
                return self.__dict__["x"]

        def fn(obj):
            a = obj.__dict__["x"]
            obj.__dict__["x"] = a + 1
            return obj.__dict__["x"]

        obj = Obj(3)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(Obj(3)), opt_fn(obj))

    def test_dunder_dict_getitem_guard_recompiles(self):
        class Obj:
            def __init__(self):
                self.__dict__["x"] = 3

            @property
            def x(self):
                return 999

        def fn(obj, t):
            return t + obj.__dict__["x"]

        obj = Obj()
        t = torch.tensor(0.0)
        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        self.assertEqual(opt_fn(obj, t), torch.tensor(3.0))
        self.assertEqual(cnt.frame_count, 1)

        obj.__dict__["x"] = 5
        self.assertEqual(opt_fn(obj, t), torch.tensor(5.0))
        self.assertEqual(cnt.frame_count, 2)

    @parametrize("use_vars", [False, True])
    @parametrize("delete_attribute", [False, True])
    def test_dunder_dict_getitem_deleted(self, use_vars, delete_attribute):
        class Obj:
            pass

        def fn(x):
            obj = Obj()
            obj.a = 1
            if delete_attribute:
                del obj.a
            else:
                del obj.__dict__["a"]
            mapping = vars(obj) if use_vars else obj.__dict__
            try:
                mapping["a"]
            except KeyError:
                return x + 1
            return x - 1

        x = torch.ones(1)
        self.assertEqual(fn(x), x + 1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_dunder_dict_get_with_property(self):
        class Obj:
            def __init__(self, x):
                self.__dict__["x"] = x

            @property
            def x(self):
                return self.__dict__["x"]

        def fn(obj):
            return obj.__dict__.get("x")

        obj = Obj(3)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(obj), opt_fn(obj))

    def test_dunder_dict_getitem_tensor(self):
        class Obj:
            def __init__(self, x):
                self.__dict__["x"] = x

            @property
            def x(self):
                return self.__dict__["x"]

        def fn(obj):
            return obj.x + 1

        obj = Obj(torch.tensor(3.0))
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(obj), opt_fn(obj))


class DunderDictVariableTests(torch._dynamo.test_case.TestCase):
    """Tests for DunderDictVariable (object.__dict__ handling in Dynamo)"""

    hw_classification = HardwareClassification.GENERIC

    def test_dunder_dict_items_includes_mutations(self):
        """Test that __dict__.items() includes both original and mutated keys"""

        class MyClass:
            def __init__(self):
                self.a = 1
                self.b = 2

        @torch.compile(backend="eager", fullgraph=True)
        def fn(obj):
            obj.c = 3
            items = dict(obj.__dict__.items())
            return items

        obj = MyClass()
        result = fn(obj)
        self.assertEqual(result, {"a": 1, "b": 2, "c": 3})

    def test_dunder_dict_keys_includes_mutations(self):
        """Test that __dict__.keys() includes both original and mutated keys"""

        class MyClass:
            def __init__(self):
                self.a = 1
                self.b = 2

        @torch.compile(backend="eager", fullgraph=True)
        def fn(obj):
            obj.c = 3
            obj.d = 4
            keys = sorted(obj.__dict__.keys())
            return keys

        obj = MyClass()
        result = fn(obj)
        self.assertEqual(result, ["a", "b", "c", "d"])

    def test_dunder_dict_values_includes_mutations(self):
        """Test that __dict__.values() includes both original and mutated values"""

        class MyClass:
            def __init__(self):
                self.a = 1
                self.b = 2

        @torch.compile(backend="eager", fullgraph=True)
        def fn(obj):
            obj.c = 3
            values = sorted(obj.__dict__.values())
            return values

        obj = MyClass()
        result = fn(obj)
        self.assertEqual(result, [1, 2, 3])

    def test_dunder_dict_copy_does_not_alias_instance_dict(self):
        class MyClass:
            def __init__(self):
                self.y = 1

        @torch.compile(backend="eager", fullgraph=True)
        def fn(obj):
            obj.__dict__.copy()["x"] = 4
            return "x" in obj.__dict__, dict(obj.__dict__.items())

        obj = MyClass()
        has_x, live_dict = fn(obj)
        self.assertFalse(has_x)
        self.assertEqual(live_dict, {"y": 1})
        self.assertNotIn("x", obj.__dict__)

    def test_dunder_dict_comprehension_with_mutations(self):
        """Test dict comprehension over __dict__ with mutations (scheduler use case)"""

        class SimpleScheduler:
            def __init__(self):
                self.base_lrs = [0.1]
                self.last_epoch = 0

            def state_dict(self):
                state = dict(self.__dict__.items())
                return state

        @torch.compile(backend="eager", fullgraph=True)
        def fn(scheduler):
            scheduler.last_epoch = 5
            scheduler.new_attr = "test"
            return scheduler.state_dict()

        scheduler = SimpleScheduler()
        result = fn(scheduler)
        self.assertEqual(result["base_lrs"], [0.1])
        self.assertEqual(result["last_epoch"], 5)
        self.assertEqual(result["new_attr"], "test")

    def test_dunder_dict_multiple_mutations(self):
        """Test __dict__ operations with multiple mutations"""

        class MyClass:
            def __init__(self):
                self.x = 1

        @torch.compile(backend="eager", fullgraph=True)
        def fn(obj):
            obj.y = 2
            obj.z = 3
            obj.y = 20
            items = dict(obj.__dict__.items())
            keys = set(obj.__dict__.keys())
            return items, keys

        obj = MyClass()
        items, keys = fn(obj)
        self.assertEqual(items, {"x": 1, "y": 20, "z": 3})
        self.assertEqual(keys, {"x", "y", "z"})

    def test_dunder_dict_pop_reinsert_order(self):
        # CPython appends a re-inserted key at the end of the dict rather than
        # reusing its old slot. obj.__dict__ ordering is observable, so popping
        # then re-adding a key must move it to the end (mirrors
        # test_dict.DictTest.test_splittable_pop).
        class MyClass:
            pass

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            obj = MyClass()
            obj.x, obj.y, obj.z = 1, 2, 3
            d = obj.__dict__
            d.pop("y")
            d["y"] = 42
            return list(d), d["y"]

        keys, value = fn()
        self.assertEqual(keys, ["x", "z", "y"])
        self.assertEqual(value, 42)

    def test_dunder_dict_pop_reinsert_order_with_other_mutations(self):
        # Mutating other keys after a pop must not disturb their relative order;
        # only the re-inserted popped key moves to the end. Updating an existing
        # key keeps its slot, a brand-new key appends, and the reinserted key
        # lands last.
        class MyClass:
            pass

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            obj = MyClass()
            obj.a, obj.b, obj.c = 1, 2, 3
            d = obj.__dict__
            d.pop("b")  # a, c
            d["c"] = 30  # update existing -> stays in place: a, c
            d["e"] = 5  # new key -> appended: a, c, e
            d["b"] = 20  # reinsert popped -> end: a, c, e, b
            return list(d), dict(d)

        keys, value = fn()
        self.assertEqual(keys, ["a", "c", "e", "b"])
        self.assertEqual(value, {"a": 1, "c": 30, "e": 5, "b": 20})

    def test_dunder_dict_pop_missing_raises_keyerror(self):
        class MyClass:
            pass

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            obj = MyClass()
            obj.x = 1
            d = obj.__dict__
            d.pop("x")
            try:
                d.pop("x")
                raised = False
            except KeyError:
                raised = True
            return list(d), raised

        self.assertEqual(fn(), ([], True))

    def test_dunder_dict_pop_default(self):
        class MyClass:
            pass

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            obj = MyClass()
            obj.x = 1
            d = obj.__dict__
            return d.pop("missing", "fallback"), d.pop("x"), list(d)

        self.assertEqual(fn(), ("fallback", 1, []))

    def test_dunder_dict_items_iteration(self):
        """Test iterating over __dict__.items() with mutations"""

        class MyClass:
            def __init__(self):
                self.a = 1
                self.b = 2

        @torch.compile(backend="eager", fullgraph=True)
        def fn(obj):
            obj.c = 3
            result = []
            for k, v in obj.__dict__.items():
                result.append((k, v))
            return sorted(result)

        obj = MyClass()
        result = fn(obj)
        self.assertEqual(result, [("a", 1), ("b", 2), ("c", 3)])

    def test_method_dict_direct_fullgraph(self):
        """
        Regression test: Accessing __dict__ directly on UserMethodVariable.
        This should fail with: unsupported variable type for __dict__ access
        """

        class Foo:
            def bar(self):
                return 42

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            obj = Foo()
            # Access __dict__ on bound method - creates UserMethodVariable
            method = obj.bar
            d = method.__dict__
            return d

        # This should not raise Unsupported
        fn()

    def test_dunder_dict_non_str_key_setitem(self):
        # CPython's instance __dict__ accepts arbitrary hashable keys when set
        # via the mapping API; only attribute access via setattr requires str.
        # Mirrors test_dict.DictTest.test_object_set_item_single_instance_non_str_key.
        class Foo:
            pass

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            f = Foo()
            f.__dict__[1] = 1
            f.a = "a"
            return dict(f.__dict__), list(f.__dict__)

        d, keys = fn()
        self.assertEqual(d, {1: 1, "a": "a"})
        self.assertEqual(keys, [1, "a"])

    def test_dunder_dict_non_str_key_roundtrip(self):
        # Non-str instance-dict keys must read back and delete correctly.
        class Foo:
            pass

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            f = Foo()
            d = f.__dict__
            d[1] = 10
            d[2.5] = 20
            d[(3, 4)] = 30
            got = (d[1], d[2.5], d[(3, 4)])
            del d[2.5]
            return got, dict(d)

        got, d = fn()
        self.assertEqual(got, (10, 20, 30))
        self.assertEqual(d, {1: 10, (3, 4): 30})

    def test_dunder_dict_iteration_no_recompile_on_mutation(self):
        # DunderDictVariable.install_dict_keys_match_guard() is a deliberate
        # no-op: __dict__ mutations are already tracked via side effects, so
        # guarding on its keys would cause needless recompiles. tp_iter_impl
        # must route through that overridable hook (not install the guard
        # directly) so plain `for k in obj.__dict__` iteration respects it too.
        class Foo:
            pass

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts, fullgraph=True)
        def fn(obj, x):
            total = 0
            for _ in obj.__dict__:
                total += 1
            return x + total

        f = Foo()
        f.a, f.b = 1, 2
        x = torch.zeros(1)
        self.assertEqual(fn(f, x), x + 2)
        self.assertEqual(cnts.frame_count, 1)

        # Mutating __dict__'s shape between calls must not trigger a
        # recompile: DunderDictVariable deliberately suppresses
        # DICT_KEYS_MATCH, so the guard tree must stay unaffected by this.
        f.c = 3
        fn(f, x)
        self.assertEqual(cnts.frame_count, 1)

        f.d, f.e = 4, 5
        fn(f, x)
        self.assertEqual(cnts.frame_count, 1)

    def test_dunder_dict_reconstruct_preserves_identity_across_graph_break(self):
        class Foo:
            def __init__(self, x):
                self.x = x

        @torch.compile(backend="eager")
        def fn(x):
            f = Foo(x + 1)
            d = f.__dict__
            torch._dynamo.graph_break()
            d["k"] = 42
            return f, d

        x = torch.ones(2)
        f, d = fn(x)
        self.assertIs(d, f.__dict__)
        self.assertEqual(f.k, 42)
        self.assertEqual(f.x, x + 1)

    def test_dunder_dict_reconstruct_nested_graph_break_cached_property(self):
        # Mirrors Python 3.11's functools.cached_property.__get__, which holds
        # `cache = instance.__dict__` across `with self.lock:` (a graph break).
        class LockedCachedProperty:
            def __init__(self, func):
                self.func = func
                self.attrname = None
                self.lock = threading.RLock()

            def __set_name__(self, owner, name):
                self.attrname = name

            def __get__(self, instance, owner=None):
                if instance is None:
                    return self
                cache = instance.__dict__
                val = cache.get(self.attrname)
                if val is None:
                    with self.lock:
                        val = cache.get(self.attrname)
                        if val is None:
                            val = self.func(instance)
                            cache[self.attrname] = val
                return val

        calls = 0

        class Holder:
            def __init__(self, x):
                self.x = x

            @LockedCachedProperty
            def val(self):
                nonlocal calls
                calls += 1
                return self.x * 2

        @torch.compile(backend="eager")
        def fn(x):
            h = Holder(x + 1)
            a = h.val
            b = h.val
            return a, b

        x = torch.ones(2)
        a, b = fn(x)
        self.assertEqual(calls, 1)
        self.assertIs(a, b)
        self.assertEqual(a, (x + 1) * 2)

    def test_dunder_dict_reconstruct_owner_only_reachable_via_dict(self):
        class Foo:
            def __init__(self, x):
                self.x = x

        @torch.compile(backend="eager")
        def fn(x):
            f = Foo(x + 1)
            d = f.__dict__
            torch._dynamo.graph_break()
            d["k"] = 42
            return d

        x = torch.ones(2)
        d = fn(x)
        self.assertEqual(set(d.keys()), {"x", "k"})
        self.assertEqual(d["k"], 42)
        self.assertEqual(d["x"], x + 1)

    def test_dunder_dict_reconstruct_threading_local(self):
        @torch.compile(backend="eager")
        def fn(x):
            tl = threading.local()
            tl.x = x + 1
            d = tl.__dict__
            torch._dynamo.graph_break()
            d["k"] = 99
            return tl, d

        x = torch.ones(2)
        tl, d = fn(x)
        self.assertIs(d, tl.__dict__)
        self.assertEqual(tl.k, 99)
        self.assertEqual(tl.x, x + 1)


instantiate_parametrized_tests(DunderDictTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
