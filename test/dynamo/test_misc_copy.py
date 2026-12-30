# Owner(s): ["module: dynamo"]
import collections
import copy

import torch
import torch._dynamo.testing
import torch._inductor.test_case
from torch._dynamo.testing import CompileCounter, same
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class CopyTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_module_deepcopy(self):
        m1 = torch.nn.Sequential(
            torch.nn.Linear(10, 10),
            torch.nn.ReLU(),
            torch.nn.Linear(10, 10),
            torch.nn.ReLU(),
        )
        m2 = torch.nn.Sequential(
            torch.nn.Linear(10, 10),
            torch.nn.ReLU(),
            torch.nn.Linear(10, 10),
            torch.nn.ReLU(),
        )

        def fn(m, x):
            m_copy = copy.deepcopy(m)
            return m_copy(x)

        v = torch.randn(10)
        correct1 = fn(m1, v)
        correct2 = fn(m2, v)
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        for _ in range(10):
            self.assertTrue(same(opt_fn(m1, v), correct1))
        for _ in range(10):
            self.assertTrue(same(opt_fn(m2, v), correct2))
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 4)

    def test_deepcopy_ordered_dict(self):
        def minimal(x):
            copy.deepcopy(collections.OrderedDict(a=1))
            return x + 1

        x = torch.randn(4)
        self.assertEqual(
            torch.compile(minimal, fullgraph=True, backend="eager")(x), minimal(x)
        )

    @parametrize("copier", [copy.copy, copy.deepcopy])
    def test_ordered_dict_copy_input_order(self, copier):
        def fn(x, od):
            return x + (next(iter(copier(od))) == "first key")

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.tensor(10)
        original = collections.OrderedDict.fromkeys(["".join(["first", " key"]), "b"])
        equal_key = "".join(["first", " key"])
        self.assertIsNot(next(iter(original)), equal_key)
        self.assertEqual(compiled(x, original), fn(x, original))
        original.clear()
        original.update([(equal_key, None), ("b", None)])
        self.assertEqual(compiled(x, original), fn(x, original))
        self.assertEqual(counter.frame_count, 1)
        reversed_input = collections.OrderedDict(reversed(list(original.items())))
        self.assertEqual(compiled(x, reversed_input), fn(x, reversed_input))
        original.move_to_end(equal_key)
        self.assertEqual(compiled(x, original), fn(x, original))

    @parametrize("copier", [copy.copy, copy.deepcopy])
    def test_ordered_dict_copy_instance_attributes(self, copier):
        def fn(x, od):
            return x + 1, copier(od)

        compiled = torch.compile(fn, backend="eager")
        x = torch.tensor(10)
        od = collections.OrderedDict(a=1)
        self.assertEqual(vars(compiled(x, od)[1]), {})
        od.tag = [42]
        copied = compiled(x, od)[1]
        self.assertEqual(vars(copied), vars(od))
        self.assertEqual(copied.tag is od.tag, copier is copy.copy)

    @parametrize("copier", [copy.copy, copy.deepcopy])
    def test_ordered_dict_copy_after_instance_dict_write(self, copier):
        def fn(x, od):
            od.__dict__["tag"] = [42]
            return x + 1, od, copier(od)

        x = torch.tensor(10)
        inp = collections.OrderedDict(a=1)
        result, od, copied = torch.compile(fn, backend="eager")(x, inp)
        self.assertEqual(result, x + 1)
        self.assertEqual(copied.tag, [42])
        self.assertEqual(copied.tag is od.tag, copier is copy.copy)

    @parametrize("copier", [copy.copy, copy.deepcopy])
    def test_ordered_dict_copy_after_possible_instance_dict_alias_write(self, copier):
        def fn(x, od, attrs):
            attrs["tag"] = [1]
            return x + 1, copier(od)

        compiled = torch.compile(fn, backend="eager")
        for aliases in (False, True):
            od = collections.OrderedDict(a=1)
            attrs = od.__dict__ if aliases else {}
            _, copied = compiled(torch.tensor(10), od, attrs)
            self.assertEqual(vars(copied), {"tag": [1]} if aliases else {})
            if aliases:
                self.assertEqual(copied.tag is attrs["tag"], copier is copy.copy)

    def test_deepcopy_ordered_dict_nested(self):
        def fn(x):
            original = collections.OrderedDict(a=[1], b=[2])
            copied = copy.deepcopy(original)
            copied["a"][0] = 3
            return x + original["a"][0] + copied["a"][0] + copied["b"][0]

        x = torch.randn(4)
        self.assertEqual(torch.compile(fn, fullgraph=True, backend="eager")(x), fn(x))

    def test_copy_ordered_dict_nested(self):
        def fn(x):
            original = collections.OrderedDict(a=[1], b=[2])
            copied = copy.copy(original)
            copied["a"][0] = 3
            return x + original["a"][0] + copied["b"][0]

        x = torch.randn(4)
        self.assertEqual(torch.compile(fn, fullgraph=True, backend="eager")(x), fn(x))

    def test_deepcopy_ordered_dict_shared_value(self):
        def fn(x):
            shared = [1]
            original = collections.OrderedDict(a=shared, b=shared)
            copied = copy.deepcopy(original)
            copied["a"][0] = 7
            return x + 10 * copied["b"][0] + original["a"][0]

        x = torch.randn(4)
        self.assertEqual(
            torch.compile(fn, fullgraph=True, backend="aot_eager")(x), fn(x)
        )

    def test_ordered_dict_reduce_iterator_type(self):
        iterator_type = type(iter(collections.OrderedDict()))

        def fn(x):
            reduced = collections.OrderedDict(a=1).__reduce_ex__(4)
            return x + (type(reduced[4]) is iterator_type)

        x = torch.randn(4)
        self.assertEqual(torch.compile(fn, fullgraph=True, backend="eager")(x), fn(x))

    def test_ordered_dict_reduce_iterator_mutation(self):
        def fn(x):
            original = collections.OrderedDict(a=1, b=2)
            items = original.__reduce_ex__(4)[4]
            first = next(items)
            original["b"] = 9
            second = next(items)
            return x + first[1] + second[1]

        x = torch.randn(4)
        self.assertEqual(torch.compile(fn, fullgraph=True, backend="eager")(x), fn(x))

        def mutate_keys(x):
            original = collections.OrderedDict(a=1, b=2)
            items = original.__reduce_ex__(4)[4]
            next(items)
            original["c"] = 3
            try:
                next(items)
            except RuntimeError:
                return x + 1
            return x + 2

        self.assertEqual(
            torch.compile(mutate_keys, fullgraph=True, backend="eager")(x),
            mutate_keys(x),
        )

    def test_deepcopy_dict(self):
        MY_DICT = {"a": 1, "b": 2.0, "c": None}

        def fn(x):
            d = copy.deepcopy(MY_DICT)
            d["b"] = 3.0
            return x + d["b"]

        x = torch.randn(4)
        correct = fn(x)
        result = torch.compile(fn, fullgraph=True, backend="eager")(x)
        self.assertEqual(result, correct)

    def test_deepcopy_nested_dict(self):
        NESTED = {"a": {"b": 1.0}, "c": [2.0, 3.0]}

        def fn(x):
            d = copy.deepcopy(NESTED)
            return x + d["a"]["b"] + d["c"][0]

        x = torch.randn(4)
        correct = fn(x)
        result = torch.compile(fn, fullgraph=True, backend="eager")(x)
        self.assertEqual(result, correct)

    def test_deepcopy_list(self):
        MY_LIST = [1.0, 2.0, 3.0]

        def fn(x):
            lst = copy.deepcopy(MY_LIST)
            lst[0] = 5.0
            return x + lst[0]

        x = torch.randn(4)
        correct = fn(x)
        result = torch.compile(fn, fullgraph=True, backend="eager")(x)
        self.assertEqual(result, correct)

    def test_copy_container_subclasses(self):
        class ListSubclass(list):
            pass

        class DictSubclass(dict):
            pass

        def shallow_copy(obj):
            return copy.copy(obj)

        def deep_copy(obj):
            return copy.deepcopy(obj)

        def item(obj):
            return obj[0] if isinstance(obj, list) else obj["value"]

        compiled_copy = torch.compile(shallow_copy, fullgraph=True, backend="eager")
        for original in (
            ListSubclass([torch.randn(2)]),
            DictSubclass(value=torch.randn(2)),
        ):
            original.attr = "state"
            result = compiled_copy(original)
            self.assertIs(type(result), type(original))
            self.assertEqual(result, original)
            self.assertEqual(result.attr, original.attr)
            self.assertIs(item(result), item(original))

        compiled_deepcopy = torch.compile(deep_copy, fullgraph=True, backend="eager")
        for original in (
            ListSubclass([[1, 2]]),
            DictSubclass(value=[1, 2]),
        ):
            original.attr = "state"
            result = compiled_deepcopy(original)
            self.assertIs(type(result), type(original))
            self.assertEqual(result, original)
            self.assertEqual(result.attr, original.attr)
            self.assertIsNot(item(result), item(original))

    def test_deepcopy_user_defined_object(self):
        class MyConfig:
            def __init__(self, hidden_size=64):
                self.hidden_size = hidden_size

        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = MyConfig()
                self.linear = torch.nn.Linear(64, 64)

            def forward(self, x):
                cfg = copy.deepcopy(self.config)
                return self.linear(x) * cfg.hidden_size

        m = MyModule()
        x = torch.randn(2, 64)
        result = torch.compile(m, fullgraph=True, backend="eager")(x)
        self.assertEqual(m(x), result)

    def test_deepcopy_user_defined_object_with_containers(self):
        class Config:
            def __init__(self):
                self.sizes = [1, 2, 3]
                self.mapping = {"a": 10, "b": 20}
                self.flags = (True, False)

        def fn(x, cfg):
            c = copy.deepcopy(cfg)
            c.sizes[0] = 99
            c.mapping["a"] = 77
            return x + c.sizes[0] + c.mapping["a"]

        cfg = Config()
        x = torch.randn(4)
        correct = fn(x, cfg)
        result = torch.compile(fn, fullgraph=True, backend="eager")(x, cfg)
        self.assertEqual(result, correct)
        # Verify deepcopy didn't mutate original
        self.assertEqual(cfg.sizes[0], 1)
        self.assertEqual(cfg.mapping["a"], 10)

    def test_copy_namedtuple_and_user_object(self):
        # namedtuple is a tuple subclass with __slots__ = () and no __dict__; it
        # must reduce via __getnewargs__ rather than obj.__dict__. Also exercise
        # a plain user object (has __dict__) to guard the common path.
        from collections import namedtuple

        NT = namedtuple("NT", "x y z")

        class Plain:
            def __init__(self):
                self.a = 1
                self.b = [10, 20]

        def fn(o):
            return copy.copy(o), copy.deepcopy(o)

        cfn = torch.compile(fn, fullgraph=True, backend="eager")

        nt = NT(10, 20, 30)
        c, d = cfn(nt)
        self.assertEqual(c, nt)
        self.assertEqual(d, nt)
        self.assertIs(type(c), NT)
        self.assertIs(type(d), NT)
        self.assertEqual(c._fields, nt._fields)

        p = Plain()
        c, d = cfn(p)
        self.assertEqual(c.a, 1)
        self.assertEqual(c.b, [10, 20])
        self.assertIs(c.b, p.b)  # shallow copy shares the list
        self.assertEqual(d.a, 1)
        self.assertEqual(d.b, [10, 20])
        self.assertIsNot(d.b, p.b)  # deep copy clones the list
        self.assertIs(type(d), Plain)

    def test_copy_reduce_override(self):
        # object.__reduce_ex__ must defer to a type's overridden __reduce__
        # rather than the copyreg __newobj__ path.

        class Custom:
            def __init__(self, a, b=None):
                self.a = a
                self.b = b

            def __reduce__(self):
                return (type(self), (self.a,), {"b": self.b})

            def __setstate__(self, state):
                self.b = state["b"]

        def fn(o):
            return copy.copy(o), copy.deepcopy(o)

        # graph break on equality comparison for py_functools.args tuples
        cfn = torch.compile(fn, fullgraph=True, backend="eager")

        obj = Custom(1, [10, 20])
        c, d = cfn(obj)
        self.assertEqual(c.a, 1)
        self.assertIs(c.b, obj.b)  # shallow copy shares the list from state
        self.assertEqual(d.a, 1)
        self.assertIsNot(d.b, obj.b)  # deep copy clones the list
        self.assertEqual(d.b, obj.b)

    def test_deepcopy_set(self):
        MY_SET = {1, 2, 3}

        def fn(x):
            s = copy.deepcopy(MY_SET)
            return x + len(s)

        x = torch.randn(4)
        correct = fn(x)
        result = torch.compile(fn, fullgraph=True, backend="eager")(x)
        self.assertEqual(result, correct)

    def test_deepcopy_frozenset(self):
        MY_FROZENSET = frozenset([1, 2, 3])

        def fn(x):
            s = copy.deepcopy(MY_FROZENSET)
            return x + len(s)

        x = torch.randn(4)
        correct = fn(x)
        result = torch.compile(fn, fullgraph=True, backend="eager")(x)
        self.assertEqual(result, correct)

    def test_deepcopy_user_defined_object_with_method(self):
        class MyConfig:
            def __init__(self, hidden_size=64):
                self.hidden_size = hidden_size

            def get_size(self):
                return self.hidden_size

        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = MyConfig()
                self.linear = torch.nn.Linear(64, 64)

            def forward(self, x):
                cfg = copy.deepcopy(self.config)
                return self.linear(x) * cfg.get_size()

        m = MyModule()
        x = torch.randn(2, 64)
        correct = m(x)
        result = torch.compile(m, fullgraph=True, backend="eager")(x)
        self.assertEqual(result, correct)

    def test_deepcopy_nested_user_defined_object(self):
        class Inner:
            def __init__(self, scale):
                self.scale = scale

        class Outer:
            def __init__(self):
                self.inner = Inner(2.0)
                self.bias = 1.0

        def fn(x, cfg):
            c = copy.deepcopy(cfg)
            c.inner.scale = 3.0
            return x * c.inner.scale + c.bias

        cfg = Outer()
        x = torch.randn(4)
        correct = fn(x, cfg)
        result = torch.compile(fn, fullgraph=True, backend="eager")(x, cfg)
        self.assertEqual(result, correct)
        # Verify deepcopy didn't mutate original
        self.assertEqual(cfg.inner.scale, 2.0)

    def test_deepcopy_with_getattribute_override(self):
        # Regression test: classes that override __getattribute__ (like
        # HuggingFace PretrainedConfig) caused a graph break on
        # __reduce_ex__ because SuperVariable.call_method for
        # object.__getattribute__ bypassed the polyfill detection in
        # resolve_type_attr.
        class Config:
            attribute_map = {}

            def __init__(self, hidden_size=768, num_layers=6):
                self.hidden_size = hidden_size
                self.num_layers = num_layers

            def __getattribute__(self, key):
                if key != "attribute_map" and key in super().__getattribute__(
                    "attribute_map"
                ):
                    key = super().__getattribute__("attribute_map")[key]
                return super().__getattribute__(key)

        def fn(x, config):
            c = copy.deepcopy(config)
            return x * c.hidden_size + c.num_layers

        x = torch.randn(3)
        config = Config()
        correct = fn(x, config)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x, config)
        self.assertEqual(result, correct)

    # Reads of an instance __dict__ after an attribute write: these exercise the
    # mapping view, not the setattr protocol (see test_tp_setattro.py for that).

    def test_copy_copy_reads_instance_dict(self):
        # copy.copy does dst.__dict__.update(src.__dict__), so it only sees x if
        # the write from __init__ is visible in the mapping view.
        class Foo:
            def __init__(self, x):
                self.x = x

        def fn(x):
            return copy.copy(Foo(x)).x

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))


instantiate_parametrized_tests(CopyTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
