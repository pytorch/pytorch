# Owner(s): ["module: dynamo"]
import dataclasses

import torch
import torch._dynamo.testing
import torch._inductor.test_case
from torch._dynamo import allow_in_graph
from torch._dynamo.testing import CompileCounter, same
from torch.testing._internal.common_utils import HardwareClassification


class DataclassTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_dataclass_fields(self):
        @dataclasses.dataclass
        class MyDataClass:
            a: torch.Tensor
            b: torch.Tensor = None
            c: torch.Tensor = None
            d: torch.Tensor = None
            e: torch.Tensor = None

        def fn(obj):
            class_fields = dataclasses.fields(obj)
            assert len(class_fields)  # noqa: S101
            assert all(field.default is None for field in class_fields[1:])  # noqa: S101
            other_fields_are_none = all(
                getattr(obj, field.name) is None for field in class_fields[1:]
            )
            assert not other_fields_are_none  # noqa: S101

            if not hasattr(obj, "a"):
                return -1
            if hasattr(obj, "z"):
                return -2

            total = getattr(obj, class_fields[0].name)
            for field in class_fields[1:]:
                v = getattr(obj, field.name)
                if v is not None:
                    total += v

            return total

        obj1 = MyDataClass(torch.randn(10), torch.randn(10), torch.randn(10))
        obj2 = MyDataClass(torch.randn(10), e=torch.randn(10))
        correct1 = fn(obj1)
        correct2 = fn(obj2)

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        self.assertTrue(same(opt_fn(obj1), correct1))
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 2)

        torch._dynamo.reset()
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        self.assertTrue(same(opt_fn(obj2), correct2))
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 1)

        # guard failure
        obj2.z = True
        self.assertEqual(opt_fn(obj2), -2)

    def test_dataclass_local_hasattr(self):
        cnt = CompileCounter()
        x = torch.randn(10)

        @dataclasses.dataclass
        class MyDataClass:
            a: torch.Tensor
            b: torch.Tensor

        @torch.compile(backend=cnt, fullgraph=True)
        def fn():
            obj = MyDataClass(x + 1, x - 1)
            if not hasattr(obj, "a"):
                return -1
            if hasattr(obj, "z"):
                return -2
            return obj

        result = fn()
        self.assertIsInstance(result, MyDataClass)
        self.assertEqual(result.a, x + 1)
        self.assertEqual(result.b, x - 1)
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(cnt.op_count, 2)

    def test_proxy_frozen_dataclass(self):
        @dataclasses.dataclass(frozen=True)
        class TestDataClass:
            x: torch.Tensor
            y: torch.Tensor

        @allow_in_graph
        def inner_fn(dc):
            return dc.x + dc.y

        def fn(x, y):
            dc = TestDataClass(x, y)
            return inner_fn(dc)

        fn_opt = torch.compile(fullgraph=True, backend="eager")(fn)
        inps = (torch.ones(2, 2), torch.ones(2, 2))
        actual = fn_opt(*inps)
        expected = fn(*inps)

        self.assertEqual(actual, expected)

    def test_reconstruct_frozen_dataclass(self):
        @dataclasses.dataclass(frozen=True)
        class TestDataClass:
            x: torch.Tensor
            y: torch.Tensor

        def fn(x, y):
            dc = TestDataClass(x, y)
            torch._dynamo.graph_break()
            return dc.x + dc.y

        fn_opt = torch.compile(backend="eager")(fn)
        inps = (torch.ones(2, 2), torch.ones(2, 2))
        actual = fn_opt(*inps)
        expected = fn(*inps)

        self.assertEqual(actual, expected)

    def test_nested_dataclass_reconstruct(self):
        @dataclasses.dataclass(frozen=True)
        class NestedDataClass:
            x: int = 2

        @dataclasses.dataclass(frozen=True)
        class TestDataClass:
            y: torch.Tensor
            ndc: NestedDataClass = NestedDataClass()

        def fn(y):
            dc = TestDataClass(y)
            z = dc.y + dc.ndc.x
            return z, dc

        fn_opt = torch.compile(backend="eager")(fn)
        inps = (torch.ones(2, 2),)
        actual, actual_dc = fn_opt(*inps)
        expected, expected_dc = fn(*inps)

        self.assertEqual(actual, expected)
        self.assertEqual(actual_dc.y, expected_dc.y)
        self.assertEqual(actual_dc.ndc, expected_dc.ndc)

    def test_frozen_dataclass_default_value(self):
        @dataclasses.dataclass(frozen=True)
        class TestDataClass:
            x: torch.Tensor
            y: torch.Tensor
            z: int = dataclasses.field(default=5)
            a: int = 6

        @allow_in_graph
        def inner_fn(dc):
            return dc.x + dc.y + dc.z + dc.a

        def fn(x, y):
            dc = TestDataClass(x, y)
            return inner_fn(dc)

        fn_opt = torch.compile(fullgraph=True, backend="eager")(fn)
        inps = (torch.ones(2, 2), torch.ones(2, 2))
        actual = fn_opt(*inps)
        expected = fn(*inps)

        self.assertEqual(actual, expected)

    def test_frozen_dataclass_default_factory(self):
        @dataclasses.dataclass(frozen=True)
        class TestDataClass:
            x: torch.Tensor
            y: torch.Tensor
            z: int = dataclasses.field(default_factory=list)
            a: int = dataclasses.field(default_factory=lambda: [5])

        @allow_in_graph
        def inner_fn(dc):
            return dc.x + dc.y + dc.a[0]

        def fn(x, y):
            dc = TestDataClass(x, y)
            return inner_fn(dc)

        fn_opt = torch.compile(fullgraph=True, backend="eager")(fn)
        inps = (torch.ones(2, 2), torch.ones(2, 2))
        actual = fn_opt(*inps)
        expected = fn(*inps)

        self.assertEqual(actual, expected)

    def test_frozen_dataclass_kw_only(self):
        @dataclasses.dataclass(frozen=True)
        class TestDataClass:
            x: torch.Tensor
            y: torch.Tensor
            z: int = dataclasses.field(kw_only=True)
            a: int = dataclasses.field(kw_only=True)

        @allow_in_graph
        def inner_fn(dc):
            return dc.x + dc.y + dc.a + dc.z

        def fn(x, y):
            dc = TestDataClass(x, y, z=5, a=2)
            return inner_fn(dc)

        fn_opt = torch.compile(fullgraph=True, backend="eager")(fn)
        inps = (torch.ones(2, 2), torch.ones(2, 2))
        actual = fn_opt(*inps)
        expected = fn(*inps)

        self.assertEqual(actual, expected)

    def test_frozen_dataclass_attr_access(self):
        @dataclasses.dataclass(frozen=True)
        class TestDataClass:
            x: torch.Tensor
            y: torch.Tensor
            z: int
            a: int

        def inner_fn(dc):
            return dc.x + dc.y + dc.a + dc.z

        def fn(x, y):
            dc = TestDataClass(x, y, z=5, a=2)
            return inner_fn(dc)

        fn_opt = torch.compile(fullgraph=True, backend="eager")(fn)
        inps = (torch.ones(2, 2), torch.ones(2, 2))
        actual = fn_opt(*inps)
        expected = fn(*inps)

        self.assertEqual(actual, expected)

    def test_frozen_dataclass_hashable(self):
        @dataclasses.dataclass(frozen=True)
        class TestDataClass:
            x: float
            y: float
            z: int
            a: int

        def inner_fn(dc, x, y):
            d = {}
            d[dc] = 2
            return dc.x + dc.y + d[dc] + x + y

        def fn(x, y):
            dc = TestDataClass(x=3.2, y=2.5, z=5, a=2)
            return inner_fn(dc, x, y)

        fn_opt = torch.compile(fullgraph=True, backend="eager")(fn)
        inps = (torch.ones(2, 2), torch.ones(2, 2))
        actual = fn_opt(*inps)
        expected = fn(*inps)
        self.assertEqual(actual, expected)

    def test_nested_frozen_dataclass_hashable(self):
        @dataclasses.dataclass(frozen=True)
        class TestDataClassInner:
            x: float
            y: float

        @dataclasses.dataclass(frozen=True)
        class TestDataClass:
            b: TestDataClassInner
            z: int
            a: int

        def inner_fn(dc, x, y):
            d = {}
            d[dc] = 2
            return dc.b.x + dc.b.y + d[dc] + x + y

        def fn(x, y):
            dc = TestDataClass(b=TestDataClassInner(2.4, 4.4), z=5, a=2)
            return inner_fn(dc, x, y)

        fn_opt = torch.compile(fullgraph=True, backend="eager")(fn)
        inps = (torch.ones(2, 2), torch.ones(2, 2))
        actual = fn_opt(*inps)
        expected = fn(*inps)
        self.assertEqual(actual, expected)

    def test_frozen_dataclass_in_compile(self):
        from torch.utils._pytree import MappingKey, SequenceKey

        def fn(x):
            path = (MappingKey("a"), SequenceKey(0))
            msg = f"path={path}"
            return x * 2, msg

        x = torch.randn(4, 4)
        eager_result = fn(x)
        compiled_result = torch.compile(fn, fullgraph=True, backend="eager")(x)
        self.assertEqual(eager_result[0], compiled_result[0])
        self.assertEqual(eager_result[1], compiled_result[1])

    def test_frozen_dataclass_treespec_method_and_fields(self):
        from torch.utils._pytree import tree_flatten

        def fn(x):
            d = {"a": x, "b": [x * 2, x * 3]}
            flat, spec = tree_flatten(d)
            is_leaf = spec.is_leaf()
            return sum(flat), spec.num_leaves, spec.num_nodes, is_leaf

        x = torch.randn(4)
        eager_result = fn(x)
        compiled_result = torch.compile(fn, fullgraph=True, backend="eager")(x)
        for i in range(4):
            self.assertEqual(eager_result[i], compiled_result[i])

    def test_frozen_dataclass_with_len_constructed_in_compile(self):
        # Tests that constructing a frozen dataclass with __len__ inside
        # torch.compile doesn't crash. Exercises the truthiness check in
        # symbolic_convert.py call_function where `inner_fn and ...` would
        # trigger __len__ on an uninitialized backing object.
        @dataclasses.dataclass(frozen=True)
        class Layout:
            shape: tuple
            stride: tuple

            def __len__(self):
                if isinstance(self.shape, tuple):
                    return len(self.shape)
                return 1

            def size(self):
                result = 1
                for s in self.shape:
                    result *= s
                return result

            def __call__(self, idx):
                # Map index through stride
                result = 0
                for sh, st in zip(self.shape, self.stride):
                    result += (idx % sh) * st
                    idx //= sh
                return result

            def cosize(self):
                return self(self.size() - 1) + 1

        def fn(x):
            layout = Layout((2, 3), (3, 1))
            return x + layout.cosize()

        fn_opt = torch.compile(fullgraph=True, backend="eager")(fn)
        inps = (torch.ones(2, 2),)
        actual = fn_opt(*inps)
        expected = fn(*inps)
        self.assertEqual(actual, expected)

    def test_frozen_dataclass_callable_with_hash_constructed_in_compile(self):
        # Tests that constructing a frozen dataclass with __hash__ (auto from
        # frozen=True) inside torch.compile doesn't crash when the object is
        # callable. Exercises is_supported_random() which does
        # `self.value in set(...)` triggering __hash__ on an uninitialized
        # backing object.
        @dataclasses.dataclass(frozen=True)
        class Config:
            shape: tuple
            stride: tuple

            def __call__(self, idx):
                result = 0
                for sh, st in zip(self.shape, self.stride):
                    result += (idx % sh) * st
                    idx //= sh
                return result

        def fn(x):
            cfg = Config((2, 3), (3, 1))
            return x + cfg(2)

        fn_opt = torch.compile(fullgraph=True, backend="eager")(fn)
        inps = (torch.ones(2, 2),)
        actual = fn_opt(*inps)
        expected = fn(*inps)
        self.assertEqual(actual, expected)

    def test_dataclass(self):
        @dataclasses.dataclass(frozen=True)
        class Foo:
            x: int

        @torch.compile(backend="eager", fullgraph=True)
        def run(x, foo0):
            if dataclasses.is_dataclass(foo0):
                changes = {"x": 1}
                foo1 = dataclasses.replace(foo0, **changes)
                return x + 1, foo1
            return x + 2, foo0

        res, foo = run(torch.zeros(1), Foo(0))
        self.assertEqual(res, torch.ones(1))
        self.assertEqual(foo.x, 1)

    def test_dataclass_replace_sourceless_instance(self):
        # slots=True matches the originally reported repro; the bug isn't
        # specific to it, any dataclass reproduces it.
        @dataclasses.dataclass(slots=True)
        class Foo:
            a: torch.Tensor
            b: int

        # `f` is built during tracing, so it has no source of its own. `Foo`
        # does, and dataclasses.replace goes through `f.__class__(**changes)`,
        # which is only traceable if `__class__` keeps the class provenance.
        @torch.compile(backend="eager", fullgraph=True)
        def run(x):
            f = Foo(a=x, b=1)
            return dataclasses.replace(f, a=x * 2)

        x = torch.randn(3)
        f2 = run(x)
        self.assertEqual(f2.a, x * 2)
        self.assertEqual(f2.b, 1)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
