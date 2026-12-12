# Owner(s): ["module: dynamo"]

import collections
import logging
import unittest
from collections import namedtuple
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch._dynamo
import torch.utils._pytree as python_pytree
from torch._dynamo.test_case import run_tests, TestCase
from torch.testing._internal.common_utils import (
    decorateIf,
    instantiate_parametrized_tests,
    parametrize,
    subtest,
)


def _tensor_leaf(*values):
    first = values[0].clone()
    for other in values[1:]:
        first = first + other
    return first


def _combine_leaves(*values):
    first = values[0]
    if isinstance(first, torch.Tensor):
        return _tensor_leaf(*values)
    if first is None:
        return None
    if isinstance(first, tuple):
        # When tuples are marked as leaves, keep the structure from
        # the leading tree so that specs remain aligned.
        return first
    total = first
    for other in values[1:]:
        total = total + other
    return total


def _tuple_is_leaf(node):
    return isinstance(node, tuple)


pytree_modules = {
    "python": python_pytree,
}
if python_pytree._cxx_pytree_dynamo_traceable:
    import torch.utils._cxx_pytree as cxx_pytree

    pytree_modules["cxx"] = cxx_pytree
    pytree_modules["native_optree"] = cxx_pytree.optree
else:
    cxx_pytree = None

optree = cxx_pytree.optree if cxx_pytree is not None else None


def _require_optree(test_case):
    if optree is None:
        test_case.skipTest("optree is unavailable")


parametrize_pytree_module = parametrize(
    "pytree_name,pytree",
    [subtest((name, module), name=name) for name, module in pytree_modules.items()],
)

_PYTREE_MODULES_WITH_PATH = {"python"}

parametrize_pytree_module_with_path = parametrize(
    "pytree_name,pytree",
    [
        subtest((name, module), name=name)
        for name, module in pytree_modules.items()
        if name in _PYTREE_MODULES_WITH_PATH
    ],
)


KWARG_CASES = [
    ("default", {}, None),
    ("none_is_leaf", {"none_is_leaf": True}, {"native_optree"}),
    ("is_leaf", {"is_leaf": _tuple_is_leaf}, None),
    ("namespace", {"namespace": "torch"}, {"native_optree"}),
    (
        "namespace_and_none_is_leaf",
        {"namespace": "torch", "none_is_leaf": True},
        {"native_optree"},
    ),
    (
        "namespace_none_is_leaf_predicate",
        {"namespace": "torch", "none_is_leaf": True, "is_leaf": _tuple_is_leaf},
        {"native_optree"},
    ),
]


_NONE_IS_LEAF_UNSET = object()


def _build_tree(offset: int) -> dict[str, object]:
    base = torch.arange(4, dtype=torch.float32).reshape(2, 2) + offset
    nested = base + 5
    return {
        "tensor": base,
        "list": [
            base + 1,
            {
                "inner": base + 2,
                "none": None,
            },
        ],
        "tuple": (3 + offset, (nested, None)),
        "const_dict": {"leaf": base + 3},
    }


def _assert_trees_allclose(test_case: TestCase, ref, res) -> None:
    ref_flat, ref_spec = python_pytree.tree_flatten(ref)
    res_flat, res_spec = python_pytree.tree_flatten(res)
    test_case.assertEqual(ref_spec, res_spec)
    for expected, actual in zip(ref_flat, res_flat):
        if isinstance(expected, torch.Tensor):
            test_case.assertTrue(torch.allclose(expected, actual))
        else:
            test_case.assertEqual(expected, actual)


@instantiate_parametrized_tests
class TreeMapCompileTests(TestCase):
    def setUp(self):
        super().setUp()
        torch._dynamo.reset()

    def _run_tree_map(self, pytree, kwargs):
        lhs = _build_tree(0)
        rhs = _build_tree(7)

        def fn(a, b):
            return pytree.tree_map(_combine_leaves, a, b, **kwargs)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        expected = fn(lhs, rhs)
        result = compiled(lhs, rhs)
        _assert_trees_allclose(self, expected, result)

    @decorateIf(
        unittest.skip("kwargs unsupported for implementation"),
        lambda params: params["allowed_impls"] is not None
        and params["pytree_name"] not in params["allowed_impls"],
    )
    @parametrize_pytree_module
    @parametrize("kwargs_name,kwargs,allowed_impls", KWARG_CASES)
    def test_tree_map_variants(
        self,
        pytree_name: str,
        pytree,
        kwargs_name: str,
        kwargs: dict,
        allowed_impls,
    ) -> None:
        if allowed_impls is not None and pytree_name not in allowed_impls:
            self.skipTest("kwargs unsupported for implementation")
        self._run_tree_map(pytree, kwargs)

    def test_tree_map_rejects_mismatched_container_types(self) -> None:
        def fn(a, b):
            return python_pytree.tree_map(lambda u, v: u + v, a, b)

        lhs = [torch.ones(2), torch.ones(2)]
        rhs = (torch.ones(2), torch.ones(2))

        with self.assertRaises(ValueError):
            fn(lhs, rhs)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(
            (ValueError, torch._dynamo.exc.Unsupported),
            "Node type mismatch",
        ):
            compiled(lhs, rhs)

    def test_tree_map_is_leaf_handles_tensor_nodes(self) -> None:
        def fn(tree):
            return python_pytree.tree_map(
                lambda pair: torch.stack(pair).sum(dim=0),
                tree,
                is_leaf=lambda node: isinstance(node, tuple),
            )

        tree = [(torch.ones(2), torch.ones(2) * 4)]
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        expected = fn(tree)
        result = compiled(tree)
        _assert_trees_allclose(self, expected, result)

    def test_cxx_treespec_namespace_wildcard_eq_hash(self) -> None:
        # optree treats an empty namespace as a wildcard: tree_structure uses
        # namespace 'torch' while treespec_leaf uses '', yet the leaf specs
        # compare equal.  With namespace excluded from the hash they also hash
        # equal, so a spec looked up across namespaces is found.
        _require_optree(self)

        def fn(x):
            a = cxx_pytree.tree_structure(x)  # leaf, namespace='torch'
            b = cxx_pytree.treespec_leaf()  # leaf, namespace=''
            return a == b, hash(a) == hash(b), {a: 1}.get(b)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(torch.randn(3)), (True, True, 1))

    def test_cxx_treespec_dict_is_hashable(self) -> None:
        # A dict treespec carries optree's unhashable DictMetaData; hashing it
        # under compile must trace the spec's custom __hash__ (which hashes the
        # keys), not the frozen-dataclass field hash that would choke on it.
        _require_optree(self)

        def fn(x):
            spec = cxx_pytree.tree_structure({"a": x, "b": x})
            return {spec: 1}[cxx_pytree.tree_structure({"a": x, "b": x})]

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(torch.randn(3)), 1)

    def test_cxx_treespec_ordereddict_defaultdict_hashable(self) -> None:
        # OrderedDict and defaultdict specs also carry unhashable optree metadata
        # (defaultdict's includes the default factory), so they must hash through
        # the spec's custom __hash__ too.  defaultdicts with different factories
        # are distinct keys (metadata differs) even though they hash alike;
        # dict-family types stay unequal.
        _require_optree(self)
        from collections import defaultdict, OrderedDict

        def fn(x):
            od = cxx_pytree.tree_structure(OrderedDict(a=x, b=x))
            dd_int = cxx_pytree.tree_structure(defaultdict(int, {"a": x, "b": x}))
            dd_list = cxx_pytree.tree_structure(defaultdict(list, {"a": x, "b": x}))
            factories = {dd_int: 2, dd_list: 3}
            return (
                {od: 1}[cxx_pytree.tree_structure(OrderedDict(a=x, b=x))],
                factories[
                    cxx_pytree.tree_structure(defaultdict(int, {"a": x, "b": x}))
                ],
                factories[
                    cxx_pytree.tree_structure(defaultdict(list, {"a": x, "b": x}))
                ],
                len(factories),  # int/list factories -> distinct keys despite same keys
                dd_int == dd_list,
                od == cxx_pytree.tree_structure({"a": x, "b": x}),
            )

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(torch.randn(3)), (1, 2, 3, 2, False, False))

    def test_tree_map_only_applies_to_tensor_nodes(self) -> None:
        tree = {"tensor": torch.ones(2), "int": 3}

        def mapper(node):
            if not isinstance(node, torch.Tensor):
                raise AssertionError("mapper should only see tensors")
            return node + 2

        def fn(arg):
            return python_pytree.tree_map_only(torch.Tensor, mapper, arg)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        expected = fn(tree)
        result = compiled(tree)
        _assert_trees_allclose(self, expected, result)

    def test_tree_map_only_multiple_trees_falls_back(self) -> None:
        lhs = {"a": torch.ones(2), "b": torch.ones(2) * 2}
        rhs = {"a": torch.ones(2) * 3, "b": torch.ones(2) * 4}

        def fn(a, b):
            return python_pytree.tree_map_only(torch.Tensor, lambda x, y: x + y, a, b)

        with self.assertRaisesRegex(TypeError, "callable"):
            fn(lhs, rhs)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(
            (TypeError, torch._dynamo.exc.Unsupported),
            r"(callable|Unsupported function call)",
        ):
            compiled(lhs, rhs)

    def test_tree_map_only_handles_multiple_types(self) -> None:
        tree = {"int": 7, "tuple": (1, 2), "tensor": torch.ones(2)}

        def mapper(node):
            if isinstance(node, int):
                return node + 1
            if isinstance(node, tuple):
                return tuple(val + 10 for val in node)
            raise AssertionError("unexpected node passed to mapper")

        def fn(arg):
            return python_pytree.tree_map_only((int, tuple), mapper, arg)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        expected = fn(tree)
        result = compiled(tree)
        _assert_trees_allclose(self, expected, result)

    def test_tree_map_is_leaf_non_constant_fallback(self) -> None:
        tree = {"a": torch.arange(2.0), "b": torch.arange(2.0) + 1}

        def is_leaf(node):
            if isinstance(node, torch.Tensor):
                # Depends on runtime tensor value; cannot be folded to a constant.
                return (node.sum() > 1).item()
            return False

        def mapper(node):
            return node * 2 if isinstance(node, torch.Tensor) else node

        def fn(arg):
            return python_pytree.tree_map(mapper, arg, is_leaf=is_leaf)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        expected = fn(tree)
        result = compiled(tree)
        _assert_trees_allclose(self, expected, result)

    def test_tree_map_only_predicate_selector_skips_fastpath(self) -> None:
        tree = {"keep": torch.ones(2), "other": (1, 2)}

        def selector(node):
            return isinstance(node, torch.Tensor) and node.shape == (2,)

        def mapper(node):
            return node + 5 if isinstance(node, torch.Tensor) else node

        def fn(arg):
            return python_pytree.tree_map_only(selector, mapper, arg)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        expected = fn(tree)
        result = compiled(tree)
        _assert_trees_allclose(self, expected, result)

    def test_tree_map_none_nodes_reject_mismatched_siblings(self) -> None:
        _require_optree(self)

        def fn(a, b):
            return optree.tree_map(lambda u, v: (u, v), a, b)

        lhs = {"k": None}
        rhs = {"k": torch.ones(2)}

        with self.assertRaisesRegex(ValueError, "Expected None"):
            fn(lhs, rhs)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(
            (ValueError, torch._dynamo.exc.Unsupported),
            r"(Expected None|expected <class 'NoneType'>)",
        ):
            compiled(lhs, rhs)

    @decorateIf(
        unittest.skip("optree treats None as an internal node by default"),
        lambda params: params["pytree_name"] == "native_optree",
    )
    @parametrize_pytree_module
    def test_tree_map_none_nodes_default_behavior(
        self, pytree_name: str, pytree
    ) -> None:
        if pytree_name == "native_optree":
            self.skipTest("optree treats None as an internal node by default")

        def fn(a, b):
            return pytree.tree_map(lambda u, v: (u, v), a, b)

        tree = {"k": None}
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        expected = fn(tree, tree)
        result = compiled(tree, tree)

        self.assertEqual(result["k"], (None, None))
        self.assertEqual(result, expected)

    def test_constantvariable_handles_none_is_leaf_kwarg(self) -> None:
        _require_optree(self)

        tree = {"none": None}

        def run_case(none_is_leaf_flag):
            def fn(arg):
                def mapper(node):
                    if node is None:
                        return "visited"
                    return node

                kwargs = {}
                if none_is_leaf_flag is not _NONE_IS_LEAF_UNSET:
                    kwargs["none_is_leaf"] = none_is_leaf_flag
                return optree.tree_map(mapper, arg, **kwargs)

            compiled = torch.compile(fn, backend="eager", fullgraph=True)
            expected = fn(tree)
            result = compiled(tree)
            self.assertEqual(result, expected)
            return result["none"]

        self.assertEqual(run_case(_NONE_IS_LEAF_UNSET), None)
        self.assertEqual(run_case(False), None)
        self.assertEqual(run_case(True), "visited")

    def test_constantvariable_handles_python_and_dtype_leaves(self) -> None:
        _require_optree(self)

        tree = {
            "int": 7,
            "nested": {"string": "foo", "dtype": torch.float32},
        }

        def fn(arg):
            def mapper(node):
                if isinstance(node, int):
                    return node + 1
                if isinstance(node, str):
                    return node.upper()
                if isinstance(node, torch.dtype):
                    return torch.float64
                return node

            return optree.tree_map(mapper, arg)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        expected = fn(tree)
        result = compiled(tree)
        self.assertEqual(result["int"], 8)
        self.assertEqual(result["nested"]["string"], "FOO")
        self.assertIs(result["nested"]["dtype"], torch.float64)
        self.assertEqual(result, expected)

    @parametrize_pytree_module
    def test_user_defined_object_treated_as_leaf(
        self, pytree_name: str, pytree
    ) -> None:
        """User-defined objects (not registered in pytree) should be treated as leaves."""

        class MyCustomClass:
            def __init__(self, value):
                self.value = value

        obj1 = MyCustomClass(torch.ones(2))
        tree = {"custom": obj1, "tensor": torch.zeros(2)}

        visited_types = []

        def mapper(node):
            visited_types.append(type(node))
            if isinstance(node, MyCustomClass):
                return MyCustomClass(node.value * 3)
            if isinstance(node, torch.Tensor):
                return node + 1
            return node

        def fn(arg):
            return pytree.tree_map(mapper, arg)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)

        # Run eager first to establish expected behavior
        visited_types.clear()
        fn(tree)
        eager_types = visited_types.copy()

        # Run compiled
        visited_types.clear()
        result = compiled(tree)

        # Verify the custom object was visited as a leaf
        self.assertIn(MyCustomClass, eager_types)

        # Verify results match
        self.assertIsInstance(result["custom"], MyCustomClass)
        self.assertTrue(torch.allclose(result["custom"].value, obj1.value * 3))
        self.assertTrue(torch.allclose(result["tensor"], torch.ones(2)))

    @parametrize_pytree_module
    def test_user_defined_object_multiple_trees(self, pytree_name: str, pytree) -> None:
        """User-defined objects should work correctly with multiple input trees."""

        class Point:
            def __init__(self, x, y):
                self.x = x
                self.y = y

        tree1 = {"point": Point(1, 2), "val": 10}
        tree2 = {"point": Point(3, 4), "val": 20}

        def mapper(a, b):
            if isinstance(a, Point) and isinstance(b, Point):
                return Point(a.x + b.x, a.y + b.y)
            return a + b

        def fn(t1, t2):
            return pytree.tree_map(mapper, t1, t2)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        result = compiled(tree1, tree2)

        self.assertIsInstance(result["point"], Point)
        self.assertEqual(result["point"].x, 4)
        self.assertEqual(result["point"].y, 6)
        self.assertEqual(result["val"], 30)

    @parametrize_pytree_module
    def test_dict_subclass_treated_as_leaf(self, pytree_name: str, pytree) -> None:
        """Dict subclasses (not registered in pytree) should be treated as leaves."""

        class MyDict(dict):
            def custom_method(self):
                return sum(self.values())

        my_dict = MyDict({"a": 1, "b": 2})
        tree = {"custom_dict": my_dict, "regular": {"x": 3}}

        def mapper(node):
            if isinstance(node, MyDict):
                result = MyDict()
                for k, v in node.items():
                    result[k] = v * 2
                return result
            return node

        def fn(arg):
            return pytree.tree_map(mapper, arg)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        result = compiled(tree)

        # The MyDict should be treated as a leaf, not traversed into
        self.assertIsInstance(result["custom_dict"], MyDict)
        self.assertEqual(result["custom_dict"]["a"], 2)
        self.assertEqual(result["custom_dict"]["b"], 4)
        # Regular dict should still be traversed
        self.assertEqual(result["regular"]["x"], 3)

    @parametrize_pytree_module
    def test_list_subclass_treated_as_leaf(self, pytree_name: str, pytree) -> None:
        """List subclasses (not registered in pytree) should be treated as leaves."""

        class MyList(list):
            def custom_sum(self):
                return sum(self)

        my_list = MyList([1, 2, 3])
        tree = {"custom_list": my_list, "regular": [4, 5, 6]}

        def mapper(node):
            if isinstance(node, MyList):
                return MyList([x * 2 for x in node])
            if isinstance(node, int):
                return node + 10
            return node

        def fn(arg):
            return pytree.tree_map(mapper, arg)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        result = compiled(tree)

        # MyList should be treated as a leaf
        self.assertIsInstance(result["custom_list"], MyList)
        self.assertEqual(list(result["custom_list"]), [2, 4, 6])
        # Regular list should be traversed
        self.assertEqual(result["regular"], [14, 15, 16])

    @parametrize_pytree_module
    def test_tuple_subclass_treated_as_leaf(self, pytree_name: str, pytree) -> None:
        """Tuple subclasses (not registered in pytree) should be treated as leaves."""

        class MyTuple(tuple):  # noqa: SLOT001
            pass

        my_tuple = MyTuple((1, 2, 3))
        tree = {"custom_tuple": my_tuple, "regular": (4, 5, 6)}

        def mapper(node):
            if isinstance(node, MyTuple):
                return MyTuple(tuple(x * 2 for x in node))
            if isinstance(node, int):
                return node + 10
            return node

        def fn(arg):
            return pytree.tree_map(mapper, arg)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        result = compiled(tree)

        # MyTuple should be treated as a leaf
        self.assertIsInstance(result["custom_tuple"], MyTuple)
        self.assertEqual(tuple(result["custom_tuple"]), (2, 4, 6))
        # Regular tuple should be traversed
        self.assertEqual(result["regular"], (14, 15, 16))

    @parametrize_pytree_module
    def test_user_defined_object_nested_in_containers(
        self, pytree_name: str, pytree
    ) -> None:
        """User-defined objects nested inside containers should be leaves."""

        class Wrapper:
            def __init__(self, value):
                self.value = value

        tree = {
            "list_of_wrappers": [Wrapper(1), Wrapper(2)],
            "nested": {"wrapper": Wrapper(3)},
        }

        def mapper(node):
            if isinstance(node, Wrapper):
                return Wrapper(node.value * 10)
            return node

        def fn(arg):
            return pytree.tree_map(mapper, arg)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        result = compiled(tree)

        self.assertEqual(result["list_of_wrappers"][0].value, 10)
        self.assertEqual(result["list_of_wrappers"][1].value, 20)
        self.assertEqual(result["nested"]["wrapper"].value, 30)

    @parametrize_pytree_module
    def test_user_defined_object_with_is_leaf_predicate(
        self, pytree_name: str, pytree
    ) -> None:
        """Test that is_leaf predicate interacts correctly with user-defined objects."""

        class Container:
            def __init__(self, items):
                self.items = items

        container = Container([1, 2, 3])
        tree = {"container": container, "list": [4, 5]}

        def is_leaf_fn(node):
            # Make lists be treated as leaves too
            return isinstance(node, (Container, list))

        def mapper(node):
            if isinstance(node, Container):
                return Container([x * 2 for x in node.items])
            if isinstance(node, list):
                return [x + 10 for x in node]
            return node

        def fn(arg):
            return pytree.tree_map(mapper, arg, is_leaf=is_leaf_fn)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        result = compiled(tree)

        self.assertEqual(result["container"].items, [2, 4, 6])
        self.assertEqual(result["list"], [14, 15])

    def test_registered_custom_type_falls_back_pytree(self) -> None:
        """Custom types registered with pytree should fall back to tracing."""

        class RegisteredContainer:
            def __init__(self, items):
                self.items = list(items)

        # Register with pytree
        python_pytree.register_pytree_node(
            RegisteredContainer,
            lambda x: (x.items, None),
            lambda items, _: RegisteredContainer(items),
        )

        try:
            tree = RegisteredContainer([torch.ones(2), torch.zeros(2)])

            def mapper(node):
                if isinstance(node, torch.Tensor):
                    return node + 1
                return node

            def fn(arg):
                return python_pytree.tree_map(mapper, arg)

            compiled = torch.compile(fn, backend="eager", fullgraph=True)
            result = compiled(tree)

            # Since it's registered, the container should be traversed
            self.assertIsInstance(result, RegisteredContainer)
            self.assertTrue(torch.allclose(result.items[0], torch.ones(2) + 1))
            self.assertTrue(torch.allclose(result.items[1], torch.zeros(2) + 1))
        finally:
            # Clean up registration
            python_pytree._deregister_pytree_node(RegisteredContainer)

    def test_registered_custom_type_multiple_trees_with_eq(self) -> None:
        """Dataclass registrations compare class objects through the metaclass."""

        @dataclass
        class RegisteredContainer:
            x: torch.Tensor
            y: torch.Tensor

        python_pytree.register_pytree_node(
            RegisteredContainer,
            lambda c: ([c.x, c.y], None),
            lambda children, _: RegisteredContainer(*children),
        )

        try:
            lhs = RegisteredContainer(torch.zeros(2, 3), torch.ones(2, 3))
            rhs = RegisteredContainer(torch.ones(2, 3), torch.zeros(2, 3))

            def fn(a, b):
                return python_pytree.tree_map(lambda x, y: x + y, a, b)

            compiled = torch.compile(fn, backend="eager", fullgraph=True)
            expected = fn(lhs, rhs)
            result = compiled(lhs, rhs)

            self.assertIsInstance(result, RegisteredContainer)
            self.assertEqual(result.x, expected.x)
            self.assertEqual(result.y, expected.y)
        finally:
            python_pytree._deregister_pytree_node(RegisteredContainer)

    def test_registered_custom_type_falls_back_optree(self) -> None:
        """Custom types registered with optree should fall back to tracing."""
        _require_optree(self)
        import optree.registry as optree_registry

        global_namespace = getattr(
            optree_registry, "_TreeMapCompileTests__GLOBAL_NAMESPACE", None
        )
        if global_namespace is None:
            # Handle Python name mangling - the attribute has double underscore prefix
            global_namespace = getattr(optree_registry, "__GLOBAL_NAMESPACE", None)
        if global_namespace is None:
            # Fallback: access via module internals
            for name in dir(optree_registry):
                if "GLOBAL_NAMESPACE" in name:
                    global_namespace = getattr(optree_registry, name)
                    break

        if global_namespace is None:
            self.skipTest("Could not find optree global namespace")

        class OptreeRegisteredContainer:
            def __init__(self, items):
                self.items = list(items)

        # Register with optree in global namespace
        # Note: optree unflatten_func signature is (metadata, children)
        optree.register_pytree_node(
            OptreeRegisteredContainer,
            lambda x: (x.items, None),
            lambda _, children: OptreeRegisteredContainer(children),
            namespace=global_namespace,
        )

        try:
            tree = OptreeRegisteredContainer([torch.ones(2), torch.zeros(2)])

            def mapper(node):
                if isinstance(node, torch.Tensor):
                    return node + 1
                return node

            def fn(arg):
                return optree.tree_map(mapper, arg)

            compiled = torch.compile(fn, backend="eager", fullgraph=True)
            result = compiled(tree)

            # Since it's registered, the container should be traversed
            self.assertIsInstance(result, OptreeRegisteredContainer)
            self.assertTrue(torch.allclose(result.items[0], torch.ones(2) + 1))
            self.assertTrue(torch.allclose(result.items[1], torch.zeros(2) + 1))
        finally:
            # Clean up registration
            optree.unregister_pytree_node(
                OptreeRegisteredContainer, namespace=global_namespace
            )

    def test_optree_namespaced_registration_with_namespace_arg(self) -> None:
        """Types registered with a namespace should be traversed when namespace is provided."""
        _require_optree(self)

        class NamespacedContainer:
            def __init__(self, items):
                self.items = list(items)

        # Register with a specific namespace
        optree.register_pytree_node(
            NamespacedContainer,
            lambda x: (x.items, None),
            lambda _, children: NamespacedContainer(children),
            namespace="test_namespace",
        )

        try:
            tree = NamespacedContainer([torch.ones(2), torch.zeros(2)])

            def mapper(node):
                if isinstance(node, torch.Tensor):
                    return node + 1
                return node

            def fn(arg):
                # Call with matching namespace - should traverse
                return optree.tree_map(mapper, arg, namespace="test_namespace")

            compiled = torch.compile(fn, backend="eager", fullgraph=True)
            result = compiled(tree)

            # Since namespace matches, the container should be traversed
            self.assertIsInstance(result, NamespacedContainer)
            self.assertTrue(torch.allclose(result.items[0], torch.ones(2) + 1))
            self.assertTrue(torch.allclose(result.items[1], torch.zeros(2) + 1))
        finally:
            optree.unregister_pytree_node(
                NamespacedContainer, namespace="test_namespace"
            )

    def test_optree_namespaced_registration_without_namespace_arg(self) -> None:
        """Types registered with a namespace should be leaves when no namespace is provided."""
        _require_optree(self)

        class NamespacedContainer:
            def __init__(self, items):
                self.items = list(items)

        # Register with a specific namespace
        optree.register_pytree_node(
            NamespacedContainer,
            lambda x: (x.items, None),
            lambda _, children: NamespacedContainer(children),
            namespace="test_namespace",
        )

        try:
            tree = NamespacedContainer([torch.ones(2), torch.zeros(2)])

            mapper_calls = []

            def mapper(node):
                mapper_calls.append(type(node))
                if isinstance(node, NamespacedContainer):
                    # Should be called as a leaf
                    return NamespacedContainer([t * 2 for t in node.items])
                if isinstance(node, torch.Tensor):
                    return node + 1
                return node

            def fn(arg):
                # Call WITHOUT namespace - container should be treated as leaf
                return optree.tree_map(mapper, arg)

            compiled = torch.compile(fn, backend="eager", fullgraph=True)

            # Clear and run
            mapper_calls.clear()
            result = compiled(tree)

            # Container should be treated as a leaf (mapper sees NamespacedContainer)
            self.assertIn(NamespacedContainer, mapper_calls)
            self.assertIsInstance(result, NamespacedContainer)
            # The container was mapped directly, so items are doubled tensors
            self.assertTrue(torch.allclose(result.items[0], torch.ones(2) * 2))
            self.assertTrue(torch.allclose(result.items[1], torch.zeros(2) * 2))
        finally:
            optree.unregister_pytree_node(
                NamespacedContainer, namespace="test_namespace"
            )

    def test_optree_namespace_mismatch(self) -> None:
        """Types registered with one namespace should be leaves when different namespace is used."""
        _require_optree(self)

        class NamespacedContainer:
            def __init__(self, items):
                self.items = list(items)

        # Register with a specific namespace
        optree.register_pytree_node(
            NamespacedContainer,
            lambda x: (x.items, None),
            lambda _, children: NamespacedContainer(children),
            namespace="namespace_a",
        )

        try:
            tree = NamespacedContainer([torch.ones(2), torch.zeros(2)])

            mapper_calls = []

            def mapper(node):
                mapper_calls.append(type(node))
                if isinstance(node, NamespacedContainer):
                    return NamespacedContainer([t * 2 for t in node.items])
                if isinstance(node, torch.Tensor):
                    return node + 1
                return node

            def fn(arg):
                # Call with DIFFERENT namespace - container should be leaf
                return optree.tree_map(mapper, arg, namespace="namespace_b")

            compiled = torch.compile(fn, backend="eager", fullgraph=True)

            mapper_calls.clear()
            result = compiled(tree)

            # Container should be treated as a leaf
            self.assertIn(NamespacedContainer, mapper_calls)
            self.assertIsInstance(result, NamespacedContainer)
            self.assertTrue(torch.allclose(result.items[0], torch.ones(2) * 2))
        finally:
            optree.unregister_pytree_node(NamespacedContainer, namespace="namespace_a")

    @parametrize_pytree_module
    def test_dataclass_treated_as_leaf(self, pytree_name: str, pytree) -> None:
        """Dataclasses should be treated as leaves (not registered by default)."""
        import dataclasses

        @dataclasses.dataclass
        class DataPoint:
            x: int
            y: int

        tree = {"point": DataPoint(1, 2), "val": 3}

        def mapper(node):
            if isinstance(node, DataPoint):
                return DataPoint(node.x * 2, node.y * 2)
            return node + 10

        def fn(arg):
            return pytree.tree_map(mapper, arg)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        result = compiled(tree)

        self.assertIsInstance(result["point"], DataPoint)
        self.assertEqual(result["point"].x, 2)
        self.assertEqual(result["point"].y, 4)
        self.assertEqual(result["val"], 13)

    @parametrize_pytree_module
    def test_user_defined_object_with_tensor_attribute(
        self, pytree_name: str, pytree
    ) -> None:
        """User-defined objects containing tensors should be treated as leaves."""

        class TensorWrapper:
            def __init__(self, tensor):
                self.tensor = tensor

        wrapper = TensorWrapper(torch.ones(2, 2))
        tree = {"wrapper": wrapper, "direct_tensor": torch.zeros(2)}

        def mapper(node):
            if isinstance(node, TensorWrapper):
                return TensorWrapper(node.tensor * 2)
            if isinstance(node, torch.Tensor):
                return node + 1
            return node

        def fn(arg):
            return pytree.tree_map(mapper, arg)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        result = compiled(tree)

        self.assertIsInstance(result["wrapper"], TensorWrapper)
        self.assertTrue(torch.allclose(result["wrapper"].tensor, torch.ones(2, 2) * 2))
        self.assertTrue(torch.allclose(result["direct_tensor"], torch.ones(2)))

    @parametrize_pytree_module
    def test_user_defined_object_no_fallback(self, pytree_name: str, pytree) -> None:
        """Verify user-defined objects use fastpath without triggering fallback."""
        import logging

        class SimpleObj:
            def __init__(self, x):
                self.x = x

        tree = {"obj": SimpleObj(42), "val": 10}

        def mapper(node):
            if isinstance(node, SimpleObj):
                return SimpleObj(node.x * 2)
            return node + 1

        def fn(arg):
            return pytree.tree_map(mapper, arg)

        # Capture debug logs to ensure no fallback is triggered
        log_records = []
        handler = logging.Handler()
        handler.emit = lambda record: log_records.append(record)
        logger = logging.getLogger("torch._dynamo.variables.base")
        old_level = logger.level
        logger.setLevel(logging.DEBUG)
        logger.addHandler(handler)

        try:
            compiled = torch.compile(fn, backend="eager", fullgraph=True)
            result = compiled(tree)

            # Verify results
            self.assertIsInstance(result["obj"], SimpleObj)
            self.assertEqual(result["obj"].x, 84)
            self.assertEqual(result["val"], 11)

            # Verify no fallback was triggered for UserDefinedObjectVariable
            fallback_messages = [
                r.getMessage()
                for r in log_records
                if "tree_map fastpath fallback triggered" in r.getMessage()
                and "UserDefinedObjectVariable" in r.getMessage()
            ]
            self.assertEqual(
                len(fallback_messages),
                0,
                lambda msg: f"{msg}\nFallback was triggered unexpectedly: {fallback_messages}",
            )
        finally:
            logger.removeHandler(handler)
            logger.setLevel(old_level)

    @parametrize_pytree_module
    def test_namedtuple_tree_map(self, pytree_name: str, pytree) -> None:
        """Test tree_map with namedtuple uses fast path."""
        Point = namedtuple("Point", ["x", "y"])

        tree = {
            "point": Point(torch.ones(2), torch.zeros(2)),
            "nested": [Point(torch.ones(3), torch.ones(3) * 2)],
        }

        def mapper(node):
            if isinstance(node, torch.Tensor):
                return node + 1
            return node

        def fn(arg):
            return pytree.tree_map(mapper, arg)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        expected = fn(tree)
        result = compiled(tree)

        self.assertIsInstance(result["point"], Point)
        self.assertTrue(torch.allclose(result["point"].x, torch.ones(2) + 1))
        self.assertTrue(torch.allclose(result["point"].y, torch.zeros(2) + 1))
        self.assertIsInstance(result["nested"][0], Point)
        self.assertTrue(torch.allclose(result["nested"][0].x, torch.ones(3) + 1))
        self.assertTrue(torch.allclose(result["nested"][0].y, torch.ones(3) * 2 + 1))
        _assert_trees_allclose(self, expected, result)

    @parametrize_pytree_module
    def test_namedtuple_tree_map_multiple_trees(self, pytree_name: str, pytree) -> None:
        """Test tree_map with multiple namedtuple trees."""
        Point = namedtuple("Point", ["x", "y"])

        tree1 = {"point": Point(torch.ones(2), torch.zeros(2))}
        tree2 = {"point": Point(torch.ones(2) * 2, torch.ones(2) * 3)}

        def mapper(a, b):
            if isinstance(a, torch.Tensor):
                return a + b
            return a

        def fn(t1, t2):
            return pytree.tree_map(mapper, t1, t2)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        expected = fn(tree1, tree2)
        result = compiled(tree1, tree2)

        self.assertIsInstance(result["point"], Point)
        self.assertTrue(torch.allclose(result["point"].x, torch.ones(2) * 3))
        self.assertTrue(torch.allclose(result["point"].y, torch.ones(2) * 3))
        _assert_trees_allclose(self, expected, result)

    @parametrize_pytree_module
    def test_namedtuple_with_is_leaf(self, pytree_name: str, pytree) -> None:
        """Test tree_map with namedtuple and is_leaf predicate."""

        class Point(NamedTuple):
            x: int
            y: int

        tree = {"point": Point(torch.ones(2), torch.zeros(2)), "val": torch.ones(3)}

        def is_leaf_fn(node):
            # Treat Point as a leaf
            return isinstance(node, Point)

        def mapper(node):
            if isinstance(node, Point):
                return Point(node.x * 2, node.y * 2)
            if isinstance(node, torch.Tensor):
                return node + 10
            return node

        def fn(arg):
            return pytree.tree_map(mapper, arg, is_leaf=is_leaf_fn)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        expected = fn(tree)
        result = compiled(tree)

        self.assertIsInstance(result["point"], Point)
        self.assertTrue(torch.allclose(result["point"].x, torch.ones(2) * 2))
        self.assertTrue(torch.allclose(result["point"].y, torch.zeros(2) * 2))
        self.assertTrue(torch.allclose(result["val"], torch.ones(3) + 10))
        _assert_trees_allclose(self, expected, result)


@instantiate_parametrized_tests
class TreeMapWithPathCompileTests(TestCase):
    def setUp(self):
        super().setUp()
        torch._dynamo.reset()

    @parametrize_pytree_module_with_path
    def test_basic_nested_tree(self, pytree_name: str, pytree) -> None:
        """Keypaths are correctly constructed for nested dicts, lists, and tuples."""
        tree = {
            "tensor": torch.ones(2),
            "list": [torch.zeros(2), torch.ones(3)],
            "tuple": (torch.ones(4),),
        }

        collected = []

        def mapper(kp, x):
            collected.append(kp)
            return x + 1 if isinstance(x, torch.Tensor) else x

        def fn(arg):
            return pytree.tree_map_with_path(mapper, arg)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)

        # Eager reference
        collected.clear()
        expected = fn(tree)
        eager_keypaths = list(collected)

        # Compiled
        collected.clear()
        result = compiled(tree)
        compiled_keypaths = list(collected)

        _assert_trees_allclose(self, expected, result)
        self.assertEqual(eager_keypaths, compiled_keypaths)

    @parametrize_pytree_module_with_path
    def test_multiple_trees(self, pytree_name: str, pytree) -> None:
        """tree_map_with_path with multiple input trees."""
        tree1 = {"a": torch.ones(2), "b": [torch.zeros(3)]}
        tree2 = {"a": torch.ones(2) * 2, "b": [torch.ones(3) * 3]}

        def mapper(kp, x, y):
            return x + y

        def fn(t1, t2):
            return pytree.tree_map_with_path(mapper, t1, t2)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        expected = fn(tree1, tree2)
        result = compiled(tree1, tree2)
        _assert_trees_allclose(self, expected, result)

    @parametrize_pytree_module_with_path
    def test_is_leaf_predicate(self, pytree_name: str, pytree) -> None:
        """is_leaf stops traversal and passes the subtree as a leaf."""
        tree = {"a": [torch.ones(2), torch.zeros(2)]}

        def is_leaf_fn(node):
            return isinstance(node, list)

        collected_keypaths = []

        def mapper(kp, x):
            collected_keypaths.append(kp)
            if isinstance(x, list):
                return [t * 2 for t in x]
            return x

        def fn(arg):
            return pytree.tree_map_with_path(mapper, arg, is_leaf=is_leaf_fn)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)

        collected_keypaths.clear()
        fn(tree)
        eager_keypaths = list(collected_keypaths)

        collected_keypaths.clear()
        compiled(tree)
        compiled_keypaths = list(collected_keypaths)

        # The list should be treated as a single leaf with keypath (MappingKey("a"),)
        self.assertEqual(len(eager_keypaths), 1)
        self.assertEqual(eager_keypaths, compiled_keypaths)

    @parametrize_pytree_module_with_path
    def test_namedtuple_uses_getattr_key(self, pytree_name: str, pytree) -> None:
        """Namedtuple fields produce GetAttrKey in keypaths."""
        Point = namedtuple("Point", ["x", "y"])
        tree = {"point": Point(torch.ones(2), torch.zeros(2))}

        collected = []

        def mapper(kp, x):
            collected.append(kp)
            if isinstance(x, torch.Tensor):
                return x + 1
            return x

        def fn(arg):
            return pytree.tree_map_with_path(mapper, arg)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)

        collected.clear()
        expected = fn(tree)
        eager_keypaths = list(collected)

        collected.clear()
        result = compiled(tree)
        compiled_keypaths = list(collected)

        _assert_trees_allclose(self, expected, result)
        self.assertEqual(eager_keypaths, compiled_keypaths)

    @parametrize_pytree_module_with_path
    def test_deeply_nested_keypaths(self, pytree_name: str, pytree) -> None:
        """Deeply nested structures produce correct multi-level keypaths."""
        tree = {"outer": {"inner": [torch.ones(2)]}}

        collected = []

        def mapper(kp, x):
            collected.append(kp)
            return x * 2 if isinstance(x, torch.Tensor) else x

        def fn(arg):
            return pytree.tree_map_with_path(mapper, arg)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)

        collected.clear()
        expected = fn(tree)
        eager_keypaths = list(collected)

        collected.clear()
        result = compiled(tree)
        compiled_keypaths = list(collected)

        self.assertEqual(len(eager_keypaths), 1)
        self.assertEqual(len(eager_keypaths[0]), 3)  # outer -> inner -> [0]
        self.assertEqual(eager_keypaths, compiled_keypaths)
        _assert_trees_allclose(self, expected, result)

    @parametrize_pytree_module_with_path
    def test_keypath_values_used_in_computation(self, pytree_name: str, pytree) -> None:
        """The map function can use keypath values to influence the result."""
        from torch.utils._pytree import MappingKey

        tree = {"scale2": torch.ones(2), "scale3": torch.ones(2)}

        def mapper(kp, x):
            # Use the dict key name from the keypath to determine scaling
            key = kp[-1]
            if isinstance(key, MappingKey) and key.key == "scale3":
                return x * 3
            return x * 2

        def fn(arg):
            return pytree.tree_map_with_path(mapper, arg)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        expected = fn(tree)
        result = compiled(tree)
        _assert_trees_allclose(self, expected, result)

    @parametrize_pytree_module_with_path
    def test_user_defined_object_treated_as_leaf(
        self, pytree_name: str, pytree
    ) -> None:
        """Unregistered user-defined objects are leaves in tree_map_with_path."""

        class MyObj:
            def __init__(self, val):
                self.val = val

        tree = {"obj": MyObj(42), "tensor": torch.ones(2)}

        def mapper(kp, x):
            if isinstance(x, MyObj):
                return MyObj(x.val * 2)
            return x + 1

        def fn(arg):
            return pytree.tree_map_with_path(mapper, arg)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        result = compiled(tree)

        self.assertIsInstance(result["obj"], MyObj)
        self.assertEqual(result["obj"].val, 84)
        self.assertTrue(torch.allclose(result["tensor"], torch.ones(2) + 1))

    @parametrize_pytree_module_with_path
    def test_fallback_subtree_keeps_root_keypath(
        self, pytree_name: str, pytree
    ) -> None:
        """A subtree that falls back to tracing still sees keypaths from the root."""
        tree = [torch.ones(2), collections.deque([torch.zeros(2)])]

        def fn(arg):
            return pytree.tree_map_with_path(lambda kp, x: (kp, x + 1), arg)

        expected = fn(tree)
        result = torch.compile(fn, backend="eager", fullgraph=True)(tree)
        self.assertEqual(expected[0][0], result[0][0])
        self.assertEqual(expected[1][0][0], result[1][0][0])
        _assert_trees_allclose(self, expected, result)

    def test_optree_none_is_internal_node(self) -> None:
        """optree.tree_map_with_path does not call map_fn on None by default."""
        _require_optree(self)

        def fn(x):
            return optree.tree_map_with_path(
                lambda kp, v: "mapped" if v is None else v + 1, [x, None]
            )

        x = torch.ones(2)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertIsNone(result[1])
        self.assertEqual(result[0], x + 1)

    def test_optree_keypaths_match_eager(self) -> None:
        """optree passes raw keys, not torch.utils._pytree key entries."""
        _require_optree(self)

        def fn(x):
            return optree.tree_map_with_path(
                lambda kp, v: (kp, v + 1), {"a": [x, x], "b": (x,)}
            )

        x = torch.ones(2)
        expected = fn(x)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x)
        for key in ("a", "b"):
            for (ekp, ev), (rkp, rv) in zip(expected[key], result[key]):
                self.assertEqual(ekp, rkp)
                self.assertEqual(ev, rv)

    def test_symint_leaf_skips_fallback(self) -> None:
        """SymInt leaves are mapped directly instead of tracing the real tree_map."""

        def fn(x):
            return python_pytree.tree_map_with_path(lambda kp, v: v * 2, [x, x.size(0)])

        log_records = []
        handler = logging.Handler()
        handler.emit = log_records.append
        logger = logging.getLogger("torch._dynamo.variables.base")
        old_level = logger.level
        logger.setLevel(logging.DEBUG)
        logger.addHandler(handler)
        self.addCleanup(logger.removeHandler, handler)
        self.addCleanup(logger.setLevel, old_level)

        x = torch.ones(3)
        torch._dynamo.mark_dynamic(x, 0)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(result, fn(x))
        self.assertFalse(
            any("fastpath fallback" in r.getMessage() for r in log_records)
        )


if __name__ == "__main__":  # pragma: no cover
    run_tests()
