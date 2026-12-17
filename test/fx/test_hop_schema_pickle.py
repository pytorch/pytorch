# Owner(s): ["module: fx"]

import unittest
from unittest.mock import patch

import torch
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)
from torch.utils._import_utils import import_dill


dill = import_dill()
HAS_DILL = dill is not None


@instantiate_parametrized_tests
class TestHopSchemaPickle(TestCase):
    """Tests for HopSchema pickling support."""

    hw_classification = HardwareClassification.GENERIC

    def test_hop_schema_pickle_roundtrip(self):
        """
        Test that a HopSchema can be pickled and unpickled correctly.
        The schema should be reconstructed from its string representation.
        """
        import pickle

        from torch._higher_order_ops.schema import HopSchema

        schema = HopSchema(
            name="test_op",
            overload_name="",
            arguments=[],
            returns=[],
            is_vararg=False,
            is_varret=False,
            schema_tree_spec=None,
        )
        pickled = pickle.dumps(schema)
        unpickled = pickle.loads(pickled)
        self.assertIsInstance(unpickled, HopSchema)
        self.assertEqual(unpickled.name, "test_op")
        self.assertEqual(unpickled.is_vararg, False)
        self.assertEqual(unpickled.is_varret, False)
        self.assertIsNone(unpickled.tree_spec)

    def test_hop_schema_pickle_with_arguments(self):
        """
        Test that a HopSchema with arguments can be pickled and unpickled.
        """
        import pickle

        from torch._higher_order_ops.schema import HopSchema

        tensor_type = torch._C.TensorType.get()
        arg = torch._C.Argument("x", tensor_type, None, None, False, None)
        ret = torch._C.Argument("", tensor_type, None, None, False, None)
        schema = HopSchema(
            name="test_op_with_args",
            overload_name="",
            arguments=[arg],
            returns=[ret],
            is_vararg=True,
            is_varret=True,
            schema_tree_spec=None,
        )
        pickled = pickle.dumps(schema)
        unpickled = pickle.loads(pickled)
        self.assertIsInstance(unpickled, HopSchema)
        self.assertEqual(unpickled.name, "test_op_with_args")
        self.assertEqual(len(unpickled.arguments), 1)
        self.assertEqual(len(unpickled.returns), 1)
        self.assertEqual(unpickled.is_vararg, True)
        self.assertEqual(unpickled.is_varret, True)
        self.assertEqual(unpickled, schema)

    @parametrize("protocol", [2, 3, 4, 5])
    @parametrize("is_vararg", [False, True])
    @parametrize("is_varret", [False, True])
    @parametrize("nested", [False, True])
    def test_hop_schema_pickle_metadata(self, protocol, is_vararg, is_varret, nested):
        import pickle

        from torch._higher_order_ops.schema import HopSchema
        from torch.utils import _pytree as pytree

        inputs = ([1, {"x": 2}], {"kw": (3, 4)})
        tree_spec = pytree.tree_flatten(inputs)[1] if nested else None
        base_schema = torch._C.parse_schema(
            "test_op.overload(Tensor(a!) x) -> Tensor(a)"
        )
        schema = HopSchema(
            base_schema.name,
            base_schema.overload_name,
            base_schema.arguments,
            base_schema.returns,
            is_vararg,
            is_varret,
            tree_spec,
        )
        restored, restored_spec = pickle.loads(
            pickle.dumps((schema, tree_spec), protocol=protocol)
        )
        self.assertIs(type(restored), HopSchema)
        self.assertEqual(restored, schema)
        self.assertEqual(restored.is_vararg, is_vararg)
        self.assertEqual(restored.is_varret, is_varret)
        self.assertEqual(restored.tree_spec, tree_spec)
        self.assertIs(restored.tree_spec, restored_spec)
        if nested:
            self.assertEqual(pytree.tree_unflatten([1, 2, 3, 4], restored_spec), inputs)

    @parametrize("protocol", [2, 3, 4, 5])
    def test_hop_schema_pickle_legacy_state(self, protocol):
        import pickle

        from torch._higher_order_ops.schema import HopSchema

        schema = HopSchema("test_op", "", [], [], True, True, None)
        with patch.object(
            HopSchema, "__getstate__", torch._C.FunctionSchema.__getstate__
        ):
            pickled = pickle.dumps(schema, protocol=protocol)
        restored = pickle.loads(pickled)
        self.assertIs(type(restored), HopSchema)
        self.assertEqual(restored, schema)
        self.assertEqual(vars(restored), {})

    @parametrize("serializer", ["pickle", "dill", "graph", "copy", "deepcopy"])
    def test_hop_schema_pickle_defaults(self, serializer):
        import copy
        import pickle

        from torch._higher_order_ops.schema import HopSchema
        from torch.utils import _pytree as pytree

        base_schema = torch._C.parse_schema(
            "test_op.overload(Tensor(a!) x, int[] sizes=[2, 4], *, bool flag=False) -> Tensor(a)"
        )
        tree_spec = pytree.tree_flatten(([1, 2], {"flag": False}))[1]
        schema = HopSchema(
            base_schema.name,
            base_schema.overload_name,
            base_schema.arguments,
            base_schema.returns,
            False,
            False,
            tree_spec,
        )
        if serializer == "pickle":
            restored = pickle.loads(pickle.dumps(schema))
        elif serializer == "dill":
            if not HAS_DILL:
                self.skipTest("dill not available")
            restored = dill.loads(dill.dumps(schema))
        elif serializer == "graph":
            from torch._subclasses.fake_tensor import FakeTensorMode
            from torch.fx._graph_pickler import GraphPickler

            restored = GraphPickler.loads(GraphPickler.dumps(schema), FakeTensorMode())
        else:
            restored = getattr(copy, serializer)(schema)
        self.assertIs(type(restored), HopSchema)
        self.assertEqual(restored, schema)
        self.assertEqual(restored.is_vararg, False)
        self.assertEqual(restored.is_varret, False)
        self.assertEqual(restored.tree_spec, tree_spec)

    @unittest.skipUnless(HAS_DILL, "dill not available")
    def test_hop_schema_in_graph_metadata(self):
        from torch._higher_order_ops.schema import HopSchema
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx._graph_pickler import GraphPickler
        from torch.utils import _pytree as pytree

        gm = torch.fx.symbolic_trace(lambda x: x + 1)
        tree_spec = pytree.tree_flatten(([1, 2], {"flag": False}))[1]
        schema = HopSchema("test_op", "", [], [], False, False, tree_spec)
        gm.graph.output_node().meta["hop_schema"] = schema
        restored = GraphPickler.loads(GraphPickler.dumps(gm), FakeTensorMode())
        restored_schema = restored.graph.output_node().meta["hop_schema"]
        self.assertIs(type(restored_schema), HopSchema)
        self.assertEqual(restored_schema, schema)
        self.assertEqual(restored_schema.is_vararg, False)
        self.assertEqual(restored_schema.is_varret, False)
        self.assertEqual(restored_schema.tree_spec, tree_spec)
        restored.recompile()
        self.assertEqual(restored(torch.tensor([1, 2])), gm(torch.tensor([1, 2])))


if __name__ == "__main__":
    run_tests()
