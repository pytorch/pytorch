# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]

import random

from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor._dtensor_spec import DTensorSpec
from torch.distributed.tensor._op_schema import OpSchema, RuntimeSchemaInfo
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


class TestOpSchema(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_equality_checks_lists_of_dtensor_spec(self):
        """If x == y, then we must have h(x) == h(y)."""
        dts = DTensorSpec(mesh=None, placements=tuple(), tensor_meta=None)
        schema1 = OpSchema(op=None, args_schema=(dts, [dts]), kwargs_schema={})
        schema2 = OpSchema(op=None, args_schema=(dts, [dts, dts]), kwargs_schema={})
        # This is a regression test; these schemas used to compare equal.
        self.assertNotEqual(schema1, schema2)
        self.assertNotEqual(hash(schema1), hash(schema2))

    def test_equality_respects_static_attributes(self):
        def _get_sample_op_schemas(static_arg_val, static_kwarg_val):
            dts = DTensorSpec(mesh=None, placements=tuple(), tensor_meta=None)
            static_argnum = 2
            static_kwargkey = ["statickwarg"]
            annotated_schemas = [
                (False, False, None),
                (True, False, RuntimeSchemaInfo(static_argnum=static_argnum)),
                (False, True, RuntimeSchemaInfo(static_kwargkey=static_kwargkey)),
                (
                    True,
                    True,
                    RuntimeSchemaInfo(
                        static_argnum=static_argnum, static_kwargkey=static_kwargkey
                    ),
                ),
            ]

            # non-tensor args show up in hash iff the argnum is static/
            # kwargs show up in hash iff their name is in static_kwargkey.
            # random elements are random because they are not supposed to matter for
            # equality at all.
            args_schema = (dts, random.randint(1, 1000000), static_arg_val)
            kwargs_schema = {
                "ignoredkwarg": random.randint(1, 1000000),
                "statickwarg": static_kwarg_val,
            }
            return [
                (
                    has_static_arg,
                    has_static_kwarg,
                    OpSchema(
                        op=None,
                        args_schema=args_schema,
                        kwargs_schema=kwargs_schema,
                        schema_info=si,
                    ),
                )
                for (has_static_arg, has_static_kwarg, si) in annotated_schemas
            ]

        for lhs_has_static_arg, lhs_has_static_kwarg, lhs in _get_sample_op_schemas(
            1, 2
        ):
            # Static arg/kwarg both match
            for rhs_has_static_arg, rhs_has_static_kwarg, rhs in _get_sample_op_schemas(
                1, 2
            ):
                if (
                    lhs_has_static_arg == rhs_has_static_arg
                    and lhs_has_static_kwarg == rhs_has_static_kwarg
                ):
                    self.assertEqual(lhs, rhs)
                else:
                    self.assertNotEqual(lhs, rhs)

            # Static arg mismatch
            for rhs_has_static_arg, rhs_has_static_kwarg, rhs in _get_sample_op_schemas(
                3, 2
            ):
                if (
                    lhs_has_static_arg
                    or rhs_has_static_arg
                    or lhs_has_static_kwarg != rhs_has_static_kwarg
                ):
                    self.assertNotEqual(lhs, rhs)
                else:
                    self.assertEqual(lhs, rhs)

            # Static kwarg mismatch
            for rhs_has_static_arg, rhs_has_static_kwarg, rhs in _get_sample_op_schemas(
                1, 3
            ):
                if (
                    lhs_has_static_kwarg
                    or rhs_has_static_kwarg
                    or lhs_has_static_arg != rhs_has_static_arg
                ):
                    self.assertNotEqual(lhs, rhs)
                else:
                    self.assertEqual(lhs, rhs)

            # Static arg/kwarg both mismatch
            for rhs_has_static_arg, rhs_has_static_kwarg, rhs in _get_sample_op_schemas(
                3, 4
            ):
                if (
                    lhs_has_static_arg
                    or rhs_has_static_arg
                    or lhs_has_static_kwarg
                    or rhs_has_static_kwarg
                ):
                    self.assertNotEqual(lhs, rhs)
                else:
                    self.assertEqual(lhs, rhs)

    def test_no_dtensor_spec_leak_in_comparison_key(self):
        """Regression test for https://github.com/pytorch/pytorch/issues/181761.

        DTensor_OpSchema_recompute_comparison_key_impl used to release() the
        inner args_to_hash tuple before passing it to PyTuple_Pack on the
        no-static_kwargkey path, leaking one ref to every DTensorSpec in
        args_schema for the lifetime of the process.
        """
        import weakref

        dts = DTensorSpec(mesh=None, placements=tuple(), tensor_meta=None)
        ref = weakref.ref(dts)
        OpSchema(op=None, args_schema=(dts,), kwargs_schema={})
        del dts
        self.assertIsNone(ref(), "DTensorSpec leaked via OpSchema._comparison_key")

    @parametrize(
        "schema_info",
        [
            None,
            RuntimeSchemaInfo(),
            RuntimeSchemaInfo(static_kwargkey=[]),
            RuntimeSchemaInfo(static_kwargkey=["dtype"]),
        ],
    )
    def test_empty_and_ignored_kwargs_have_equal_keys(self, schema_info):
        dts = DTensorSpec(mesh=None, placements=tuple(), tensor_meta=None)
        empty = OpSchema(
            op=None, args_schema=(dts,), kwargs_schema={}, schema_info=schema_info
        )
        ignored = OpSchema(
            op=None,
            args_schema=(dts,),
            kwargs_schema={"scale": 1.0},
            schema_info=schema_info,
        )
        self.assertEqual(empty, ignored)
        self.assertEqual(hash(empty), hash(ignored))

    def test_tensor_kwargs_always_in_comparison_key(self):
        """Tensor kwargs are hashed even if schema_info does not name them."""
        dts = DTensorSpec(mesh=None, placements=tuple(), tensor_meta=None)
        shard = DTensorSpec(mesh=None, placements=(Shard(0),), tensor_meta=None)
        replicate = DTensorSpec(mesh=None, placements=(Replicate(),), tensor_meta=None)
        for schema_info in (
            None,
            RuntimeSchemaInfo(),
            RuntimeSchemaInfo(static_kwargkey=["dtype"]),
            RuntimeSchemaInfo(static_kwargkey=["bias"]),
        ):

            def make(**kwargs):
                return OpSchema(
                    op=None,
                    args_schema=(dts,),
                    kwargs_schema=kwargs,
                    schema_info=schema_info,
                )

            self.assertEqual(make(bias=shard), make(bias=shard))
            self.assertEqual(hash(make(bias=shard)), hash(make(bias=shard)))
            self.assertNotEqual(make(bias=shard), make(bias=replicate))
            self.assertNotEqual(hash(make(bias=shard)), hash(make(bias=replicate)))
            # The kwarg name matters, not only its spec.
            self.assertNotEqual(make(bias=shard), make(other=shard))
            self.assertNotEqual(make(bias=shard), make())
            # Non-tensor kwargs that schema_info does not name stay out of the key.
            self.assertEqual(make(bias=shard, scale=1.0), make(bias=shard, scale=2.0))

    def test_tensor_kwargs_with_static_kwargkey(self):
        """A tensor kwarg is hashed next to the named non-tensor kwargs."""
        dts = DTensorSpec(mesh=None, placements=tuple(), tensor_meta=None)
        shard = DTensorSpec(mesh=None, placements=(Shard(0),), tensor_meta=None)
        replicate = DTensorSpec(mesh=None, placements=(Replicate(),), tensor_meta=None)
        schema_info = RuntimeSchemaInfo(static_kwargkey=["dtype", "sizes"])

        def make(**kwargs):
            return OpSchema(
                op=None,
                args_schema=(dts,),
                kwargs_schema=kwargs,
                schema_info=schema_info,
            )

        self.assertEqual(make(dtype=1, out=shard), make(dtype=1, out=shard))
        self.assertNotEqual(make(dtype=1, out=shard), make(dtype=2, out=shard))
        self.assertNotEqual(make(dtype=1, out=shard), make(dtype=1, out=replicate))
        # A static kwarg that is not passed hashes as None.
        self.assertEqual(make(), make(dtype=None))
        self.assertNotEqual(make(), make(dtype=1))
        # A list value is hashable.
        self.assertEqual(hash(make(sizes=[1, 2])), hash(make(sizes=[1, 2])))
        self.assertNotEqual(make(sizes=[1, 2]), make(sizes=[2, 1]))

    def test_no_dtensor_spec_leak_with_tensor_kwargs(self):
        """Tensor kwargs in the comparison key must not leak references."""
        import weakref

        dts = DTensorSpec(mesh=None, placements=tuple(), tensor_meta=None)
        out = DTensorSpec(mesh=None, placements=(Replicate(),), tensor_meta=None)
        refs = [weakref.ref(dts), weakref.ref(out)]
        for schema_info in (None, RuntimeSchemaInfo(static_kwargkey=["dtype"])):
            OpSchema(
                op=None,
                args_schema=(dts,),
                kwargs_schema={"dtype": 1, "out": out},
                schema_info=schema_info,
            )
        del dts, out
        self.assertEqual([ref() for ref in refs], [None, None])


instantiate_parametrized_tests(TestOpSchema)


if __name__ == "__main__":
    run_tests()
