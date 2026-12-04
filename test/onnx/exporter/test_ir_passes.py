# Owner(s): ["module: onnx"]
"""Unit tests for the _ir_passes module."""

from __future__ import annotations

import numpy as np
import onnx_ir as ir

import torch
from torch.onnx._internal.exporter import _errors, _ir_passes
from torch.testing._internal import common_utils
from torch.testing._internal.common_utils import HardwareClassification


@common_utils.instantiate_parametrized_tests
class ONNXIRPassesTest(common_utils.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @common_utils.parametrize(
        "shape_expr, expected_shape_expr",
        [
            ("2*s1", "batch_size*sequence_length"),
            ("s11/s1", "past_sequence_length/sequence_length"),
            ("(s1 + s11)*2", "(masked_sequence_length)*batch_size"),
        ],
    )
    def test__replace_names_in_rename_axis(self, shape_expr, expected_shape_expr):
        rename_mapping = {
            "s1 + s11": "masked_sequence_length",
            "s11": "past_sequence_length",
            "s1": "sequence_length",
            "2": "batch_size",
        }
        new_shape_expr = _ir_passes._replace_names(shape_expr, rename_mapping)
        self.assertEqual(new_shape_expr, expected_shape_expr)

    def test_rename_axis_succeeds_when_mapping_is_not_sorted_and_contains_the_str_not_in_the_model(
        self,
    ):
        model = ir.Model(
            ir.Graph(
                inputs=[
                    ir.Value(
                        name="input_0",
                        type=ir.DataType.FLOAT,
                        shape=ir.Shape(["s0", "s1"]),
                    ),
                    ir.Value(
                        name="input_1",
                        type=ir.DataType.FLOAT,
                        shape=ir.Shape(["s0 + s2", "s1 + s2"]),
                    ),
                    ir.Value(
                        name="input_2",
                        type=ir.DataType.FLOAT,
                        shape=ir.Shape(["s1/(s1 + s2)*2", "(s1 + s2)*2"]),
                    ),
                ],
                outputs=[
                    ir.Value(
                        name="output", type=ir.DataType.FLOAT, shape=ir.Shape("s99")
                    )
                ],
                nodes=[],
            ),
            ir_version=9,
            producer_name="pytorch",
            producer_version=torch.__version__,
        )

        mapping = {
            "s1": "sequence_length",
            "s2": "past_sequence_length",
            "s0": "batch_size",
            "s1 + s2": "masked_sequence_length",
            "s3": "extra_sequence_length",
        }
        _ir_passes.rename_axis(model, mapping)

        self.assertEqual(
            model.graph.inputs[0].shape, ir.Shape(["batch_size", "sequence_length"])
        )
        self.assertEqual(
            model.graph.inputs[1].shape,
            ir.Shape(["batch_size + past_sequence_length", "masked_sequence_length"]),
        )
        self.assertEqual(
            model.graph.inputs[2].shape,
            ir.Shape(
                [
                    "sequence_length/(masked_sequence_length)*2",
                    "(masked_sequence_length)*2",
                ]
            ),
        )

    @staticmethod
    def _make_reduce_model(op_type, noop, axes_values, opset_version=13):
        """Build a one-node model with a Reduce node carrying noop_with_empty_axes."""
        x = ir.Value(
            name="x",
            type=ir.DataType.FLOAT,
            shape=ir.Shape([3, 4]),
        )
        inputs = [x]
        if axes_values is not None:
            axes = ir.Value(
                name="axes",
                type=ir.DataType.INT64,
                shape=ir.Shape([len(axes_values)]),
            )
            axes.const_value = np.array(axes_values, dtype=np.int64)
            inputs.append(axes)
        y = ir.Value(
            name="y",
            type=ir.DataType.FLOAT,
            shape=ir.Shape([4]),
        )
        node = ir.Node(
            "",
            op_type,
            inputs,
            attributes={
                "noop_with_empty_axes": ir.AttrInt64("noop_with_empty_axes", noop),
                "keepdims": ir.AttrInt64("keepdims", 0),
            },
            outputs=[y],
            name="reduce",
        )
        graph = ir.Graph(inputs=[x], outputs=[y], nodes=[node])
        if axes_values is not None:
            graph.register_initializer(inputs[1])
        model = ir.Model(
            graph,
            ir_version=9,
            producer_name="pytorch",
            producer_version=torch.__version__,
        )
        model.opset_imports[""] = opset_version
        return model

    @common_utils.parametrize(
        "op_type",
        [
            "ReduceSum",
            "ReduceProd",
            "ReduceLogSumExp",
            "ReduceMean",
            "ReduceMax",
            "ReduceMin",
        ],
    )
    def test_drop_noop_with_empty_axes_below_opset_18(self, op_type):
        # Regression test for https://github.com/pytorch/pytorch/issues/206988
        model = self._make_reduce_model(op_type, noop=0, axes_values=[0])
        _ir_passes.drop_noop_with_empty_axes_below_opset_18(model)
        node = next(iter(model.graph))
        self.assertNotIn("noop_with_empty_axes", node.attributes)
        self.assertIn("keepdims", node.attributes)

    def test_drop_noop_with_empty_axes_without_axes_input(self):
        model = self._make_reduce_model("ReduceMean", noop=0, axes_values=None)
        _ir_passes.drop_noop_with_empty_axes_below_opset_18(model)
        node = next(iter(model.graph))
        self.assertNotIn("noop_with_empty_axes", node.attributes)

    def test_drop_noop_with_empty_axes_with_empty_axes(self):
        model = self._make_reduce_model("ReduceSum", noop=0, axes_values=[])
        _ir_passes.drop_noop_with_empty_axes_below_opset_18(model)
        node = next(iter(model.graph))
        self.assertNotIn("noop_with_empty_axes", node.attributes)

    def test_drop_noop_with_empty_axes_kept_at_opset_18(self):
        model = self._make_reduce_model(
            "ReduceSum", noop=0, axes_values=[0], opset_version=18
        )
        _ir_passes.drop_noop_with_empty_axes_below_opset_18(model)
        node = next(iter(model.graph))
        self.assertIn("noop_with_empty_axes", node.attributes)

    def test_drop_noop_with_empty_axes_one_with_non_empty_axes(self):
        model = self._make_reduce_model("ReduceSum", noop=1, axes_values=[0])
        _ir_passes.drop_noop_with_empty_axes_below_opset_18(model)
        node = next(iter(model.graph))
        self.assertNotIn("noop_with_empty_axes", node.attributes)

    def test_drop_noop_with_empty_axes_one_with_empty_axes_raises(self):
        model = self._make_reduce_model("ReduceSum", noop=1, axes_values=[])
        with self.assertRaises(_errors.ConversionError):
            _ir_passes.drop_noop_with_empty_axes_below_opset_18(model)

    def test_drop_noop_with_empty_axes_one_without_axes_raises(self):
        model = self._make_reduce_model("ReduceMean", noop=1, axes_values=None)
        with self.assertRaises(_errors.ConversionError):
            _ir_passes.drop_noop_with_empty_axes_below_opset_18(model)


if __name__ == "__main__":
    common_utils.run_tests()
