# Owner(s): ["module: onnx"]

import onnx

import torch
from torch.onnx._internal.fx.passes import type_promotion
from torch.testing._internal import common_utils
from torch.testing._internal.common_utils import HardwareClassification


# The following ops are ignored because we do not need these rules enabled for ONNX
IGNORED_OPS = {
    "pow",
    "pow_",
}


class TestGeneratedTypePromotionRuleSet(common_utils.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_generated_rule_set_is_up_to_date(self):
        generated_set = type_promotion._GENERATED_ATEN_TYPE_PROMOTION_RULE_SET
        latest_set = type_promotion.ElementwiseTypePromotionRuleSetGenerator.generate_from_torch_refs()
        latest_set = {rule for rule in latest_set if rule.op_name not in IGNORED_OPS}

        # Please update the list in torch/onnx/_internal/fx/passes/type_promotion.py following the instruction
        # if this test fails
        self.assertEqual(generated_set, latest_set)

    def test_initialize_type_promotion_table_succeeds(self):
        type_promotion.TypePromotionTable()


class TestFindCompatibleOpOverload(common_utils.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_selects_schema_compatible_overload(self):
        condition = torch.tensor([True, False])
        args = (condition, torch.tensor(0.0), -1000.0)

        overload = type_promotion.find_compatible_op_overload(
            torch.ops.aten.where, args, {}
        )

        self.assertEqual(overload, torch.ops.aten.where.ScalarOther)


@common_utils.instantiate_parametrized_tests
class TestTypePromotionONNXExport(common_utils.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @common_utils.parametrize("op_name", ("cat", "concat", "concatenate"))
    @common_utils.parametrize(
        "dtypes",
        (
            (torch.float16, torch.float32),
            (torch.float32, torch.float16),
            (torch.int32, torch.int64),
            (torch.float16, torch.float16),
        ),
    )
    @common_utils.parametrize("optimize", (False, True))
    def test_cat_aliases_promote_inputs(self, op_name, dtypes, optimize):
        op = getattr(torch, op_name)

        class Model(torch.nn.Module):
            def forward(self, x, y):
                return op([x, y], dim=-1).to(x.dtype)

        model = Model().eval()
        inputs = (
            torch.arange(8).reshape(2, 4).to(dtypes[0]),
            torch.arange(12).reshape(2, 6).to(dtypes[1]),
        )
        onnx_program = torch.onnx.export(
            model, inputs, dynamo=True, optimize=optimize, verbose=False
        )

        onnx.checker.check_model(onnx_program.model_proto, full_check=True)
        (actual,) = onnx_program(*inputs)
        self.assertEqual(actual, model(*inputs), rtol=0, atol=0)

    def test_where_with_bool_tensor_and_mixed_scalars_exports(self):
        class WhereModel(torch.nn.Module):
            def forward(self, condition):
                return torch.where(condition, 0, -1000.0)

        model = WhereModel().eval()
        condition = torch.randn(1, 1, 4, 4) > 0

        onnx_program = torch.onnx.export(
            model,
            (condition,),
            dynamo=True,
            verbose=False,
        )

        self.assertIsNotNone(onnx_program)


if __name__ == "__main__":
    common_utils.run_tests()
