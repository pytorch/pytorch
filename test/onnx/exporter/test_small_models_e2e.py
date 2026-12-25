# Owner(s): ["module: onnx"]
"""Unit tests for the onnx dynamo exporter."""

from __future__ import annotations

import logging

import onnx

import onnx_ir as ir
import pytest
import transformers

import torch
import torch.ao.quantization.fx._decomposed
from torch.onnx._internal.exporter import (
    _constants,
    _core,
    _registration,
    _testing as onnx_testing,
)
from torch.testing._internal import common_utils
from torch.testing._internal.common_utils import HardwareClassification
from torch.utils import _pytree as torch_pytree


class _WithExport:
    def export(self, model, args=(), kwargs=None, **options) -> torch.onnx.ONNXProgram:
        if isinstance(model, torch.nn.Module):
            model = model.eval()
        onnx_program = torch.onnx.export(
            model,
            args,
            kwargs=kwargs,
            dynamo=True,
            verbose=False,
            **options,
        )
        if onnx_program is None:
            raise AssertionError("Exported ONNX program is None")
        return onnx_program


@common_utils.instantiate_parametrized_tests
class DynamoExporterTest(common_utils.TestCase, _WithExport):
    hw_classification = HardwareClassification.GENERIC

    def test_insert_contiguous_between_transpose_and_view(self):
        class Model(torch.nn.Module):
            def forward(self, query, key, value):
                res = torch.nn.functional.scaled_dot_product_attention(
                    query, key, value
                )
                rest = res.transpose(0, 1)
                return rest.view(8, 32, 128 * 64)

        model = Model()

        query = torch.rand(32, 8, 128, 64, dtype=torch.float16)
        key = torch.rand(32, 8, 128, 64, dtype=torch.float16)
        value = torch.rand(32, 8, 128, 64, dtype=torch.float16)

        ep = torch.export.export(model, (query, key, value), strict=False)
        self.assertNotIn("call_method", str(ep.graph))

        onnx_program = self.export(model, (query, key, value))
        onnx_testing.assert_onnx_program(onnx_program, atol=1e-3, rtol=1)

    def test_constant_complex(self):
        class MulModule(torch.nn.Module):
            def forward(self, x):
                y = 2 + 3j
                return torch.ops.aten.mul(x, y)

        # Example usage with complex inputs
        x = torch.tensor(
            [[1.0 + 2.0j, 3.0 + 4.0j], [5.0 + 6.0j, 7.0 + 8.0j]], dtype=torch.complex64
        )

        onnx_program = self.export(MulModule(), (x,))
        onnx_testing.assert_onnx_program(onnx_program)

    def test_pow_does_not_trigger_type_promotion(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x**2.0

        x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float16)

        onnx_program = self.export(Model(), (x,))
        onnx_testing.assert_onnx_program(onnx_program)
        self.assertNotIn("Cast", [node.op_type for node in onnx_program.model.graph])

    @common_utils.parametrize(
        "fn",
        [
            common_utils.subtest(lambda a, b: a + b, name="tensor"),
            common_utils.subtest(lambda a, b: a + True, name="scalar"),
            common_utils.subtest(
                lambda a, b: torch.add(a, b, alpha=False), name="alpha_zero"
            ),
        ],
    )
    def test_add_bool(self, fn):
        class Model(torch.nn.Module):
            def forward(self, a, b):
                return fn(a, b)

        a = torch.tensor([True, False, False])
        b = torch.tensor([True, True, False])

        onnx_program = self.export(Model(), (a, b))
        onnx_testing.assert_onnx_program(onnx_program)
        self.assertNotIn("Add", [node.op_type for node in onnx_program.model.graph])

    def test_onnx_export_conditional(self):
        class CondModel(torch.nn.Module):
            def forward(self, x):
                def true_fn(x):
                    return x + 1.0

                def false_fn(x):
                    return x - 42.0

                y = torch.cond(x.sum() > 0, true_fn, false_fn, [x])
                return y

        onnx_program = self.export(CondModel(), (torch.tensor([1, 2]),))
        onnx_model = onnx_program.model
        self.assertIn("If", [node.op_type for node in onnx_model.graph])
        onnx_testing.assert_onnx_program(onnx_program)
        # Test different branches
        onnx_testing.assert_onnx_program(onnx_program, args=(torch.tensor([-1, -2]),))

    def test_onnx_export_nested_conditional_and_nested_weights(self):
        class Submodule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # Nested weight
                self.weight = torch.nn.Parameter(torch.tensor([100.0]))

            def forward(self, x):
                def true_fn(x):
                    return x * self.weight

                def false_fn(x):
                    return x / self.weight

                y = torch.cond(x.sum() <= 0, true_fn, false_fn, [x])
                return y

        class CondModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.submodule = Submodule()
                self.weight = torch.nn.Parameter(torch.tensor([42.0]))

            def forward(self, x):
                def true_fn(x):
                    return self.submodule(x - self.weight)

                def false_fn(x):
                    return x - self.weight

                y = torch.cond(x.sum() > 0, true_fn, false_fn, [x])
                return y

        onnx_program = self.export(CondModel(), (torch.tensor([1, 2]),))
        onnx_testing.assert_onnx_program(onnx_program)
        onnx_testing.assert_onnx_program(onnx_program, args=(torch.tensor([0, 0]),))
        onnx_testing.assert_onnx_program(onnx_program, args=(torch.tensor([43, 43]),))

    def test_onnx_export_conditional_multi_outputs(self):
        class CondModel(torch.nn.Module):
            def forward(self, x):
                z = torch.ones_like(x)

                def true_fn(x, z):
                    x = x + 1.0
                    z = z * 1.0
                    return x, z

                def false_fn(x, z):
                    x = x - 1.0
                    z = z * 0.0
                    return x, z

                x = torch.cond(x.sum() > 0, true_fn, false_fn, (x, z))
                return x, z

        onnx_program = self.export(CondModel(), (torch.tensor([1, 2]),))
        onnx_testing.assert_onnx_program(onnx_program)
        onnx_testing.assert_onnx_program(onnx_program, args=(torch.tensor([-1, -2]),))

    def test_onnx_export_while_loop_nested(self):
        class Nested(torch.nn.Module):
            def forward(self, ci, cj, a, b):
                def cond_fn(i1, j1, x1, y1):
                    return i1 > 0

                def body_fn(i1, j1, x1, y1):
                    def cond_fn_nested(i2, j2, x2, y2):
                        return j2 > 0

                    def body_fn_nested(i2, j2, x2, y2):
                        return i2.clone(), j2 - 1, x2 + 3.14, y2 - 2.71

                    i1, j1, x1, y1 = torch.ops.higher_order.while_loop(
                        cond_fn_nested, body_fn_nested, [i1, j1, x1, y1], []
                    )
                    return i1 - 1, j1.clone(), x1 * 2, y1 / 2

                return torch.ops.higher_order.while_loop(
                    cond_fn, body_fn, [ci, cj, a, b], []
                )

        onnx_program = self.export(
            Nested(),
            (torch.tensor(2), torch.tensor(3), torch.tensor(1.0), torch.tensor(2.0)),
        )
        onnx_testing.assert_onnx_program(onnx_program)

    def test_onnx_export_while_loop_int_carry(self):
        class IntCarry(torch.nn.Module):
            def forward(self, x):
                def cond_fn(it, x):
                    return it < x.shape[0]

                def body_fn(it, x):
                    x_clone = x.clone()
                    # Need these checks to select from x
                    torch._check(it >= 0)
                    torch._check(it < x.shape[0])
                    x_clone.select(0, it).copy_(x_clone.select(0, it) + it)
                    return it + 1, x_clone

                # We invoke the hop directly to avoid triggering dynamo tracing
                out_it, out_x = torch.ops.higher_order.while_loop(
                    cond_fn, body_fn, (0, x), tuple()
                )
                # We need torch._check to use it in torch.ones call
                torch._check(out_it > 0)
                return (
                    out_it + 1,
                    out_it + out_x,
                    out_it < x.shape[0],
                    torch.ones(out_it * 2),
                )

        onnx_program = self.export(
            IntCarry(),
            (torch.tensor([10.0, 20.0, 30.0]),),
        )
        onnx_testing.assert_onnx_program(onnx_program)

    @common_utils.parametrize("opset_version", [18, 20])
    def test_onnx_export_cond_inside_while_loop(self, opset_version: int):
        class CondInLoop(torch.nn.Module):
            def forward(self, x):
                def cond_fn(i, acc):
                    return i.sum() < 2

                def body_fn(i, acc):
                    step = torch.cond(
                        i.sum() < 1,
                        lambda u: u * 2.0,
                        lambda u: u + 1.0,
                        (acc,),
                    )
                    return i + 1, step

                return torch.while_loop(cond_fn, body_fn, (torch.zeros(1), x))

        x = torch.randn(2, 3)
        registry = _registration.ONNXRegistry.from_torchlib(opset_version=opset_version)
        raw_program = _core.export(
            CondInLoop().eval(),
            (x,),
            registry=registry,
            opset_version=None,
            optimize=False,
            verbose=False,
        )
        self.assertEqual(
            raw_program.model.opset_imports[_constants.LOCAL_FUNCTION_DOMAIN], 1
        )
        nested_funcs = [
            func
            for func in raw_program.model.functions.values()
            if _constants.LOCAL_FUNCTION_DOMAIN in func.opset_imports
        ]
        self.assertGreater(len(nested_funcs), 0)
        for func in nested_funcs:
            self.assertEqual(func.opset_imports[_constants.LOCAL_FUNCTION_DOMAIN], 1)

        onnx_program = self.export(CondInLoop(), (x,), opset_version=opset_version)
        self.assertEqual(onnx_program.model.opset_imports[""], opset_version)
        onnx_testing.assert_onnx_program(onnx_program)
        onnx_testing.assert_onnx_program(onnx_program, args=(torch.randn(2, 3),))

    def test_onnx_export_while_loop_and_cond_inside_cond(self):
        class LoopAndCondInCond(torch.nn.Module):
            def forward(self, x):
                def true_fn(u):
                    return torch.while_loop(
                        lambda i, a: i.sum() < 2,
                        lambda i, a: (i + 1, a * 2.0),
                        (torch.zeros(1), u),
                    )[1]

                def false_fn(u):
                    return torch.cond(
                        u.sum() < -1,
                        lambda v: v - 1.0,
                        lambda v: v + 3.0,
                        (u,),
                    )

                return torch.cond(x.sum() > 0, true_fn, false_fn, (x,))

        onnx_program = self.export(
            LoopAndCondInCond(), (torch.tensor([1.0, 2.0]),), opset_version=18
        )
        onnx_testing.assert_onnx_program(onnx_program)
        onnx_testing.assert_onnx_program(
            onnx_program, args=(torch.tensor([-2.0, -3.0]),)
        )
        onnx_testing.assert_onnx_program(
            onnx_program, args=(torch.tensor([-0.2, -0.3]),)
        )

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_onnx_export_invoke_subgraph_with_nested_cond(self):
        @torch.compiler.nested_compile_region
        def simple_block(x):
            return x * 2.0 + 1.0

        class InvokeAndNestedCond(torch.nn.Module):
            def forward(self, x):
                y = simple_block(x) + simple_block(x) + simple_block(x)

                def true_fn(u):
                    return torch.cond(
                        u.sum() > 1,
                        lambda v: v * 3.0,
                        lambda v: v - 1.0,
                        (u,),
                    )

                def false_fn(u):
                    return u + 5.0

                return torch.cond(y.sum() > 0, true_fn, false_fn, (y,))

        x = torch.randn(2, 3)
        ep = torch.export.export(InvokeAndNestedCond(), (x,), strict=True)
        self.assertTrue(
            any(
                n.target is torch.ops.higher_order.invoke_subgraph
                for n in ep.graph.nodes
            )
        )
        onnx_program = self.export(ep, opset_version=18)
        onnx_testing.assert_onnx_program(onnx_program, args=(x,), strategy=None)
        onnx_testing.assert_onnx_program(
            onnx_program, args=(-torch.ones(2, 3),), strategy=None
        )

    def test_empty(self):
        class EmptyModel(torch.nn.Module):
            def forward(self, x):
                return torch.empty(x.size(), dtype=torch.int64)

        # Since `torch.empty` returns tensor with uninitialized data, we cannot
        # test this under `test_fx_to_onnx_with_onnxruntime.py` with result comparison.
        _ = self.export(EmptyModel(), (torch.randn(1, 2),))

    def test_multiple_outputs_op_with_evaluator(self):
        class TopKModel(torch.nn.Module):
            def forward(self, x):
                values, _ = torch.topk(x, 3)
                return torch.sum(values)

        onnx_program = self.export(
            TopKModel(), (torch.arange(1.0, 6.0, requires_grad=True),)
        )
        onnx_testing.assert_onnx_program(onnx_program)

    def test_exported_program_torch_distributions_normal_Normal(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                self.normal = torch.distributions.normal.Normal(0, 1)
                super().__init__()

            def forward(self, x):
                return self.normal.sample(x.shape)

        with torch.no_grad():
            exported_program = torch.export.export(
                Model(), args=(torch.randn(2),), strict=False
            )
            _ = self.export(exported_program)

    @common_utils.parametrize(
        "float8_type, onnx_type",
        [
            common_utils.subtest(
                (torch.float8_e5m2, ir.DataType.FLOAT8E5M2),
                name="torch_float8_e5m2",
            ),
            common_utils.subtest(
                (torch.float8_e5m2fnuz, ir.DataType.FLOAT8E5M2FNUZ),
                name="torch_float8_e5m2fnuz",
            ),
            common_utils.subtest(
                (torch.float8_e4m3fn, ir.DataType.FLOAT8E4M3FN),
                name="torch_float8_e4m3fn",
            ),
            common_utils.subtest(
                (torch.float8_e4m3fnuz, ir.DataType.FLOAT8E4M3FNUZ),
                name="torch_float8_e4m3fnuz",
            ),
        ],
    )
    def test_float8_support(self, float8_type: torch.dtype, onnx_type: ir.DataType):
        class Float8Module(torch.nn.Module):
            def forward(self, input: torch.Tensor):
                input = input.to(float8_type)
                return input

        onnx_program = self.export(Float8Module(), (torch.randn(1, 2),))
        self.assertEqual(onnx_program.model.graph.outputs[0].dtype, onnx_type)

    def test_float4_support(self):
        class Float4Module(torch.nn.Module):
            def forward(self):
                return torch.empty([1], dtype=torch.float4_e2m1fn_x2)

        onnx_program = self.export(Float4Module(), optimize=False)
        output = onnx_program.model.graph.outputs[0]
        self.assertEqual(output.dtype, ir.DataType.FLOAT4E2M1)
        # The shape is [*shape[:-1], shape[-1]*2] because ONNX stores the shape of the unpacked tensor
        self.assertEqual(output.shape.numpy(), [2])

    def test_bfloat16_support(self):
        class BfloatModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # Test parameters
                self.param = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.bfloat16))

            def forward(self, x):
                # Test constant tensors are stored as bfloat16
                const = torch.tensor(1.0, dtype=torch.bfloat16)
                return x * const * self.param

        input = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
        onnx_program = self.export(BfloatModel(), (input,), optimize=False)
        initializers = onnx_program.model.graph.initializers.values()
        self.assertEqual(len(initializers), 2)
        for initializer in initializers:
            self.assertEqual(initializer.dtype, ir.DataType.BFLOAT16)
        self.assertEqual(onnx_program.model.graph.inputs[0].dtype, ir.DataType.BFLOAT16)
        self.assertEqual(
            onnx_program.model.graph.outputs[0].dtype, ir.DataType.BFLOAT16
        )

    def test_export_with_logging_logger(self):
        logger = logging.getLogger(__name__)

        class LoggingLoggerModule(torch.nn.Module):
            def forward(self, x):
                logger.info("abc")
                return x + 1

        onnx_program = self.export(LoggingLoggerModule(), (torch.tensor(1),))
        onnx_testing.assert_onnx_program(onnx_program)

    def test_export_with_hf_logging_logger(self):
        logger = transformers.utils.logging.get_logger(__name__)

        class HFLoggingLoggerModule(torch.nn.Module):
            def forward(self, x):
                logger.warning_once("abc")
                return x + 1

        onnx_program = self.export(HFLoggingLoggerModule(), (torch.tensor(1),))
        onnx_testing.assert_onnx_program(onnx_program)

    def test_export_with_print(self):
        class PrintModule(torch.nn.Module):
            def forward(self, x):
                print("abc")
                return x + 1

        onnx_program = self.export(PrintModule(), (torch.tensor(1),))
        onnx_testing.assert_onnx_program(onnx_program)

    def test_export_with_dynamic_input(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x + 1.0

        dim0 = torch.export.Dim("dim0")
        onnx_program = self.export(
            Model(),
            (torch.randn(2, 3, 4, dtype=torch.float),),
            dynamic_shapes=({0: dim0},),
        )

        onnx_testing.assert_onnx_program(
            onnx_program, args=(torch.randn(3, 3, 4, dtype=torch.float),)
        )

    def test_dynamic_shape_bilstm_batch_first(self):
        class BiLSTM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = torch.nn.LSTM(4, 3, batch_first=True, bidirectional=True)

            def forward(self, x):
                out, _ = self.lstm(x)
                return out

        time = torch.export.Dim("time")
        onnx_program = self.export(
            BiLSTM(),
            (torch.randn(2, 5, 4),),
            input_names=["x"],
            dynamic_shapes={"x": {1: time}},
            optimize=False,
        )
        self.assertEqual(onnx_program.model.graph.inputs[0].shape[1].value, "time")
        onnx_testing.assert_onnx_program(onnx_program, args=(torch.randn(2, 7, 4),))

    @common_utils.parametrize("rnn_class", [torch.nn.LSTM, torch.nn.GRU])
    def test_dynamic_shape_manual_bidirectional_rnn(self, rnn_class):
        def reverse(x, mask):
            positions = torch.ones_like(mask, dtype=torch.long).cumsum(dim=1) - 1
            lengths = (~mask).to(dtype=torch.long).sum(dim=1).unsqueeze(1)
            source = torch.where(
                positions < lengths, lengths - 1 - positions, positions
            ).clamp_min(0)
            return x.gather(1, source.unsqueeze(-1).expand_as(x))

        class ManualBidirectionalRnn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.forward_rnn = rnn_class(4, 3, batch_first=True)
                self.backward_rnn = rnn_class(4, 3, batch_first=True)

            def forward(self, x, mask):
                forward, _ = self.forward_rnn(x)
                backward, _ = self.backward_rnn(reverse(x, mask))
                return torch.cat((forward, reverse(backward, mask)), dim=-1)

        time = torch.export.Dim("time")
        onnx_program = self.export(
            ManualBidirectionalRnn(),
            (torch.randn(2, 5, 4), torch.zeros(2, 5, dtype=torch.bool)),
            input_names=["x", "mask"],
            dynamic_shapes={"x": {1: time}, "mask": {1: time}},
            optimize=False,
        )
        # The sequence length of the RNN output must not be specialized to 5
        self.assertEqual(onnx_program.model.graph.outputs[0].shape[1].value, "time")
        onnx_testing.assert_onnx_program(
            onnx_program,
            args=(torch.randn(2, 7, 4), torch.zeros(2, 7, dtype=torch.bool)),
        )

    def test_export_with_specialized_input_during_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        dim0_x = torch.export.Dim("dim0_x", min=6)
        dynamic_shapes = {"x": {0: dim0_x}, "y": torch.export.Dim.STATIC}
        # specialized input y to 5 during tracing
        onnx_program = self.export(
            Model(),
            (
                torch.ones(7, 5),
                5,
            ),
            dynamic_shapes=dynamic_shapes,
        )

        onnx_testing.assert_onnx_program(onnx_program, args=(torch.ones(8, 5), 5))

    def test_export_with_none_arg_name_in_dynamic(self):
        class Model(torch.nn.Module):
            def forward(self, a, b):
                return a.sum() + b.sum()

        dim = torch.export.Dim("dim")
        onnx_program = self.export(
            Model(),
            (
                torch.randn(4, 4),
                torch.randn(4, 4),
            ),
            dynamic_shapes=(None, {0: dim}),
        )

        test_inputs = (
            torch.randn(4, 4),
            torch.randn(7, 4),
        )
        onnx_testing.assert_onnx_program(onnx_program, args=test_inputs)

    def test_export_with_non_arg_name_with_kwarg(self):
        class Model(torch.nn.Module):
            def forward(self, a, b, kw1, kw2):
                return a.sum() + b.sum() + kw1.sum() - kw2.sum()

        dim = torch.export.Dim("dim")
        dim_for_kw1 = torch.export.Dim("dim_for_kw1")
        onnx_program = self.export(
            Model(),
            (torch.randn(4, 4), torch.randn(4, 4)),
            {"kw2": torch.ones(4, 4), "kw1": torch.zeros(4, 4)},
            # Tuple dynamic_shapes follows the original function signature order.
            dynamic_shapes=(None, {0: dim}, {0: dim_for_kw1}, None),
        )

        # This should work even if the kwarg order are flipped.
        onnx_testing.assert_onnx_program(
            onnx_program,
            args=(torch.randn(4, 4), torch.randn(7, 4)),
            kwargs={"kw2": torch.ones(4, 4), "kw1": torch.zeros(9, 4)},
        )

    def test_export_with_input_lifting_buffers_mutation(self):
        for persistent in (True, False):

            class CustomModule(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.register_buffer(
                        "my_buffer", torch.tensor(4.0), persistent=persistent
                    )

                def forward(self, x, b):
                    output = x + b
                    (
                        self.my_buffer.add_(1.0) + 3.0
                    )  # Mutate buffer through in-place addition
                    return output

            dim = torch.export.Dim("dim")
            onnx_program = self.export(
                CustomModule(),
                (
                    torch.rand((3, 3), dtype=torch.float32),
                    torch.randn(3, 3),
                ),
                dynamic_shapes=({0: dim}, {0: dim}),
            )

            onnx_testing.assert_onnx_program(
                onnx_program,
                args=(torch.rand((4, 3), dtype=torch.float32), torch.randn(4, 3)),
            )

    def test_export_with_non_arg_name_with_container_type(self):
        class Model(torch.nn.Module):
            def forward(self, a, b):
                return a[0].sum() + a[1].sum() + b.sum()

        count = 0

        def dynamify_inp(x):
            # Mark the second input a[1] dynamic
            nonlocal count
            if count == 1:
                dim = torch.export.Dim("dim", min=3)
                count += 1
                return {0: dim}
            count += 1
            return None

        dynamic_shapes = torch_pytree.tree_map(
            dynamify_inp,
            (
                (torch.randn(4, 4), torch.randn(4, 4)),
                torch.randn(4, 4),
            ),
        )
        onnx_program = self.export(
            Model(),
            (
                (torch.randn(4, 4), torch.randn(4, 4)),
                torch.randn(4, 4),
            ),
            dynamic_shapes=dynamic_shapes,
        )

        # NOTE: Careful with the input format. The input format should be
        # consistent with how the model is exported.
        onnx_testing.assert_onnx_program(
            onnx_program,
            args=((torch.randn(4, 4), torch.randn(6, 4)), torch.randn(4, 4)),
        )

    def test_export_with_lazy_module_kwargs(self):
        class LazyModule(torch.nn.modules.lazy.LazyModuleMixin, torch.nn.Module):
            def initialize_parameters(self, *args, **kwargs):
                pass

            def forward(self, x, y):
                return x + y

        m = LazyModule()
        dim = torch.export.Dim("dim")
        dynamic_shapes = ({0: dim}, {0: dim})
        onnx_program = self.export(
            m,
            (),
            {"x": torch.randn(3, 3), "y": torch.randn(3, 3)},
            dynamic_shapes=dynamic_shapes,
        )

        inputs = {"x": torch.randn(6, 3), "y": torch.randn(6, 3)}
        onnx_testing.assert_onnx_program(onnx_program, kwargs=inputs)

    def test_export_of_rename_dynamic_axes_required_model_with_mixed_type_of_dynamic_shapes(
        self,
    ):
        class NestedModel(torch.nn.Module):
            def forward(
                self,
                x: torch.Tensor,
                ys: list[torch.Tensor],
                zs: dict[str, torch.Tensor],
                c: torch.Tensor,
            ):
                y = ys[0] + ys[1] + zs["a"] + zs["b"]
                w = 5
                if x.shape[0] < 3 and c.shape[0] != 4:
                    return x + w, x + y, c
                else:
                    return x - w, x - y, c

        input = (
            torch.ones(5),
            [torch.zeros(5), torch.ones(5)],
            {"a": torch.zeros(5), "b": torch.ones(5)},
            torch.ones(6),
        )

        dynamic_shapes = (
            {0: torch.export.Dim("dim_x", min=3)},  # Dim
            [("custom_name_axis_ys_0",), (torch.export.Dim.AUTO,)],  # custom name
            {
                "a": {0: torch.export.Dim.AUTO},
                "b": ("custom_name_axis_zs_b_0",),
            },  # _DimHint
            {0: "custom_name_axis_c_0"},  # custom name
        )

        # 0. Export the model
        # 1. Assert the warning message
        with self.assertWarnsRegex(
            UserWarning,
            "# The axis name: .* will not be used, since it shares the same shape constraints with another axis: .*.",
        ):
            onnx_program = self.export(
                NestedModel(), input, dynamic_shapes=dynamic_shapes, optimize=False
            )
        # 2. Assert the exported model
        input = (
            torch.ones(4),
            [torch.zeros(4), torch.ones(4)],
            {"a": torch.zeros(4), "b": torch.ones(4)},
            torch.ones(5),
        )
        onnx_testing.assert_onnx_program(
            onnx_program,
            args=input,
        )
        # 3. Assert the dynamic axes names
        # Some names are not respected because they share the same shape constraints,
        # so they are the same to ExportedProgram.
        expected_axis_names = [
            "dim_x",
            "dim_x",
            "dim_x",
            "dim_x",
            "dim_x",
            "custom_name_axis_c_0",
        ]

        for expected_axis_name, input in zip(
            expected_axis_names, onnx_program.model.graph.inputs
        ):
            self.assertEqual(input.shape[0].value, expected_axis_name)

    def test_export_of_static_dim_constraints(self):
        # NOTE: This test is to ensure that the static dim constraints are respected.
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.l = torch.nn.Linear(6, 4)

            def forward(self, x, y, z):
                x0 = self.l(x) + y[1:]
                return x0, z * 2.0

        inputs = (torch.randn(4, 6), torch.randn(5, 4), torch.randn(3, 3))
        dx = torch.export.Dim("dx", min=3, max=6)
        dy = dx + 1
        dz = torch.export.Dim("dz", min=3, max=6)

        # all of these should be fine
        dynamic_shapes = (
            {0: dx, 1: torch.export.Dim.AUTO},
            {0: dy, 1: torch.export.Dim.STATIC},
            {0: dz, 1: 3},
        )
        onnx_program = self.export(Model(), inputs, dynamic_shapes=dynamic_shapes)
        onnx_testing.assert_onnx_program(onnx_program)
        # make sre the naming is working
        self.assertEqual(onnx_program.model.graph.inputs[0].shape[0], "dx")

    def test_export_sym_max(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.sym_max(*x.shape)

        inputs = (torch.zeros((2, 3)),)
        dynamic_shapes = ({0: torch.export.Dim.DYNAMIC, 1: torch.export.Dim.DYNAMIC},)
        onnx_program = self.export(Model(), inputs, dynamic_shapes=dynamic_shapes)
        onnx_testing.assert_onnx_program(onnx_program)
        self.assertIn(
            "Max",
            [node.op_type for node in onnx_program.model.graph],
        )

    def test_export_sym_min(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.sym_min(*x.shape)

        inputs = (torch.zeros((2, 3)),)
        dynamic_shapes = ({0: torch.export.Dim.DYNAMIC, 1: torch.export.Dim.DYNAMIC},)
        onnx_program = self.export(Model(), inputs, dynamic_shapes=dynamic_shapes)
        onnx_testing.assert_onnx_program(onnx_program)
        self.assertIn(
            "Min",
            [node.op_type for node in onnx_program.model.graph],
        )

    def test_export_sym_not(self):
        class SymNotModel(torch.nn.Module):
            def forward(self, x):
                comparison = x.shape[0] == x.shape[1]
                return torch.sym_not(comparison)

        inputs = (torch.zeros((2, 2)),)
        dynamic_shapes = ({0: torch.export.Dim.DYNAMIC, 1: torch.export.Dim.DYNAMIC},)
        onnx_program = self.export(SymNotModel(), inputs, dynamic_shapes=dynamic_shapes)
        onnx_testing.assert_onnx_program(onnx_program)
        self.assertIn(
            "Not",
            [node.op_type for node in onnx_program.model.graph],
        )

    def test_export_sym_float(self):
        class SymFloatModel(torch.nn.Module):
            def forward(self, x):
                a = x.shape[0]
                return torch.sym_float(a)

        inputs = (torch.zeros((2, 2)),)
        dynamic_shapes = ({0: torch.export.Dim.DYNAMIC, 1: torch.export.Dim.DYNAMIC},)
        onnx_program = self.export(
            SymFloatModel(), inputs, dynamic_shapes=dynamic_shapes
        )
        onnx_testing.assert_onnx_program(onnx_program)
        self.assertIn(
            "Cast",
            [node.op_type for node in onnx_program.model.graph],
        )

    def test_export_sym_sum(self):
        class SymSumModel(torch.nn.Module):
            def forward(self, x):
                return torch.sym_sum(x.shape)

        inputs = (torch.zeros((2, 3, 4)),)
        dynamic_shapes = ({0: torch.export.Dim.DYNAMIC, 1: torch.export.Dim.DYNAMIC},)
        onnx_program = self.export(SymSumModel(), inputs, dynamic_shapes=dynamic_shapes)
        onnx_testing.assert_onnx_program(onnx_program)
        self.assertIn(
            "Add",
            [node.op_type for node in onnx_program.model.graph],
        )

    def test_export_sym_ite(self):
        class SymIteModel(torch.nn.Module):
            def forward(self, x):
                condition = x.shape[0] > x.shape[1]
                return torch.sym_ite(condition, x.shape[0], x.shape[1])

        inputs = (torch.zeros((3, 2)),)
        dynamic_shapes = ({0: torch.export.Dim.DYNAMIC, 1: torch.export.Dim.DYNAMIC},)
        onnx_program = self.export(SymIteModel(), inputs, dynamic_shapes=dynamic_shapes)
        onnx_testing.assert_onnx_program(onnx_program)
        self.assertIn(
            "Where",
            [node.op_type for node in onnx_program.model.graph],
        )

    def test_scan_cdist_add(self):
        def dist(unused: torch.Tensor, x: torch.Tensor, samex: torch.Tensor):
            sub = samex - x.reshape((1, -1))
            sq = sub * sub
            rd = torch.sqrt(sq.sum(axis=1))
            return [unused.clone(), rd]

        class ScanModel(torch.nn.Module):
            def forward(self, x):
                z = torch.tensor([0], dtype=torch.float32)
                y = x.clone()
                out = torch.ops.higher_order.scan(dist, [z], [x], additional_inputs=[y])
                return out[1]

        inputs = (
            torch.tensor(
                [[1, 2, 3, -1], [4, 5, 6, -1], [7, 8, 9, -1]], dtype=torch.float32
            ),
        )
        onnx_program = self.export(ScanModel(), inputs)
        onnx_testing.assert_onnx_program(onnx_program)

    def test_scan_cdist_dynamic_shapes(self):
        def dist(y: torch.Tensor, scanned_x: torch.Tensor):
            sub = y - scanned_x.reshape((1, -1))
            sq = sub * sub
            rd = torch.sqrt(sq.sum(axis=1))
            return [y.clone(), rd]

        class ScanModel(torch.nn.Module):
            def forward(self, x, y):
                carry, out = torch.ops.higher_order.scan(
                    dist, [y], [x], additional_inputs=[]
                )
                return out

        x_rows = torch.export.Dim("x_rows")
        y_rows = torch.export.Dim("y_rows")
        dim = torch.export.Dim("dim")
        inputs = (torch.randn(3, 4), torch.randn(5, 4))
        onnx_program = self.export(
            ScanModel(),
            inputs,
            dynamic_shapes=({0: x_rows, 1: dim}, {0: y_rows, 1: dim}),
        )
        onnx_testing.assert_onnx_program(onnx_program)

    @pytest.mark.xfail(reason="Data dependent error.")
    def test_scan_loop_inplace(self):
        def dummy_loop(padded: torch.Tensor, pos: torch.Tensor):
            copy = torch.zeros(padded.shape)
            for i in range(pos.shape[0]):
                p = pos[i]
                copy[i, :p] = padded[i, :p]
            return copy

        def dummy_loop_with_scan(padded: torch.Tensor, pos: torch.Tensor):
            def pad_row(padded, p):
                row = torch.zeros((padded.shape[0],))
                torch._check(p.item() > 0)
                torch._check(p.item() < padded.shape[0])
                # this check is not always true, we add it anyway to make this dimension >= 2
                # and avoid raising an exception about dynamic dimension in {0, 1}
                if torch.compiler.is_exporting():
                    torch._check(p.item() > 1)
                row[: p.item()] = padded[: p.item()]
                return (row,)

            return torch.ops.higher_order.scan(pad_row, [], [padded, pos], [])

        def select_when_exporting(f, f_scan):
            return f_scan if torch.compiler.is_exporting() else f

        class ScanModel(torch.nn.Module):
            def forward(self, images, position):
                return select_when_exporting(dummy_loop, dummy_loop_with_scan)(
                    images, position
                )

        DYN = torch.export.Dim.DYNAMIC
        x = torch.randn((5, 6))
        y = torch.arange(5, dtype=torch.int64) + 1
        ep = torch.export.export(
            ScanModel(),
            (x, y),
            dynamic_shapes={"images": {0: DYN, 1: DYN}, "position": {0: DYN}},
            strict=False,
        )
        onnx_program = self.export(ep)
        onnx_testing.assert_onnx_program(onnx_program)

    def test_complex_initializer(self):
        class ComplexInitModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.buffer = torch.nn.parameter.Buffer(
                    torch.complex(
                        torch.tensor([1.0, 2.0, 3.0]), torch.tensor([4.0, 5.0, 6.0])
                    )
                )
                self.weight = torch.nn.Parameter(
                    torch.complex(
                        torch.tensor([7.0, 8.0, 9.0]), torch.tensor([10.0, 11.0, 12.0])
                    )
                )

            def forward(self, x):
                constant = torch.complex(
                    torch.tensor([11.0, 12.0, 13.0]), torch.tensor([14.0, 15.0, 16.0])
                )
                return (x + constant + self.buffer) * self.weight

        x = torch.complex(
            torch.tensor([10.0, 20.0, 30.0]), torch.tensor([40.0, 50.0, 60.0])
        )

        onnx_program = self.export(ComplexInitModel(), (x,))
        onnx_testing.assert_onnx_program(onnx_program)

    def test_adaptive_max_pool2d_global_pooling(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pool = torch.nn.AdaptiveMaxPool2d((1, 1))

            def forward(self, x):
                return self.pool(x)

        x = torch.randn(1, 3, 8, 8)
        onnx_program = self.export(Model(), (x,))
        onnx_testing.assert_onnx_program(onnx_program)

    def test_adaptive_max_pool2d_evenly_divisible(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pool = torch.nn.AdaptiveMaxPool2d((2, 2))

            def forward(self, x):
                return self.pool(x)

        x = torch.randn(1, 3, 4, 4)
        onnx_program = self.export(Model(), (x,))
        onnx_testing.assert_onnx_program(onnx_program)

    def test_adaptive_max_pool3d_global_pooling(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pool = torch.nn.AdaptiveMaxPool3d((1, 1, 1))

            def forward(self, x):
                return self.pool(x)

        x = torch.randn(1, 3, 4, 4, 4)
        onnx_program = self.export(Model(), (x,))
        onnx_testing.assert_onnx_program(onnx_program)

    def test_adaptive_max_pool3d_evenly_divisible(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pool = torch.nn.AdaptiveMaxPool3d((2, 2, 2))

            def forward(self, x):
                return self.pool(x)

        x = torch.randn(1, 3, 4, 4, 4)
        onnx_program = self.export(Model(), (x,))
        onnx_testing.assert_onnx_program(onnx_program)

    def test_adaptive_max_pool1d_global_pooling(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pool = torch.nn.AdaptiveMaxPool1d(1)

            def forward(self, x):
                return self.pool(x)

        x = torch.randn(1, 3, 8)
        onnx_program = self.export(Model(), (x,))
        onnx_testing.assert_onnx_program(onnx_program)

    def test_adaptive_max_pool1d_evenly_divisible(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pool = torch.nn.AdaptiveMaxPool1d(2)

            def forward(self, x):
                return self.pool(x)

        x = torch.randn(1, 3, 4)
        onnx_program = self.export(Model(), (x,))
        onnx_testing.assert_onnx_program(onnx_program)

    def test_quantized_decomposed_quantize_per_tensor_int32(self):
        # QuantizeLinear cannot output int32; the export lowers it to primitive ops.
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.ops.quantized_decomposed.quantize_per_tensor(
                    x, 0.01, 3, -(2**31), 2**31 - 1, torch.int32
                )

        # Values around rounding ties.
        x = torch.tensor([[-4.635, 4.635, -4.625, 4.625]])

        onnx_program = self.export(Model(), (x,))

        onnx_testing.assert_onnx_program(onnx_program)
        onnx.checker.check_model(onnx_program.model_proto, full_check=True)
        self.assertEqual(onnx_program.model.graph.outputs[0].dtype, ir.DataType.INT32)
        self.assertEqual(
            ["Mul", "Round", "Add", "Clip", "Cast"],
            [node.op_type for node in onnx_program.model.graph],
        )

    def test_quantized_decomposed_quantize_per_tensor_int32_tensor(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.ops.quantized_decomposed.quantize_per_tensor.tensor(
                    x,
                    torch.tensor(0.02, dtype=torch.double),
                    torch.tensor(-5, dtype=torch.int64),
                    -(2**31),
                    2**31 - 1,
                    torch.int32,
                )

        x = torch.randn(5, 3) * 50

        onnx_program = self.export(Model(), (x,))

        onnx_testing.assert_onnx_program(onnx_program)
        onnx.checker.check_model(onnx_program.model_proto, full_check=True)
        self.assertEqual(onnx_program.model.graph.outputs[0].dtype, ir.DataType.INT32)
        self.assertNotIn(
            "QuantizeLinear", [node.op_type for node in onnx_program.model.graph]
        )

    def test_quantized_decomposed_quantize_per_tensor_int32_tensor2(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.ops.quantized_decomposed.quantize_per_tensor.tensor2(
                    x,
                    torch.tensor(0.05, dtype=torch.double),
                    torch.tensor(7, dtype=torch.int64),
                    torch.tensor(-(2**31), dtype=torch.int64),
                    torch.tensor(2**31 - 1, dtype=torch.int64),
                    torch.int32,
                )

        x = torch.randn(6) * 20

        onnx_program = self.export(Model(), (x,))

        onnx_testing.assert_onnx_program(onnx_program)
        onnx.checker.check_model(onnx_program.model_proto, full_check=True)
        self.assertEqual(onnx_program.model.graph.outputs[0].dtype, ir.DataType.INT32)
        self.assertNotIn(
            "QuantizeLinear", [node.op_type for node in onnx_program.model.graph]
        )

    def test_quantized_decomposed_quantize_per_channel_int32(self):
        def model(axis, channels):
            scales = [0.01 * (i + 1) for i in range(channels)]

            class Model(torch.nn.Module):
                def forward(self, x):
                    return torch.ops.quantized_decomposed.quantize_per_channel(
                        x,
                        torch.tensor(scales, dtype=torch.double),
                        torch.tensor(
                            [10 * (i + 1) for i in range(channels)], dtype=torch.int64
                        ),
                        axis,
                        -(2**31),
                        2**31 - 1,
                        torch.int32,
                    )

            return Model()

        # axis may also be negative, indexing from the last dimension.
        for axis, shape, channels in (
            (0, (3, 4, 5), 3),
            (1, (2, 3, 4), 3),
            (-1, (2, 3, 4), 4),
        ):
            with self.subTest(axis=axis):
                x = torch.randn(*shape) * 100

                onnx_program = self.export(model(axis, channels), (x,))

                onnx_testing.assert_onnx_program(onnx_program)
                onnx.checker.check_model(onnx_program.model_proto, full_check=True)
                self.assertEqual(
                    onnx_program.model.graph.outputs[0].dtype, ir.DataType.INT32
                )
                self.assertNotIn(
                    "QuantizeLinear",
                    [node.op_type for node in onnx_program.model.graph],
                )

    def test_quantized_decomposed_quantize_per_tensor_int32_reciprocal_precision(self):
        # The reciprocal needs float64 precision; float32 flips rounding at ties.
        scale = 0.09914471630264365

        class ScalarModel(torch.nn.Module):
            def forward(self, x):
                return torch.ops.quantized_decomposed.quantize_per_tensor(
                    x, scale, 0, -(2**31), 2**31 - 1, torch.int32
                )

        class TensorModel(torch.nn.Module):
            def forward(self, x):
                return torch.ops.quantized_decomposed.quantize_per_tensor.tensor(
                    x,
                    torch.tensor(scale, dtype=torch.double),
                    torch.tensor(0, dtype=torch.int64),
                    -(2**31),
                    2**31 - 1,
                    torch.int32,
                )

        class Tensor2Model(torch.nn.Module):
            def forward(self, x):
                return torch.ops.quantized_decomposed.quantize_per_tensor.tensor2(
                    x,
                    torch.tensor(scale, dtype=torch.double),
                    torch.tensor(0, dtype=torch.int64),
                    torch.tensor(-(2**31), dtype=torch.int64),
                    torch.tensor(2**31 - 1, dtype=torch.int64),
                    torch.int32,
                )

        x = torch.tensor([0.14871707558631897, -0.14871707558631897])

        for name, model in (
            ("default", ScalarModel()),
            ("tensor", TensorModel()),
            ("tensor2", Tensor2Model()),
        ):
            with self.subTest(overload=name):
                onnx_program = self.export(model, (x,))

                onnx_testing.assert_onnx_program(onnx_program)
                onnx.checker.check_model(onnx_program.model_proto, full_check=True)

    def test_quantized_decomposed_quantize_per_channel_int32_float16_scales(self):
        # float16 scales divide in float32 and the reciprocal rounds back to float16.
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.ops.quantized_decomposed.quantize_per_channel(
                    x,
                    torch.tensor([0.01302337646484375], dtype=torch.float16),
                    torch.tensor([0], dtype=torch.int64),
                    0,
                    -(2**31),
                    2**31 - 1,
                    torch.int32,
                )

        x = torch.tensor([[0.019528072327375412, -0.019528072327375412]])

        onnx_program = self.export(Model(), (x,))

        onnx_testing.assert_onnx_program(onnx_program)
        onnx.checker.check_model(onnx_program.model_proto, full_check=True)

    def test_quantized_decomposed_quantize_per_channel_int32_out_of_range(self):
        # ONNX Cast float-to-int is undefined outside the int32 range, so the
        # clamp must apply even at the full int32 range.
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.ops.quantized_decomposed.quantize_per_channel(
                    x,
                    torch.tensor([1.0], dtype=torch.double),
                    torch.tensor([0], dtype=torch.int64),
                    0,
                    -(2**31),
                    2**31 - 1,
                    torch.int32,
                )

        x = torch.tensor([[3e9, -3e9]])

        onnx_program = self.export(Model(), (x,))

        onnx_testing.assert_onnx_program(onnx_program)
        onnx.checker.check_model(onnx_program.model_proto, full_check=True)

    def test_quantized_decomposed_quantize_per_tensor_int8_narrow_range(self):
        # A range narrower than int8 clamps instead of saturating to full int8.
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.ops.quantized_decomposed.quantize_per_tensor(
                    x, 0.05, 0, -7, 7, torch.int8
                )

        x = torch.randn(11) * 20

        onnx_program = self.export(Model(), (x,))

        onnx_testing.assert_onnx_program(onnx_program)
        onnx.checker.check_model(onnx_program.model_proto, full_check=True)
        self.assertEqual(
            ["QuantizeLinear", "Clip"],
            [node.op_type for node in onnx_program.model.graph],
        )

    def test_quantized_decomposed_quantize_per_tensor_uint8(self):
        # uint8 stays a single QuantizeLinear.
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.ops.quantized_decomposed.quantize_per_tensor(
                    x, 0.1, 128, 0, 255, torch.uint8
                )

        x = torch.randn(3, 5)

        onnx_program = self.export(Model(), (x,))

        onnx_testing.assert_onnx_program(onnx_program)
        onnx.checker.check_model(onnx_program.model_proto, full_check=True)
        self.assertEqual(
            ["QuantizeLinear"], [node.op_type for node in onnx_program.model.graph]
        )

    def test_quantized_decomposed_quantize_per_tensor_int8(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.ops.quantized_decomposed.quantize_per_tensor(
                    x, 0.05, -3, -128, 127, torch.int8
                )

        x = torch.randn(7) * 10

        onnx_program = self.export(Model(), (x,))

        onnx_testing.assert_onnx_program(onnx_program)
        onnx.checker.check_model(onnx_program.model_proto, full_check=True)
        self.assertEqual(
            ["QuantizeLinear"], [node.op_type for node in onnx_program.model.graph]
        )

    @common_utils.parametrize("label_smoothing", [0.0, 0.1, 0.5, 1.0])
    @common_utils.parametrize("reduction", ["none", "mean", "sum"])
    @common_utils.parametrize("weighted", [False, True])
    def test_cross_entropy_label_smoothing(
        self, label_smoothing: float, reduction: str, weighted: bool
    ):
        weight = torch.tensor([1.0, 2.0, 3.0]) if weighted else None

        class FunctionalModel(torch.nn.Module):
            def forward(self, x, target):
                return torch.nn.functional.cross_entropy(
                    x,
                    target,
                    weight=weight,
                    reduction=reduction,
                    label_smoothing=label_smoothing,
                )

        logits = torch.tensor(
            [[2.0, -1.0, 0.5], [0.1, 0.2, 0.3], [0.0, 0.0, 0.0]],
            dtype=torch.float32,
        )
        target = torch.tensor([0, 2, 1], dtype=torch.long)

        onnx_program = self.export(FunctionalModel(), (logits, target))
        onnx.checker.check_model(onnx_program.model_proto, full_check=True)
        onnx_testing.assert_onnx_program(onnx_program)

        if label_smoothing == 0.0:
            op_types = [node.op_type for node in onnx_program.model.graph]
            self.assertEqual(op_types, ["SoftmaxCrossEntropyLoss"])

    def test_cross_entropy_label_smoothing_module_and_opsets(self):
        logits = torch.tensor(
            [[2.0, -1.0, 0.5], [0.1, 0.2, 0.3], [0.0, 0.0, 0.0]],
            dtype=torch.float32,
        )
        target = torch.tensor([0, 2, 1], dtype=torch.long)
        weight = torch.tensor([1.0, 2.0, 3.0])

        class ModuleModel(torch.nn.Module):
            def __init__(self, loss_fn):
                super().__init__()
                self.loss_fn = loss_fn

            def forward(self, x, y):
                return self.loss_fn(x, y)

        for opset in (18, 20):
            with self.subTest(opset=opset):
                loss = torch.nn.CrossEntropyLoss(weight=weight, label_smoothing=0.5)
                onnx_program = self.export(
                    ModuleModel(loss), (logits, target), opset_version=opset
                )
                onnx.checker.check_model(onnx_program.model_proto, full_check=True)
                onnx_testing.assert_onnx_program(onnx_program)

        with self.subTest(optimize=False):
            loss = torch.nn.CrossEntropyLoss(weight=weight, label_smoothing=0.5)
            onnx_program = self.export(
                ModuleModel(loss), (logits, target), optimize=False
            )
            onnx.checker.check_model(onnx_program.model_proto, full_check=True)
            onnx_testing.assert_onnx_program(onnx_program)

    def test_cross_entropy_label_smoothing_ignore_index_and_shapes(self):
        class Model(torch.nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.kwargs = kwargs

            def forward(self, x, target):
                return torch.nn.functional.cross_entropy(x, target, **self.kwargs)

        logits_2d = torch.tensor(
            [[2.0, -1.0, 0.5], [0.1, 0.2, 0.3], [-0.5, 1.5, 0.0]],
            dtype=torch.float32,
        )
        weight_3 = torch.tensor([1.0, 2.0, 3.0])

        # Partial ignore_index, all-ignored targets, NaN in ignored row, zero weight sum
        cases = [
            (
                "partial_ignore_mean",
                logits_2d,
                torch.tensor([0, -100, 1]),
                {"reduction": "mean", "label_smoothing": 0.5},
            ),
            (
                "partial_ignore_weighted_mean",
                logits_2d,
                torch.tensor([0, -100, 1]),
                {
                    "weight": weight_3,
                    "reduction": "mean",
                    "label_smoothing": 0.5,
                },
            ),
            (
                "partial_ignore_weighted_sum",
                logits_2d,
                torch.tensor([0, -100, 1]),
                {
                    "weight": weight_3,
                    "reduction": "sum",
                    "label_smoothing": 0.5,
                },
            ),
            (
                "partial_ignore_weighted_none",
                logits_2d,
                torch.tensor([0, -100, 1]),
                {
                    "weight": weight_3,
                    "reduction": "none",
                    "label_smoothing": 0.5,
                },
            ),
            (
                "custom_ignore_index_0",
                logits_2d,
                torch.tensor([0, 2, 1]),
                {
                    "ignore_index": 0,
                    "reduction": "mean",
                    "label_smoothing": 0.25,
                },
            ),
            (
                "all_ignored_mean",
                logits_2d,
                torch.tensor([-100, -100, -100]),
                {"reduction": "mean", "label_smoothing": 0.5},
            ),
            (
                "all_ignored_mean_ls1",
                logits_2d,
                torch.tensor([-100, -100, -100]),
                {"reduction": "mean", "label_smoothing": 1.0},
            ),
            (
                "all_ignored_sum",
                logits_2d,
                torch.tensor([-100, -100, -100]),
                {"reduction": "sum", "label_smoothing": 0.5},
            ),
            (
                "all_ignored_none",
                logits_2d,
                torch.tensor([-100, -100, -100]),
                {"reduction": "none", "label_smoothing": 0.5},
            ),
            (
                "nan_in_ignored_row",
                torch.tensor(
                    [[2.0, -1.0, 0.5], [float("nan"), 0.0, 0.0]],
                    dtype=torch.float32,
                ),
                torch.tensor([0, -100]),
                {"reduction": "mean", "label_smoothing": 0.5},
            ),
            (
                "zero_weight_sum_mean",
                logits_2d[:2],
                torch.tensor([0, 1]),
                {
                    "weight": torch.tensor([0.0, 0.0, 1.0]),
                    "reduction": "mean",
                    "label_smoothing": 0.5,
                },
            ),
            (
                "1d_mean",
                torch.tensor([2.0, -1.0, 0.5]),
                torch.tensor(0),
                {"reduction": "mean", "label_smoothing": 0.5},
            ),
            (
                "1d_none_ignored",
                torch.tensor([2.0, -1.0, 0.5]),
                torch.tensor(-100),
                {"reduction": "none", "label_smoothing": 0.5},
            ),
            (
                "3d_weighted_mean",
                torch.randn(2, 4, 3),
                torch.tensor([[0, -100, 2], [3, 1, 0]]),
                {
                    "weight": torch.tensor([1.0, 1.5, 2.0, 0.5]),
                    "reduction": "mean",
                    "label_smoothing": 0.2,
                },
            ),
            (
                "4d_weighted_none",
                torch.randn(2, 3, 2, 2),
                torch.tensor([[[0, 1], [2, -100]], [[1, 0], [0, 2]]]),
                {
                    "weight": weight_3,
                    "reduction": "none",
                    "label_smoothing": 0.3,
                },
            ),
            (
                "fp16_weighted",
                logits_2d.to(torch.float16),
                torch.tensor([0, 2, 1]),
                {
                    "weight": weight_3.to(torch.float16),
                    "reduction": "mean",
                    "label_smoothing": 0.3,
                },
            ),
            (
                "fp64_weighted",
                logits_2d.to(torch.float64),
                torch.tensor([0, 2, 1]),
                {
                    "weight": weight_3.to(torch.float64),
                    "reduction": "mean",
                    "label_smoothing": 0.123456789012345,
                },
            ),
            (
                "nan_label_smoothing",
                logits_2d[:1],
                torch.tensor([0]),
                {"label_smoothing": float("nan")},
            ),
        ]
        for name, x, target, kwargs in cases:
            with self.subTest(case=name):
                onnx_program = self.export(Model(**kwargs), (x, target))
                onnx.checker.check_model(onnx_program.model_proto, full_check=True)
                onnx_testing.assert_onnx_program(onnx_program)

        # Dynamic batch & class dimensions
        with self.subTest(case="dynamic_shapes"):
            batch = torch.export.Dim("batch", min=1, max=16)
            classes = torch.export.Dim("classes", min=2, max=16)
            onnx_program = self.export(
                Model(reduction="mean", label_smoothing=0.3),
                (logits_2d, torch.tensor([0, 2, 1])),
                dynamic_shapes={"x": {0: batch, 1: classes}, "target": {0: batch}},
            )
            onnx.checker.check_model(onnx_program.model_proto, full_check=True)
            onnx_testing.assert_onnx_program(
                onnx_program,
                args=(
                    torch.randn(5, 6),
                    torch.tensor([0, 5, -100, 2, 3]),
                ),
            )

        # Dynamic SymInt ignore_index
        with self.subTest(case="dynamic_ignore_index"):

            class DynIgnoreModel(torch.nn.Module):
                def forward(self, x, y):
                    return torch.nn.functional.cross_entropy(
                        x, y, ignore_index=x.shape[0], label_smoothing=0.5
                    )

            n = torch.export.Dim("n", min=2, max=8)
            onnx_program = self.export(
                DynIgnoreModel(),
                (torch.zeros(2, 4), torch.ones(2, dtype=torch.long)),
                dynamic_shapes=({0: n}, {0: n}),
            )
            onnx.checker.check_model(onnx_program.model_proto, full_check=True)
            onnx_testing.assert_onnx_program(
                onnx_program,
                args=(torch.randn(5, 4), torch.tensor([0, 1, 2, 5, 3])),
            )

    def test_cross_entropy_prob_targets(self):
        class Model(torch.nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.kwargs = kwargs

            def forward(self, x, target):
                return torch.nn.functional.cross_entropy(x, target, **self.kwargs)

        logits_2d = torch.tensor(
            [[2.0, -1.0, 0.5], [0.1, 0.2, 0.3], [-0.5, 1.5, 0.0]],
            dtype=torch.float32,
        )
        probs_2d = torch.softmax(
            torch.tensor([[1.0, 0.5, 0.0], [0.2, 0.8, 0.1], [0.0, 0.0, 1.0]]),
            dim=-1,
        )
        weight_3 = torch.tensor([1.0, 2.0, 3.0])

        cases = [
            (
                "2d_ls0_mean",
                logits_2d,
                probs_2d,
                {"reduction": "mean", "label_smoothing": 0.0},
            ),
            (
                "2d_ls05_mean",
                logits_2d,
                probs_2d,
                {"reduction": "mean", "label_smoothing": 0.5},
            ),
            (
                "2d_ls05_sum_w",
                logits_2d,
                probs_2d,
                {"weight": weight_3, "reduction": "sum", "label_smoothing": 0.5},
            ),
            (
                "2d_ls05_none_w",
                logits_2d,
                probs_2d,
                {"weight": weight_3, "reduction": "none", "label_smoothing": 0.5},
            ),
            (
                "1d_ls05_mean",
                logits_2d[0],
                probs_2d[0],
                {"reduction": "mean", "label_smoothing": 0.5},
            ),
            (
                "3d_ls02_mean_w",
                torch.randn(2, 3, 4),
                torch.softmax(torch.randn(2, 3, 4), dim=1),
                {"weight": weight_3, "reduction": "mean", "label_smoothing": 0.2},
            ),
            (
                "mixed_fp32_fp64",
                logits_2d,
                probs_2d.to(torch.float64),
                {"reduction": "mean", "label_smoothing": 0.25},
            ),
            (
                "empty_classes_mean",
                torch.empty(2, 0),
                torch.empty(2, 0),
                {"reduction": "mean", "label_smoothing": 0.5},
            ),
        ]
        for name, x, target, kwargs in cases:
            with self.subTest(case=name):
                onnx_program = self.export(Model(**kwargs), (x, target))
                onnx.checker.check_model(onnx_program.model_proto, full_check=True)
                onnx_testing.assert_onnx_program(onnx_program)

        # Two-stage dtype promotion: (log_probs * target) in fp16 before multiplying by fp32 weight
        with self.subTest(case="two_stage_promotion_reference"):
            x = torch.tensor([[0.0, -14.0]], dtype=torch.float16)
            t = torch.tensor([[1 / 64, 63 / 64]], dtype=torch.float16)
            w = torch.tensor([1e8, 0.0], dtype=torch.float32)
            for ls in (0.0, 0.1):
                onnx_program = self.export(Model(weight=w, label_smoothing=ls), (x, t))
                onnx.checker.check_model(onnx_program.model_proto, full_check=True)
                onnx_testing.assert_onnx_program(onnx_program, backend="reference")

        # Large C with fp16 probability target: dividing label_smoothing / C in fp64 avoids 1 / Inf = 0
        with self.subTest(case="large_c_fp16_smoothing"):
            x = torch.zeros(1, 65536, dtype=torch.float32)
            t = torch.nn.functional.one_hot(torch.tensor([0]), 65536).half()
            onnx_program = self.export(Model(label_smoothing=1.0), (x, t))
            onnx.checker.check_model(onnx_program.model_proto, full_check=True)
            onnx_testing.assert_onnx_program(onnx_program, rtol=1e-3, atol=1e-3)


@common_utils.instantiate_parametrized_tests
class DynamoExporterNewOpsetsTest(common_utils.TestCase, _WithExport):
    hw_classification = HardwareClassification.GENERIC

    def test_group_norm_opset_21(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.group_norm(x, 4)

        x = torch.randn(1, 4, 4, 4, dtype=torch.float32)
        onnx_program = self.export(Model(), (x,), opset_version=21)
        # TODO(after ort support): As of ONNX Runtime 1.22, the operator is not implemented yet.
        # call assert_onnx_program after ort support
        self.assertIn(
            "GroupNormalization",
            [node.op_type for node in onnx_program.model.graph],
        )

    def test_attention_opset_23(self):
        class Model(torch.nn.Module):
            def forward(self, query, key, value):
                return torch.nn.functional.scaled_dot_product_attention(
                    query, key, value
                )

        query = torch.rand(32, 8, 128, 64, dtype=torch.float16)
        key = torch.rand(32, 8, 128, 64, dtype=torch.float16)
        value = torch.rand(32, 8, 128, 64, dtype=torch.float16)

        onnx_program = self.export(Model(), (query, key, value), opset_version=23)
        self.assertEqual(["Attention"], [n.op_type for n in onnx_program.model.graph])

        onnx_testing.assert_onnx_program(onnx_program, atol=1e-2, rtol=1)

    def test_rms_norm(self):
        """Test RMS normalization with various configurations."""

        class RMSNormModel(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.rms_norm(x, [3])

        x = torch.randn(2, 5, 3)
        onnx_program = self.export(RMSNormModel(), (x,), opset_version=23)
        onnx_testing.assert_onnx_program(onnx_program)

        # Test with multi-dimensional normalized_shape
        class RMSNormModel2D(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.rms_norm(x, [7, 3])

        x = torch.randn(2, 5, 7, 3)
        onnx_program = self.export(RMSNormModel2D(), (x,), opset_version=23)
        onnx_testing.assert_onnx_program(onnx_program)

    def test_rms_norm_with_weight(self):
        """Test RMS normalization with weight parameter."""

        class RMSNormWithWeight(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(3))

            def forward(self, x):
                return torch.nn.functional.rms_norm(x, [3], weight=self.weight)

        x = torch.randn(2, 5, 3)

        onnx_program = self.export(RMSNormWithWeight(), (x,), opset_version=23)

        onnx_testing.assert_onnx_program(onnx_program)

    def test_rms_norm_with_eps(self):
        """Test RMS normalization with custom epsilon."""

        class RMSNormWithEps(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.rms_norm(x, [3], eps=1e-5)

        x = torch.randn(2, 5, 3)

        onnx_program = self.export(RMSNormWithEps(), (x,), opset_version=23)

        onnx_testing.assert_onnx_program(onnx_program)

    def test_enable_gqa_in_attention_23_with_dropout(self):
        class Model(torch.nn.Module):
            def forward(self, q, k, v):
                return torch.nn.functional.scaled_dot_product_attention(  # pylint: disable=not-callable
                    q, k, v, enable_gqa=True, dropout_p=0.1
                )

        model = Model()

        query = torch.randn(2, 4, 8, 16)
        key = torch.randn(2, 2, 8, 16)
        value = torch.randn(2, 2, 8, 16)

        onnx_program = self.export(
            model,
            (
                query,
                key,
                value,
            ),
            opset_version=23,
        )
        # opset23 only uses manually gqa path when dropout is enabled,
        # and dropout makes the output non-deterministic,
        # so we check for the presence of the ops used in that path.
        all_ops = [node.op_type for node in onnx_program.model.graph]
        self.assertIn("Unsqueeze", all_ops)
        self.assertIn("Expand", all_ops)
        self.assertIn("Reshape", all_ops)

    def test_onnx_export_invoke_subgraph(self):
        class InvokeSubgraphModel(torch.nn.Module):
            def forward(self, x, y):
                def inner_fn(a, b):
                    return torch.mul(a, b) + a

                return torch.compiler.nested_compile_region(inner_fn)(x, y)

        x = torch.randn(8)
        y = torch.randn(8)

        onnx_program = self.export(InvokeSubgraphModel(), (x, y), optimize=False)

        # TODO(justinchuby): Function preservation not implemented yet in ONNX exporter
        # # Verify that the function is preserved in the ONNX graph
        # # The function should appear in the model's functions list
        # onnx_model = onnx_program.model
        # self.assertGreater(
        #     len(onnx_model.functions),
        #     0,
        #     "Expected at least one function in the ONNX model",
        # )

        # Verify the output is correct
        onnx_testing.assert_onnx_program(onnx_program, args=(x, y))

    @torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
    def test_onnx_export_invoke_subgraph_with_lifted_tensor_constant(self):
        # Covers the full decoder-style pipeline: a region wrapped in
        # ``nested_compile_region`` that captures an inline tensor constant,
        # repeated several times so the region is materialized as an
        # invoke_subgraph HOP with a shared ``repeated_subgraph0`` submodule.
        # Exercises the decomposition / verifier / named_buffers /
        # FunctionalTensor / ONNX initializer paths end-to-end.
        @torch.compiler.nested_compile_region
        def block(x):
            w = torch.tensor([1.0, 2.0, 3.0, 4.0])
            return x * w + 1.0

        class RepeatedBlockModel(torch.nn.Module):
            def forward(self, x):
                x = block(x)
                x = block(x)
                x = block(x)
                return x

        x = torch.randn(4)

        onnx_program = self.export(RepeatedBlockModel(), (x,), optimize=False)

        # Regardless of whether the subgraph is preserved as an ONNX function
        # or inlined by the version converter, the lifted tensor constant must
        # be self-contained in the exported model: no ONNX function should
        # silently reference a root-graph initializer from its outer scope
        # (which is invalid ONNX and was the bug being fixed).
        root_initializer_names = {
            initializer.name
            for initializer in onnx_program.model.graph.initializers.values()
        }
        for function in onnx_program.model.functions.values():
            function_value_names = {value.name for value in function.inputs}
            for node in function:
                for input_value in node.inputs:
                    if input_value is None:
                        continue
                    if (
                        input_value.name in root_initializer_names
                        and input_value.name not in function_value_names
                    ):
                        self.fail(
                            f"ONNX function {function.name} captures root graph "
                            f"initializer {input_value.name}"
                        )
                function_value_names.update(
                    output.name for output in node.outputs if output is not None
                )


if __name__ == "__main__":
    common_utils.run_tests()
