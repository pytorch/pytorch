# Owner(s): ["module: inductor"]
from collections.abc import Callable
from typing import Any

import torch
from torch._inductor.fx_passes.pre_grad import (
    linear_permute_fusion,
    linear_transpose,
    permute_linear_fusion,
    permute_matmul_fusion,
    remove_identity,
    sink_cat_after_pointwise,
    transpose_linear,
    transpose_matmul,
)
from torch._inductor.test_case import run_tests, TestCase
from torch.fx.passes.shape_prop import ShapeProp
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


PassFunc = Callable[[torch.fx.GraphModule, Any], torch.fx.GraphModule]


def chain_passes(*passes: PassFunc) -> PassFunc:
    def parent_pass(module: torch.fx.GraphModule, input: Any) -> torch.fx.GraphModule:
        for pass_ in passes:
            if isinstance(module, torch.fx.GraphModule):
                ShapeProp(module).propagate(*input)
            module = pass_(module)
        return module

    return parent_pass


def count_call(module: torch.fx.GraphModule, op: str, target_op: Any) -> int:
    return sum(
        1 if (n.op == op and n.target == target_op) else 0 for n in module.graph.nodes
    )


def count_call_function(module: torch.fx.GraphModule, target_op: Any) -> int:
    return count_call(module, "call_function", target_op)


def count_call_method(module: torch.fx.GraphModule, target_op: Any) -> int:
    return count_call(module, "call_method", target_op)


class TestFxFusion(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("call_form", ("positional", "keyword"))
    def test_remove_identity(self, call_form: str):
        class Module(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.identity = torch.nn.Identity()

            def forward(self, x):
                if call_form == "keyword":
                    return self.identity(input=x).tanh()
                return self.identity(x).tanh()

        module = Module()
        inputs = [torch.randn(8, 8)]
        trace_func = chain_passes(torch.fx.symbolic_trace, remove_identity)
        traced = trace_func(module, inputs)

        self.assertEqual(count_call(traced, "call_module", "identity"), 0)
        torch.testing.assert_close(module(*inputs), traced(*inputs))

    def test_sink_cat_after_pointwise(self):
        def test_kwarg(x, y):
            return torch.cat([x, y], dim=-1).view(-1).view(128).tanh()

        def test_arg(x, y):
            return torch.cat([x, y], -1).view(-1).view(128).tanh()

        def test_arg2(x, y):
            return torch.cat([x, y]).view(-1).view(128).tanh()

        def test_kwarg2(x, y):
            return torch.cat(tensors=[x, y], dim=0).tanh()

        def test_kwarg3(x, y):
            return torch.cat(tensors=[x, y], dim=0).view(128).tanh()

        def test_axis(x, y):
            return torch.cat([x, y], axis=-1).tanh()

        def test_out_none(x, y):
            return torch.cat([x, y], dim=-1, out=None).tanh()

        trace_func = chain_passes(torch.fx.symbolic_trace, sink_cat_after_pointwise)
        inputs = [
            torch.randn(8, 8),
            torch.randn(8, 8),
        ]
        for f in [
            test_kwarg,
            test_arg,
            test_arg2,
            test_kwarg2,
            test_kwarg3,
            test_axis,
            test_out_none,
        ]:
            traced = trace_func(f, inputs)
            torch.testing.assert_close(f(*inputs), traced(*inputs))
            self.assertEqual(count_call_method(traced, "tanh"), 2)

    def test_sink_cat_after_pointwise_out_kwarg(self):
        out = torch.empty(8, 16)

        def test_out(x, y):
            return torch.cat([x, y], dim=-1, out=out).tanh()

        trace_func = chain_passes(torch.fx.symbolic_trace, sink_cat_after_pointwise)
        inputs = [
            torch.randn(8, 8),
            torch.randn(8, 8),
        ]
        traced = trace_func(test_out, inputs)
        torch.testing.assert_close(test_out(*inputs), traced(*inputs))
        self.assertEqual(count_call_function(traced, torch.cat), 1)
        self.assertEqual(count_call_method(traced, "tanh"), 1)

    def test_sink_cat_after_pointwise_relu(self):
        def test_f_relu(x, y):
            return torch.nn.functional.relu(torch.cat([x, y], dim=-1))

        def test_f_relu_inplace(x, y):
            return torch.nn.functional.relu(torch.cat([x, y], dim=-1), inplace=True)

        trace_func = chain_passes(torch.fx.symbolic_trace, sink_cat_after_pointwise)
        inputs = [
            torch.randn(8, 8),
            torch.randn(8, 8),
        ]
        traced = trace_func(test_f_relu, inputs)
        torch.testing.assert_close(test_f_relu(*inputs), traced(*inputs))
        self.assertEqual(count_call_function(traced, torch.nn.functional.relu), 2)
        self.assertEqual(count_call_function(traced, torch.cat), 1)

        traced_inplace = trace_func(test_f_relu_inplace, inputs)
        torch.testing.assert_close(
            test_f_relu_inplace(*inputs), traced_inplace(*inputs)
        )
        self.assertEqual(
            count_call_function(traced_inplace, torch.nn.functional.relu), 1
        )
        self.assertEqual(count_call_function(traced_inplace, torch.cat), 1)

    def test_sink_cat_after_pointwise_relu_dynamo(self):
        graphs = []

        def backend(gm, example_inputs):
            sink_cat_after_pointwise(gm)
            graphs.append(gm)
            return gm.forward

        def test_f_relu(x, y):
            return torch.nn.functional.relu(torch.cat([x, y], dim=-1))

        def test_nn_relu(x, y):
            return torch.nn.ReLU()(torch.cat([x, y], dim=-1))

        inputs = (torch.randn(8, 8), torch.randn(8, 8))
        for f in (test_f_relu, test_nn_relu):
            torch._dynamo.reset()
            graphs.clear()
            compiled = torch.compile(f, backend=backend, fullgraph=True)
            torch.testing.assert_close(compiled(*inputs), f(*inputs))
            self.assertEqual(
                count_call_function(graphs[-1], torch.nn.functional.relu), 2
            )
            self.assertEqual(count_call_function(graphs[-1], torch.cat), 1)

    def test_linear_permute_fusion(self):
        class TestModule(torch.nn.Module):
            def __init__(self, k: int, n: int, has_bias: bool):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(n, k))
                self.has_bias = has_bias
                if has_bias:
                    self.bias = torch.nn.Parameter(torch.randn(n))

            def forward(self, input: torch.Tensor):
                if self.has_bias:
                    a0 = torch.nn.functional.linear(input, self.weight, self.bias)
                else:
                    a0 = torch.nn.functional.linear(input, self.weight)
                b0 = a0.permute(0, 2, 1)
                return b0

        m, k, n = 16, 8, 4
        trace_func = chain_passes(torch.fx.symbolic_trace, linear_permute_fusion)
        for has_bias in [True, False]:
            module = TestModule(k, n, has_bias).eval()
            input = torch.randn(6, m, k)
            traced = trace_func(module, [input])
            num_linear = count_call_function(traced, torch.nn.functional.linear)
            num_linear_transpose = count_call_function(traced, linear_transpose)
            self.assertEqual(num_linear, 0)
            self.assertEqual(num_linear_transpose, 1)

            torch.testing.assert_close(module(input), traced(input))

    def test_permute_linear_fusion(self):
        class TestModule(torch.nn.Module):
            def __init__(self, k: int, n: int, has_bias: bool):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(n, k))
                self.has_bias = has_bias
                if has_bias:
                    self.bias = torch.nn.Parameter(torch.randn(n))

            def forward(self, input: torch.Tensor):
                input1 = input.permute(0, 2, 1)
                if self.has_bias:
                    return torch.nn.functional.linear(input1, self.weight, self.bias)
                return torch.nn.functional.linear(input1, self.weight)

        m, k, n = 16, 8, 4

        trace_func = chain_passes(torch.fx.symbolic_trace, permute_linear_fusion)
        for has_bias in [True, False]:
            module = TestModule(k, n, has_bias).eval()
            input = torch.randn(6, k, m)
            traced = trace_func(module, [input])
            num_linear = count_call_function(traced, torch.nn.functional.linear)
            num_transpose_linear = count_call_function(traced, transpose_linear)
            self.assertEqual(num_linear, 0)
            self.assertEqual(num_transpose_linear, 1)

            torch.testing.assert_close(module(input), traced(input))

    def test_permute_bmm_fusion(self):
        class TestModule(torch.nn.Module):
            def __init__(self, batch: int, k: int, n: int):
                super().__init__()
                self.other = torch.randn(batch, k, n)

            def forward(self, input: torch.Tensor):
                input1 = input.permute(0, 2, 1)
                output = torch.bmm(input1, self.other)
                return output

        batch, m, k, n = 6, 16, 8, 4

        trace_func = chain_passes(torch.fx.symbolic_trace, permute_matmul_fusion)
        module = TestModule(batch, k, n).eval()
        input = torch.randn(batch, k, m)
        traced = trace_func(module, [input])
        num_bmm = count_call_function(traced, torch.bmm)
        num_transpose_matmul = count_call_function(traced, transpose_matmul)
        self.assertEqual(num_bmm, 0)
        self.assertEqual(num_transpose_matmul, 1)

        torch.testing.assert_close(module(input), traced(input))

    def test_remove_identity_shared_instance(self):
        # One nn.Identity reachable under two attribute names, each with
        # its own call_module node.
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.id1 = self.id2 = torch.nn.Identity()

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        graph.output(graph.call_module("id2", (graph.call_module("id1", (x,)),)))
        gm = remove_identity(torch.fx.GraphModule(M(), graph))
        self.assertEqual(count_call(gm, "call_module", "id1"), 0)
        self.assertEqual(count_call(gm, "call_module", "id2"), 0)
        input = torch.randn(2, 4)
        torch.testing.assert_close(gm(input), input)


instantiate_parametrized_tests(TestFxFusion)


if __name__ == "__main__":
    run_tests()
