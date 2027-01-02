# Owner(s): ["module: inductor"]

from unittest.mock import patch

import torch
from torch._higher_order_ops import triton_kernel_wrap
from torch._inductor.graph import GraphLowering
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


class TestExtractAutotuneInputs(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _lowering_for(self, example: torch.Tensor) -> GraphLowering:
        graph = torch.fx.Graph()
        tensor = graph.placeholder("tensor")
        kernel_input = graph.call_function(torch.square, (tensor,))
        kernel = triton_kernel_wrap.triton_kernel_wrapper_mutation
        graph.call_function(
            kernel,
            kwargs={
                "kernel_idx": 0,
                "constant_args_idx": 0,
                "grid": [(1, 1, 1)],
                "kwargs": {"data": kernel_input},
                "tma_descriptor_metadata": {},
            },
        )
        graph.output((kernel_input,))
        tensor.meta["val"] = example
        kernel_input.meta["val"] = example.detach().square()
        return GraphLowering(torch.fx.GraphModule({}, graph))

    def _extract(self, lowering: GraphLowering, example: torch.Tensor) -> None:
        kernel = triton_kernel_wrap.triton_kernel_wrapper_mutation
        call_function = torch.fx.Interpreter.call_function

        def call_without_triton(interpreter, target, args, kwargs):
            if target is kernel:
                return None
            return call_function(interpreter, target, args, kwargs)

        with (
            patch.object(triton_kernel_wrap, "get_mutated_tensors", return_value=set()),
            patch.object(torch.fx.Interpreter, "call_function", call_without_triton),
        ):
            lowering.extract_autotune_inputs([example])

    def test_leaf_sample_inputs(self):
        example = torch.arange(3, dtype=torch.float32)
        self.assertTrue(example.is_leaf)
        lowering = self._lowering_for(example)
        self._extract(lowering, example)
        self.assertEqual(len(lowering.autotuning_inputs), 1)
        torch.testing.assert_close(lowering.autotuning_inputs[0], example.square())
        torch.testing.assert_close(example, torch.arange(3, dtype=torch.float32))

    def test_non_leaf_sample_inputs(self):
        leaf = torch.arange(3, dtype=torch.float32, requires_grad=True)
        example = leaf * 3
        self.assertFalse(example.is_leaf)
        lowering = self._lowering_for(example)
        self._extract(lowering, example)
        self.assertEqual(len(lowering.autotuning_inputs), 1)
        torch.testing.assert_close(
            lowering.autotuning_inputs[0], example.detach().square()
        )
        torch.testing.assert_close(example, leaf * 3)


if __name__ == "__main__":
    run_tests()
