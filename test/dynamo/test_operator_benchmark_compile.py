# Owner(s): ["module: benchmark"]

import sys
from pathlib import Path
from unittest import mock

import torch
from torch._dynamo.backends.debugging import aot_eager
from torch._dynamo.test_case import run_tests, TestCase
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
with mock.patch.object(sys, "path", [str(REPO_ROOT), *sys.path]):
    from benchmarks.operator_benchmark.benchmark_pytorch import (
        PyTorchOperatorTestCase,
        TorchBenchmarkBase,
    )


@instantiate_parametrized_tests
class TestOperatorBenchmarkCompile(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("warmup", [0, 2])
    def test_forward_reuses_graph_across_iteration_counts(self, warmup):
        class Add(TorchBenchmarkBase):
            def forward(self, x):
                return x + 1

        op = Add()
        op.inputs = {"x": torch.ones(4)}
        op.extract_inputs_tuple()
        case = PyTorchOperatorTestCase(op, test_config=None)
        compiled = []

        def backend(gm, inputs):
            run = mock.Mock(wraps=aot_eager(gm, inputs))
            compiled.append(run)
            return run

        with torch.compiler.set_stance(force_backend=backend):
            case.run_compile_forward(warmup)
            self.assertEqual(len(compiled), 1)
            self.assertEqual(compiled[0].call_count, max(1, warmup))
            op.inputs["x"].add_(1)
            case.run_compile_forward(4)
            case.run_compile_forward(8)

        self.assertEqual(len(compiled), 1)
        self.assertEqual(compiled[0].call_count, max(1, warmup) + 4 + 8)
        self.assertEqual(case.output, op.forward_impl_eager())


if __name__ == "__main__":
    run_tests()
