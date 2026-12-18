# Owner(s): ["module: inductor"]

import sys
import unittest
from copy import deepcopy

import torch
from torch._dynamo.utils import counters
from torch._inductor import config
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


@unittest.skipIf(
    sys.platform != "linux" or torch.version.hip is not None,
    "Linux CUDA required",
)
class TestRuntimeTrainingEval(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        if torch.cuda.get_allocator_backend() != "native":
            self.skipTest("native CUDA allocator required")
        torch._dynamo.reset()
        counters.clear()

    @config.patch({"fallback_random": False, "align_random_eager": False})
    def test_training_eval_transitions(self, device):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(32, 32)
                self.norm = torch.nn.BatchNorm1d(32)
                self.dropout = torch.nn.Dropout(0.2)

            def forward(self, value):
                return self.dropout(self.norm(self.linear(value))).sin()

        torch.manual_seed(17)
        template = Model().to(device)
        modes = [True] * 5 + [False] * 4 + [True] * 4 + [False] * 3 + [True] * 3
        generator = torch.Generator().manual_seed(321)
        inputs = [torch.randn(8, 32, generator=generator) for _ in modes]

        def run(runtime):
            torch._dynamo.reset()
            counters.clear()
            model = deepcopy(template)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            values = [value.to(device) for value in inputs]
            records, retained = [], []
            visits = {False: 0, True: 0}
            training_steps = 0
            options = {
                "graph_partition": True,
                "triton.cudagraphs": runtime,
                "triton.cudagraph_runtime": runtime,
                "triton.cudagraph_runtime_strict": True,
                "triton.cudagraph_runtime_indirect_pointers": False,
            }
            with config.patch(options):
                compiled = torch.compile(model, fullgraph=True)
                torch.manual_seed(123)
                for training, value in zip(modes, values):
                    model.train(training)
                    value.requires_grad_(training)
                    optimizer.zero_grad(set_to_none=True)
                    before = counters["inductor"].copy()
                    graphs = counters["stats"]["unique_graphs"]
                    with torch.set_grad_enabled(training):
                        output = compiled(value)
                        if training:
                            output.square().sum().backward()
                    gradients = {
                        name: None if parameter.grad is None else parameter.grad.cpu()
                        for name, parameter in model.named_parameters()
                    }
                    if training:
                        optimizer.step()
                        training_steps += 1
                    record = {
                        "output": output.detach().cpu(),
                        "input_gradient": None
                        if value.grad is None
                        else value.grad.cpu(),
                        "gradients": gradients,
                        "state": {
                            name: tensor.detach().cpu()
                            for name, tensor in model.state_dict().items()
                        },
                        "rng": torch.cuda.get_rng_state(device),
                    }
                    self.assertEqual(
                        record["state"]["norm.num_batches_tracked"].item(),
                        training_steps,
                    )
                    records.append(record)
                    retained.append(output.detach())
                    if runtime and visits[training] >= 4:
                        for name in ["direct_calls", "captures", "declines"]:
                            key = "cudagraph_runtime_" + name
                            self.assertEqual(counters["inductor"][key], before[key])
                        self.assertEqual(counters["stats"]["unique_graphs"], graphs)
                        key = "cudagraph_runtime_replays"
                        self.assertGreater(counters["inductor"][key], before[key])
                    visits[training] += 1
            for value, record in zip(retained, records):
                self.assertEqual(value.cpu(), record["output"])
            if runtime:
                self.assertGreater(
                    counters["inductor"]["cudagraph_runtime_captures"], 0
                )
                self.assertGreater(counters["inductor"]["cudagraph_runtime_replays"], 0)
                self.assertEqual(counters["inductor"]["cudagraph_runtime_declines"], 0)
            else:
                for name in ["direct_calls", "captures", "replays", "declines"]:
                    self.assertEqual(
                        counters["inductor"]["cudagraph_runtime_" + name], 0
                    )
            return records

        expected = run(False)
        actual = run(True)
        self.assertEqual(actual, expected)


instantiate_device_type_tests(TestRuntimeTrainingEval, globals(), only_for="cuda")


if __name__ == "__main__":
    run_tests()
