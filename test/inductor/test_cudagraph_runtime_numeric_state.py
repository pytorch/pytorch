# Owner(s): ["module: inductor"]

import sys
import unittest

import torch
from torch._dynamo.utils import counters
from torch._inductor import config
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    TestCase,
)


@unittest.skipIf(
    sys.platform != "linux" or torch.version.hip is not None,
    "Linux CUDA required",
)
class TestRuntimeNumericState(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        if torch.cuda.get_allocator_backend() != "native":
            self.skipTest("native CUDA allocator required")
        torch._dynamo.reset()
        counters.clear()

    @parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_readonly_nan_buffer_preserves_bits_and_alias(self, device, dtype):
        bits_dtype = torch.int32 if dtype == torch.float32 else torch.int16
        nan_bits = 0x7FC01234 if dtype == torch.float32 else 0x7FC1

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                buffer = torch.arange(64, dtype=dtype)
                buffer.view(bits_dtype)[10] = nan_bits
                self.register_buffer("buffer", buffer.to(device))

            def forward(self, value):
                return value * 3 + torch.nan_to_num(self.buffer.float()), self.buffer

        model = Model()
        values = [torch.full((64,), step + 1.0, device=device) for step in range(6)]
        self.assertEqual(len({value.data_ptr() for value in values}), len(values))
        options = {
            "triton.cudagraphs": True,
            "triton.cudagraph_runtime": True,
            "triton.cudagraph_runtime_strict": True,
            "triton.cudagraph_runtime_indirect_pointers": False,
        }
        retained = []
        with config.patch(options):
            compiled = torch.compile(model, fullgraph=True)
            for step, value in enumerate(values):
                model.buffer[0].fill_(step + 1)
                expected_bits = model.buffer.view(bits_dtype).clone()
                expected = value * 3 + torch.nan_to_num(model.buffer.float())
                before = counters["inductor"].copy()
                graphs = counters["stats"]["unique_graphs"]
                actual, alias = compiled(value)
                self.assertEqual(actual, expected)
                self.assertEqual(alias.data_ptr(), model.buffer.data_ptr())
                self.assertEqual(
                    alias.untyped_storage().data_ptr(),
                    model.buffer.untyped_storage().data_ptr(),
                )
                self.assertEqual(model.buffer.view(bits_dtype), expected_bits)
                self.assertEqual(alias.view(bits_dtype)[10].item(), nan_bits)
                retained.append((actual, expected))
                expected_counts = {
                    "direct_calls": int(step == 0),
                    "captures": 2 if step == 1 else 0,
                    "replays": int(step > 0),
                    "declines": 0,
                }
                for name, count in expected_counts.items():
                    key = "cudagraph_runtime_" + name
                    self.assertEqual(counters["inductor"][key] - before[key], count)
                if step > 0:
                    self.assertEqual(counters["stats"]["unique_graphs"], graphs)
        for actual, expected in retained:
            self.assertEqual(actual, expected)
        torch.cuda.synchronize(device)


instantiate_device_type_tests(TestRuntimeNumericState, globals(), only_for="cuda")


if __name__ == "__main__":
    run_tests()
