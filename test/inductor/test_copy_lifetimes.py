# Owner(s): ["module: inductor"]

import torch
from torch._inductor import config
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    TestCase,
)


class TestCopyLifetimes(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @dtypes(torch.float32, torch.float64)
    @parametrize("copy_view", [False, True])
    @config.patch({"triton.cudagraphs": False})
    def test_saved_copy_before_input_mutation(self, device, dtype, copy_view):
        def fn(x, queue):
            saved = (
                queue.t().clone().detach().t() if copy_view else queue.clone().detach()
            )
            result = x @ saved
            torch._dynamo.graph_break()
            with torch.no_grad():
                queue.add_(1)
            return result

        x = (
            (torch.arange(32, device=device, dtype=dtype) / 32)
            .reshape(4, 8)
            .requires_grad_()
        )
        queue = (torch.arange(128, device=device, dtype=dtype) / 16).reshape(8, 16)
        original = queue.clone()
        result = torch.compile(fn)(x, queue)
        result.sum().backward()
        self.assertEqual(result, x @ original)
        self.assertEqual(x.grad, original.sum(dim=1).expand_as(x))
        self.assertEqual(queue, original + 1)


instantiate_device_type_tests(TestCopyLifetimes, globals(), except_for=("mps", "xpu"))

if __name__ == "__main__":
    run_tests()
