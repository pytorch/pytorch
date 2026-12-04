# Owner(s): ["module: inductor"]

import torch
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


class TestCUDAGraphCPUTransfer(TestCase):
    hw_classification = HardwareClassification.CUDA

    @dtypes(torch.float32, torch.complex64)
    def test_cpu_computation_between_cuda_regions(self, device, dtype):
        def fn(x, host):
            return (x + host.sin().to(x.device)).cos()

        compiled = torch.compile(
            fn,
            fullgraph=True,
            options={"graph_partition": True, "triton.cudagraphs": True},
        )
        for _ in range(4):
            x = torch.randn(64, device=device, dtype=dtype)
            host = torch.randn(64, dtype=dtype)
            self.assertEqual(compiled(x, host), fn(x, host))


instantiate_device_type_tests(TestCUDAGraphCPUTransfer, globals(), only_for="cuda")

if __name__ == "__main__":
    run_tests()
