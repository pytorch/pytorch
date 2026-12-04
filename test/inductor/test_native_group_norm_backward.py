# Owner(s): ["module: inductor"]

import torch
from torch._dynamo.utils import counters
from torch._inductor.utils import run_and_get_code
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


class TestNativeGroupNormBackward(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        super().setUp()
        torch._dynamo.reset()
        counters.clear()

    @dtypes(torch.float32, torch.float64)
    @parametrize("affine", [False, True])
    @parametrize("channels_last", [False, True])
    def test_native_backward_and_replay(self, device, dtype, affine, channels_last):
        cuda = torch.device(device).type == "cuda"

        def backward(grad, x, mean, rstd, weight):
            return torch.ops.aten.native_group_norm_backward.default(
                grad, x, mean, rstd, weight, 2, 8, 20, 4, [True, affine, affine]
            )

        compiled = torch.compile(
            backward,
            fullgraph=True,
            options={
                "native_group_norm_backward": True,
                "triton.cudagraphs": cuda,
            },
        )
        for iteration in range(4):
            x = torch.randn(2, 8, 4, 5, device=device, dtype=dtype)
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            grad = torch.randn_like(x)
            weight = torch.randn(8, device=device, dtype=dtype) if affine else None
            _, mean, rstd = torch.ops.aten.native_group_norm.default(
                x, weight, None, 2, 8, 20, 4, 1e-5
            )
            expected = backward(grad, x, mean, rstd, weight)
            if iteration == 0:
                actual, code = run_and_get_code(compiled, grad, x, mean, rstd, weight)
                self.assertIn(
                    "aten.native_group_norm_backward.default", "\n".join(code)
                )
            else:
                actual = compiled(grad, x, mean, rstd, weight)
            self.assertEqual(actual, expected, atol=0, rtol=0)

    @dtypes(torch.float32)
    def test_native_setting_changes_cached_code(self, device, dtype):
        x = torch.randn(2, 8, 4, 5, device=device, dtype=dtype)
        grad = torch.randn_like(x)
        weight = torch.randn(8, device=device, dtype=dtype)
        _, mean, rstd = torch.ops.aten.native_group_norm.default(
            x, weight, None, 2, 8, 20, 4, 1e-5
        )

        def backward(grad, x, mean, rstd, weight):
            return torch.ops.aten.native_group_norm_backward.default(
                grad, x, mean, rstd, weight, 2, 8, 20, 4, [True, True, True]
            )

        expected = backward(grad, x, mean, rstd, weight)
        for native in (False, True, False):
            compiled = torch.compile(
                backward,
                fullgraph=True,
                options={
                    "native_group_norm_backward": native,
                    "triton.cudagraphs": False,
                },
            )
            actual, code = run_and_get_code(compiled, grad, x, mean, rstd, weight)
            self.assertEqual(actual, expected)
            self.assertEqual(
                "aten.native_group_norm_backward.default" in "\n".join(code), native
            )


instantiate_device_type_tests(
    TestNativeGroupNormBackward, globals(), except_for=("mps", "xpu")
)

if __name__ == "__main__":
    run_tests()
