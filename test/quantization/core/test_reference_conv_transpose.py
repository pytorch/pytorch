# Owner(s): ["oncall: quantization"]

import torch
import torch.ao.nn.quantized.reference as qr
import torch.nn as nn
from torch.testing._internal.common_utils import run_tests, TestCase


class TestReferenceConvTranspose(TestCase):
    """The reference ConvTranspose modules must honor an explicit output_size
    (i.e. compute output_padding) and agree with the equivalent float module.

    The module weights are integers so the default int8 quant-dequant of the
    weight is an identity and the comparison is exact.
    """

    def _check(self, N):
        make_float = {
            1: lambda: nn.ConvTranspose1d(2, 3, kernel_size=3, stride=2, padding=1, dilation=2, bias=False),
            2: lambda: nn.ConvTranspose2d(2, 3, kernel_size=3, stride=2, padding=1, dilation=2, bias=False),
            3: lambda: nn.ConvTranspose3d(2, 3, kernel_size=3, stride=2, padding=1, dilation=2, bias=False),
        }[N]
        make_ref = {
            1: lambda: qr.ConvTranspose1d(2, 3, kernel_size=3, stride=2, padding=1, dilation=2, bias=False),
            2: lambda: qr.ConvTranspose2d(2, 3, kernel_size=3, stride=2, padding=1, dilation=2, bias=False),
            3: lambda: qr.ConvTranspose3d(2, 3, kernel_size=3, stride=2, padding=1, dilation=2, bias=False),
        }[N]
        x_shape = {1: (1, 2, 8), 2: (1, 2, 8, 9), 3: (1, 2, 4, 5, 6)}[N]
        output_sizes = {
            1: ([18], [1, 18]),
            2: ([18, 20], [1, 18, 20]),
            3: ([10, 12, 14], [1, 10, 12, 14]),
        }[N]

        float_mod = make_float()
        ref_mod = make_ref()
        with torch.no_grad():
            int_weight = torch.round(float_mod.weight)
            float_mod.weight = nn.Parameter(int_weight.clone())
            ref_mod.weight.copy_(int_weight)

        x = torch.randn(*x_shape)
        for output_size in output_sizes:
            self.assertEqual(
                ref_mod(x, output_size=output_size), float_mod(x, output_size=output_size)
            )

    def test_conv_transpose1d_output_size(self):
        self._check(1)

    def test_conv_transpose2d_output_size(self):
        self._check(2)

    def test_conv_transpose3d_output_size(self):
        self._check(3)


if __name__ == "__main__":
    run_tests()
