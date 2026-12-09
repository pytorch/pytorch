"""Regression tests intended for test/inductor/test_cpu_batch_norm_pair.py."""

import unittest

import torch
from torch.nn import functional as F
from torch.testing import assert_close


class TestCpuBatchNormPair(unittest.TestCase):
    def test_training_backward_uses_residual_statistics(self):
        # The reported forward takes no affine/gradient path. A skewed
        # near-ULP channel separately checks the paired training backward.
        x = torch.full((2, 4, 64, 64), float(2**24))
        x[0].flatten(1)[:, 1:3073] -= 2
        noise = torch.arange(x.numel()).reshape_as(x).remainder(7).float() - 3
        w = torch.ones(4, requires_grad=True)
        b = torch.zeros(4, requires_grad=True)
        running_mean = torch.zeros(4)
        running_var = torch.ones(4)

        def apply(x, weight, bias, mean, variance):
            return F.batch_norm(
                x, running_mean=mean, running_var=variance, weight=weight, bias=bias,
                training=True,
            )

        x.requires_grad_()
        y = torch.compile(apply, fullgraph=True)(x, w, b, running_mean, running_var)
        grads = torch.autograd.grad(y, (x, w, b), noise)
        xd = x.detach().double().requires_grad_()
        wd = w.detach().double().requires_grad_()
        bd = b.detach().double().requires_grad_()
        ref_mean = torch.zeros(4, dtype=torch.float64)
        ref_var = torch.ones(4, dtype=torch.float64)
        reference = apply(xd, wd, bd, ref_mean, ref_var)
        reference_grads = torch.autograd.grad(reference, (xd, wd, bd), noise.double())
        for name, actual, expected in zip(
            ("forward", "input gradient", "weight gradient", "bias gradient",
             "running mean", "running variance"),
            (y, *grads, running_mean, running_var),
            (reference, *reference_grads, ref_mean, ref_var),
        ):
            with self.subTest(output=name):
                assert_close(actual.double(), expected, atol=1e-5, rtol=1e-5)

    def test_public_backward_consumes_supplied_mean(self):
        def public(grad, x, weight, mean, invstd):
            return torch.ops.aten.native_batch_norm_backward.default(
                grad, x, weight, None, None, mean, invstd, True, 1e-5, [True, True, True],
            )

        gen = torch.Generator().manual_seed(198849)
        x = torch.randn((2, 4, 7, 11), generator=gen) + 300
        grad = torch.randn(x.shape, generator=gen)
        import torch._inductor.fx_passes.batch_norm as paired
        from unittest.mock import patch

        args = (grad, x, torch.ones(4), torch.arange(4, dtype=torch.float32),
                torch.full((4,), 0.125))
        # The compiled stock public operation is the control, with the same
        # decomposition and intentionally arbitrary saved statistics.
        with patch.object(paired, "rewrite_batch_norm", lambda _module: None):
            reference = torch.compile(public, fullgraph=True)(*args)
        torch._dynamo.reset()
        result = torch.compile(public, fullgraph=True)(*args)
        assert_close(result, reference, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
