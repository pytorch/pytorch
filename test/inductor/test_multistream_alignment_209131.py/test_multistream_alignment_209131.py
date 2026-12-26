# Owner(s): ["oncall: inductor"]
import unittest

import torch
from torch.testing._internal.common_utils import run_tests, TEST_CUDA
from torch.testing._internal.inductor_utils import (
    InductorTestCase,
    xfailIfNoAcceleratorTriton,
)


@unittest.skipUnless(TEST_CUDA, "requires CUDA")
@xfailIfNoAcceleratorTriton
class TestMultistreamAlignment209131(InductorTestCase):
    def test_multistream_alignment_copy_after_free(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/209131.
        # A backward-graph input read on a side stream, and then only as a
        # control (WeakDep) dependency of a record_event node on the default
        # stream, must not get a second deferred alignment copy after it was
        # freed. The spurious copy re-emitted `<name>_orig = <name>` after both
        # locals were deleted, crashing the generated wrapper with
        # UnboundLocalError (`tangents_2`).
        s1 = torch.cuda.Stream()

        def fn(x, w):
            a = torch.sin(x @ w) + 0.1
            ev = torch.cuda.Event()
            ev.record()
            with torch.cuda.stream(s1):
                s1.wait_event(ev)
                base = (x @ w).tanh()
                b = torch.as_strided_scatter(
                    base, torch.sin(x[:, :16]), (16, 16), (32, 1), 4
                )
                ev2 = torch.cuda.Event()
                ev2.record()
            torch.cuda.current_stream().wait_event(ev2)
            return a, b

        torch.manual_seed(0)
        x = torch.randn(16, 32, device="cuda", requires_grad=True)
        w = torch.randn(32, 32, device="cuda", requires_grad=True)
        ea, eb = fn(x, w)
        (ea.sum() + eb.sum()).backward()
        xg, wg = x.grad.clone(), w.grad.clone()
        x.grad = w.grad = None

        x2 = x.detach().clone().requires_grad_(True)
        w2 = w.detach().clone().requires_grad_(True)
        ca, cb = torch.compile(fn)(x2, w2)
        (ca.sum() + cb.sum()).backward()
        self.assertEqual(ca, ea)
        self.assertEqual(cb, eb)
        self.assertEqual(x2.grad, xg)
        self.assertEqual(w2.grad, wg)


if __name__ == "__main__":
    run_tests()
