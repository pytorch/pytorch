# Owner(s): ["module: autograd"]

import logging

import torch
from torch.testing._internal.common_utils import HardwareClassification
from torch.testing._internal.logging_utils import LoggingTestCase, make_logging_test


class TestAutogradLogging(LoggingTestCase):
    hw_classification = HardwareClassification.GENERIC

    @make_logging_test(autograd=logging.DEBUG)
    def test_logging(self, records):
        a = torch.rand(10, requires_grad=True)
        b = a.mul(2).div(3).sum()
        c = b.clone()
        torch.autograd.backward((b, c))

        self.assertEqual(len(records), 5)
        expected = [
            "CloneBackward0",
            "SumBackward0",
            "DivBackward0",
            "MulBackward0",
            "AccumulateGrad",
        ]

        for i, record in enumerate(records):
            self.assertIn(expected[i], record.getMessage())

    @make_logging_test(autograd=logging.DEBUG)
    def test_logging_outputs_share_grad_fn(self, records):
        a = torch.rand(2, requires_grad=True)
        b, c = a.unbind()
        torch.autograd.backward((b, c))

        self.assertEqual(len(records), 2)
        for name, record in zip(["UnbindBackward0", "AccumulateGrad"], records):
            self.assertIn(name, record.getMessage())


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
