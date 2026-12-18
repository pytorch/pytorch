"""Regression coverage for Dynamo's synthetic scalar tensor inputs."""

import struct

import torch
from torch.overrides import TorchFunctionMode
from torch.testing._internal.common_utils import TestCase, run_tests
from torch.utils._python_dispatch import TorchDispatchMode


class TestFullPrecisionScalarBoxing(TestCase):
    def test_fullprec_float_is_fresh_cpu_float64(self):
        for bits in (0, 1, 1 << 63, 0x7FF8000000001234, 0x7FEFFFFFFFFFFFFF):
            data = struct.pack("=Q", bits)
            val = struct.unpack("=d", data)[0]
            observed = torch._as_tensor_fullprec(val)
            self.assertEqual(observed.shape, torch.Size([]))
            self.assertEqual(observed.device, torch.device("cpu"))
            self.assertEqual(observed.dtype, torch.float64)
            self.assertEqual(struct.pack("=d", observed.item()), data)
        a = torch._as_tensor_fullprec(2.5)
        b = torch._as_tensor_fullprec(2.5)
        a.add_(10)
        self.assertEqual(b.item(), 2.5)

    def test_fullprec_float_respects_overrides(self):
        function_events = []
        dispatch_events = []

        class ObserveFunction(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                function_events.append(func)
                return func(*args, **(kwargs or {}))

        class ObserveDispatch(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                dispatch_events.append(func)
                return func(*args, **(kwargs or {}))

        with ObserveFunction():
            torch._as_tensor_fullprec(1.25)
        self.assertIn(torch.as_tensor, function_events)
        with ObserveDispatch():
            torch._as_tensor_fullprec(1.25)
        self.assertIn(torch.ops.aten.lift_fresh.default, dispatch_events)


if __name__ == "__main__":
    run_tests()
