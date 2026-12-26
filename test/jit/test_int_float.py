# Owner(s): ["oncall: jit"]

import math

import torch
from torch.testing._internal.common_utils import run_tests
from torch.testing._internal.jit_utils import JitTestCase


class TestTorchScriptIntFloat(JitTestCase):
    def test_int_float_rejects_nan_inf_and_out_of_range(self):
        @torch.jit._script.script
        def to_int(x: float) -> int:
            return int(x)

        self.assertEqual(to_int(3.7), 3)
        self.assertEqual(to_int(-3.7), -3)

        with self.assertRaisesRegex(
            RuntimeError, "ValueError: cannot convert float NaN to integer"
        ):
            to_int(math.nan)
        with self.assertRaisesRegex(
            RuntimeError, "OverflowError: cannot convert float infinity to integer"
        ):
            to_int(math.inf)
        with self.assertRaisesRegex(
            RuntimeError, "OverflowError: cannot convert float infinity to integer"
        ):
            to_int(-math.inf)
        with self.assertRaisesRegex(
            RuntimeError, "OverflowError: float out of range for int64"
        ):
            to_int(1e300)
        with self.assertRaisesRegex(
            RuntimeError, "OverflowError: float out of range for int64"
        ):
            to_int(-1e300)


if __name__ == "__main__":
    run_tests()
