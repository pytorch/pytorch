# Owner(s): ["module: mkldnn"]
import ctypes
import os
import tempfile
import unittest

import torch
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


# Set by the zendnn job in pull.yml, which builds with USE_MKLDNN_ZENDNN=1
# and runs on an AMD AVX-512 machine.
ZENDNN_CONFIG = os.environ.get("TEST_CONFIG") == "zendnn"


def _flush_c_stdout():
    ctypes.CDLL(None).fflush(None)


@unittest.skipUnless(ZENDNN_CONFIG, "runs only in the zendnn test config")
class TestZenDNNDispatch(TestCase):
    hw_classification = HardwareClassification.CPU

    def _capture_verbose(self, fn):
        # oneDNN prints its verbose lines with C printf, so capture at the fd level.
        saved = os.dup(1)
        with tempfile.TemporaryFile(mode="w+") as out:
            try:
                os.dup2(out.fileno(), 1)
                with torch.backends.mkldnn.verbose(1):
                    fn()
                _flush_c_stdout()
            finally:
                os.dup2(saved, 1)
                os.close(saved)
            out.seek(0)
            return out.read()

    def test_bf16_and_fp32_matmul_dispatch_to_zendnn(self):
        self.assertTrue(torch.backends.mkldnn.is_available())

        x = torch.randn(128, 512)
        w = torch.randn(1024, 512)
        b = torch.randn(1024)
        xb, wb, bb = x.bfloat16(), w.bfloat16(), b.bfloat16()

        def run():
            torch.nn.functional.linear(xb, wb, bb)
            torch._C._nn.mkldnn_linear(x.to_mkldnn(), w.to_mkldnn(), b.to_mkldnn())

        log = self._capture_verbose(run)

        self.assertIn(",zen:matmul:", log, "bf16 linear did not use ZenDNN matmul")
        self.assertIn(
            ",zen:ip:", log, "fp32 mkldnn linear did not use ZenDNN inner product"
        )


if __name__ == "__main__":
    run_tests()
