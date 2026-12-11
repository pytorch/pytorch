# Owner(s): ["oncall: distributed"]

import os
import subprocess
import sys
import tempfile
import unittest

import torch


if not torch.distributed.is_available():
    print("torch.distributed is not available, skipping tests", file=sys.stderr)
    sys.exit(0)

from torch.distributed import _ibverbs as ibverbs
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


class TestIbVerbsLoader(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_is_available(self):
        self.assertTrue(issubclass(ibverbs.IbVerbsError, OSError))
        self.assertTrue(
            issubclass(ibverbs.IbVerbsError, torch.distributed.DistNetworkError)
        )
        self.assertEqual(ibverbs.IbVerbsError.__module__, "torch.distributed._ibverbs")
        for name in ibverbs.__all__:
            self.assertTrue(hasattr(ibverbs, name), f"missing export {name}")
        reason = ibverbs.unavailable_reason()
        if ibverbs.is_available():
            self.assertEqual(reason, "")
        else:
            self.assertNotEqual(reason, "")
            self.assertFalse(ibverbs.has_dmabuf())
            if hasattr(torch._C, "_ibverbs_init") and sys.platform == "linux":
                self.assertIn("libibverbs", reason)

    @unittest.skipIf(
        not hasattr(torch._C, "_ibverbs_init") or sys.platform != "linux",
        "needs the Linux ibverbs bindings",
    )
    def test_library_without_verbs_symbols(self):
        dummy_lib = getattr(torch._C, "__file__", None)
        if not dummy_lib or not os.path.exists(dummy_lib):
            self.skipTest("needs a shared library path for torch._C")
        code = (
            "import torch\n"
            "try:\n"
            "    with open('/proc/self/maps') as f:\n"
            "        if any('libibverbs.so.1' in line for line in f):\n"
            "            print('PRELOADED')\n"
            "            raise SystemExit(0)\n"
            "except OSError:\n"
            "    pass\n"
            "from torch.distributed import _ibverbs as ibverbs\n"
            "print(ibverbs.is_available(), ibverbs.has_dmabuf())\n"
            "print(ibverbs.unavailable_reason())\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            # torch._C has no verbs symbols, so it stands in for a wrong libibverbs.
            os.symlink(dummy_lib, os.path.join(tmp, "libibverbs.so.1"))
            old = os.environ.get("LD_LIBRARY_PATH")
            env = {**os.environ, "LD_LIBRARY_PATH": f"{tmp}:{old}" if old else tmp}
            cmd = [sys.executable, "-c", code]
            out = subprocess.check_output(cmd, env=env, text=True)
        lines = out.splitlines()
        if lines and lines[-1] == "PRELOADED":
            self.skipTest("libibverbs.so.1 is already loaded at import torch")
        flags, reason = lines[-2:]
        self.assertEqual(flags, "False False")
        self.assertIn("does not have these IBVERBS_1.1 symbols", reason)

    @unittest.skipIf(
        not hasattr(torch._C, "_ibverbs_init"), "needs the ibverbs bindings"
    )
    def test_build_without_bindings(self):
        code = (
            "import torch\n"
            "del torch._C._ibverbs_init\n"
            "from torch.distributed._ibverbs import *\n"
            "from torch.distributed import _ibverbs as ibverbs\n"
            "print(ibverbs.is_available(), ibverbs.has_dmabuf())\n"
            "print(issubclass(ibverbs.IbVerbsError, torch.distributed.DistNetworkError))\n"
            "print(ibverbs.unavailable_reason())\n"
        )
        out = subprocess.check_output([sys.executable, "-c", code], text=True)
        flags, subclass, reason = out.splitlines()[-3:]
        self.assertEqual((flags, subclass), ("False False", "True"))
        self.assertIn("without ibverbs bindings", reason)


if __name__ == "__main__":
    run_tests()
