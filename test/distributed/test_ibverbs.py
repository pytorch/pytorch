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
        not hasattr(torch._C, "_ibverbs_init"), "needs the ibverbs bindings"
    )
    def test_library_without_verbs_symbols(self):
        try:
            with open("/proc/self/maps") as f:
                paths = {line.split()[-1] for line in f}
        except OSError:
            paths = set()
        libc = [p for p in paths if p.endswith("/libc.so.6")]
        if not libc:
            self.skipTest("needs /proc/self/maps and glibc")
        code = (
            "from torch.distributed import _ibverbs as ibverbs\n"
            "print(ibverbs.is_available(), ibverbs.has_dmabuf())\n"
            "print(ibverbs.unavailable_reason())\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            # libc has no verbs symbols, so it stands in for a wrong libibverbs.
            os.symlink(libc[0], os.path.join(tmp, "libibverbs.so.1"))
            old = os.environ.get("LD_LIBRARY_PATH")
            env = {**os.environ, "LD_LIBRARY_PATH": f"{tmp}:{old}" if old else tmp}
            cmd = [sys.executable, "-c", code]
            out = subprocess.check_output(cmd, env=env, text=True)
        flags, reason = out.splitlines()[-2:]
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
