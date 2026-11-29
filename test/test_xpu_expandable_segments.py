# Owner(s): ["module: intel"]
import pathlib
import sys

import torch


# test_xpu.py has the class of its tests of the device only where there is one.
if not torch.xpu.is_available():
    print("XPU not available, skipping tests", file=sys.stderr)
    sys.exit(0)

from test_xpu import TestXpu, TestXpuOpsXPU  # noqa: F401

from torch.testing._internal.common_utils import IS_WINDOWS, run_tests


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools.stats.import_test_stats import get_disabled_tests


sys.path.remove(str(REPO_ROOT))

if __name__ == "__main__":
    if torch.xpu.is_available() and not IS_WINDOWS:
        get_disabled_tests(".")

        torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
        TestXpu.expandable_segments = True

        run_tests()
