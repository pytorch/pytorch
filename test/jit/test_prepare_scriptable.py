# Owner(s): ["oncall: jit"]

import torch
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


class TestPrepareScriptable(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_call_prepare_scriptable_func_direct_child(self):
        class Child(torch.nn.Module):
            def __init__(self, prepared: bool = False):
                super().__init__()
                self.prepared = prepared

            def __prepare_scriptable__(self):
                return Child(prepared=True)

        class Parent(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # Hold the child directly (outside _modules); nn.Module.__setattr__
                # would register it, which call_prepare_scriptable_func already
                # handles via the _modules path.
                object.__setattr__(self, "child", Child())
                # Keep "child" from being the last __dict__ key.
                self.tail = 0

        out = torch.jit._script.call_prepare_scriptable_func(Parent())
        self.assertTrue(out.__dict__["child"].prepared)


if __name__ == "__main__":
    run_tests()
