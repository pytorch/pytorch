# Owner(s): ["module: inductor"]

import torch
import torch.nn.functional as F
from torch._inductor import decomposition
from torch.testing._internal.common_utils import TestCase, run_tests


class TestAdaptiveMaxPool2dDivisibleFallback(TestCase):
    def test_divisible_case_without_decomposition(self):
        # Regression: the adaptive_max_pool2d lowering raised a bare ValueError
        # when the input dims divide evenly by the output dims and the
        # decomposition (adaptive_max_pool2d -> max_pool2d) did not fire (e.g.
        # triton_experimental on Ascend NPU). Simulate that by removing the
        # decomposition and compiling a divisible case: it must route to the
        # eager fallback and match eager, not crash.
        dec = decomposition.decompositions
        saved = {}
        for key in (
            torch.ops.aten.adaptive_max_pool2d,
            torch.ops.aten.adaptive_max_pool2d.default,
        ):
            if key in dec:
                saved[key] = dec.pop(key)
        try:
            x = torch.randn(1, 1, 8, 8)

            def fn():
                return F.adaptive_max_pool2d(x, 4)

            eager = fn()
            compiled = torch.compile(fn, fullgraph=True)()
            self.assertEqual(compiled, eager)
        finally:
            dec.update(saved)


if __name__ == "__main__":
    run_tests()
