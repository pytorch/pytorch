# Owner(s): ["module: inductor"]
import os
import sys
import tempfile
import unittest

import torch
from torch._inductor.test_case import run_tests, TestCase
from torch.testing._internal.common_utils import (
    HardwareClassification,
    IS_CI,
    IS_WINDOWS,
)


if IS_WINDOWS and IS_CI:
    sys.stderr.write(
        "Windows CI does not have necessary dependencies for test_torchinductor yet\n"
    )
    if __name__ == "__main__":
        sys.exit(0)
    raise unittest.SkipTest("requires sympy/functorch/filelock")


class Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(6, 8))
        self.b = torch.nn.Parameter(torch.randn(6))

    def forward(self, x):
        # With runtime constant folding, w.t() is a folded constant.
        return x @ self.w.t() * 2 + self.b


class ConstantBufferCyclesTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_update_fold_swap_free_cycles(self) -> None:
        x = torch.randn(4, 8)
        ep = torch.export.export(Model(), (x,))
        with tempfile.TemporaryDirectory() as tmp:
            so_path = torch._inductor.aot_compile(
                ep.module(),
                (x,),
                options={
                    "aot_inductor.use_runtime_constant_folding": True,
                    "aot_inductor.output_path": os.path.join(tmp, "model.so"),
                    "aot_inductor.package": False,
                },
            )
            runner = torch._C._aoti.AOTIModelContainerRunnerCpu(so_path, 1)
            names = runner.get_constant_names_to_original_fqns()
            self.assertTrue(
                [n for n in names if n.startswith("_FOLDED_CONST_")],
                msg="Expected runtime-folded constants in generated model",
            )
            # run() folds the initial buffer, so the first free releases its
            # folded constants.
            runner.run([x])
            # From the second cycle on, each update writes into a buffer that
            # was freed.
            for _ in range(3):
                weights = {"w": torch.randn(6, 8), "b": torch.randn(6)}
                update = {n: weights[fqn] for n, fqn in names.items() if fqn in weights}
                runner.update_constant_buffer(update, True, False)
                runner.run_const_fold(True)
                runner.swap_constant_buffer()
                expected = x @ weights["w"].t() * 2 + weights["b"]
                self.assertEqual(runner.run([x])[0], expected)
                runner.free_inactive_constant_buffer()


if __name__ == "__main__":
    run_tests()
