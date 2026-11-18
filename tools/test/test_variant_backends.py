"""Tests for cmake/VariantBackends.cmake: the backends a build ends up with
must be those of its PYTORCH_VARIANT."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
MODULE = REPO / "cmake" / "VariantBackends.cmake"
SCRIPT = f"include({MODULE.as_posix()})\npytorch_check_variant_backends()\n"


@unittest.skipUnless(shutil.which("cmake"), "cmake not found")
class TestVariantBackends(unittest.TestCase):
    def check(
        self, variant: str | None, **backends: str
    ) -> subprocess.CompletedProcess[str]:
        use = {"CUDA": "OFF", "ROCM": "OFF", "XPU": "OFF", **backends}
        defines = [f"-DUSE_{k}={v}" for k, v in use.items()]
        if variant is not None:
            defines.append(f"-DPYTORCH_VARIANT={variant}")
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "check.cmake"
            script.write_text(SCRIPT)
            cmd = ["cmake", *defines, "-P", str(script)]
            return subprocess.run(cmd, capture_output=True, text=True)

    def test_matching_backends_pass(self) -> None:
        cases = {
            "cpu": {},
            "cu132": {"CUDA": "ON"},
            "rocm10.2": {"ROCM": "ON"},
            "rocmpreview": {"ROCM": "ON"},
            "xpu": {"XPU": "ON"},
        }
        for variant, backends in cases.items():
            with self.subTest(variant=variant):
                self.assertEqual(self.check(variant, **backends).returncode, 0)

    def test_family_backend_off_fails(self) -> None:
        for variant, backend in (
            ("cu132", "CUDA"),
            ("rocm10.2", "ROCM"),
            ("xpu", "XPU"),
        ):
            with self.subTest(variant=variant):
                result = self.check(variant)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"USE_{backend} is off", result.stderr)

    def test_other_backend_on_fails(self) -> None:
        for variant, backends in (
            ("cpu", {"CUDA": "ON"}),
            ("cu132", {"CUDA": "ON", "XPU": "ON"}),
            ("rocm10.2", {"ROCM": "ON", "CUDA": "ON"}),
        ):
            with self.subTest(variant=variant):
                result = self.check(variant, **backends)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("is on", result.stderr)

    def test_no_variant_checks_nothing(self) -> None:
        self.assertEqual(self.check(None, CUDA="ON", XPU="ON").returncode, 0)


if __name__ == "__main__":
    unittest.main()
