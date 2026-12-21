# Owner(s): ["module: ci"]

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).parents[2]
spec = importlib.util.spec_from_file_location(
    "build_env_setup", REPO_ROOT / ".ci/wheel/linux/build_env_setup.py"
)
if spec is None or spec.loader is None:
    raise ImportError("cannot load build_env_setup.py")
build_env_setup = importlib.util.module_from_spec(spec)
sys.modules["build_env_setup"] = build_env_setup
spec.loader.exec_module(build_env_setup)

BUILDER = {
    "nvidia-cublas": (13, 8, 1, 7),
    "nvidia-cusolver": (12, 3, 5, 3),
    "nvidia-cudnn": (9, 29, 0),
    "nvidia-cusparselt": (0, 8, 1, 1),
    "nvidia-nccl": (2, 32, 3),
    "nvidia-nvshmem": (3, 8, 0),
}
VERSION_JSON = {
    "cuda": {"version": "13.4.3"},
    "libcublas": {"version": "13.8.0.4"},
    "libcusolver": {"version": "12.3.5.3"},
}
LINUX = "; platform_system == 'Linux'"
MATCHING = " | ".join(
    req + LINUX
    for req in (
        "cuda-toolkit[nvrtc,cudart,cusparse]==13.4.3",
        "nvidia-cublas>=13.7.0.27,<=13.8.1.7",
        "nvidia-cusolver==12.3.5.3",
        "nvidia-cudnn-cu13==9.29.0.40",
        "nvidia-cusparselt-cu13==0.8.1.post1",
        "nvidia-nccl-cu13==2.32.3",
        "nvidia-nvshmem-cu13==3.8.0",
        "cuda-bindings>=13.0.3,<14",
    )
)


class TestCudaRequirementPins(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cuda_home = Path(tmp.name)
        include = self.cuda_home / "include"
        (include / "non_abi").mkdir(parents=True)
        for package, version in BUILDER.items():
            header, macros = build_env_setup.CUDA_LIB_VERSION_MACROS[package]
            path = include / ("non_abi" if package == "nvidia-nvshmem" else "") / header
            path.write_text(
                "".join(f"#define {m} {v}\n" for m, v in zip(macros, version))
            )
        (self.cuda_home / "version.json").write_text(json.dumps(VERSION_JSON))

    def check(self, requirements: str) -> list[str]:
        return build_env_setup.check_cuda_requirement_pins(requirements, self.cuda_home)

    def test_matching_pins(self) -> None:
        self.assertEqual(self.check(MATCHING), [])

    def test_empty_requirements(self) -> None:
        self.assertEqual(self.check(""), [])

    def test_nvshmem_mismatch(self) -> None:
        requirements = MATCHING.replace("nvshmem-cu13==3.8.0", "nvshmem-cu13==3.7.2")
        errors = self.check(requirements)
        self.assertEqual(len(errors), 1)
        self.assertIn("nvidia-nvshmem-cu13==3.7.2", errors[0])
        self.assertIn("3.8.0", errors[0])

    def test_older_cusolver_pin(self) -> None:
        requirements = MATCHING.replace("cusolver==12.3.5.3", "cusolver==12.3.2.15")
        self.assertEqual(len(self.check(requirements)), 1)

    def test_range_excluding_builder(self) -> None:
        requirements = MATCHING.replace("<=13.8.1.7", "<13.8.1.7")
        self.assertEqual(len(self.check(requirements)), 1)

    def test_toolkit_version_mismatch(self) -> None:
        requirements = MATCHING.replace("]==13.4.3", "]==13.4.1")
        self.assertEqual(len(self.check(requirements)), 1)

    def test_toolkit_extra_replaced_by_builder(self) -> None:
        # The builder's cuBLAS (13.8.1.7) replaced the toolkit's (13.8.0.4).
        requirements = MATCHING.replace("[nvrtc,cudart,cusparse]", "[nvrtc,cublas]")
        errors = self.check(requirements)
        self.assertEqual(len(errors), 1)
        self.assertIn("[cublas]", errors[0])

    def test_toolkit_extra_from_runfile(self) -> None:
        requirements = MATCHING.replace("[nvrtc,cudart,cusparse]", "[nvrtc,cusolver]")
        self.assertEqual(self.check(requirements), [])

    def test_ignores_other_platforms(self) -> None:
        requirements = (
            MATCHING
            + " | nvidia-nvshmem-cu13==3.7.2; platform_system == 'Windows' and platform_machine == 'AMD64'"
        )
        self.assertEqual(self.check(requirements), [])


if __name__ == "__main__":
    unittest.main()
