# Owner(s): ["module: ci"]
"""Tests for the binary dependency pin checks.

TestPinPolicy covers the strict/semver policy in .ci/wheel/build_env_setup.py,
TestLinter the BINARY_DEPENDENCY_PINS lintrunner linter (pins against the builder
versions in the repo), and TestCudaBuildTimeCheck check_cuda_requirement_pins in
build_env_setup.py (pins against the headers in the builder image).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from types import ModuleType


REPO_ROOT = Path(__file__).parents[2]


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


build_env_setup = load_module(
    "build_env_setup", REPO_ROOT / ".ci/wheel/linux/build_env_setup.py"
)
linter = load_module(
    "binary_dependency_pins_linter",
    REPO_ROOT / "tools/linter/adapters/binary_dependency_pins_linter.py",
)
matrix = load_module(
    "generate_binary_build_matrix",
    REPO_ROOT / ".github/scripts/generate_binary_build_matrix.py",
)


def entries(arch: str, platform_system: str | None) -> list[str]:
    """runtime_dependency_group(arch) entries for platform_system (None: all)."""
    group = matrix.runtime_dependency_group(arch)
    if platform_system is None:
        return group
    return [e for e in group if f"'{platform_system}'" in e.partition(";")[2]]


def pin_in(arch: str, platform_system: str | None, package: str) -> str:
    """The first ==-pinned requirement of package, without its marker."""
    for entry in entries(arch, platform_system):
        requirement = entry.partition(";")[0].strip()
        if requirement.startswith(package) and "==" in requirement:
            return requirement
    raise AssertionError(f"no == pin for {package} in {arch} {platform_system}")


def group_with(arch: str, platform_system: str | None, old: str, new: str):  # type: ignore[no-untyped-def]
    """runtime_dependency_group with one requirement of arch replaced."""
    targets = entries(arch, platform_system)
    if not any(old in e for e in targets):
        raise AssertionError(f"{old!r} not in {arch} {platform_system} requirements")

    def group(a: str) -> list[str]:
        reqs = matrix.runtime_dependency_group(a)
        if a != arch:
            return reqs
        return [e.replace(old, new) if e in targets else e for e in reqs]

    return group


def bumped(pin: str) -> str:
    """Pin with its last numeric component incremented."""
    name, _, version = pin.partition("==")
    parts = version.split(".")
    i = max(i for i, p in enumerate(parts) if p.isdigit())
    parts[i] = str(int(parts[i]) + 1)
    return f"{name}=={'.'.join(parts)}"


def lowered(pin: str) -> str:
    """Pin with its last nonzero numeric component decremented."""
    name, _, version = pin.partition("==")
    parts = version.split(".")
    i = max(i for i, p in enumerate(parts) if p.isdigit() and int(p) > 0)
    parts[i] = str(int(parts[i]) - 1)
    return f"{name}=={'.'.join(parts)}"


class TestPinPolicy(unittest.TestCase):
    """build_env_setup.pin_mismatch: strict vs semver libraries."""

    def mismatch(self, requirement: str, builder: str, strict=None):
        (req,) = build_env_setup.parse_requirements([requirement], "Linux")
        return build_env_setup.pin_mismatch(
            req, build_env_setup.release_tuple(builder), strict
        )

    def test_strict(self) -> None:
        self.assertIsNone(self.mismatch("nvidia-nvshmem-cu13==3.8.0", "3.8.0"))
        self.assertIsNotNone(self.mismatch("nvidia-nvshmem-cu13==3.7.2", "3.8.0"))
        self.assertIsNotNone(self.mismatch("nvidia-nvshmem-cu13==3.9.0", "3.8.0"))
        self.assertIsNotNone(self.mismatch("nvidia-nvshmem-cu13>=3.8.0,<4", "3.8.0"))

    def test_semver_newer_runtime(self) -> None:
        # Compiled against cuDNN 9.28.1 headers, shipped with a newer 9.x wheel.
        self.assertIsNone(self.mismatch("nvidia-cudnn-cu13==9.28.1.4", "9.28.1"))
        self.assertIsNone(self.mismatch("nvidia-cudnn-cu13==9.29.0.40", "9.28.1"))
        self.assertIsNone(self.mismatch("nvidia-cudnn-cu13>=9.28.1,<10", "9.28.1"))

    def test_semver_older_exact_pin(self) -> None:
        # The cu134 cuSOLVER drift: the builder moved on, the exact pin did not.
        self.assertIsNotNone(self.mismatch("nvidia-cusolver==12.3.2.15", "12.3.5.3"))

    def test_semver_range(self) -> None:
        # A range may reach below the build version, e.g. the cu134 cuBLAS pin,
        # but must admit it and stay in its major series.
        self.assertIsNone(
            self.mismatch("nvidia-cublas>=13.7.0.27,<=13.8.1.7", "13.8.1.7")
        )
        self.assertIsNotNone(
            self.mismatch("nvidia-cublas>=13.7.0.27,<13.8.1.7", "13.8.1.7")
        )
        self.assertIsNotNone(
            self.mismatch("nvidia-cublas>=12.0,<=13.8.1.7", "13.8.1.7")
        )

    def test_semver_bounds(self) -> None:
        self.assertIsNotNone(self.mismatch("nvidia-cudnn-cu13==10.0.0.1", "9.28.1"))
        self.assertIsNotNone(self.mismatch("nvidia-cudnn-cu13>=9.28.1,<11", "9.28.1"))
        self.assertIsNotNone(self.mismatch("nvidia-cudnn-cu13>=9.28.1", "9.28.1"))

    def test_zero_major_series(self) -> None:
        # cuSPARSELt 0.8.1.1 ships as 0.8.1.post1; 0.x breaks at the minor version.
        self.assertIsNone(
            self.mismatch("nvidia-cusparselt-cu13==0.8.1.post1", "0.8.1.1")
        )
        self.assertIsNotNone(self.mismatch("nvidia-cusparselt-cu13==0.9.0", "0.8.1.1"))


class TestLinter(unittest.TestCase):
    """binary_dependency_pins_linter.check_all on the matrix with one pin changed."""

    def errors(self, group=None) -> list[str]:  # type: ignore[no-untyped-def]
        return linter.check_all(matrix, group or matrix.runtime_dependency_group)

    def assert_rejects(self, group, package: str) -> None:  # type: ignore[no-untyped-def]
        errors = self.errors(group)
        self.assertTrue(errors, f"no error for changed {package} pin")
        self.assertTrue(all(package in e for e in errors), errors)

    def test_repo_is_consistent(self) -> None:
        self.assertEqual(self.errors(), [])

    def test_cuda_linux(self) -> None:
        # Strict pins reject a newer runtime; semver pins only an older one.
        for arch in matrix.CUDA_ARCHES:
            for package, change in (
                ("cuda-toolkit", bumped),
                ("nvidia-cudnn", lowered),
                ("nvidia-cusparselt", lowered),
                ("nvidia-nvshmem", bumped),
                ("nvidia-nccl", lowered),
            ):
                with self.subTest(arch=arch, package=package):
                    pin = pin_in(arch, "Linux", package)
                    self.assert_rejects(
                        group_with(arch, "Linux", pin, change(pin)), package
                    )

    def test_cuda_windows(self) -> None:
        for arch in matrix.CUDA_WINDOWS_ARCHES:
            for package, change in (
                ("cuda-toolkit", bumped),
                ("nvidia-cudnn", lowered),
            ):
                with self.subTest(arch=arch, package=package):
                    pin = pin_in(arch, "Windows", package)
                    errors = self.errors(group_with(arch, "Windows", pin, change(pin)))
                    self.assertTrue(
                        errors and all("Windows" in e and package in e for e in errors),
                        errors,
                    )

    def test_semver_accepts_newer_runtime(self) -> None:
        arch = matrix.CUDA_ARCHES[0]
        pin = pin_in(arch, "Linux", "nvidia-cudnn")
        self.assertEqual(self.errors(group_with(arch, "Linux", pin, bumped(pin))), [])

    def test_nvshmem_210265(self) -> None:
        # The 2.16.0 cu135 wheels: built with NVSHMEM 3.8.0, pinned to 3.7.2.
        arch = matrix.CUDA_ARCHES[-1]
        pin = pin_in(arch, "Linux", "nvidia-nvshmem")
        self.assert_rejects(
            group_with(arch, "Linux", pin, "nvidia-nvshmem-cu13==3.7.2"),
            "nvidia-nvshmem",
        )

    def test_cublas_override(self) -> None:
        for arch in matrix.CUDA_ARCHES:
            if "nvidia-cublas" not in linter.linux_cuda_builder(arch):
                continue
            with self.subTest(arch=arch):
                cublas = next(
                    e.partition(";")[0].strip()
                    for e in entries(arch, "Linux")
                    if "nvidia-cublas" in e
                )
                self.assert_rejects(
                    group_with(arch, "Linux", cublas, "nvidia-cublas==1.0.0"),
                    "nvidia-cublas",
                )

    def test_xpu(self) -> None:
        pin = pin_in("xpu", None, "intel-sycl-rt")
        errors = self.errors(group_with("xpu", None, pin, "intel-sycl-rt==2025.9.0"))
        self.assertEqual(len(errors), 2, errors)  # Linux and Windows

    def test_rocm(self) -> None:
        arch = matrix.ROCM_ARCHES[-1]
        pin = pin_in(arch, None, "rocm")
        self.assert_rejects(
            group_with(arch, None, pin, "rocm[libraries,device-all]==9.9.*"), "ROCm"
        )


BUILDER_HEADERS = {
    "nvidia-cublas": (13, 8, 1, 7),
    "nvidia-cusolver": (12, 3, 5, 3),
    "nvidia-cudnn": (9, 29, 0),
    "nvidia-cusparselt": (0, 8, 1, 1),
    "nvidia-nccl": (2, 32, 3),
    "nvidia-nvshmem": (3, 8, 0),
}
VERSION_JSON = {
    # Format from the real cuda13.4 manylinux2_28-builder image.
    "cuda": {"version": "13.4.20261005"},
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


class TestCudaBuildTimeCheck(unittest.TestCase):
    """check_cuda_requirement_pins against a synthetic /usr/local/cuda."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cuda_home = Path(tmp.name)
        include = self.cuda_home / "include"
        (include / "non_abi").mkdir(parents=True)
        for package, version in BUILDER_HEADERS.items():
            header, macros = build_env_setup.CUDA_LIB_VERSION_MACROS[package]
            path = include / ("non_abi" if package == "nvidia-nvshmem" else "") / header
            path.write_text(
                "".join(f"#define {m} {v}\n" for m, v in zip(macros, version))
            )
        (self.cuda_home / "version.json").write_text(json.dumps(VERSION_JSON))

    def check(self, requirements: str) -> list[str]:
        return build_env_setup.check_cuda_requirement_pins(
            [r for r in requirements.split(" | ") if r], self.cuda_home
        )

    def test_matching_pins(self) -> None:
        self.assertEqual(self.check(MATCHING), [])

    def test_empty_requirements(self) -> None:
        self.assertEqual(self.check(""), [])

    def test_nvshmem_mismatch(self) -> None:
        errors = self.check(
            MATCHING.replace("nvshmem-cu13==3.8.0", "nvshmem-cu13==3.7.2")
        )
        self.assertEqual(
            errors,
            [
                "nvidia-nvshmem-cu13==3.7.2: must pin ==3.8.0 exactly (the builder has 3.8.0)"
            ],
        )

    def test_newer_strict_pin(self) -> None:
        errors = self.check(
            MATCHING.replace("nvshmem-cu13==3.8.0", "nvshmem-cu13==3.9.0")
        )
        self.assertEqual(len(errors), 1)

    def test_newer_semver_pin(self) -> None:
        # Built against cuDNN 9.29.0 headers; a newer 9.x runtime is compatible.
        self.assertEqual(
            self.check(
                MATCHING.replace("cudnn-cu13==9.29.0.40", "cudnn-cu13==9.30.0.1")
            ),
            [],
        )

    def test_older_cusolver_pin(self) -> None:
        errors = self.check(
            MATCHING.replace("cusolver==12.3.5.3", "cusolver==12.3.2.15")
        )
        self.assertEqual(
            errors,
            [
                "nvidia-cusolver==12.3.2.15: pins a runtime older than the build (the builder has 12.3.5.3)"
            ],
        )

    def test_range_excluding_builder(self) -> None:
        self.assertEqual(
            len(self.check(MATCHING.replace("<=13.8.1.7", "<13.8.1.7"))), 1
        )

    def test_toolkit_version_mismatch(self) -> None:
        self.assertEqual(len(self.check(MATCHING.replace("]==13.4.3", "]==13.2.2"))), 1)

    def test_toolkit_extra_replaced_by_builder(self) -> None:
        # The builder's cuBLAS (13.8.1.7) replaced the toolkit's (13.8.0.4).
        errors = self.check(
            MATCHING.replace("[nvrtc,cudart,cusparse]", "[nvrtc,cublas]")
        )
        self.assertEqual(len(errors), 1)
        self.assertIn("[cublas]", errors[0])

    def test_toolkit_extra_from_runfile(self) -> None:
        self.assertEqual(
            self.check(MATCHING.replace("[nvrtc,cudart,cusparse]", "[nvrtc,cusolver]")),
            [],
        )

    def test_appended_build_requirements(self) -> None:
        # binary_populate_env.sh appends triton with a local version at build time.
        triton = "triton==3.9.0+git0914dab3; platform_system == 'Linux' and python_version < '3.16'"
        self.assertEqual(self.check(f"{MATCHING} | {triton}"), [])

    def test_ignores_other_platforms(self) -> None:
        windows = "nvidia-nvshmem-cu13==3.7.2; platform_system == 'Windows' and platform_machine == 'AMD64'"
        self.assertEqual(self.check(f"{MATCHING} | {windows}"), [])


if __name__ == "__main__":
    unittest.main()
