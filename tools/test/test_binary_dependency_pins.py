# Owner(s): ["module: ci"]
"""Check binary wheel dependency pins against the builders that produce the wheels.

The pins in PYTORCH_EXTRA_INSTALL_REQUIREMENTS (generate_binary_build_matrix.py)
and the library versions the builders install are kept in separate files. When
they drift apart, a wheel installs a library it was not built against, e.g.
https://github.com/pytorch/pytorch/issues/210265. Linux pins are compared only
with the Linux builder and Windows pins only with the Windows builder.

These checks read the builder versions written in the repo. Libraries bundled in
the CUDA runfile (cuSOLVER, and cuBLAS without an override) are only visible in
the built image; check_cuda_requirement_pins in build_env_setup.py checks those
at wheel build time.
"""

import importlib.util
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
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
matrix = load_module(
    "generate_binary_build_matrix",
    REPO_ROOT / ".github/scripts/generate_binary_build_matrix.py",
)
optional_submodules = load_module(
    "optional_submodules", REPO_ROOT / "tools/optional_submodules.py"
)
parse_requirements = build_env_setup.parse_requirements
release_tuple = build_env_setup.release_tuple


def read(path: str) -> str:
    return (REPO_ROOT / path).read_text()


def search(pattern: str, text: str, what: str) -> str:
    match = re.search(pattern, text, re.MULTILINE | re.DOTALL)
    if match is None:
        raise AssertionError(f"cannot find {what}")
    return match.group(1)


def mismatches(
    requirements: str, platform_system: str, builder: dict[str, str]
) -> list[str]:
    """Return the requirements that do not admit the builder's version."""
    reqs = {r.name: r for r in parse_requirements(requirements, platform_system)}
    errors = []
    for name, version in builder.items():
        req = reqs.get(name)
        if req is None:
            errors.append(f"{platform_system}: no requirement for {name} {version}")
        elif not req.admits(release_tuple(version)):
            errors.append(
                f"{platform_system}: {req.text}, but the builder has {version}"
            )
    return errors


# Wheels versioned with the oneAPI release (YYYY.N.P) that the XPU builder installs.
ONEAPI_PACKAGES = (
    "intel-cmplr-lib-rt",
    "intel-cmplr-lib-ur",
    "intel-cmplr-lic-rt",
    "intel-sycl-rt",
    "onemkl-license",
    "onemkl-sycl-blas",
    "onemkl-sycl-dft",
    "onemkl-sycl-lapack",
    "onemkl-sycl-rng",
    "onemkl-sycl-sparse",
    "dpcpp-cpp-rt",
    "intel-opencl-rt",
    "mkl",
    "intel-openmp",
)


class TestCudaPins(unittest.TestCase):
    def test_linux(self) -> None:
        install_cuda = read(".ci/docker/common/install_cuda.sh")
        nvshmem = search(r"^NVSHMEM_VERSION=(\S+)", install_cuda, "NVSHMEM_VERSION")
        errors = []
        for arch in matrix.CUDA_ARCHES:
            fn = f"install_{arch.replace('.', '')}"
            body = search(rf"^function {fn} \{{\n(.*?)^\}}", install_cuda, fn)
            nccl = optional_submodules.read_nccl_pin(arch).strip()
            builder = {
                "cuda-toolkit": search(
                    r"^\s*install_cuda (\S+)", body, f"{fn} toolkit"
                ),
                "nvidia-cudnn": search(r"^\s*CUDNN_VERSION=(\S+)", body, f"{fn} cuDNN"),
                "nvidia-cusparselt": search(
                    r"^\s*CUSPARSELT_VERSION=(\S+)", body, f"{fn} cuSPARSELt"
                ),
                "nvidia-nccl": search(r"^v([\d.]+)-", nccl, "NCCL release tag"),
                "nvidia-nvshmem": nvshmem,
            }
            requirements = matrix.PYTORCH_EXTRA_INSTALL_REQUIREMENTS[arch]["linux"]
            cublas = re.search(r"^\s*CUBLAS_VERSION=(\S+)", body, re.MULTILINE)
            if cublas:
                # The override replaces the toolkit's cuBLAS, so it needs its own pin.
                builder["nvidia-cublas"] = cublas.group(1)
                toolkit = next(
                    r
                    for r in parse_requirements(requirements, "Linux")
                    if r.name == "cuda-toolkit"
                )
                if "cublas" in toolkit.extras:
                    errors.append(
                        f"CUDA {arch}: {fn} replaces cuBLAS, drop [cublas] from {toolkit.text}"
                    )
            if matrix.CUDA_ARCHES_FULL_VERSION[arch] != builder["cuda-toolkit"]:
                errors.append(
                    f"CUDA {arch}: CUDA_ARCHES_FULL_VERSION is {matrix.CUDA_ARCHES_FULL_VERSION[arch]}, "
                    f"{fn} installs {builder['cuda-toolkit']}"
                )
            errors += [
                f"CUDA {arch} {e}" for e in mismatches(requirements, "Linux", builder)
            ]
        self.assertEqual(errors, [])

    def test_windows(self) -> None:
        cuda_install = read(".ci/pytorch/windows/internal/cuda_install.bat")
        errors = []
        for arch in matrix.CUDA_WINDOWS_ARCHES:
            label = f":cuda{arch.replace('.', '')}"
            body = search(rf"^{label}\n(.*?)^goto ", cuda_install, label)
            builder = {
                "cuda-toolkit": search(
                    r"CUDA_INSTALL_VERSION=(\S+)", body, f"{label} toolkit"
                ),
                "nvidia-cudnn": search(
                    r"CUDNN_FOLDER=cudnn-windows-x86_64-([\d.]+)_",
                    body,
                    f"{label} cuDNN",
                ),
            }
            requirements = matrix.PYTORCH_EXTRA_INSTALL_REQUIREMENTS[arch]["windows"]
            errors += [
                f"CUDA {arch} {e}" for e in mismatches(requirements, "Windows", builder)
            ]
        self.assertEqual(errors, [])


class TestXpuPins(unittest.TestCase):
    def check(
        self, platform_system: str, xpu_version: str, installer: str, branch: str
    ) -> None:
        # An XPU_VERSION without its own installer branch silently installs the default bundle.
        if branch not in read(installer):
            self.fail(f"{installer} has no branch for XPU_VERSION {xpu_version}")
        requirements = parse_requirements(
            matrix.PYTORCH_EXTRA_INSTALL_REQUIREMENTS["xpu"], platform_system
        )
        errors = [
            f"{platform_system}: {r.text}, but the builder installs oneAPI {xpu_version}"
            for r in requirements
            if r.name in ONEAPI_PACKAGES and not r.admits(release_tuple(xpu_version))
        ]
        self.assertEqual(errors, [])

    def test_linux(self) -> None:
        version = search(
            r"^ENV XPU_VERSION (\S+)",
            read(".ci/docker/manywheel/Dockerfile_2_28"),
            "XPU_VERSION",
        )
        self.check(
            "Linux",
            version,
            ".ci/docker/common/install_xpu.sh",
            f'"$XPU_VERSION" == "{version}"',
        )

    def test_windows(self) -> None:
        version = search(
            r"^\s*export XPU_VERSION=(\S+)",
            read(".ci/pytorch/binary_windows_build.sh"),
            "XPU_VERSION",
        )
        self.check(
            "Windows",
            version,
            ".ci/pytorch/windows/internal/xpu_install.bat",
            f"[%XPU_VERSION%]==[{version}]",
        )


class TestRocmPins(unittest.TestCase):
    def test_linux(self) -> None:
        # The ROCm builder image installs rocm==<GPU_ARCH_VERSION>.* (install_rocm.sh),
        # so each wheel must require the same major.minor.
        for arch in matrix.ROCM_ARCHES:
            (rocm,) = [
                r
                for r in parse_requirements(
                    matrix.PYTORCH_EXTRA_INSTALL_REQUIREMENTS[arch], "Linux"
                )
                if r.name == "rocm"
            ]
            self.assertEqual(rocm.specifiers, (("==", f"{arch}.*"),), rocm.text)
        # binary_populate_env.sh pins the preview wheel to rocm-preview.txt, the
        # same pin the preview builder image installs, so the matrix leaves it open.
        (preview,) = [
            r
            for r in parse_requirements(
                matrix.PYTORCH_EXTRA_INSTALL_REQUIREMENTS[matrix.ROCM_PREVIEW.arch],
                "Linux",
            )
            if r.name == "rocm"
        ]
        self.assertEqual(preview.specifiers, (), preview.text)


BUILDER_HEADERS = {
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
        return build_env_setup.check_cuda_requirement_pins(requirements, self.cuda_home)

    def test_matching_pins(self) -> None:
        self.assertEqual(self.check(MATCHING), [])

    def test_empty_requirements(self) -> None:
        self.assertEqual(self.check(""), [])

    def test_nvshmem_mismatch(self) -> None:
        errors = self.check(
            MATCHING.replace("nvshmem-cu13==3.8.0", "nvshmem-cu13==3.7.2")
        )
        self.assertEqual(errors, ["nvidia-nvshmem-cu13==3.7.2: the builder has 3.8.0"])

    def test_older_cusolver_pin(self) -> None:
        errors = self.check(
            MATCHING.replace("cusolver==12.3.5.3", "cusolver==12.3.2.15")
        )
        self.assertEqual(
            errors, ["nvidia-cusolver==12.3.2.15: the builder has 12.3.5.3"]
        )

    def test_range_excluding_builder(self) -> None:
        self.assertEqual(
            len(self.check(MATCHING.replace("<=13.8.1.7", "<13.8.1.7"))), 1
        )

    def test_toolkit_version_mismatch(self) -> None:
        self.assertEqual(len(self.check(MATCHING.replace("]==13.4.3", "]==13.4.1"))), 1)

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

    def test_ignores_other_platforms(self) -> None:
        windows = "nvidia-nvshmem-cu13==3.7.2; platform_system == 'Windows' and platform_machine == 'AMD64'"
        self.assertEqual(self.check(f"{MATCHING} | {windows}"), [])


if __name__ == "__main__":
    unittest.main()
