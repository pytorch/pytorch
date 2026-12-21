# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "packaging",
# ]
# ///
"""Check binary wheel dependency pins against the builders that produce the wheels.

The wheel pins (runtime_dependency_group in generate_binary_build_matrix.py) and
the library versions the builders install are kept in separate files; when they
drift apart, a wheel installs a library it was not built against
(https://github.com/pytorch/pytorch/issues/210265). Linux pins are compared with
the Linux builder and Windows pins with the Windows builder, using the
per-library policy in .ci/wheel/linux/build_env_setup.py.

Libraries bundled in the CUDA runfile (cuSOLVER, and cuBLAS without an override)
have no version in the repo; build_env_setup.py checks those against the builder
image during the wheel build.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from enum import Enum
from pathlib import Path
from typing import NamedTuple, TYPE_CHECKING


REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / ".ci" / "wheel" / "linux"))
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from build_env_setup import find_requirement, pin_mismatch, release_tuple


if TYPE_CHECKING:
    from collections.abc import Callable


LINTER_CODE = "BINARY_DEPENDENCY_PINS"
MATRIX = ".github/scripts/generate_binary_build_matrix.py"
INSTALL_CUDA_SH = ".ci/docker/common/install_cuda.sh"
CUDA_INSTALL_BAT = ".ci/pytorch/windows/internal/cuda_install.bat"
XPU_LINUX = (".ci/docker/manywheel/Dockerfile_2_28", ".ci/docker/common/install_xpu.sh")
XPU_WINDOWS = (
    ".ci/pytorch/binary_windows_build.sh",
    ".ci/pytorch/windows/internal/xpu_install.bat",
)

# Wheels versioned with the oneAPI release (YYYY.N.P) that the XPU builders install.
XPU_ONEAPI_PACKAGES = (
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

# Run install_<XY> from install_cuda.sh with the installers replaced by stubs that
# print what they would install, so the versions come from the script's own logic.
_INSTALL_CUDA_STUBS = r"""
script=$1 fn=$2
set --
source "$script" >/dev/null 2>&1
set +ex
install_cuda() { echo "cuda-toolkit=$1"; }
install_cudnn() { echo "nvidia-cudnn=$2"; }
install_cublas() { echo "nvidia-cublas=$1"; }
install_nvshmem() { echo "nvidia-nvshmem=$2"; }
install_cupti_headers() { :; }
ldconfig() { :; }
bash() { if [[ $1 == install_cusparselt.sh ]]; then echo "nvidia-cusparselt=$2"; fi; }
"$fn"
"""


class LintSeverity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    ADVICE = "advice"
    DISABLED = "disabled"


class LintMessage(NamedTuple):
    path: str | None
    line: int | None
    char: int | None
    code: str
    severity: LintSeverity
    name: str
    original: str | None
    replacement: str | None
    description: str | None


def linux_cuda_builder(arch: str) -> dict[str, str]:
    """{package: version} that install_cuda.sh installs for CUDA arch."""
    fn = f"install_{arch.replace('.', '')}"
    out = subprocess.run(
        [
            "bash",
            "-c",
            _INSTALL_CUDA_STUBS,
            "stubs",
            str(REPO_ROOT / INSTALL_CUDA_SH),
            fn,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return dict(line.partition("=")[::2] for line in out.splitlines() if "=" in line)


def windows_cuda_builder(arch: str) -> dict[str, str]:
    """{package: version} that cuda_install.bat installs for CUDA arch."""
    lines = [
        line.strip() for line in (REPO_ROOT / CUDA_INSTALL_BAT).read_text().splitlines()
    ]
    label = f":cuda{arch.replace('.', '')}"
    if label not in lines:
        raise ValueError(f"{CUDA_INSTALL_BAT} has no {label} section")
    settings = {}
    for line in lines[lines.index(label) + 1 :]:
        if line.startswith("goto "):
            break
        if line.startswith("set "):
            key, _, value = line.removeprefix("set ").partition("=")
            settings[key] = value
    cudnn_folder = settings["CUDNN_FOLDER"].removeprefix("cudnn-windows-x86_64-")
    return {
        "cuda-toolkit": settings["CUDA_INSTALL_VERSION"],
        "nvidia-cudnn": cudnn_folder.partition("_")[0],
    }


def xpu_version(source: str) -> str:
    for line in (REPO_ROOT / source).read_text().splitlines():
        tokens = line.replace("=", " ").split()
        if tokens[:2] in (["ENV", "XPU_VERSION"], ["export", "XPU_VERSION"]):
            return tokens[2]
    raise ValueError(f"no XPU_VERSION in {source}")


def check_pins(
    label: str,
    requirements: list[str],
    platform_system: str,
    builder: dict[str, str],
    source: str,
    strict: set[str],
) -> list[str]:
    errors = []
    for package, version in builder.items():
        pin = find_requirement(requirements, package, platform_system)
        if pin is None:
            errors.append(
                f"{label}: no {platform_system} requirement for {package}, but {source} installs {version}"
            )
        elif error := pin_mismatch(
            pin, release_tuple(version), package in strict or None
        ):
            errors.append(f"{label}: {platform_system} {error}, installed by {source}")
    return errors


def check_all(matrix, group: Callable[[str], list[str]]) -> list[str]:  # type: ignore[no-untyped-def]
    """Every pin mismatch, with group(arch) giving the requirements of arch's wheels.

    group is matrix.runtime_dependency_group outside of tests.
    """
    from optional_submodules import read_nccl_pin

    errors = []
    for arch in matrix.CUDA_ARCHES:
        builder = linux_cuda_builder(arch)
        builder["nvidia-nccl"] = (
            read_nccl_pin(arch).strip().removeprefix("v").partition("-")[0]
        )
        linux = group(arch)
        if builder["cuda-toolkit"] != matrix.CUDA_ARCHES_FULL_VERSION[arch]:
            errors.append(
                f"CUDA {arch}: CUDA_ARCHES_FULL_VERSION is {matrix.CUDA_ARCHES_FULL_VERSION[arch]}, "
                f"but {INSTALL_CUDA_SH} installs {builder['cuda-toolkit']}"
            )
        toolkit = find_requirement(linux, "cuda-toolkit", "Linux")
        if (
            "nvidia-cublas" in builder
            and toolkit is not None
            and "cublas" in toolkit.requirement.extras
        ):
            errors.append(
                f"CUDA {arch}: {INSTALL_CUDA_SH} replaces the toolkit's cuBLAS, so drop [cublas] from {toolkit.text}"
            )
        errors += check_pins(
            f"CUDA {arch}", linux, "Linux", builder, INSTALL_CUDA_SH, {"cuda-toolkit"}
        )
    for arch in matrix.CUDA_WINDOWS_ARCHES:
        errors += check_pins(
            f"CUDA {arch}",
            group(arch),
            "Windows",
            windows_cuda_builder(arch),
            CUDA_INSTALL_BAT,
            {"cuda-toolkit"},
        )

    for platform_system, (source, installer) in (
        ("Linux", XPU_LINUX),
        ("Windows", XPU_WINDOWS),
    ):
        version = xpu_version(source)
        # An XPU_VERSION without its own installer branch silently installs the default bundle.
        branch = (
            f'"$XPU_VERSION" == "{version}"'
            if platform_system == "Linux"
            else f"[%XPU_VERSION%]==[{version}]"
        )
        if branch not in (REPO_ROOT / installer).read_text():
            errors.append(
                f"XPU: {installer} has no branch for XPU_VERSION {version} ({source})"
            )
        for package in XPU_ONEAPI_PACKAGES:
            pin = find_requirement(group("xpu"), package, platform_system)
            if pin is not None and (
                error := pin_mismatch(pin, release_tuple(version), strict=True)
            ):
                errors.append(
                    f"XPU: {platform_system} {error}, oneAPI installed by {source}"
                )

    # The ROCm builder image installs rocm==<GPU_ARCH_VERSION>.* (install_rocm.sh).
    for arch in matrix.ROCM_ARCHES:
        pin = find_requirement(group(arch), "rocm", "Linux")
        if pin is None or str(pin.requirement.specifier) != f"=={arch}.*":
            errors.append(
                f"ROCm {arch}: the wheel must require rocm=={arch}.* like its builder image"
            )
    # binary_populate_env.sh pins the preview wheel to rocm-preview.txt, the same
    # pin the preview builder image installs, so the matrix leaves it open.
    pin = find_requirement(group(matrix.ROCM_PREVIEW.arch), "rocm", "Linux")
    if pin is None or str(pin.requirement.specifier):
        errors.append(
            "ROCm preview: the matrix requirement must stay unpinned (binary_populate_env.sh pins it)"
        )
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "filenames", nargs="*", help="ignored; the whole matrix is checked"
    )
    parser.parse_args()

    def report(description: str, severity: LintSeverity = LintSeverity.ERROR) -> None:
        message = LintMessage(
            MATRIX,
            None,
            None,
            LINTER_CODE,
            severity,
            "dependency-pin-mismatch",
            None,
            None,
            description,
        )
        print(json.dumps(message._asdict()), flush=True)

    if shutil.which("bash") is None:
        report(
            "bash is not available, skipping the binary dependency pin check",
            LintSeverity.ADVICE,
        )
        return
    try:
        import generate_binary_build_matrix as matrix
    except RuntimeError as e:  # the matrix's own import-time validators
        report(str(e))
        return
    for error in check_all(matrix, matrix.runtime_dependency_group):
        report(error)


if __name__ == "__main__":
    main()
