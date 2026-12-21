#!/usr/bin/env python3
"""GPU/toolchain environment setup (runs once before any wheel is built).

The manywheel builder image (.ci/docker/manywheel/Dockerfile_2_28) is
expected to ship the heavy build dependencies (CUDA, cuDNN, NCCL,
cuSPARSELt, MKL, plus the standard OS package set). This script:

  * Installs the two packages historically added at wheel-build time
    (zip, openssl) to match the legacy build_common.sh contract.
  * Falls back to running install_cuda.sh / install_mkl.sh if CUDA or
    MKL is missing, so the script remains usable on a lean manylinux base.
  * Wires the symlinks/env to target the requested CUDA version.

Build-flag exports (USE_CUDA, USE_MAGMA, ...) are written to the file
given by --env-out; the caller (build.sh) sources it so the values reach
the wheel build subprocess. Without that handoff exports made here die
with this process.

Environment variables expected:
    GPU_ARCH_TYPE    - cpu, cuda, rocm, xpu
    DESIRED_CUDA     - cpu, cu126, cu128, rocm7.1, xpu, etc.
    GPU_ARCH_VERSION - 12.6, 12.8, 7.1, etc.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple, TYPE_CHECKING


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # .ci/wheel
from _common import write_env_exports


if TYPE_CHECKING:
    from collections.abc import Iterable


try:
    from packaging.requirements import Requirement
    from packaging.version import Version
except ImportError:
    # generate_binary_build_matrix.py users and the lint job may run on a bare
    # interpreter; every one of them has pip.
    from pip._vendor.packaging.requirements import Requirement  # type: ignore[no-redef]
    from pip._vendor.packaging.version import Version  # type: ignore[no-redef]


# CUDA build flags that don't depend on CUDA version or host arch.
# Values mirror the original build_cuda.sh; static linking is OFF (the
# nvidia/* pypi packages provide the shared libs, and static linking causes
# unresolved __cudaRegisterLinkedBinary_* RDC stubs when test executables
# link against libtorch_cuda.so).
CUDA_BUILD_ENV_STATIC: dict[str, str] = {
    # USE_CUDA=1 is also what repair_wheel.py reads to decide CUDA RPATHs
    # and to bundle NVPL on aarch64 -- keep it explicit even though CMake
    # would auto-detect.
    "USE_CUDA": "1",
    "NCCL_ROOT": "/usr/local/cuda",
    "CUDNN_ROOT": "/usr/local/cuda",
    "INSTALL_TEST": "0",
    "USE_STATIC_CUDNN": "0",
    "USE_STATIC_NCCL": "0",
    "ATEN_STATIC_CUDA": "0",
    "USE_CUDA_STATIC_LINK": "0",
    "USE_CUPTI_SO": "1",
    "USE_SYSTEM_NCCL": "1",
    "NCCL_INCLUDE_DIR": "/usr/local/cuda/include/",
    "NCCL_LIB_DIR": "/usr/local/cuda/lib64/",
}

# Defaulted-to-1 like the original `${VAR:-1}` -- callers can override.
CUDA_BUILD_ENV_DEFAULTS: dict[str, str] = {
    "USE_CUSPARSELT": "1",
    "USE_CUFILE": "1",
}


# Compute capabilities each (cuda_version, host arch) wheel is built for, as
# the same {cc_int} representation used by torch/cuda/__init__.py:
# `50 == 5.0`, `120 == 12.0`. Kept in sync with PYTORCH_RELEASES_CODE_CC by
# validate_runtime_release_table_consistency() in
# .github/scripts/generate_binary_build_matrix.py.
TORCH_CUDA_ARCH_LIST_TABLE: dict[str, dict[str, set[int]]] = {
    "12.6": {
        "x86_64": {50, 60, 70, 75, 80, 86, 90},
        "aarch64": {80, 90},
    },
    "13.0": {
        "x86_64": {75, 80, 86, 90, 100, 120},
        "aarch64": {80, 90, 100, 110, 120},
    },
    "13.2": {
        "x86_64": {75, 80, 86, 90, 100, 120},
        "aarch64": {80, 90, 100, 110, 120},
    },
    "13.4": {
        "x86_64": {75, 80, 86, 90, 100, 120},
        "aarch64": {80, 90, 100, 110, 120},
    },
    "13.5": {
        "x86_64": {75, 80, 86, 90, 100, 120},
        "aarch64": {80, 90, 100, 110, 120},
    },
}

# Architectures we additionally emit PTX for on nightly/dev builds
# (forward-compat for newer GPUs). Release/RC wheels ship SASS-only to keep
# libtorch_cuda.so size down; see _ptx_arches().
_PTX_ARCHES: set[int] = {120}


def _is_release_build() -> bool:
    """True for release / RC binary builds (vs nightly / dev builds).

    Binary builds off a git tag (releases and RCs, e.g. v2.13.0 / v2.13.0-rc1)
    get a ``PYTORCH_BUILD_VERSION`` with no ``.dev<date>`` suffix, while
    nightlies do -- see .ci/pytorch/binary_populate_env.sh, which relies on the
    same ``dev`` check for Triton pinning. A missing/empty version (local or
    non-binary builds) is treated as non-release, so PTX is kept.
    """
    version = os.environ.get("PYTORCH_BUILD_VERSION", "")
    return bool(version) and "dev" not in version


def _ptx_arches() -> set[int]:
    """PTX arches for this build: empty on release/RC, forward-compat set otherwise."""
    return set() if _is_release_build() else _PTX_ARCHES


def torch_cuda_arch_list(cuda_version: str, arch: str) -> str:
    """Format TORCH_CUDA_ARCH_LIST for the wheel build (";"-separated).

    Returns e.g. "8.0;9.0;10.0;11.0;12.0+PTX" for cuda 13.x aarch64 on
    nightly builds; release/RC builds omit the +PTX suffix (see _ptx_arches()).

    CUDA 13.x dropped sm_50/60/70, so we must NOT leave this empty --
    CMake's defaults still include compute_50 which nvcc 13 rejects with
    "Unsupported gpu architecture 'compute_50'".
    """
    if cuda_version not in TORCH_CUDA_ARCH_LIST_TABLE:
        raise SystemExit(f"unknown cuda version {cuda_version}")
    archs = TORCH_CUDA_ARCH_LIST_TABLE[cuda_version].get(arch)
    if not archs:
        raise SystemExit(f"no TORCH_CUDA_ARCH_LIST for cuda {cuda_version} on {arch}")
    ptx_arches = _ptx_arches()
    return ";".join(
        f"{cc // 10}.{cc % 10}" + ("+PTX" if cc in ptx_arches else "")
        for cc in sorted(archs)
    )


def cuda_build_env(cuda_version: str, arch: str) -> dict[str, str]:
    nvcc_flags = "-Xfatbin -compress-all --threads 2"
    if cuda_version.startswith("13."):
        nvcc_flags += " -compress-mode=size"
    env = {
        # Defaulted vars first so STATIC values still take precedence,
        # but caller-provided values for the defaults still win below.
        **{k: v for k, v in CUDA_BUILD_ENV_DEFAULTS.items() if not os.environ.get(k)},
        **CUDA_BUILD_ENV_STATIC,
        "TORCH_NVCC_FLAGS": nvcc_flags,
        "TORCH_CUDA_ARCH_LIST": torch_cuda_arch_list(cuda_version, arch),
    }
    # cuSOLVER and custom kernels have replaced MAGMA in every CUDA linalg op
    env["USE_MAGMA"] = "0"
    return env


CPU_BUILD_ENV: dict[str, str] = {
    "USE_CUDA": "0",
}

# XPU builds source the oneAPI environment and enable SYCL/MKL/XCCL.
XPU_BUILD_ENV: dict[str, str] = {
    "USE_CUDA": "0",
    "USE_STATIC_MKL": "1",
    "USE_ONEMKL": "1",
    "USE_XCCL": "1",
    "USE_MPI": "0",
    "INSTALL_TEST": "0",
}

# ROCm builds use static linking and skip debug info; mirror the original
# build_rocm.sh. ROCM_HOME is also read by repair_wheel.py to configure RPATHs.
ROCM_BUILD_ENV_STATIC: dict[str, str] = {
    "BUILD_DEBUG_INFO": "0",
    "USE_STATIC_CUDNN": "1",
    "USE_STATIC_NCCL": "1",
    "ATEN_STATIC_CUDA": "1",
    "USE_CUDA_STATIC_LINK": "1",
    "INSTALL_TEST": "0",
    "FORCE_RPATH": "--force-rpath",
}


def discover_rocm_home() -> str:
    """Locate the ROCm install root.

    Supports both the OS/tarball layout (/opt/rocm) and the TheRock multi-arch
    wheel layout, where ROCm is pip-installed under <site-packages>/_rocm_sdk_core
    and its real path is recorded in /etc/rocm_env.sh by install_rocm_wheel.sh.
    ROCM_HOME is read by repair_wheel.py to configure ROCm library RPATHs.
    """
    for key in ("ROCM_HOME", "ROCM_PATH"):
        val = os.environ.get(key)
        if val:
            return val
    env_file = Path("/etc/rocm_env.sh")
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            for key in ("ROCM_PATH", "ROCM_HOME"):
                prefix = f"export {key}="
                if line.startswith(prefix):
                    return line[len(prefix) :].strip().strip('"').strip("'")
    try:
        out = subprocess.run(
            ["rocm-sdk", "path", "--root"],
            capture_output=True,
            text=True,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except FileNotFoundError:
        pass
    return "/opt/rocm"


PLATFORM_TAGS: dict[str, str] = {
    "x86_64": "manylinux_2_28_x86_64",
    "aarch64": "manylinux_2_28_aarch64",
    "riscv64": "manylinux_2_39_riscv64",
}


def repo_root() -> Path:
    return Path(
        os.environ.get(
            "GITHUB_WORKSPACE",
            Path(__file__).resolve().parents[3],
        )
    )


def os_name() -> str:
    for line in Path("/etc/os-release").read_text().splitlines():
        if line.startswith("NAME="):
            return line.partition("=")[2].strip().strip('"')
    return ""


def install_os_packages() -> None:
    # Everything else the build needs is baked into the manywheel image
    # (.ci/docker/manywheel/Dockerfile_2_28). Only zip + openssl are not,
    # matching the legacy build_common.sh contract.
    name = os_name()
    if any(distro in name for distro in ("AlmaLinux", "CentOS", "Red Hat")):
        subprocess.run(
            ["yum", "install", "-q", "-y", "zip", "openssl"],
            check=True,
        )
    elif "Ubuntu" in name:
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(
            ["apt-get", "-y", "-qq", "install", "zip", "openssl"],
            check=True,
        )


def ensure_pip_on_path() -> None:
    """Manylinux images ship /usr/bin/python3 without pip; fall back to /opt/python/cp3*."""
    if (
        subprocess.run(
            ["python3", "-mpip", "--version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    ):
        return
    candidates = sorted(Path("/opt/python").glob("cp3*/bin"))
    if candidates:
        fallback = candidates[-1]
        os.environ["PATH"] = f"{fallback}{os.pathsep}{os.environ.get('PATH', '')}"
        print(f"Added {fallback} to PATH for pip access")


def cuda_version_from_env() -> str:
    """Match the original build_cuda.sh precedence: DESIRED_CUDA wins.

    GPU_ARCH_VERSION on aarch64 jobs comes through as e.g. "12.6-aarch64"
    which install_cuda.sh rejects, so we strip the "-aarch64" suffix when
    falling back to it.
    """
    desired = os.environ.get("DESIRED_CUDA", "")
    # "12.6" → keep; "cu126" → "12.6"
    if "." in desired and desired.replace(".", "").isdigit():
        return desired
    if len(desired) == 5 and desired.startswith("cu") and desired[2:].isdigit():
        return f"{desired[2:4]}.{desired[4]}"

    arch_version = os.environ.get("GPU_ARCH_VERSION", "")
    return arch_version.removesuffix("-aarch64")


def install_cuda_toolkit(cuda_version: str) -> None:
    """Stage install_cuda.sh + its required siblings, then run install_cuda."""
    root = repo_root()
    docker_common = root / ".ci/docker/common"
    pins = root / ".ci/docker/ci_commit_pins"

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for name in ("install_cuda.sh", "install_nccl.sh", "install_cusparselt.sh"):
            shutil.copy(docker_common / name, stage / name)
        (stage / "ci_commit_pins").mkdir()
        for nccl_pin in pins.glob("nccl*"):
            shutil.copy(nccl_pin, stage / "ci_commit_pins" / nccl_pin.name)

        subprocess.run(["bash", "install_cuda.sh", cuda_version], cwd=stage, check=True)

    print(f"CUDA {cuda_version} toolkit installation complete")


def setup_cuda(cuda_version: str) -> None:
    cuda_dir = Path(f"/usr/local/cuda-{cuda_version}")

    if not cuda_dir.is_dir():
        print(f"CUDA {cuda_version} not found, installing from scratch...")
        install_cuda_toolkit(cuda_version)
    else:
        print(f"CUDA {cuda_version} already installed, switching symlinks...")
        symlink = Path("/usr/local/cuda")
        if symlink.is_symlink() or symlink.exists():
            symlink.unlink()
        symlink.symlink_to(cuda_dir)

    create_cudnn_unversioned_symlinks()
    verify_cudnn()


def create_cudnn_unversioned_symlinks() -> None:
    """Some image builders drop libcudnn.so → libcudnn.so.9; CMake's find_library needs it."""
    cuda_lib = Path("/usr/local/cuda/lib64")
    if not cuda_lib.is_dir():
        return
    for sofile in cuda_lib.glob("libcudnn*.so.[0-9]*"):
        # libcudnn.so.9 → libcudnn.so
        base = sofile.name.split(".so.", 1)[0] + ".so"
        link = cuda_lib / base
        if not link.exists():
            print(f"Creating missing symlink: {link} -> {sofile.name}")
            link.symlink_to(sofile.name)


def verify_cudnn() -> None:
    print("cuDNN check:")
    libs = list(Path("/usr/local/cuda/lib64").glob("libcudnn*.so*"))
    if libs:
        for lib in libs:
            stat = lib.lstat()
            print(f"  {lib} ({stat.st_size} bytes)")
    else:
        print("WARNING: cuDNN libraries not found in /usr/local/cuda/lib64/")
    headers = list(Path("/usr/local/cuda/include").glob("cudnn*.h"))
    if headers:
        for h in headers:
            print(f"  {h}")
    else:
        print("WARNING: cuDNN headers not found in /usr/local/cuda/include/")


# Pinned wheel (without its -cuXX suffix) -> header the builder installs under
# /usr/local/cuda/include and the version macros it defines.
CUDA_LIB_VERSION_MACROS: dict[str, tuple[str, tuple[str, ...]]] = {
    "nvidia-cublas": (
        "cublas_api.h",
        (
            "CUBLAS_VER_MAJOR",
            "CUBLAS_VER_MINOR",
            "CUBLAS_VER_PATCH",
            "CUBLAS_VER_BUILD",
        ),
    ),
    "nvidia-cusolver": (
        "cusolver_common.h",
        (
            "CUSOLVER_VER_MAJOR",
            "CUSOLVER_VER_MINOR",
            "CUSOLVER_VER_PATCH",
            "CUSOLVER_VER_BUILD",
        ),
    ),
    "nvidia-cudnn": (
        "cudnn_version.h",
        ("CUDNN_MAJOR", "CUDNN_MINOR", "CUDNN_PATCHLEVEL"),
    ),
    "nvidia-cusparselt": (
        "cusparseLt.h",
        (
            "CUSPARSELT_VER_MAJOR",
            "CUSPARSELT_VER_MINOR",
            "CUSPARSELT_VER_PATCH",
            "CUSPARSELT_VER_BUILD",
        ),
    ),
    "nvidia-nccl": ("nccl.h", ("NCCL_MAJOR", "NCCL_MINOR", "NCCL_PATCH")),
    "nvidia-nvshmem": (
        "nvshmem_version.h",
        (
            "NVSHMEM_VENDOR_MAJOR_VERSION",
            "NVSHMEM_VENDOR_MINOR_VERSION",
            "NVSHMEM_VENDOR_PATCH_VERSION",
        ),
    ),
}
# install_cuda.sh can replace these toolkit libraries after the runfile install,
# so a cuda-toolkit[<extra>] pin only matches if the runfile's copy is still there.
CUDA_TOOLKIT_REPLACEABLE_EXTRAS = ("cublas", "cusolver")


def header_version(
    include_dir: Path, header: str, macros: tuple[str, ...]
) -> tuple[int, ...]:
    path = next(include_dir.rglob(header), None)
    if path is None:
        raise FileNotFoundError(f"{header} not found under {include_dir}")
    defines = {}
    for line in path.read_text(errors="replace").splitlines():
        tokens = line.replace("#", "# ", 1).split()
        if tokens[:2] == ["#", "define"] and len(tokens) >= 4 and tokens[3].isdigit():
            defines.setdefault(tokens[2], int(tokens[3]))
    missing = [m for m in macros if m not in defines]
    if missing:
        raise ValueError(f"{', '.join(missing)} not defined in {path}")
    return tuple(defines[m] for m in macros)


# Runtime must equal the build version. NVSHMEM links libnvshmem_device.a
# statically and aborts at init when the host library differs. Other libraries
# keep semver compatibility; see pin_mismatch.
STRICT_PACKAGES = frozenset({"nvidia-nvshmem"})

# Marker environment of each platform's wheels. python_version is one every
# platform supports, so markers that only gate on it keep their entry.
_MARKER_ENV = {
    "Linux": {
        "platform_system": "Linux",
        "sys_platform": "linux",
        "platform_machine": "x86_64",
    },
    "Windows": {
        "platform_system": "Windows",
        "sys_platform": "win32",
        "platform_machine": "AMD64",
    },
}


class Pin(NamedTuple):
    requirement: Requirement
    # Distribution name without its -cuXX suffix, e.g. nvidia-cudnn.
    name: str

    @property
    def text(self) -> str:
        """The requirement without its marker, for messages."""
        req = self.requirement
        extras = f"[{','.join(sorted(req.extras))}]" if req.extras else ""
        return f"{req.name}{extras}{req.specifier}"


def parse_requirements(requirements: Iterable[str], platform_system: str) -> list[Pin]:
    """Parse PEP 508 requirements, e.g. a runtime_dependency_group().

    Keeps the entries whose marker applies to platform_system's wheels.
    """
    env = {
        "python_version": "3.12",
        "python_full_version": "3.12.0",
        **_MARKER_ENV[platform_system],
    }
    pins = []
    for entry in requirements:
        req = Requirement(entry)
        if req.marker is None or req.marker.evaluate(env):
            name = req.name.lower()
            base, _, suffix = name.rpartition("-")
            pins.append(
                Pin(
                    req,
                    base if suffix.startswith("cu") and suffix[2:].isdigit() else name,
                )
            )
    return pins


def find_requirement(
    requirements: Iterable[str], name: str, platform_system: str
) -> Pin | None:
    return next(
        (
            p
            for p in parse_requirements(requirements, platform_system)
            if p.name == name
        ),
        None,
    )


def release_tuple(version: str) -> tuple[int, ...]:
    return Version(version).release


def version_str(version: tuple[int, ...]) -> str:
    return ".".join(map(str, version))


def _cmp(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    n = min(len(a), len(b))
    return (a[:n] > b[:n]) - (a[:n] < b[:n])


def _compat_series(version: tuple[int, ...]) -> tuple[int, ...]:
    # Semver breaks at the major version, or at the minor version for 0.x.
    return version[:1] if version[0] else version[:2]


def pin_mismatch(
    pin: Pin, builder: tuple[int, ...], strict: bool | None = None
) -> str | None:
    """Return why pin is not a safe runtime requirement for a build against builder.

    strict: the pin must be ==<build version>. Otherwise (semver) the admitted
    versions must stay in the build version's major series; an exact pin must be
    at least the build version, since that is the pin that goes stale when only
    the builder is bumped, and a range, which is a deliberate choice, must admit
    the build version.
    """
    if strict is None:
        strict = pin.name in STRICT_PACKAGES
    have = f"the builder has {version_str(builder)}"
    specs = list(pin.requirement.specifier)
    if any(
        s.operator not in ("==", "<=", ">=", "<", ">") or s.version.endswith(".*")
        for s in specs
    ):
        return f"{pin.text}: unsupported specifier for a library pin ({have})"
    bounds = [(s.operator, Version(s.version).release) for s in specs]
    exact = len(bounds) == 1 and bounds[0][0] == "=="
    if strict:
        if not exact or _cmp(bounds[0][1], builder):
            return f"{pin.text}: must pin =={version_str(builder)} exactly ({have})"
        return None
    if not any(op in ("==", ">=", ">") for op, _ in bounds) or not any(
        op in ("==", "<=", "<") for op, _ in bounds
    ):
        return f"{pin.text}: needs both a lower and an upper bound ({have})"
    series = _compat_series(builder)
    next_series = (*series[:-1], series[-1] + 1)
    for op, v in bounds:
        if (op == "<" and _cmp(v, next_series) > 0) or (
            op != "<" and _compat_series(v) != series
        ):
            return (
                f"{pin.text}: admits a runtime outside {version_str(series)}.x ({have})"
            )
    if exact:
        if _cmp(bounds[0][1], builder) < 0:
            return f"{pin.text}: pins a runtime older than the build ({have})"
        return None
    admitted = {">=": (0, 1), ">": (1,), "<=": (-1, 0), "<": (-1,)}
    if any(_cmp(builder, v) not in admitted[op] for op, v in bounds):
        return f"{pin.text}: does not admit the build version ({have})"
    return None


def check_cuda_requirement_pins(
    requirements: Iterable[str], cuda_home: Path
) -> list[str]:
    """Compare the Linux CUDA wheel requirements with the libraries this builder links.

    The wheel pins (runtime_dependency_group in generate_binary_build_matrix.py)
    and install_cuda.sh are maintained separately; when they disagree the wheel installs a library it was not built
    against (e.g. https://github.com/pytorch/pytorch/issues/210265). Returns one
    message per mismatched requirement.
    """
    include_dir = cuda_home / "include"
    toolkit = json.loads((cuda_home / "version.json").read_text())
    errors = []
    for req in parse_requirements(requirements, "Linux"):
        if req.name == "cuda-toolkit":
            # version.json reports the SDK as <major>.<minor>.<build date>, so only
            # major.minor is comparable here; generate_binary_build_matrix.py checks
            # the full release against install_cuda.sh.
            error = pin_mismatch(
                req, release_tuple(toolkit["cuda"]["version"])[:2], strict=True
            )
            for extra in sorted(req.requirement.extras):
                if extra not in CUDA_TOOLKIT_REPLACEABLE_EXTRAS:
                    continue
                runfile = release_tuple(toolkit[f"lib{extra}"]["version"])
                header, macros = CUDA_LIB_VERSION_MACROS[f"nvidia-{extra}"]
                installed = header_version(include_dir, header, macros)
                if installed != runfile:
                    errors.append(
                        f"{req.text}: the [{extra}] extra installs the toolkit's "
                        f"{version_str(runfile)}, but the builder has {version_str(installed)}"
                    )
        elif req.name in CUDA_LIB_VERSION_MACROS:
            installed = header_version(include_dir, *CUDA_LIB_VERSION_MACROS[req.name])
            error = pin_mismatch(req, installed)
        else:
            continue
        if error:
            errors.append(error)
    return errors


def cleanup_cuda_for_cpu_build() -> None:
    for entry in Path("/usr/local").glob("cuda*"):
        if entry.is_symlink():
            entry.unlink()
        elif entry.is_dir():
            shutil.rmtree(entry, ignore_errors=True)


def source_oneapi_env() -> dict[str, str]:
    """Source Intel oneAPI environment scripts and return the env diff.

    The vars.sh scripts set PATH, LD_LIBRARY_PATH, CMAKE_PREFIX_PATH, and
    various Intel-specific variables. We spawn a shell, source them, then
    capture the resulting env. Returns a dict of new/changed variables so
    the caller can propagate them to the ENV_FILE for build.sh to source.
    """
    scripts = [
        "/opt/intel/oneapi/compiler/latest/env/vars.sh",
        "/opt/intel/oneapi/pti/latest/env/vars.sh",
        "/opt/intel/oneapi/umf/latest/env/vars.sh",
        "/opt/intel/oneapi/ccl/latest/env/vars.sh",
        "/opt/intel/oneapi/mpi/latest/env/vars.sh",
    ]
    existing = [s for s in scripts if Path(s).is_file()]
    if not existing:
        print("WARNING: No oneAPI env scripts found, skipping")
        return {}
    old_env = dict(os.environ)
    source_cmds = " && ".join(f"source {s} >/dev/null 2>&1" for s in existing)
    result = subprocess.run(
        ["bash", "-c", f"{source_cmds} && env -0"],
        capture_output=True,
        text=True,
        check=True,
    )
    new_env: dict[str, str] = {}
    for entry in result.stdout.split("\0"):
        if "=" in entry:
            key, _, value = entry.partition("=")
            new_env[key] = value
    # Compute the diff: new or changed variables.
    diff = {
        key: value
        for key, value in new_env.items()
        if key not in old_env or old_env[key] != value
    }
    os.environ.update(diff)
    print(f"Sourced {len(existing)} oneAPI env scripts ({len(diff)} env vars changed)")
    return diff


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-out",
        type=Path,
        help="Write `export KEY=VALUE` lines here for build.sh to source.",
    )
    args = parser.parse_args()

    arch = platform.machine()
    gpu_arch_type = os.environ.get("GPU_ARCH_TYPE", "cpu")
    print(
        f"Architecture: {arch}, GPU_ARCH_TYPE: {gpu_arch_type}, "
        f"REPO_ROOT: {repo_root()}"
    )

    install_os_packages()

    env_out: dict[str, str] = {}
    if arch in PLATFORM_TAGS:
        env_out["PLATFORM"] = PLATFORM_TAGS[arch]

    ensure_pip_on_path()

    # MKL: x86_64 only; aarch64 uses OpenBLAS/ACL from the builder image.
    if arch == "x86_64" and not Path("/opt/intel/lib").is_dir():
        print("MKL not found, installing...")
        subprocess.run(
            ["bash", str(repo_root() / ".ci/docker/common/install_mkl.sh")],
            check=True,
        )

    if gpu_arch_type in ("cuda", "cuda-aarch64"):
        cuda_version = cuda_version_from_env()
        if not cuda_version:
            sys.exit(
                "Could not determine CUDA version from GPU_ARCH_VERSION/DESIRED_CUDA"
            )
        setup_cuda(cuda_version)
        sys.path.insert(0, str(repo_root() / ".github" / "scripts"))
        from generate_binary_build_matrix import runtime_dependency_group

        pin_errors = check_cuda_requirement_pins(
            runtime_dependency_group(cuda_version), Path("/usr/local/cuda")
        )
        if pin_errors:
            sys.exit(
                f"The CUDA {cuda_version} wheel requirements do not match the CUDA "
                "libraries this wheel is built against:\n  " + "\n  ".join(pin_errors)
            )
        env_out.update(cuda_build_env(cuda_version, arch))
        print(f"CUDA {cuda_version} environment configured")
    elif gpu_arch_type in (
        "cpu",
        "cpu-aarch64",
        "cpu-riscv64",
        "cpu-s390x",
        "cpu-cxx11-abi",
    ):
        cleanup_cuda_for_cpu_build()
        env_out.update(CPU_BUILD_ENV)
        print("CPU environment configured")
    elif gpu_arch_type == "xpu":
        oneapi_env = source_oneapi_env()
        cleanup_cuda_for_cpu_build()
        env_out.update(oneapi_env)
        env_out.update(XPU_BUILD_ENV)
        print("XPU environment configured")
    elif gpu_arch_type == "rocm":
        env_out.update(ROCM_BUILD_ENV_STATIC)
        # ROCM_HOME is read by repair_wheel.py to configure ROCm library RPATHs.
        # cmake finds ROCm itself via LoadHIP.cmake, and
        # MAGMA is auto-disabled by find_package(MAGMA) when it is absent (as in
        # the wheel layout), so no MAGMA_HOME/USE_MAGMA handling is needed here.
        rocm_home = discover_rocm_home()
        env_out["ROCM_HOME"] = rocm_home
        # Keep ROCM_PATH consistent with ROCM_HOME for tools that read only it.
        env_out["ROCM_PATH"] = rocm_home
        # DESIRED_CUDA is "rocmX.Y.Z" -- normalize so build_amd.py and
        # downstream tools see the rocm-prefixed form (matches build_rocm.sh).
        desired = os.environ.get("DESIRED_CUDA", "")
        if desired and not desired.startswith("rocm"):
            env_out["DESIRED_CUDA"] = f"rocm{desired}"
        print(f"ROCm environment configured ({desired}) ROCM_HOME={rocm_home}")

    write_env_exports(env_out, args.env_out)
    print("before-all setup complete")


if __name__ == "__main__":
    main()
