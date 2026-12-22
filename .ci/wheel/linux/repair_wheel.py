#!/usr/bin/env python3
"""Repair a PyTorch wheel: bundle runtime deps, set RPATHs, retag platform.

Uses auditwheel for unpack/repack (not the `wheel` CLI). `wheel pack`/`wheel tags`
emit an invalid ZIP64 header for archives over 4GB (pypa/wheel#692), which makes
large ROCm wheels fail to install under strict zip parsers such as uv
(pytorch#189748). auditwheel repacks via the stdlib `zipfile`, which writes a
correct ZIP64 record.

Usage: repair_wheel.py <input_dir> <output_dir>

Environment variables:
    DESIRED_CUDA       - cpu, cu126, cu130, xpu, rocm6.4.1, etc.
    GPU_ARCH_TYPE      - cpu, cuda, cuda-aarch64, rocm, xpu
    GPU_ARCH_VERSION   - 12.6, 13.0, 13.2, 6.4.1, preview, etc. (empty for CPU)
    USE_CUDA           - "0" or "1"
    ROCM_HOME          - /opt/rocm (ROCm only)
    PYTORCH_RUNTIME_DEPENDENCY_POLICY - default (unset) or custom
    PYTORCH_CUSTOM_WHEEL_PLATFORM_TAG - optional replacement platform tag (custom only)
    PYTORCH_CUSTOM_WHEEL_DEPENDENCY_HOOK - Python file defining copy_runtime_dependencies (required for custom)
"""

import argparse
import inspect
import os
import platform
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from auditwheel.wheeltools import add_platforms, InWheelCtx
from build_env_setup import PLATFORM_TAGS


PATCHELF = "/usr/local/bin/patchelf"
DependencyCopier = Callable[..., None]


def wheel_platform_tags(wheel_name: str) -> list[str]:
    """Platform tags encoded in a wheel filename.

    The filename is ``{name}-{version}-{python}-{abi}-{platform}.whl``; the
    platform field is the last ``-``-delimited component and may itself be a
    ``.``-joined set of tags (e.g. ``linux_x86_64`` or
    ``manylinux1_x86_64.manylinux_2_17_x86_64``).
    """
    return wheel_name.removesuffix(".whl").rsplit("-", 1)[-1].split(".")


@dataclass
class BundledLib:
    """A compatibility library to copy into torch/lib."""

    src: Path
    dest_name: str  # final filename in torch/lib/


def detect_libgomp() -> Path:
    """libgomp lives in different places on Ubuntu vs RHEL-family images."""
    arch = platform.machine()
    os_release = Path("/etc/os-release").read_text()
    if "Ubuntu" in os_release:
        return Path(f"/usr/lib/{arch}-linux-gnu/libgomp.so.1")
    return Path("/usr/lib64/libgomp.so.1")


def detect_libomp() -> Path | None:
    cc = os.environ.get("CC", "")
    if "clang" not in Path(cc).name:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "probe.c"
        source.write_text("int main(void) { return 0; }\n", encoding="utf-8")
        process = subprocess.run(
            [cc, "-fopenmp", str(source), "-Wl,-t", "-o", str(Path(tmp) / "probe")],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        if process.returncode != 0:
            print(f"{cc} could not link an OpenMP program:\n{process.stdout}")
            return None
        match = re.search(r"(/[^\s]*/libomp\.so(?:\.\d+)*)", process.stdout)
        if match is None or not Path(match.group(1)).is_file():
            raise RuntimeError(
                f"Cannot locate linked libomp in linker trace:\n{process.stdout}"
            )
        return Path(match.group(1)).resolve()


def copy_runtime_dependencies(
    torch_dir: Path,
    arch: str,
    use_cuda: bool,
    gpu_arch_type: str,
    gpu_arch_version: str,
) -> None:
    """Copy runtime libraries that need to be bundled with the current build
    into an unpacked wheel's torch/lib.

    Dependencies are read from the build environment.
    Modify the unpacked tree in place and return None on success.
    Raise an exception on failure rather than silently returning.

    Assumes the wheel is already unpacked and torch_dir/lib exists and is
    writable.

    Args:
        torch_dir (Path): Torch package directory inside the unpacked wheel.
        arch (str): Build host architecture from platform.machine().
        use_cuda (bool): Whether this is a CUDA build.
        gpu_arch_type (str): Accelerator type from GPU_ARCH_TYPE.
        gpu_arch_version (str): Accelerator SDK version from GPU_ARCH_VERSION.
    """
    torch_lib = torch_dir / "lib"
    openmp_path = None
    if arch == "aarch64" and gpu_arch_type in ("cpu", "cpu-aarch64"):
        openmp_path = detect_libomp()
    openmp_path = openmp_path or detect_libgomp()
    if not openmp_path.exists():
        sys.exit(f"OpenMP library not found at {openmp_path}")

    shutil.copy(openmp_path, torch_lib / openmp_path.name)

    # Bundle aarch64 BLAS/LAPACK/ACL dependencies (no-op on x86)
    for dep in arch_extra_deps(arch, use_cuda):
        shutil.copy(dep, torch_lib / dep.name)

    bundled_libs: list[BundledLib] = []
    is_rocm = gpu_arch_type == "rocm" or "rocm" in os.environ.get("DESIRED_CUDA", "")
    if is_rocm and not use_cuda:
        # Pre-10.0 TheRock SDKs ship a rocSHMEM that dlopens the bare name
        # "libnuma.so". At wheel runtime that name resolves nowhere: the
        # SDK vendors numa only as librocm_sysdeps_numa.so.1, and on user
        # systems the bare dev name exists only if numactl-devel is
        # installed (#195670). The 10.0 SDK line links the vendored soname
        # directly instead (rocm-systems#6640), so bundle a bare-named
        # copy, reached via $ORIGIN in prepare_runtime_paths(), only for
        # older SDKs. The builder image installs numactl-libs for this.
        ver = gpu_arch_version
        if ver != "preview" and (
            not ver or tuple(map(int, ver.split(".")[:2])) < (10, 0)
        ):
            is_ubuntu = "Ubuntu" in Path("/etc/os-release").read_text()
            libdir = "/usr/lib/x86_64-linux-gnu" if is_ubuntu else "/usr/lib64"
            libnuma = Path(libdir) / "libnuma.so.1"
            if not libnuma.is_file():
                sys.exit(f"libnuma to bundle for rocSHMEM not found: {libnuma}")
            bundled_libs.append(BundledLib(src=libnuma, dest_name="libnuma.so"))

    # Keep only compatibility dependencies that are not supplied by the
    # ROCm SDK wheel packages (currently pre-10.0 rocSHMEM's libnuma).
    for lib in bundled_libs:
        shutil.copy(lib.src, torch_lib / lib.dest_name)


def cuda_rpaths(gpu_arch_version: str) -> str:
    """Build the colon-separated RPATH list for CUDA wheels.

    CUDA 13.x bundles all libs under nvidia/cu13/lib; CUDA 12.x ships them
    in per-component packages.
    """
    base = (
        "$ORIGIN/../../nvidia/cudnn/lib"
        ":$ORIGIN/../../nvidia/nvshmem/lib"
        ":$ORIGIN/../../nvidia/nccl/lib"
        ":$ORIGIN/../../nvidia/cusparselt/lib"
    )
    cuda_major = gpu_arch_version.split(".", 1)[0] if gpu_arch_version else ""
    if cuda_major == "13":
        return base + ":$ORIGIN/../../nvidia/cu13/lib"
    return (
        base
        + ":$ORIGIN/../../nvidia/cublas/lib"
        + ":$ORIGIN/../../nvidia/cuda_cupti/lib"
        + ":$ORIGIN/../../nvidia/cuda_nvrtc/lib"
        + ":$ORIGIN/../../nvidia/cuda_runtime/lib"
        + ":$ORIGIN/../../nvidia/cufft/lib"
        + ":$ORIGIN/../../nvidia/cusolver/lib"
        + ":$ORIGIN/../../nvidia/cusparse/lib"
        + ":$ORIGIN/../../cusparselt/lib"
        + ":$ORIGIN/../../nvidia/nvtx/lib"
        + ":$ORIGIN/../../nvidia/cufile/lib"
    )


def rocm_rpaths(rocm_home: Path | None = None) -> str:
    """RPATH list for the TheRock wheel-based ROCm layout.

    ROCm packages are siblings of torch, so paths are ``$ORIGIN``-relative.
    Include flat and discovered per-target LLVM paths for ``libomp.so`` across
    TheRock package layouts.

    Keep in sync with the pip ROCm SDK RUNPATH block in cmake/Dependencies.cmake.
    """
    rpaths = [
        "$ORIGIN/../../_rocm_sdk_core/lib",
        "$ORIGIN/../../_rocm_sdk_core/lib/rocm_sysdeps/lib",
        "$ORIGIN/../../_rocm_sdk_core/lib/host-math/lib",
        "$ORIGIN/../../_rocm_sdk_libraries/lib",
        "$ORIGIN/../../_rocm_sdk_core/lib/llvm/lib",
    ]
    if rocm_home is None:
        env_home = os.environ.get("ROCM_HOME")
        if env_home:
            rocm_home = Path(env_home)
    if rocm_home is not None:
        llvm_lib = rocm_home / "lib" / "llvm" / "lib"
        for libomp in sorted(llvm_lib.glob("*/libomp.so")):
            if libomp.is_file():
                rpaths.append(
                    f"$ORIGIN/../../_rocm_sdk_core/lib/llvm/lib/{libomp.parent.name}"
                )
    return ":".join(rpaths)


def arch_extra_deps(arch: str, use_cuda: bool) -> list[Path]:
    """
    CPU builds link against OpenBLAS + libgfortran
    CUDA builds link against NVPL.
    """
    candidates: list[Path] = [Path("/usr/lib64/libgfortran.so.5")]
    if arch == "aarch64":
        # Both CPU and CUDA builds pick up ARM Compute Library (ACL) for
        # oneDNN acceleration on AArch64.
        if Path("/acl/build").is_dir():
            candidates += [
                Path("/acl/build/libarm_compute.so"),
                Path("/acl/build/libarm_compute_graph.so"),
            ]

    if use_cuda:
        candidates += [
            Path(f"/usr/local/lib/{name}")
            for name in (
                "libnvpl_blas_lp64_gomp.so.0",
                "libnvpl_lapack_lp64_gomp.so.0",
                "libnvpl_blas_core.so.0",
                "libnvpl_lapack_core.so.0",
            )
        ]
    else:
        candidates.append(Path("/opt/OpenBLAS/lib/libopenblas.so.0"))

    deps: list[Path] = [p for p in candidates if p.is_file()]
    return deps


def patchelf(*args: str) -> None:
    subprocess.run([PATCHELF, *args], check=True)


def set_rpath(sofile: Path, rpath: str, force_rpath: bool) -> None:
    cmd = ["--set-rpath", rpath]
    if force_rpath:
        cmd.append("--force-rpath")
    cmd.append(str(sofile))
    patchelf(*cmd)


def repair_wheel(
    wheel: Path,
    output_dir: Path,
    arch: str,
    use_cuda: bool,
    gpu_arch_type: str,
    gpu_arch_version: str,
    c_so_rpath: str,
    lib_so_rpath: str,
    force_rpath: bool,
    runtime_dependency_policy: str,
    dependency_copier: DependencyCopier,
) -> None:
    # InWheelCtx unpacks via auditwheel's zip2dir on enter and, once out_wheel is
    # set, regenerates RECORD and repacks via dir2zip on exit. dir2zip uses the
    # stdlib zipfile (correct ZIP64), unlike `wheel pack`/`wheel tags` which
    # corrupt >4GB ROCm wheels (pypa/wheel#692, pytorch#189748).
    with InWheelCtx(wheel, output_dir / wheel.name) as ctx:
        completed = False
        try:
            torch_dir = ctx.path / "torch"
            torch_lib = torch_dir / "lib"

            result = dependency_copier(
                torch_dir,
                arch,
                use_cuda,
                gpu_arch_type,
                gpu_arch_version,
            )
            if result is not None:
                raise TypeError(
                    "copy_runtime_dependencies must return None; "
                    "raise an exception to report failure"
                )

            # Set RPATH on top-level (_C.so etc.) and lib/ shared objects
            for sofile in torch_dir.glob("*.so*"):
                if sofile.is_file():
                    set_rpath(sofile, c_so_rpath, force_rpath)
            for sofile in torch_lib.glob("*.so*"):
                if sofile.is_file():
                    set_rpath(sofile, lib_so_rpath, force_rpath)

            if runtime_dependency_policy == "default":
                if arch not in PLATFORM_TAGS:
                    sys.exit(f"Unknown arch {arch}")
                platform_tag = PLATFORM_TAGS[arch]
                # Retag linux_* -> manylinux_2_28_* in both the filename and the WHEEL
                # metadata. add_platforms updates ctx.out_wheel to the new name; RECORD
                # regeneration and repacking happen when the context exits.
                add_platforms(
                    ctx,
                    [platform_tag],
                    remove_platforms=wheel_platform_tags(wheel.name),
                )
            else:
                platform_tag = os.environ.get("PYTORCH_CUSTOM_WHEEL_PLATFORM_TAG")
                # Skip retagging when PYTORCH_CUSTOM_WHEEL_PLATFORM_TAG is unset.
                if platform_tag is not None:
                    platform_tag = platform_tag.strip()
                    if not platform_tag:
                        raise ValueError(
                            "PYTORCH_CUSTOM_WHEEL_PLATFORM_TAG must not be empty"
                        )
                    if re.fullmatch(r"[A-Za-z0-9_]+", platform_tag) is None:
                        raise ValueError(
                            f"Invalid PYTORCH_CUSTOM_WHEEL_PLATFORM_TAG: {platform_tag!r}; "
                            "expected a platform tag with only ASCII letters, digits, and underscores"
                        )
                    old_tags = wheel_platform_tags(wheel.name)
                    remove_tags = [tag for tag in old_tags if tag != platform_tag]
                    add_platforms(ctx, [platform_tag], remove_platforms=remove_tags)
            completed = True
        finally:
            if not completed:
                ctx.out_wheel = None


def prepare_runtime_paths(
    use_cuda: bool,
    gpu_arch_type: str,
    gpu_arch_version: str,
    runtime_dependency_policy: str,
) -> tuple[str, str, bool]:
    """Prepare runtime paths without modifying the wheel.

    Return (c_so_rpath, lib_so_rpath, force_rpath) for the build configuration.

    c_so_rpath applies to ``torch/*.so*``,
    and lib_so_rpath applies to ``torch/lib/*.so*``.
    The returned boolean force_rpath selects DT_RPATH when True
    and DT_RUNPATH when False.
    The caller applies these paths after copying runtime dependencies.
    """
    is_rocm = gpu_arch_type == "rocm" or "rocm" in os.environ.get("DESIRED_CUDA", "")
    if runtime_dependency_policy == "custom":
        return "$ORIGIN:$ORIGIN/lib", "$ORIGIN", True

    if use_cuda:
        rpaths = cuda_rpaths(gpu_arch_version)
        c_so_rpath = f"{rpaths}:$ORIGIN:$ORIGIN/lib"
        lib_so_rpath = f"{rpaths}:$ORIGIN"
        force_rpath = True
    elif gpu_arch_type == "xpu":
        # XPU runtime libs come from pypi packages; set RPATHs like CUDA.
        xpu_rpaths = "$ORIGIN/../../../.."
        c_so_rpath = f"{xpu_rpaths}:$ORIGIN:$ORIGIN/lib"
        lib_so_rpath = f"{xpu_rpaths}:$ORIGIN"
        force_rpath = True
    elif is_rocm:
        rocm_home = Path(os.environ.get("ROCM_HOME", "/opt/rocm"))
        # A classic install has no _rocm_sdk_* siblings, so SDK RPATHs
        # would not resolve. CI images always use the TheRock layout.
        if "_rocm_sdk" not in str(rocm_home):
            sys.exit(
                f"Only the TheRock SDK layout is supported (ROCM_HOME={rocm_home})"
            )
        rpaths = rocm_rpaths(rocm_home)
        c_so_rpath = f"{rpaths}:$ORIGIN:$ORIGIN/lib"
        lib_so_rpath = f"{rpaths}:$ORIGIN"
        force_rpath = True
    else:
        c_so_rpath = "$ORIGIN:$ORIGIN/lib"
        lib_so_rpath = "$ORIGIN"
        force_rpath = False

    return c_so_rpath, lib_so_rpath, force_rpath


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    runtime_dependency_policy = os.environ.get(
        "PYTORCH_RUNTIME_DEPENDENCY_POLICY", "default"
    )
    if runtime_dependency_policy not in ("default", "custom"):
        raise ValueError(
            f"Invalid PYTORCH_RUNTIME_DEPENDENCY_POLICY: {runtime_dependency_policy!r}; "
            "expected 'default' or 'custom'"
        )
    print(f"PYTORCH_RUNTIME_DEPENDENCY_POLICY={runtime_dependency_policy}")

    if runtime_dependency_policy == "default":
        dependency_copier = copy_runtime_dependencies
    else:
        hook_path = os.environ.get("PYTORCH_CUSTOM_WHEEL_DEPENDENCY_HOOK")
        if not hook_path:
            raise ValueError(
                "PYTORCH_CUSTOM_WHEEL_DEPENDENCY_HOOK is required for custom wheels"
            )
        hook = runpy.run_path(str(Path(hook_path).resolve()))
        dependency_copier = hook.get("copy_runtime_dependencies")
        if not callable(dependency_copier):
            raise ValueError(
                f"{hook_path} must define a callable copy_runtime_dependencies"
            )
        expected = inspect.signature(copy_runtime_dependencies)
        try:
            inspect.signature(dependency_copier).bind(
                *[None for _ in expected.parameters]
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{hook_path}: copy_runtime_dependencies must accept the positional "
                f"arguments of {expected}: {error}"
            ) from error

    arch = platform.machine()
    use_cuda = os.environ.get("USE_CUDA", "0") == "1"
    gpu_arch_type = os.environ.get("GPU_ARCH_TYPE", "")
    gpu_arch_version = os.environ.get("GPU_ARCH_VERSION", "")

    c_so_rpath, lib_so_rpath, force_rpath = prepare_runtime_paths(
        use_cuda, gpu_arch_type, gpu_arch_version, runtime_dependency_policy
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    wheels = sorted(args.input_dir.glob("*.whl"))
    if not wheels:
        sys.exit(f"No wheels found in {args.input_dir}")

    for whl in wheels:
        repair_wheel(
            whl,
            args.output_dir,
            arch,
            use_cuda,
            gpu_arch_type,
            gpu_arch_version,
            c_so_rpath,
            lib_so_rpath,
            force_rpath,
            runtime_dependency_policy,
            dependency_copier,
        )

    repaired = list(args.output_dir.glob("*.whl"))
    print(f"Repaired {len(repaired)} wheel(s) in {args.output_dir}")


if __name__ == "__main__":
    main()
