"""Dynamic-metadata provider for the dependencies field.

Starts from the base dependency list and adds, in this order:

* the libtorch wheel, for BUILD_PYTHON_ONLY;
* the runtime dependencies of the build variant, when PYTORCH_BUILD_PROFILE is
  "cd": the rt-<variant> dependency group of pyproject.toml plus the Triton
  requirement of the backend. The variant is the "variant" setting, which
  pyproject.toml maps to torch.variant / PYTORCH_VARIANT. Any other profile
  gets none of this, so a developer or CI build does not pin the libraries of
  the CD images;
* PYTORCH_EXTRA_INSTALL_REQUIREMENTS (pipe-separated PEP 508 strings), for
  builders who declare their own.

The dynamic_wheel hook marks dependencies as Dynamic in the sdist PKG-INFO:
the env vars above can legitimately differ between the sdist build and a
wheel built from it (e.g. CUDA nightly wheels).
"""

from __future__ import annotations

import os
import sys
import sysconfig
import tomllib
from pathlib import Path
from typing import Any, TYPE_CHECKING

# _common is resolved at build time via scikit-build-core's provider path,
# not statically importable from the repo root.
from _common import get_torch_version  # pyrefly: ignore[missing-import]
from packaging.requirements import Requirement


if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["dynamic_metadata", "dynamic_wheel"]

BASE_DEPENDENCIES = [
    "filelock",
    "typing-extensions>=4.15.0",
    "setuptools>=77.0.3",
    "sympy>=1.13.3",
    "networkx>=2.5.1",
    "jinja2",
    "fsspec>=0.8.5",
]


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PINS = REPO_ROOT / ".ci" / "docker"
WINDOWS_PINS = REPO_ROOT / ".github" / "ci_commit_pins"
TRITON_MARKER = "python_version < '3.16'"
# Backend family -> (package, version file, commit file, marker). The files are
# what the Triton wheels and the CI images are built from.
TRITON = {
    "cu": (
        "triton",
        "triton_version.txt",
        "ci_commit_pins/triton.txt",
        f"platform_system == 'Linux' and {TRITON_MARKER}",
    ),
    "rocm": (
        "triton-rocm",
        "triton_version.txt",
        "ci_commit_pins/triton.txt",
        f"platform_system == 'Linux' and {TRITON_MARKER}",
    ),
    "xpu": (
        "triton-xpu",
        "triton_xpu_version.txt",
        "ci_commit_pins/triton-xpu.txt",
        TRITON_MARKER,
    ),
}
# Windows ROCm wheels take the triton-rocm built from triton-windows, pinned in
# WINDOWS_PINS. It has no free-threaded build.
TRITON_ROCM_WINDOWS = (
    "triton-rocm",
    "triton_windows_version.txt",
    "triton-windows.txt",
    f"platform_system == 'Windows' and {TRITON_MARKER}",
)


def _pin(name: str, pins: Path = PINS) -> str:
    return (pins / name).read_text().strip()


def triton_requirement(variant: str, environ: Mapping[str, str]) -> str | None:
    """The Triton requirement for an accelerator variant, if it has one.

    Dev (nightly) versions pin the exact build made from the pinned commit;
    releases accept the release series. FBTRITON swaps in the FBTriton wheel,
    which serves both the CUDA and the ROCm backend and has no +git builds.
    """
    family = next(f for f in TRITON if variant.startswith(f))
    package, version_file, commit_file, marker = TRITON[family]
    pins = PINS
    if family == "rocm" and sys.platform == "win32":
        if sysconfig.get_config_var("Py_GIL_DISABLED"):
            return None
        package, version_file, commit_file, marker = TRITON_ROCM_WINDOWS
        pins = WINDOWS_PINS
    version = _pin(version_file, pins)
    fbtriton = environ.get("FBTRITON", "0") not in ("", "0") and family != "xpu"
    if fbtriton:
        package = "fbtriton"
    if "dev" in environ.get("PYTORCH_BUILD_VERSION", "") and not fbtriton:
        return f"{package}=={version}+git{_pin(commit_file, pins)[:8]}; {marker}"
    return f"{package}~={version}; {marker}"


def variant_requirements(variant: str, environ: Mapping[str, str]) -> list[str]:
    """Runtime dependencies of a published wheel of this variant."""
    if variant == "cpu":
        return []
    if variant == "rocmpreview":
        # One preview configuration at a time: the SDK the builder image was made
        # from and the GPU targets it compiles for.
        # A -strict target, e.g. gfx1250-strict, ships in the extra of its base target.
        archs = [d for d in environ.get("PYTORCH_ROCM_ARCH", "").split(";") if d]
        devices = list(dict.fromkeys(d.removesuffix("-strict") for d in archs))
        if not devices:
            raise RuntimeError(
                "rocmpreview needs PYTORCH_ROCM_ARCH to name its devices"
            )
        extras = ",".join(["libraries"] + [f"device-{d}" for d in devices])
        reqs = [f"rocm[{extras}]=={_pin('ci_commit_pins/rocm-preview.txt')}"]
    else:
        with open(REPO_ROOT / "pyproject.toml", "rb") as f:
            groups = tomllib.load(f)["dependency-groups"]
        if f"rt-{variant}" not in groups:
            raise RuntimeError(
                f"PYTORCH_BUILD_PROFILE=cd with PYTORCH_VARIANT={variant}, but "
                f"pyproject.toml has no dependency group rt-{variant}"
            )
        reqs = list(groups[f"rt-{variant}"])
    triton = triton_requirement(variant, environ)
    return reqs + ([triton] if triton else [])


def _is_truthy(val: str | None) -> bool:
    return val is not None and val.upper() in ("ON", "1", "YES", "TRUE", "Y")


def dynamic_metadata(
    settings: Mapping[str, Any],
    project: Mapping[str, Any],
) -> dict[str, Any]:
    unknown = sorted(set(settings) - {"variant"})
    if unknown:
        msg = f"This provider only takes the variant setting, got {unknown}"
        raise RuntimeError(msg)

    deps = list(BASE_DEPENDENCIES)

    # BUILD_PYTHON_ONLY: add libtorch wheel as a dependency
    if _is_truthy(os.environ.get("BUILD_PYTHON_ONLY")):
        libtorch_pkg = os.environ.get("LIBTORCH_PACKAGE_NAME", "torch_no_python")
        version = get_torch_version()
        deps.append(f"{libtorch_pkg}=={version}")

    variant = settings.get("variant")
    if os.environ.get("PYTORCH_BUILD_PROFILE") == "cd" and variant:
        deps.extend(variant_requirements(variant, os.environ))

    # PYTORCH_EXTRA_INSTALL_REQUIREMENTS: pipe-separated PEP 508 strings
    extra = os.environ.get("PYTORCH_EXTRA_INSTALL_REQUIREMENTS")
    if extra:
        deps.extend(r.strip() for r in extra.split("|") if r.strip())

    # cupti-python has no free-threaded wheels; PEP 508 cannot express this ABI constraint.
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        deps = [dep for dep in deps if Requirement(dep).name != "cupti-python"]

    return {"dependencies": deps}


def dynamic_wheel(settings: Mapping[str, Any]) -> dict[str, bool]:
    return {"dependencies": True}
