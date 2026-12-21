"""Compare binary wheel dependency pins with the library versions a builder has.

Shared by the wheel build (.ci/wheel/linux/build_env_setup.py, which reads the
versions from the builder's headers) and by .github/scripts/
generate_binary_build_matrix.py (which reads them from the install scripts). A
pin that disagrees with its builder makes the wheel install a library it was not
built against, e.g. https://github.com/pytorch/pytorch/issues/210265.

Builder versions and pins carry 3 or 4 release components in different spellings
(cuDNN headers lack the build number the wheel has, cuSPARSELt 0.8.1.1 ships as
0.8.1.post1, version.json reports the CUDA SDK as <major>.<minor>.<build date>),
so versions are compared on their common release prefix.
"""

from __future__ import annotations

from typing import NamedTuple


try:
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version
except ImportError:
    # generate_binary_build_matrix.py is also imported by bare interpreters on CI
    # runners; every one of them has pip.
    from pip._vendor.packaging.requirements import Requirement  # type: ignore[no-redef]
    from pip._vendor.packaging.specifiers import SpecifierSet  # type: ignore[no-redef]
    from pip._vendor.packaging.version import Version  # type: ignore[no-redef]


# Runtime must equal the build version. NVSHMEM links libnvshmem_device.a
# statically and aborts at init when the host library differs.
STRICT_PACKAGES = frozenset({"nvidia-nvshmem"})

# Semver libraries normally require a runtime at least as new as the build. These
# requirements knowingly admit an older runtime and are exempt; changing one drops
# the exemption, so the new pin gets reviewed.
ALLOW_OLDER_RUNTIME = (
    # CUDA 13.4: the cuda-toolkit 13.4.1 [cublas]/[cusolver] extras pin cuBLAS
    # 13.7.0.27, so the floor keeps torch installable next to them.
    ("nvidia-cublas", SpecifierSet(">=13.7.0.27,<=13.8.1.7")),
)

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


def parse_requirements(requirements: str, platform_system: str) -> list[Pin]:
    """Parse the pipe-separated PEP 508 strings of PYTORCH_EXTRA_INSTALL_REQUIREMENTS.

    Keeps the entries whose marker applies to platform_system's wheels.
    """
    env = {
        "python_version": "3.12",
        "python_full_version": "3.12.0",
        **_MARKER_ENV[platform_system],
    }
    pins = []
    for entry in filter(None, (e.strip() for e in requirements.split("|"))):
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


def find_requirement(requirements: str, name: str, platform_system: str) -> Pin | None:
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

    strict: the only admitted version must be the build version. Otherwise
    (semver) every admitted version must be at least the build version and in its
    major series, unless pin is in ALLOW_OLDER_RUNTIME, where it only has to admit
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
    if strict:
        if len(bounds) != 1 or bounds[0][0] != "==" or _cmp(bounds[0][1], builder):
            return f"{pin.text}: must pin =={version_str(builder)} exactly ({have})"
        return None
    lowers = [v for op, v in bounds if op in ("==", ">=", ">")]
    uppers = [(op, v) for op, v in bounds if op in ("==", "<=", "<")]
    if not lowers or not uppers:
        return f"{pin.text}: needs both a lower and an upper bound ({have})"
    series = _compat_series(builder)
    next_series = (*series[:-1], series[-1] + 1)
    for op, v in uppers:
        if (op == "<" and _cmp(v, next_series) > 0) or (
            op != "<" and _compat_series(v) != series
        ):
            return (
                f"{pin.text}: admits a runtime outside {version_str(series)}.x ({have})"
            )
    if (pin.name, pin.requirement.specifier) in ALLOW_OLDER_RUNTIME:
        if not pin.requirement.specifier.contains(
            Version(version_str(builder)), prereleases=True
        ):
            return f"{pin.text}: does not admit the build version ({have})"
        return None
    if any(_cmp(v, builder) < 0 for v in lowers):
        return f"{pin.text}: admits a runtime older than the build ({have})"
    return None
