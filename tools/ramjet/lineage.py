"""Which build image a run starts from.

lineage.json in ramjet's directory keeps one lineage per toolchain (CI's image and
Python) and build config: the newest build image and the commit it holds. Each build
starts from the previous build's image, so it only recompiles what changed.
"""

import hashlib
import json
import os
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path


TTL = 30 * 24 * 3600  # Modal's default snapshot retention: 30 days
RENEW_AFTER = 25 * 24 * 3600  # older images are rebuilt so the lineage outlives the TTL
EXPIRES_AFTER = TTL - 3600  # an hour of margin for the sandbox that boots from it

# Read by RUNTIMES in build.py (Triton wheel and CUTLASS DSL)
RUNTIME_FILES = {
    "scripts/install_triton_wheel.sh",
    ".ci/docker/triton_version.txt",
    ".ci/docker/ci_commit_pins/triton.txt",
    ".ci/pytorch/common_utils.sh",
}
# Read by pip, by CMake's configure step or by the builder's other steps in build.py,
# rather than by ninja
CONFIGURE_FILES = {
    ".gitmodules",
    "pyproject.toml",
    "setup.py",
    "version.txt",
    "requirements-build.txt",
    *RUNTIME_FILES,
}
# Read by native-AOT stage 2, which runs after ninja
STAGE2_DIRS = ("tools/native_aot/", "torch/_native/")
# Read by the build but missing from ninja's list: submodules, each of which git
# lists as one path, and native-AOT stage 2
BUILD_DIRS = ("third_party/", *STAGE2_DIRS)
# CMake's globs only find a new source here when it reconfigures
SOURCE_DIRS = ("aten/", "c10/", "caffe2/", "functorch/csrc/", "torch/csrc/")
# Conservative extensions and dirs that can affect a build before ninja's inputs exist
MAYBE_BUILD_EXTS = (
    "CMakeLists.txt",
    ".cmake",
    ".c",
    ".cc",
    ".cpp",
    ".cu",
    ".cuh",
    ".h",
    ".hpp",
    ".in",
    ".proto",
    ".yaml",
)
MAYBE_BUILD_DIRS = (
    *BUILD_DIRS,
    *SOURCE_DIRS,
    "cmake/",
    "torchgen/",
    "torch/headeronly/",
)
# The variables PyTorch's build reads that change what it builds; others such as
# CMAKE_PREFIX_PATH or CUDA_PATH hold paths on your machine
CONFIG_PREFIXES = ("BUILD_", "USE_")
CONFIG_VARS = (
    "CMAKE_BUILD_TYPE",
    "DEBUG",
    "REL_WITH_DEB_INFO",
    "TORCH_CUDA_ARCH_LIST",
    "TORCH_NATIVE_AOT",
)


# Env var names that look like credentials/secrets; excluded from prefix forwarding
SECRET_ENV = re.compile(
    r"(?:^|_)(?:TOKENS?|SECRETS?|PASSWORDS?|PASSWD|CREDENTIALS?"
    r"|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|AUTH_?KEY|SIGNING_?KEY|TLS_?KEY)(?:_|$)",
    re.IGNORECASE,
)


def is_secret_env(name: str) -> bool:
    """Whether an environment variable name looks like a credential or secret."""
    return bool(SECRET_ENV.search(name))


@dataclass(frozen=True)
class Build:
    image_id: str
    commit: str
    taken: float  # time.time() when the image was taken


def build_config(environ: Mapping[str, str]) -> dict[str, str]:
    return {
        name: value
        for name, value in environ.items()
        if (name.startswith(CONFIG_PREFIXES) or name in CONFIG_VARS)
        and not is_secret_env(name)
    }


def key(toolchain: str, config: dict[str, str]) -> str:
    """One lineage per toolchain and build config. A lineage keeps the tag of CI's
    image it started on, because CI retags its images whenever .ci/docker changes."""
    identity = json.dumps([toolchain, config], sort_keys=True)
    return hashlib.sha256(identity.encode()).hexdigest()[:16]


def load(path: Path) -> dict[str, Build]:
    if not path.exists():
        return {}
    saved = json.loads(path.read_text())
    return {name: Build(**build) for name, build in saved.items()}


def save(path: Path, builds: Mapping[str, Build]) -> None:
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps({name: asdict(b) for name, b in builds.items()}))
    os.replace(scratch, path)


def usable(build: Build | None, now: float) -> Build | None:
    """The build, unless its image is gone or about to expire."""
    return build if build is not None and now - build.taken < EXPIRES_AFTER else None


def due(build: Build, now: float) -> bool:
    """Whether the image is old enough that the next run should rebuild it."""
    return now - build.taken > RENEW_AFTER


def read_by_build(changes: Mapping[str, str], inputs: frozenset[str]) -> list[str]:
    """The changed paths the build reads: a change to one needs the builder, while
    every other change can go straight to a runner."""
    return [
        path
        for path, status in changes.items()
        if path in inputs
        or path in CONFIGURE_FILES
        or path.endswith(("CMakeLists.txt", ".cmake"))
        or path.startswith(BUILD_DIRS)
        or (status == "A" and path.startswith(SOURCE_DIRS))
    ]


def might_affect_build(changes: Mapping[str, str]) -> bool:
    """Conservative check before ninja's build inputs exist, used to decide whether a
    cold build can build the upstream merge-base directly and share it across the
    workspace."""
    return any(
        path in CONFIGURE_FILES
        or path.endswith(MAYBE_BUILD_EXTS)
        or path.startswith(MAYBE_BUILD_DIRS)
        for path in changes
    )
