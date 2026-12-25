"""Which build image a run starts from: ramjet's directory keeps the newest one of each
lineage in builds/<key>.json.gz. Each build starts from the one before it and recompiles
only what changed. A record is written once its image exists."""

import gzip
import hashlib
import json
import os
import re
import sys
import zlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tools.ramjet.logger import log
from tools.ramjet.recipe import runtime_files, STAGE2_DIRS


TTL = 30 * 24 * 3600  # Modal's default snapshot retention: 30 days
RENEW_AFTER = 25 * 24 * 3600  # older images are rebuilt so the lineage outlives the TTL
EXPIRES_AFTER = TTL - 3600  # an hour of margin for the sandbox that boots from it

# Read by pip, by CMake's configure step or by the builder's other steps in
# recipe.py, rather than by ninja: with recipe.runtime_files
CONFIGURE_FILES = {
    ".gitmodules",
    "pyproject.toml",
    "setup.py",
    "version.txt",
    "requirements-build.txt",
    "tools/generate_torch_version.py",
    "tools/strtobool.py",
}
# Read by the build but missing from ninja's list: submodules, which git lists as one
# path each, the version and dependencies that pip asks for, and native-AOT stage 2
BUILD_DIRS = ("third_party/", "tools/metadata/", *STAGE2_DIRS)
# CMake's globs only find a new source here when it reconfigures
SOURCE_DIRS = ("aten/", "c10/", "caffe2/", "functorch/csrc/", "torch/csrc/")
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
    # What a record adds for the next build
    inputs: frozenset[str] = frozenset()  # the repository files the build read
    base: str = ""  # the registry reference of CI's image that lineage started on


def build_config(environ: Mapping[str, str]) -> dict[str, str]:
    return {
        name: value
        for name, value in environ.items()
        if (name.startswith(CONFIG_PREFIXES) or name in CONFIG_VARS)
        and not is_secret_env(name)
    }


def key(toolchain: str, config: Mapping[str, str], recipe: str = "") -> str:
    """One lineage per toolchain, build config and recipe.DIGEST. It keeps the tag of
    CI's image it started on: CI retags its images whenever .ci/docker changes. Without
    a recipe, what the timings of a build's tests go by, which a new recipe keeps."""
    identity = json.dumps([toolchain, config, recipe], sort_keys=True)
    return hashlib.sha256(identity.encode()).hexdigest()[:16]


def read(path: Path) -> Build | None:
    """The build whose record is at path: None if there is none, or it isn't whole. One
    that is there and can't be read ends the run: it is no reason to build anew."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as error:
        log.error("cannot read the build record %s: %s", path, error)
        sys.exit(1)
    try:
        record: dict[str, Any] = json.loads(gzip.decompress(raw))
        record["inputs"] = frozenset(record["inputs"])
        return Build(**record)
    except (EOFError, KeyError, OSError, TypeError, ValueError, zlib.error):
        return None


def write(path: Path, build: Build) -> None:
    record = {**asdict(build), "inputs": sorted(build.inputs)}
    scratch = path.with_suffix(".tmp")
    scratch.write_bytes(gzip.compress(json.dumps(record).encode(), mtime=0))
    os.replace(scratch, path)


def read_by_build(
    changes: Mapping[str, str], inputs: frozenset[str], config: Mapping[str, str]
) -> list[str]:
    """The changed paths that a build with this config reads: a change to one needs
    the builder, while every other change can go straight to a runner."""
    configure = CONFIGURE_FILES | runtime_files(config)
    return [
        path
        for path, status in changes.items()
        if path in inputs
        or path in configure
        or path.endswith(("CMakeLists.txt", ".cmake"))
        or path.startswith(BUILD_DIRS)
        or (status == "A" and path.startswith(SOURCE_DIRS))
    ]
