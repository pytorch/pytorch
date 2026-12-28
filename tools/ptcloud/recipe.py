"""What ends up in a build image: the layers of the image a builder boots from, the
commands it runs there and their environment.

A lineage of build images belongs to one recipe: lineage.key takes DIGEST, which is
of this module and inputs.py as they run. An image or an input list that another
version of either made is never found, not even to start a build from, so an edit to
either starts every lineage anew, with a full build for each build config. What
doesn't decide an image's content belongs elsewhere.
"""

import hashlib
import shlex
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import modal


# The helper that a builder runs before its image is saved, which build.py uploads
HELPER = Path(__file__).with_name("inputs.py").read_bytes()
DIGEST = hashlib.sha256(Path(__file__).read_bytes() + b"\0" + HELPER).hexdigest()

# Blobs arrive with the checkout. A restore can change inode numbers and ctimes,
# and git must not rehash every file for that. Retry transient GitHub drops
CLONE = (
    "for t in 10 20 40 0; do"
    " git clone -q --filter=blob:none --no-checkout"
    " -c core.checkStat=minimal -c core.trustctime=false"
    " https://github.com/pytorch/pytorch.git /pytorch && break;"
    " [ $t -eq 0 ] && exit 1; rm -rf /pytorch; sleep $t; done"
)
# Parallel clones wait on the network, not cores; higher counts trip GitHub's
# anonymous rate limit from Modal's shared NAT IPs without speeding up the slowest repo
SUBMODULE_JOBS = 8
NESTED_SUBMODULE_JOBS = 4
# Modern ccache (Ubuntu jammy ships 4.5.1, which lacks remote_only, manifest merging,
# and several NVCC argument fixes)
CCACHE_VERSION = "4.11.2"
CCACHE_SHA256 = "c97655c75e1e7137d9bc9a9c854220fcbe14f1d7224c64a18c43c70195567ccb"
CCACHE_URL = (
    f"https://github.com/ccache/ccache/releases/download/v{CCACHE_VERSION}"
    f"/ccache-{CCACHE_VERSION}-linux-x86_64.tar.xz"
)
# Where a builder has the workspace's compiler cache, a Volume: build images leave
# Volumes out
CACHE_MOUNT = "/ccache"
# How many jobs a build runs: as many as the cores build.py lets a builder burst to
MAX_JOBS = 64
# The builder's own settings, the same whatever your build variables are
BUILDER_ENV = {
    "MAX_JOBS": str(MAX_JOBS),
    # 36 single-arch FlashAttention compiles fit comfortably under MAX_GIB while
    # cutting the long FlashAttention tail at the end of a cold build
    "FLASH_ATTENTION_MAX_JOBS": "36",
    # Parallel linking cuts libtorch link times from minutes to seconds and lowers peak RAM
    "CMAKE_LINKER_TYPE": "LLD",
    # update-mtime refreshes hit entries so periodic pruning only evicts cold objects
    "CCACHE_REMOTE_STORAGE": f"file:{CACHE_MOUNT}|update-mtime=true",
    # Skip local primary cache: build images already hold /pytorch/build/*.o for
    # incremental builds, and keeping a local cache bloats every snapshot by up to 5 GiB
    "CCACHE_REMOTE_ONLY": "true",
    # Not the compiler's mtime: CI rebuilds an image under the same tag, and CUDA's
    # files take the time of each build
    "CCACHE_COMPILERCHECK": "content",
    # Avoid direct-mode refusals on headers freshly written by git checkout or torchgen
    "CCACHE_SLOPPINESS": "pch_defines,time_macros,include_file_mtime,include_file_ctime",
    # Never hang or error trying to open /dev/tty on transient GitHub auth challenges
    "GIT_TERMINAL_PROMPT": "0",
    # git 2.54 and later repacks in the background after a fetch. In a shallow
    # submodule the repack rewrites the shallow file under the next fetch, which
    # dies with "shallow file has changed since we read it"; this makes fetch wait
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0": "maintenance.autoDetach",
    "GIT_CONFIG_VALUE_0": "false",
}
SUBMODULES = (
    "source .ci/pytorch/common_utils.sh"
    " && git submodule sync -q"
    f" && retry git submodule update -q --init --depth 1 --jobs {SUBMODULE_JOBS}"
)
# git submodule update --recursive recurses serially across top-level submodules;
# running each top-level submodule's nested update in parallel cuts this ~3x
NESTED_SUBMODULES = (
    "source .ci/pytorch/common_utils.sh"
    " && nested() {"
    " set -o pipefail;"
    " git submodule foreach -q"
    """ 'test -f .gitmodules && printf "%s\\0" "$displaypath" || true'"""
    f" | xargs -0 -r -P {SUBMODULE_JOBS} -I{{}} bash -c"
    ' \'git -C "$1" submodule sync -q --recursive'
    f' && git -C "$1" submodule update -q --init --recursive --depth 1 --jobs {NESTED_SUBMODULE_JOBS}\''
    " _ {};"
    " }"
    " && retry nested"
)
# Preload jemalloc like .ci/pytorch/build.sh to curb nvcc/cicc memory bloat, and log
# ccache stats so hit rates are visible in every build
PIP_BUILD = (
    "ccache -z"
    " && JEMALLOC=$(find /usr/lib* -name 'libjemalloc.so.2' 2>/dev/null | head -1)"
    ' && LD_PRELOAD="${JEMALLOC:-}" pip install -e . -v --no-build-isolation'
    " && ccache -s"
)
# CI's image has Triton only for its own Python, and no stage 2 runtimes: install
# the pinned Triton for the Python being built, and, like .ci/pytorch/build.sh, the
# CUTLASS DSL when stage 2 will run
TRITON = "bash scripts/install_triton_wheel.sh"
RUNTIMES = (
    "source .ci/pytorch/common_utils.sh && retry {triton}"
    ' && if [ "$(python tools/native_aot/build_stage2.py --print-verdict)" = RUN ];'
    " then install_cutlass_dsl; fi"
)
# Inductor's check of which CPU vector instructions the compiler can target, done
# here so the build image holds its result: a new container would otherwise repeat
# it at its first Inductor import. Failing only loses that head start
VECTOR_CHECK = (
    "python -c 'from torch._inductor import cpu_vec_isa;"
    " cpu_vec_isa.valid_vec_isa_list()' || true"
)
# Read by native-AOT stage 2, which runs after ninja
STAGE2_DIRS = ("tools/native_aot/", "torch/_native/")


def xpu(config: Mapping[str, str]) -> bool:
    """Whether the build is one for XPU: USE_XPU, unless it is one of CMake's
    false constants."""
    value = config.get("USE_XPU", "").upper()
    no = ("", "0", "OFF", "NO", "FALSE", "N", "IGNORE", "NOTFOUND")
    return value not in no and not value.endswith("-NOTFOUND")


def runtime_files(config: Mapping[str, str]) -> frozenset[str]:
    """Read by RUNTIMES (Triton wheel and CUTLASS DSL): the pins are those of the
    package the installer picks, so that a moved XPU pin rebuilds XPU images only."""
    pins = (".ci/docker/triton_version.txt", ".ci/docker/ci_commit_pins/triton.txt")
    if xpu(config):
        pins = (
            ".ci/docker/triton_xpu_version.txt",
            ".ci/docker/ci_commit_pins/triton-xpu.txt",
        )
    files = ("scripts/install_triton_wheel.sh", ".ci/pytorch/common_utils.sh")
    return frozenset({*files, *pins})


def _with_python(image: modal.Image, python: str, context: Path) -> modal.Image:
    """The image with another Python, installed the way .ci/docker/ubuntu/Dockerfile
    installs CI's: in a venv that comes first on PATH."""
    return image.dockerfile_commands(
        f"ENV PYTHON_VERSION={python.removesuffix('t')}",
        f"ENV PYTHON_FREETHREADED={'1' if python.endswith('t') else ''}",
        "ENV VENV_PATH=/opt/python-${PYTHON_VERSION}-venv",
        "ENV VIRTUAL_ENV=${VENV_PATH}",
        "ENV PATH=${VENV_PATH}/bin:$PATH",
        "COPY requirements-ci.txt /opt/requirements-ci.txt",
        "COPY common/install_python.sh install_python.sh",
        "RUN bash ./install_python.sh && rm install_python.sh /opt/requirements-ci.txt",
        context_dir=context,
    )


def toolchain(
    registry: str, name: str, own: str, python: str, tree: str, context: Path
) -> tuple[modal.Image, str]:
    """What a lineage starts on, and its registry reference: CI's image of this name
    as built from the .ci/docker tree with this hash, which its tag ends with. The
    image has the Python `own`: another to build with is installed from context,
    that .ci/docker."""
    ref = f"{registry}:{name}-{tree}"
    built = modal.Image.from_registry(ref)
    if python != own:
        built = _with_python(built, python, context)
    # /opt/cache/bin holds CI's sccache wrappers; modern ccache with remote-only
    # storage on a shared Modal Volume replaces them, and lld replaces ld.bfd
    install = (
        f"curl -fsSL {CCACHE_URL} -o /tmp/ccache.tar.xz"
        f" && echo '{CCACHE_SHA256}  /tmp/ccache.tar.xz' | sha256sum -c -"
        " && tar -xJf /tmp/ccache.tar.xz --strip-components=1 -C /usr/local/bin"
        f" ccache-{CCACHE_VERSION}-linux-x86_64/ccache"
        " && rm -rf /tmp/ccache.tar.xz /opt/cache/bin"
    )
    return built.apt_install("lld").run_commands(install), ref


class Step(NamedTuple):
    command: str
    workdir: str = "/pytorch"

    def shell(self) -> list[str]:
        return ["bash", "-c", f"exec 2>&1; {self.command}"]  # the log gets stderr too


class Plan(NamedTuple):
    env: dict[str, str]  # of every step
    steps: list[Step]  # the last one writes the list of the files the build read
    cleanup: Step  # once that list is fetched: your files stay out of the image


def plan(
    config: Mapping[str, str],
    changes: Mapping[str, str] | None,
    *,
    bundle: Path,
    script: Path,
    inputs: Path,
) -> Plan:
    """What a builder does for one build. `changes` is all that differs between the tree
    its image holds and the bundle's: the steps that they can't have changed are skipped.
    None starts a new lineage: the builder clones pytorch/pytorch first. `script` is where
    the builder has inputs.py, and `inputs` where that writes its list: both in a directory
    of your files, which cleanup removes."""
    clone = changes is None
    changed = changes or {}
    submodules = (
        clone
        or ".gitmodules" in changed
        or any(p.startswith("third_party/") for p in changed)
    )
    build_reqs = clone or "requirements-build.txt" in changed
    runtime = runtime_files(config)
    runtimes = clone or any(p in runtime for p in changed)
    stage2 = config.get("USE_CUDA") != "0" and (
        runtimes
        or "aten/src/ATen/native/native_functions.yaml" in changed
        or any(p.startswith((*STAGE2_DIRS, "torchgen/")) for p in changed)
    )
    compileall = clone or any(
        p.startswith("torch/") and p.endswith(".py") for p in changed
    )
    first = [Step(CLONE, workdir="/")] if clone else []
    steps = [f"git fetch -q {shlex.quote(str(bundle))} refs/worktree/ptcloud"]
    steps.append("git checkout -q --force --detach FETCH_HEAD")
    if ".gitmodules" in changed:
        # Drop removed submodule dirs git checkout cannot rmdir and clear stale
        # CMakeCache.txt paths into them; compiled objects in build/ stay intact
        steps.append("git clean -q -ffd third_party && rm -f build/CMakeCache.txt")
    if submodules:
        steps.extend([SUBMODULES, NESTED_SUBMODULES])
    if build_reqs:
        steps.append("pip install -q -r requirements-build.txt")
    steps.append(PIP_BUILD)
    if runtimes:
        # The installer takes any USE_XPU but an empty one for a yes
        no_xpu = "USE_XPU" in config and not xpu(config)
        triton = f"env -u USE_XPU {TRITON}" if no_xpu else TRITON
        steps.append(RUNTIMES.format(triton=triton))
    if stage2:
        steps.append("python tools/native_aot/build_stage2.py")
    if compileall:
        # Bytecode, so new runners skip compiling it; the few files written for
        # newer Pythons fail, harmlessly
        steps.append("python -m compileall -qq -j 0 torch || true")
    if clone:
        steps.append(VECTOR_CHECK)
    steps.append(
        f"python {shlex.quote(str(script))} /pytorch {shlex.quote(str(inputs))}"
    )
    env = {**BUILDER_ENV, **config}
    cleanup = Step(f"rm -r {shlex.quote(str(inputs.parent))}")
    return Plan(env, [*first, *map(Step, steps)], cleanup)
