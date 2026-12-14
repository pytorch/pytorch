"""The builder: a bursting 64-core VM sandbox with no GPU. It checks out a commit,
builds it incrementally and saves the whole machine as the next build image."""

import contextlib
import fcntl
import functools
import getpass
import gzip
import importlib.util
import io
import json
import re
import shlex
import sys
import time
import zlib
from collections.abc import Iterator, Mapping
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import NamedTuple, TextIO

import modal

from tools.ramjet import lineage
from tools.ramjet.common import git, repo_root
from tools.ramjet.logger import detail_level, log, VERBATIM
from tools.ramjet.run import build_arch, hourly_rate, MAX_CORES, MAX_GIB, Resources


# Builders are the sandboxes of this Modal app, so Modal's dashboard and billing
# report show what builds cost, apart from runs and tests; each sandbox's user tag
# splits that by who built
APP = "ramjet-build"
REGISTRY = "ghcr.io/pytorch/ci-image"
# CI's main image for each CUDA version: Ubuntu jammy, cuDNN 9 and gcc11, which
# .ci/docker/build.sh names py3 for some CUDA versions and py3.11 for others
CI_IMAGE_NAME = re.compile(
    r"(pytorch-linux-jammy-cuda(\d+\.\d+)-cudnn9-py3(?:\.11)?-gcc11)(?![\w.-])"
)
# Blobs arrive with the checkout. A restore can change inode numbers and ctimes,
# and git must not rehash every file for that. Retry transient GitHub drops
CLONE = (
    "for t in 10 20 40 0; do"
    " git clone -q --filter=blob:none --no-checkout"
    " -c core.checkStat=minimal -c core.trustctime=false"
    " https://github.com/pytorch/pytorch.git /pytorch && break;"
    " [ $t -eq 0 ] && exit 1; rm -rf /pytorch; sleep $t; done"
)
# Modal bills max(request, actual) per second. Request modest floors and burst up to
# MAX_CORES / MAX_GIB so single-threaded and network-bound phases don't bill peak rates
BUILDER_CORES = 8
BUILDER_GIB = 32
INCR_CORES = 4
INCR_GIB = 8
BUILDER_TIMEOUT = 4 * 3600  # caps a stuck cold build
SNAPSHOT_TIMEOUT = 30 * 60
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
# Shared across every builder in the workspace. Build images leave Volumes out
CACHE_VOLUME = "ramjet-ccache"
CACHE_MOUNT = "/ccache"
CACHE_PRUNE_MINUTES = 30 * 24 * 60  # matches lineage.TTL; hot hits refresh mtime
# Shared upstream base build metadata stored as gzipped JSON on a Volume (never
# modal.Dict, which unpickles cloudpickle locally)
SHARED_VOLUME = "ramjet-builds"
# The builder's own settings; unlike your build variables, they don't change the result
BUILDER_ENV = {
    "MAX_JOBS": str(MAX_CORES),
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
RUNTIMES = (
    "source .ci/pytorch/common_utils.sh && retry bash scripts/install_triton_wheel.sh"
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


class CIImage(NamedTuple):
    name: str  # without the .ci/docker hash its tags end with
    python: str  # the Python CI installs in it


class Usage(NamedTuple):
    cpu_seconds: float = 0.0
    gib_seconds: float = 0.0

    def __add__(self, other: "Usage") -> "Usage":  # type: ignore[override]
        return Usage(
            self.cpu_seconds + other.cpu_seconds,
            self.gib_seconds + other.gib_seconds,
        )


@contextlib.contextmanager
def locked(root: Path) -> Iterator[None]:
    # One sync and build at a time per worktree.
    with (root / "lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log.info("waiting for another ramjet run in this worktree")
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@functools.cache
def _load(path: str) -> ModuleType:
    """One of the repository's scripts, imported by its path."""
    spec = importlib.util.spec_from_file_location(Path(path).stem, repo_root() / path)
    if spec is None or spec.loader is None:
        log.error("cannot load %s", path)
        sys.exit(1)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ci_python(script: str, name: str) -> str:
    """The Python CI puts in one of its images, read from .ci/docker/build.sh's text."""
    pattern = rf"^\s*{re.escape(name)}\)$(.*?)^\s*;;$"  # the image's case
    case = re.search(pattern, script, re.MULTILINE | re.DOTALL)
    version = case and re.search(r"ANACONDA_PYTHON_VERSION=(\S+)", case[1])
    if not version:
        log.error("no Python for %s in .ci/docker/build.sh", name)
        sys.exit(1)
    return version[1]


def ci_images() -> dict[str, CIImage]:
    """CI's image to build in for each CUDA version with an official arch list,
    oldest version first."""
    text = (repo_root() / ".github/workflows/docker-builds.yml").read_text()
    script = (repo_root() / ".ci/docker/build.sh").read_text()
    archs = _load(".ci/wheel/linux/build_env_setup.py").TORCH_CUDA_ARCH_LIST_TABLE
    names = {cuda: name for name, cuda in CI_IMAGE_NAME.findall(text) if cuda in archs}
    images: dict[str, CIImage] = {}
    for cuda in sorted(names, key=lambda v: [int(part) for part in v.split(".")]):
        name = names[cuda]
        images[cuda] = CIImage(f"{REGISTRY}:{name}", ci_python(script, name))
    return images


def python_versions() -> list[str]:
    """The Python versions PyTorch ships wheels for, free-threaded ones included."""
    matrix = _load(".github/scripts/generate_binary_build_matrix.py")
    return matrix.FULL_PYTHON_VERSIONS


def stable_cuda() -> str:
    """The CUDA version of PyTorch's default wheel."""
    return _load(".github/scripts/generate_binary_build_matrix.py").CUDA_STABLE


def official_archs(cuda: str) -> str:
    """The official wheel arch list for this CUDA version."""
    setup = _load(".ci/wheel/linux/build_env_setup.py")
    return setup.torch_cuda_arch_list(cuda, "x86_64")


def default_config(
    cuda: str,
    gpu: str | None = None,
    user_config: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Default build variables: CPU-only without --gpu (unless user_config asks for
    CUDA), single-arch for the requested GPU, and CI's CUDA 13 FBGEMM setting."""
    user = user_config or {}
    if gpu is None:
        if user.get("USE_CUDA") != "1" and "TORCH_CUDA_ARCH_LIST" not in user:
            return {"USE_CUDA": "0"}
        config = {"USE_CUDA": "1", "TORCH_CUDA_ARCH_LIST": official_archs(cuda)}
    else:
        config = {"TORCH_CUDA_ARCH_LIST": build_arch(gpu)}
    if cuda.startswith("13."):
        config["USE_FBGEMM"] = "0"
    return config


def toolchain_id(image: CIImage, python: str) -> str:
    """What sets a lineage's toolchain apart: CI's image, and the Python installed
    in it when that isn't the image's own."""
    return image.name if python == image.python else f"{image.name}+python{python}"


def _with_python(image: modal.Image, python: str) -> modal.Image:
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
        context_dir=repo_root() / ".ci/docker",
    )


def toolchain(commit: str, image: CIImage, python: str) -> modal.Image:
    """CI's image at this commit, with the Python to build with: its tags are keyed
    by the .ci/docker tree hash."""
    ref = f"{image.name}-{git('rev-parse', f'{commit}:.ci/docker')}"
    built = modal.Image.from_registry(ref)
    if python != image.python:
        built = _with_python(built, python)
    # /opt/cache/bin holds CI's sccache wrappers; modern ccache with remote-only
    # storage on a shared Modal Volume replaces them, and lld replaces ld.bfd
    install = (
        f"curl -fsSL {CCACHE_URL} -o /tmp/ccache.tar.xz"
        f" && echo '{CCACHE_SHA256}  /tmp/ccache.tar.xz' | sha256sum -c -"
        " && tar -xJf /tmp/ccache.tar.xz --strip-components=1 -C /usr/local/bin"
        f" ccache-{CCACHE_VERSION}-linux-x86_64/ccache"
        " && rm -rf /tmp/ccache.tar.xz /opt/cache/bin"
    )
    return built.apt_install("lld").run_commands(install)


class Shared(NamedTuple):
    entry: tuple[lineage.Build, str] | None
    ok: bool = True


def load_shared(key: str, now: float) -> Shared:
    """The workspace's newest upstream base build for this key, if usable.
    `ok` is False on transient read failures so callers don't overwrite a newer entry."""
    try:
        vol = modal.Volume.from_name(SHARED_VOLUME, create_if_missing=True, version=2)
        raw = b"".join(vol.read_file(f"{key}.json.gz"))
    except FileNotFoundError:
        return Shared(None)
    except (modal.exception.Error, OSError) as error:
        log.debug("could not load shared base build: %s", error)
        return Shared(None, ok=False)
    try:
        entry = json.loads(gzip.decompress(raw))
        image_id, commit, inputs = entry["image_id"], entry["commit"], entry["inputs"]
        taken = entry["taken"]
        texts = all(isinstance(text, str) for text in (image_id, commit, inputs))
        if not texts or type(taken) not in (int, float):
            return Shared(None)
    except (EOFError, KeyError, OSError, TypeError, ValueError, zlib.error) as error:
        log.debug("ignoring malformed shared base build: %s", error)
        return Shared(None)
    found = lineage.usable(lineage.Build(image_id, commit, float(taken)), now)
    return Shared((found, inputs)) if found is not None else Shared(None)


def save_shared(key: str, built: lineage.Build, inputs: Path) -> None:
    """Share an upstream base build across the workspace as JSON on a Volume."""
    try:
        payload = gzip.compress(
            json.dumps(
                {
                    "image_id": built.image_id,
                    "commit": built.commit,
                    "taken": built.taken,
                    "inputs": inputs.read_text(),
                }
            ).encode()
        )
        vol = modal.Volume.from_name(SHARED_VOLUME, create_if_missing=True, version=2)
        with vol.batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(payload), f"{key}.json.gz")
    except (modal.exception.Error, OSError) as error:
        log.debug("could not share base build: %s", error)


def run(
    builder: modal.Sandbox,
    command: str,
    log_file: TextIO,
    env: dict[str, str] | None = None,
    workdir: str = "/pytorch",
) -> None:
    """Write the command's output to the build log and echo it on stderr at
    the run's detail level. A failure logs an error and exits."""
    log.debug("builder: %s", command)
    shell = ["bash", "-c", f"exec 2>&1; {command}"]  # the log gets stderr too
    process = builder.exec(*shell, workdir=workdir, env=env, bufsize=1)  # by line
    level = detail_level.get()
    for line in process.stdout:
        log_file.write(line)
        log.log(level, line.removesuffix("\n"), extra=VERBATIM)
    if process.wait() != 0:
        log.error("builder: %s failed; full log in %s", command, log_file.name)
        sys.exit(1)


def _read_vm_stats(builder: modal.Sandbox) -> tuple[float, float]:
    """Read cumulative VM CPU seconds and peak/allocated GiB independently."""
    cmd = (
        "import os; cpu = mem = -1.0\n"
        "try:\n"
        " p = list(map(int, open('/proc/stat').readline().split()[1:]))\n"
        " cpu = (p[0] + p[1] + p[2] + p[5] + p[6]) / os.sysconf('SC_CLK_TCK')\n"
        "except Exception: pass\n"
        "for path in ("
        "'/sys/fs/cgroup/memory.peak',"
        "'/sys/fs/cgroup/memory/memory.max_usage_in_bytes'"
        "):\n"
        " try:\n"
        "  mem = int(open(path).read()) / 1024**3; break\n"
        " except Exception: pass\n"
        "if mem < 0:\n"
        " try:\n"
        "  for line in open('/proc/meminfo'):\n"
        "   if line.startswith('MemTotal:'):\n"
        "    mem = int(line.split()[1]) / 1024**2; break\n"
        " except Exception: pass\n"
        "print(f'{cpu} {mem}')"
    )
    try:
        proc = builder.exec("python3", "-c", cmd)
        out = "".join(proc.stdout).strip()
        if proc.wait() == 0 and out:
            cpu_used, peak_gib = map(float, out.split())
            if cpu_used < 0:
                log.debug("builder: /proc/stat unavailable for cost estimate")
                cpu_used = 0.0
            if peak_gib < 0:
                log.debug("builder: memory.peak unavailable for cost estimate")
                peak_gib = 0.0
            return cpu_used, peak_gib
    except Exception as error:
        log.debug("builder: could not read VM stats: %s", error)
    return 0.0, 0.0


def build(
    start: modal.Image,
    bundle: Path | None,
    config: dict[str, str],
    inputs: Path,
    clone: bool,
    *,
    target: str | None = None,
    ensure_commit: str | None = None,
    changes: Mapping[str, str] | None = None,
    prune: bool = False,
) -> tuple[str, Usage]:
    """Build a commit on a builder booted from `start`, and return the id of the
    image that holds the result, and the builder's estimated resource usage. `clone`
    starts a new lineage: the builder clones pytorch/pytorch first. If `bundle` is
    None, `target` is fetched directly from origin."""
    cores = BUILDER_CORES if clone else INCR_CORES
    gib = BUILDER_GIB if clone else INCR_GIB
    log.debug("builder: vm, %d-%d cores, %d-%d GiB", cores, MAX_CORES, gib, MAX_GIB)
    cache = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True, version=2)
    builder = modal.Sandbox.create(
        app=modal.App.lookup(APP, create_if_missing=True),
        image=start,
        runtime="vm",
        cpu=(cores, MAX_CORES),
        memory=(gib * 1024, MAX_GIB * 1024),
        timeout=BUILDER_TIMEOUT,
        volumes={CACHE_MOUNT: cache},
        tags={"user": getpass.getuser()},
    )
    began = time.monotonic()  # Modal bills it from about now until it is terminated
    log.debug("builder: sandbox %s", builder.object_id)
    env = {**BUILDER_ENV, **config}
    script = inputs.with_name("inputs.py")
    full = clone or changes is None
    changed = changes or {}
    submodules = (
        full
        or ".gitmodules" in changed
        or any(p.startswith("third_party/") for p in changed)
    )
    build_reqs = full or "requirements-build.txt" in changed
    runtimes = full or any(p in lineage.RUNTIME_FILES for p in changed)
    stage2 = config.get("USE_CUDA") != "0" and (
        runtimes
        or "aten/src/ATen/native/native_functions.yaml" in changed
        or any(p.startswith((*lineage.STAGE2_DIRS, "torchgen/")) for p in changed)
    )
    compileall = full or any(
        p.startswith("torch/") and p.endswith(".py") for p in changed
    )
    steps: list[str] = []
    if ensure_commit is not None:
        ref = shlex.quote(ensure_commit)
        steps.append(
            f"git cat-file -e {ref}^{{commit}} 2>/dev/null || git fetch -q origin {ref}"
        )
    if bundle is not None:
        steps.append(f"git fetch -q {shlex.quote(str(bundle))} refs/worktree/ramjet")
    else:
        steps.append(f"git fetch -q origin {shlex.quote(target or 'HEAD')}")
    if not clone:
        # Drop removed submodule dirs git checkout cannot rmdir and clear stale
        # CMakeCache.txt paths into them only when .gitmodules actually changed;
        # compiled objects in build/ stay intact
        steps.append(
            "prev=$(git rev-parse HEAD)"
            " && git checkout -q --force --detach FETCH_HEAD"
            ' && (git diff --quiet "$prev" HEAD -- .gitmodules'
            " || (git clean -q -ffd third_party && rm -f build/CMakeCache.txt))"
        )
    else:
        steps.append("git checkout -q --force --detach FETCH_HEAD")
    if submodules:
        steps.extend([SUBMODULES, NESTED_SUBMODULES])
    if build_reqs:
        steps.append("pip install -q -r requirements-build.txt")
    steps.append(PIP_BUILD)
    if runtimes:
        steps.append(RUNTIMES)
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
    # Saves the cache's new entries now rather than at shutdown; failing only
    # loses them
    steps.append(f"sync {CACHE_MOUNT} || true")
    try:
        fs = builder.filesystem
        if bundle is not None:
            fs.copy_from_local(bundle, str(bundle))  # same paths as yours
        fs.copy_from_local(Path(__file__).with_name("inputs.py"), str(script))
        if clone or prune:
            # Prune cache entries untouched for 30 days in the background while the
            # build runs; update-mtime keeps hot entries fresh
            builder.exec(
                "find",
                CACHE_MOUNT,
                "-type",
                "f",
                "-mmin",
                f"+{CACHE_PRUNE_MINUTES}",
                "-delete",
            )
        with open(inputs.with_name("build.log"), "w") as log_file:
            if clone:
                run(builder, CLONE, log_file, env, workdir="/")
            for step in steps:
                run(builder, step, log_file, env)
            fs.copy_to_local(str(inputs), inputs)
            # Your files stay out of the image
            run(builder, f"rm -r {shlex.quote(str(inputs.parent))}", log_file)
        cpu_used, peak_gib = _read_vm_stats(builder)
        log.info("builder: saving the build image")
        image = builder.snapshot_filesystem(timeout=SNAPSHOT_TIMEOUT, ttl=lineage.TTL)
    finally:
        # Flush compiled objects even on failure; nest terminate so a second Ctrl-C
        # during sync still shuts down the builder
        try:
            with contextlib.suppress(Exception):
                builder.exec("sync", CACHE_MOUNT).wait()
        finally:
            builder.terminate()
    seconds = time.monotonic() - began
    return image.object_id, Usage(
        max(cores * seconds, cpu_used),
        max(gib, peak_gib * 0.5) * seconds,
    )


def cost(usage: Usage, rates: Mapping[str, Decimal]) -> Decimal:
    """Estimated dollar cost of a builder's CPU and memory usage at sandbox rates."""
    core_rate = hourly_rate(Resources(None, 1, 0), rates)
    gib_rate = hourly_rate(Resources(None, 0, 1024), rates)
    return (
        Decimal(str(usage.cpu_seconds)) * core_rate
        + Decimal(str(usage.gib_seconds)) * gib_rate
    ) / Decimal(3600)
