"""The builder: a bursting 64-core VM sandbox with no GPU. It checks out a commit,
builds it incrementally and saves the whole machine as the next build image."""

import argparse
import ast
import contextlib
import fcntl
import os
import re
import runpy
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator, Mapping
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple, TextIO

import modal

from tools.ptcloud import lineage, recipe, sync
from tools.ptcloud.common import count, git, Killed, ptcloud_dir, user_tag
from tools.ptcloud.logger import detail_level, log, VERBATIM
from tools.ptcloud.run import build_arch, check_archs, hourly_rate, MAX_GIB, Resources


# Builders are the sandboxes of this Modal app, so Modal's billing report shows what
# builds cost, apart from runs and tests; a sandbox's user tag says who built
APP = "ptcloud-pytorch-build"
# Where CI's images are pulled from. Only main's and the releases' builds go to the
# first: a pull request can write the second, which had every build before
TRUSTED = "ghcr.io/pytorch/trusted/ci-image"
REGISTRY = "ghcr.io/pytorch/ci-image"
# What docker-builds.yml says at a commit whose CI sent its images to REGISTRY
SENT_TO_REGISTRY = f"GHCR_REPOSITORY: {REGISTRY}\n"
# CI's main image for each CUDA version: Ubuntu jammy, cuDNN 9 and gcc11, which
# .ci/docker/build.sh names py3 for some CUDA versions and py3.11 for others
CI_IMAGE_NAME = re.compile(
    r"(pytorch-linux-jammy-cuda(\d+\.\d+)-cudnn9-py3(?:\.11)?-gcc11)(?![\w.-])"
)
# What ptcloud reads of CI, as the upstream commit a branch is based on has it
CI_FILES = (
    ".github/workflows/docker-builds.yml",
    ".ci/docker/build.sh",
    ".ci/docker/requirements-ci.txt",
    ".ci/docker/common/install_python.sh",
    ".github/scripts/generate_binary_build_matrix.py",
    ".ci/wheel",
)
# Modal bills max(request, actual) per second: request little and burst to
# recipe.MAX_JOBS / MAX_GIB, so single-threaded phases don't bill peak rates
BUILDER_CORES = 8
BUILDER_GIB = 32
INCR_CORES = 4
INCR_GIB = 8
BUILDER_TIMEOUT = 4 * 3600  # caps a stuck cold build
SNAPSHOT_TIMEOUT = 30 * 60
BUILDER_IDLE = SNAPSHOT_TIMEOUT  # caps a killed ptcloud's builder, never a snapshot
# Shared across every builder in the workspace, at recipe.CACHE_MOUNT
CACHE_VOLUME = "ptcloud-pytorch-ccache"


class CIImage(NamedTuple):
    name: str  # of its tags, without the .ci/docker hash they end with
    python: str  # the Python CI installs in it
    archs: str  # what PyTorch's wheel for its CUDA version is built for


class CI(NamedTuple):
    """What CI says of its images at the upstream commit a branch is based on. An
    edit of yours to the files it comes from changes none of it."""

    base: str  # that commit
    root: Path  # where its CI_FILES are extracted
    registry: str  # where its images are pulled from
    images: dict[str, CIImage]  # by CUDA version, oldest first
    pythons: list[str]  # those PyTorch ships wheels for, free-threaded ones included
    stable_cuda: str  # the CUDA version of PyTorch's default wheel


class Usage(NamedTuple):
    cpu_seconds: float = 0.0
    gib_seconds: float = 0.0


@contextlib.contextmanager
def locked(root: Path) -> Iterator[Path]:
    """For the block, one sync and build at a time per worktree. It gets builds/ for
    their files: all there but the records is theirs, and is removed before the block
    and after it. What a killed run left, a lock of git's too, would be in the way."""
    with (root / "lock").open("w") as lock:
        busy = False
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            busy = True
        if busy:  # outside except, so killable() can still interrupt the wait
            log.info("waiting for another ptcloud run in this worktree")
            fcntl.flock(lock, fcntl.LOCK_EX)
        builds = root / "builds"
        builds.mkdir(exist_ok=True)

        def clear() -> None:
            for path in builds.glob("*"):
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                elif path.suffix not in (".gz", ".log"):  # <key>.json.gz, <key>.log
                    path.unlink(missing_ok=True)

        clear()
        try:
            yield builds
        finally:
            clear()


def ci_python(script: str, name: str) -> str:
    """The Python CI puts in one of its images, read from .ci/docker/build.sh's text."""
    pattern = rf"^\s*{re.escape(name)}\)$(.*?)^\s*;;$"  # the image's case
    case = re.search(pattern, script, re.MULTILINE | re.DOTALL)
    version = case and re.search(r"ANACONDA_PYTHON_VERSION=(\S+)", case[1])
    if not version:
        log.error("no Python for %s in .ci/docker/build.sh", name)
        sys.exit(1)
    return version[1]


def facts(base: str, scratch: Path) -> CI:
    """What CI says at the commit, read from its CI_FILES alone: they are extracted
    to scratch/ci, and nothing comes from your worktree's. The images are those for a
    CUDA version with an official arch list."""
    root, tar = scratch / "ci", scratch / "ci.tar"
    root.mkdir()
    sync.archive(base, list(CI_FILES), tar)
    unpack = ["tar", "-xf", str(tar), "-C", str(root)]
    unpacked = subprocess.run(unpack, capture_output=True, text=True)
    if unpacked.returncode != 0:
        log.error("cannot unpack CI's files: %s", unpacked.stderr.strip())
        sys.exit(1)
    workflow = (root / ".github/workflows/docker-builds.yml").read_text()
    script = (root / ".ci/docker/build.sh").read_text()
    # build_env_setup.py reads PYTORCH_BUILD_VERSION from os.environ; ignore the shell's
    saved = os.environ.pop("PYTORCH_BUILD_VERSION", None)
    try:
        # It puts its own .ci/wheel first on the import path, for what it imports
        setup = runpy.run_path(str(root / ".ci/wheel/linux/build_env_setup.py"))
        official = setup["TORCH_CUDA_ARCH_LIST_TABLE"]
        found = CI_IMAGE_NAME.findall(workflow)
        names = {cuda: name for name, cuda in found if cuda in official}
        images: dict[str, CIImage] = {}
        for cuda in sorted(names, key=lambda v: [int(part) for part in v.split(".")]):
            name, archs = names[cuda], setup["torch_cuda_arch_list"](cuda, "x86_64")
            images[cuda] = CIImage(name, ci_python(script, name), archs)
    finally:
        if saved is not None:
            os.environ["PYTORCH_BUILD_VERSION"] = saved
    registry = REGISTRY if SENT_TO_REGISTRY in workflow else TRUSTED
    # Read, not imported: the matrix script checks much of the tree as it loads
    matrix = root / ".github/scripts/generate_binary_build_matrix.py"
    try:
        assigned = {
            node.targets[0].id: node.value
            for node in ast.parse(matrix.read_text()).body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        }
        stable = ast.literal_eval(assigned["CUDA_STABLE"])
        pythons = list(ast.literal_eval(assigned["FULL_PYTHON_VERSIONS"]))
    except (KeyError, SyntaxError, TypeError, ValueError):
        log.error("no CUDA_STABLE and FULL_PYTHON_VERSIONS to read in %s", matrix)
        sys.exit(1)
    return CI(base, root, registry, images, pythons, stable)


def default_config(
    ci: CI, cuda: str, gpu: str | None, user: Mapping[str, str]
) -> dict[str, str]:
    """Default build variables: CPU-only without --gpu (unless your own ask for
    CUDA), single-arch for the requested GPU, and CI's CUDA 13 FBGEMM setting."""
    if gpu is None:
        if user.get("USE_CUDA") != "1" and "TORCH_CUDA_ARCH_LIST" not in user:
            return {"USE_CUDA": "0"}
        config = {"USE_CUDA": "1", "TORCH_CUDA_ARCH_LIST": ci.images[cuda].archs}
    else:
        config = {"TORCH_CUDA_ARCH_LIST": build_arch(gpu)}
    if cuda.startswith("13."):
        config["USE_FBGEMM"] = "0"
    return config


def run(
    builder: modal.Sandbox,
    step: recipe.Step,
    log_file: TextIO,
    env: dict[str, str] | None = None,
) -> None:
    """Write the step's output to the build log and echo it on stderr at
    the run's detail level. A failure logs an error and exits."""
    log.debug("builder: %s", step.command)
    process = builder.exec(*step.shell(), workdir=step.workdir, env=env, bufsize=1)
    level = detail_level.get()
    for line in process.stdout:  # by line
        log_file.write(line)
        log.log(level, line.removesuffix("\n"), extra=VERBATIM)
    if process.wait() != 0:
        log.error("builder: %s failed; full log in %s", step.command, log_file.name)
        sys.exit(1)


def _read_vm_stats(builder: modal.Sandbox) -> tuple[float, float]:
    """The CPU seconds that a builder has used, and the GiB that its VM has grown to, which
    is about twice what it needed at most: a VM has no cgroup that counts that."""
    try:
        text = builder.exec("cat", "/proc/stat", "/proc/meminfo").stdout.read()
        said = dict(line.split(maxsplit=1) for line in text.splitlines())
        user, nice, system, _, _, irq, softirq, *_ = map(int, said["cpu"].split())
        gib = int(said["MemTotal:"].split()[0]) / 1024**2
        return (user + nice + system + irq + softirq) / 100, gib
    except Exception as error:
        log.debug("builder: could not read VM stats: %s", error)
        return 0.0, 0.0


def build(
    start: modal.Image,
    bundle: Path,
    config: dict[str, str],
    output: TextIO,
    changes: Mapping[str, str] | None,
) -> tuple[str, Usage, frozenset[str]]:
    """Build the bundle's commit on a builder booted from `start`: the image's id, the
    builder's estimated usage, and the files the build read. What the builder prints goes
    to `output`. `changes` since the build that `start` has: None for a new lineage."""
    clone = changes is None
    cores = BUILDER_CORES if clone else INCR_CORES
    gib = BUILDER_GIB if clone else INCR_GIB
    # All that can fail without a builder comes before there is one to pay for
    script, inputs = bundle.with_name("inputs.py"), bundle.with_name("build.inputs")
    how = recipe.plan(config, changes, bundle=bundle, script=script, inputs=inputs)
    script.write_bytes(recipe.HELPER)  # the bytes that the lineage's key has
    ceiling = recipe.MAX_JOBS
    log.debug("builder: vm, %d-%d cores, %d-%d GiB", cores, ceiling, gib, MAX_GIB)
    cache = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True, version=2)
    builder = modal.Sandbox.create(
        app=modal.App.lookup(APP, create_if_missing=True),
        image=start,
        runtime="vm",
        cpu=(cores, ceiling),
        memory=(gib * 1024, MAX_GIB * 1024),
        timeout=BUILDER_TIMEOUT,
        idle_timeout=BUILDER_IDLE,
        volumes={recipe.CACHE_MOUNT: cache},
        tags=user_tag(),
    )
    try:  # at once: whatever happens from here on, the builder is terminated
        began = time.monotonic()  # Modal bills it from about now until then
        log.debug("builder: sandbox %s", builder.object_id)
        fs = builder.filesystem
        fs.copy_from_local(bundle, str(bundle))  # same paths as yours
        fs.copy_from_local(script, str(script))
        if clone:
            # Prune cache entries as old as an image gets, in the background while the
            # build runs; update-mtime keeps hot entries fresh
            builder.exec(
                "find",
                recipe.CACHE_MOUNT,
                "-type",
                "f",
                "-mmin",
                f"+{lineage.TTL // 60}",
                "-delete",
            )
        for step in how.steps:
            run(builder, step, output, how.env)
        fs.copy_to_local(str(inputs), inputs)
        run(builder, how.cleanup, output)
        log.info("builder: saving the build image")
        image = builder.snapshot_filesystem(timeout=SNAPSHOT_TIMEOUT, ttl=lineage.TTL)
        # After the image is taken: nothing that this runs can end up in it
        cpu_used, peak_gib = _read_vm_stats(builder)
    finally:
        # Save the cache's new entries, also of a build that failed, but not once killed:
        # a SIGKILL may follow. Nest terminate so a second Ctrl-C during sync still shuts
        # down the builder
        try:
            if not isinstance(sys.exception(), Killed):
                with contextlib.suppress(Exception):
                    builder.exec("sync", recipe.CACHE_MOUNT).wait()
        finally:
            builder.terminate()
    seconds = time.monotonic() - began
    usage = Usage(max(cores * seconds, cpu_used), max(gib, peak_gib * 0.5) * seconds)
    return image.object_id, usage, frozenset(inputs.read_text().splitlines())


def image_for(
    workspace: str | None,
    commit: str,
    scratch: Path,
    ci: CI,
    cuda: str,
    python: str | None,
    config: dict[str, str],
    force: bool,
) -> tuple[lineage.Build, Usage, str]:
    """The build image to run the commit on, the builder's resource usage (zero for a
    reused build), and what its tests' times go by. Python None is CI's image's own."""
    ci_image = ci.images[cuda]
    python = python or ci_image.python
    # What sets a toolchain apart, wherever its image is pulled from
    named = f"{ci_image.name}+python{python}"
    times_key = lineage.key(named, config)
    # No other Modal workspace has this one's build images
    key = lineage.key(f"{workspace}:{ci.registry}:{named}", config, recipe.DIGEST)
    record = ptcloud_dir("builds") / f"{key}.json.gz"
    last = lineage.read(record)
    now = time.time()
    head = git("rev-parse", f"{commit}^")  # the snapshot's parent
    log.debug("snapshot %.7s on HEAD %.7s", commit, head)
    why, changes = "", None
    if last is None:
        why = "no build image for this build config"
    elif force:
        why = "forced by --build-force"
    elif now - last.started >= lineage.RENEW_AFTER:
        days = int((now - last.started) // (24 * 3600))
        why = f"last cold build was {days} days ago"
    elif not sync.has_commit(last.commit):  # only the last commit sent has a ref
        why = "git pruned the commit of the last build"
    if last is None or why:
        log.warning("building cold pytorch: %s", why)
        # CI publishes its images for main's .ci/docker, not for your edits to it
        tree = git("rev-parse", f"{ci.base}:.ci/docker")
        told = ci.registry, ci_image.name, ci_image.python, python, tree
        start, ref = recipe.toolchain(*told, ci.root / ".ci/docker")
        since, started = ci.base, now
    else:
        # In use: cleaners of /tmp delete files by when they were last written
        record.touch()
        changes = sync.diff(last.commit, commit)
        used = lineage.read_by_build(changes, last.inputs, config)
        if not used:
            some = count(len(changes), "changed file")
            reason = f"build not affected by {some}"
            reason = reason if changes else "no changes since last build"
            log.log(detail_level.get(), "not building pytorch: %s", reason)
            return last, Usage(), times_key
        more = f" and {len(used) - 1} more" if len(used) > 1 else ""
        log.info("building pytorch: build affected by %s%s", used[0], more)
        start, ref = modal.Image.from_id(last.image_id), last.base
        since, started = last.commit, last.started

    sent, bundle = sync.bundle(commit, since, scratch)
    with open(record.with_name(f"{key}.log"), "w") as output:
        # Which build it is: its name is a hash
        settings = [f"{name}={value}" for name, value in config.items()]
        print(named, *settings, file=output, flush=True)
        try:
            image_id, usage, inputs = build(start, bundle, config, output, changes)
        except modal.exception.ImageBuildError as error:  # only a cold build has layers
            log.error("%s", error)
            wait = "wait for its docker-builds workflow or rebase onto viable/strict"
            log.error("if CI has yet to push %s, %s", ref, wait)
            sys.exit(1)
    # The record follows its image: a build that fails leaves the last one whole
    built = lineage.Build(image_id, sent, started, inputs, ref)
    # You may have deleted its directory meanwhile
    lineage.write(ptcloud_dir("builds") / record.name, built)
    log.debug("saved build image %s", image_id)
    return built, usage, times_key


def images(
    options: argparse.Namespace,
    workspace: str | None,
    commit: str,
    scratch: Path,
    targets: Iterable[Resources],
) -> Iterator[tuple[lineage.Build, Usage, str]]:
    """Check --build-cuda, --python-version and every target against what CI says at the
    upstream commit that the snapshot is based on, before any build. Then what image_for
    says of each target, as it is asked for."""
    ci = facts(sync.merge_base(commit), scratch)
    user_config = options.build_env
    cuda, python = options.build_cuda, options.python_version
    cuda = ci.stable_cuda if cuda is None else cuda
    if cuda not in ci.images:
        has = cuda, ci.base, ", ".join(ci.images)
        log.error("no CI image for --build-cuda %s at %.7s, which has %s", *has)
        sys.exit(1)
    if python is not None and python not in ci.pythons:
        has = python, ci.base, ", ".join(ci.pythons)
        log.error("no --python-version %s at %.7s, which has %s", *has)
        sys.exit(1)
    configs = []
    for resources in targets:
        gpu = resources.gpu
        config = {**default_config(ci, cuda, gpu, user_config), **user_config}
        if gpu is not None:
            if "TORCH_CUDA_ARCH_LIST" not in user_config:
                check_archs(gpu, ci.images[cuda].archs)
            if config.get("USE_CUDA") != "0" and "TORCH_CUDA_ARCH_LIST" in config:
                check_archs(gpu, config["TORCH_CUDA_ARCH_LIST"])
        configs.append(config)
    told = workspace, commit, scratch, ci, cuda, python
    return (image_for(*told, config, options.build_force) for config in configs)


def hint(error: modal.exception.Error) -> None:
    """Say what to do if the error is that Modal lacks a build image: ptcloud asks for no
    other image by its id."""
    # NOT_FOUND and FAILED_PRECONDITION in its SDK's terms: Modal's servers use both
    unknown = modal.exception.NotFoundError, modal.exception.ConflictError
    if isinstance(error, unknown) and re.search(r"\bim-\w", str(error)):
        log.error("the build image is gone: pass --build-force to build a new one")


def cost(usage: Usage, rates: Mapping[str, Decimal]) -> Decimal:
    """Estimated dollar cost of a builder's CPU and memory usage at sandbox rates."""
    core_rate = hourly_rate(Resources(None, 1, 0), rates)
    gib_rate = hourly_rate(Resources(None, 0, 1024), rates)
    return (
        Decimal(str(usage.cpu_seconds)) * core_rate
        + Decimal(str(usage.gib_seconds)) * gib_rate
    ) / Decimal(3600)
