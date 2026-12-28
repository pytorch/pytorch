"""Runners: a sandbox with the GPUs, cores and memory you ask for, booted from the
build image. One stays warm per size, so the next run skips the start and gets only
the files that changed."""

import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import sys
import time
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any, NamedTuple

import modal

from tools.ptcloud import sync
from tools.ptcloud.common import ptcloud_dir, repo_root, user_tag
from tools.ptcloud.lineage import Build
from tools.ptcloud.logger import bold, dim, log, magenta


# Runners are the sandboxes of this Modal app, tagged with their user as builders are
APP = "ptcloud-pytorch-run"
# A warm runner stops after this many idle seconds, or once idling has cost
# IDLE_BUDGET dollars, whichever comes first: the budget binds above $30/h
IDLE_MAX_SECONDS = 5 * 60
IDLE_BUDGET = Decimal("2.50")
# Modal's largest sandbox, and the longest one lives
MAX_CORES = 64
MAX_GIB = 336
MAX_SECONDS = 24 * 3600
COMMAND_TIMEOUT = 4 * 3600  # caps a stuck command
TIMED_OUT = 124  # ptcloud's exit code then, as timeout(1) has it
# A runner's resources unless --cpu and --memory say otherwise: CORES_PER_GPU per
# GPU, or as many without one, with MIB_PER_CORE of memory each
CORES_PER_GPU = 8
MIB_PER_CORE = 8192
# --cpu's choices in cores, and --memory's in MiB, up to Modal's largest sandbox
CPU_CHOICES = [1, 2, 4, 8, 16, 32, 64]
MEMORY_CHOICES = [8192, 16384, 32768, 65536, 131072, 262144, 344064]
# What --list-warm tells of a runner, of what is noted of it
LISTED = ("sandbox", "worktree", "gpu", "cpu", "memory", "hourly_rate_usd")


class GPU(NamedTuple):
    capability: tuple[int, int]  # which Modal's API doesn't report
    max_count: int  # per sandbox
    rate_name: str  # in Modal's rate card
    memory_gib: int  # usable VRAM per GPU, for sizing concurrent test slots


# Modal's GPUs, by the names Modal takes (https://modal.com/docs/guide/gpu). Its
# guide gives no limit for RTX-PRO-6000, which gets the 8 most others have
GPUS = {
    "T4": GPU((7, 5), 8, "t4", 15),
    "L4": GPU((8, 9), 8, "l4", 23),
    "A10": GPU((8, 6), 4, "a10g", 23),
    "L40S": GPU((8, 9), 8, "l40s", 47),
    "A100": GPU((8, 0), 8, "a100_40gb", 40),
    "A100-40GB": GPU((8, 0), 8, "a100_40gb", 40),
    "A100-80GB": GPU((8, 0), 8, "a100_80gb", 80),
    "RTX-PRO-6000": GPU((12, 0), 8, "rtx6000", 96),
    "H100": GPU((9, 0), 8, "h100", 80),
    "H100!": GPU((9, 0), 8, "h100", 80),  # never H200
    "H200": GPU((9, 0), 8, "h200", 141),
    "B200": GPU((10, 0), 8, "b200", 192),
    "B200+": GPU((10, 0), 8, "b200", 192),  # B200 or B300
    "B300": GPU((10, 3), 8, "b300", 288),
}


class Resources(NamedTuple):
    """A runner's, as modal.Sandbox.create takes them."""

    gpu: str | None
    cpu: int  # physical cores
    memory: int  # MiB


def gpu_name(gpu: str) -> str:
    """The GPU in a request such as H100!:2."""
    return gpu.partition(":")[0]


def gpu_count(gpu: str | None) -> int:
    return 0 if gpu is None else int(gpu.partition(":")[2] or 1)


def build_arch(gpu: str) -> str:
    """The single TORCH_CUDA_ARCH_LIST arch to build for this GPU. B300 (sm_103)
    builds as 10.0, as PyTorch CI does, and Codegen.cmake adds sm_103f."""
    major, minor = GPUS[gpu_name(gpu)].capability
    return "10.0" if (major, minor) == (10, 3) else f"{major}.{minor}"


def resources(
    gpu: str | None,
    cpu: int | None,
    memory: int | None,
    cores_per_gpu: int = CORES_PER_GPU,
    mib_per_core: int = MIB_PER_CORE,
) -> Resources:
    """The resources --gpu, --cpu and --memory ask for, the last two by default
    sized by the GPUs, within Modal's largest sandbox."""
    cpu = cpu or min(cores_per_gpu * max(gpu_count(gpu), 1), MAX_CORES)
    memory = memory or min(mib_per_core * cpu, MAX_GIB * 1024)
    return Resources(gpu, cpu, memory)


def runs_on(capability: tuple[int, int], archs: str) -> bool:
    """Whether a build for these TORCH_CUDA_ARCH_LIST archs runs on a GPU: a cubin
    runs on its major version from its minor up, and PTX on anything from its
    version up. An arch given by name, such as Hopper, passes unjudged."""
    for arch in archs.replace(";", " ").split():
        match = re.fullmatch(r"(\d+)\.(\d+)[af]?(\+PTX)?", arch)
        if match is None:
            return True
        built = (int(match[1]), int(match[2]))
        if built[0] == capability[0] and built[1] <= capability[1]:
            return True
        if match[3] and built <= capability:
            return True
    return False


def check_archs(gpu: str, archs: str) -> None:
    """Exit, before any build, if the build can't run on the GPU."""
    capability = GPUS[gpu_name(gpu)].capability
    if not runs_on(capability, archs):
        sm = "".join(map(str, capability))
        log.error("a build for %s can't run on %s, sm_%s", archs, gpu, sm)
        log.error("pick another --build-cuda or --build-env TORCH_CUDA_ARCH_LIST=...")
        sys.exit(1)


def hourly_rate(
    resources: Resources, rates: Mapping[str, Decimal], kind: str = "_sandbox"
) -> Decimal:
    """What a runner bills per hour while idle: its GPUs plus the CPU and memory it
    requested. One of test's containers bills them at a Function's rates, kind ""."""
    rate = resources.cpu * rates[f"cpu_hour_cost{kind}"]
    rate += Decimal(resources.memory) / 1024 * rates[f"mem_gib_hour_cost{kind}"]
    if resources.gpu is not None:
        gpu = GPUS[gpu_name(resources.gpu)]
        name = f"gpu_hour_cost_{gpu.rate_name}"
        if name not in rates:
            log.error("Modal's rate card has no GPU named %s", gpu.rate_name)
            sys.exit(1)
        rate += gpu_count(resources.gpu) * rates[name]
    return rate


def idle_timeout(rate: Decimal) -> int:
    return min(int(IDLE_BUDGET / rate * 3600), IDLE_MAX_SECONDS)


def start(image: Build, resources: Resources, rate: Decimal) -> modal.Sandbox:
    gpu, cpu, memory = resources
    # Modal can take 21 minutes to find a machine that is free
    log.info("starting %s sandbox", gpu or "CPU")
    sandbox = modal.Sandbox.create(
        app=modal.App.lookup(APP, create_if_missing=True),
        image=modal.Image.from_id(image.image_id),
        gpu=gpu,
        cpu=cpu,
        memory=memory,
        idle_timeout=idle_timeout(rate),
        timeout=MAX_SECONDS,
        workdir="/pytorch",
        tags=user_tag(),
    )
    log.debug("runner: sandbox %s", sandbox.object_id)
    return sandbox


def is_up(sandbox: modal.Sandbox) -> bool:
    try:
        return sandbox.poll() is None
    except modal.exception.NotFoundError:
        return False


def recall(saved: Path) -> dict[str, Any]:
    """What is noted of a warm runner: nothing if there is none, or none any more."""
    try:
        return json.loads(saved.read_text())
    except FileNotFoundError:
        return {}


def list_warm() -> list[dict[str, Any]]:
    """The warm runners that are up, of all your worktrees on this machine, with what Modal
    has measured of their cost so far: nothing yet in the first seconds."""
    listed = []
    for saved in sorted(ptcloud_dir().parent.glob("*/sandboxes/*.json")):
        if not (noted := recall(saved)):
            continue
        sandbox = modal.Sandbox.from_id(noted["sandbox"])
        if is_up(sandbox):
            stats = sandbox._experimental_stats()
            since = stats.since.astimezone().isoformat(timespec="seconds")
            cost = None if stats.cost is None else round(float(stats.cost), 2)
            told = {"started_at": since, "cost_usd": cost}
            listed.append({name: noted.get(name) for name in LISTED} | told)
    return listed


def warm(noted: Mapping[str, Any], image: Build) -> modal.Sandbox | None:
    """The runner noted if it is up on the same build image. One on an older is ended."""
    sandbox = modal.Sandbox.from_id(noted["sandbox"])  # asks Modal nothing
    if is_up(sandbox):
        if noted["image"] == image.image_id:
            return sandbox
        log.debug("warm sandbox %s has an older build", sandbox.object_id)
        sandbox.terminate()
    return None


def show(sandbox_id: str, reused: bool, resources: Resources, rate: Decimal) -> None:
    """Log the runner: what it has and costs, whether it is the warm one, and how
    to shell into it."""
    machine = "CPU"
    if resources.gpu is not None:
        name, count = gpu_name(resources.gpu), gpu_count(resources.gpu)
        machine = name if count == 1 else f"{name} × {count}"
    state = dim("(warm)" if reused else "(new)")
    cores, memory = f"{resources.cpu} cores", f"{resources.memory // 1024} GiB"
    price = magenta(f"${rate:.2f}") + "/h"
    shell = f"{dim('Shell:')} modal shell {sandbox_id}"
    facts = dim(" • ").join([f"{bold(machine)} {state}", cores, memory, price, shell])
    log.info("%s", facts)


def feed(sandbox: modal.Sandbox, file: str, command: str) -> None:
    """Run a command in the runner's /pytorch that reads this file of yours. The runner has
    it at the same path meanwhile."""
    sandbox.filesystem.copy_from_local(file, file)
    there = shlex.quote(file)
    step = f"{command} < {there} && rm {there}"
    process = sandbox.exec("bash", "-c", step, workdir="/pytorch")
    if process.wait() != 0:
        log.error("runner: %s failed: %s", command, process.stderr.read().strip())
        sys.exit(1)


def sync_files(sandbox: modal.Sandbox, synced: str, commit: str) -> None:
    """Bring the runner's /pytorch from the commit it holds to this one: rm for the
    files deleted, and a tar of those changed. No git runs in the runner."""
    changes = sync.diff(synced, commit)
    # The sandbox's own directory: feed copies a file to the same path in the runner
    own = ptcloud_dir("sandboxes") / sandbox.object_id
    gone, tar = own / "deleted", own / "changes.tar"
    own.mkdir(exist_ok=True)
    try:
        # Deletions first, in case a directory takes a file's place
        if deleted := [path for path, status in changes.items() if status == "D"]:
            gone.write_text("\0".join(deleted))  # as arguments, 64 KiB at most
            feed(sandbox, str(gone), "xargs -0 -r rm -f --")
        if changed := [path for path, status in changes.items() if status != "D"]:
            sync.archive(commit, changed, tar)
            feed(sandbox, str(tar), "tar -xf -")
    finally:
        shutil.rmtree(own, ignore_errors=True)


def execute(sandbox: modal.Sandbox, command: list[str], cwd: str) -> int:
    """Run the command, as given, in the runner's /pytorch/<cwd>, write what it
    writes to your stdout, and return its exit code. Exit if it runs out of time."""
    # In its own process group, whose leader notes its pid for Ctrl-C, then becomes the
    # command; -w waits if setsid has to fork. stderr joins stdout, in the order written
    # The pid goes in the sandbox's own directory, which the runner may not have yet
    own = shlex.quote(str(ptcloud_dir("sandboxes") / sandbox.object_id))
    leader = f'mkdir -p {own} && echo $$ > {own}/pid && exec "$@" 2>&1'
    args = ["setsid", "-w", "bash", "-c", leader, "ptcloud", *command]
    where, began = f"/pytorch/{cwd}", time.monotonic()
    process = sandbox.exec(*args, workdir=where, text=False, timeout=COMMAND_TIMEOUT)
    interrupted = False

    def interrupt() -> None:
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            # Like a terminal's Ctrl-C, interrupt the command's process group, which
            # takes the processes it started too; a warm runner stays up for the next run
            sandbox.exec("bash", "-c", f'kill -INT -- -"$(cat {own}/pid)"').wait()

    def finish() -> int:
        # Read to the end here: when Modal prints the output itself, what it hasn't
        # printed by the time the exit code arrives is lost
        for part in process.stdout:
            try:
                sys.stdout.buffer.write(part)
                sys.stdout.buffer.flush()
            except BrokenPipeError:  # what read your stdout is done, as head or tee is
                with open(os.devnull, "wb") as sink:
                    os.dup2(sink.fileno(), sys.stdout.fileno())
            else:
                continue
            interrupt()
        code = process.wait()
        # At the timeout Modal's client says -1, unless it first hears from the worker
        # that SIGKILL ended the command. No other end has a code below 0
        killed = code == 128 + signal.SIGKILL
        if code == -1 or (killed and time.monotonic() - began >= COMMAND_TIMEOUT):
            hours = COMMAND_TIMEOUT // 3600
            log.error("%s timed out after %d hours", command[0], hours)
            sys.exit(TIMED_OUT)
        return code

    try:
        return finish()
    except KeyboardInterrupt:
        log.warning("interrupting command (press Ctrl-C again to terminate sandbox)")
    interrupt()  # outside except, so killable() can still interrupt a stuck command
    return finish()


def command(
    image: Build,
    commit: str,
    resources: Resources,
    rate: Decimal,
    words: list[str],
    cwd: str,
) -> int:
    """Execute the command on the warm runner of this size or, if that is busy, on one that
    ends with it, once its files are those of the commit."""
    gpu, cpu, memory = resources
    saved = ptcloud_dir("sandboxes") / f"{gpu or 'no-gpu'}-{cpu}-{memory}.json"
    with open(saved.with_suffix(".lock"), "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            keep = True
        except BlockingIOError:
            keep = False
        # Of the warm runner: what LISTED names, its build image and the commit it holds
        noted = recall(saved)
        if not keep:
            which = f" {noted['sandbox']}" if noted else ""
            log.warning("warm sandbox%s is busy", which)
        reused = warm(noted, image) if keep and noted else None
        stays = False  # warm: only after a command that ended by itself
        runner = reused or start(image, resources, rate)
        try:  # at once, as in build.build
            show(runner.object_id, reused is not None, resources, rate)
            sync_files(runner, noted["commit"] if reused else image.commit, commit)
            if keep:
                price = round(float(rate), 2)
                noted = {"sandbox": runner.object_id, "worktree": str(repo_root())}
                noted |= {**resources._asdict(), "hourly_rate_usd": price}
                noted |= {"image": image.image_id, "commit": commit}
                fresh = saved.with_suffix(".new")  # --list-warm may read it at any time
                fresh.write_text(json.dumps(noted))
                fresh.replace(saved)
            code = execute(runner, words, cwd)
            stays = keep
        finally:
            if not stays:
                if keep:
                    saved.unlink(missing_ok=True)  # first: no other run may get it
                runner.terminate()
    log.debug("%s exited %d", words[0], code)
    return code
