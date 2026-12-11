"""ramjet test: run the tests under the paths you name on Modal containers, or list
the shards. Containers use Modal's native input concurrency (@modal.concurrent) so
each call runs one pytest process and idle slots immediately pull the next shard,
while @serialTest and alone files run isolated on single-input containers."""

import contextlib
import gzip
import heapq
import itertools
import json
import math
import queue as stdlib_queue
import shlex
import statistics
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

import modal

from tools.ramjet import progress, sync, times, worker
from tools.ramjet.common import count, INTERRUPTED, repo_root
from tools.ramjet.lineage import Build, is_secret_env
from tools.ramjet.logger import bold, CONTINUED, dim, log, magenta, red, RING
from tools.ramjet.run import (
    CPU_CHOICES,
    gpu_count,
    gpu_name,
    GPUS,
    MEMORY_CHOICES,
    Resources,
)
from tools.testing.discover_tests import TESTS


T = TypeVar("T")


# Default container resources unless --cpu and --memory say otherwise:
# DEFAULT_CPU_CORES without a GPU, or sized to fit the GPU's concurrent test
# processes without over-provisioning multi-GPU containers, with MIB_PER_CORE MiB
# of memory per core
DEFAULT_CPU_CORES = 8
MIB_PER_CORE = 4096
# What a container gives each concurrent test process: 3/4 procs per core and 5 GiB
# host RAM fit 6 procs in 8 cores / 32 GiB. On GPUs, common_utils.py caps each
# process's PyTorch allocator via set_per_process_memory_fraction(
# round((gb - n * 0.85) / gb / n, 2)) where 0.85 GiB is CUDA/library overhead;
# CI's T4 (2 procs) and L4/A10G (3 procs) give ~6.4 GiB/proc, so we size any GPU
# to the most processes that still grant at least PROCESS_GPU_GIB each.
# A process has THREADS threads at least, as in CI: with fewer, some tests' sums
# round differently
PROCESSES_PER_CORE = Fraction(3, 4)
PROCESS_MIB = 5 * 1024
CUDA_CONTEXT_GIB = 0.85
PROCESS_GPU_GIB = 6
THREADS = 4
# Pytest marker expression used by --no-periodic (matches @periodic and @periodic(hours=24))
EXCLUDE_PERIODIC_MARKER = "not periodic and not periodic_daily"
# The variables of yours that go to the containers, by how their names start:
# those that torch and its tests read, such as PYTORCH_TEST_WITH_SLOW and TORCH_LOGS
PASSED = ("PYTORCH_", "TORCH")
# Defaults applied on GPU runs to match CUDA CI (.ci/pytorch/test.sh):
# - PYTORCH_TESTING_DEVICE_ONLY_FOR=cuda skips CPU-only device-type tests on
#   file and directory runs.
# - PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION=GENERIC skips hardware-agnostic
#   GENERIC classes on directory runs (matching CI's -z "$TESTS_TO_INCLUDE").
# Explicit :: node ids get neither default, and setting either variable in the
# caller's environment (including "") overrides the default.
DEFAULT_GPU_DEVICE_ONLY_FOR = "cuda"
DEFAULT_GPU_EXCLUDE_HW = "GENERIC"
# The test files a call names at most, which one container collects
CALL_FILES = 32
# Wait for the warm collector to receive the first shards before scaling down
SCALEDOWN_SECONDS = 2
HANDOVER_SECONDS = 15
# Single-process shard sizing: size shards from the work (1 wave) keeping test body
# at least max(MIN_SHARD_SECONDS, START_OVERHEAD_RATIO * startup), or
# SOLO_MIN_SHARD_SECONDS for single-process solo GPU containers so they amortize
# container boot and handover across more test work. When the container cap binds,
# let shards grow up to MAX_BOUND_SHARD_SECONDS before adding waves so Modal's
# dynamic queue work-steals cleanly without a long tail
MIN_SHARD_SECONDS = 120.0
SOLO_MIN_SHARD_SECONDS = 240.0
MAX_BOUND_SHARD_SECONDS = 240.0
# Cap files packed into one multi-file shard so one slow/retrying/hanging file
# cannot stall or abort a large bundle of unrelated small files
MAX_FILES_PER_SHARD = 8
START_OVERHEAD_RATIO = 3.0
# Per-process startup inside run_test.py is ~half of --collect-only (which also
# prints every nodeid)
COLLECT_STARTUP_RATIO = 0.5
PREFETCH_TESTS_PER_FILE = 2_000  # ~50 files per ClickHouse query during prefetch
GPU_MEMORY_WARN_RATIO = 0.9
QUEUE_ITEMS = 5000  # what a Modal Queue holds at most: all there is, in one call
# A container's seconds per second of CI, and cold Python + torch + pytest startup
# cost per file inside run_test.py (measured median ~8.3 s on L4, ~6.6-8.5 s on CPU)
SLOWDOWN = 2.28
START_SECONDS = 8.0
# CI's mean for a test, for the tests of a file it has timed none of
GUESS_SECONDS = 0.3
# Single-file direct targets with at most this many tests run as one shard
# without querying ClickHouse for per-test times
DIRECT_NOSPLIT = 16
# Pytest flags that can filter or deselect tests, requiring collection
_FILTER_SHORT = ("-k", "-m", "-p")
_FILTER_LONG = (
    "--deselect",
    "--lf",
    "--last-failed",
    "--ff",
    "--failed-first",
    "--nf",
    "--new-first",
    "--sw",
    "--stepwise",
    "--stepwise-skip",
    "--sc",
    "--scs",
    "--rs",
    "--hw-classification",
    "--multigpu-min-gpus",
    "--shard-id",
    "--num-shards",
    "--nodeid-file",
    "--rerun-disabled-tests",
)
_PYTEST_PARAMETRIZE_MARKERS = (
    "mark.parametrize",
    "pytest_generate_tests",
    "pytest.fixture",
)
# A test's outcomes, as torchci's reports name them, with ramjet's own flaky: those
# that need no look, and those that fail a run, as does a test that did not run. The
# summary counts each, in this order
FINE = ("passed", "flaky", "xfailed", "skipped")
FAILED = ("failed", "error", "crashed", "timed_out", "xpassed")

Tests = list[tuple[str, float]]  # node ids, each with the seconds it should take
FileRun = tuple[str, float, list[str]]  # (file name, wall seconds, node ids)
Shards = Sequence[progress.Planned]


@dataclass
class Prefetched:
    """Background ClickHouse query result started in parallel with container boot
    on a daemon thread so early exit never blocks."""

    done: threading.Event = field(default_factory=threading.Event)
    data: dict[str, times.Seconds] = field(default_factory=dict)

    def wait(self) -> dict[str, times.Seconds]:
        self.done.wait()
        return self.data


class Fleet(NamedTuple):
    collector: modal.Cls  # max_inputs=1: multi-batch collect and solo shards
    pool: modal.Cls  # max_inputs=procs: concurrent worker pool
    address: str


@dataclass
class Shard:
    """One single-process test shard assigned to a Modal pool."""

    seconds: float = 0.0  # estimated wall seconds (startup + test body)
    tests: dict[str, list[str]] = field(default_factory=dict)  # node ids, by file
    pool: str = "pool"  # "pool" or "solo"
    unset_env: tuple[str, ...] = ()  # ramjet-defaulted env vars to drop for this shard

    def nodeids(self) -> list[str]:
        return [nid for ids in self.tests.values() for nid in ids]

    @property
    def size(self) -> int:
        return sum(map(len, self.tests.values()))


@dataclass
class Found:
    """What the containers made of the files asked for."""

    # The tests asked for that run_test.py runs here, by file
    kept: dict[str, list[str]] = field(default_factory=dict)
    # Each file's tests marked @serialTest, kept or not
    serial: dict[str, set[str]] = field(default_factory=dict)
    # Measured collection time per file, used as real per-process startup cost
    starts: dict[str, float] = field(default_factory=dict)
    alone: set[str] = field(default_factory=set)  # the files run_test.py runs alone
    # Files whose run_test.py handler runs each test via --subprocess
    subproc: set[str] = field(default_factory=set)
    # The files that couldn't be collected, as test/<name>.py
    failed: list[str] = field(default_factory=list)


def _resolve_path(path: str, test_dir: Path) -> tuple[list[str], str, bool]:
    """Resolve one CLI path to (run_test names, node suffix, from_directory)."""
    file, _, node = path.partition("::")
    target = Path(file).resolve()
    if not target.is_relative_to(test_dir):
        return [], node, False
    if target.is_dir() and not node:
        under = "" if target == test_dir else f"{target.relative_to(test_dir)}/"
        # TESTS also names C++ binaries and tests that have no file of their own
        found = [
            name
            for name in TESTS
            if name.startswith(under) and (test_dir / f"{name}.py").is_file()
        ]
        return found, node, True
    if target.is_file():
        name = target.relative_to(test_dir).with_suffix("").as_posix()
        return ([name] if name in TESTS else []), node, False
    return [], node, False


def names(paths: list[str]) -> dict[str, list[str]]:
    """run_test.py's name for each test file the paths cover, with what the paths
    ask of it: the file, for all its tests, or node ids in it. A path is a test
    file, a directory of them or a node id, from the directory you are in."""
    test_dir = repo_root() / "test"
    asked: dict[str, list[str]] = {}
    for path in paths:
        found, node, _ = _resolve_path(path, test_dir)
        if not found:
            log.error("%s is not a test file or directory that run_test.py runs", path)
            log.error("with pytest instead: python -m tools.ramjet run pytest %s", path)
            sys.exit(1)
        for name in found:
            file_id = f"test/{name}.py"
            asked.setdefault(name, []).append(f"{file_id}::{node}" if node else file_id)
    return asked


def directory_files(paths: Sequence[str]) -> set[str]:
    """run_test.py names expanded exclusively from directory arguments in paths
    (excluding any file explicitly named as a file)."""
    test_dir = repo_root() / "test"
    from_dirs: set[str] = set()
    explicit: set[str] = set()
    for path in paths:
        found, node, is_dir = _resolve_path(path, test_dir)
        if is_dir:
            from_dirs.update(found)
        elif not node:
            explicit.update(found)
    return from_dirs - explicit


def overridden_targets(
    names: Mapping[str, Sequence[str]], defaults: Mapping[str, str]
) -> dict[str, list[str]]:
    """Explicit :: node ids whose file also has a whole-file target covered by
    ramjet's GPU defaults: pruning them into the whole file would silently
    subject them to those defaults, so return them separately to run without
    defaults (deduplicated against what the whole file collects)."""
    if not defaults:
        return {}
    extra: dict[str, list[str]] = {}
    for name, group in names.items():
        if f"test/{name}.py" in group:
            ids = prune_targets([t for t in group if "::" in t])
            if ids:
                extra[name] = ids
    return extra


def prune_targets(targets: list[str]) -> list[str]:
    """Deduplicate targets and drop any target subsumed by a broader one
    (a file subsumes its classes/tests; a class subsumes its methods)."""
    unique = list(dict.fromkeys(targets))
    broader = tuple(f"{t}{mark}" for t in unique for mark in ("::", "["))
    return [t for t in unique if not t.startswith(broader)]


def is_qualified_test(nodeid: str) -> bool:
    """Whether nodeid names a single concrete test rather than a file or class:
    a parametrized id (contains '['), file::Class::test..., or a top-level
    file::test_... function."""
    base, bracket, _ = nodeid.partition("[")
    if bracket:
        return "::" in base
    _, suite, case = worker.identity(nodeid)
    if suite:
        return case.startswith("test")
    return case.startswith("test_")


def with_marker(pytest_args: list[str], expr: str) -> list[str]:
    """Add marker expression `expr` to pytest_args, ANDing with any existing -m
    so a second -m never clobbers the first."""
    out: list[str] = []
    existing: str | None = None
    i = 0
    while i < len(pytest_args):
        arg = pytest_args[i]
        if arg == "-m" and i + 1 < len(pytest_args):
            existing = pytest_args[i + 1]
            i += 2
        elif arg.startswith("-m") and not arg.startswith("--") and len(arg) > 2:
            existing = arg[2:]
            i += 1
        else:
            out.append(arg)
            i += 1
    combined = f"({existing}) and ({expr})" if existing else expr
    return [*out, "-m", combined]


def _has_flag(pytest_args: Sequence[str], flag: str) -> bool:
    return any(arg == flag or arg.startswith(f"{flag}=") for arg in pytest_args)


def filters_tests(pytest_args: list[str]) -> bool:
    """Whether pytest_args contains flags that can filter or deselect tests."""
    for arg in pytest_args:
        if arg.startswith(_FILTER_SHORT) and not arg.startswith("--"):
            return True
    return any(_has_flag(pytest_args, flag) for flag in _FILTER_LONG)


def has_pytest_parametrize(name: str) -> bool:
    """Whether test/<name>.py or a conftest.py in its subdirectory uses pytest
    parametrization, which can expand an unbracketed test id into multiple items."""
    test_dir = repo_root() / "test"
    paths = [test_dir / f"{name}.py"]
    parent = paths[0].parent
    while parent != test_dir and parent.is_relative_to(test_dir):
        paths.append(parent / "conftest.py")
        parent = parent.parent
    for path in paths:
        with contextlib.suppress(OSError):
            text = path.read_text(errors="ignore")
            if any(marker in text for marker in _PYTEST_PARAMETRIZE_MARKERS):
                return True
    return False


def partition(
    names: Mapping[str, list[str]],
    pytest_args: list[str],
    caller_env: Mapping[str, str] | None = None,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Split asked targets into direct tests (fully qualified, skip collection)
    and files that need collection (whole files, classes, filtered runs, or
    unbracketed tests in pytest-parametrized files)."""
    caller = caller_env or {}
    filtered = filters_tests(pytest_args) or bool(
        caller.get("PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION")
        or caller.get("PYTORCH_TESTING_DEVICE_ONLY_FOR")
        or caller.get("PYTORCH_TESTING_DEVICE_EXCEPT_FOR")
    )
    direct: dict[str, list[str]] = {}
    to_collect: dict[str, list[str]] = {}
    for name, asked in names.items():
        pruned = prune_targets(asked)
        if (
            not filtered
            and pruned
            and all(is_qualified_test(nid) for nid in pruned)
            and (all("[" in nid for nid in pruned) or not has_pytest_parametrize(name))
        ):
            direct[name] = pruned
        else:
            to_collect[name] = pruned
    return direct, to_collect


def container_env(
    environ: Mapping[str, str],
    gpu: str | None,
    names: Mapping[str, Sequence[str]] | None = None,
    pytest_args: Sequence[str] = (),
    dir_files: Collection[str] | None = None,
) -> tuple[dict[str, str], dict[str, str], dict[str, tuple[str, ...]]]:
    """Compute container environment and per-file default overrides:
    - caller_env: caller's non-secret PYTORCH_* / TORCH* vars (never unset)
    - defaults: CUDA CI GPU defaults applied at the container level
      (PYTORCH_TESTING_DEVICE_ONLY_FOR=cuda on file/dir runs, and
      PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION=GENERIC on directory runs)
    - unset_env: ramjet-defaulted keys dropped per file in mixed runs so
      explicit :: node ids run without GPU defaults and named files keep
      GENERIC classes (matching CI's TESTS_TO_INCLUDE behavior)."""
    caller = {
        name: environ[name]
        for name in sorted(environ)
        if name.startswith(PASSED) and not is_secret_env(name)
    }
    if gpu is None:
        return caller, {}, {}
    name_map = names or {}
    dir_set = set(dir_files) if dir_files is not None else set()
    specific_files = {
        name
        for name, group in name_map.items()
        if group and all("::" in target for target in group)
    }
    has_non_specific = not name_map or len(specific_files) < len(name_map)
    has_dir_files = any(
        name in dir_set and name not in specific_files for name in name_map
    )
    defaults: dict[str, str] = {}
    if (
        has_non_specific
        and "PYTORCH_TESTING_DEVICE_ONLY_FOR" not in caller
        and not caller.get("PYTORCH_TESTING_DEVICE_EXCEPT_FOR")
    ):
        defaults["PYTORCH_TESTING_DEVICE_ONLY_FOR"] = DEFAULT_GPU_DEVICE_ONLY_FOR
    if (
        has_dir_files
        and "PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION" not in caller
        and not _has_flag(pytest_args, "--hw-classification")
        and not _has_flag(pytest_args, "--rerun-disabled-tests")
        and caller.get("PYTORCH_TEST_RERUN_DISABLED_TESTS") != "1"
        and caller.get("PYTORCH_TEST_WITH_SLOW_GRADCHECK") != "1"
    ):
        defaults["PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION"] = DEFAULT_GPU_EXCLUDE_HW
    unset_env: dict[str, tuple[str, ...]] = {}
    if defaults:
        all_defaults = tuple(sorted(defaults))
        for name in name_map:
            if name in specific_files:
                unset_env[name] = all_defaults
            elif (
                name not in dir_set
                and "PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION" in defaults
            ):
                unset_env[name] = ("PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION",)
    return caller, defaults, unset_env


def container_cap(max_containers: int | None) -> int | None:
    """Resolve --max-containers: None or <= 0 is unbounded; positive caps total containers."""
    return max_containers if max_containers and max_containers > 0 else None


@contextlib.contextmanager
def fleet(
    image: Build,
    commit: str,
    resources: Resources,
    ramjet_dir: Path,
    idle: int,
    env: dict[str, str],
    procs: int,
    cap: int | None,
) -> Iterator[Fleet]:
    """For the block, the Modal worker classes booting from the build image with
    a single-input collector/solo pool and a concurrent primary pool
    (@modal.concurrent(max_inputs=procs)), each of cap containers at most."""
    changes = sync.diff(image.commit, commit)
    changed = [path for path, status in changes.items() if status != "D"]
    deleted = [path for path, status in changes.items() if status == "D"]
    with (
        tempfile.NamedTemporaryFile(dir=ramjet_dir, suffix=".tar") as tar,
        tempfile.NamedTemporaryFile("w", dir=ramjet_dir) as gone,
    ):
        if changed:  # given no paths, git archives the whole tree
            sync.archive(commit, changed, Path(tar.name))
        gone.write("\0".join(deleted))
        gone.flush()
        files = (
            modal.Image.from_id(image.image_id)
            # The layer Modal's builder adds: on the build image alone, which is a
            # sandbox's snapshot, a Function's container can't start
            .run_commands("true")
            # Mount only tools/ramjet's Python files, not all of tools/;
            # tools/__init__.py makes /root/tools a regular package so it beats
            # /pytorch/tools on sys.path (worker.environ strips PYTHONPATH for tests)
            .add_local_python_source("tools.ramjet")
            .add_local_file(
                str(repo_root() / "tools/__init__.py"), "/root/tools/__init__.py"
            )
            # Mounted as each container starts, so runs share the image
            .add_local_file(tar.name, worker.CHANGES)
            .add_local_file(gone.name, worker.DELETED)
        )
        app = modal.App("ramjet-test", include_source=False)
        options = {
            "image": files,
            "scaledown_window": idle,
            "timeout": worker.CALL_SECONDS,
            "env": env,
            "max_containers": cap,
            **resources._asdict(),
        }
        collector = pool = app.cls(**options)(worker.SoloWorker)
        if procs > 1:
            pool_cls = modal.concurrent(max_inputs=procs)(worker.PoolWorker)
            pool = app.cls(**options)(pool_cls)
        stopped: KeyboardInterrupt | None = None
        with app.run():  # its containers stop when ramjet does, Ctrl-C included
            try:
                yield Fleet(collector, pool, app.get_dashboard_url())
            except KeyboardInterrupt as stop:
                stopped = stop
                raise
        if stopped:  # Modal ends its app on Ctrl-C, and then swallows it
            raise stopped


def collect(
    workers: modal.Cls,
    names: list[str],
    pytest_args: list[str],
    meter: progress.Meter,
    targets: Mapping[str, list[str]] | None = None,
    unset_env: Mapping[str, Sequence[str]] | None = None,
) -> list[worker.Collected]:
    """Each test file's tests, in the order of names, but for the files of a call
    that Modal loses. A call names CALL_FILES files at most, for one container to
    collect, and the calls go out at once. Each gets files that follow each other
    in names: those of a directory import much the same, which their container
    then imports once. Meanwhile, show how far the files are: each container says
    on a queue which it has collected."""
    method = workers().collect
    targets, unset_env = targets or {}, unset_env or {}
    calls = math.ceil(len(names) / CALL_FILES)
    cuts = [len(names) * call // calls for call in range(calls + 1)]
    shares = [names[start:end] for start, end in itertools.pairwise(cuts)]
    found: dict[str, worker.Collected] = {}
    state = progress.Collecting(meter, len(names), calls)
    with modal.Queue.ephemeral() as said:

        def ask() -> None:
            meter.told(method.get_current_stats().num_total_runners, "collecting")
            state.back.update(said.get_many(QUEUE_ITEMS, block=False))

        with progress.shown(state, ask):
            given = [
                (
                    share,
                    pytest_args,
                    said.object_id,
                    {n: targets[n] for n in share if n in targets},
                    {n: list(unset_env[n]) for n in share if n in unset_env},
                )
                for share in shares
            ]
            options = {"order_outputs": False, "return_exceptions": True}
            try:
                for files in method.starmap(given, **options):
                    state.calls -= 1
                    if isinstance(files, Exception):
                        log.error("collecting failed:\n%r", files)
                        continue
                    for file in files:  # which the queue may not have said
                        found[file["name"]] = file
                        state.back.add(file["name"])
            except Exception as lost:
                log.error("collecting failed:\n%r", lost)
    return [found[name] for name in names if name in found]


def _load_slow_tests() -> dict[str, tuple[str, ...]]:
    """Tests in test/slow_tests.json, keyed by method name -> class prefixes,
    so timed() zeroes out tests skipped by --import-slow-tests when
    PYTORCH_TEST_WITH_SLOW != 1."""
    path = repo_root() / "test/slow_tests.json"
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    by_name: dict[str, set[str]] = {}
    for entry in raw:
        parts = entry.split()
        if len(parts) < 2 or not (parts[1].startswith("(") and parts[1].endswith(")")):
            continue
        cls = parts[1][1:-1].split(".")[-1]
        if cls:
            by_name.setdefault(parts[0], set()).add(cls)
    return {name: tuple(sorted(classes)) for name, classes in by_name.items()}


def _is_slow_test(nodeid: str, slow_tests: Mapping[str, tuple[str, ...]]) -> bool:
    """Whether nodeid matches an entry in test/slow_tests.json."""
    _, suite, case = worker.identity(nodeid)
    if not suite:
        return False
    base = case.partition("[")[0]
    candidates = (case, base) if base != case else (case,)
    return any(
        any(suite.startswith(cls) for cls in classes)
        for cand in candidates
        if (classes := slow_tests.get(cand))
    )


def timed(
    kept: dict[str, list[str]],
    resources: Resources,
    prefetched: Prefetched | None = None,
    *,
    subproc: Collection[str] | None = None,
    starts: Mapping[str, float] | None = None,
    slow: bool = False,
) -> dict[str, Tests]:
    """Each test with the seconds it should take in a container: SLOWDOWN times CI's
    time for it on machines with the same GPUs, else on any machine, else the median
    of its file's tests, plus per-test startup for files whose handler launches each
    test via --subprocess."""
    files = {f"test/{name}.py": len(ids) for name, ids in kept.items()}
    device = GPUS[gpu_name(resources.gpu)].device_name if resources.gpu else ""
    gpus = gpu_count(resources.gpu)
    if prefetched is not None:
        ci = prefetched.wait()
        if (
            not ci
            and len(files) > 1
            and sum(files.values()) > times.BATCH
            and any(n > PREFETCH_TESTS_PER_FILE for n in files.values())
        ):
            # Prefetch guessed test counts per file; retry with exact counts when
            # a large file could have caused a batch to overflow times.BATCH
            ci = times.fetch(files, device, gpus, slow=slow)
    else:
        ci = times.fetch(files, device, gpus, slow=slow)
    subproc_set = set(subproc or ())
    starts_map = starts or {}
    slow_tests = {} if slow else _load_slow_tests()
    same = guessed = 0
    estimates = {}
    for name, ids in kept.items():
        seconds = []  # CI's for each test, or None for one it has never run
        is_slow = [bool(slow_tests) and _is_slow_test(nid, slow_tests) for nid in ids]
        for nodeid in ids:
            here, anywhere = ci.get(nodeid, (None, None))
            seconds.append(anywhere if here is None else here)
            same += here is not None
        known = [s for s, sk in zip(seconds, is_slow) if s is not None and not sk]
        typical = statistics.median(known) if known else GUESS_SECONDS
        guessed += sum(s is None for s in seconds)
        extra = (
            max(START_SECONDS, starts_map.get(name, START_SECONDS))
            if name in subproc_set
            else 0.0
        )
        scaled = [
            extra if sk else SLOWDOWN * (typical if s is None else s) + extra
            for s, sk in zip(seconds, is_slow)
        ]
        estimates[name] = list(zip(ids, scaled))
    others = sum(files.values()) - same - guessed
    on = f"{gpus} x {device}" if gpus else "no GPU"
    sources = count(same, "test"), on, others, guessed
    log.debug("CI's times: %s with %s, %d on other machines, %d guessed", *sources)
    return estimates


def _lpt_pack(
    items: Sequence[T],
    weight: Callable[[T], float],
    bins: int,
    *,
    max_items: int | None = None,
) -> list[tuple[float, list[T]]]:
    """Longest-Processing-Time-First bin packing into `bins` buckets."""
    n = max(bins, 1)
    if max_items is not None:
        max_items = max(max_items, 1)
        n = max(n, math.ceil(len(items) / max_items))
    buckets: list[list[T]] = [[] for _ in range(n)]
    loads = [0.0] * n
    weighted = sorted(((weight(item), item) for item in items), key=lambda x: -x[0])
    # Place weighted items on the least-loaded bucket; spread zero-weight items
    # round-robin across buckets so skipped/unmeasured tests never pile into one shard
    heap = [(0.0, 0, i) for i in range(n)]
    heapq.heapify(heap)
    tail: list[T] = []
    for w, item in weighted:
        if w == 0:
            tail.append(item)
            continue
        load, item_count, idx = heapq.heappop(heap)
        buckets[idx].append(item)
        loads[idx] = load + w
        if max_items is None or item_count + 1 < max_items:
            heapq.heappush(heap, (load + w, item_count + 1, idx))
    if tail:
        open_bins = [idx for _, _, idx in sorted(heap)]
        pos = 0
        for item in tail:
            idx = open_bins[pos]
            buckets[idx].append(item)
            if max_items is not None and len(buckets[idx]) >= max_items:
                open_bins.pop(pos)
                if open_bins:
                    pos %= len(open_bins)
            else:
                pos = (pos + 1) % len(open_bins)
    return [(loads[i], buckets[i]) for i in range(n) if buckets[i]]


def _pack_file(name: str, tests: Tests, start: float, n: int) -> list[FileRun]:
    """Split a file's tests into `n` single-process runs using Longest-Processing-
    Time-First bin packing so slow tests spread across separate shards, while
    preserving collected order within each shard."""
    if not tests:
        return []
    n = max(1, min(n, len(tests)))
    if n == 1:
        return [(name, start + sum(s for _, s in tests), [nid for nid, _ in tests])]
    packed = _lpt_pack(list(enumerate(tests)), lambda item: item[1][1], n)
    return [
        (name, start + load, [nid for _, (nid, _) in sorted(bucket)])
        for load, bucket in packed
    ]


def _work_shards(tests: Tests, target: float) -> float:
    """Fractional shards for one file at `target` seconds per shard. Any single
    test >= target already fills one indivisible shard, so only the rest is
    divided by target."""
    oversized = sum(1 for _, s in tests if s >= target)
    rest = sum(s for _, s in tests if s < target)
    return oversized + rest / target


def _pack_pool(
    pool: str,
    items: dict[str, Tests],
    starts: Mapping[str, float],
    slots: int | None,
    *,
    min_shard: float = MIN_SHARD_SECONDS,
    unset_env: tuple[str, ...] = (),
) -> list[Shard]:
    """Pack one pool's tests into single-process shards sized from the work (one
    shard per slot in one wave). Only when a finite container ceiling (`slots`)
    binds do shards grow up to MAX_BOUND_SHARD_SECONDS in 1 wave before splitting
    into extra waves."""
    if not items:
        return []
    if slots is not None:
        slots = max(slots, 1)
    file_starts = {
        name: max(START_SECONDS, starts.get(name, START_SECONDS)) for name in items
    }
    file_bodies = {name: sum(s for _, s in tests) for name, tests in items.items()}
    # Work-sized natural shard count per file: body >= max(min_shard, RATIO * startup)
    goals = {
        name: max(min_shard, START_OVERHEAD_RATIO * file_starts[name]) for name in items
    }
    natural = {
        name: max(1, min(len(tests), round(_work_shards(tests, goals[name]))))
        for name, tests in items.items()
    }
    big_files = [name for name in items if natural[name] > 1]
    small_files = [name for name in items if natural[name] == 1]
    small_wall = sum(file_starts[n] + file_bodies[n] for n in small_files)
    small_min_bins = math.ceil(len(small_files) / MAX_FILES_PER_SHARD)
    small_est = max(
        math.ceil(small_wall / (min_shard + START_SECONDS)),
        small_min_bins,
    )
    bound = max(MAX_BOUND_SHARD_SECONDS, min_shard)
    if slots is None or sum(natural[n] for n in big_files) + small_est <= slots:
        # Unbounded or under ceiling: run every natural shard in 1 wave
        counts = dict(natural)
        budget = slots
        pack_cap = min_shard + START_SECONDS
    else:
        # Ceiling binds: stay in 1 wave up to bound before adding waves, sizing
        # every file directly from the target so small files never starve big
        # files and no splittable file exceeds bound
        counts = dict.fromkeys(items, 1)
        total_work = sum(file_bodies[n] for n in big_files) + small_wall
        waves = max(1, math.ceil(total_work / (slots * bound)))
        budget = waves * slots
        target = min(max(total_work / budget, min_shard), bound)
        pack_cap = target + START_SECONDS
        small_bound = math.ceil(small_wall / pack_cap)
        min_n = {
            name: max(
                1, min(len(items[name]), math.ceil(_work_shards(items[name], bound)))
            )
            for name in big_files
        }
        raw = {name: _work_shards(items[name], target) for name in big_files}
        for name in big_files:
            counts[name] = max(min_n[name], min(natural[name], round(raw[name])))
        # Trim rounding excess past the wave boundary without exceeding max bound
        excess = sum(counts[n] for n in big_files) + small_bound - budget
        if excess > 0:
            trimmable = sorted(
                (n for n in big_files if counts[n] > min_n[n]),
                key=lambda n: raw[n] - int(raw[n]),
            )
            for name in trimmable[:excess]:
                counts[name] -= 1
    big_runs: list[FileRun] = []
    small_runs: list[FileRun] = []
    for name, tests in items.items():
        packed = _pack_file(name, tests, file_starts[name], counts[name])
        (big_runs if natural[name] > 1 else small_runs).extend(packed)
    grouped: list[list[FileRun]] = [[run] for run in big_runs]
    if small_runs:
        # Pack small files first-fit under pack_cap and MAX_FILES_PER_SHARD; if
        # fragmentation overshoots the remaining wave budget, pack them with LPT
        # into that many bins (still respecting MAX_FILES_PER_SHARD and
        # MAX_BOUND_SHARD_SECONDS + START_SECONDS)
        small_groups: list[list[FileRun]] = []
        for run in sorted(small_runs, key=lambda r: -r[1]):
            fit = next(
                (
                    group
                    for group in small_groups
                    if len(group) < MAX_FILES_PER_SHARD
                    and sum(other[1] for other in group) + run[1] <= pack_cap
                ),
                None,
            )
            if fit is None:
                small_groups.append([run])
            else:
                fit.append(run)
        if budget is not None:
            small_budget = max(
                1,
                budget - len(big_runs),
                math.ceil(small_wall / (bound + START_SECONDS)),
                math.ceil(len(small_runs) / MAX_FILES_PER_SHARD),
            )
            if len(small_groups) > small_budget:
                small_groups = [
                    b
                    for _, b in _lpt_pack(
                        small_runs,
                        lambda r: r[1],
                        small_budget,
                        max_items=MAX_FILES_PER_SHARD,
                    )
                ]
        grouped.extend(small_groups)
    shards = [
        Shard(
            sum(s for _, s, _ in group),
            {name: ids for name, _, ids in group},
            pool,
            unset_env,
        )
        for group in grouped
    ]
    return sorted(shards, key=lambda shard: -shard.seconds)


def _pack_by_env(
    pool: str,
    items: dict[str, Tests],
    starts: Mapping[str, float],
    slots: int | None,
    unset_env: Mapping[str, tuple[str, ...]],
    *,
    min_shard: float = MIN_SHARD_SECONDS,
) -> list[Shard]:
    """Pack files in a pool while keeping files with different unset_env sets
    in separate shards so each shard runs under one subprocess environment."""
    by_env: dict[tuple[str, ...], dict[str, Tests]] = {}
    for name, tests in items.items():
        by_env.setdefault(unset_env.get(name, ()), {})[name] = tests
    out: list[Shard] = []
    for unset, group in by_env.items():
        out.extend(
            _pack_pool(pool, group, starts, slots, min_shard=min_shard, unset_env=unset)
        )
    return out


def sharded(
    timed: dict[str, Tests],
    alone: Collection[str],
    serial: Mapping[str, set[str]],
    slots: int | None,
    *,
    starts: Mapping[str, float] | None = None,
    solo_slots: int | None = 1,
    unset_env: Mapping[str, tuple[str, ...]] | None = None,
) -> list[Shard]:
    """Cut tests into single-process shards across pools:
    - 'solo': files in `alone` and tests marked @serialTest (isolated, max_inputs=1)
    - 'pool': everything else (primary concurrent pool, @modal.concurrent)
    """
    starts_map = starts or {}
    unset_map = unset_env or {}
    alone_set = set(alone)
    solo_items: dict[str, Tests] = {}
    pool_items: dict[str, Tests] = {}
    for name, tests in timed.items():
        if name in alone_set:
            solo_items[name] = tests
            continue
        ser = serial.get(name, set())
        for nid, seconds in tests:
            if nid in ser:
                solo_items.setdefault(name, []).append((nid, seconds))
            else:
                pool_items.setdefault(name, []).append((nid, seconds))
    planned = [
        *_pack_by_env("pool", pool_items, starts_map, slots, unset_map),
        *_pack_by_env(
            "solo",
            solo_items,
            starts_map,
            solo_slots,
            unset_map,
            min_shard=SOLO_MIN_SHARD_SECONDS,
        ),
    ]
    return sorted(planned, key=lambda shard: -shard.seconds)


def _pack_direct(
    items: Mapping[str, Tests],
    slots: int | None,
    unset_env: Mapping[str, tuple[str, ...]] | None = None,
) -> list[Shard]:
    """Pack each direct (uncollected) file independently into solo shard(s) so
    separate files run in parallel and single-file shards keep narrow pytest
    targets, while staying isolated on SoloWorker in case of @serialTest or
    alone files."""
    unset_map = unset_env or {}
    shards: list[Shard] = []
    for name, tests in items.items():
        shards.extend(
            _pack_pool(
                "solo",
                {name: tests},
                {},
                slots,
                min_shard=SOLO_MIN_SHARD_SECONDS,
                unset_env=unset_map.get(name, ()),
            )
        )
    return sorted(shards, key=lambda shard: -shard.seconds)


def gather(
    workers: modal.Cls,
    resources: Resources,
    names: dict[str, list[str]],
    pytest_args: list[str],
    meter: progress.Meter,
    unset_env: Mapping[str, Sequence[str]] | None = None,
) -> Found:
    """What these containers make of the files asked for: each file's tests and
    how run_test.py runs it there."""
    on = resources.gpu or "a CPU container"
    log.debug("collecting %s on %s", count(len(names), "file"), on)
    scoped = {
        name: asked for name, asked in names.items() if asked != [f"test/{name}.py"]
    }
    files = collect(workers, list(names), pytest_args, meter, scoped, unset_env)
    back = {result["name"] for result in files}
    # Those of the calls Modal lost
    found = Found(failed=[f"test/{name}.py" for name in names if name not in back])
    skipped = 0  # files that run_test.py doesn't run in these containers
    for result in files:
        name, asked = result["name"], names[result["name"]]
        if not result["runs"]:
            log.debug("left out test/%s.py: run_test.py doesn't run it", name)
            skipped += 1
            continue
        took = result["seconds"], result["container"]
        log.debug("test/%s.py took %.1f s on container %s", name, *took)
        found.serial[name] = set(result["serial"])
        # Forked collection (collect.py) pre-imports torch in the parent, so its
        # elapsed time excludes cold Python/torch startup; add START_SECONDS to it.
        elapsed = float(result["seconds"])
        found.starts[name] = (
            START_SECONDS + COLLECT_STARTUP_RATIO * elapsed
            if result["forked"]
            else max(START_SECONDS, COLLECT_STARTUP_RATIO * elapsed)
        )
        if result["alone"]:
            found.alone.add(name)
        if result["subproc"]:
            found.subproc.add(name)
        # A node id also asks for the tests under it and for its parametrizations
        under = tuple(f"{a}{mark}" for a in asked for mark in ("::", "["))
        for nodeid in result["ids"]:
            if nodeid in asked or nodeid.startswith(under):
                found.kept.setdefault(name, []).append(nodeid)
        if error := result["error"].rstrip():
            log.error("collecting test/%s.py failed:\n%s", name, error)
            found.failed.append(f"test/{name}.py")
    if not found.kept:  # otherwise plan says how many, with what it makes of them
        collected = len(names) - len(found.failed)
        log.info("found 0 tests in %s", count(collected, "file"))
    if skipped:
        some = count(skipped, "file")
        log.info("left out %s that run_test.py doesn't run on %s", some, on)
    return found


def gpu_procs(memory_gib: int) -> int:
    """Most concurrent test processes that fit in memory_gib VRAM while still
    giving each at least PROCESS_GPU_GIB under common_utils.py's
    NUM_PARALLEL_PROCS memory fraction."""
    # Driver/CUDA reserves ~1 GiB below nominal VRAM (e.g. 22.1 GiB on a 23 GiB L4)
    usable = max(memory_gib - 1, 1)
    best = 1
    for n in range(2, memory_gib + 1):
        fraction = round((usable - n * CUDA_CONTEXT_GIB) / usable / n, 2)
        if fraction * usable < PROCESS_GPU_GIB:
            break
        best = n
    return best


def _cores_for_procs(room: int) -> int:
    """Smallest CPU_CHOICES core count fitting at least 90% of `room` concurrent
    processes (avoids doubling cores for 1 extra proc on e.g. B200: 24/25 at 32
    cores, while giving B300 64 cores for all 35/35 procs)."""
    want = math.ceil(room * 9 / 10)
    return next(
        (cpu for cpu in CPU_CHOICES if int(cpu * PROCESSES_PER_CORE) >= want),
        CPU_CHOICES[-1],
    )


def default_cores_per_gpu(gpu: str | None) -> int:
    """Default physical cores per GPU for a test container: sized to fit the
    GPU's concurrent processes without over-provisioning multi-GPU containers,
    or DEFAULT_CPU_CORES without a GPU."""
    if gpu is None:
        return DEFAULT_CPU_CORES
    room = gpu_procs(GPUS[gpu_name(gpu)].memory_gib)
    return math.ceil(_cores_for_procs(room) / gpu_count(gpu))


def roomier(resources: Resources, room: int) -> tuple[str, int]:
    """The --cpu and --memory to ask for, so that a container runs more of the test
    processes its GPU has room for, and how many it then runs: the cores sized by
    _cores_for_procs(room) and, if the memory is short of them, the least that fits
    them. Memory that came with the cores, as it does by default, follows them."""
    cpu = max(_cores_for_procs(room), resources.cpu)
    procs = min(int(cpu * PROCESSES_PER_CORE), room)
    flags = [f"--cpu {cpu}"] if cpu > resources.cpu else []
    memory = resources.memory
    if memory == MIB_PER_CORE * resources.cpu:
        memory = MIB_PER_CORE * cpu
    if memory // PROCESS_MIB < procs:
        memory = next(m for m in MEMORY_CHOICES if m // PROCESS_MIB >= procs)
        flags.append(f"--memory {memory}")
    return " ".join(flags), procs


def at_once(resources: Resources, *, quiet: bool = False) -> int:
    """How many test processes a container runs at once: those that fit in its
    cores, in its memory and, with GPUs, in the memory of the first, which they all
    use. When that GPU has room for more of them, or needs fewer cores, say so."""
    fit = {
        count(resources.cpu, "core"): int(resources.cpu * PROCESSES_PER_CORE),
        f"{resources.memory // 1024} GiB": resources.memory // PROCESS_MIB,
    }
    least = min(fit, key=fit.__getitem__)
    procs = max(fit[least], 1)
    said = [f"{n} in {what}" for what, n in fit.items()]
    if resources.gpu is not None:
        gpu = gpu_name(resources.gpu)
        gpu_memory = GPUS[gpu].memory_gib
        room = gpu_procs(gpu_memory)
        said.append(f"{room} in a GPU's {gpu_memory} GiB")
        flags, more = roomier(resources, room)
        if more > procs and not quiet:
            processes = f"{procs} test process{'' if procs == 1 else 'es'}"
            verb = "fits" if least == "1 core" else "fit"
            log.info("running %s at once: %s %s no more", processes, least, verb)
            log.info("%s fits %d with %s", gpu, more, flags, extra=CONTINUED)
        elif procs > room and gpu_count(resources.gpu) == 1 and not quiet:
            smaller = next(
                (cpu for cpu in CPU_CHOICES if int(cpu * PROCESSES_PER_CORE) >= room),
                resources.cpu,
            )
            if smaller < resources.cpu:
                processes = f"{room} test process{'' if room == 1 else 'es'}"
                log.info(
                    "running %s at once: %s's %d GiB fits no more",
                    processes,
                    gpu,
                    gpu_memory,
                )
                log.info(
                    "%s fit as many (--cpu %d)",
                    count(smaller, "core"),
                    smaller,
                    extra=CONTINUED,
                )
        procs = max(min(procs, room), 1)
    if not quiet:
        log.debug("test processes that fit: %s", ", ".join(said))
    return procs


def split_cap(
    pool_n: int,
    solo_n: int,
    pool_work: float,
    solo_work: float,
    cap: int | None,
    procs: int,
) -> tuple[int | None, int | None]:
    """Split a total container cap across (pool, solo) in proportion to each
    pool's GPU-time (pool_work / procs vs solo_work) so combined concurrent
    containers stay within cap. Gives 100% of cap to the active pool when the
    other has no shards."""
    if cap is None or procs <= 1:
        return cap, cap
    pool_need = math.ceil(pool_n / procs)
    if not pool_n:
        return 0, min(cap, solo_n)
    if not solo_n:
        return min(cap, pool_need), 0
    if pool_need + solo_n <= cap:
        return pool_need, solo_n
    if cap == 1:
        # Both pools need containers under cap=1; run() executes them serially
        return 1, 1
    pool_gpu = pool_work / procs
    total_gpu = pool_gpu + solo_work
    solo_cap = round(cap * solo_work / total_gpu) if total_gpu > 0 else cap // 2
    solo_cap = max(1, min(solo_n, cap - 1, solo_cap))
    pool_cap = min(pool_need, cap - solo_cap)
    solo_cap = min(solo_n, cap - pool_cap)
    return pool_cap, solo_cap


def by_pool(shards: Shards) -> tuple[Shards, Shards]:
    """The shards of the concurrent pool, and the solo ones."""
    solo = [shard for shard in shards if shard.pool == "solo"]
    return [shard for shard in shards if shard.pool != "solo"], solo


def shard_caps(
    shards: Shards, cap: int | None, procs: int
) -> tuple[int | None, int | None]:
    """Resolve (pool_cap, solo_cap) for planned shards under total cap."""
    pool, solo = by_pool(shards)
    pool_work = sum(shard.seconds for shard in pool)
    solo_work = sum(shard.seconds for shard in solo)
    return split_cap(len(pool), len(solo), pool_work, solo_work, cap, procs)


def containers_needed(shards: Sequence[Shard], cap: int | None, procs: int) -> int:
    """How many Modal containers these shards spin up at most across pools: one
    for every procs shards of the concurrent pool and one for each solo shard,
    within cap."""
    pool, solo = by_pool(shards)
    need = math.ceil(len(pool) / max(procs, 1)) + len(solo)
    return need if cap is None else min(need, cap)


def priced(
    shards: list[Shard], rate: Decimal, procs: int = 1, cap: int | None = None
) -> Decimal:
    """About what the shards cost in dollars, accounting for concurrent slots per
    container and each container's HANDOVER_SECONDS scaledown."""
    pool, solo = by_pool(shards)
    pool_s = sum(shard.seconds for shard in pool)
    solo_s = sum(shard.seconds for shard in solo)
    handover_s = containers_needed(shards, cap, procs) * HANDOVER_SECONDS
    return rate * Decimal(pool_s / max(procs, 1) + solo_s + handover_s) / 3600


def wall_seconds(shards: list[Shard], cap: int | None, procs: int) -> int:
    """Estimated wall seconds across concurrent pool and solo slots (accounts for
    multiple waves when shards exceed cap * procs; cap=None is unbounded)."""
    if not shards:
        return 0
    if cap is None:
        return round(max(s.seconds for s in shards))

    def makespan(items: Shards, slots: int) -> float:
        return max(
            (load for load, _ in _lpt_pack(items, lambda s: s.seconds, slots)),
            default=0.0,
        )

    if procs <= 1:
        return round(makespan(shards, cap))
    pool, solo = by_pool(shards)
    pool_cap, solo_cap = shard_caps(shards, cap, procs)
    pool_t = makespan(pool, (pool_cap or 1) * procs)
    solo_t = makespan(solo, solo_cap or 1)
    if cap == 1 and pool and solo:
        return round(pool_t + solo_t)
    return round(max(pool_t, solo_t))


def _log_plan(shards: list[Shard], cap: int | None, procs: int, rate: Decimal) -> None:
    pool, solo = by_pool(shards)
    limit = "unbounded containers" if cap is None else f"up to {cap} containers"
    planned = count(len(shards), "shard"), len(pool), len(solo), limit, procs
    log.debug("planned %s (pool=%d, solo=%d) with %s x %d slots", *planned)
    for number, shard in enumerate(shards, 1):
        sizes = count(shard.size, "test"), count(len(shard.tests), "file"), shard.pool
        log.debug(
            "shard %d, about %.0f s: %s of %s [%s]", number, shard.seconds, *sizes
        )
    total = count(sum(shard.size for shard in shards), "test")
    ctrs = count(containers_needed(shards, cap, procs), "container")
    took = progress.span(wall_seconds(shards, cap, procs))
    price = magenta(f"~${priced(shards, rate, procs, cap):.2f}")
    parts = total, count(len(shards), "shard"), f"up to {ctrs}", f"~{took}", price
    log.debug("plan: %s", dim(" • ").join(parts))


def plan(
    found: Found,
    resources: Resources,
    procs: int,
    cap: int | None,
    prefetched: Prefetched,
    direct: Mapping[str, list[str]],
    *,
    unset_env: Mapping[str, tuple[str, ...]] | None = None,
    slow: bool = False,
) -> list[Shard]:
    """Plan single-process shards across the concurrent and solo pools
    using CI times and each file's measured collection time."""
    if found.kept:
        at_once(resources)
    all_tests = {**found.kept, **direct}
    estimates = timed(
        all_tests,
        resources,
        prefetched,
        subproc=found.subproc,
        starts=found.starts,
        slow=slow,
    )
    collected_est = {name: estimates[name] for name in found.kept}
    direct_est = {name: estimates[name] for name in direct}
    pool_cap = solo_cap = cap
    if cap is not None and procs > 1:
        # Split total cap proportionally across pool and solo using estimated work
        # before sharding so neither pool over-splits for containers it won't get
        pool_work = 0.0
        solo_work = sum(s for tests in direct_est.values() for _, s in tests)
        pool_files = 0
        solo_files = len(direct_est)
        for name, tests in collected_est.items():
            if name in found.alone:
                solo_work += sum(s for _, s in tests)
                solo_files += 1
            else:
                ser = found.serial.get(name, set())
                pw = sum(s for nid, s in tests if nid not in ser)
                sw = sum(s for nid, s in tests if nid in ser)
                if pw > 0 or len(tests) > len(ser):
                    pool_work += pw
                    pool_files += 1
                if sw > 0 or any(nid in ser for nid, _ in tests):
                    solo_work += sw
                    solo_files += 1
        # A pool without a file has no work either
        est_pool_n = max(pool_files, math.ceil(pool_work / MIN_SHARD_SECONDS))
        est_solo_n = max(solo_files, math.ceil(solo_work / SOLO_MIN_SHARD_SECONDS))
        pool_need = math.ceil(est_pool_n / procs)
        if pool_need + est_solo_n <= cap:
            # Cap does not bind: give each pool all spare headroom up to cap so
            # rough pre-sharding estimates never pinch natural 1-wave splits
            pool_cap = max(1, cap - est_solo_n) if est_pool_n else 0
            solo_cap = max(1, cap - pool_need) if est_solo_n else 0
        else:
            pool_cap, solo_cap = split_cap(
                est_pool_n, est_solo_n, pool_work, solo_work, cap, procs
            )
    pool_slots = None if pool_cap is None else max(pool_cap, 1) * procs
    solo_slots = None if solo_cap is None else max(solo_cap, 1)
    collected_shards = sharded(
        collected_est,
        found.alone,
        found.serial,
        pool_slots,
        starts=found.starts,
        solo_slots=solo_slots,
        unset_env=unset_env,
    )
    direct_shards = _pack_direct(direct_est, solo_slots, unset_env=unset_env)
    return sorted([*collected_shards, *direct_shards], key=lambda s: -s.seconds)


def _set_max_containers(method: Any, limit: int) -> None:
    autoscaler = getattr(method, "autoscaler", None)
    if autoscaler is not None and hasattr(autoscaler, "update"):
        autoscaler.update(max_containers=limit)
    elif hasattr(method, "update_autoscaler"):
        method.update_autoscaler(max_containers=limit)


def run(
    fleet: Fleet,
    told: dict[str, Any],
    state: progress.Running,
) -> Iterator[worker.Ran | Exception]:
    """Dispatch shards across their Modal pools (concurrent pool and solo pool),
    yielding completed shards as they finish."""
    # The calls of each pool, apart by the variables their shards run without
    grouped: dict[tuple[str, tuple[str, ...]], list[tuple[Any, ...]]] = {}
    with modal.Queue.ephemeral() as said:
        for number, shard in enumerate(state.shards, 1):
            solo = shard.pool == "solo" and fleet.pool is not fleet.collector
            group = "solo" if solo else "pool", shard.unset_env
            grouped.setdefault(group, []).append((number, shard.tests, said.object_id))
        methods: dict[str, Any] = {}
        if any(pool == "pool" for pool, _ in grouped):
            methods["pool"] = fleet.pool().run
        if any(pool == "solo" for pool, _ in grouped):
            methods["solo"] = fleet.collector().run
        cap = state.max_containers or None
        if cap is not None and len(methods) == 2:
            caps = shard_caps(state.shards, cap, state.procs)
            for method, share in zip(methods.values(), caps):
                if share and share < cap:
                    _set_max_containers(method, share)

        def ask() -> None:
            total = sum(
                method.get_current_stats().num_total_runners
                for method in methods.values()
            )
            state.meter.told(total, "running")
            for word in said.get_many(QUEUE_ITEMS, block=False):
                state.report(*word)

        def results(pool: str, unset: tuple[str, ...]) -> Iterator[Any]:
            """A group's shards, as they come back."""
            kwargs = dict(told)
            # Solo containers run 1 shard at a time (full GPU memory); pool
            # containers share the GPU across state.procs concurrent shards
            if pool == "pool" and state.procs > 1:
                kwargs["slots"] = state.procs
            if unset:
                kwargs["unset_env"] = list(unset)
            options = {"kwargs": kwargs, "return_exceptions": True}
            calls = grouped[pool, unset]
            return methods[pool].starmap(calls, order_outputs=False, **options)

        with progress.shown(state, ask):
            # Under cap == 1 with both pools, one after the other
            if len(grouped) == 1 or (cap == 1 and len(methods) == 2):
                for group in grouped:
                    for item in results(*group):
                        state.back.append(item)
                        yield item
                return
            done: stdlib_queue.Queue[worker.Ran | BaseException | None] = (
                stdlib_queue.Queue()
            )

            def pump(pool: str, unset: tuple[str, ...]) -> None:
                try:
                    for item in results(pool, unset):
                        done.put(item)
                except BaseException as error:
                    done.put(error)
                finally:
                    done.put(None)

            threads = [
                threading.Thread(target=pump, args=group, daemon=True)
                for group in grouped
            ]
            for thread in threads:
                thread.start()
            remaining = len(threads)
            while remaining:
                item = done.get()
                if item is None:
                    remaining -= 1
                    continue
                if isinstance(item, BaseException) and not isinstance(item, Exception):
                    raise item
                state.back.append(item)
                yield item
            for thread in threads:
                thread.join()


def outcomes(reports: dict[str, str], sent: list[str]) -> dict[str, tuple[str, str]]:
    """Each test sent to a shard, with its outcome and what its last failing run
    said, from torchci's reports: the outcome of its last run, flaky if that one
    passed after one that failed, and not_run without any."""
    keys = {worker.identity(nodeid): nodeid for nodeid in sent}
    runs: dict[str, list[tuple[int, int, str, str]]] = {}
    for report in reports.values():
        for line in report.split("\n"):  # splitlines also breaks inside strings
            try:
                run = json.loads(line)
            except ValueError:  # empty, or torn as its process died
                continue
            key = run.get("file"), run.get("suite"), run.get("case_name")
            if run["type"] == "run" and key in keys:
                when = run["started_at"], run["rerun_number"]
                attempt = *when, run["outcome"], run["outcome_summary"]
                runs.setdefault(keys[key], []).append(attempt)
    verdicts = {}
    for nodeid in sent:
        attempts = sorted(runs.get(nodeid, []))
        # Multi-backend handlers (test_distributed) run the same nodeid under
        # each backend; a trailing skip on another backend should not mask a
        # pass or failure from an earlier backend
        non_skip = [a for a in attempts if a[2] != "skipped"]
        effective = non_skip or attempts
        failures = [said for *_, outcome, said in effective if outcome in FAILED]
        outcome = effective[-1][2] if effective else "not_run"
        if outcome == "passed" and failures:
            outcome = "flaky"
        said = failures[-1] if failures else effective[-1][3] if effective else ""
        verdicts[nodeid] = outcome, said
    return verdicts


def beyond(used: dict[int, float], asked: float, unit: str, option: str) -> None:
    """Warn of the shards that used more than a container asks for, which Modal
    bills, and gives only while the machine has it to spare."""
    over = {number: most for number, most in used.items() if most > asked}
    if over:
        shards, worst = count(len(over), "shard"), max(over, key=over.__getitem__)
        log.warning("%s used more than a container's %g %s", shards, asked, unit)
        most = worst, over[worst], unit.partition(" ")[0], option
        log.warning("shard %d the most, %.1f %s: see %s", *most, extra=CONTINUED)


def tallied(
    verdicts: dict[str, tuple[str, str]], logs: dict[str, str | None]
) -> dict[str, Any]:
    """How a run's tests ended, for its document: how many in each state, each that
    fails the run with the first line of what its last failing run said and the
    file that has its shard's output, and those that were flaky. logs has the
    tests that count, in the shards' order, each with that file: None for a shard
    that didn't come back."""
    states = {nodeid: verdicts[nodeid][0] for nodeid in logs}
    counts = Counter(states.values())
    failures = [
        {
            "nodeid": nodeid,
            "outcome": state,
            "message": verdicts[nodeid][1].partition("\n")[0],
            "log": logs[nodeid],
        }
        for nodeid, state in states.items()
        if state in FAILED or state == "not_run"
    ]
    return {
        "outcomes": {state: counts[state] for state in (*FINE, *FAILED, "not_run")},
        "failures": failures,
        "flaky": [nodeid for nodeid, state in states.items() if state == "flaky"],
    }


def print_result(
    meter: progress.Meter, code: int, tests: int, rest: dict[str, Any]
) -> None:
    """Write what a run of test comes to on stdout, as one JSON document: its exit
    code, how many tests it has, the seconds it took and the dollars it has billed
    so far, then the rest."""
    now = time.monotonic()
    head = {"exit_code": code, "tests": tests, "seconds": round(now - meter.began)}
    billed = float(round(meter.dollars(now), 2))
    print(json.dumps({**head, "cost_usd": billed, **rest}, indent=2), flush=True)


def execute(
    workers: Fleet,
    shards: list[Shard],
    told: dict[str, Any],
    directory: Path,
    meter: progress.Meter,
    resources: Resources,
    uncollected: list[str],
    max_containers: int = 0,
    procs: int = 1,
    slow: bool = False,
) -> int:
    """Run the shards, logging each failure as its shard finishes, with every shard's
    output and reports kept in the directory. Write the run's document to stdout,
    which has each test that failed or didn't run and the files in uncollected,
    and return the exit code: 1 if there is one of either."""
    (directory / "reports").mkdir(parents=True)
    state = progress.Running(meter, shards, max_containers=max_containers, procs=procs)
    containers: set[str] = set()
    cores: dict[int, float] = {}  # per-shard CPU cores used, by shard number
    memory: dict[int, float] = {}  # peak container RAM in GiB
    gpu_memory: dict[int, float] = {}  # peak container GPU memory in GiB
    verdicts: dict[str, tuple[str, str]] = {}
    shard_failures: dict[int, dict[str, Any]] = {}
    stopped: KeyboardInterrupt | None = None
    try:
        for ran in run(workers, told, state):
            if isinstance(ran, Exception):  # which doesn't say whose shard it was
                log.error("Modal lost a shard: %r", ran)
                continue
            number, code = ran["shard"], ran["code"]
            ended = number, ran["seconds"], ran["container"], code
            log.debug("shard %d took %.0f s on container %s: exit code %s", *ended)
            cores[number], memory[number] = ran["cores"], ran["memory"] / 1024
            if ran["gpu_memory"]:
                gpu_memory[number] = ran["gpu_memory"] / 1024
            used = number, ran["cores"], ran["memory"], ran["gpu_memory"]
            log.debug("shard %d used %.1f cores, %d MiB, and %d MiB of a GPU", *used)
            containers.add(ran["container"])
            raw_output = gzip.decompress(ran["output"])
            output = directory / f"shard-{number}.log"
            output.write_bytes(raw_output)
            for name, report in ran["reports"].items():
                (directory / "reports" / name).write_text(report)
            found = outcomes(ran["reports"], shards[number - 1].nodeids())
            for nodeid, (outcome, said) in found.items():
                if outcome in FAILED:
                    # The run's first failure rings the bell: you may be elsewhere
                    ring = None if state.failed else RING
                    log.error("failed: %s", nodeid, extra=ring)
                    log.error("  %s", said.partition("\n")[0])
                    state.failed += 1
                elif outcome == "flaky":
                    log.warning("flaky: %s", nodeid)
            shard_failed = any(outcome in FAILED for outcome, _ in found.values())
            missing = sum(outcome == "not_run" for outcome, _ in found.values())
            limit = (
                worker.SLOW_GIVE_UP_SECONDS if slow else worker.GIVE_UP_SECONDS
            ) // 60
            how = f"stopped after {limit} min" if code is None else f"exited {code}"
            if missing:
                lost = number, how, count(missing, "test"), output
                log.error("shard %d %s: %s didn't run, see %s", *lost)
                for line in raw_output.decode(errors="replace").splitlines():
                    if (idx := line.find("ERROR: not found:")) >= 0:
                        log.error("  %s", line[idx:])
                state.failed += missing
            elif code != 0 and not shard_failed:
                # Shard failed or timed out after every test reported (e.g. crash at
                # exit, class teardown hang, or later-backend startup hang)
                ring = None if state.failed else RING
                log.error(
                    "shard %d %s after all tests reported, see %s",
                    number,
                    how,
                    output,
                    extra=ring,
                )
                state.failed += 1
                shard_failures[number] = {
                    "nodeid": f"shard {number}",
                    "outcome": "timed_out" if code in (None, 124) else "crashed",
                    "message": how,
                    "log": str(output),
                }
            verdicts.update(found)  # last: a shard counts once all of this is done
    except KeyboardInterrupt as stop:  # the summary of the shards that count follows
        stopped = stop
    logs: dict[str, str | None] = {}  # each test that counts: its shard's output
    for number, shard in enumerate(shards, 1):
        output = directory / f"shard-{number}.log"
        back = str(output) if output.exists() else None
        for nodeid in shard.nodeids():
            if stopped and nodeid not in verdicts:  # its shard was still to come
                continue
            verdicts.setdefault(nodeid, ("not_run", ""))
            logs[nodeid] = back
    result = tallied(verdicts, logs)
    if shard_failures:
        result["failures"].extend(shard_failures[n] for n in sorted(shard_failures))
    failed = result["failures"] or uncollected
    code = INTERRUPTED if stopped else 1 if failed else 0
    places = {
        "not_collected": uncollected,
        "logs": str(directory),
        "modal": workers.address,
    }
    # Before the summary, which is the last a run writes, wherever stdout goes
    print_result(meter, code, len(verdicts), {**result, **places})
    if stopped:
        total = sum(shard.size for shard in shards)
        left = f"{total - len(verdicts):,}", count(total, "test")
        log.warning("stopped by Ctrl-C: %s of %s did not run", *left)
    beyond(cores, resources.cpu, "cores", "--cpu")
    beyond(memory, resources.memory / 1024, "GiB of memory", "--memory")
    if resources.gpu is not None and gpu_memory:
        gpu_gib = GPUS[gpu_name(resources.gpu)].memory_gib
        beyond(
            gpu_memory,
            round(gpu_gib * GPU_MEMORY_WARN_RATIO, 1),
            "GiB of GPU memory",
            "--cpu",
        )
    now, used = time.monotonic(), containers | set(state.containers)
    log.debug("on %s: %s", meter.named(len(used)), meter.where())
    tests, took = count(len(verdicts), "test"), progress.span(now - meter.began)
    words = magenta(meter.cost(now)), dim("for"), bold(tests), dim("in"), took
    ring = None if stopped else RING  # the run's end rings the bell as well
    log.info("%s%s", " ".join(words), dim(":") if verdicts else "", extra=ring)
    tally = Counter(outcome for outcome, _ in verdicts.values())
    counts = {o: f"{n:,} {o.replace('_', ' ')}" for o, n in tally.items()}
    # Under it the states that need no look, then in red those that fail the run
    fine = [counts[o] for o in FINE if o in counts]
    bad = [red(counts[o].upper()) for o in (*FAILED, "not_run") if o in counts]
    if shard_failures:
        bad.append(red(count(len(shard_failures), "shard error").upper()))
    for states in filter(None, (fine, bad)):
        log.info("%s", dim(" • ").join(states), extra=CONTINUED)
    for name, where in (("Logs", directory), ("Modal", workers.address)):
        log.info("%s", dim(str(where)), extra={**CONTINUED, "margin": name})
    if stopped:
        raise stopped
    return code


def _print_list(
    meter: progress.Meter,
    code: int,
    shards: list[Shard],
    failed: list[str],
    address: str | None,
    cap: int | None,
    procs: int,
    rate: Decimal,
) -> None:
    listed = [
        {"seconds": round(shard.seconds), "pool": shard.pool, "tests": shard.nodeids()}
        for shard in shards
    ]
    longest = wall_seconds(shards, cap, procs)
    cost = float(round(priced(shards, rate, procs, cap), 2))
    estimate = {"seconds": longest, "cost_usd": cost}
    places = {"not_collected": failed, "modal": address}
    total = sum(shard.size for shard in shards)
    print_result(meter, code, total, {"estimate": estimate, "shards": listed, **places})


def run_tests(
    image: Build,
    commit: str,
    resources: Resources,
    names: dict[str, list[str]],
    pytest_args: list[str],
    ramjet_dir: Path,
    environ: Mapping[str, str],
    listing: bool,
    rate: Decimal,
    built: Decimal,
    *,
    max_containers: int | None = None,
    no_periodic: bool = False,
    dir_files: Collection[str] | None = None,
) -> int:
    """Run the tests asked for on Modal pools, or list the shards."""
    if no_periodic:
        pytest_args = with_marker(pytest_args, EXCLUDE_PERIODIC_MARKER)
    idle = SCALEDOWN_SECONDS if listing else HANDOVER_SECONDS
    caller_env, defaults, unset_env = container_env(
        environ, resources.gpu, names, pytest_args, dir_files=dir_files
    )
    env = dict(sorted({**defaults, **caller_env}.items()))
    slow = env.get("PYTORCH_TEST_WITH_SLOW") == "1"
    if env:
        pairs = [f"{name}={shlex.quote(value)}" for name, value in env.items()]
        log.info("env: %s", pairs[0])
        for pair in pairs[1:]:
            log.info("     %s", pair, extra=CONTINUED)
    direct, to_collect = partition(names, pytest_args, caller_env=caller_env)
    extra = overridden_targets(names, defaults)
    extra_direct, extra_collect = partition(extra, pytest_args, caller_env=caller_env)
    if direct:
        n_direct = sum(map(len, direct.values()))
        log.debug(
            "skipping collection for %s of %s",
            count(n_direct, "test"),
            count(len(direct), "file"),
        )
    procs = at_once(resources, quiet=True)
    cap = container_cap(max_containers)
    with contextlib.ExitStack() as stack:

        def boot(procs: int, cap: int | None) -> Fleet:
            started = fleet(image, commit, resources, ramjet_dir, idle, env, procs, cap)
            return stack.enter_context(started)

        workers: Fleet | None = None
        if not to_collect:
            # Fast path: every target is a fully qualified test, so skip collection
            # completely (and skip booting Modal altogether for --list)
            meter = progress.Meter(resources.gpu, rate, built)
            needs_times = listing or any(
                len(ids) > DIRECT_NOSPLIT for ids in direct.values()
            )
            estimates = (
                timed(direct, resources, slow=slow)
                if needs_times
                else {
                    name: [(nid, SLOWDOWN * GUESS_SECONDS) for nid in ids]
                    for name, ids in direct.items()
                }
            )
            shards = _pack_direct(estimates, cap, unset_env=unset_env)
            procs, failed, code = 1, [], 0
        else:
            # Query ClickHouse test times on a daemon thread in parallel with
            # container boot and collection so early exit never blocks on it
            prefetched = Prefetched()
            device = GPUS[gpu_name(resources.gpu)].device_name if resources.gpu else ""
            gpus = gpu_count(resources.gpu)

            def _prefetch() -> None:
                try:
                    prefetch_files = {
                        f"test/{name}.py": PREFETCH_TESTS_PER_FILE
                        for name in to_collect
                    } | {f"test/{name}.py": len(ids) for name, ids in direct.items()}
                    prefetched.data = times.fetch(
                        prefetch_files, device, gpus, slow=slow
                    )
                finally:
                    prefetched.done.set()

            threading.Thread(
                target=_prefetch, name="ramjet-prefetch", daemon=True
            ).start()
            workers = boot(procs, cap)
            meter = progress.Meter(resources.gpu, rate, built)
            # Single-batch collection runs on the main pool so the warm container
            # immediately serves the first shards with zero extra cold-start wait
            few = len(to_collect) <= CALL_FILES
            collectors = workers.pool if few else workers.collector
            found = gather(
                collectors, resources, to_collect, pytest_args, meter, unset_env
            )
            failed = list(found.failed)
            extra_shards: list[Shard] = []
            if extra:
                # The node ids run without ramjet's defaults, less the tests that
                # their file's own collection has
                no_defaults = dict.fromkeys(extra, tuple(sorted(defaults)))
                extra_found = Found()
                if extra_collect:
                    extra_found = gather(
                        collectors,
                        resources,
                        extra_collect,
                        pytest_args,
                        meter,
                        no_defaults,
                    )
                    failed = list(dict.fromkeys([*failed, *extra_found.failed]))
                left: dict[str, list[str]] = {}
                for name, ids in {**extra_found.kept, **extra_direct}.items():
                    seen = set(found.kept.get(name, ()))
                    if rest := [nid for nid in ids if nid not in seen]:
                        left[name] = rest
                if left:
                    seconds = timed(
                        left,
                        resources,
                        prefetched,
                        subproc=extra_found.subproc,
                        starts=extra_found.starts,
                        slow=slow,
                    )
                    collected = {n: seconds[n] for n in left if n in extra_found.kept}
                    named = {n: seconds[n] for n in left if n in extra_direct}
                    extra_shards = [
                        *sharded(
                            collected,
                            extra_found.alone,
                            extra_found.serial,
                            None if cap is None else cap * procs,
                            starts=extra_found.starts,
                            solo_slots=cap,
                            unset_env=no_defaults,
                        ),
                        *_pack_direct(named, cap, unset_env=no_defaults),
                    ]
            code = 1 if failed else 0
            shards = []
            if found.kept or direct:
                shards = plan(
                    found,
                    resources,
                    procs,
                    cap,
                    prefetched,
                    direct,
                    unset_env=unset_env,
                    slow=slow,
                )
            shards = sorted([*shards, *extra_shards], key=lambda shard: -shard.seconds)
        if shards:
            _log_plan(shards, cap, procs, rate)
        address = workers.address if workers is not None else None
        if listing:
            _print_list(meter, code, shards, failed, address, cap, procs, rate)
            return code
        if not shards:  # a run without tests has no directory
            places = {"not_collected": failed, "logs": None, "modal": address}
            print_result(meter, code, 0, {**tallied({}, {}), **places})
            return code
        if workers is None:
            if cap is not None:
                cap = min(cap, len(shards))
            workers = boot(1, cap)
        directory = ramjet_dir / time.strftime("test-%Y%m%d-%H%M%S")
        # Single-process per Modal call; Modal handles concurrency via max_inputs
        threads = max(resources.cpu // procs, THREADS)
        told = {"args": pytest_args, "threads": threads}
        return execute(
            workers,
            shards,
            told,
            directory,
            meter,
            resources,
            failed,
            max_containers=cap or 0,
            procs=procs,
            slow=slow,
        )
