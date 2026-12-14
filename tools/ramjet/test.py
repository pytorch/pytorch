"""ramjet test: run the tests under the paths you name on Modal containers, or list
the shards. Containers use Modal's native input concurrency (@modal.concurrent) so
each call runs one pytest process and idle slots immediately pull the next shard,
while @serialTest and alone files run isolated on single-input containers."""

import ast
import contextlib
import gzip
import heapq
import itertools
import json
import logging
import math
import queue as stdlib_queue
import random
import shlex
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple, TYPE_CHECKING, TypeVar
from urllib.request import urlopen

import modal

from tools.ramjet import lineage, progress, sync, times, timing_store, worker
from tools.ramjet.common import count, INTERRUPTED, repo_root
from tools.ramjet.logger import (
    bold,
    CONTINUED,
    detail_level,
    dim,
    log,
    magenta,
    red,
    RING,
)
from tools.ramjet.run import (
    CPU_CHOICES,
    gpu_count,
    gpu_name,
    GPUS,
    MEMORY_CHOICES,
    Resources,
    resources as size_container,
)
from tools.stats.import_test_stats import GENERATED_STATS_URL, TEST_TIMES_FILE
from tools.testing.discover_tests import TESTS


if TYPE_CHECKING:
    from tools.ramjet.stress import Trial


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
# The default may trade this much estimated execution time for cheaper shards.
MAX_SLOWDOWN_PERCENT = 5
# Cap files packed into one multi-file shard so one slow/retrying/hanging file
# cannot stall or abort a large bundle of unrelated small files
MAX_FILES_PER_SHARD = 8
START_OVERHEAD_RATIO = 3.0
# Per-process startup inside run_test.py is ~half of --collect-only (which also
# prints every nodeid)
COLLECT_STARTUP_RATIO = 0.5
GPU_MEMORY_WARN_RATIO = 0.9
QUEUE_ITEMS = 5000  # what a Modal Queue holds at most: all there is, in one call
# Python, torch and pytest startup per file inside run_test.py.
START_SECONDS = 8.0
# Rounded mean of per-case medians from CPU, T4, L4 and A10G Modal runs.
GUESS_SECONDS = 0.1
MIN_FILE_SAMPLES = 5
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


class Fleet(NamedTuple):
    collector: modal.Cls  # max_inputs=1: multi-batch collect and solo shards
    pool: modal.Cls  # max_inputs=procs: concurrent worker pool
    address: str
    cap: int | None = None
    app: modal.App | None = None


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
    ci_seconds: dict[str, float] = field(default_factory=dict)
    scoped: set[str] = field(default_factory=set)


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


def _device_target(nodeid: str, fingerprint: str | None) -> str | None:
    """Opt in only for modules that finish generating device classes and run
    them directly. Other modules can use generated methods to build more tests."""
    file, suite, case = worker.identity(nodeid)
    if (
        nodeid.count("::") != 2
        or not suite.isidentifier()
        or not case.isidentifier()
        or file.startswith("test/distributed/")
    ):
        return None
    try:
        source = (repo_root() / file).read_bytes()
        if (
            times.digest(source) != fingerprint
            or b"instantiate_device_type_tests" not in source
        ):
            return None
        tree = ast.parse(source)
        body = tree.body
    except (OSError, SyntaxError, ValueError):
        return None

    main = body[-1] if body else None
    if (
        not isinstance(main, ast.If)
        or ast.unparse(main.test) != "__name__ == '__main__'"
    ):
        return None
    if ast.unparse(main.body[-1]) != "run_tests()":
        return None
    for stmt in main.body[:-1]:
        if not isinstance(stmt, ast.Assign) or not isinstance(stmt.value, ast.Constant):
            return None

    classes = {s.name: s for s in body if isinstance(s, ast.ClassDef)}
    if suite in classes or any(
        isinstance(s, ast.FunctionDef) and s.name == "load_tests" for s in body
    ):
        return None
    # Every generator must be in the final block. Earlier or conditional
    # generation can feed other tests, including those built from a class's dir().
    generators: set[ast.expr] = set()
    receivers = {"self", "cls", suite}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "instantiate_device_type_tests":
            generators.add(node)
        elif isinstance(node, ast.Attribute):
            if node.attr == "instantiate_device_type_tests":
                return None
            if (
                isinstance(node.value, ast.Name)
                and node.value.id in receivers
                and (node.attr.startswith("test") or node.attr == "__dict__")
            ):
                return None
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"dir", "vars"}:
                return None
            if (
                node.func.id in {"getattr", "hasattr"}
                and node.args
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in receivers
            ):
                return None
    matched = False
    for stmt in body[-len(generators) - 1 : -1]:
        if not (
            isinstance(stmt, ast.Expr)
            and isinstance(call := stmt.value, ast.Call)
            and call.func in generators
            and len(call.args) >= 2
            and ast.unparse(call.args[1]) == "globals()"
        ):
            return None
        generators.remove(call.func)
        name = ast.unparse(call.args[0])
        cls = classes.get(name)
        if cls is None or [ast.unparse(b) for b in cls.bases] != ["TestCase"]:
            return None
        if suite.startswith(name) and suite[len(name) :].isupper():
            matched |= any(
                isinstance(s, ast.FunctionDef)
                and s.name.startswith("test")
                and case.startswith(s.name + "_")
                for s in cls.body
            )
    return nodeid.removeprefix("test/") if matched and not generators else None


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
        if name.startswith(PASSED) and not lineage.is_secret_env(name)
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
    """Only an explicit positive cap applies before collection."""
    return max_containers if max_containers and max_containers > 0 else None


@contextlib.contextmanager
def fleet(
    image: lineage.Build,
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
                yield Fleet(collector, pool, app.get_dashboard_url(), cap, app)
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


@dataclass
class RunTimes:
    """Read the shared history once and collect this run's observations separately."""

    profile: str
    sources: dict[str, str]
    slow: bool = False
    build_key: str = ""
    test_env: dict[str, str] = field(default_factory=dict)
    subproc: set[str] = field(default_factory=set)
    history: times.History = field(default_factory=times.History)
    related: times.History = field(default_factory=times.History)
    observed: times.Timings = field(default_factory=dict)
    hits: int = 0

    def group(self, name: str, pool: str, unset: Collection[str] = ()) -> times.Group:
        settings = {k: v for k, v in self.test_env.items() if k not in unset}
        return times.Group(
            times.digest(f"test/{name}.py"),
            self.sources.get(name, ""),
            pool,
            name in self.subproc,
            self.slow,
            (lineage.key(self.build_key, settings),),
        )

    def record(
        self,
        shard: Shard,
        durations: dict[str, int],
        verdicts: dict[str, tuple[str, str]],
    ) -> None:
        for name, ids in shard.tests.items():
            if name not in self.sources:
                continue
            group = self.group(name, shard.pool, shard.unset_env)
            skipped = _skip_group(group)
            for nid in ids:
                if nid in durations:
                    key = skipped if verdicts[nid][0] == "skipped" else group
                    self.observed.setdefault(key, {})[times.digest(nid)] = durations[
                        nid
                    ]

    def save(self) -> None:
        if not self.observed:
            return

        def upload() -> None:
            try:
                timing_store.save(
                    self.profile, times.encode(self.profile, self.observed)
                )
            except Exception as error:
                log.debug("could not share test timings: %s", error)

        # A storage outage must not block a completed test run.
        thread = threading.Thread(target=upload, name="ramjet-times", daemon=True)
        thread.start()
        thread.join(timeout=10)


def _skip_group(group: times.Group) -> times.Group:
    # A skip on one device tells us nothing about a pass on a different device.
    return replace(group, modes=tuple(sorted((*group.modes, "skipped"))))


def _sources(commit: str, names: Collection[str]) -> dict[str, str]:
    """Hash the exact files the workers receive, even if edited during a build."""
    sources = {}
    try:
        with subprocess.Popen(
            ["git", "cat-file", "--batch"],
            cwd=repo_root(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as git:
            if not git.stdin or not git.stdout:
                return {}
            for name in names:
                if "\n" in name:
                    continue
                git.stdin.write(f"{commit}:test/{name}.py\n".encode())
                git.stdin.flush()
                header = git.stdout.readline().split()
                if len(header) == 3 and header[1] == b"blob":
                    data = git.stdout.read(int(header[2]))
                    if git.stdout.read(1) != b"\n":
                        break
                    sources[name] = times.digest(data)
    except (OSError, ValueError) as error:
        log.debug("could not fingerprint test files: %s", error)
    return sources


def _timings(
    resources: Resources,
    procs: int,
    threads: int,
    env: Mapping[str, str],
    sources: dict[str, str],
    build_key: str,
) -> RunTimes:
    gpu = resources.gpu
    device = f"{GPUS[gpu_name(gpu)].rate_name}x{gpu_count(gpu)}" if gpu else "cpu"
    profile = f"{device}-c{resources.cpu}-m{resources.memory}-p{procs}-t{threads}"
    settings = {k: v for k, v in env.items() if k.startswith("PYTORCH_TEST_")}
    slow = env.get("PYTORCH_TEST_WITH_SLOW") == "1"
    return RunTimes(profile, sources, slow, build_key, settings)


def _ci_times(files: Collection[str]) -> dict[bool, dict[str, float]]:
    # Use the public artifact from run_test.py without its stdout or cache writes.
    try:
        with urlopen(f"{GENERATED_STATS_URL}/{TEST_TIMES_FILE}", timeout=5) as response:
            stats = json.loads(response.read(8 << 20))
        totals: dict[bool, dict[str, float]] = {False: {}, True: {}}
        for job, configs in stats.items():
            # The all-machine average alone underestimates some compiler suites.
            if job != "default" and not (
                job.startswith("linux-")
                and "-gcc" in job
                and "-debug" not in job
                and "-slow-gradcheck" not in job
            ):
                continue
            targets = totals.values() if job == "default" else (totals["-cuda" in job],)
            durations = configs.get("default", {})
            for name in files:
                seconds = durations.get(name)
                if isinstance(seconds, (float, int)) and 0 < seconds < 86400:
                    for target in targets:
                        target[name] = max(target.get(name, 0), seconds)
        return totals
    except Exception as error:
        log.debug("could not read CI file times: %s", error)
        return {False: {}, True: {}}


def _prefetch(
    timings: RunTimes, files: Collection[str] = (), *, gpu: bool = False
) -> Callable[[], dict[str, float]]:
    """Overlap shared storage with collection. Never change estimates mid-plan."""
    result = None
    ci: dict[str, float] = {}

    def fetch_ci() -> None:
        nonlocal ci
        ci = _ci_times(files)[gpu]

    def fetch() -> None:
        nonlocal result
        try:
            result = timing_store.fetch(timings.profile)
        except Exception as error:
            log.debug("could not read shared test timings: %s", error)

    thread = threading.Thread(target=fetch, name="ramjet-prefetch", daemon=True)
    thread.start()
    if files:
        threading.Thread(target=fetch_ci, name="ramjet-prefetch", daemon=True).start()

    def finish() -> dict[str, float]:
        thread.join(5)
        if result is not None:
            timings.history, timings.related = result
        else:
            log.debug("planning without shared test timings")
        return ci

    return finish


def timed(
    kept: dict[str, list[str]],
    timings: RunTimes,
    found: Found,
    cold_pool: dict[str, list[str]] | None = None,
    unset_env: Mapping[str, tuple[str, ...]] | None = None,
) -> dict[str, Tests]:
    """Use observed Modal seconds, separating solo and pooled work even within a file."""
    slow_tests = {} if timings.slow else _load_slow_tests()
    same = other = previous = inferred = cold = skips = 0
    estimates = {}
    for name, ids in kept.items():
        unset = (unset_env or {}).get(name, ())
        pool = timings.group(name, "pool", unset)
        solo = timings.group(name, "solo", unset)
        marked = found.serial.get(name, set())
        isolated = name in found.alone or name not in found.kept
        groups = [solo if isolated or nid in marked else pool for nid in ids]
        skipped = {g: _skip_group(g) for g in (pool, solo)}
        seconds: list[float | None] = []
        known: dict[times.Group, list[float]] = {pool: [], solo: []}
        missing: Counter[times.Group] = Counter()
        for nid, group in zip(ids, groups):
            if slow_tests and _is_slow_test(nid, slow_tests):
                seconds.append(0.0)
                continue
            key = times.digest(nid)
            value = timings.history.seconds(group, key)
            if value is not None:
                same += 1
            else:
                skip = timings.history.seconds(skipped[group], key)
                if skip is not None:
                    seconds.append(skip)
                    skips += 1
                    continue
                value = timings.related.seconds(group, key)
                other += value is not None
            if value is not None:
                known[group].append(value)
            else:
                missing[group] += 1
                # An older revision can predict this case, but shouldn't
                # supply the file median for newly introduced cases.
                value = timings.history.previous_seconds(group, key)
                previous += value is not None
            seconds.append(value)
        # A focused run of a handful of slow cases can badly overprice a whole file.
        medians = {
            group: statistics.median(samples)
            for group, samples in known.items()
            if len(samples) >= max(MIN_FILE_SAMPLES, missing[group])
        }
        # A cold compiler file can take hours. For a partial selection, bound
        # the whole-file estimate by the work expected for the selected count.
        scale = math.sqrt(max(1, len(ids)))
        fallback = 4.0 if name.startswith("inductor/") else min(1.0, 32 / scale)
        guess = fallback
        if ids and (total := found.ci_seconds.get(name)):
            baseline = min(GUESS_SECONDS, START_SECONDS / scale)
            guess = max(baseline, total / len(ids))
            if name in found.scoped:
                guess = min(guess, fallback)
        extra = (
            max(START_SECONDS, found.starts.get(name, START_SECONDS))
            if name in timings.subproc
            else 0.0
        )
        tests = []
        for nid, group, value in zip(ids, groups, seconds):
            if value is None:
                if group in medians:
                    value = medians[group]
                    inferred += 1
                else:
                    value = guess
                    cold += 1
                    if cold_pool is not None and group == pool and not extra:
                        cold_pool.setdefault(name, []).append(nid)
            tests.append((nid, value + extra))
        estimates[name] = tests
    timings.hits += same
    log.debug(
        "Modal timings for %s: %d exact, %d related GPU, %d file median, %d cold, %d prior skips, %d older revision",
        timings.profile,
        same,
        other,
        inferred,
        cold,
        skips,
        previous,
    )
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


class _File:
    """One file in one pool. Nearby limits usually give it the same split."""

    def __init__(self, name: str, tests: Tests, start: float, min_shard: float) -> None:
        self.name = name
        self.tests = tests
        self.start = max(START_SECONDS, start)
        self.body = sum(s for _, s in tests)
        self.longest = max((s for _, s in tests), default=0.0)
        target = max(min_shard, START_OVERHEAD_RATIO * self.start)
        self.natural = max(1, min(len(tests), round(self.work_shards(target))))
        self.runs: list[FileRun] = []

    def work_shards(self, target: float) -> float:
        """A test longer than the target already fills one indivisible shard."""
        if self.longest < target:
            return self.body / target
        oversized = sum(1 for _, s in self.tests if s >= target)
        rest = sum(s for _, s in self.tests if s < target)
        return oversized + rest / target

    def split(self, n: int) -> list[FileRun]:
        if len(self.runs) != n:
            self.runs = _pack_file(self.name, self.tests, self.start, n)
        return self.runs


class _Split(NamedTuple):
    """A file's cost and shard count are known before packing its tests."""

    file: _File
    parts: int
    pool: str
    unset_env: tuple[str, ...]

    @property
    def seconds(self) -> float:
        return self.file.body + self.parts * self.file.start


def _expand(plan: Sequence[Shard | _Split]) -> list[Shard]:
    shards = []
    for item in plan:
        if isinstance(item, _Split):
            for name, seconds, ids in item.file.split(item.parts):
                shards.append(Shard(seconds, {name: ids}, item.pool, item.unset_env))
        else:
            shards.append(item)
    return sorted(shards, key=lambda s: -s.seconds)


def _pack_pool(
    pool: str,
    items: dict[str, _File],
    slots: int | None,
    *,
    min_shard: float = MIN_SHARD_SECONDS,
    unset_env: tuple[str, ...] = (),
) -> list[Shard | _Split]:
    """Grow shards up to MAX_BOUND_SHARD_SECONDS before adding waves."""
    if not items:
        return []
    if slots is not None:
        slots = max(slots, 1)
    natural = {name: file.natural for name, file in items.items()}
    big_files = [name for name in items if natural[name] > 1]
    small_files = [name for name in items if natural[name] == 1]
    small_wall = sum(items[n].start + items[n].body for n in small_files)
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
        total_work = sum(items[n].body for n in big_files) + small_wall
        waves = max(1, math.ceil(total_work / (slots * bound)))
        budget = waves * slots
        target = min(max(total_work / budget, min_shard), bound)
        pack_cap = target + START_SECONDS
        # Each unsplit file can occupy at most one slot, even if it exceeds the target.
        small_bound = min(len(small_files), math.ceil(small_wall / pack_cap))
        min_n = {
            name: max(
                1,
                min(len(items[name].tests), math.ceil(items[name].work_shards(bound))),
            )
            for name in big_files
        }
        raw = {name: items[name].work_shards(target) for name in big_files}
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
    plan: list[Shard | _Split] = [
        _Split(items[name], counts[name], pool, unset_env) for name in big_files
    ]
    small_runs = [run for n in small_files for run in items[n].split(1)]
    small_groups: list[list[FileRun]] = []
    if small_runs:
        # Pack small files first-fit under pack_cap and MAX_FILES_PER_SHARD; if
        # fragmentation overshoots the remaining wave budget, pack them with LPT
        # into that many bins (still respecting MAX_FILES_PER_SHARD and
        # MAX_BOUND_SHARD_SECONDS + START_SECONDS)
        ordered = sorted(small_runs, key=lambda r: -r[1])
        shortest = ordered[-1][1]
        # Preserve first-fit order, dropping bins that cannot fit even the last file.
        loads: dict[int, float] = {}
        for run in ordered:
            for i, load in loads.items():
                if load + run[1] <= pack_cap:
                    break
            else:
                i, load = len(small_groups), 0.0
                small_groups.append([])
            group = small_groups[i]
            group.append(run)
            load += run[1]
            if len(group) < MAX_FILES_PER_SHARD and load + shortest <= pack_cap:
                loads[i] = load
            else:
                loads.pop(i, None)
        if budget is not None:
            small_budget = max(
                1,
                budget - sum(counts[n] for n in big_files),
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
    for group in small_groups:
        if len(group) == 1:
            name, _, _ = group[0]
            plan.append(_Split(items[name], 1, pool, unset_env))
            continue
        plan.append(
            Shard(
                sum(s for _, s, _ in group),
                {name: ids for name, _, ids in group},
                pool,
                unset_env,
            )
        )
    return plan


def _split_files(
    timed: dict[str, Tests],
    alone: Collection[str],
    serial: Mapping[str, set[str]],
    starts: Mapping[str, float],
) -> tuple[dict[str, _File], dict[str, _File]]:
    """Keep alone files and @serialTest tests on single-input containers."""
    pool, solo = {}, {}
    for name, tests in timed.items():
        start = starts.get(name, START_SECONDS)
        if name in alone:
            shared, isolated = [], tests
        elif marked := serial.get(name):
            shared = [t for t in tests if t[0] not in marked]
            isolated = [t for t in tests if t[0] in marked]
        else:
            shared, isolated = tests, []
        if shared:
            pool[name] = _File(name, shared, start, MIN_SHARD_SECONDS)
        if isolated:
            solo[name] = _File(name, isolated, start, SOLO_MIN_SHARD_SECONDS)
    return pool, solo


def _pack_by_env(
    pool: str,
    items: dict[str, _File],
    slots: int | None,
    unset_env: Mapping[str, tuple[str, ...]],
) -> list[Shard | _Split]:
    """Each shard runs under one subprocess environment."""
    by_env: dict[tuple[str, ...], dict[str, _File]] = {}
    for name, file in items.items():
        by_env.setdefault(unset_env.get(name, ()), {})[name] = file
    minimum = SOLO_MIN_SHARD_SECONDS if pool == "solo" else MIN_SHARD_SECONDS
    return [
        shard
        for unset, group in by_env.items()
        for shard in _pack_pool(pool, group, slots, min_shard=minimum, unset_env=unset)
    ]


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
    """Cut tests into single-process shards across concurrent and solo pools."""
    pool, solo = _split_files(timed, alone, serial, starts or {})
    planned: list[Shard | _Split] = [
        *_pack_by_env("pool", pool, slots, unset_env or {}),
        *_pack_by_env("solo", solo, solo_slots, unset_env or {}),
    ]
    return _expand(planned)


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
    shards: list[Shard | _Split] = []
    for name, tests in items.items():
        shards.extend(
            _pack_pool(
                "solo",
                {name: _File(name, tests, START_SECONDS, SOLO_MIN_SHARD_SECONDS)},
                slots,
                min_shard=SOLO_MIN_SHARD_SECONDS,
                unset_env=unset_map.get(name, ()),
            )
        )
    return _expand(shards)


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
        # One selector runs every copy made by a pytest plugin on that shard.
        for nodeid in dict.fromkeys(result["ids"]):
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


def resources(gpu: str | None, cpu: int | None, memory: int | None) -> Resources:
    return size_container(gpu, cpu, memory, default_cores_per_gpu(gpu), MIB_PER_CORE)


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
        level = detail_level.get()
        if more > procs and not quiet:
            processes = f"{procs} test process{'' if procs == 1 else 'es'}"
            verb = "fits" if least == "1 core" else "fit"
            log.log(level, "running %s at once: %s %s no more", processes, least, verb)
            log.log(level, "%s fits %d with %s", gpu, more, flags, extra=CONTINUED)
        elif procs > room and gpu_count(resources.gpu) == 1 and not quiet:
            smaller = next(
                (cpu for cpu in CPU_CHOICES if int(cpu * PROCESSES_PER_CORE) >= room),
                resources.cpu,
            )
            if smaller < resources.cpu:
                processes = f"{room} test process{'' if room == 1 else 'es'}"
                log.log(
                    level,
                    "running %s at once: %s's %d GiB fits no more",
                    processes,
                    gpu,
                    gpu_memory,
                )
                log.log(
                    level,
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


Planned = TypeVar("Planned", bound=progress.Planned | _Split)


def by_pool(shards: Sequence[Planned]) -> tuple[list[Planned], list[Planned]]:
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


def containers_needed(
    shards: Sequence[Shard | _Split], cap: int | None, procs: int
) -> int:
    """One container per procs shared shards and one per solo shard, within cap."""
    pool, solo = by_pool(shards)
    pool_n = sum(s.parts if isinstance(s, _Split) else 1 for s in pool)
    solo_n = sum(s.parts if isinstance(s, _Split) else 1 for s in solo)
    need = math.ceil(pool_n / max(procs, 1)) + solo_n
    return need if cap is None else min(need, cap)


def priced(
    shards: Sequence[Shard | _Split],
    rate: Decimal,
    procs: int = 1,
    cap: int | None = None,
) -> Decimal:
    """About what the shards cost in dollars, accounting for concurrent slots per
    container and each container's HANDOVER_SECONDS scaledown."""
    pool, solo = by_pool(shards)
    solo_s = sum(shard.seconds for shard in solo)
    need = containers_needed(shards, None, procs)
    containers = need if cap is None else min(need, cap)
    # In one wave, a container stays up for its longest shard, even if it
    # has empty slots. Assume Modal fills containers in dispatch order.
    if containers < need or any(isinstance(s, _Split) for s in pool):
        # Lower bound for unexpanded splits and multi-wave plans.
        pool_s = sum(s.seconds for s in pool) / procs
    else:
        pool_s = sum(sorted((s.seconds for s in pool), reverse=True)[::procs])
    billed = pool_s + solo_s + containers * HANDOVER_SECONDS
    return rate * Decimal(billed) / 3600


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


def _log_plan(
    shards: list[Shard], cap: int | None, procs: int, rate: Decimal
) -> dict[str, Any]:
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
    containers = containers_needed(shards, cap, procs)
    seconds = wall_seconds(shards, cap, procs)
    cost = priced(shards, rate, procs, cap)
    ctrs = count(containers, "container")
    took = progress.span(seconds)
    price = magenta(f"~${cost:.2f}")
    parts = total, count(len(shards), "shard"), f"up to {ctrs}", f"~{took}", price
    log.debug("plan: %s", dim(" • ").join(parts))
    return {"seconds": seconds, "cost_usd": cost, "containers": containers}


# A short prefix of real tests is useful only when the file can repay the
# extra process startup. Leave direct, isolated and per-test subprocesses alone.
MIN_COLD_TESTS = 2048
SAMPLE_SIZE = 128
SAMPLE_SECONDS = 10.0
SAMPLE_DEADLINE = 45.0  # minimum fallback when progress is missing


def _sample(ids: list[str], size: int, slots: int) -> list[list[str]]:
    """Stratify by test class, then mix classes across processes."""
    classes: dict[str, list[str]] = {}
    for nid in ids:
        classes.setdefault(worker.identity(nid)[1], []).append(nid)
    rng = random.Random(0)
    chosen = []
    seen = 0
    for cases in classes.values():
        seen += len(cases)
        quota = round(size * seen / len(ids)) - len(chosen)
        chosen.extend(rng.sample(cases, quota))
    rng.shuffle(chosen)
    return [chosen[i::slots] for i in range(slots)]


@dataclass
class Sampling:
    """Only the unsent suffix can change. A shard keeps its number once sent."""

    procs: int
    rate: Decimal
    shards: list[Shard] = field(default_factory=list)
    sent: int = 0
    samples: dict[str, list[int]] = field(default_factory=dict)
    pending: dict[str, _File] = field(default_factory=dict)
    unknown: dict[str, set[str]] = field(default_factory=dict)
    guesses: dict[str, float] = field(default_factory=dict)
    unset: dict[str, tuple[str, ...]] = field(default_factory=dict)
    seconds: dict[int, list[float]] = field(default_factory=dict)
    finished: set[int] = field(default_factory=set)
    deadline: float | None = None
    timeout: float = SAMPLE_DEADLINE
    staged: bool = False

    def prepare(
        self,
        shards: list[Shard],
        pool: dict[str, _File],
        cold: dict[str, list[str]],
        unset: Mapping[str, tuple[str, ...]],
    ) -> None:
        eligible = {}
        for name in sorted(cold, key=lambda n: -len(cold[n])):
            file = pool.get(name)
            if file is None or len(cold[name]) < max(
                MIN_COLD_TESTS, len(file.tests) / 2
            ):
                continue
            # A second selection of the same file can run with different defaults.
            parts = [
                s
                for s in shards
                if s.pool == "pool"
                and name in s.tests
                and s.unset_env == unset.get(name, ())
            ]
            if any(len(s.tests) != 1 for s in parts) or sum(
                s.size for s in parts
            ) != len(file.tests):
                continue
            if len(parts) >= 2:
                eligible[name] = len(parts)
        # Reserve at least two independent processes per file. Share extra
        # slots among large files rather than spending the entire sample on one.
        slots = dict.fromkeys(list(eligible)[: SAMPLE_SIZE // 20], 2)
        while sum(slots.values()) < SAMPLE_SIZE // 10:
            more = [n for n in slots if slots[n] < eligible[n]]
            if not more:
                break
            slots[max(more, key=lambda n: eligible[n] / slots[n])] += 1
        budget = SAMPLE_SIZE
        for name, width in slots.items():
            file, ids = pool[name], cold[name]
            self.timeout = max(self.timeout, file.start + 2 * SAMPLE_SECONDS)
            size = min(
                width * 12, budget * width // (sum(slots.values()) - len(self.shards))
            )
            groups = _sample(ids, size, width)
            budget -= size
            chosen = {nid for group in groups for nid in group}
            rest = [(nid, s) for nid, s in file.tests if nid not in chosen]
            self.pending[name] = _File(name, rest, file.start, MIN_SHARD_SECONDS)
            self.unknown[name] = set(ids) - chosen
            self.guesses[name] = next(s for nid, s in rest if nid in self.unknown[name])
            self.unset[name] = unset.get(name, ())
            self.samples[name] = []
            for group in groups:
                self.shards.append(
                    Shard(file.start, {name: group}, "pool", self.unset[name])
                )
                self.samples[name].append(len(self.shards))
        if not self.pending:
            return
        log.debug(
            "sampling %s across %d processes before sizing the remaining work",
            count(SAMPLE_SIZE - budget, "test"),
            len(self.shards),
        )
        self.shards.extend(
            s
            for s in shards
            if s.pool != "pool"
            or not any(
                name in self.pending and s.unset_env == self.unset[name]
                for name in s.tests
            )
        )
        self.sent = len(self.shards)
        self.shards.extend(
            _expand(_pack_by_env("pool", self.pending, None, self.unset))
        )

    def ready(self, now: float, began: float) -> bool:
        """Recheck as workers report. Never wait indefinitely for a straggler."""
        total = sum(map(len, self.samples.values()))
        if len(self.finished) == total or now - began >= self.timeout:
            return True
        if self.deadline is None and all(
            sum(bool(self.seconds.get(n)) for n in numbers) > len(numbers) / 2
            for numbers in self.samples.values()
        ):
            self.deadline = now + SAMPLE_SECONDS
        if self.deadline is not None and now >= self.deadline:
            return True
        return not self.staged and all(
            n in self.finished or sum(self.seconds.get(n, ())) >= SAMPLE_SECONDS
            for numbers in self.samples.values()
            for n in numbers
        )

    def advance(self, now: float, began: float, concurrent: float = 0.0) -> None:
        """Refit the outstanding work and release it, keeping late samples useful."""
        files = {}
        for name, file in self.pending.items():
            numbers = self.samples[name]
            observations = [row for n in numbers if (row := self.seconds.get(n))]
            guess = self.guesses[name]
            # Ignore two startup outliers per process, but still detect a
            # minority of expensive cases spread across the file.
            busy = sum(
                statistics.fmean(sorted(row)[:-2] or row) > GUESS_SECONDS
                for row in observations
            )
            estimate = guess
            if busy > len(numbers) / 2:
                # Count only observed cases. Take the median across processes
                # to limit the influence of a straggler.
                observed = statistics.median(map(statistics.fmean, observations))
                estimate = max(guess, observed)
                cold = self.unknown[name]
                tests = [(nid, estimate if nid in cold else s) for nid, s in file.tests]
                file = _File(name, tests, file.start, MIN_SHARD_SECONDS)
            log.debug(
                "sample %s: %d/%d processes reported, using %.3f s/test (was %.3f s)",
                name,
                len(observations),
                len(numbers),
                estimate,
                guess,
            )
            files[name] = file

        def pack(cap: int | None) -> list[Shard | _Split]:
            slots = cap * self.procs if cap else None
            return _pack_by_env("pool", files, slots, self.unset)

        work = sum(file.body for file in files.values())
        tail, cap = _auto_plan(pack, work, 0.0, self.procs, self.rate, concurrent)
        self.shards[self.sent :] = tail
        batch = tail
        # Let a late sample revise the second half while the first starts up.
        total = sum(map(len, self.samples.values()))
        if (
            not self.staged
            and len(self.finished) < total
            and now - began < self.timeout
            and len(tail) >= 2 * self.procs
            and self.seconds
        ):
            self.staged = True
            self.deadline = now + SAMPLE_SECONDS
            batch = tail[: len(tail) // 2]
            sent = {nid for shard in batch for nid in shard.nodeids()}
            pending = {}
            for name, original in self.pending.items():
                left = [(nid, s) for nid, s in original.tests if nid not in sent]
                if left:
                    pending[name] = _File(name, left, original.start, MIN_SHARD_SECONDS)
            self.pending = pending
        else:
            self.pending = {}
        self.sent += len(batch)
        log.debug(
            "after sampling, sending %s in %s on up to %s",
            count(sum(s.size for s in batch), "test"),
            count(len(batch), "shard"),
            count(containers_needed(batch, cap, self.procs), "container"),
        )


def plan(
    found: Found,
    resources: Resources,
    procs: int,
    max_containers: int | None,
    timings: RunTimes,
    direct: Mapping[str, list[str]],
    *,
    rate: Decimal,
    extra_shards: Sequence[Shard] = (),
    unset_env: Mapping[str, tuple[str, ...]] | None = None,
    sampling: Sampling | None = None,
) -> tuple[list[Shard], int | None]:
    """Plan single-process shards across the concurrent and solo pools
    using Modal timings and each file's measured collection time."""
    cap = container_cap(max_containers)
    if not found.kept and not direct:
        return sorted(extra_shards, key=lambda s: -s.seconds), cap
    if found.kept:
        at_once(resources)
    all_tests = {**found.kept, **direct}
    cold: dict[str, list[str]] = {}
    estimates = timed(all_tests, timings, found, cold if sampling else None, unset_env)
    collected_est = {name: estimates[name] for name in found.kept}
    direct_est = {name: estimates[name] for name in direct}
    pool, solo = _split_files(collected_est, found.alone, found.serial, found.starts)
    pool_work = sum(file.body for file in pool.values())
    solo_work = sum(s for tests in direct_est.values() for _, s in tests)
    solo_work += sum(file.body for file in solo.values())
    est_pool_n = max(len(pool), math.ceil(pool_work / MIN_SHARD_SECONDS))
    est_solo_n = max(
        len(solo) + len(direct), math.ceil(solo_work / SOLO_MIN_SHARD_SECONDS)
    )
    pool_need = math.ceil(est_pool_n / procs)

    def pack(cap: int | None) -> list[Shard | _Split]:
        pool_cap = solo_cap = cap
        if cap is not None and procs > 1:
            # Split total cap proportionally across pool and solo using estimated work
            # before sharding so neither pool over-splits for containers it won't get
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
        return [
            *_pack_by_env("pool", pool, pool_slots, unset_env or {}),
            *_pack_by_env("solo", solo, solo_slots, unset_env or {}),
            *_pack_direct(direct_est, solo_slots, unset_env=unset_env),
            *extra_shards,
        ]

    if max_containers is not None:
        return _expand(pack(cap)), cap
    shards, cap = _auto_plan(pack, pool_work, solo_work, procs, rate)
    if sampling:
        sampling.prepare(shards, pool, cold, unset_env or {})
    return shards, cap


def _auto_plan(
    pack: Callable[[int | None], list[Shard | _Split]],
    pool_work: float,
    solo_work: float,
    procs: int,
    rate: Decimal,
    concurrent: float = 0.0,
) -> tuple[list[Shard], int | None]:
    """Choose the cheapest one-wave plan within the estimated time budget."""
    cap = None
    chosen = pack(None)
    best = _expand(chosen)
    width = containers_needed(best, None, procs)
    price = priced(best, rate, procs)
    seconds = wall_seconds(best, None, procs)
    # More parallelism can't help if an already dispatched shard finishes later.
    deadline = max(concurrent, seconds + seconds * MAX_SLOWDOWN_PERCENT / 100)
    # Minimum containers to finish by the deadline even without startup.
    # wall_seconds rounds to the nearest second.
    minimum = math.ceil(pool_work / (procs * (deadline + 0.5)))
    minimum += math.ceil(solo_work / (deadline + 0.5))
    score = price, seconds, width
    for target in range(1, width):
        layout = pack(target)
        # Packing splits the target by work. Short isolated tests can require
        # more containers than their share, so size one wave from the layout.
        need = containers_needed(layout, None, procs)
        if need < minimum or need >= width:
            continue
        # Price the file splits before packing individual tests. Recheck close
        # calls since splitting changes the order of floating-point additions.
        estimate = priced(layout, rate, procs)
        if estimate > score[0] and not math.isclose(estimate, score[0]):
            continue
        candidate = _expand(layout)
        wall = wall_seconds(candidate, None, procs)
        if wall > deadline:
            continue
        cost = priced(candidate, rate, procs)
        if cost < price and (cost, wall, need) < score:
            chosen = layout
            best, cap, score = candidate, need, (cost, wall, need)
    # Give the longest pooled file any spare slots on the last container
    # if each process can still amortize startup.
    idle = -sum(s.pool == "pool" for s in best) % procs
    if idle and best[0].pool == "pool":
        for i, item in enumerate(chosen):
            if (
                not isinstance(item, _Split)
                or item.pool != "pool"
                or item.file.name not in best[0].tests
            ):
                continue
            file = item.file
            limit = int(file.work_shards(START_OVERHEAD_RATIO * file.start))
            if limit <= item.parts:
                break
            chosen[i] = item._replace(parts=min(item.parts + idle, limit))
            candidate = _expand(chosen)
            wall = wall_seconds(candidate, None, procs)
            cost = priced(candidate, rate, procs)
            if wall < score[1] and cost < score[0]:
                best, cap = candidate, score[2]
                score = cost, wall, cap
            break
    if cap is not None:
        log.debug(
            "automatic cap %d (from %d containers, %d to %d s, $%.3f to $%.3f)",
            cap,
            width,
            seconds,
            score[1],
            price,
            score[0],
        )
    elif width > 1:
        log.debug("keeping uncapped plan at %d containers", width)
    return best, cap


def _set_max_containers(instance: Any, limit: int) -> None:
    autoscaler = getattr(instance.run, "autoscaler", None)
    if autoscaler is not None:
        autoscaler.update(max_containers=limit)
    else:
        instance.update_autoscaler(max_containers=limit)


def run(
    fleet: Fleet,
    told: dict[str, Any],
    state: progress.Running,
    sampling: Sampling | None = None,
) -> Iterator[worker.Ran | Exception]:
    """Dispatch shards across their Modal pools and yield results as they arrive."""
    with modal.Queue.ephemeral() as said:

        def group_calls(
            first: int, end: int
        ) -> dict[tuple[str, tuple[str, ...]], list[tuple[Any, ...]]]:
            grouped: dict[tuple[str, tuple[str, ...]], list[tuple[Any, ...]]] = {}
            for number, shard in enumerate(state.shards[first:end], first + 1):
                solo = shard.pool == "solo" and fleet.pool is not fleet.collector
                group = "solo" if solo else "pool", shard.unset_env
                grouped.setdefault(group, []).append(
                    (number, shard.tests, said.object_id)
                )
            return grouped

        pilots = sum(map(len, sampling.samples.values())) if sampling else 0
        if sampling:
            state.released = sampling.sent
        grouped = group_calls(pilots, sampling.sent if sampling else len(state.shards))
        instances: dict[str, Any] = {}
        if pilots or any(pool == "pool" for pool, _ in grouped):
            instances["pool"] = fleet.pool()
        if any(pool == "solo" for pool, _ in grouped):
            instances["solo"] = fleet.collector()
        cap = state.max_containers or None
        if cap is not None:
            # An automatic cap is only known after the fleet has collected.
            caps: tuple[int | None, ...] = (cap,)
            if len(instances) == 2:
                caps = shard_caps(state.shards, cap, state.procs)
            for instance, share in zip(instances.values(), caps):
                if share and share != fleet.cap:
                    _set_max_containers(instance, share)

        def ask() -> None:
            total = sum(
                instance.run.get_current_stats().num_total_runners
                for instance in instances.values()
            )
            state.meter.told(total, "running")
            for word in said.get_many(QUEUE_ITEMS, block=False):
                state.report(*word[:5])
                if len(word) == 6:
                    done.put((word[0], word[5]))

        def results(
            pool: str,
            unset: tuple[str, ...],
            calls: list[tuple[Any, ...]],
            sample: bool = False,
        ) -> Iterator[Any]:
            """A group's shards, as they come back."""
            kwargs = dict(told)
            if pool == "pool" and state.procs > 1:
                kwargs["slots"] = state.procs
            if unset:
                kwargs["unset_env"] = list(unset)
            if sample:
                kwargs["sample"] = True
            options = {"kwargs": kwargs, "return_exceptions": True}
            method = instances[pool].run
            yield from method.starmap(calls, order_outputs=False, **options)

        done: stdlib_queue.Queue[
            worker.Ran | BaseException | tuple[int, list[float]] | None
        ] = stdlib_queue.Queue()
        with progress.shown(state, ask):
            # Under cap == 1 with both pools, one after the other
            serial = cap == 1 and len(instances) == 2
            if not sampling and (len(grouped) == 1 or serial):
                for group, calls in grouped.items():
                    for item in results(*group, calls):
                        state.back.append(item)
                        yield item
                return

            def pump(items: Iterator[Any]) -> None:
                try:
                    for item in items:
                        done.put(item)
                except BaseException as error:
                    done.put(error)
                finally:
                    done.put(None)

            threads = []
            remaining = 0

            def submit(items: Iterator[Any]) -> None:
                nonlocal remaining
                thread = threading.Thread(target=pump, args=(items,), daemon=True)
                threads.append(thread)
                remaining += 1
                thread.start()

            for group, calls in group_calls(0, pilots).items():
                submit(results(*group, calls, sample=True))
            for group, calls in grouped.items():
                submit(results(*group, calls))
            pilot_start = None
            while remaining or (sampling and sampling.pending):
                waiting = sampling and sampling.pending
                now = time.monotonic()
                if waiting and pilot_start is None:
                    # Exclude queueing time when a worker reports starting.
                    pilot_start = next(
                        (f.since for n, f in state.started.items() if n <= pilots),
                        None,
                    )
                began = state.began if pilot_start is None else pilot_start
                if (
                    sampling
                    and waiting
                    and (not remaining or sampling.ready(now, began))
                ):
                    first = sampling.sent
                    back = state.returned()
                    active = state.started
                    concurrent = max(
                        (
                            state.shards[n - 1].seconds
                            - (now - active[n].since if n in active else 0)
                            for n in range(pilots + 1, first + 1)
                            if n not in back
                        ),
                        default=0.0,
                    )
                    sampling.advance(now, began, concurrent)
                    state.resize()
                    state.released = sampling.sent
                    for group, calls in group_calls(first, sampling.sent).items():
                        submit(results(*group, calls))
                    continue
                try:
                    item = done.get(timeout=1 if waiting else None)
                except stdlib_queue.Empty:
                    continue
                if item is None:
                    remaining -= 1
                    continue
                if isinstance(item, tuple):
                    number, elapsed = item
                    if sampling and elapsed and number not in sampling.finished:
                        sampling.seconds[number] = elapsed
                    continue
                if isinstance(item, BaseException) and not isinstance(item, Exception):
                    raise item
                if (
                    sampling
                    and not isinstance(item, Exception)
                    and item["shard"] <= pilots
                ):
                    number = item["shard"]
                    sampling.finished.add(number)
                    sampling.seconds[number] = (
                        item.get("sample_seconds", []) if item["code"] == 0 else []
                    )
                state.back.append(item)
                yield item
            for thread in threads:
                thread.join()


class _Attempt(NamedTuple):
    start: int
    rerun: int
    outcome: str
    summary: str
    report: str
    elapsed: int  # milliseconds, or 0 without a usable duration


def outcomes(
    reports: dict[str, str],
    sent: list[str],
    durations: dict[str, int] | None = None,
    backend_counts: Mapping[str, int] | None = None,
    *,
    trial: "Trial | None" = None,
) -> dict[str, tuple[str, str]]:
    """Each test sent to a shard, with its outcome and what its last failing run
    said, from torchci's reports: the outcome of its last run, flaky if that one
    passed after one that failed, and not_run without any."""
    keys: dict[worker.Test, str] = {}
    ambiguous = set()
    for nodeid in sent:
        key = worker.identity(nodeid)
        if key in keys:
            ambiguous.add(nodeid)
        keys[key] = nodeid
    runs: dict[str, list[_Attempt]] = {}
    for name, report in reports.items():
        for line in report.split("\n"):  # splitlines also breaks inside strings
            try:
                run = json.loads(line)
            except ValueError:  # empty, or torn as its process died
                continue
            if run["type"] != "run":
                continue
            key = run.get("file"), run.get("suite"), run.get("case_name")
            if trial is not None:
                # Count even runs outside the shard's assigned IDs.
                trial.executions += 1
                trial.retried |= run["rerun_number"] != 0
            if key in keys:
                start, end = run["started_at"], run.get("ended_at")
                elapsed = 0
                if type(start) is int and type(end) is int and end >= start:
                    elapsed = max(1, end - start)
                attempt = _Attempt(
                    start,
                    run["rerun_number"],
                    run["outcome"],
                    run["outcome_summary"],
                    name,
                    elapsed,
                )
                runs.setdefault(keys[key], []).append(attempt)
    verdicts = {}
    for nodeid in sent:
        attempts = sorted(runs.get(nodeid, []))
        # Multi-backend handlers (test_distributed) run the same nodeid under
        # each backend; a trailing skip on another backend should not mask a
        # pass or failure from an earlier backend
        non_skip = [a for a in attempts if a.outcome != "skipped"]
        effective = non_skip or attempts
        failures = [a.summary for a in effective if a.outcome in FAILED]
        outcome = effective[-1].outcome if effective else "not_run"
        if outcome == "passed" and failures:
            outcome = "flaky"
        said = failures[-1] if failures else effective[-1].summary if effective else ""
        verdicts[nodeid] = outcome, said
        if durations is None or nodeid in ambiguous or not attempts:
            continue
        if any(
            a.rerun != 0 or not a.elapsed or a.outcome not in ("passed", "skipped")
            for a in attempts
        ):
            continue
        if len(attempts) > 1:
            # test_distributed runs backends sequentially in separate processes.
            file = nodeid.partition("::")[0]
            if not backend_counts or len(attempts) > backend_counts.get(file, 1):
                continue
            if len({a.report for a in attempts}) != len(attempts):
                continue
            pairs = itertools.pairwise(attempts)
            if any(a.start + a.elapsed > b.start for a, b in pairs):
                continue
        total = sum(a.elapsed for a in attempts)
        if total <= times.MAX_MS:
            durations[nodeid] = total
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
    timings: RunTimes | None = None,
    sampling: Sampling | None = None,
    trial: "Trial | None" = None,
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
        for ran in run(workers, told, state, sampling):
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
            shard = shards[number - 1]
            durations: dict[str, int] = {}
            found = outcomes(
                ran["reports"],
                shard.nodeids(),
                durations,
                ran.get("backend_counts"),
                trial=trial,
            )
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
            if timings:
                timings.record(shard, durations, found)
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
    used = containers | set(state.containers)
    # Before the summary, which is the last a run writes, wherever stdout goes
    if trial is None:
        print_result(meter, code, len(verdicts), {**result, **places})
    elif not stopped:
        pilots = sum(map(len, sampling.samples.values())) if sampling else 0
        sampled = sum(shard.size for shard in shards[:pilots])
        trial.finish(
            state, verdicts, {**result, **places, "containers": len(used)}, sampled
        )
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
    now = time.monotonic()
    log.debug("on %s: %s", meter.named(len(used)), meter.where())
    tests, took = count(len(verdicts), "test"), progress.span(now - meter.began)
    words = magenta(meter.cost(now)), dim("for"), bold(tests), dim("in"), took
    level = logging.INFO if code or result["flaky"] else detail_level.get()
    ring = RING if not stopped and level == logging.INFO else None
    log.log(level, "%s%s", " ".join(words), dim(":") if verdicts else "", extra=ring)
    tally = Counter(outcome for outcome, _ in verdicts.values())
    counts = {o: f"{n:,} {o.replace('_', ' ')}" for o, n in tally.items()}
    # Under it the states that need no look, then in red those that fail the run
    fine = [counts[o] for o in FINE if o in counts]
    bad = [red(counts[o].upper()) for o in (*FAILED, "not_run") if o in counts]
    if shard_failures:
        bad.append(red(count(len(shard_failures), "shard error").upper()))
    for states in filter(None, (fine, bad)):
        log.log(level, "%s", dim(" • ").join(states), extra=CONTINUED)
    for name, where in (("Logs", directory), ("Modal", workers.address)):
        log.log(level, "%s", dim(str(where)), extra={**CONTINUED, "margin": name})
    if stopped:
        raise stopped
    return code


def _print_list(
    meter: progress.Meter,
    code: int,
    shards: list[Shard],
    failed: list[str],
    address: str | None,
    estimate: dict[str, Any],
) -> None:
    listed = [
        {"seconds": round(shard.seconds), "pool": shard.pool, "tests": shard.nodeids()}
        for shard in shards
    ]
    estimate["cost_usd"] = float(round(estimate["cost_usd"], 2))
    places = {"not_collected": failed, "modal": address}
    total = sum(shard.size for shard in shards)
    print_result(meter, code, total, {"estimate": estimate, "shards": listed, **places})


def run_tests(
    image: lineage.Build,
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
    build_key: str,
    max_containers: int | None = None,
    no_periodic: bool = False,
    dir_files: Collection[str] | None = None,
    trial: "Trial | None" = None,
) -> int:
    """Run the tests asked for on Modal pools, or list the shards."""
    filtered = filters_tests(pytest_args)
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
        level = detail_level.get()
        log.log(level, "env: %s", pairs[0])
        for pair in pairs[1:]:
            log.log(level, "     %s", pair, extra=CONTINUED)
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
    procs = at_once(resources, quiet=True) if to_collect else 1
    threads = max(resources.cpu // procs, THREADS)
    sources = _sources(commit, names.keys())
    timings = _timings(resources, procs, threads, env, sources, build_key)
    cap = container_cap(max_containers)
    with contextlib.ExitStack() as stack:

        def boot(procs: int, cap: int | None) -> Fleet:
            started = fleet(image, commit, resources, ramjet_dir, idle, env, procs, cap)
            return stack.enter_context(started)

        workers: Fleet | None = None
        sampling = None
        if not to_collect:
            # Fast path: every target is a fully qualified test, so skip collection
            # completely (and skip booting Modal altogether for --list)
            meter = progress.Meter(resources.gpu, rate, built)
            # Only single-test files cannot benefit from splitting.
            if listing or any(len(ids) > 1 for ids in direct.values()):
                _prefetch(timings)()
            estimates = timed(direct, timings, Found(), unset_env=unset_env)
            shards = _pack_direct(estimates, cap, unset_env=unset_env)
            failed, code = [], 0
        else:
            finish = (
                _prefetch(timings, to_collect, gpu=bool(resources.gpu))
                if trial is None
                else trial.ci_seconds.copy
            )
            workers = boot(procs, cap)
            if trial is not None:
                trial.app = workers.app
                if trial.cancelled.is_set():
                    return INTERRUPTED
                timings.history = trial.history
                trial.timings = timings
                meter = trial.meter
            else:
                meter = progress.Meter(resources.gpu, rate, built)
            # Single-batch collection runs on the main pool so the warm container
            # immediately serves the first shards with zero extra cold-start wait
            few = len(to_collect) <= CALL_FILES
            collectors = workers.pool if few else workers.collector
            found = gather(
                collectors, resources, to_collect, pytest_args, meter, unset_env
            )
            found.ci_seconds = finish()
            if trial is not None:
                if trial.cancelled.is_set():
                    return INTERRUPTED
                trial.collected = found.kept
            found.scoped = {
                name
                for name, ids in to_collect.items()
                if filtered or f"test/{name}.py" not in ids
            }
            timings.subproc.update(found.subproc)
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
                    timings.subproc.update(extra_found.subproc)
                    seconds = timed(left, timings, extra_found, unset_env=no_defaults)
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
            if max_containers is None and not listing:
                sampling = Sampling(procs, rate)
            shards, cap = plan(
                found,
                resources,
                procs,
                max_containers,
                timings,
                direct,
                rate=rate,
                extra_shards=extra_shards,
                unset_env=unset_env,
                sampling=sampling,
            )
        estimate = _log_plan(shards, cap, procs, rate)
        address = workers.address if workers is not None else None
        if listing:
            _print_list(meter, code, shards, failed, address, estimate)
            return code
        if not shards:  # a run without tests has no directory
            if trial is not None:
                log.error("stress collected no tests")
                return 1
            places = {"not_collected": failed, "logs": None, "modal": address}
            print_result(meter, code, 0, {**tallied({}, {}), **places})
            return code
        if workers is None:
            if cap is not None:
                cap = min(cap, len(shards))
            # Only a single explicit request qualifies. Collection or packing
            # can also produce one-test shards in much broader runs.
            if len(names) == 1 and not dir_files and not pytest_args:
                name, asked = next(iter(names.items()))
                source = timings.sources.get(name)
                if len(asked) == 1 and (target := _device_target(asked[0], source)):
                    env = {**env, worker.DEVICE_TARGET: target}
                    log.debug("generating device tests for %s only", target)
            workers = boot(1, cap)
        if trial is not None:
            trial.initial_plan = {
                **estimate,
                "cost_usd": float(estimate["cost_usd"]),
                "shards": len(shards),
                "max_containers": cap,
                "procs": procs,
            }
        if sampling and sampling.pending:
            # Each release is already sized for one wave. Don't pin Modal's
            # autoscaler to the provisional estimate while that width changes.
            shards, cap = sampling.shards, None
        else:
            sampling = None
        directory = ramjet_dir / time.strftime("test-%Y%m%d-%H%M%S")
        told = {"args": pytest_args, "threads": threads}
        maintenance = None
        if trial is None:
            maintenance = threading.Thread(
                target=timing_store.maintain,
                args=(timings.profile,),
                name="ramjet-maintenance",
                daemon=True,
            )
            maintenance.start()
        result = execute(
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
            timings=timings,
            sampling=sampling,
            trial=trial,
        )
    if maintenance is not None:
        timings.save()
        maintenance.join(timeout=0.25)
    return result
