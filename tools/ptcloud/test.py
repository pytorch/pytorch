"""ptcloud test: run the tests under the paths you name on Modal containers, or list the
shards. A container runs one pytest process per input, so a free slot takes the next
shard at once. @serialTest and alone files run on containers that take one input."""

import contextlib
import functools
import gzip
import heapq
import itertools
import json
import logging
import math
import queue as stdlib_queue
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple, TypeVar
from urllib.request import urlopen

import modal

from tools.ptcloud import lineage, progress, serial, sync, times, worker
from tools.ptcloud.common import count, INTERRUPTED, ptcloud_dir, repo_root, user_tag
from tools.ptcloud.logger import (
    bold,
    CONTINUED,
    detail_level,
    dim,
    log,
    magenta,
    red,
    RING,
)
from tools.ptcloud.run import (
    CPU_CHOICES,
    gpu_count,
    gpu_name,
    GPUS,
    Resources,
    resources as size_container,
)
from tools.ptcloud.worker import Collected, Env, Origin, Selection
from tools.stats.import_test_stats import GENERATED_STATS_URL, TEST_TIMES_FILE
from tools.testing.discover_tests import TESTS


T = TypeVar("T")


APP = "ptcloud-pytorch-test"
# A container's resources unless --cpu and --memory say otherwise. With a GPU, the cores
# are sized for the test processes that its memory has room for
DEFAULT_CPU_CORES = 8
MIB_PER_CORE = 4096
# What a container gives each test process: 6 of them fit 8 cores and 32 GiB. Each has
# as many threads as in CI, or more: with fewer, some tests' sums round differently
PROCESSES_PER_CORE = Fraction(3, 4)
PROCESS_MIB = 5 * 1024
# common_utils.py caps a process's GPU memory at its share less this overhead: a GPU
# gets the most processes that still have PROCESS_GPU_GIB each, about what CI gives
CUDA_CONTEXT_GIB = 0.85
PROCESS_GPU_GIB = 6
THREADS = 4
# ptcloud refuses these variables whatever their value: each puts tests in a mode
# ptcloud cannot report on (three take 0 for a file's name)
MODES = {
    "PYTORCH_TEST_RERUN_DISABLED_TESTS": "ptcloud does not run tests in that mode",
    "PYTORCH_TEST_DO_NOT_USE_PYTEST": "ptcloud does not run tests in that mode",
    "EXPECTTEST_ACCEPT": "a failing test would pass, as the new expectation",
    "PYTORCH_COLLECT_EXPECT": "a failing test would pass, as the new expectation",
    "PYTORCH_OPCHECK_ACCEPT": "a failing test would pass, as the new expectation",
    "PYTORCH_COMPARE_XLA": "test_meta.py would compare with its file and run no test",
    "PYTORCH_COMPARE_TEXT": "test_meta.py would compare with its file and run no test",
    "PYTORCH_MULTIGPU_SELECTION_COUNT_FILE": "its file gets --multigpu-min-gpus counts",
}
# Overwritten by worker.py per container or shard; passing one via -e would be lost
MANAGED_ENV = frozenset(
    {
        "PYTHONPATH",
        "PYTORCH_TEST_RUN_EVERYTHING_IN_SERIAL",
        "NUM_PARALLEL_PROCS",
        worker.MARK,
        worker.DEVICE_TARGET,
        worker.RUN_DIR,
    }
)
# On GPU runs, as in CUDA CI (.ci/pytorch/test.sh): files and directories leave out CPU
# device tests, directories GENERIC classes too. Your own variable wins, even if empty
DEFAULT_GPU_DEVICE_ONLY_FOR = "cuda"
DEFAULT_GPU_EXCLUDE_HW = "GENERIC"
# Wait for the warm collector to receive the first shards before scaling down
SCALEDOWN_SECONDS = 2
HANDOVER_SECONDS = 15
STOP_SECONDS = 30  # for Modal to take the order to stop a container
# A shard's tests take at least this long and START_OVERHEAD_RATIO times its startup,
# longer where a container runs one process. If the cap binds, shards grow before waves
MIN_SHARD_SECONDS = 120.0
SOLO_MIN_SHARD_SECONDS = 240.0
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
# Calls come back as they end, and one that Modal loses as an exception
UNORDERED = {"order_outputs": False, "return_exceptions": True}
# Python, torch and pytest startup per file inside run_test.py.
START_SECONDS = 8.0
# Rounded mean of per-case medians from CPU, T4, L4 and A10G Modal runs.
GUESS_SECONDS = 0.1
# A file with more tests than this takes about twice as long on Modal as CI's times say
BIG_FILE_TESTS = 2048
CI_RATIO = 2
MIN_FILE_SAMPLES = 5
# Pytest flags that can filter or deselect tests, requiring collection
_FILTER_SHORT = re.compile("-[vqsxl]*[kmp]")  # by itself or as in -vk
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
# A test's outcomes, as torchci's reports name them, with ptcloud's own flaky: those that
# need no look, and those that fail a run. The summary counts each, in this order
FINE = ("passed", "flaky", "xfailed", "skipped")
FAILED = ("failed", "error", "crashed", "timed_out", "xpassed")
# Why a name that was sent to a shard is no test, as the processes that were to run
# it say: by whether a listing had found a test of that name
MISSING = {
    False: "no test has this name",
    True: "a listing found it, but no test has this name where it was to run",
}
LOST = "its shard did not come back"  # why a test did not run, where Modal lost it
SILENT = "its file never got to pytest"  # where a launch of it left no note

Tests = list[tuple[str, float]]  # node ids, each with the seconds it should take


class Fleet(NamedTuple):
    collector: modal.Cls  # max_inputs=1: multi-batch collect and solo shards
    pool: modal.Cls  # max_inputs=procs: concurrent worker pool
    address: str
    containers: Callable[[], int]  # how many Modal says there are
    cap: int | None
    app: modal.App
    directory: Path  # the run's own


@dataclass
class Shard:
    """One single-process test shard assigned to a Modal pool."""

    seconds: float = 0.0  # estimated wall seconds (startup + test body)
    tests: dict[str, list[str]] = field(default_factory=dict)  # node ids, by file
    pool: str = "pool"  # "pool" or "solo"
    env: Env = ()  # ptcloud's defaults that its tests run under
    collected: bool = True  # whether a listing has its tests: if not, they run as named

    def nodeids(self) -> list[str]:
        return [nid for ids in self.tests.values() for nid in ids]

    @property
    def size(self) -> int:
        return sum(map(len, self.tests.values()))


def resolve(paths: Sequence[str], table: Mapping[Origin, Env]) -> list[Selection]:
    """What the paths ask for: a selection for each test file that they name whole, by
    itself or by its directory, and one for the node ids in a file, each under its
    origin's defaults. In the order in which they first name a file. A path is a test file,
    a directory of them or a node id, from the directory you are in, and has to be of
    files that run_test.py runs. A file that is named is not its directory's."""
    test_dir = repo_root() / "test"
    whole: dict[str, Origin | None] = {}
    nodes: dict[str, list[str]] = {}
    for path in paths:
        file, colons, node = path.partition("::")
        if colons and not node:  # not the whole of what stands before them
            log.error("%s names no test after '::'", path)
            sys.exit(1)
        target = Path(file).resolve()
        found: list[str] = []
        inside = target.is_relative_to(test_dir)
        if inside and target.is_dir() and not node:
            under = "" if target == test_dir else f"{target.relative_to(test_dir)}/"
            # TESTS also names C++ binaries and tests that have no file of their own
            found = [
                name
                for name in TESTS
                if name.startswith(under) and (test_dir / f"{name}.py").is_file()
            ]
        elif inside and target.is_file() and target.suffix == ".py":
            name = target.relative_to(test_dir).with_suffix("").as_posix()
            found = [name] if name in TESTS else []
        if not found:
            log.error("%s is not a test file or directory that run_test.py runs", path)
            log.error(
                "with pytest instead: python -m tools.ptcloud run pytest %s", path
            )
            sys.exit(1)
        for name in found:
            if "::" in name:  # it would read as a node id from here on
                log.error("ptcloud cannot run test/%s.py: its name holds '::'", name)
                sys.exit(1)
            if node:
                whole.setdefault(name, None)
                nodes.setdefault(name, []).append(f"test/{name}.py::{node}")
            elif target.is_dir():
                whole[name] = whole.get(name) or Origin.DIRECTORY
            else:
                whole[name] = Origin.FILE
    chosen: list[Selection] = []
    for name, origin in whole.items():
        place = len(chosen) if origin else None
        if origin:
            chosen.append(Selection(len(chosen), name, origin, (), table[origin]))
        if name in nodes:
            # Each once. What one name has of another's tests is for pytest to say, from
            # the tests there are: not for how the names read
            targets, env = tuple(dict.fromkeys(nodes[name])), table[Origin.NODE]
            named = Selection(len(chosen), name, Origin.NODE, targets, env, place)
            chosen.append(named)
    return chosen


def startup(result: Collected) -> float:
    """What a test process of the file takes before its first test."""
    return max(START_SECONDS, COLLECT_STARTUP_RATIO * result.seconds)


def trouble(result: Collected) -> list[dict[str, str]]:
    """What of a selection's listing fails the run, for the document's
    not_collected: each with its target, a file or a node id, its status, why, and
    the end of the listing's output if that failed."""
    file, why = result.selection.file, result.reason
    gaps: list[tuple[str, str, str, str]] = []
    if result.status in ("failed", "lost"):
        gaps.append((file, result.status, why, result.error))
    elif result.status == "excluded" and result.selection.origin != Origin.DIRECTORY:
        gaps.append((file, "excluded", why, ""))  # a directory can leave a file out
    gaps += [(name, "missing", "no test has this name", "") for name in result.missing]
    unsure = f"could not be checked: {why}"
    gaps += [(name, "unchecked", unsure, "") for name in result.unchecked]
    keys = ("target", "status", "reason", "diagnostic")
    return [dict(zip(keys, gap)) for gap in gaps]


def is_qualified_test(nodeid: str) -> bool:
    """Whether nodeid names a single concrete test rather than a file or class:
    a parametrized id (contains '['), file::Class::test..., or a top-level
    file::test_... function."""
    base, bracket, _ = nodeid.partition("::")[2].partition("[")
    *classes, case = base.split("::")
    return bool(bracket) or case.startswith("test" if classes else "test_")


def _has_flag(pytest_args: Sequence[str], flag: str) -> bool:
    return any(arg == flag or arg.startswith(f"{flag}=") for arg in pytest_args)


def filters_tests(pytest_args: list[str]) -> bool:
    """Whether pytest_args contains flags that can filter or deselect tests."""
    if any(map(_FILTER_SHORT.match, pytest_args)):
        return True
    return any(_has_flag(pytest_args, flag) for flag in _FILTER_LONG)


def check_env(env: Mapping[str, str], pytest_args: Sequence[str] = ()) -> None:
    """Exit if -e or PYTEST_ARGS asks for a mode ptcloud can't report on or a variable
    it manages."""
    for name, value in env.items():
        run = f"python -m tools.ptcloud run env {name}={shlex.quote(value)}"
        if why := MODES.get(name):
            told = name, value, why, run
            log.error("ptcloud test can't run with %s=%s: %s; use `%s ...`", *told)
            sys.exit(1)
        if name in MANAGED_ENV or name.endswith("_NUM_THREADS"):
            log.error("ptcloud test manages %s itself; use `%s pytest ...`", name, run)
            sys.exit(1)
    if _has_flag(pytest_args, "--accept"):
        why = MODES["EXPECTTEST_ACCEPT"]
        told = why, "python -m tools.ptcloud run ... --accept"
        log.error("ptcloud test can't run with --accept: %s; use `%s`", *told)
        sys.exit(1)


def has_pytest_parametrize(name: str, commit: str) -> bool:
    """Whether the commit's test/<name>.py or a conftest.py in its subdirectory uses pytest
    parametrization, which can expand an unbracketed test id into multiple items."""
    file = Path(f"test/{name}.py")
    paths = [file, *(parent / "conftest.py" for parent in file.parents[:-2])]
    text = sync.read(commit, *map(str, paths))
    return any(marker in text for marker in _PYTEST_PARAMETRIZE_MARKERS)


def partition(
    chosen: Sequence[Selection], must_collect: bool, commit: str
) -> tuple[list[Selection], list[Selection]]:
    """Split the selections into those whose tests run directly, each named in full, and
    those to list first: files, classes, unbracketed tests of a pytest-parametrized
    file, and all where something could leave a test out or make several of one."""
    direct: list[Selection] = []
    collected: list[Selection] = []
    for selection in chosen:
        ids = selection.targets
        if (
            not must_collect
            and ids
            and all(is_qualified_test(nid) for nid in ids)
            and (
                all("[" in nid.partition("::")[2] for nid in ids)
                or not has_pytest_parametrize(selection.name, commit)
            )
        ):
            direct.append(selection)
        else:
            collected.append(selection)
    return direct, collected


def default_env(
    caller: Mapping[str, str], gpu: str | None, pytest_args: Sequence[str]
) -> dict[Origin, Env]:
    """ptcloud's variables for a file, by how the paths ask for it: CUDA CI's on a GPU
    run, each unless you set one, even to nothing. A file named on its own keeps its
    GENERIC classes, as with CI's TESTS_TO_INCLUDE, and a node id gets neither."""
    named: dict[str, str] = {}
    if (
        gpu is not None
        and "PYTORCH_TESTING_DEVICE_ONLY_FOR" not in caller
        and not caller.get("PYTORCH_TESTING_DEVICE_EXCEPT_FOR")
    ):
        named["PYTORCH_TESTING_DEVICE_ONLY_FOR"] = DEFAULT_GPU_DEVICE_ONLY_FOR
    covered = dict(named)
    if (
        gpu is not None
        and "PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION" not in caller
        and not _has_flag(pytest_args, "--hw-classification")
        and not _has_flag(pytest_args, "--rerun-disabled-tests")
        and caller.get("PYTORCH_TEST_WITH_SLOW_GRADCHECK") != "1"
    ):
        covered["PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION"] = DEFAULT_GPU_EXCLUDE_HW
    return {
        Origin.DIRECTORY: tuple(sorted(covered.items())),
        Origin.FILE: tuple(sorted(named.items())),
        Origin.NODE: (),
    }


@contextlib.contextmanager
def fleet(
    image: lineage.Build,
    commit: str,
    resources: Resources,
    idle: int,
    env: dict[str, str],
    procs: int,
    cap: int | None,
    parent: Path,
) -> Iterator[Fleet]:
    """For the block, the Modal worker classes booting from the build image with
    a single-input collector/solo pool and a concurrent primary pool
    (@modal.concurrent(max_inputs=procs)), each of cap containers at most. The run gets
    its directory in parent here: the containers have your changes at the same path."""
    changes = sync.diff(image.commit, commit)
    changed = [path for path, status in changes.items() if status != "D"]
    deleted = [path for path, status in changes.items() if status == "D"]
    ptcloud_dir()  # you may have deleted it, and with it the directory for runs
    parent.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S-")
    directory = Path(tempfile.mkdtemp(prefix=stamp, dir=parent))
    tar, gone = directory / worker.CHANGES, directory / worker.DELETED
    plugin = directory / worker.PLUGIN_DIR / f"{worker.PLUGIN}.py"
    try:
        tar.touch()
        if changed:  # given no paths, git archives the whole tree
            sync.archive(commit, changed, tar)
        gone.write_text("\0".join(deleted))
        files = (
            modal.Image.from_id(image.image_id)
            # The layer Modal's builder adds: on the build image alone, which is a
            # sandbox's snapshot, a Function's container can't start
            .run_commands("true")
            # tools/__init__.py makes /root/tools a regular package, which beats
            # /pytorch/tools on sys.path. Test processes get neither: see worker.environ
            .add_local_python_source("tools.ptcloud")
            .add_local_file(
                str(repo_root() / "tools/__init__.py"), "/root/tools/__init__.py"
            )
            # ptcloud's plugin for pytest, alone in the directory that test processes
            # import from: see worker.environ
            .add_local_file(serial.__file__, str(plugin))
            # Mounted as each container starts, so runs share the image
            .add_local_file(str(tar), str(tar))
            .add_local_file(str(gone), str(gone))
        )
        app = modal.App(APP, include_source=False, tags=user_tag())
        options = {
            "image": files,
            "scaledown_window": idle,
            "timeout": worker.CALL_SECONDS,
            "env": {**env, worker.RUN_DIR: str(directory)},
            "max_containers": cap,
            **resources._asdict(),
        }
        collector = pool = app.cls(**options)(worker.SoloWorker)
        if procs > 1:
            pool_cls = modal.concurrent(max_inputs=procs)(worker.PoolWorker)
            pool = app.cls(**options)(pool_cls)
        kinds = [each().run for each in dict.fromkeys((collector, pool))]

        def containers() -> int:
            return sum(kind.get_current_stats().num_total_runners for kind in kinds)

        stopped: KeyboardInterrupt | None = None
        with app.run():  # its containers stop when ptcloud does, Ctrl-C included
            try:
                address = app.get_dashboard_url()
                yield Fleet(collector, pool, address, containers, cap, app, directory)
            except KeyboardInterrupt as stop:
                stopped = stop
                raise
        if stopped:  # Modal ends its app on Ctrl-C, and then swallows it
            raise stopped
    finally:
        tar.unlink(missing_ok=True)
        gone.unlink(missing_ok=True)
        with contextlib.suppress(OSError):  # it stays if the run has kept logs in it
            directory.rmdir()


def collect(
    workers: modal.Cls,
    chosen: Sequence[Selection],
    pytest_args: list[str],
    meter: progress.Meter,
) -> tuple[dict[int, Collected], str]:
    """The selections' listings, by their ids, but for those of a call that Modal loses,
    and how Modal failed, if all it lost failed the same way: calls come back in no
    order."""
    method = workers().collect
    # All that is asked of a file goes to one container: another may find other tests
    files = list(dict.fromkeys(selection.name for selection in chosen))
    calls = math.ceil(len(files) / worker.CALL_FILES)
    cuts = [len(files) * call // calls for call in range(calls + 1)]
    some = [files[start:end] for start, end in itertools.pairwise(cuts)]
    shares = [[one for one in chosen if one.name in names] for names in some]
    found: dict[int, Collected] = {}
    failures: set[str] = set()
    state = progress.Collecting(meter, len(chosen), calls)
    with modal.Queue.ephemeral() as said:

        def hear() -> None:
            state.back.update(said.get_many(QUEUE_ITEMS, block=False))

        with progress.shown(state, hear):
            given = [(share, pytest_args, said.object_id) for share in shares]
            try:
                for answers in method.starmap(given, **UNORDERED):
                    state.calls -= 1
                    if isinstance(answers, Exception):
                        log.error("collecting failed:\n%r", answers)
                        failures.add(repr(answers))
                        continue
                    found |= {answer.selection.id: answer for answer in answers}
                    state.back.update(found)  # which the queue may not have said
            except Exception as lost:
                log.error("collecting failed:\n%r", lost)
                failures.add(repr(lost))
    return found, failures.pop() if len(failures) == 1 else ""


@dataclass
class RunTimes:
    """The workspace's times of tests on this kind of machine, and those of this run."""

    machine: str
    history: times.History = field(default_factory=dict)
    ci: dict[str, float] = field(default_factory=dict)  # of each file, as CI says
    seen: times.History = field(default_factory=dict)
    # The tests of each file that runs whole, with none left out by your arguments
    whole: dict[str, list[str]] = field(default_factory=dict)
    hits: int = 0

    def record(self, shard: Shard, runs: Mapping[str, list[worker.Run]]) -> None:
        """Keep the times of a shard's tests that ran once, and passed or were skipped."""
        for name, ids in shard.tests.items():
            for nid in ids:
                if len(tried := runs.get(nid, ())) == 1:
                    outcome, ms = tried[0]["outcome"], tried[0]["ms"]
                    if ms and outcome in ("passed", "skipped"):
                        ms = ms if outcome == "passed" else -ms
                        self.seen.setdefault(name, {})[nid.partition("::")[2]] = ms

    def full(self, verdicts: Mapping[str, tuple[str, str]]) -> times.History:
        """The times of the files that ran whole, to the last test: others go by them."""
        ended = {nid for nid, (outcome, _) in verdicts.items() if outcome != "not_run"}
        done = [name for name, ids in self.whole.items() if ended.issuperset(ids)]
        return {name: self.seen[name] for name in done if name in self.seen}


@dataclass
class Run:
    """A run of ptcloud test: what it goes by, and what has come of it so far."""

    meter: progress.Meter
    tell: Callable[[dict[str, Any]], None] | None = None  # gets its document
    history: times.History | None = None  # None: what the workspace has seen
    ci_seconds: dict[str, float] = field(default_factory=dict)  # with a history
    stopped: threading.Event = field(default_factory=threading.Event)  # to end it
    app: modal.App | None = None
    timings: RunTimes | None = None
    estimate: dict[str, Any] = field(default_factory=dict)  # of its plan
    state: progress.Running | None = None
    verdicts: dict[str, tuple[str, str]] = field(default_factory=dict)
    result: dict[str, Any] = field(default_factory=dict)  # how its tests ended

    def end(self, code: int, tests: int, rest: dict[str, Any]) -> int:
        """Tell what the run comes to, which is final. A benchmark's trial tells no one,
        and costs until its app has ended."""
        now = self.meter.end() if self.tell else time.monotonic()
        known, self.result = self.meter.known(), rest
        document = {
            "exit_code": code,
            "tests": tests,
            "seconds": round(now - self.meter.began),
            "cost_usd": float(round(self.meter.dollars(now), 2)) if known else None,
            "cost_incomplete": not known,
            "build_cost_usd": float(round(self.meter.built, 2)),
            **rest,
        }
        if self.tell:
            self.tell(document)
        return code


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


def timed(
    results: Sequence[Collected],
    timings: RunTimes,
    narrowed: bool,
) -> dict[int, Tests]:
    """Use observed Modal seconds, separating solo and pooled work even within a
    file: the tests of each result, by the id of its selection. narrowed says
    whether your arguments can leave tests out."""
    same = inferred = cold = skips = 0
    estimates = {}
    for result in results:
        chosen, name, ids = result.selection, result.selection.name, result.ids
        if not ids:
            continue
        past = timings.history.get(name, {})
        pools = [result.pool(nodeid) for nodeid in ids]
        seconds: list[float | None] = []
        known: dict[str, list[float]] = {"pool": [], "solo": []}
        missing: Counter[str] = Counter()
        for nid, pool in zip(ids, pools):
            ms = past.get(nid.partition("::")[2])
            seconds.append(None if ms is None else abs(ms) / 1000)
            if ms is None:
                missing[pool] += 1
            elif ms > 0:
                same += 1
                known[pool].append(ms / 1000)
            else:  # skipped, which says nothing of the file's other tests
                skips += 1
        # A test without a time gets the mean of the others, if most of them have one
        means = {
            pool: statistics.fmean(samples)
            for pool, samples in known.items()
            if len(samples) >= max(MIN_FILE_SAMPLES, missing[pool])
        }
        # A cold compiler file can take hours. For a partial selection, bound
        # the whole-file estimate by the work expected for the selected count.
        scale = math.sqrt(len(ids))
        fallback = 4.0 if name.startswith("inductor/") else min(1.0, 32 / scale)
        guess = fallback
        if total := timings.ci.get(name):
            baseline = min(GUESS_SECONDS, START_SECONDS / scale)
            ratio = CI_RATIO if len(ids) > BIG_FILE_TESTS else 1
            guess = max(baseline, ratio * total / len(ids))
            if narrowed or chosen.targets:
                guess = min(guess, fallback)
        extra = startup(result) if result.subproc else 0.0
        tests = []
        for nid, pool, value in zip(ids, pools, seconds):
            if value is None:
                if pool in means:
                    value = means[pool]
                    inferred += 1
                else:
                    value = guess
                    cold += 1
            tests.append((nid, value + extra))
        estimates[chosen.id] = tests
    timings.hits += same
    log.debug(
        "Modal timings for %s: %d exact, %d file mean, %d cold, %d prior skips",
        timings.machine,
        same,
        inferred,
        cold,
        skips,
    )
    return estimates


def spread(items: Iterable[T], weight: Callable[[T], float], n: int) -> list[list[T]]:
    """The items in n lists of about one weight: each goes, the heaviest first, where the
    least is."""
    lists: list[list[T]] = [[] for _ in range(n)]
    heap = [(0.0, place) for place in range(n)]
    for item in sorted(items, key=weight, reverse=True):
        load, place = heap[0]
        lists[place].append(item)
        heapq.heapreplace(heap, (load + weight(item), place))
    return lists


@dataclass(eq=False)
class File:
    """The tests of one selection that run in one pool."""

    selection: Selection
    tests: Tests
    pool: str
    start: float  # what a process of it takes before its first test
    collected: bool  # whether a listing has its tests

    def __post_init__(self) -> None:
        self.times = sorted((seconds for _, seconds in self.tests), reverse=True)
        self.body = sum(self.times)

    def parts(self, length: float) -> int:
        """How many shards of about this length its tests make. One has to repay its
        start, and in a container of its own that container's. A test longer than that
        fills one by itself."""
        least = SOLO_MIN_SHARD_SECONDS if self.pool == "solo" else 0.0
        length = max(length, least, START_OVERHEAD_RATIO * self.start)
        long = list(itertools.takewhile(lambda seconds: seconds >= length, self.times))
        parts = len(long) + (self.body - sum(long)) / length
        return max(1, min(len(self.tests), round(parts)))

    def shard(self, seconds: float, tests: Tests) -> Shard:
        chosen, ids = self.selection, [nodeid for nodeid, _ in tests]
        how = self.pool, chosen.env, self.collected
        return Shard(self.start + seconds, {chosen.name: ids}, *how)


def pack(
    files: Iterable[File], length: float, room: float = 1.0
) -> list[tuple[File, int] | Shard]:
    """Cut the files into shards of about this length, and put those that make one shard
    at most together, up to MAX_FILES_PER_SHARD and room times that length. A file that
    is cut comes with how many shards it makes: see cut_up."""
    packed: list[tuple[File, int] | Shard] = []
    rooms: dict[tuple[str, Env], list[Shard]] = {}
    for file in sorted(files, key=lambda file: -file.body - file.start):
        parts = file.parts(length)
        # Tests that run without a listing share no shard with another file's
        if parts > 1 or not file.collected:
            packed.append((file, parts))
            continue
        whole = file.shard(file.body, file.tests)
        least = SOLO_MIN_SHARD_SECONDS if file.pool == "solo" else 0.0
        most = room * max(length, least) + START_SECONDS
        shards = rooms.setdefault((file.pool, file.selection.env), [])
        for shard in shards:
            if shard.seconds + whole.seconds <= most:
                shard.seconds += whole.seconds
                for name, ids in whole.tests.items():
                    shard.tests.setdefault(name, []).extend(ids)
                break
        else:
            shards.append(whole)
            packed.append(whole)
        rooms[file.pool, file.selection.env] = [
            shard for shard in shards if len(shard.tests) < MAX_FILES_PER_SHARD
        ]
    return packed


@functools.cache  # many plans cut a file alike
def cut(file: File, parts: int) -> list[float]:
    """The seconds that each takes of so many shards of a file."""
    return [file.start + sum(held) for held in spread(file.times, float, parts)]


def durations(
    packed: Iterable[tuple[File, int] | Shard],
) -> tuple[list[float], list[float]]:
    """The seconds that a plan's shards take, as cut_up makes them: those of the pool, and
    those of the solo ones."""
    pools: dict[str, list[float]] = {"pool": [], "solo": []}
    for item in packed:
        if isinstance(item, Shard):
            pools[item.pool].append(item.seconds)
        else:
            pools[item[0].pool] += cut(*item)
    return pools["pool"], pools["solo"]


def cut_up(packed: Iterable[tuple[File, int] | Shard]) -> list[Shard]:
    """The shards of a plan, the longest first. A file's tests keep their order."""
    shards = []
    for item in packed:
        if isinstance(item, Shard):
            shards.append(item)
            continue
        file, parts = item
        numbered = enumerate(file.tests)
        for held in spread(numbered, lambda test: test[1][1], parts):
            tests = [test for _, test in sorted(held)]
            shards.append(file.shard(sum(seconds for _, seconds in tests), tests))
    return sorted(shards, key=lambda shard: -shard.seconds)


def gather(
    workers: modal.Cls,
    resources: Resources,
    chosen: Sequence[Selection],
    pytest_args: list[str],
    meter: progress.Meter,
) -> list[Collected]:
    """What these containers make of the selections, each of a file of its own: the
    file's tests and how run_test.py runs it there."""
    on = resources.gpu or "a CPU container"
    log.debug("collecting %s on %s", count(len(chosen), "file"), on)
    found, failure = collect(workers, chosen, pytest_args, meter)
    results = []
    skipped = 0  # files that run_test.py doesn't run in these containers
    for selection in chosen:
        result = found.get(selection.id)
        if result is None:  # of a call that Modal lost: nobody looked for its names
            why = "Modal lost the call that listed it"
            result = Collected(selection, "lost", why, error=failure)
            result.unchecked = list(selection.targets)
            results.append(result)
            continue
        results.append(result)
        gaps = trouble(result)
        if result.status == "excluded":
            log.debug("left out %s: %s", selection.file, result.reason)
            skipped += 0 if gaps else 1
        else:
            took = selection.file, result.seconds, result.container
            log.debug("%s took %.1f s on container %s", *took)
        for gap in gaps:
            said = "\n".join(filter(None, (gap["reason"], gap["diagnostic"].rstrip())))
            log.error("collecting %s failed: %s", gap["target"], said)
    if not any(result.ids for result in results):
        # Otherwise plan says how many, with what it makes of them
        listed = sum(result.status in ("ok", "excluded") for result in results)
        log.info("found 0 tests in %s", count(listed, "file"))
    if skipped:
        some = count(skipped, "file")
        log.info("left out %s that run_test.py doesn't run on %s", some, on)
    return results


def check_plan(shards: Sequence[Shard], expected: Collection[str]) -> None:
    """End the run unless the shards have each test expected once, and no other."""
    held = Counter(nid for shard in shards for nid in shard.nodeids())
    due = Counter(set(expected))
    if held != due:
        nodeid = min((held - due) + (due - held))
        places = nodeid, count(held[nodeid], "shard"), due[nodeid]
        log.error("ptcloud's plan is wrong: %s is in %s, not in %d", *places)
        sys.exit(1)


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


def resources(gpu: str | None, cpu: int | None, memory: int | None) -> Resources:
    """A container's: by default with enough cores for the processes that the memory of its
    GPUs has room for, without over-provisioning."""
    cores = DEFAULT_CPU_CORES
    if gpu is not None:
        # For 90% of them: a B200 runs 24 of 25 on 32 cores, and a B300 all 35 on 64
        want = gpu_procs(GPUS[gpu_name(gpu)].memory_gib) * 0.9
        fit = (n for n in CPU_CHOICES if int(n * PROCESSES_PER_CORE) >= want)
        cores = math.ceil(next(fit, CPU_CHOICES[-1]) / gpu_count(gpu))
    return size_container(gpu, cpu, memory, cores, MIB_PER_CORE)


def at_once(resources: Resources) -> int:
    """How many test processes a container runs at once: those that fit in its cores, in
    its memory and, with GPUs, in the memory of the first, which they all use."""
    fit = [int(resources.cpu * PROCESSES_PER_CORE), resources.memory // PROCESS_MIB]
    if resources.gpu is not None:
        fit.append(gpu_procs(GPUS[gpu_name(resources.gpu)].memory_gib))
    return max(min(fit), 1)


def split_cap(
    pool: Sequence[float], solo: Sequence[float], cap: int | None, procs: int
) -> tuple[int | None, int | None]:
    """A cap on containers, split between the shards of the pool and the solo ones by the
    GPU time that their seconds come to, so that both together stay within it."""
    if cap is None:
        return None, None
    need = math.ceil(len(pool) / procs)
    if need + len(solo) <= cap:
        return need, len(solo)
    if cap == 1:  # they take turns: see dispatch
        return 1, 1
    shared, alone = sum(pool) / procs, sum(solo)
    share = max(1, min(cap - 1, round(cap * alone / (shared + alone))))
    pool_cap = min(need, cap - min(len(solo), share))
    return pool_cap, min(len(solo), cap - pool_cap)


class Estimate(NamedTuple):
    seconds: int  # of wall time
    billed: float  # container seconds, with each container's handover
    containers: int  # at once


def estimated(
    pool: Sequence[float], solo: Sequence[float], cap: int | None, procs: int
) -> Estimate:
    """What shards of these seconds take as dispatch sends them out."""
    if procs == 1:  # one kind of container for both
        pool, solo = [*pool, *solo], []
    pool_cap, solo_cap = split_cap(pool, solo, cap, procs)

    def loads(seconds: Sequence[float], slots: int | None) -> list[float]:
        """The seconds of each slot in use, in the order the slots fill."""
        if slots is None:
            return sorted(seconds, reverse=True)
        return [sum(held) for held in spread(seconds, float, slots) if held]

    slots = loads(pool, None if pool_cap is None else pool_cap * procs)
    # A shared container stays up for the longest of its slots
    each = [max(slots[at : at + procs]) for at in range(0, len(slots), procs)]
    each += loads(solo, solo_cap)
    seconds = sum(each) if cap == 1 else max(each, default=0)  # see dispatch
    billed = sum(each) + len(each) * HANDOVER_SECONDS
    return Estimate(round(seconds), billed, min(len(each), cap or len(each)))


def _log_plan(
    shards: list[Shard], cap: int | None, procs: int, rate: Decimal
) -> dict[str, Any]:
    pool, solo = durations(shards)
    limit = "unbounded containers" if cap is None else f"up to {cap} containers"
    planned = count(len(shards), "shard"), len(pool), len(solo), limit, procs
    log.debug("planned %s (pool=%d, solo=%d) with %s x %d slots", *planned)
    for number, shard in enumerate(shards, 1):
        sizes = count(shard.size, "test"), count(len(shard.tests), "file"), shard.pool
        log.debug(
            "shard %d, about %.0f s: %s of %s [%s]", number, shard.seconds, *sizes
        )
    total = count(sum(shard.size for shard in shards), "test")
    seconds, billed, containers = estimated(pool, solo, cap, procs)
    cost = rate * Decimal(billed) / 3600
    ctrs = count(containers, "container")
    took = progress.span(seconds)
    price = magenta(f"~${cost:.2f}")
    parts = total, count(len(shards), "shard"), f"up to {ctrs}", f"~{took}", price
    log.debug("plan: %s", dim(" • ").join(parts))
    return {"seconds": seconds, "cost_usd": cost, "containers": containers}


def plan(
    results: Sequence[Collected],
    procs: int,
    cap: int | None,
    timings: RunTimes,
    *,
    auto: bool,
    rate: Decimal,
    narrowed: bool = False,
) -> tuple[list[Shard], int | None]:
    """Plan the shards of both pools, from Modal's timings and each file's collection
    time. A result is of a selection: its listing's tests, or those that run as named.
    The cap is the caller's (None: no bound) unless auto, which sizes the fleet."""
    if not any(result.ids for result in results):
        return [], cap
    seconds = timed(results, timings, narrowed)
    files = []
    for result in results:
        pools: dict[str, Tests] = {}
        for test in seconds.get(result.selection.id, []):
            pools.setdefault(result.pool(test[0]), []).append(test)
        how = startup(result), result.status != "direct"
        files += [File(result.selection, pools[pool], pool, *how) for pool in pools]

    plain = pack(files, MIN_SHARD_SECONDS)
    if not auto and cap is None:
        return cut_up(plain), None
    # Shorter shards fill the slots that a container has left, longer ones take fewer
    # containers. With more room in those that files share, no small file is left over to
    # take one by itself. The cheapest plan may take MAX_SLOWDOWN_PERCENT longer than the
    # plain one or, under your limit, than the fastest that costs no more than that
    lengths = [MIN_SHARD_SECONDS * 1.06**step for step in range(-28, 28)]
    sizes = itertools.product(lengths, (1.0, 1.1))
    plans = [plain, *(pack(files, *size) for size in sizes)]
    estimates = [estimated(*durations(packed), cap, procs) for packed in plans]
    first = estimates[0]
    if not auto:
        first = min(plan for plan in estimates if plan.billed <= first.billed)
    deadline = first.seconds * (1 + MAX_SLOWDOWN_PERCENT / 100)
    within = [n for n, plan in enumerate(estimates) if plan.seconds <= deadline]
    best = min(within, key=lambda n: (estimates[n].billed, n))
    if auto and best:
        chosen = estimates[best]
        said = [chosen.containers, first.containers, first.seconds, chosen.seconds]
        costs = [rate * Decimal(plan.billed) / 3600 for plan in (first, chosen)]
        said += [magenta(f"${cost:.3f}") for cost in costs]
        log.debug("automatic cap %d (from %d containers, %d to %d s, %s to %s)", *said)
        cap = chosen.containers
    cut.cache_clear()  # it would keep the files for good
    return cut_up(plans[best]), cap


def hear(said: modal.Queue, state: progress.Running) -> None:
    """Take in what the containers say: how far a shard is or, with 0 for its number, how
    many times slower than usual the machine is. Modal then stops that container, and its
    shards start again on another: not if one of them has moved before, nor once one
    container in twenty was stopped. So nothing goes in circles, and a mistake costs
    little. If it fails, the container's next word tries it again."""
    slow: dict[str, float] = {}
    for number, container, *word in said.get_many(QUEUE_ITEMS, block=False):
        if number:
            state.report(number, container, *word)
        else:
            slow[container] = word[0]
    for container, factor in slow.items():  # once: Modal may take long to answer
        flying = state.flying().items()
        shards = {n for n, flight in flying if flight.container == container}
        most = max(len(state.containers) // 20, 1)
        if not shards or shards & state.restarted or len(state.stopped) >= most:
            continue
        stop = [sys.executable, "-m", "modal", "container", "stop", "--yes", container]
        pipes = {"stdin": subprocess.DEVNULL, "capture_output": True, "text": True}
        try:
            subprocess.run(stop, check=True, timeout=STOP_SECONDS, **pipes)
        except (OSError, subprocess.SubprocessError) as error:
            why = getattr(error, "stderr", None) or error
            log.debug("could not stop container %s: %s", container, why)
            continue
        state.stopped.add(container)
        moved = state.containers[container], factor, count(len(shards), "shard")
        log.warning(
            "container %d is %.0f times slower than usual: moving its %s to another",
            *moved,
        )


def dispatch(
    fleet: Fleet, told: dict[str, Any], state: progress.Running
) -> Iterator[worker.Ran | Exception]:
    """Dispatch shards across their Modal pools and yield results as they arrive."""
    with modal.Queue.ephemeral() as said:
        calls: dict[str, list[tuple[Any, ...]]] = {}
        for number, shard in enumerate(state.shards, 1):
            # Solo shards go to the pool's class when they have none of their own
            kind = shard.pool if fleet.pool is not fleet.collector else "pool"
            call = number, shard.tests, said.object_id, dict(shard.env)
            calls.setdefault(kind, []).append(call)
        classes = {"pool": fleet.pool, "solo": fleet.collector}
        instances = {kind: classes[kind]() for kind in calls}
        cap, both = state.max_containers, len(calls) == 2
        if cap is not None:
            # An automatic cap is only known after the fleet has collected
            sizes = durations(state.shards)
            caps = split_cap(*sizes, cap, state.procs) if both else (cap,)
            for kind, share in zip(sorted(calls), caps):
                if share != fleet.cap:
                    instances[kind].run.autoscaler.update(max_containers=share)

        def results(kind: str) -> Iterator[worker.Ran | Exception]:
            """The shards that a class gets, as they come back."""
            kwargs = {**told, "slots": state.procs if kind == "pool" else 1}
            method = instances[kind].run
            try:
                yield from method.starmap(calls[kind], kwargs=kwargs, **UNORDERED)
            except Exception as error:  # the rest of them is lost
                yield error

        def at_once() -> Iterator[worker.Ran | Exception]:
            """What comes back of both classes."""
            done: stdlib_queue.Queue[Any] = stdlib_queue.Queue()

            def pump(kind: str) -> None:
                try:
                    for item in results(kind):
                        done.put(item)
                finally:
                    done.put(None)

            for kind in calls:
                threading.Thread(target=pump, args=(kind,), daemon=True).start()
            for _ in calls:
                yield from iter(done.get, None)

        # Ctrl-C reaches this thread, and Modal ends the calls that were made in it. With
        # one container for both classes, they take turns
        serial = not both or cap == 1
        coming = (item for kind in calls for item in results(kind))
        with progress.shown(state, lambda: hear(said, state)):
            for item in coming if serial else at_once():
                state.back.append(item)
                yield item


def runs_of(ran: worker.Ran, sent: Sequence[str]) -> dict[str, list[worker.Run]]:
    """Each test sent to a shard with its runs, in the order they started. Last the
    failures that no later run undoes: those of a process that repeats tests, as
    --flake-finder does, and unexpected passes, which nothing tries again. A test that a
    distributed backend had and did not run has a run there that says so."""
    runs: dict[str, list[worker.Run]] = {nodeid: [] for nodeid in sent}
    final = []
    had: dict[str, set[str]] = {}
    for process in ran["processes"]:
        if backend := process.get("backend"):  # all, if it ended before it said
            had.setdefault(backend, set()).update(process.get("tests", sent))
        lasting = FAILED if process.get("repeats") else ("xpassed",)
        for run in process["runs"]:
            kept = run["outcome"] in lasting
            (final if kept else runs.get(run["nodeid"], [])).append(run)
    for run in final:
        runs.get(run["nodeid"], []).append(run)
    for backend, nodeids in had.items():
        for tried in (runs[nodeid] for nodeid in nodeids & runs.keys()):
            if tried and all(run["backend"] != backend for run in tried):
                tried.append({**tried[0], "backend": backend, "outcome": "not_run"})
    return runs


def outcomes(
    runs: Mapping[str, list[worker.Run]], why: Mapping[str, str]
) -> dict[str, tuple[str, str]]:
    """How each test ended, with what its last failure said: as its last run did, or
    flaky if that passed after one that failed. A skip undoes no failure, nor does a pass
    on another distributed backend: the first that it fails on counts. why has the reason,
    by test file, for those without a run."""
    verdicts = {}
    for nodeid, tried in runs.items():
        failures = [run for run in tried if run["outcome"] in FAILED]
        last = {run["backend"]: run for run in tried if run["outcome"] != "skipped"}
        stand = [run for run in last.values() if run["outcome"] in FAILED]
        ends = {run["outcome"] for run in last.values()}
        if stand:
            verdicts[nodeid] = stand[0]["outcome"], stand[0]["said"]
        elif not tried or "not_run" in ends:
            verdicts[nodeid] = "not_run", why.get(nodeid.partition("::")[0], "")
        elif failures:
            fine = "flaky" if "passed" in ends else "xfailed"
            verdicts[nodeid] = fine, failures[-1]["said"]
        else:  # a distributed test runs on each backend, and may skip some
            states = [run["outcome"] for run in tried]
            verdicts[nodeid] = min(states, key=FINE.index), ""
    return verdicts


def unrun(ran: worker.Ran, files: Collection[str]) -> dict[str, str]:
    """Why the tests of a shard's files that have no run have none, as far as is known,
    by the file as node ids name it."""
    # One that missed its target was made again
    launches = [how for how in ran["launches"] if how.end != "missed"]
    stalled = {how.file for how in launches if how.end == "stalled"}
    gave_up = any(how.end == "gave_up" for how in launches)
    failed = {name for how in launches for name in how.failed}
    each, limit = map(worker._format_timeout, (ran["test_limit"], ran["limit"]))
    why = {}
    for name in files:
        file = f"test/{name}.py"
        of = [process for process in ran["processes"] if process.get("file") == file]
        if name in stalled:
            why[file] = f"its file was ended after {each} in which nothing moved"
        elif gave_up:
            why[file] = f"its shard was ended at its limit of {limit}"
        elif not of:
            why[file] = SILENT
        elif any("status" not in process for process in of):
            why[file] = "a process of its file ended before its tests were done"
        elif name in failed and any(process.get("backend") for process in of):
            why[file] = "its file failed, maybe before this test's distributed backend"
    return why


def shard_errors(
    ran: worker.Ran,
    shard: Shard,
    found: Mapping[str, tuple[str, str]],
    output: str,
) -> list[dict[str, Any]]:
    """What went wrong in a shard beside what its tests say, for the run's document: a
    launch that did not exit 0 fails the run, through a test that failed or through an
    entry here. found has the shard's outcomes."""
    each, limit = map(worker._format_timeout, (ran["test_limit"], ran["limit"]))
    errors = []
    for how in ran["launches"]:
        end, code, named = how.end, how.code, how.failed
        about: list[tuple[str, str | None, str]] = []
        if end == "gave_up":
            about.append((end, None, f"ended at the shard's limit of {limit}"))
        elif end == "stalled" and found.get(how.test or "", ("",))[0] not in FAILED:
            where = how.test or how.file or "run_test.py, before a file ran"
            about.append((end, how.file, f"nothing moved for {each} in {where}"))
        elif end == "exited" and code not in (0, 1):
            about.append((end, None, f"run_test.py exited with {code}"))
        elif end == "exited" and code == 1 and not named:
            about.append((end, None, "run_test.py exited with 1, and named no file"))
        for file, said in named.items() if end != "missed" and code != 0 else ():
            bad = any(found.get(nid, ("",))[0] in FAILED for nid in shard.tests[file])
            if said or not bad:
                more = (
                    f"run_test.py said more:{said}" if said else "no test of it failed"
                )
                about.append(("failed_file", file, f"{file} failed, and {more}"))
        for reason, file, message in about:
            error = {"shard": ran["shard"], "reason": reason, "exit_code": code}
            errors.append({**error, "file": file, "message": message, "log": output})
    return errors


def beyond(used: dict[int, float], asked: float, unit: str, option: str) -> None:
    """Warn of the shards that used more than a container asks for, which Modal
    bills, and gives only while the machine has it to spare."""
    over = {number: most for number, most in used.items() if most > asked}
    if over:
        shards, worst = count(len(over), "shard"), max(over, key=over.__getitem__)
        most = f"shard {worst} the most with {over[worst]:.1f} {unit.partition(' ')[0]}"
        said = shards, asked, unit, most, option
        log.warning("%s used more than a container's %g %s, %s: see %s", *said)


def tallied(
    verdicts: dict[str, tuple[str, str]], logs: dict[str, str | None]
) -> dict[str, Any]:
    """How a run's tests ended, for its document: how many in each state, those that
    fail the run, each with the first line of its last failure and its shard's output,
    and the flaky ones. logs has that output, if any, for each test that counts."""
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


def execute(
    run: Run,
    workers: Fleet,
    shards: list[Shard],
    told: dict[str, Any],
    directory: Path,
    resources: Resources,
    gaps: Mapping[str, list[dict[str, str]]],
    timings: RunTimes,
    max_containers: int | None,
    procs: int,
) -> int:
    """Run the shards, logging each failure as its shard finishes, keep each shard's
    output and how each test ended in the directory, tell the run's document, and return
    the exit code."""
    meter = run.meter
    state = progress.Running(meter, shards, max_containers=max_containers, procs=procs)
    run.state = state
    containers: set[str] = set()
    cores: dict[int, float] = {}  # per-shard CPU cores used, by shard number
    memory: dict[int, float] = {}  # peak container RAM in GiB
    gpu_memory: dict[int, float] = {}  # peak container GPU memory in GiB
    verdicts = run.verdicts
    tries: dict[str, list[worker.Run]] = {}  # of each test whose shard is back
    absent: dict[int, list[str]] = {}  # by shard, the names sent that no test has
    # By shard, its output where that was kept in full: the disk is not asked
    outputs: dict[int, str] = {}
    errors: list[dict[str, Any]] = []  # see shard_errors
    lost = False  # whether Modal failed to return a shard, or to say none was left
    stopped: KeyboardInterrupt | None = None

    def fails(what: str, *args: Any) -> None:
        """Log what fails the run. The first rings the bell: you may be elsewhere."""
        log.error(what, *args, extra=None if state.failed else RING)
        state.failed += 1

    try:
        for ran in dispatch(workers, told, state):
            if isinstance(ran, Exception):  # which doesn't say whose shard it was
                log.error("Modal lost a shard: %r", ran)
                lost = True
                continue
            number = ran["shard"]
            ends = ", ".join(f"{how.end} {how.code}" for how in ran["launches"])
            ended = number, ran["seconds"], ran["container"], ends
            log.debug("shard %d took %.0f s on container %s: %s", *ended)
            cores[number], memory[number] = ran["cores"], ran["memory"] / 1024
            if ran["gpu_memory"]:
                gpu_memory[number] = ran["gpu_memory"] / 1024
            used = number, ran["cores"], ran["memory"], ran["gpu_memory"]
            log.debug("shard %d used %.1f cores, %d MiB, and %d MiB of a GPU", *used)
            containers.add(ran["container"])
            shard = shards[number - 1]
            output = directory / f"shard-{number}.log"
            try:
                raw_output = gzip.decompress(ran["output"])
                ptcloud_dir()  # you may have deleted it, and with it the run's
                directory.mkdir(mode=0o700, parents=True, exist_ok=True)
                output.write_bytes(raw_output)
                outputs[number] = str(output)
                runs, why = runs_of(ran, shard.nodeids()), unrun(ran, shard.tests)
                # The names that no test has, as a process of theirs says. One
                # distributed backend can't say so if another had it, or if its file may
                # not get to the next
                lacks = {
                    n
                    for process in ran["processes"]
                    if not (process.get("backend") and process.get("file") in why)
                    for n in process.get("missing") or ()
                }
                for process in ran["processes"]:
                    lacks.difference_update(process.get("tests", ()))
                gone = [
                    nodeid
                    for nodeid, tried in runs.items()
                    if nodeid in lacks and not tried
                ]
                for nodeid in gone:
                    del runs[nodeid]
                found = outcomes(runs, why)
                wrong = shard_errors(ran, shard, found, str(output))
            except Exception as error:  # in what the shard left: its tests did not run
                said = f"what the shard left could not be read: {error!r}"
                back = outputs.get(number)
                fails("shard %d: %s%s", number, said, f", see {back}" if back else "")
                about = {"shard": number, "reason": "unread", "exit_code": None}
                about |= {"file": None, "message": said, "log": back}
                errors.append(about)
                verdicts.update(dict.fromkeys(shard.nodeids(), ("not_run", said)))
                continue
            for nodeid in gone:
                fails("missing: %s", nodeid)
                log.error("  %s", MISSING[shard.collected])
            for nodeid, (outcome, said) in found.items():
                if outcome in FAILED:
                    fails("failed: %s", nodeid)
                    log.error("  %s", said.partition("\n")[0])
                elif outcome == "flaky":
                    log.warning("flaky: %s", nodeid)
            missing = sum(outcome == "not_run" for outcome, _ in found.values())
            timings.record(shard, runs)
            if missing:
                unran = number, count(missing, "test"), output
                log.error("shard %d: %s didn't run, see %s", *unran)
                for line in raw_output.decode(errors="replace").splitlines():
                    if (idx := line.find("ERROR: not found:")) >= 0:
                        log.error("  %s", line[idx:])
                state.failed += missing
            for error in wrong:
                fails("shard %d: %s, see %s", number, error["message"], output)
            absent[number] = gone
            errors += wrong
            tries.update(runs)
            verdicts.update(found)  # last: a shard counts once all of this is done
    except KeyboardInterrupt as stop:  # the summary of the shards that count follows
        stopped = stop
    logs: dict[str, str | None] = {}  # each test that counts: its shard's output
    lacking: list[dict[str, str]] = []  # what joins the gaps' not_collected
    lines = []  # of tests.jsonl, one for each test that counts
    for number, shard in enumerate(shards, 1):
        back = outputs.get(number)
        gone = set(absent.get(number, ()))
        why = MISSING[shard.collected]
        for nodeid in shard.nodeids():
            if nodeid in gone:
                gap = {"target": nodeid, "status": "missing", "reason": why}
                lacking.append({**gap, "diagnostic": ""})
            elif not stopped or nodeid in verdicts:  # else its shard was still to come
                outcome, said = verdicts.setdefault(nodeid, ("not_run", LOST))
                logs[nodeid] = back
                each = [t for t in tries.get(nodeid, ()) if t["outcome"] != "not_run"]
                row = {"nodeid": nodeid, "outcome": outcome, "tries": len(each)}
                row |= {"ms": sum(t["ms"] for t in each), "shard": number}
                lines.append(json.dumps({**row, "message": said}) + "\n")
    with contextlib.suppress(OSError):  # it changes nothing about the run
        (directory / "tests.jsonl").write_text("".join(lines))
    counted = len(verdicts) + len(lacking)
    result = tallied(verdicts, logs)
    result["shard_errors"] = sorted(errors, key=lambda error: error["shard"])
    not_collected = [*gaps["not_collected"], *lacking]
    failed = result["failures"] or errors or not_collected or lost
    code = INTERRUPTED if stopped else 1 if failed else 0
    places = {**gaps, "not_collected": not_collected}
    places |= {"logs": str(directory), "modal": workers.address}
    used = containers | set(state.containers)
    now = meter.end() if run.tell else time.monotonic()
    if stopped:
        total = sum(shard.size for shard in shards)
        left = f"{total - counted:,}", count(total, "test")
        log.warning("stopped by Ctrl-C: %s of %s did not run", *left)
    beyond(cores, resources.cpu, "cores", "--cpu")
    beyond(memory, resources.memory / 1024, "GiB of memory", "--memory")
    if resources.gpu is not None:
        gib = GPUS[gpu_name(resources.gpu)].memory_gib * GPU_MEMORY_WARN_RATIO
        beyond(gpu_memory, round(gib, 1), "GiB of GPU memory", "--cpu")
    log.debug("on %s: %s", meter.named(len(used)), meter.where())
    tests, took = count(len(verdicts), "test"), progress.span(now - meter.began)
    price = magenta(progress.price([meter], now))
    words = price, dim("for"), bold(tests), dim("in"), took
    level = logging.INFO if code or result["flaky"] else detail_level.get()
    ring = RING if not stopped and level == logging.INFO else None
    log.log(level, "%s%s", " ".join(words), dim(":") if verdicts else "", extra=ring)
    tally = {o: n for o, n in result["outcomes"].items() if n}
    counts = {o: f"{n:,} {o.replace('_', ' ')}" for o, n in tally.items()}
    # Under it the states: what passed, then in red what fails the run, then the rest
    fine = [counts[o] for o in FINE if o in counts]
    bad = [red(counts[o].upper()) for o in (*FAILED, "not_run") if o in counts]
    if errors:
        bad.append(red(count(len(errors), "shard error").upper()))
    first = int("passed" in counts)
    if states := [*fine[:first], *bad, *fine[first:]]:
        log.log(level, "%s", dim(" • ").join(states), extra=CONTINUED)
    for name, where in (("Logs", directory), ("Modal", workers.address)):
        log.log(level, "%s", dim(str(where)), extra={**CONTINUED, "margin": name})
    # After the summary, so the JSON document is the last thing a run prints
    run.end(code, len(verdicts), {**result, **places})
    if stopped:
        raise stopped
    return code


def run_tests(
    run: Run,
    image: lineage.Build,
    commit: str,
    resources: Resources,
    chosen: Sequence[Selection],
    pytest_args: list[str],
    parent: Path,
    env: dict[str, str],
    listing: bool,
    *,
    build_key: str,
    max_containers: int | None = None,
    no_periodic: bool = False,
) -> int:
    """Run the tests asked for on Modal pools, and keep what they say in a new directory
    in parent, or list the shards. env has your variables, which the containers get: a
    process adds the defaults of its tests."""
    narrowed = filters_tests(pytest_args)  # by your arguments
    if no_periodic:
        pytest_args = [*pytest_args, "--ptcloud-no-periodic"]
    meter, rate = run.meter, run.meter.rate
    idle = SCALEDOWN_SECONDS if listing else HANDOVER_SECONDS
    # ptcloud's defaults across the run: those of the selection that has the most
    union = {name: value for selection in chosen for name, value in selection.env}
    if shown := dict(sorted({**union, **env}.items())):
        pairs = [f"{name}={shlex.quote(value)}" for name, value in shown.items()]
        level = detail_level.get()
        log.log(level, "env: %s", pairs[0])
        for pair in pairs[1:]:
            log.log(level, "     %s", pair, extra=CONTINUED)
    # Whether something could leave a test out of what a path names, or make
    # several of one: your arguments, --no-periodic, or your variables
    filters = "TEST_EXCLUDE_HW_CLASSIFICATION", "TESTING_DEVICE_ONLY_FOR"
    filters += ("TESTING_DEVICE_EXCEPT_FOR",)
    yours = any(env.get(f"PYTORCH_{name}") for name in filters)
    must_collect = narrowed or no_periodic or yours
    # The node ids of a file that is asked for whole too are listed beside it
    alone = [selection for selection in chosen if selection.whole is None]
    named, to_collect = partition(alone, must_collect, commit)
    to_collect += [selection for selection in chosen if selection.whole is not None]
    # The tests of these run as named, with no listing
    direct = [Collected(s, "direct", ids=list(s.targets)) for s in named]
    if direct:
        tests = sum(len(result.ids) for result in direct)
        some = count(tests, "test"), count(len(direct), "file")
        log.debug("skipping collection for %s of %s", *some)
    busy = at_once(resources)
    procs = busy if to_collect else 1
    threads = max(resources.cpu // procs, THREADS)
    device = "cpu"
    if gpu := resources.gpu:
        device = f"{GPUS[gpu_name(gpu)].rate_name}x{gpu_count(gpu)}"
    # A test that you name goes by the runs of its whole file, though it runs by itself
    each = max(resources.cpu // busy, THREADS)
    size = f"c{resources.cpu}-m{resources.memory}-p{busy}-t{each}"
    key = lineage.key(build_key, env)  # what the times go by: all your -e variables
    timings = run.timings = RunTimes(f"{device}-{size}")
    names = {selection.name for selection in chosen}
    # None sizes the fleet automatically and 0 is unbounded, as on the command line
    auto, cap = max_containers is None, max_containers or None
    with contextlib.ExitStack() as stack:

        @stack.callback
        def save() -> None:
            """Once the app has ended, also by Ctrl-C, keep the times of the files done."""
            if run.history is None and (full := timings.full(run.verdicts)):
                with contextlib.suppress(KeyboardInterrupt):  # it ends the save alone
                    times.save(timings.machine, key, full)

        def boot(procs: int, cap: int | None) -> Fleet:
            started = fleet(image, commit, resources, idle, env, procs, cap, parent)
            return stack.enter_context(started)

        workers: Fleet | None = None
        found: list[Collected] = []
        if not to_collect:
            # Fast path: every target is a fully qualified test, so skip collection
            # completely (and skip booting Modal altogether for --list)
            # Only single-test files cannot benefit from splitting.
            if listing or any(len(result.ids) > 1 for result in direct):
                timings.history = times.Loading(timings.machine, key, names).end(5)
            shards, _ = plan(direct, 1, cap, timings, auto=False, rate=rate)
        else:
            if run.history is None:  # both are read while the files are listed
                loading = times.Loading(timings.machine, key, names)
                stack.callback(loading.end, 0)
                ci: dict[bool, dict[str, float]] = {}
                read = threading.Thread(target=lambda: ci.update(_ci_times(names)))
                read.daemon = True
                read.start()
            else:
                timings.history, timings.ci = run.history, run.ci_seconds
            workers = boot(procs, cap)
            if run.history is None:  # a trial's time has the start of its app
                meter.began = time.monotonic()
            run.app = workers.app
            if run.stopped.is_set():  # by one who had no app to stop
                return INTERRUPTED
            meter.ask = workers.containers
            stack.enter_context(progress.polled(meter.look))
            # Single-batch collection runs on the main pool so the warm container
            # immediately serves the first shards with zero extra cold-start wait
            few = len({s.name for s in to_collect}) <= worker.CALL_FILES
            collectors = workers.pool if few else workers.collector
            found = gather(collectors, resources, to_collect, pytest_args, meter)
            if run.history is None:
                timings.history = loading.end(5)
                timings.ci = ci.get(bool(resources.gpu), {})
            if run.stopped.is_set():  # as it listed, and Modal may not have ended it
                return INTERRUPTED
            # A test that its file's own listing has runs once, under the file's defaults
            has: dict[int | None, set[str]]
            has = {result.selection.id: set(result.ids) for result in found}
            for result in found:
                whole = has.get(result.selection.whole, set())
                result.ids = [nid for nid in result.ids if nid not in whole]
            if not pytest_args:  # the key has none of these, --no-periodic included
                files = (r for r in found if not r.selection.targets)
                timings.whole = {r.selection.name: r.ids for r in files if r.ids}
            how = {"auto": auto, "rate": rate, "narrowed": narrowed}
            shards, cap = plan([*found, *direct], procs, cap, timings, **how)
        # What the listings left out: what fails the run, and the files that
        # run_test.py doesn't run there. A file with two selections says it once
        failures = {tuple(gap.items()): gap for r in found for gap in trouble(r)}
        excluded = [r for r in found if r.status == "excluded"]
        left_out = {result.selection.file: result.reason for result in excluded}
        gaps: dict[str, list[dict[str, str]]] = {
            "not_collected": list(failures.values()),
            "excluded": [{"file": f, "reason": why} for f, why in left_out.items()],
        }
        code = 1 if gaps["not_collected"] else 0 if shards else 5  # as pytest exits
        estimate = _log_plan(shards, cap, procs, rate)
        address = workers.address if workers is not None else None
        if listing:
            each = [
                {
                    "seconds": round(shard.seconds),
                    "pool": shard.pool,
                    "collected": shard.collected,
                    "tests": shard.nodeids(),
                }
                for shard in shards
            ]
            estimate["cost_usd"] = float(round(estimate["cost_usd"], 2))
            rest = {"estimate": estimate, "shards": each, **gaps, "not_run": []}
            tests = sum(shard.size for shard in shards)
            return run.end(code, tests, {**rest, "modal": address})
        if not shards:  # a run without tests has no directory
            places = {**gaps, "logs": None, "modal": address}
            return run.end(code, 0, {**tallied({}, {}), "shard_errors": [], **places})
        if workers is None:
            # One test that is all there is to run: a file that makes tests for devices
            # then makes that one alone. See worker.DEVICE_TARGET
            if len(named) == 1 and len(named[0].targets) == 1 and not pytest_args:
                name = named[0].targets[0].removeprefix("test/")
                text = sync.read(commit, named[0].file)
                makes = "instantiate_device_type_tests(" in text
                if makes and all(map(str.isidentifier, name.split("::")[1:])):
                    env = {**env, worker.DEVICE_TARGET: name}
            workers = boot(1, cap)
            meter.ask = workers.containers
            stack.enter_context(progress.polled(meter.look))
        limits = {"max_containers": cap, "procs": procs}
        cost = float(estimate["cost_usd"])
        run.estimate = {**estimate, "cost_usd": cost, "shards": len(shards), **limits}
        check_plan(shards, [nid for r in (*found, *direct) for nid in r.ids])
        told = {"args": pytest_args, "threads": threads}
        what = workers, shards, told, workers.directory, resources, gaps, timings
        return execute(run, *what, **limits)
