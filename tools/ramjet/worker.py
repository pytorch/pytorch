"""The class ramjet test runs on Modal. Each container boots from the build image,
brings its /pytorch to your working tree once, and then serves calls. It is imported
in the containers, so it uses only the standard library and modal."""

import contextlib
import gzip
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from collections.abc import Collection, Generator, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

import modal


ROOT = "/pytorch"
# Your changes since the build image's commit, where test.py mounts them
CHANGES = "/tmp/ramjet/changes.tar"
DELETED = "/tmp/ramjet/deleted"  # paths, NUL-separated
TAIL = 2000  # characters of a failed collect's output to return
# pytest's plugin that names the tests marked @serialTest
SERIAL = "tools.ramjet.serial"
# Single-file shards with at most this many tests pass each node id directly to
# pytest via --pytest-single-test so pytest skips collecting the rest of the file
DIRECT_TARGET_LIMIT = 64
# Consumed by common_device_type in the selected test process.
DEVICE_TARGET = "_PYTORCH_TEST_DEVICE_TARGET"
# The files a container lists the tests of at once: the fastest tried, in one that
# may use 16 CPUs more than its cores. More files are listed by forks of FORKS
AT_ONCE = 16
FORKS = str(Path(__file__).with_name("collect.py"))
# A container gives up on a file's tests, which it lists in seconds, after
# COLLECT_SECONDS, on a single hung test after TEST_TIMEOUT_SECONDS (or
# SLOW_TEST_TIMEOUT_SECONDS under PYTORCH_TEST_WITH_SLOW=1, killing the shard's
# process tree, recording timed_out, and resuming the remaining tests), and on a
# whole shard after GIVE_UP_SECONDS (or SLOW_GIVE_UP_SECONDS so a hung slow test
# still leaves room for the rest of the shard); Modal ends any call at CALL_SECONDS
COLLECT_SECONDS = 5 * 60
TEST_TIMEOUT_SECONDS = 10 * 60
SLOW_TEST_TIMEOUT_SECONDS = 25 * 60
GIVE_UP_SECONDS = 30 * 60
SLOW_GIVE_UP_SECONDS = 45 * 60
CALL_SECONDS = SLOW_GIVE_UP_SECONDS + 5 * 60
TELL_SECONDS = 2  # between two words of how far a shard is, for test.py's progress
# What run_test.py prints as it starts a test file and as it ends
PROCESS = re.compile(rb"(Running|Finished) (\S+) \d+/\d+ \.\.\. \[")
# Where torchci's plugin names the test a process runs, for run_test.py: its
# report_inflight in pytest's cache, under conftest's STEPCURRENT_CACHE_DIR and the
# test file's name, which may have a directory
IN_FLIGHT = ".pytest_cache/v/cache/stepcurrent/**/report_inflight"
# CI's list of disabled tests, fetched as run_test.py fetches it in CI, to where
# --import-disabled-tests reads it
DISABLED = "from tools.stats import import_test_stats as stats; "
DISABLED += "stats.get_disabled_tests('test')"
# How run_test.py runs test files, as this prints it in /pytorch/test: the files it
# runs with nothing beside them, the files it runs in this container at all, and the
# files whose custom handler spawns per-test --subprocess runs.
ALLOWS = "import json, shutil, sys, run_test as rules; "
ALLOWS += "alone = [name for name in rules.TESTS if rules.must_serial(name)]; "
ALLOWS += "runs = rules.get_selected_tests(rules.parse_args()); "
ALLOWS += (
    "subproc = [name for name, fn in rules.CUSTOM_HANDLERS.items() "
    "if fn is rules.run_test_with_subprocess "
    "or 'run_test_with_class_supervisors' "
    "in getattr(getattr(fn, '__code__', None), 'co_names', ())]; "
    "dist_envs = [{'BACKEND': b, **env} "
    "for b, env in rules.DISTRIBUTED_TESTS_CONFIG.items() "
    "if (sys.platform != 'win32' or b == 'gloo') "
    "and (b != 'mpi' or shutil.which('mpiexec'))]; "
    "dist = {name: dist_envs "
    "for name, fn in rules.CUSTOM_HANDLERS.items() "
    "if fn is rules.test_distributed}; "
)
ALLOWS += (
    "print(json.dumps({"
    "'alone': alone, "
    "'runs': runs, "
    "'subproc': subproc, "
    "'distributed': dist"
    "}))"
)


# What prints the MiB in use on each GPU, every so many milliseconds
GPU_MEMORY = "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"
GPU_MEMORY += " --loop-ms={}"


class Collected(TypedDict):
    name: str  # the test file, as run_test.py names it: nn/test_init
    ids: list[str]  # as pytest prints them: test/test_nn.py::TestNN::test_linear
    serial: list[str]  # the file's tests marked @serialTest, whatever leaves them out
    error: str  # the end of the output if collecting failed, else empty
    seconds: float  # how long collecting took
    container: str  # Modal's id for the container that did it
    alone: bool  # whether run_test.py runs the file with nothing beside it
    runs: bool  # whether run_test.py runs the file in this container: if not, no ids
    forked: bool  # whether collected via a pre-imported fork (collect.py)
    subproc: bool  # whether run_test.py runs each test via --subprocess


class _OptionalResult(TypedDict, total=False):
    sample_seconds: list[float]
    backend_counts: dict[str, int]


class Ran(_OptionalResult):
    shard: int  # the number test.py gave it
    code: int | None  # run_test.py's exit code; None if GIVE_UP_SECONDS ended it
    reports: dict[str, str]  # torchci's reports by file name: a JSON line per test run
    output: bytes  # what run_test.py printed, gzipped
    seconds: float  # how long the shard took
    container: str  # Modal's id for the container that ran it
    cores: float  # how many its processes kept busy, on average
    memory: int  # the most MiB in use in the container while it ran
    gpu_memory: int  # the most MiB in use on a GPU


Test = tuple[str, str, str]  # as torchci identifies it: file, suite and case name
# How far a shard is: how many tests of each of its files have ended, and the files
# currently running, each with the test it runs or ran last, if it has had one
Said = tuple[dict[str, int], dict[str, Test | None]]
Active = tuple[Path, dict[str, Any], Test]


def identity(nodeid: str) -> Test:
    """How torchci identifies the test with a node id: by its file, innermost class
    and name."""
    path, bracket, parameters = nodeid.partition("[")  # which may hold a :: too
    file, *rest = path.split("::")
    # Method names built by @parametrize can themselves contain "::" (e.g.
    # "..._expected_at::kCPU"), so stop collecting parent classes at the test method
    # (module-level test_* functions, or class-level test* methods; assumes no
    # top-level class test_* or nested class test* TestCase classes exist).
    for i, part in enumerate(rest):
        is_test = part.startswith("test" if i else "test_")
        if is_test or not part.isidentifier():
            classes, case = rest[:i], "::".join(rest[i:])
            break
    else:
        classes, case = rest[:-1], rest[-1] if rest else ""
    return file, classes[-1] if classes else "", f"{case}{bracket}{parameters}"


@dataclass
class Sample:
    """First-attempt test body time, excluding the first case's device warmup."""

    sent: Counter[Test]
    first: tuple[int, Test] | None = None
    elapsed: dict[Test, int | None] = field(default_factory=dict)

    def record(self, test: Test, run: dict[str, Any]) -> None:
        if not self.sent[test]:
            return
        start, end = run.get("started_at"), run.get("ended_at")
        if type(start) is int and (self.first is None or start < self.first[0]):
            self.first = start, test
        if (
            self.sent[test] == 1
            and test not in self.elapsed
            and run.get("rerun_number") == 0
            and run.get("outcome") in ("passed", "skipped", "xfailed")
            and type(start) is int
            and type(end) is int
            and 0 <= end - start <= SLOW_TEST_TIMEOUT_SECONDS * 1000
        ):
            self.elapsed[test] = end - start
        else:
            self.elapsed[test] = None

    def seconds(self, active: Active | None = None) -> list[float]:
        if self.first is None:
            return []
        start, first = self.first
        seconds = [
            ms / 1000
            for test, ms in self.elapsed.items()
            if ms is not None and test != first
        ]
        if active:
            _, flight, test = active
            since = flight.get("started_at")
            now = time.time()
            if (
                self.sent[test] == 1
                and test not in self.elapsed
                and flight.get("rerun_number") == 0
                and (type(since) is int or type(since) is float)
                and start / 1000 <= since <= now
            ):
                seconds.append(now - since)
        return seconds


@dataclass
class Watch:
    """How far a shard is, read from what run_test.py and its test processes write
    as they run."""

    reports: Path  # torchci's, for the shard: each gets a line as a test's run ends
    output: Path  # what run_test.py prints: see PROCESS
    where: dict[Test, str]  # the test file that runs each of the shard's tests
    read: dict[Path, int] = field(default_factory=dict)  # bytes of each, so far
    ended: set[Test] = field(default_factory=set)
    repeated: set[str] = field(default_factory=set)  # files with repeated test runs
    running: dict[str, Test | None] = field(default_factory=dict)
    # The test in flight at the last look: see active_inflight
    active: Active | None = None
    sample: Sample | None = None

    def fresh(self, path: Path) -> list[bytes]:
        """The lines a file has gained since the last look."""
        try:
            with open(path, "rb") as file:
                file.seek(self.read.get(path, 0))
                *lines, rest = file.read().split(b"\n")  # the last: being written
                self.read[path] = file.tell() - len(rest)
        except OSError:
            return []
        return lines

    def active_inflight(self) -> Active | None:
        """The live report_inflight entry for a test currently running in this shard."""
        best: tuple[float, Path, dict[str, Any], Test] | None = None
        for path in Path(ROOT).glob(IN_FLIGHT):
            # Gone, being written, or of a test that is not this shard's
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                flight = json.loads(path.read_text())
                if not isinstance(flight, dict):
                    continue
                report_path = flight["path"]
                if not report_path.startswith(f"{self.reports}/"):
                    continue
                expected = flight.get("report_size")
                if expected is not None and os.path.getsize(report_path) != expected:
                    continue
                named = flight["test"]
                test: Test = (named["file"], named["suite"], named["case_name"])
                if self.where.get(test) not in self.running:
                    continue
                started = float(flight.get("started_at", 0.0))
                if best is None or started >= best[0]:
                    best = (started, path, flight, test)
        return None if best is None else best[1:]

    def look(self) -> Said:
        """What the shard's test files have done, and do now: see Said."""
        for path in self.reports.glob("*.jsonl"):
            for line in self.fresh(path):
                with contextlib.suppress(ValueError, KeyError):  # torn, or no run
                    run = json.loads(line)
                    if run["type"] == "run":
                        test = run["file"], run["suite"], run["case_name"]
                        if test in self.ended and test in self.where:
                            self.repeated.add(self.where[test])
                        self.ended.add(test)
                        if self.sample is not None:
                            self.sample.record(test, run)
        for line in self.fresh(self.output):
            if printed := PROCESS.match(line):
                name = printed[2].decode(errors="replace")
                if printed[1] == b"Running":
                    self.running[name] = None
                else:
                    self.running.pop(name, None)
        self.active = self.active_inflight()
        if self.active:
            test = self.active[2]
            self.running[self.where[test]] = test
        done = Counter(self.where[test] for test in self.ended & self.where.keys())
        return dict(done), dict(self.running)


def _format_timeout(seconds: float) -> str:
    whole = int(seconds)
    if whole == seconds and whole >= 60 and whole % 60 == 0:
        return f"{whole // 60}min"
    return f"{whole}s" if whole == seconds else f"{seconds:g}s"


def _append_timeout_run(
    inflight_path: Path, flight: Mapping[str, Any], limit: str
) -> bool:
    """Record a hung test as timed_out in its torchci report and clear report_inflight."""
    inflight_path.unlink(missing_ok=True)
    report_path = Path(flight["path"])
    try:
        size = report_path.stat().st_size
    except OSError:
        return False
    expected = flight.get("report_size")
    if expected is not None and size != expected:
        return False
    test = flight["test"]
    record = {
        "type": "run",
        "schema_version": "1.0",
        "id": str(uuid.uuid4()),
        "file": test["file"],
        "suite": test["suite"],
        "case_name": test["case_name"],
        "language": test.get("language", "python"),
        "declared_case_name": test.get("declared_case_name", test["case_name"]),
        "rerun_number": flight.get("rerun_number", 0),
        "outcome": "timed_out",
        "outcome_summary": f"timed out after {limit}",
        "started_at": int(flight.get("started_at", time.time()) * 1000),
        "ended_at": int(time.time() * 1000),
        "properties": {},
    }
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    with open(report_path, "a", encoding="utf-8", newline="\n") as f:
        f.write(line.encode("utf-8", "replace").decode() + "\n")
    return True


def environ(unset: Collection[str] = ()) -> dict[str, str]:
    """The environment of what a container runs in /pytorch."""
    # Modal's PYTHONPATH holds its own packages and the tools/ it mounts to import
    # this module, which would shadow /pytorch/tools; the image sets none
    drop = {"PYTHONPATH", *unset}
    return {key: value for key, value in os.environ.items() if key not in drop}


def narrow_targets(tests: Mapping[str, list[str]]) -> list[str]:
    """Pytest targets (relative to /pytorch/test) to pass via --pytest-single-test
    for a single-file shard so pytest avoids collecting the rest of the file. Empty
    for multi-file shards or large multi-class shards, where --nodeid-file selects."""
    if len(tests) != 1:
        return []
    name, ids = next(iter(tests.items()))
    prefix = f"test/{name}.py::"
    if not ids or any(not nid.startswith(prefix) for nid in ids):
        return []
    # Node ids with embedded newlines or "::" inside the method name cannot be
    # parsed back by pytest's CLI target parser; let class target or --nodeid-file select.
    if len(ids) <= DIRECT_TARGET_LIMIT and not any(
        "\n" in nid or "::" in identity(nid)[2].partition("[")[0] for nid in ids
    ):
        return [nid.removeprefix("test/") for nid in ids]
    parents = set()
    for nid in ids:
        head = nid.partition("[")[0].removeprefix(prefix)
        first, sep, _ = head.partition("::")
        if not first.isidentifier() or (sep and not identity(nid)[1]):
            return []
        parents.add(first)
    if len(parents) == 1:
        return [f"{name}.py::{next(iter(parents))}"]
    return []


def listing(
    name: str,
    pytest_args: list[str],
    serial: str,
    targets: Sequence[str] = (),
) -> list[str]:
    """What python gets, in /pytorch/test, to list the tests of one of run_test.py's
    test files. ramjet's plugin writes collected and @serialTest ids as JSON to serial."""
    # Launched as run_test.py launches it, so the file's __main__ guard decides
    # here too: pytest alone collects files that guard never lets run. And with
    # CI's slow list, as a shard's launch has it: the tests on it run only where
    # PYTORCH_TEST_WITH_SLOW is set, and one listed that doesn't run counts as
    # not run
    launch = [f"{name}.py", "--use-pytest", "--collect-only", "--import-slow-tests"]
    plugins = ["-p", SERIAL, f"--ramjet-serial={serial}"]
    scoped = [
        arg
        for target in targets
        for arg in ("--pytest-single-test", target.removeprefix("test/"))
    ]
    # Last, so a -v among your arguments can't turn the ids into a tree
    return [*launch, *plugins, *scoped, *pytest_args, "--verbosity=-1"]


def allows() -> dict[str, Any]:
    """How run_test.py runs test files in this container: see ALLOWS."""
    output = {"capture_output": True, "text": True}
    command = [sys.executable, "-c", ALLOWS]
    done = subprocess.run(command, cwd=f"{ROOT}/test", env=environ(), **output)
    if done.returncode != 0:
        raise RuntimeError(f"can't read the container:\n{done.stderr[-TAIL:]}")
    return json.loads(done.stdout.splitlines()[-1])


def _proc_table() -> dict[int, tuple[int, int, int]]:
    """Linux /proc snapshot: pid -> (ppid, pgrp, starttime)."""
    table: dict[int, tuple[int, int, int]] = {}
    proc = Path("/proc")
    if not proc.is_dir():
        return table
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            text = (entry / "stat").read_text()
        except OSError:
            continue
        _, sep, after = text.rpartition(")")
        if not sep:
            continue
        fields = after.split()
        if len(fields) > 19:
            table[int(entry.name)] = (int(fields[1]), int(fields[2]), int(fields[19]))
    return table


def _descendants(
    roots: Iterable[int], table: Mapping[int, tuple[int, int, int]]
) -> tuple[set[int], set[int]]:
    """All descendant pids of roots and their process groups."""
    children: dict[int, list[int]] = {}
    for pid, (ppid, _, _) in table.items():
        children.setdefault(ppid, []).append(pid)
    pids: set[int] = set()
    pgids: set[int] = set()
    stack: list[int] = []
    for root in roots:
        stack.extend(children.get(root, ()))
    while stack:
        pid = stack.pop()
        if pid in pids:
            continue
        pids.add(pid)
        if pid in table:
            pgids.add(table[pid][1])
        stack.extend(children.get(pid, ()))
    return pids, pgids


def _pipe_logs(root_pid: int) -> list[Path]:
    """Open run_test.py --pipe-logs temp files held by root_pid or its descendants."""
    table = _proc_table()
    if not table:
        return []
    descendants, _ = _descendants([root_pid], table)
    found: list[Path] = []
    seen: set[Path] = set()
    for pid in (root_pid, *descendants):
        try:
            entries = list(Path(f"/proc/{pid}/fd").iterdir())
        except OSError:
            continue
        for entry in entries:
            try:
                target = os.readlink(entry)
            except OSError:
                continue
            if target.endswith("_toprint.log"):
                path = Path(target)
                if path not in seen:
                    seen.add(path)
                    found.append(path)
    return found


def _dump_pipe_logs(paths: Iterable[Path], printed: Any) -> None:
    """Append buffered --pipe-logs files from a killed run to shard output."""
    for path in paths:
        try:
            data = path.read_bytes()
        except OSError:
            continue
        with contextlib.suppress(OSError):
            path.unlink()
        if data:
            printed.seek(0, os.SEEK_END)
            printed.write(f"\n[ramjet] buffered log ({path.name}):\n".encode())
            printed.write(data)
            if not data.endswith(b"\n"):
                printed.write(b"\n")
            printed.flush()


def _note(printed: Any, text: str) -> None:
    """Add a line of ramjet's own to a shard's output."""
    printed.seek(0, os.SEEK_END)
    printed.write(f"\n[ramjet] {text}\n".encode())
    printed.flush()


def kill_tree(
    process: subprocess.Popen[Any], grace: float = 5.0, hard_root: bool = False
) -> tuple[int, Any]:
    """Terminate process and every descendant, including children that started
    their own sessions. When hard_root is True, SIGKILL process first so a
    parent runner (run_test.py) cannot race to record a killed child as crashed."""
    my_pgrp = os.getpgrp()
    before = _proc_table()
    root_start = before[process.pid][2] if process.pid in before else 0
    seen_pids, seen_pgids = _descendants([process.pid], before)
    seen_pgids.add(process.pid)
    reaped: tuple[int, Any] | None = None
    if hard_root:
        with contextlib.suppress(ProcessLookupError):
            os.kill(process.pid, signal.SIGKILL)
        _, status, rusage = os.wait4(process.pid, 0)
        reaped = (status, rusage)
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            pid, status, rusage = os.wait4(process.pid, os.WNOHANG)
            if pid:
                reaped = (status, rusage)
                break
            time.sleep(0.05)
    after = _proc_table()
    if after:
        more_pids, more_pgids = _descendants([process.pid, *seen_pids], after)
        seen_pids |= more_pids
        seen_pgids |= more_pgids
        seen_pgids.discard(my_pgrp)
        killed_pgids: set[int] = set()
        for pid, (_, pgrp, start) in after.items():
            if pid == os.getpid() or start < root_start:
                continue
            if pgrp in seen_pgids and pgrp not in killed_pgids:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(pgrp, signal.SIGKILL)
                killed_pgids.add(pgrp)
            if pid in seen_pids or pgrp in seen_pgids:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, signal.SIGKILL)
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    if reaped is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        _, status, rusage = os.wait4(process.pid, 0)
        reaped = (status, rusage)
    process.returncode = os.waitstatus_to_exitcode(reaped[0])
    return reaped


def _end(process: subprocess.Popen[Any], printed: Any, hard_root: bool) -> float:
    """Kill a shard's run_test.py with every process it started, add what they had
    buffered for --pipe-logs to the shard's output, and return its CPU seconds."""
    pipe_logs = _pipe_logs(process.pid)
    _, rusage = kill_tree(process, hard_root=hard_root)
    _dump_pipe_logs(pipe_logs, printed)
    return rusage.ru_utime + rusage.ru_stime


def in_use() -> int:
    """The MiB of memory in use in this container, each page once, as its cgroup
    counts them. Its processes' own counts add up to several times that: each
    names the pages it shares with others."""
    kib = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, _, rest = line.partition(":")
        kib[name] = int(rest.split()[0])
    return (kib["MemTotal"] - kib["MemAvailable"]) // 1024


@contextlib.contextmanager
def gauged() -> Iterator[list[int]]:
    """For the block, the MiB in use on each GPU are read every TELL_SECONDS: after
    it, the list holds them. None without nvidia-smi, as where there is no GPU."""
    read: list[int] = []
    every = GPU_MEMORY.format(int(1000 * TELL_SECONDS)).split()
    pipes = {"stdout": subprocess.PIPE, "stderr": subprocess.DEVNULL, "text": True}
    try:
        gauge = subprocess.Popen(every, **pipes)
    except OSError:
        yield read
        return
    try:
        yield read
    finally:
        gauge.kill()
        said, _ = gauge.communicate()
        read += [int(mib) for mib in said.split() if mib.isdigit()]


def fetch_disabled(output: Any = None, env: dict[str, str] | None = None) -> bool:
    """Download CI's disabled-tests list once per container."""
    done = subprocess.run(
        [sys.executable, "-c", DISABLED],
        cwd=ROOT,
        env=environ() if env is None else env,
        stdout=subprocess.DEVNULL if output is None else output,
        stderr=subprocess.DEVNULL if output is None else subprocess.STDOUT,
    )
    return done.returncode == 0


_FETCH_LOCK = threading.Lock()
_ALLOWS_LOCK = threading.Lock()
# The slots of this container that a shard has: Modal runs several shards in it at
# once, and each says which it has, for test.py's progress
_SLOTS: set[int] = set()
_SLOTS_LOCK = threading.Lock()


@contextlib.contextmanager
def slot() -> Iterator[int]:
    """For the block, the lowest of this container's slots that no shard has, from 1."""
    with _SLOTS_LOCK:
        mine = min(set(range(1, len(_SLOTS) + 2)) - _SLOTS)
        _SLOTS.add(mine)
    try:
        yield mine
    finally:
        _SLOTS.discard(mine)


class Worker:
    allows: dict[str, Any] | None = None
    disabled: Future[bool] | None = None
    fetched = False  # CI's list of disabled tests, which a container fetches once

    def _allows(self) -> dict[str, Any]:
        """Read allows lazily on first collect() so containers that only run
        shards skip an extra torch-importing subprocess."""
        if self.allows is None:
            with _ALLOWS_LOCK:
                if self.allows is None:
                    self.allows = allows()
        return self.allows

    def _distributed(self, files: Iterable[str]) -> set[str]:
        """Those of the files that test_distributed runs once per backend. They are
        under distributed/, so a shard without such a file never reads allows."""
        named = {file for file in files if file.startswith("distributed/")}
        return named & self._allows()["distributed"].keys() if named else named

    @modal.enter()
    def sync(self) -> None:
        """Once per container, what run.sync_files does to a runner: rm for the files
        deleted, then a tar of those changed."""
        for path in filter(None, Path(DELETED).read_text().split("\0")):
            Path(ROOT, path).unlink(missing_ok=True)
        if Path(CHANGES).stat().st_size:  # empty when no file changed
            subprocess.run(["tar", "-xf", CHANGES], cwd=ROOT, check=True)
        # Download CI's disabled-tests list once so concurrent run() calls never race
        pool = ThreadPoolExecutor(1)
        self.disabled = pool.submit(fetch_disabled)
        pool.shutdown(wait=False)

    @modal.method()
    def collect(
        self,
        names: list[str],
        pytest_args: list[str],
        queue: str,
        targets: Mapping[str, list[str]] | None = None,
        unset_env: Mapping[str, Sequence[str]] | None = None,
    ) -> list[Collected]:
        """collect_file's answer for each test file named, in the order of names. As
        a file's tests are listed, name it on the queue with that id, for test.py's
        progress."""
        told = modal.Queue.from_id(queue)
        found = {}
        for file in self.files(names, pytest_args, targets, unset_env):
            found[file["name"]] = file
            # Without waiting: the files are listed whether or not the queue takes it
            with contextlib.suppress(Exception):
                told.put(file["name"], block=False)
        return [found[name] for name in names]

    def files(
        self,
        names: list[str],
        pytest_args: list[str],
        targets: Mapping[str, list[str]] | None = None,
        unset_env: Mapping[str, Sequence[str]] | None = None,
    ) -> Iterator[Collected]:
        """collect_file's answer for each test file named, as it comes. A file that
        run_test.py doesn't run in this container has no tests to list. Of the
        others, AT_ONCE are listed at a time. Up to as many, each by a process of
        its own. More, by forks of one process, and those that fail there by a
        process of their own after all: a file's failure is always that of its own
        process."""
        targets, unset_env = targets or {}, unset_env or {}
        allows_data = self._allows()
        runs = set(allows_data["runs"])
        for name in names:
            if name not in runs:
                yield self.answer(name, ("", ""), "", 0.0)
        left = [name for name in names if name in runs]
        # Files that drop container-level default env vars or require
        # per-backend env vars (test_distributed) cannot share collect.py's
        # pre-imported parent, so run them in fresh per-file subprocesses.
        dist = allows_data["distributed"]
        standalone = [name for name in left if name in dist or unset_env.get(name)]
        forkable = [name for name in left if name not in standalone]
        if len(forkable) > AT_ONCE:
            forkable = yield from self.fork(forkable, pytest_args, targets)
        with ThreadPoolExecutor(AT_ONCE) as pool:

            def one(name: str) -> Collected:
                return self.collect_file(
                    name, pytest_args, targets.get(name, ()), unset_env.get(name, ())
                )

            yield from pool.map(one, [*forkable, *standalone])

    def fork(
        self,
        names: list[str],
        pytest_args: list[str],
        targets: Mapping[str, list[str]],
    ) -> Generator[Collected, None, list[str]]:
        """collect_file's answer for each file that FORKS lists the tests of, as its
        fork ends. Return the other files: those that failed there, and those it
        had left when it died."""
        with tempfile.TemporaryDirectory() as scratch:
            wrote, jobs = {}, []
            for number, name in enumerate(names):
                # What the file prints, and what the serial plugin writes
                files = [f"{scratch}/{number}.{k}" for k in ("out", "serial")]
                for file in files:  # empty, for a file that starts no pytest
                    Path(file).touch()
                argv = listing(name, pytest_args, files[1], targets.get(name, ()))
                jobs.append({"file": name, "argv": argv, "out": files[0]})
                wrote[name] = files
            work = {"jobs": jobs, "at_once": AT_ONCE, "seconds": COLLECT_SECONDS}
            Path(scratch, "work.json").write_text(json.dumps(work))
            command = [sys.executable, "-bb", FORKS, f"{scratch}/work.json"]
            # A session of its own, so that its forks can be ended with it
            where = {"cwd": f"{ROOT}/test", "env": environ(), "start_new_session": True}
            read, write = os.pipe()
            forks = subprocess.Popen(command, stdout=write, **where)
            os.close(write)
            with forks, open(read) as said:
                try:
                    for line in said:
                        name, code, seconds = json.loads(line)
                        if code == 0:
                            files = wrote.pop(name)
                            texts = [Path(f).read_text(errors="replace") for f in files]
                            yield self.answer(name, texts, "", seconds, forked=True)
                finally:  # also when the caller wants no more
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(forks.pid, signal.SIGKILL)
        return list(wrote)

    def _run_collect(
        self,
        name: str,
        pytest_args: list[str],
        targets: Sequence[str],
        unset: Collection[str] = (),
        extra_env: Mapping[str, str] | None = None,
    ) -> tuple[int, tuple[str, str], str]:
        env = {**environ(unset), **(extra_env or {})}
        where = {"cwd": f"{ROOT}/test", "env": env, "timeout": COLLECT_SECONDS}
        output = {"capture_output": True, "text": True, "errors": "replace"}
        with tempfile.NamedTemporaryFile("r") as serial:
            command = [sys.executable, "-bb"]
            command += listing(name, pytest_args, serial.name, targets)
            try:
                done = subprocess.run(command, **where, **output)
            except subprocess.TimeoutExpired:
                slow = f"still collecting after {COLLECT_SECONDS} s"
                done = subprocess.CompletedProcess(command, 1, "", slow)
            error = ""
            if done.returncode:  # with nothing printed, as when a signal ends it
                said = (done.stderr + done.stdout)[-TAIL:]
                error = said or f"python exited with {done.returncode}"
            wrote = done.stdout, serial.read()
        return done.returncode, wrote, error

    def _collect_once(
        self,
        name: str,
        pytest_args: list[str],
        targets: Sequence[str],
        unset: Collection[str],
        extra_env: Mapping[str, str] | None = None,
    ) -> tuple[tuple[str, str], str, bool]:
        returncode, wrote, error = self._run_collect(
            name, pytest_args, targets, unset, extra_env
        )
        # If one of multiple scoped targets does not exist (pytest exit 4), retry
        # collecting the whole file so valid sibling targets still collect while
        # keeping the missing-target error loud
        keep_ids = False
        if len(targets) > 1 and returncode == 4 and "ERROR: not found:" in error:
            missing = "\n".join(
                line[idx:]
                for line in error.splitlines()
                if (idx := line.find("ERROR: not found:")) >= 0
            )
            returncode, wrote, error = self._run_collect(
                name, pytest_args, (), unset, extra_env
            )
            if not returncode:
                error, keep_ids = missing, True
        return wrote, error, keep_ids

    def collect_file(
        self,
        name: str,
        pytest_args: list[str],
        targets: Sequence[str] = (),
        unset: Collection[str] = (),
    ) -> Collected:
        """The tests run_test.py would run here from one of its test files, listed
        by a process of its own."""
        start = time.monotonic()
        dist_envs = self._allows()["distributed"].get(name)
        if dist_envs is None:
            wrote, error, keep = self._collect_once(name, pytest_args, targets, unset)
            return self.answer(name, wrote, error, time.monotonic() - start, keep)
        # test_distributed() runs the file once per active backend with BACKEND,
        # WORLD_SIZE, and TEMP_DIR set; collect each backend and take the union
        ids: dict[str, None] = {}  # in the order they come, each once
        serial: dict[str, None] = {}
        errors: list[str] = []
        keep_any = False
        with tempfile.TemporaryDirectory() as tmp_dir:
            Path(tmp_dir, "barrier").mkdir()
            Path(tmp_dir, "test_dir").mkdir()
            for dist_env in dist_envs:
                env = {**dist_env, "TEMP_DIR": tmp_dir}
                wrote, error, keep = self._collect_once(
                    name, pytest_args, targets, unset, env
                )
                part = self.answer(name, wrote, error, 0.0, keep)
                ids.update(dict.fromkeys(part["ids"]))
                serial.update(dict.fromkeys(part["serial"]))
                if error:
                    errors.append(f"[{dist_env['BACKEND']}] {error}")
                    keep_any = keep_any or keep
        keep = keep_any or (bool(ids) and len(errors) < len(dist_envs))
        merged = "", json.dumps({"ids": list(ids), "serial": list(serial)})
        took = time.monotonic() - start
        return self.answer(name, merged, "\n".join(errors), took, keep)

    def answer(
        self,
        name: str,
        wrote: Iterable[str],
        error: str,
        seconds: float,
        keep_ids: bool = False,
        forked: bool = False,
    ) -> Collected:
        """What listing a file's tests came to. Of wrote, the first is what the file
        printed and the second what ramjet's serial plugin wrote (JSON with ids and
        serial, or nothing if the file started no pytest). error is the end of what
        it said if it failed."""
        printed, serial = wrote
        prefix = f"test/{name}.py::"  # the other lines are the file's own output
        if error and not keep_ids:
            ids, serial_ids = [], []
        elif serial.startswith("{"):
            try:
                data = json.loads(serial)
                ids = [nid for nid in data["ids"] if nid.startswith(prefix)]
                serial_ids = list(data["serial"])
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                ids, serial_ids = [], []
                error = error or "unreadable --ramjet-serial output"
        else:
            ids = [line for line in printed.splitlines() if line.startswith(prefix)]
            serial_ids = list(filter(None, serial.split("\n")))
        allows_data = self._allows()
        return {
            "name": name,
            "ids": ids,
            "serial": serial_ids,
            "error": error,
            "seconds": seconds,
            "container": os.environ.get("MODAL_TASK_ID", ""),
            "alone": name in allows_data["alone"],
            "runs": name in allows_data["runs"],
            "forked": forked,
            "subproc": name in allows_data["subproc"],
        }

    @modal.method()
    def run(
        self,
        shard: int,
        tests: dict[str, list[str]],
        queue: str,
        threads: int,
        args: list[str],
        slots: int = 1,
        unset_env: Sequence[str] = (),
        sample: bool = False,
    ) -> Ran:
        """Run a single-process shard: some tests, by node id, of some of
        run_test.py's test files, with so many threads, a failure retried in a new
        process, and without the tests on CI's slow and disabled lists. When Modal
        runs `slots` > 1 shards concurrently in one container, sets
        NUM_PARALLEL_PROCS so PyTorch's common_utils caps per-process CUDA memory as
        CI does. As the shard starts, and then every TELL_SECONDS in which progress
        changed, report which slot it has and how far its files are on the queue.
        Sample shards also report elapsed test time during long-running cases."""
        python, env, start = sys.executable, environ(unset_env), time.monotonic()
        env["PYTORCH_TEST_RUN_EVERYTHING_IN_SERIAL"] = "1"
        if slots > 1:
            env["NUM_PARALLEL_PROCS"] = str(slots)
        else:
            env.pop("NUM_PARALLEL_PROCS", None)
        # Modal sets every library's threads to the container's cores, which suits
        # one process: so many of them wait on each other more than they work
        libraries = {name for name in env if name.endswith("_NUM_THREADS")}
        libraries |= {"OMP_NUM_THREADS", "MKL_NUM_THREADS"}  # which torch reads
        env |= dict.fromkeys(libraries, str(threads))
        container = os.environ.get("MODAL_TASK_ID", "")
        told = modal.Queue.from_id(queue)
        last: Said = ({}, {})
        with slot() as mine, tempfile.TemporaryDirectory() as scratch:
            # Without waiting: the shard runs whether or not the queue takes it
            with contextlib.suppress(Exception):
                told.put((shard, container, mine, *last), block=False)
            ids, reports = Path(scratch, "ids"), Path(scratch, "reports")
            slow_mode = env.get("PYTORCH_TEST_WITH_SLOW") == "1"
            timeout = SLOW_TEST_TIMEOUT_SECONDS if slow_mode else TEST_TIMEOUT_SECONDS
            give_up = SLOW_GIVE_UP_SECONDS if slow_mode else GIVE_UP_SECONDS
            # What run_test.py hands each of its test files, which all read the ids.
            # Disable PruneSkipsPlugin so skipped tests still write a torchci run line
            # instead of disappearing and counting as not_run
            tail = [f"--nodeid-file={ids}", "-p", "no:prune_skips_plugin"]
            tail += ["--import-slow-tests", "--import-disabled-tests", *args]

            def build_cmd(
                cur_tests: Mapping[str, list[str]], use_narrow: bool
            ) -> tuple[list[str], list[str]]:
                all_ids = [i for run in cur_tests.values() for i in run]
                ids.write_text(json.dumps(all_ids))
                narrow = narrow_targets(cur_tests) if use_narrow else []
                # test_distributed() runs a file once per backend (including inactive
                # ones where test classes are omitted), so --pytest-single-test fails
                # with "ERROR: not found:" before --nodeid-file can select across backends
                if narrow and self._distributed(cur_tests):
                    narrow = []
                base = [python, "test/run_test.py", "--keep-going", "--pipe-logs"]
                base += [f"--save-torchci-reports={reports}", "-i", *cur_tests, "--"]
                scoped = [arg for t in narrow for arg in ("--pytest-single-test", t)]
                return [*base, *scoped, *tail], narrow

            with open(Path(scratch, "output"), "w+b") as printed, gauged() as on_gpus:
                if self.disabled is not None and not self.fetched:
                    self.fetched = self.disabled.result()
                if not self.fetched:
                    with _FETCH_LOCK:
                        if not self.fetched:
                            self.fetched = fetch_disabled(printed, env)
                names = {
                    identity(nodeid): file
                    for file, nodeids in tests.items()
                    for nodeid in nodeids
                }
                watch = Watch(reports, Path(printed.name), names)
                if sample:
                    watch.sample = Sample(
                        Counter(identity(nid) for ids in tests.values() for nid in ids)
                    )
                began = time.monotonic()
                memory, busy = 0, 0.0
                code: int | None = None
                remaining: dict[str, list[str]] = {
                    file: list(nodeids) for file, nodeids in tests.items()
                }
                timed_out_tests: set[Test] = set()
                hung_files: set[str] = set()
                use_narrow = True
                had_test_timeout = False
                resumed = False
                check_every = min(TELL_SECONDS, max(0.05, timeout / 4))
                while remaining:
                    if time.monotonic() - start >= give_up:
                        code = None
                        break
                    cmd, narrow = build_cmd(remaining, use_narrow)
                    printed.flush()
                    offset = printed.seek(0, os.SEEK_END)
                    # Of the output, the watch reads what this process prints, which
                    # has no file running yet
                    watch.read[watch.output] = offset
                    watch.running.clear()
                    # A session of its own; kill_tree also reaps children that start
                    # nested sessions
                    process = subprocess.Popen(
                        cmd,
                        cwd=ROOT,
                        env=env,
                        stdout=printed,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    last_progress = last_tell = last_check = time.monotonic()
                    last_token: Any = (len(watch.ended), None, [])
                    code, gave_up, stalled, active = None, False, False, None
                    try:
                        while True:
                            now = time.monotonic()
                            if now - start >= give_up:
                                gave_up = True
                                busy += _end(process, printed, hard_root=False)
                                break
                            pid, status, rusage = os.wait4(process.pid, os.WNOHANG)
                            if pid:
                                code = os.waitstatus_to_exitcode(status)
                                process.returncode = code
                                busy += rusage.ru_utime + rusage.ru_stime
                                break
                            due = (
                                now - last_check >= check_every
                                or now - last_progress >= timeout
                            )
                            if due:
                                last_check = now
                                seen, active = watch.look(), watch.active
                                token = len(watch.ended), active, sorted(watch.running)
                                if token != last_token:
                                    last_token, last_progress = token, now
                                if now - last_tell >= TELL_SECONDS:
                                    last_tell = now
                                    memory = max(memory, in_use())
                                    with contextlib.suppress(Exception):  # as above
                                        if watch.sample and (active or seen[0]):
                                            seconds = watch.sample.seconds(active)
                                            word = (
                                                shard,
                                                container,
                                                mine,
                                                *seen,
                                                seconds,
                                            )
                                            told.put(word, block=False)
                                            last = seen
                                        elif seen != last:
                                            told.put(
                                                (shard, container, mine, *seen),
                                                block=False,
                                            )
                                            last = seen
                                if now - last_progress >= timeout:
                                    stalled = True
                                    busy += _end(process, printed, hard_root=True)
                                    break
                            time.sleep(min(0.05, check_every / 2))
                    finally:
                        if process.returncode is None:
                            kill_tree(process, hard_root=True)
                    if gave_up:
                        if watch.sample:
                            watch.look()
                        break
                    watch.look()
                    if stalled:
                        limit = _format_timeout(timeout)
                        finished_in_time = False
                        if active is None:
                            had_test_timeout = True
                            stuck = next(
                                (f for f in watch.running if f in remaining),
                                next(iter(remaining)),
                            )
                            hung_files.add(stuck)
                            ran_any = any(
                                watch.where.get(t) == stuck for t in watch.ended
                            )
                            phase = "outside a test" if ran_any else "during startup"
                            _note(printed, f"timed out {phase} after {limit}: {stuck}")
                        else:
                            inflight_path, flight, hung_test = active
                            expected = flight.get("report_size")
                            if expected is not None:
                                with contextlib.suppress(OSError):
                                    size = Path(flight["path"]).stat().st_size
                                    finished_in_time = size != expected
                            if finished_in_time:
                                inflight_path.unlink(missing_ok=True)
                            else:
                                had_test_timeout = True
                                _append_timeout_run(inflight_path, flight, limit)
                                watch.look()
                                timed_out_tests.add(hung_test)
                                hung = "::".join(hung_test)
                                _note(printed, f"timed out after {limit}: {hung}")
                        distributed = self._distributed(remaining)
                        ended = watch.ended | timed_out_tests
                        next_remaining: dict[str, list[str]] = {}
                        for file, nids in remaining.items():
                            if file in hung_files:
                                continue
                            skip = timed_out_tests if file in distributed else ended
                            left = [nid for nid in nids if identity(nid) not in skip]
                            if left:
                                next_remaining[file] = left
                        if not finished_in_time and next_remaining == remaining:
                            stuck = next(
                                (f for f in watch.running if f in next_remaining),
                                next(iter(next_remaining)),
                            )
                            next_remaining.pop(stuck, None)
                        remaining = next_remaining
                        resumed = True
                        code = 0  # 124 in the end, if a test timed out
                        continue
                    # Retry resolution failures only before pytest starts any test.
                    focused = DEVICE_TARGET in env
                    if (
                        (focused or len(narrow) > 1)
                        and code
                        and not any(reports.glob("*.jsonl"))
                    ):
                        printed.flush()
                        printed.seek(offset)
                        if b"ERROR: not found:" in printed.read():
                            if focused:
                                # Keep both exact selectors on the second attempt.
                                del env[DEVICE_TARGET]
                                _note(printed, "retrying full device generation")
                            else:
                                # A missing sibling stops pytest before valid targets
                                # run. Let --nodeid-file select the remaining ones.
                                use_narrow = False
                                retry = "retrying without --pytest-single-test"
                                _note(printed, f"{retry} so valid targets still run")
                            continue
                    break
                if had_test_timeout and code == 0:
                    code = 124
                took = max(time.monotonic() - began, 1e-6)
                printed.seek(0)
                said = gzip.compress(printed.read())
            found = sorted(reports.glob("*.jsonl"))
            result: Ran = {
                "shard": shard,
                "code": code,
                "reports": {path.name: path.read_text() for path in found},
                "output": said,
                "seconds": time.monotonic() - start,
                "container": container,
                "cores": busy / took,
                "memory": memory,
                "gpu_memory": max(on_gpus, default=0),
            }
            if watch.sample:
                result["sample_seconds"] = watch.sample.seconds()
            # Resuming a distributed file can run a backend again. Torchci
            # doesn't identify backends, so its reports can't be summed then.
            with contextlib.suppress(Exception):  # optional, even if allows() fails
                if not resumed and (files := self._distributed(watch.repeated)):
                    handlers = self._allows()["distributed"]
                    result["backend_counts"] = {
                        f"test/{file}.py": len(handlers[file]) for file in files
                    }
            return result


# Separate Modal classes sharing Worker's implementation so test.py can run
# concurrent workers and isolated solo workers on one App without colliding on
# class name
class PoolWorker(Worker):
    pass


class SoloWorker(Worker):
    pass
