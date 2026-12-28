"""The class ptcloud test runs on Modal. Each container boots from the build image,
brings its /pytorch to your working tree once, and then serves calls. It is imported
in the containers, so it uses only the standard library and modal."""

import contextlib
import enum
import functools
import gzip
import json
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zlib
from collections import Counter, deque
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

import modal


ROOT = "/pytorch"
# Names the run's directory, which a container has at your machine's path. In it, where
# test.py mounts them: your changes since the build image's commit
RUN_DIR = "PTCLOUD_RUN_DIR"
CHANGES = "changes.tar"
DELETED = "deleted"  # paths, NUL-separated
TAIL = 2000  # characters of a failed collect's output to return
# ptcloud's plugin for pytest, serial.py, as test.py mounts it and as pytest loads it:
# alone in a directory that test processes import from, where it shadows nothing
PLUGIN = "ptcloud_plugin"
PLUGIN_DIR = "plugin"
# Consumed by common_device_type in the selected test process: the one test of a
# run, which that process is then handed as pytest's target. See test.run_tests
DEVICE_TARGET = "_PYTORCH_TEST_DEVICE_TARGET"
# The files that a call lists the tests of, all at once: the fastest tried, in a
# container that may use 16 CPUs more than its cores
CALL_FILES = 16
# When a container gives up: on listing a file, on one hung test, on a whole shard
# (SLOW_: under PYTORCH_TEST_WITH_SLOW=1). Modal ends any call at CALL_SECONDS
COLLECT_SECONDS = 5 * 60
TEST_TIMEOUT_SECONDS = 10 * 60
SLOW_TEST_TIMEOUT_SECONDS = 25 * 60
GIVE_UP_SECONDS = 30 * 60
SLOW_GIVE_UP_SECONDS = 45 * 60
CALL_SECONDS = SLOW_GIVE_UP_SECONDS + 5 * 60
TELL_SECONDS = 2  # between two words of how far a shard is, for test.py's progress
# A machine is slow if pace() took SLOW times as long as usual in most of a container's
# last PACES looks, one every PACE_SECONDS
PACE_SECONDS = 10
PACES = 12
USUAL_PACE = 0.1  # CPU seconds, on most machines: 0.07 to 0.2 on all that were tried
SLOW = 4
KILL_SECONDS = 10  # what a launch's processes get to end: one stuck in a driver can't
# What run_test.py prints as it starts a test file, as it ends one, and of one that failed
PROCESS = re.compile(r"(Running|Finished) (.+?) \d+/\d+ \.\.\. \[")
FAILED = re.compile(r"(.+?) \d+/\d+ failed!(.*)")
# CI's list of slow tests, as a test file is told to read it. With the file it has by
# default: bare, the flag takes the word after it, your first argument, for its file
SLOW_LIST = "--import-slow-tests=slow_tests.json"
# How run_test.py runs test files: which it runs alone, runs here at all, runs each test
# of by --subprocess, or runs with any other handler, which ptcloud can't
ALLOWS = "import json, run_test as rules; "
ALLOWS += "alone = [name for name in rules.TESTS if rules.must_serial(name)]; "
ALLOWS += "runs = rules.get_selected_tests(rules.parse_args()); "
ALLOWS += (
    "subproc = [name for name, fn in rules.CUSTOM_HANDLERS.items() "
    "if fn is rules.run_test_with_subprocess "
    "or 'run_test_with_class_supervisors' "
    "in getattr(getattr(fn, '__code__', None), 'co_names', ())]; "
    "unknown = {name: getattr(fn, '__name__', str(fn)) "
    "for name, fn in rules.CUSTOM_HANDLERS.items() "
    "if name not in subproc}; "
)
ALLOWS += (
    "print(json.dumps({"
    "'alone': alone, "
    "'runs': runs, "
    "'subproc': subproc, "
    "'unknown': unknown"
    "}))"
)


# The variable that marks the processes of a launch: see _started
MARK = "PTCLOUD_LAUNCH"
# What prints the MiB in use on each GPU, every so many milliseconds
GPU_MEMORY = "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"
GPU_MEMORY += " --loop-ms={}"


Env = tuple[tuple[str, str], ...]  # variables and their values, by name


class Origin(enum.Enum):
    """How the paths ask for a test file."""

    DIRECTORY = "directory"  # a directory path covered the file
    FILE = "file"  # a path named the file
    NODE = "node"  # node ids in it were named


@dataclass(frozen=True)
class Selection:
    """Tests of one file that run under one set of ptcloud's defaults."""

    id: int  # its place in the run's list
    name: str
    origin: Origin  # whose defaults apply
    targets: tuple[str, ...]  # the node ids named, each once; () is the whole file
    env: Env  # ptcloud's defaults for the origin
    whole: int | None = None  # the id of the file's whole-file selection, if any

    @property
    def file(self) -> str:  # test/nn/test_init.py
        return f"test/{self.name}.py"


@dataclass
class Collected:
    """What a container made of a selection: its tests, or why it has none."""

    selection: Selection
    # "ok"; "failed"; "excluded" if run_test.py doesn't run the file there as ptcloud
    # reads it; "lost" if Modal lost its call; "direct" if its tests run as named
    status: str
    reason: str = ""  # why, in a line, if that needs a word
    # As pytest names them: test/test_nn.py::TestNN::test_linear
    ids: list[str] = field(default_factory=list)
    # The file's tests marked @serialTest, whatever leaves them out
    serial: set[str] = field(default_factory=set)
    missing: list[str] = field(default_factory=list)  # names asked for that no test has
    # The names asked for, where the listing could not say whether they exist
    unchecked: list[str] = field(default_factory=list)
    error: str = ""  # the end of the output, if it failed
    seconds: float = 0.0  # how long it took
    container: str = ""  # Modal's id for the one that did it
    # Whether run_test.py runs the file alone, and each of its tests via --subprocess
    alone: bool = False
    subproc: bool = False

    def pool(self, nodeid: str) -> str:
        """Where a test runs: beside others, or alone if it has to, or may have to."""
        solo = self.status == "direct" or self.alone or nodeid in self.serial
        return "solo" if solo else "pool"


class Run(TypedDict):
    """One try of a test in a process."""

    nodeid: str
    backend: str  # its process's
    at: float  # when it started
    outcome: str  # as torchci names them, and "" while it runs
    said: str  # its failure, if it failed
    ms: int  # how long it took


class Process(TypedDict, total=False):
    """What ptcloud's plugin noted of a pytest process: see serial._Notes. One that ended
    early has left less."""

    file: str | None  # the test file it launched, as node ids name it: test/test_nn.py
    backend: str  # the distributed one, for a file that run_test.py runs on each, or ""
    report: str | None  # the path of torchci's report of it
    missing: list[str] | None  # the names it was to run that no test has, if it can say
    repeats: bool  # whether it was to run a test more than once
    tests: list[str]  # those that it was to run, if it is of a distributed backend
    status: int  # pytest's exit status
    runs: list[Run]  # in the order they started


@dataclass
class Launch:
    """How one of a shard's launches of run_test.py ended."""

    # "exited"; "stalled": nothing moved for a test's limit; "gave_up": the shard was
    # out of time; "missed": pytest found no test for its target, see run
    end: str
    code: int | None = None  # its exit code, if it exited: negative for a signal
    # Each file that it said failed, with what followed
    failed: dict[str, str] = field(default_factory=dict)
    file: str | None = None  # stalled, or gave_up: the file that it had running
    test: str | None = None  # stalled: the test that hung, if one was running


class Ran(TypedDict):
    shard: int  # the number test.py gave it
    launches: list[Launch]
    limit: int  # the seconds a shard gets
    test_limit: int  # the seconds a launch gets without anything moving
    processes: list[Process]  # every pytest process, in the order they started
    output: bytes  # what run_test.py printed, gzipped
    seconds: float  # how long the shard took
    container: str  # Modal's id for the container that ran it
    cores: float  # how many its processes kept busy, on average
    memory: int  # the most MiB in use in the container while it ran
    gpu_memory: int  # the most MiB in use on a GPU


Kept = dict[str, list[str]]  # the node ids that test processes are to keep, by file
# How far a shard is: how many tests of each of its files have ended, the file that runs,
# and the test that runs there, if one does
Said = tuple[dict[str, int], str | None, str | None]


@dataclass
class Watch:
    """How far a shard is, from what its test processes note and run_test.py prints."""

    notes: Path  # a file for each process: see serial._Notes
    output: Path
    where: dict[str, str]  # the test file of each of the shard's tests
    read: dict[Path, int] = field(default_factory=dict)  # bytes of each, so far
    processes: dict[Path, Process] = field(default_factory=dict)
    ended: set[str] = field(default_factory=set)
    # Of the launch that runs: its processes' files, the file it is at, those that it
    # said failed, and how often it started one: once on each distributed backend
    fresh: list[Path] = field(default_factory=list)
    file: str | None = None
    failed: dict[str, str] = field(default_factory=dict)
    turns: int = 0
    said: Said = ({}, None, None)  # as of the last look
    looked: float = 0.0  # when that was
    moved: float = 0.0  # when something had last changed
    news: Any = None  # what is compared for that

    def begin(self, offset: int) -> None:
        """A launch starts, which prints from offset on."""
        self.read[self.output] = offset
        self.fresh, self.file, self.failed, self.turns = [], None, {}, 0
        self.looked = self.moved = time.monotonic()

    def lines(self, path: Path) -> list[bytes]:
        """The lines a file has gained since the last look."""
        with open(path, "rb") as file:
            file.seek(self.read.get(path, 0))
            *lines, rest = file.read().split(b"\n")  # the last: being written
            self.read[path] = file.tell() - len(rest)
        return lines

    def look(self) -> Said:
        for path in sorted(self.notes.iterdir()):
            if path not in self.processes:
                self.processes[path] = {"runs": []}
                self.fresh.append(path)
            process = self.processes[path]
            for line in self.lines(path):
                note = json.loads(line)
                if "start" in note:
                    run: Run = {
                        "nodeid": note["start"],
                        "backend": process.get("backend", ""),
                        "at": note["at"],
                        "outcome": "",
                        "said": "",
                        "ms": 0,
                    }
                    process["runs"].append(run)
                elif "end" in note:
                    run = next(
                        r
                        for r in reversed(process["runs"])
                        if r["nodeid"] == note["end"]
                    )
                    run["outcome"], run["said"], run["ms"] = (
                        note["outcome"],
                        note["said"],
                        note["ms"],
                    )
                    self.ended.add(note["end"])
                else:
                    process.update(note)
        files = self.where.values()  # a test may print what its own run_test.py says
        for line in self.lines(self.output):
            text = line.decode(errors="replace")
            if (said := PROCESS.match(text)) and said[2] in files:
                self.file = said[2] if said[1] == "Running" else None
            elif (said := FAILED.match(text)) and said[1] in files:
                self.failed[said[1]] = said[2]
                self.file = None
            elif text.startswith("Executing [") and f"'{self.file}.py'" in text:
                self.turns += 1
        done = Counter(self.where[test] for test in self.ended & self.where.keys())
        on = self.running() if self.file else None
        self.said = dict(done), self.file, on and on["nodeid"]
        return self.said

    def running(self) -> Run | None:
        """The test that the launch's last process runs, or None between tests."""
        runs = self.processes[self.fresh[-1]]["runs"] if self.fresh else []
        return runs[-1] if runs and not runs[-1]["outcome"] else None


def crashed(process: Process) -> None:
    """End the run of a test whose process ended before the test did, with what
    run_test.py added to torchci's report of that process: how it ended."""
    run = process["runs"][-1] if process["runs"] else None
    if run and not run["outcome"]:
        run["outcome"], run["said"] = "crashed", "its process ended while it ran"
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            added = json.loads(
                Path(process["report"] or "").read_text().splitlines()[-1]
            )
            if added["outcome"] in ("crashed", "timed_out"):
                run["outcome"], run["said"] = added["outcome"], added["outcome_summary"]
                run["ms"] = added["ended_at"] - added["started_at"]


def _format_timeout(seconds: int) -> str:
    whole = seconds >= 60 and seconds % 60 == 0
    return f"{seconds // 60}min" if whole else f"{seconds}s"


def environ(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment of what a container runs in /pytorch: the container's, with
    the variables in env, ptcloud's defaults for the tests it runs, and with ptcloud's
    plugin for pytest to import."""
    # Modal's PYTHONPATH holds its own packages and the tools/ it mounts to import
    # this module, which would shadow /pytorch/tools; the image sets none
    kept = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    return {**kept, "PYTHONPATH": f"{os.environ[RUN_DIR]}/{PLUGIN_DIR}", **(env or {})}


def workdir(kind: str) -> tempfile.TemporaryDirectory[str]:
    """For the block, the directory of a listing or of a shard, in the run's own."""
    return tempfile.TemporaryDirectory(prefix=f"{kind}-", dir=os.environ[RUN_DIR])


def listing(chosen: Selection, pytest_args: list[str], scratch: Path) -> list[str]:
    """What python gets, in /pytorch/test, to list the tests of a selection: ptcloud's
    plugin reads the node ids from scratch/names and writes scratch/found."""
    # As run_test.py launches it, so that the file's __main__ guard decides here too,
    # and with CI's slow list: without it, a test on it would be listed but not run
    launch = [f"{chosen.name}.py", "--use-pytest", "--collect-only", SLOW_LIST]
    (scratch / "names").write_text(json.dumps(chosen.targets))
    plugin = ["-p", PLUGIN, f"--ptcloud-names={scratch}/names"]
    plugin.append(f"--ptcloud-list={scratch}/found")
    # The verbosity last: a -v among yours would make pytest print a tree of the tests
    return [*launch, *pytest_args, *plugin, "--verbosity=-1"]


def judge(code: int | None, scratch: Path) -> tuple[str, dict[str, Any]]:
    """Why a process that listed a file failed, if it did, and what ptcloud's plugin wrote
    of it: nothing, for a file that starts no pytest, which has no tests."""
    wrote = scratch / "found"
    if code is None:
        return f"still collecting after {COLLECT_SECONDS} s", {}
    if code:
        return f"python exited with {code}", {}
    if not wrote.exists():
        return "", {}
    if found := json.loads(wrote.read_text() or "{}"):
        return "", found
    return "pytest started, and ended before it had listed the tests", {}


@functools.cache  # only a listing asks: it takes an import of torch
def allows() -> dict[str, Any]:
    """How run_test.py runs test files in this container: see ALLOWS."""
    output = {"capture_output": True, "text": True}
    command = [sys.executable, "-c", ALLOWS]
    done = subprocess.run(command, cwd=f"{ROOT}/test", env=environ(), **output)
    if done.returncode != 0:
        raise RuntimeError(f"can't read the container:\n{done.stderr[-TAIL:]}")
    return json.loads(done.stdout.splitlines()[-1])


def _started(known: set[int], mark: str) -> set[int]:
    """The processes of a launch that are alive: those known, those with its mark in their
    environment, and those that are children or in the session of one of these. All of
    them, and their sessions, are known from then on: what began one may be gone."""
    ties, entry = {}, f"{MARK}={mark}".encode()
    for path in Path("/proc").glob("[0-9]*"):
        with contextlib.suppress(OSError):  # it has ended
            # After its name, which the kernel may have cut in the middle of a character
            stat = (path / "stat").read_bytes().rpartition(b")")[2].split()
            if stat[0] == b"Z":  # dead, and nothing has asked how it ended
                continue
            ties[int(path.name)] = int(stat[1]), int(stat[3])  # parent, session
            if entry in (path / "environ").read_bytes().split(b"\0"):
                known.add(int(path.name))
    size = 0
    while len(known) > size:
        size = len(known)
        for pid, (parent, own) in ties.items():
            if known & {pid, parent, own}:
                known |= {pid, own}
    return known & ties.keys()


def _end(process: subprocess.Popen[bytes], mark: str) -> tuple[float, list[str]]:
    """Kill a launch's run_test.py, or a listing's python if it is still there, with every
    process it started. Return its CPU seconds and the files that hold what they had
    buffered for --pipe-logs."""
    logs, known = set(), {process.pid}
    for pid in _started(known, mark):
        with contextlib.suppress(OSError):  # it has ended
            for file in Path(f"/proc/{pid}/fd").iterdir():
                with contextlib.suppress(OSError):  # it has closed this one
                    logs.add(os.readlink(file))
    # run_test.py first: it would take a killed child for one that crashed. Not with
    # process.kill, which would reap it here if it has just ended
    os.kill(process.pid, signal.SIGKILL)
    _, status, usage = os.wait4(process.pid, 0)
    process.returncode = os.waitstatus_to_exitcode(status)
    until = time.monotonic() + KILL_SECONDS
    # Until they are killed they go on, and may start others
    while time.monotonic() < until and (left := _started(known, mark)):
        for pid in left:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        time.sleep(0.05)
    buffered = sorted(log for log in logs if log.endswith("_toprint.log"))
    return usage.ru_utime + usage.ru_stime, buffered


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


class Shard:
    """The tests that a call runs, in as many launches of run_test.py as it takes."""

    def __init__(
        self,
        scratch: Path,
        tests: Kept,
        env: dict[str, str],
        args: list[str],
        say: Callable[[Said], None],
        start: float,
    ) -> None:
        self.tests, self.env, self.args = tests, env, args
        self.say, self.start = say, start
        self.ids, self.notes = scratch / "ids", scratch / "notes"
        self.reports, self.output = scratch / "reports", scratch / "output"
        self.notes.mkdir()
        self.output.touch()
        slow = env.get("PYTORCH_TEST_WITH_SLOW") == "1"
        self.timeout = SLOW_TEST_TIMEOUT_SECONDS if slow else TEST_TIMEOUT_SECONDS
        self.give_up = SLOW_GIVE_UP_SECONDS if slow else GIVE_UP_SECONDS
        where = {nodeid: file for file, ids in tests.items() for nodeid in ids}
        self.watch = Watch(self.notes, self.output, where)
        self.launches: list[Launch] = []
        self.busy = 0.0  # CPU seconds
        self.memory = 0  # the most MiB in use in the container

    def run(self) -> None:
        left = self.tests
        while left:
            if time.monotonic() - self.start >= self.give_up:
                self.launches.append(Launch("gave_up"))
                break
            how = self.launch(left)
            self.launches.append(how)
            fresh = [self.watch.processes[path] for path in self.watch.fresh]
            usage = [process.get("status") == 4 for process in fresh]
            # run_test.py says that the file failed, and nothing more, such as a signal
            plain = how.code == 1 and [*how.failed.values()] == [""]
            if how.end == "stalled":
                left = self.rest(left, how)
            elif plain and DEVICE_TARGET in self.env and all(usage):
                # pytest found no test for its target, or the file needs the tests that
                # it did not make: once more, with every device's tests
                del self.env[DEVICE_TARGET]
                how.end = "missed"
                self.note("retrying full device generation")
            else:
                break

    def rest(self, left: Kept, how: Launch) -> Kept:
        """What a launch that hung leaves to run: the tests without a run, but those of
        a file that hung by itself."""
        processes = self.watch.processes.values()
        ran = {run["nodeid"] for process in processes for run in process["runs"]}
        rest = {
            file: [nodeid for nodeid in ids if nodeid not in ran]
            for file, ids in left.items()
        }
        if not how.test:
            rest.pop(how.file or next(iter(left)), None)
        return {file: ids for file, ids in rest.items() if ids}

    def command(self, left: Kept) -> list[str]:
        """run_test.py on these tests. ptcloud's own options go after yours, which then
        can't take their place."""
        self.ids.write_text(json.dumps([nid for ids in left.values() for nid in ids]))
        command = [sys.executable, "test/run_test.py", "--keep-going", "--pipe-logs"]
        command += [f"--save-torchci-reports={self.reports}", "-i", *left, "--"]
        # The run's one test is pytest's target: see DEVICE_TARGET
        if target := self.env.get(DEVICE_TARGET):
            command += ["--pytest-single-test", target]
        # PruneSkipsPlugin would leave skipped tests out: they would count as not run
        command += ["-p", "no:prune_skips_plugin", SLOW_LIST, *self.args]
        plugin = ["-p", PLUGIN, f"--ptcloud-names={self.ids}"]
        return [*command, *plugin, f"--ptcloud-notes={self.notes}"]

    def launch(self, left: Kept) -> Launch:
        """One launch, until it exits, nothing moves for a test's limit, or the shard is
        out of time."""
        self.watch.begin(self.output.stat().st_size)
        mark = uuid.uuid4().hex
        with open(self.output, "ab") as printed:
            process = subprocess.Popen(
                self.command(left),
                cwd=ROOT,
                env={**self.env, MARK: mark},
                stdout=printed,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        end, code, hung, file, logs = "exited", None, None, None, []
        try:
            while end == "exited" and process.returncode is None:
                time.sleep(0.05)
                pid, status, usage = os.wait4(process.pid, os.WNOHANG)
                if pid:
                    process.returncode = code = os.waitstatus_to_exitcode(status)
                    self.busy += usage.ru_utime + usage.ru_stime
                else:
                    end = self.look()
            if end != "exited":  # a test whose process is gone does not run any more
                for path in self.watch.fresh:
                    if not Path("/proc", path.name.rpartition("-")[2]).exists():
                        crashed(self.watch.processes[path])
                # Until it is killed it may end after all, and another begin
                hung = self.watch.running() if end == "stalled" else None
                file = self.watch.file
        finally:
            if process.returncode is None:
                spent, logs = _end(process, mark)
                self.busy += spent
        # As they left it, before their logs, which can read like run_test.py's lines
        watch, said = self.watch, self.watch.look()
        for log in map(Path, logs):
            with contextlib.suppress(OSError):  # run_test.py had just moved it
                text = log.read_text(errors="replace")
                self.note(f"buffered log ({log.name}):\n{text}")
                log.unlink()
        limit, run = _format_timeout(self.timeout), watch.running()
        if hung and run is hung:
            hung["outcome"], hung["said"] = "timed_out", f"timed out after {limit}"
            hung["ms"] = round(1000 * (time.time() - hung["at"]))
            self.note(f"timed out after {limit}: {hung['nodeid']}")
        elif end != "exited" and run:
            watch.processes[watch.fresh[-1]]["runs"].pop()  # it did not run
        if end == "stalled" and not hung:
            self.note(f"timed out outside a test after {limit}: {file}")
        self.say(said)
        fresh = [watch.processes[path] for path in watch.fresh]
        for one in fresh:
            crashed(one)
        on = {one["backend"] for one in fresh if one.get("backend")}
        if on and watch.turns > len(on):
            # On another backend it ended before pytest could leave a note
            name = next(iter(left))
            gone: Process = {"file": f"test/{name}.py", "backend": "other", "runs": []}
            watch.processes[self.notes / "other"] = gone
        return Launch(end, code, watch.failed, file, hung and hung["nodeid"])

    def look(self) -> str:
        """See how far the launch is, every TELL_SECONDS at most, and whether it is to go
        on ("exited") or to be ended."""
        watch, now = self.watch, time.monotonic()
        late = now - watch.moved >= self.timeout
        if late or now - watch.looked >= min(TELL_SECONDS, self.timeout / 4):
            before, said = watch.said, watch.look()
            self.memory = max(self.memory, in_use())
            if said != before:
                self.say(said)
            # A test that ends once more moves nothing: run_test.py can start a file
            # over and over
            run = watch.running()
            news = len(watch.ended), run and (run["nodeid"], run["at"]), watch.file
            if news != watch.news:
                watch.news, watch.moved = news, now
            watch.looked = now
        if now - self.start >= self.give_up:
            return "gave_up"
        return "stalled" if now - watch.moved >= self.timeout else "exited"

    def note(self, text: str) -> None:
        """Add a line of ptcloud's own to the shard's output."""
        with open(self.output, "ab") as printed:
            printed.write(f"\n[ptcloud] {text}\n".encode())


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


# Held for good by the one thread of this container that watches the machine's pace
_PACED = threading.Lock()


def pace() -> float:
    """The CPU seconds of a fixed calculation. They grow if the machine gives this container
    too little. If only the container's own processes keep its CPUs busy, they hardly do,
    unlike the time on a clock."""
    data, start = random.Random(0).randbytes(1 << 18), time.thread_time()
    for _ in range(16):
        zlib.compress(data)
    return time.thread_time() - start


def watch_pace(told: modal.Queue, container: str) -> None:
    """For as long as the container lives, say when its machine is slow: 0 in place of a
    shard's number, the container, and how many times slower than usual it is."""
    last: deque[float] = deque(maxlen=PACES)
    while True:
        start = time.monotonic()
        last.append(pace() / USUAL_PACE)
        if len(last) == PACES and (times := statistics.median_low(last)) >= SLOW:
            with contextlib.suppress(Exception):  # it says so again
                told.put((0, container, times), block=False)
        time.sleep(max(start + PACE_SECONDS - time.monotonic(), 0))


class Worker:
    @modal.enter()
    def sync(self) -> None:
        """Once per container, what run.sync_files does to a runner: rm for the files
        deleted, then a tar of those changed."""
        directory = Path(os.environ[RUN_DIR])
        for path in filter(None, (directory / DELETED).read_text().split("\0")):
            Path(ROOT, path).unlink(missing_ok=True)
        if (directory / CHANGES).stat().st_size:  # empty when no file changed
            subprocess.run(["tar", "-xf", directory / CHANGES], cwd=ROOT, check=True)

    @modal.method()
    def collect(
        self, selections: list[Selection], pytest_args: list[str], queue: str
    ) -> list[Collected]:
        """The selections' listings. As one is there, say its id on the queue, for test.py's
        progress."""
        told, answers = modal.Queue.from_id(queue), []
        for answer in self.files(selections, pytest_args):
            answers.append(answer)
            # Without waiting: the files are listed whether or not the queue takes it
            with contextlib.suppress(Exception):
                told.put(answer.selection.id, block=False)
        return answers

    def files(
        self, selections: list[Selection], pytest_args: list[str]
    ) -> Iterator[Collected]:
        """The listings, as they come, each file listed by a process of its own."""
        rules, listed = allows(), []
        for chosen in selections:
            if chosen.name not in rules["runs"]:
                unrun = "run_test.py doesn't run it in this container"
                yield self.answer(chosen, "excluded", unrun)
            elif chosen.name in rules["unknown"]:
                runner = rules["unknown"][chosen.name]
                how = f"run_test.py runs it with {runner}, which ptcloud can't"
                yield self.answer(chosen, "excluded", how)
            else:
                listed.append(chosen)
        with ThreadPoolExecutor(CALL_FILES) as pool:
            yield from pool.map(
                lambda each: self.collect_file(each, pytest_args), listed
            )

    def collect_file(self, chosen: Selection, pytest_args: list[str]) -> Collected:
        """The tests run_test.py would run here of a selection, listed by a process of
        its own, under the selection's variables."""
        start = time.monotonic()
        with workdir("list") as scratch:
            place, env = Path(scratch), environ(dict(chosen.env))
            env[MARK] = mark = uuid.uuid4().hex
            where = {"cwd": f"{ROOT}/test", "env": env, "start_new_session": True}
            command = [sys.executable, "-bb", *listing(chosen, pytest_args, place)]
            # What the file starts may go on when it is done, and would keep a pipe open
            with open(place / "printed", "wb") as out:
                process = subprocess.Popen(command, stdout=out, stderr=out, **where)
            # Its end is for _end to take note of: until then its pid stays its own
            ask = os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT
            until = start + COLLECT_SECONDS
            while not (ended := os.waitid(*ask)) and time.monotonic() < until:
                time.sleep(0.05)
            _end(process, mark)
            failed, found = judge(process.returncode if ended else None, place)
            printed = (place / "printed").read_bytes() if failed else b""
        said = printed.decode(errors="replace")[-TAIL:]
        took = time.monotonic() - start
        return self.answer(
            chosen, "failed" if failed else "ok", failed, found, said, took
        )

    def answer(
        self,
        chosen: Selection,
        status: str,
        reason: str,
        found: Mapping[str, Any] | None = None,
        error: str = "",
        seconds: float = 0.0,
    ) -> Collected:
        """A selection's listing. Its names are unchecked if its process could not say
        which exist."""
        found, rules = found or {}, allows()
        if (as_named := found.get("file", chosen.file)) != chosen.file:
            reason = f"with your arguments pytest lists the tests of {as_named} instead"
            status, found = "failed", {}
        missing = found.get("missing")
        unsure = status != "excluded" and missing is None
        if status == "ok" and unsure:
            reason = "pytest was not handed the file as ptcloud names it"
            reason = reason if found else "it started no pytest"
        return Collected(
            chosen,
            status,
            reason,
            # One selector runs every copy made by a pytest plugin on that shard
            list(dict.fromkeys(found.get("ids", []))),
            set(found.get("serial", [])),
            missing or [],
            list(chosen.targets) if unsure else [],
            error,
            seconds,
            os.environ.get("MODAL_TASK_ID", ""),
            chosen.name in rules["alone"],
            chosen.name in rules["subproc"],
        )

    @modal.method()
    def run(
        self,
        number: int,
        tests: Kept,
        queue: str,
        env: Mapping[str, str],
        threads: int,
        args: list[str],
        slots: int,
    ) -> Ran:
        """Run a shard: some tests of some files, with so many threads. The queue gets its
        slot and progress, every TELL_SECONDS at most."""
        start, env = time.monotonic(), environ(env)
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
        if _PACED.acquire(blocking=False):  # by the first shard here
            how = {"args": (told, container), "daemon": True}
            threading.Thread(target=watch_pace, **how).start()
        with slot() as mine, workdir("shard") as scratch:

            def say(said: Said) -> None:
                # Without waiting: the shard runs whether or not the queue takes it
                with contextlib.suppress(Exception):
                    told.put((number, container, mine, *said), block=False)

            say(({}, None, None))
            shard = Shard(Path(scratch), tests, env, args, say, start)
            with gauged() as on_gpus:
                shard.run()
            took = max(time.monotonic() - start, 1e-6)
            return {
                "shard": number,
                "launches": shard.launches,
                "limit": shard.give_up,
                "test_limit": shard.timeout,
                "processes": list(shard.watch.processes.values()),
                "output": gzip.compress(shard.output.read_bytes()),
                "seconds": took,
                "container": container,
                "cores": shard.busy / took,
                "memory": shard.memory,
                "gpu_memory": max(on_gpus, default=0),
            }


# A class for each pool, so that test.py can run concurrent workers and isolated solo
# ones in one App
class PoolWorker(Worker):
    pass


class SoloWorker(Worker):
    pass
