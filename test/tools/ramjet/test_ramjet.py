# Owner(s): ["module: devx"]

import contextlib
import getpass
import gzip
import importlib.util
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest import mock

from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_SANDCASTLE,
    parametrize,
    run_tests,
    skipIfTorchDynamo,
    skipIfWindows,
    TEST_WITH_CROSSREF,
    TestCase,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from tools.ramjet import collect, common, inputs, lineage, logger, sync, times


HAS_MODAL = importlib.util.find_spec("modal") is not None
if HAS_MODAL:
    import tools.ramjet.__main__ as cli
    from tools.ramjet import build, progress, run, stress, test, timing_store, worker

sys.path.remove(str(REPO_ROOT))

GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "ramjet",
    "GIT_AUTHOR_EMAIL": "ramjet@example.com",
    "GIT_COMMITTER_NAME": "ramjet",
    "GIT_COMMITTER_EMAIL": "ramjet@example.com",
}
RATES = {
    "cpu_hour_cost": Decimal("0.0473"),
    "cpu_hour_cost_sandbox": Decimal("0.1419"),
    "mem_gib_hour_cost": Decimal("0.008"),
    "mem_gib_hour_cost_sandbox": Decimal("0.024"),
    "gpu_hour_cost_l4": Decimal("0.80"),
    "gpu_hour_cost_a10g": Decimal("1.10"),
    "gpu_hour_cost_a100_40gb": Decimal("2.10"),
    "gpu_hour_cost_a100_80gb": Decimal("2.50"),
    "gpu_hour_cost_b200": Decimal("6.25"),
    "gpu_hour_cost_h100": Decimal("3.95"),
    "gpu_hour_cost_rtx6000": Decimal("3.03"),
}
APP = "https://modal.com/id/ap-1"  # @lint-ignore: no app has this address
CMAKE_LISTS = """\
cmake_minimum_required(VERSION 3.18)
project(demo C)
add_library(demo demo.c)
"""
# Stands in for a test file: what collect reads is what its launcher prints, and
# what ramjet's serial plugin writes of the tests marked @serialTest: the second
# test (whose parametrization records its launch arguments and PYTHONPATH), plus
# an uncollected serial test id that Found.serial still records
TEST_FILE = """\
import os
import sys

print("Running 2 items in this shard")
print("test/test_file.py::TestFile::test_first")
launched = [*sys.argv[1:], os.environ.get("PYTHONPATH", "no PYTHONPATH")]
marked = launched.pop(5).removeprefix("--ramjet-serial=")
second = "test/test_file.py::TestFile::test_second"
print(f"{second}[{' '.join(launched)}]")
with open(marked, "w") as file:
    file.write(f"{second}[{' '.join(launched)}]\\n{second}[two]")
"""
# Stands in for a test file: its test's name is how it runs, which is the same in a
# process of its own and in a fork of collect.py's, where common_utils is imported
# before the file runs
HOW = """\
import os
import sys

import torch.testing._internal.common_utils as common_utils

main = sys.modules["__main__"]
how = [__name__, sys.argv[0], sys.argv[1]]
how += [os.path.relpath(path) for path in (__file__, sys.path[0])]
how += [str(vars(main) is globals()), str(common_utils.__main__ is main)]
print("test/test_how.py::" + " ".join(how))
"""
# A test file with tests marked @serialTest, as pytest sees them
MARKED = """\
import pytest


@pytest.mark.serial
def test_alone(): ...


def test_plain(): ...


class TestClass:
    @pytest.mark.serial
    def test_alone(self): ...
"""
# Stands in for a test file that sets the environment before it imports what reads
# it: its test's name is what common_utils read
ENV = """\
import os

os.environ["PYTORCH_TEST_WITH_SLOW"] = "1"
from torch.testing._internal import common_utils

print(f"test/test_env.py::slow tests {common_utils.TEST_WITH_SLOW}")
"""
# Stands in for a test file of two classes: it collects all of its tests, or those
# that --pytest-single-test names, and as pytest it fails on a target it lacks
SCOPED = """\
import sys

tests = ["test/test_scoped.py::TestCls::test_a", "test/test_scoped.py::TestOther::test_b"]
flags = zip(sys.argv, sys.argv[1:])
targets = [f"test/{target}" for flag, target in flags if flag == "--pytest-single-test"]
for target in targets:
    if not any(test.startswith(f"{target}::") for test in tests):
        print(f"collecting ... ERROR: not found: /pytorch/{target}", file=sys.stderr)
        sys.exit(4)
for test in tests:
    if not targets or any(test.startswith(f"{target}::") for target in targets):
        print(test)
"""
# Stands in for run_test.py in a container: its report says how it was launched, with
# how many test processes at once and how many threads each. One that hangs leaves a
# test process behind, which outlives it unless its whole session is ended.
# As torchci does while tests run, it leaves a report with a line for a run that
# ended and one still being written, and the tests in flight: one of this shard and
# one of another. And it says which test files it starts and finishes
RUN_TEST = """\
import json
import os
import subprocess
import sys
import time
from pathlib import Path

options = dict(arg.split("=", 1) for arg in sys.argv[1:] if "=" in arg)
launched = {"argv": sys.argv[1:], "cwd": os.getcwd()}
launched["PYTHONPATH"] = os.environ.get("PYTHONPATH")
sizes = ("_RUN_EVERYTHING_IN_SERIAL", "_NUM_THREADS", "NUM_PARALLEL_PROCS")
launched["sized"] = {k: v for k, v in os.environ.items() if k.endswith(sizes)}
launched["ids"] = Path(options["--nodeid-file"]).read_text()
if "--hang" in sys.argv:
    launched["child"] = subprocess.Popen(["sleep", "600"]).pid
reports = Path(options["--save-torchci-reports"])
reports.mkdir()
(reports / "test_a-1.report.jsonl").write_text(json.dumps(launched))
test = {"file": "test/test_a.py", "suite": "A"}
ended = json.dumps({"type": "run", **test, "case_name": "test_one"})
(reports / "test_a-2.report.jsonl").write_text(ended + "\\n" + ended[:9])
three = {"file": "test/nn/test_b.py", "suite": "B", "case_name": "test_three"}
flights = [("a", reports, {**test, "case_name": "test_two"})]
for key, where, flying in [*flights, ("nn/b", reports.parent / "other", three)]:
    cache = Path(".pytest_cache/v/cache/stepcurrent", key)
    cache.mkdir(parents=True, exist_ok=True)
    flight = {"path": f"{where}/a.jsonl", "test": flying}
    (cache / "report_inflight").write_text(json.dumps(flight))
said = ["Running parallel tests on 1 processes", "Running test_a 1/1"]
said += ["Running nn/test_b 1/1", "Finished nn/test_b 1/1"]
for line in said:
    print(f"{line} ... [2026-11-11 17:04:43][7.5]", file=sys.stderr, flush=True)
print("ran", flush=True)
time.sleep(600 if "--hang" in sys.argv else 0.5)
sys.exit(3)
"""

# Stands in for run_test.py in a container, for the shards that go wrong. It notes how
# it is launched, and runs the tests it is sent as torchci reports them: a test, a file
# or a backend does what its name says, and the STUB_ variables say the rest
SHARD = """\
import json
import os
import subprocess
import sys
import time
from pathlib import Path

options = dict(arg.split("=", 1) for arg in sys.argv[1:] if "=" in arg)
files = sys.argv[sys.argv.index("-i") + 1 : sys.argv.index("--")]
ids = json.loads(Path(options["--nodeid-file"]).read_text())
reports = Path(options["--save-torchci-reports"])
reports.mkdir(exist_ok=True)
with open("launches", "a") as launches:
    launches.write(json.dumps(sys.argv[1:]) + "\\n")
if "_PYTORCH_TEST_DEVICE_TARGET" in os.environ and "STUB_DEVICE_MISS" in os.environ:
    print("ERROR: not found:", os.environ["_PYTORCH_TEST_DEVICE_TARGET"], flush=True)
    sys.exit(1)
if "--pytest-single-test" in sys.argv and "STUB_MISSING" in os.environ:
    print("collecting ... ERROR: not found:", os.environ["STUB_MISSING"], flush=True)
    sys.exit(1)
if "STUB_CRASH" in os.environ:
    sys.exit(1)
stamp = "1/1 ... [2026-11-11 17:04:43][1.0]"
idle = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)"
for file in files:
    print(f"Running {file} {stamp}", file=sys.stderr, flush=True)
    if "startup_hang" in file:  # beside a test in flight that is another shard's
        (reports / "other.jsonl").touch()
        stale = {"path": f"{reports}/other.jsonl", "report_size": 0}
        stale["test"] = {"file": "test/other.py", "suite": "X", "case_name": "test_stale"}
        other = Path(".pytest_cache/v/cache/stepcurrent/other/report_inflight")
        other.parent.mkdir(parents=True)
        other.write_text(json.dumps(stale))
        time.sleep(120)
    for backend in os.environ.get("STUB_BACKENDS", "any").split(","):
        name = f"{file.replace('/', '_')}_{backend}_{os.getpid()}"
        report = reports / f"{name}.report.jsonl"
        report.write_text(json.dumps({"type": "report"}) + "\\n")
        flight = Path(".pytest_cache/v/cache/stepcurrent", name, "report_inflight")
        flight.parent.mkdir(parents=True)
        buffered = open(f"test/test-reports/{name}_toprint.log", "w")  # by --pipe-logs
        for nodeid in ids:
            path, suite, case = nodeid.split("::")
            if path != f"test/{file}.py" or "missing" in case:
                continue
            test = {"file": path, "suite": suite, "case_name": case}
            test |= {"language": "python", "declared_case_name": case}

            def start(rerun):
                now = {"rerun_number": rerun, "started_at": time.time()}
                now |= {"path": str(report), "report_size": report.stat().st_size}
                flight.write_text(json.dumps({"test": test, **now}))

            def end(outcome):
                at = int(time.time() * 1000)
                run = {"type": "run", **test, "rerun_number": 0, "outcome": outcome}
                run |= {"outcome_summary": "", "started_at": at, "ended_at": at + 1}
                with open(report, "a") as lines:
                    lines.write(json.dumps(run) + "\\n")

            start(0)
            if "fail_then" in case:
                end("failed")
                start(1)
            if case.endswith(("hang", f"hang_{backend}")):
                child = subprocess.Popen([sys.executable, "-c", idle])
                Path("child").write_text(str(child.pid))
                buffered.write(f"buffered by {case}\\n")
                buffered.flush()
                time.sleep(float(os.environ.get("STUB_HANG_SECONDS", 120)))
                child.kill()
            flight.write_text("null")
            end("passed")
        buffered.close()
        os.unlink(buffered.name)
    if "exit_hang" in file:
        time.sleep(120)
    print(f"Finished {file} {stamp}", file=sys.stderr, flush=True)
"""
# Stands in for run_test.py where ALLOWS reads how it runs test files
RULES = """\
TESTS = []
def must_serial(name): return False
def parse_args(): return None
def get_selected_tests(options): return []
def run_test_with_subprocess(*args): pass
def run_test_with_class_supervisors(*args): pass
def supervised(*args): return run_test_with_class_supervisors(*args)
def test_distributed(*args): pass
CUSTOM_HANDLERS = {
    "distributed/test_distributed_spawn": test_distributed,
    "test_sub": run_test_with_subprocess,
    "test_sup": supervised,
}
DISTRIBUTED_TESTS_CONFIG = {
    "test": {"WORLD_SIZE": "1"},
    "mpi": {"WORLD_SIZE": "3"},
    "gloo": {"WORLD_SIZE": "2"},
    "nccl": {"WORLD_SIZE": "2"},
}
"""


def run_line(nodeid: str, outcome: str, said: str = "", at: int = 0) -> str:
    """A line of a torchci report: one run of a test, at a time, and what it said."""
    path, bracket, parameters = nodeid.partition("[")  # which may hold a :: too
    file, *classes, case = path.split("::")
    case += bracket + parameters
    test = {"file": file, "suite": classes[-1] if classes else "", "case_name": case}
    told = {"outcome": outcome, "outcome_summary": said, "started_at": at}
    return json.dumps(
        {"type": "run", **test, **told, "ended_at": at + 15, "rerun_number": 0}
    )


def plain(text: str) -> str:
    """What a terminal shows of the text, without the styles it names."""
    return re.sub(r"\033\[[\d;]*m", "", text)


def shows(written: str) -> list[str]:
    """The rows a terminal shows once this is written to it: it follows the newlines
    and the control sequences that move or erase, and takes no notice of the rest."""
    rows, at, column = [""], 0, 0
    for token in re.findall(r"\033\[\??[\d;]*[A-Za-z]|\033\][^\a]*\a|[\s\S]", written):
        if token == "\n":
            at, column = at + 1, 0
            rows += [""] * (at + 1 - len(rows))
        elif token == "\r":
            column = 0
        elif token.startswith("\033[") and token.endswith("A"):
            at -= int(token[2:-1])
        elif token == "\033[K":
            rows[at] = rows[at][:column]
        elif token == "\033[J":
            rows[at:] = [rows[at][:column]]
        elif not token.startswith("\033"):
            rows[at] = rows[at][:column].ljust(column) + token + rows[at][column + 1 :]
            column += 1
    return rows


def told(queue: Any) -> list[Any]:
    """What a container has put on its queue, which stands in for Modal's, since the
    last look."""
    put = queue.from_id.return_value.put
    said = [call.args[0] for call in put.call_args_list]
    put.reset_mock()
    return said


def wait_for(test: unittest.TestCase, logs: Any, message: str) -> None:
    """Wait for another thread to log a message, given as a regular expression."""
    deadline = time.monotonic() + 60
    while not any(re.fullmatch(message, r.getMessage()) for r in logs.records):
        test.assertLess(time.monotonic(), deadline, f"never logged: {message}")
        time.sleep(0.01)


def gone(test: unittest.TestCase, pid: int) -> None:
    """Wait for a process to end: one that is yet to be reaped has."""
    deadline = time.monotonic() + 60
    while True:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0]
        except OSError:  # gone, or no /proc to look in
            return
        if state == "Z":
            return
        test.assertLess(time.monotonic(), deadline, f"process {pid} lives on")
        time.sleep(0.01)


def result(number: int, reports: dict[str, str] | None = None, **more: Any) -> Any:
    """What a container returns of a shard: unless more says otherwise, one that
    exited 0, printed nothing and used little."""
    said = {"reports": reports or {}, "output": gzip.compress(b"")}
    used = {"cores": 1.0, "memory": 1024, "gpu_memory": 0}
    done = {"shard": number, "code": 0, "seconds": 1.0, "container": "ta-1"}
    return {**done, **said, **used, **more}


@contextlib.contextmanager
def exits(test: unittest.TestCase, error: str) -> Iterator[None]:
    """The block logs the error and exits, as ramjet does on every failure."""
    with test.assertLogs("ramjet", "ERROR") as logs, test.assertRaises(SystemExit):
        yield
    test.assertIn(error, "\n".join(logs.output))


def files(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): path.read_text()
        for path in root.rglob("*")
        if path.is_file() and ".git" not in path.parts
    }


class LocalRunner:
    """Stands in for a runner sandbox: its /pytorch is a local directory, and it
    shares your filesystem, so files copied in are already there."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.filesystem = self

    def copy_from_local(self, local_path: str, remote_path: str) -> None:
        pass

    def exec(self, *args: str, workdir: str, text: bool = True) -> Any:
        cwd = self.root / Path(workdir).relative_to("/pytorch")
        pipe = subprocess.PIPE  # like a sandbox's process, its output is there to read
        return subprocess.Popen(args, cwd=cwd, stdout=pipe, stderr=pipe, text=text)


def measurements(seconds: dict[str, float]) -> Any:
    """Supply Modal seconds to planner tests that do not have real test files."""
    values = {times.digest(nid): duration for nid, duration in seconds.items()}
    history = mock.Mock(spec=times.History)
    history.seconds.side_effect = lambda group, key: values.get(key)
    history.previous_seconds.return_value = None
    return test.RunTimes("test", {}, history=history)


class LocalModal:
    """Stands in for Modal under test.run_tests: a container is a directory of this
    machine, where this process collects for real, and each test of a shard passes."""

    def __init__(self, case: Any, runs: list[str], cores: int, built: str) -> None:
        self.case, self.cores, self.built = case, cores, Decimal(built)
        self.container, self.work = case.tmp / "container", case.tmp
        self.collected: list[Any] = []  # what each call that collects was sent
        self.ran: list[Any] = []  # each shard's tests, and what its call was told
        self.commit = sync.snapshot_tree()
        sync.archive(case.base, ["."], case.tmp / "base.tar")
        self.modal = mock.MagicMock()
        app = self.modal.App.return_value
        app.get_dashboard_url.return_value = APP
        layered = self.modal.Image.from_id.return_value.run_commands.return_value
        self.image = layered.add_local_python_source.return_value
        self.image.add_local_file.side_effect = self.add_local_file
        self.queue = self.modal.Queue.ephemeral.return_value.__enter__.return_value
        self.queue.get_many.return_value = []
        workers = app.cls.return_value.return_value.return_value
        workers.collect.starmap, workers.run.starmap = self.collect, self.run
        for method in (workers.collect, workers.run):
            method.get_current_stats.return_value.num_total_runners = 1
        allows = {"alone": [], "runs": runs, "subproc": [], "distributed": {}}
        self.history = times.History()
        fetch = mock.patch.object(
            timing_store, "fetch", return_value=(self.history, times.History())
        )
        self.fetch = fetch.start()
        save = mock.patch.object(timing_store, "save")
        self.save = save.start()
        case.addCleanup(save.stop)
        patchers = [
            fetch,
            mock.patch.object(test, "_ci_times", return_value={False: {}, True: {}}),
            mock.patch.object(timing_store, "maintain"),
            mock.patch.object(test, "modal", self.modal),
            mock.patch.object(worker.modal, "Queue"),
            mock.patch.object(worker, "ROOT", str(self.container)),
            mock.patch.object(worker, "CHANGES", str(case.tmp / "changes.tar")),
            mock.patch.object(worker, "DELETED", str(case.tmp / "deleted")),
            mock.patch.object(worker, "allows", return_value=allows),
            mock.patch.object(worker, "fetch_disabled", return_value=True),
        ]
        for patcher in patchers[1:]:
            patcher.start()
        for patcher in patchers:
            case.addCleanup(patcher.stop)

        def join_prefetch() -> None:  # before the patches end
            for thread in threading.enumerate():
                if thread.name == "ramjet-prefetch":
                    thread.join(timeout=5)

        case.addCleanup(join_prefetch)

    def add_local_file(self, local: str, remote: str) -> Any:
        """Add a file to the image: the changes go where a container reads them."""
        if remote != "/root/tools/__init__.py":
            shutil.copyfile(local, remote)
        return self.image

    def collect(self, calls: Any, **options: Any) -> Any:
        unordered = {"order_outputs": False, "return_exceptions": True}
        self.case.assertEqual(options, unordered)
        for named, pytest_args, told, targets, unset in calls:
            self.case.assertIs(told, self.queue.object_id)
            self.collected.append((named, pytest_args, targets, unset))
            started = worker.Worker()  # this process stands in for the container
            started.sync()
            yield started.collect(named, pytest_args, told, targets, unset)

    def run(self, calls: Any, **options: Any) -> Any:
        for number, tests, told in calls:
            self.case.assertIs(told, self.queue.object_id)
            self.ran.append((tests, options["kwargs"]))
            ids = [nodeid for group in tests.values() for nodeid in group]
            report = "\n".join(run_line(nodeid, "passed") for nodeid in ids)
            yield result(number, {f"{number}.jsonl": report})

    def run_tests(
        self,
        names: dict[str, list[str]],
        args: Sequence[str] = (),
        *,
        listing: bool = False,
        environ: dict[str, str] | None = None,
        build_key: str = "test",
        debug: bool = False,
        **more: Any,
    ) -> tuple[int, dict[str, Any], list[str]]:
        """Run the tests, or list them, on containers that are yet to start. Returns
        the exit code, the document but for what the run took and billed, and what it
        logged: with the lines of -v, if debug."""
        del self.collected[:], self.ran[:]
        shutil.rmtree(self.container, ignore_errors=True)
        self.container.mkdir()
        base = ["tar", "-xf", self.case.tmp / "base.tar"]
        subprocess.run(base, cwd=self.container, check=True)
        self.work = Path(tempfile.mkdtemp(dir=self.case.tmp))
        sizes = test.DEFAULT_CPU_CORES, test.MIB_PER_CORE
        resources = run.resources("L4", self.cores, None, *sizes)
        image = lineage.Build("im-1", self.case.base, taken=0.0)
        asked = (image, self.commit, resources, names, list(args), self.work)
        asked += (environ or {}, listing, Decimal("3.60"), self.built)
        with self.case.assertLogs(test.log, "DEBUG") as logs:
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                code = test.run_tests(*asked, build_key=build_key, **more)
        document = json.loads(stdout.getvalue())
        # The seconds are the run's, not its estimate's, and the dollars: those of
        # its build, and what its containers billed since
        self.case.assertLessEqual(document.pop("seconds"), 5)
        billed = document.pop("cost_usd")
        self.case.assertAlmostEqual(billed, float(self.built), delta=0.05)
        shown = [r for r in logs.records if debug or r.levelname != "DEBUG"]
        return code, document, [plain(record.getMessage()) for record in shown]


@skipIfWindows(msg="ramjet runs on Linux and macOS")
class TestRepo(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self) -> None:
        super().setUp()
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.tmp = Path(scratch.name)
        patcher = mock.patch.dict(os.environ, GIT_ENV)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.repo)
        common.repo_root.cache_clear()  # each test has its own repo
        self.addCleanup(common.repo_root.cache_clear)
        common.git("init", "-q", "-b", "main")
        for path in ["kept.py", "edited.py", "deleted.py", "module"]:
            self.write(path, f"{path}\n")
        common.git("add", "--all")
        common.git("commit", "-q", "-m", "base")
        self.base = common.git("rev-parse", "HEAD")

    def write(self, path: str, text: str) -> None:
        (self.repo / path).parent.mkdir(parents=True, exist_ok=True)
        (self.repo / path).write_text(text)

    def edit(self) -> None:
        self.write("edited.py", "edited\n")
        self.write("new dir/new file.py", "added\n")
        (self.repo / "deleted.py").unlink()
        (self.repo / "module").unlink()
        self.write("module/__init__.py", "now a package\n")

    def test_snapshot_tree(self) -> None:
        index = Path(common.git("rev-parse", "--git-path", "index"))
        before = index.read_bytes()
        self.edit()
        commit = sync.snapshot_tree()
        self.assertEqual(index.read_bytes(), before)
        self.assertEqual(common.git("rev-parse", "HEAD"), self.base)
        self.assertEqual(common.git("rev-parse", f"{commit}^"), self.base)
        self.assertEqual(common.git("show", f"{commit}:new dir/new file.py"), "added")
        changes = {
            "deleted.py": "D",
            "edited.py": "M",
            "module": "D",
            "module/__init__.py": "A",
            "new dir/new file.py": "A",
        }
        self.assertEqual(sync.diff(self.base, commit), changes)
        self.assertEqual(sync.diff(commit, commit), {})

    def test_ramjet_dir(self) -> None:
        with mock.patch.object(tempfile, "tempdir", str(self.tmp)):
            path = common.ramjet_dir()
            user_dir = self.tmp / f"ramjet-{getpass.getuser()}"
            self.assertEqual(path.parent, user_dir)
            self.assertRegex(path.name, r"^repo-[0-9a-f]{8}$")
            self.assertEqual(user_dir.stat().st_mode & 0o777, 0o700)
            self.assertEqual(common.ramjet_dir(), path)
            with mock.patch("os.getuid", return_value=os.getuid() + 1):
                with exits(self, "another user"):
                    common.ramjet_dir()

    def test_merge_base(self) -> None:
        common.git("remote", "add", "origin", "https://github.com/someone/pytorch.git")
        with exits(self, "no git remote"):
            sync.merge_base("HEAD")
        common.git("remote", "add", "upstream", "git@github.com:pytorch/pytorch.git")
        common.git("update-ref", "refs/remotes/upstream/main", self.base)
        self.write("edited.py", "a local commit\n")
        common.git("commit", "-q", "-am", "local")
        self.edit()
        self.assertEqual(sync.merge_base(sync.snapshot_tree()), self.base)

    def test_bundle_reaches_a_partial_clone(self) -> None:
        # Like the builder's clone of pytorch/pytorch: it has the base, but no blobs
        builder = self.tmp / "builder"
        common.git("config", "uploadpack.allowFilter", "true")
        clone = ["clone", "-q", "--filter=blob:none", "--no-checkout"]
        common.git(*clone, self.repo.as_uri(), str(builder))
        self.edit()
        commit = sync.snapshot_tree()
        bundle = sync.bundle(commit, self.base, self.tmp)
        os.chdir(builder)
        common.git("fetch", "-q", str(bundle), "refs/worktree/ramjet")
        common.git("checkout", "-q", "--force", "--detach", "FETCH_HEAD")
        self.assertEqual(files(builder), files(self.repo))

    def builder(self, usage: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Stand in for the builder, which reads lib.cpp to build, and for the builds
        that a workspace shares. Returns how each build was asked for, and those."""
        asked: list[dict[str, Any]] = []
        shared: dict[str, tuple[lineage.Build, str]] = {}

        def built(start: Any, bundle: Any, _: Any, inputs: Path, **how: Any) -> Any:
            asked.append({"bundle": bundle, **how})
            inputs.write_text("lib.cpp\n")  # the inputs, as the builder exports them
            return f"im-{len(asked)}", usage

        def load(key: str, now: float) -> Any:
            return build.Shared(shared.get(key))

        def save(key: str, image: lineage.Build, inputs: Path) -> None:
            shared[key] = (image, inputs.read_text())

        ci_image = build.CIImage("ci:a", python="3.11")
        for patcher in [
            mock.patch.object(build, "ci_images", return_value={"13.2": ci_image}),
            mock.patch.object(build, "toolchain"),
            mock.patch.object(build, "build", side_effect=built),
            mock.patch.object(build, "load_shared", load),
            mock.patch.object(build, "save_shared", save),
            mock.patch.object(sync, "merge_base", return_value=self.base),
            mock.patch.object(cli.modal.Image, "from_id"),
        ]:
            patcher.start()
            self.addCleanup(patcher.stop)
        return asked, shared

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_image_for(self) -> None:
        usage = build.Usage(180.0 * build.BUILDER_CORES, 180.0 * build.BUILDER_GIB)
        asked, _ = self.builder(usage)

        def image_for(days_later: float = 0, python: str | None = None) -> Any:
            now = time.time() + days_later * 24 * 3600
            date = f"{now:.0f} +0000"  # git's clock too, which dates the snapshot
            env = {"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
            with mock.patch.dict(os.environ, env):
                with mock.patch.object(cli.time, "time", return_value=now):
                    commit = sync.snapshot_tree()
                    return cli.image_for(commit, self.tmp, "13.2", python, {})

        self.write("lib.cpp", "int a;\n")
        first, used, toolchain = image_for()
        self.assertEqual(toolchain, "ci:a")
        self.assertEqual((first.image_id, used), ("im-1", usage))
        self.write("edited.py", "a Python edit\n")
        kept = [self.tmp / "lineage.json", *self.tmp.glob("*.inputs")]
        for path in kept:
            os.utime(path, (0, 0))  # old enough for a cleaner of /tmp to delete
        self.assertEqual(image_for(), (first, build.Usage(), toolchain))
        self.assertEqual([path.stat().st_mtime > 0 for path in kept], [True, True])
        self.write("lib.cpp", "int b;\n")
        self.write(".ci/docker/README.md", "a new CI image tag\n")  # same lineage
        self.assertEqual(image_for()[0].image_id, "im-2")
        self.assertEqual(image_for(days_later=1)[0].image_id, "im-2")
        self.assertEqual(image_for(days_later=25.1)[0].image_id, "im-3")  # renewed
        self.assertEqual(image_for(days_later=60)[0].image_id, "im-4")  # expired
        self.assertEqual(image_for(days_later=60, python="3.11")[0].image_id, "im-4")
        changed, _, other = image_for(days_later=60, python="3.13")
        self.assertEqual(changed.image_id, "im-5")
        self.assertNotEqual(other, toolchain)
        # The builds that start from no image clone the repository
        clones = [how["clone"] for how in asked]
        self.assertEqual(clones, [True, False, False, True, True])

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_image_for_shared(self) -> None:
        usage = build.Usage(120.0 * build.BUILDER_CORES, 120.0 * build.BUILDER_GIB)
        asked, shared = self.builder(usage)
        self.write("test/test_foo.py", "def test_ok(): pass\n")
        commit = sync.snapshot_tree()

        def image_for() -> Any:
            """The image, the builder's usage, and the directory of a new worktree."""
            worktree = Path(tempfile.mkdtemp(dir=self.tmp))
            image, used, _ = cli.image_for(commit, worktree, "13.2", None, {})
            return image, used, worktree

        # Python edits alone: the base they sit on is built, for the workspace to share
        base, used, _ = image_for()
        self.assertEqual((base.image_id, base.commit, used), ("im-1", self.base, usage))
        self.assertEqual((asked[0]["bundle"], asked[0]["clone"]), (None, True))
        (key,) = shared
        self.assertEqual(shared[key][0], base)
        # Another worktree with such edits uses it as it is: no build, and none of
        # its own to keep
        again, used, worktree = image_for()
        self.assertEqual((again, used, len(asked)), (base, build.Usage(), 1))
        self.assertFalse((worktree / "lineage.json").exists())
        # A shared build of a commit that this clone lacks is where a build starts,
        # which is not shared in its place
        ahead = lineage.Build("im-remote", "0" * 40, time.time()), "lib.cpp\n"
        shared[key] = ahead
        built, used, _ = image_for()
        self.assertEqual((built.image_id, used), ("im-2", usage))
        how = asked[1]
        self.assertEqual((how["clone"], how["ensure_commit"]), (False, self.base))
        # ... nor is a build when the workspace's couldn't be read
        unread = build.Shared(None, ok=False)
        with mock.patch.object(build, "load_shared", return_value=unread):
            image_for()
        self.assertEqual((len(asked), shared), (3, {key: ahead}))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_image_for_forced(self) -> None:
        usage = build.Usage(60.0 * build.INCR_CORES, 60.0 * build.INCR_GIB)
        asked, shared = self.builder(usage)

        def image_for(force: bool, new: bool = False) -> Any:
            """The image and the builder's usage, in this worktree's directory or a
            new one's, and the commit they are for."""
            commit = sync.snapshot_tree()
            worktree = Path(tempfile.mkdtemp(dir=self.tmp)) if new else self.tmp
            image, used, _ = cli.image_for(commit, worktree, "13.2", None, {}, force)
            return image, used, commit

        # Python edits alone: forced, they are built, and no base of theirs is shared
        self.write("edited.py", "a Python edit\n")
        image, used, commit = image_for(force=True)
        self.assertEqual((image.image_id, image.commit, used), ("im-1", commit, usage))
        self.assertEqual((asked[0]["clone"], shared), (True, {}))
        # Another needs no build, and gets one when forced
        self.write("kept.py", "another Python edit\n")
        self.assertEqual(image_for(force=False)[:2], (image, build.Usage()))
        with self.assertLogs("ramjet", "INFO") as logs:
            image, used, commit = image_for(force=True)
        said = [record.getMessage() for record in logs.records]
        self.assertEqual(said, ["building pytorch: forced by --build-force"])
        self.assertEqual((image.image_id, image.commit, used), ("im-2", commit, usage))
        how = asked[1]
        self.assertEqual((how["clone"], how["changes"]), (False, {"kept.py": "M"}))
        # A worktree that uses the workspace's base, with main ahead of it: forced, it
        # builds its edits on that base, which stays where it is
        base = image_for(force=False, new=True)[0]
        common.git("commit", "-q", "-am", "ahead")
        ahead = common.git("rev-parse", "HEAD")
        with mock.patch.object(sync, "merge_base", return_value=ahead):
            image, used, commit = image_for(force=True, new=True)
        self.assertEqual((image.image_id, image.commit, used), ("im-4", commit, usage))
        (key,) = shared
        self.assertEqual(shared[key][0], base)

    def test_snapshot_tree_refuses_secret_files(self) -> None:
        for name in ["id_rsa", "cert.pem", "credentials.json", ".netrc"]:
            with self.subTest(secret=name):
                path = self.repo / name
                path.write_text("secret\n")
                try:
                    with exits(self, "refusing to sync untracked secret"):
                        sync.snapshot_tree()
                finally:
                    path.unlink()

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_sync_files(self) -> None:
        runner = self.tmp / "runner"
        runner.mkdir()
        sync.archive(self.base, ["."], self.tmp / "base.tar")
        subprocess.run(["tar", "-xf", self.tmp / "base.tar"], cwd=runner, check=True)
        self.edit()
        commit = sync.snapshot_tree()
        run.sync_files(LocalRunner(runner), self.base, commit, self.tmp)
        self.assertEqual(files(runner), files(self.repo))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_run_tests(self) -> None:
        self.edit()
        self.write("test/test_file.py", TEST_FILE)
        self.write("test/test_broken.py", "raise ImportError('no such module')\n")
        launched = f"--use-pytest --collect-only --import-slow-tests -p {worker.SERIAL}"
        launched += " --pytest-single-test test_file.py::TestFile::test_second"
        second = "test/test_file.py::TestFile::test_second"
        nodeid = f"{second}[{launched} -k second -v --verbosity=-1 no PYTHONPATH]"
        modal_sets = {"PYTHONPATH": "/pkg/:/root/", "MODAL_TASK_ID": "ta-1"}
        patcher = mock.patch.dict(os.environ, modal_sets)
        patcher.start()
        self.addCleanup(patcher.stop)
        local = LocalModal(self, ["test_file", "test_broken"], cores=2, built="1.25")
        local.fetch.return_value = measurements({nodeid: 5.0}).history, times.History()
        classes = local.modal.App.return_value.cls
        names = {
            "test_file": [second],
            "test_broken": ["test/test_broken.py"],
            "test_elsewhere": ["test/test_elsewhere.py"],  # not run in the container
        }
        args, yours = ["-k", "second", "-v"], {"PATH": "/bin"}  # none for a container
        listed = local.run_tests(names, args, listing=True, environ=yours, debug=True)
        code, document, messages = listed
        # One call names every file. Its container has the tree's changes first
        self.assertEqual([named for named, *_ in local.collected], [list(names)])
        self.assertEqual(files(local.container), files(self.repo))
        # The containers of a GPU test only its tests for CUDA, unless told otherwise.
        # Automatic sizing starts collection without a cap
        device = {"PYTORCH_TESTING_DEVICE_ONLY_FOR": test.DEFAULT_GPU_DEVICE_ONLY_FOR}
        options = {
            "image": local.image,
            "timeout": worker.CALL_SECONDS,
            "gpu": "L4",
            "cpu": 2,
            "memory": 8192,
            "env": device,
            "scaledown_window": test.SCALEDOWN_SECONDS,
            "max_containers": None,
        }
        self.assertEqual(classes.call_args_list[0].kwargs, options)
        classes.return_value.assert_any_call(worker.SoloWorker)
        # The list's document: the shards, with about how long the longest takes and
        # what they cost, at $3.60 an hour, using five observed Modal seconds.
        seconds = round(test.START_SECONDS + 5)
        shard = {"seconds": seconds, "pool": "solo", "tests": [nodeid]}
        estimate = {"seconds": seconds, "cost_usd": 0.03, "containers": 1}
        uncollected = {"not_collected": ["test/test_broken.py"]}
        expected = {"exit_code": 1, "tests": 1, "estimate": estimate, "shards": [shard]}
        expected |= {**uncollected, "modal": APP}
        self.assertEqual((code, document), (1, expected))
        self.assertEqual(list(document), list(expected))  # in this order
        self.assertIn("collecting 3 files on L4", messages)
        plan = [m for m in messages if "up to 1 container" in m and "~$0.03" in m]
        self.assertEqual(len(plan), 1)
        local.fetch.assert_called_once_with("l4x1-c2-m8192-p1-t4")
        local.save.assert_not_called()
        # Without --list the shard runs, without the default of ramjet's that a test
        # named by its id does without. The file that couldn't be collected still
        # fails the run
        code, document, messages = local.run_tests(names, args, environ=yours)
        told = {"args": args, "threads": test.THREADS}
        told["unset_env"] = ["PYTORCH_TESTING_DEVICE_ONLY_FOR"]
        self.assertEqual(local.ran, [({"test_file": [nodeid]}, told)])
        local.save.assert_called_once()
        profile, payload = local.save.call_args.args
        record = times.decode(payload, profile)
        self.assertIsNotNone(record)
        (group,) = record["groups"]
        self.assertEqual(group["times_ms"], {times.digest(nodeid): 15})
        self.assertEqual(group["pool"], "solo")
        (kept,) = local.work.glob("test-*")
        states = dict.fromkeys((*test.FINE, *test.FAILED, "not_run"), 0)
        tests = {"outcomes": {**states, "passed": 1}, "failures": [], "flaky": []}
        places = {**uncollected, "logs": str(kept), "modal": APP}
        ended = {"exit_code": 1, "tests": 1, **tests, **places}
        self.assertEqual((code, document), (1, ended))
        self.assertRegex(messages[-4], r"^~\$1\.2\d for 1 test in \d+ s:$")
        self.assertEqual(messages[-3:], ["1 passed", str(kept), APP])
        saved = sorted(str(path.relative_to(kept)) for path in kept.rglob("*"))
        self.assertEqual(saved, ["reports", "reports/1.jsonl", "shard-1.log"])
        # --max-containers caps the containers of each class, unless it is 0
        caps = [(0, None, "unbounded"), (12, 12, "up to 12 containers")]
        for cap, most, said in caps:
            classes.reset_mock()
            asked = {"listing": True, "debug": True, "max_containers": cap}
            messages = local.run_tests(names, args, **asked)[2]
            capped = {call.kwargs["max_containers"] for call in classes.call_args_list}
            self.assertEqual(capped, {most})
            self.assertIn(said, "\n".join(messages))
        # With no test to run there is nothing to plan: the files are counted. Of
        # your variables, the containers get those that torch and its tests read
        none = {"test_file": ["test/test_file.py::TestNone"]}
        passed = {"TORCH_LOGS": "+dynamo, guards", "PYTORCH_TEST_WITH_SLOW": "1"}
        yours = {**passed, "PATH": "/bin", "CUDA_LAUNCH_BLOCKING": "1", "MY_TORCH": "1"}
        code, document, messages = local.run_tests(none, listing=True, environ=yours)
        logged = ["env: PYTORCH_TEST_WITH_SLOW=1", "     TORCH_LOGS='+dynamo, guards'"]
        self.assertEqual(messages, [*logged, "found 0 tests in 1 file"])
        classes.assert_any_call(**{**options, "env": passed})
        empty = {"exit_code": 0, "tests": 0}
        estimate = {"seconds": 0, "cost_usd": 0.0, "containers": 0}
        planned = {"estimate": estimate, "shards": []}
        places = {"not_collected": [], "modal": APP}
        self.assertEqual((code, document), (0, {**empty, **planned, **places}))
        # ... and a run still writes its document, without a directory of logs
        code, document, _ = local.run_tests(none, environ=yours)
        tests = {"outcomes": states, "failures": [], "flaky": []}
        places = {"not_collected": [], "logs": None, "modal": APP}
        self.assertEqual((code, document), (0, {**empty, **tests, **places}))
        # If Modal loses the call, no file is collected: the document names each
        lost = ConnectionError("container lost")
        with mock.patch.object(worker.Worker, "collect", side_effect=lost):
            code, document, messages = local.run_tests(names, args, listing=True)
        logged = ["env: PYTORCH_TESTING_DEVICE_ONLY_FOR=cuda"]
        logged += [f"collecting failed:\n{lost!r}", "found 0 tests in 0 files"]
        self.assertEqual(messages, logged)
        uncollected = [f"test/{name}.py" for name in names]
        self.assertEqual((code, document["not_collected"]), (1, uncollected))
        # Modal ends its app on Ctrl-C and swallows it: the Ctrl-C goes on all the same
        local.modal.App.return_value.run.return_value.__exit__.return_value = True
        with mock.patch.object(worker.Worker, "collect", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                local.run_tests(names, args)

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_timing_sources(self) -> None:
        self.write("test/test_shared.py", "before\n")
        commit = sync.snapshot_tree()
        self.write("test/test_shared.py", "after\n")
        self.assertEqual(
            test._sources(commit, ["missing", "test_shared"]),
            {"test_shared": times.digest("before\n")},
        )

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_stress_history(self) -> None:
        name = "test_binary_ufuncs"
        file = f"test/{name}.py"
        ids = [f"{file}::test_first", f"{file}::test_second"]
        self.write(file, "".join(f"print('{nid}')\n" for nid in ids))
        local = LocalModal(self, [name], cores=4, built="0.00")
        local.container.mkdir()
        workspace = local.modal.Workspace.from_context.return_value
        workspace.billing.rates.return_value = RATES
        self.builder(build.Usage())
        seen = []
        timed = test.timed

        def observe(kept: Any, timings: Any, *args: Any, **kwargs: Any) -> Any:
            samples = timings.history.samples.values()
            seen.append([list(rows) for cases in samples for rows in cases.values()])
            return timed(kept, timings, *args, **kwargs)

        argv = ["ramjet", "--log-level=debug", "--cpu=4", "stress"]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(cli, "setup_logger"),
            mock.patch.object(cli.stress, "FILES", (name,)),
            mock.patch.object(cli.stress, "modal", local.modal),
            mock.patch.object(build, "stable_cuda", return_value="13.2"),
            mock.patch.object(build, "python_versions", return_value=["3.11"]),
            mock.patch.object(common, "ramjet_dir", return_value=self.tmp),
            mock.patch.object(test, "timed", side_effect=observe),
            mock.patch.object(timing_store, "maintain") as maintain,
            self.assertLogs(cli.log, "DEBUG") as logs,
            contextlib.redirect_stdout(io.StringIO()) as stdout,
        ):
            self.assertEqual(cli.main(), 0)
        local.fetch.assert_not_called()
        local.save.assert_not_called()
        maintain.assert_not_called()
        self.assertEqual(seen[0], [])
        self.assertEqual([len(rows) for rows in seen[1]], [1, 1])
        self.assertEqual(seen[1:], [seen[1]] * 3)
        self.assertEqual([files[name] for files, _ in local.ran], [ids] * 4)
        (path,) = self.tmp.glob("stress-*/report.json")
        info = [plain(r.getMessage()) for r in logs.records if r.levelname == "INFO"]
        debug = [plain(r.getMessage()) for r in logs.records if r.levelname == "DEBUG"]
        self.assertEqual(
            [msg for msg in info if msg.startswith("testing ")],
            [
                "testing cold on: CPU",
                "testing 1/3 warm on: CPU",
                "testing 2/3 warm on: CPU",
                "testing 3/3 warm on: CPU",
            ],
        )
        self.assertEqual(info[-1], f" {path}")
        for detail in (
            "stress preparing CPU",
            "stress CPU cold",
            "stress CPU warm 3/3",
            "2 passed",
            APP,
        ):
            self.assertIn(detail, debug)
            self.assertNotIn(detail, info)
        report = json.loads(path.read_text())
        self.assertTrue(report["complete"])
        self.assertFalse(report["parallel"])
        trials = report["machines"]["CPU"]["trials"]
        self.assertEqual([row["phase"] for row in trials], ["cold"] + ["warm"] * 3)
        self.assertEqual(stdout.getvalue(), "")
        cost = f"${report['total_cost_usd']:.2f}"
        self.assertIn(
            f"stress results • ~{cost} total ({cost} tests + $0.00 builds)", info
        )
        self.assertTrue(any(line.startswith(" Cold ") for line in info))
        self.assertTrue(any(line.startswith(" Warm ") for line in info))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_shared_timings(self) -> None:
        file = "test/test_shared.py"
        ids = [f"{file}::test_case[{i}]" for i in range(8)]
        self.write(file, "".join(f"print('{nid}')\n" for nid in ids))
        local = LocalModal(self, ["test_shared"], cores=4, built="0.00")
        names = {"test_shared": [file]}
        code, result, log = local.run_tests(names)
        self.assertEqual((code, result["outcomes"]["passed"]), (0, len(ids)))
        self.assertNotIn("Modal timings", "\n".join(log))
        profile, payload = local.save.call_args.args
        self.assertEqual(profile, "l4x1-c4-m16384-p3-t4")
        record = times.decode(payload, profile)
        self.assertIsNotNone(record)
        local.history.merge(record)
        self.assertEqual(sum(map(len, local.history.samples.values())), len(ids))
        _, listing, log = local.run_tests(names, listing=True, debug=True)
        self.assertIn("8 exact", "\n".join(log))
        self.assertEqual(listing["tests"], len(ids))
        _, _, log = local.run_tests(names, listing=True, debug=True, build_key="debug")
        self.assertIn("8 cold", "\n".join(log))
        local.save.assert_called_once()
        local.fetch.side_effect = OSError("unreadable volume")
        local.save.side_effect = OSError("unwritable volume")
        code, result, log = local.run_tests(names, debug=True)
        self.assertEqual((code, result["outcomes"]["passed"]), (0, len(ids)))
        self.assertIn("8 cold", "\n".join(log))
        self.assertIn("unwritable volume", "\n".join(log))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_filtered_cold_file(self) -> None:
        name = "distributed/tensor/test_dtensor_ops"
        file = f"test/{name}.py"
        ids = [f"{file}::T::test_{i}" for i in range(3240)]
        found = test.Found(kept={name: ids}, alone={name})
        local = LocalModal(self, [name], cores=4, built="0.00")
        finish = mock.Mock(return_value={name: 2885})
        with (
            mock.patch.object(test, "gather", return_value=found),
            mock.patch.object(test, "_prefetch", return_value=finish),
        ):
            names = {name: [file]}
            _, whole, _ = local.run_tests(names, listing=True, no_periodic=True)
            _, filtered, _ = local.run_tests(names, ["-k", "test"], listing=True)
            finish.return_value = {}
            _, scoped, _ = local.run_tests({name: [f"{file}::T"]}, listing=True)
        self.assertEqual(len(whole["shards"]), 12)
        self.assertEqual(len(filtered["shards"]), 8)
        self.assertEqual(scoped["shards"], filtered["shards"])
        self.assertCountEqual(
            [nid for s in scoped["shards"] for nid in s["tests"]], ids
        )

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_named_tests_use_listed_splits(self) -> None:
        ids = [f"test/test_slow.py::T::test_{i}" for i in range(3)]
        names = {"test_slow": ids}
        local = LocalModal(self, list(names), cores=4, built="0.00")
        timings = measurements(dict.fromkeys(ids, 240))
        local.fetch.return_value = timings.history, times.History()
        _, listing, _ = local.run_tests(names, listing=True)
        code, result, _ = local.run_tests(names)
        self.assertEqual((code, result["tests"]), (0, len(ids)))
        self.assertEqual(listing["estimate"]["containers"], len(ids))
        self.assertCountEqual(
            [shard["tests"] for shard in listing["shards"]],
            [tests["test_slow"] for tests, _ in local.ran],
        )

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_sampling_with_history_and_overrides(self) -> None:
        file = "test/test_new.py"
        ids = [f"{file}::T::test_case[{i}]" for i in range(3000)]
        self.write(file, "pass\n")
        found = test.Found(kept={"test_new": ids})
        names = {"test_new": [file]}
        local = LocalModal(self, list(names), cores=4, built="0.00")
        with mock.patch.object(test, "gather", return_value=found):
            local.run_tests(names, listing=True)
            self.assertFalse(local.ran)
            for cap in (0, 1):
                local.run_tests(names, max_containers=cap)
                self.assertFalse(any(told.get("sample") for _, told in local.ran))
            code, summary, logs = local.run_tests(names)
            self.assertEqual((code, summary["tests"]), (0, len(ids)))
            self.assertTrue(any(told.get("sample") for _, told in local.ran))
            self.assertNotIn("before sizing the remaining work", "\n".join(logs))
            self.assertNotIn("processes reported", "\n".join(logs))
            self.assertNotIn("after sampling, sending", "\n".join(logs))
            sent = [nid for tests, _ in local.ran for nid in tests["test_new"]]
            self.assertCountEqual(sent, ids)
            profile, payload = local.save.call_args.args
            local.history.merge(times.decode(payload, profile))
            self.assertEqual(sum(map(len, local.history.samples.values())), len(ids))
            local.run_tests(names)
            self.assertFalse(any(told.get("sample") for _, told in local.ran))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_run_tests_auto(self) -> None:
        batch = [f"test/a.py::TestA::test_{i}" for i in range(80)]
        tail = "test/b.py::TestB::test_slow"
        found = test.Found(kept={"a": batch, "b": [tail]})
        names = {name: [f"test/{name}.py"] for name in found.kept}
        local = LocalModal(self, list(names), cores=4, built="0.00")
        metrics = measurements({**dict.fromkeys(batch, 10), tail: 155})
        local.fetch.return_value = metrics.history, times.History()
        with mock.patch.object(test, "gather", return_value=found):
            _, free, _ = local.run_tests(names, listing=True, max_containers=0)
            _, auto, _ = local.run_tests(names, listing=True)
            code, result, _ = local.run_tests(names)
        self.assertEqual(free["estimate"]["containers"], 3)
        self.assertEqual(auto["estimate"]["containers"], 2)
        self.assertEqual((code, result["outcomes"]["passed"]), (0, 81))
        self.assertCountEqual(
            [shard["tests"] for shard in auto["shards"]],
            [ids for tests, _ in local.ran for ids in tests.values()],
        )
        self.assertEqual(local.fetch.call_count, 3)  # One timing query per run
        workers = local.modal.App.return_value.cls.return_value.return_value
        workers.return_value.run.autoscaler.update.assert_called_once_with(
            max_containers=2
        )

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_single_device_target(self) -> None:
        file = "test/test_example.py"
        node = f"{file}::TestExampleCUDA::test_value_cuda"
        other = f"{file}::TestExampleCUDA::test_other_cuda"
        source = """\
class TestExample(TestCase):
    def test_value(self, device): pass
    def test_other(self, device): pass

instantiate_device_type_tests(TestExample, globals())
if __name__ == "__main__":
    run_tests()
"""
        self.write(file, source)
        local = LocalModal(self, ["test_example"], cores=4, built="0.00")
        classes = local.modal.App.return_value.cls

        def target(ids: list[str], **kwargs: Any) -> str | None:
            code, _, _ = local.run_tests({"test_example": ids}, **kwargs)
            self.assertEqual(code, 0)
            return classes.call_args.kwargs["env"].get(worker.DEVICE_TARGET)

        self.assertEqual(target([node]), node.removeprefix("test/"))
        self.assertIsNone(target([node, other]))
        self.assertIsNone(target([node + "[one]"]))
        # Even if a file, folder or filter yields only one test, or a named
        # test overlaps its file, those requests must use normal generation.
        found = test.Found(kept={"test_example": [node]})
        with mock.patch.object(test, "gather", return_value=found):
            self.assertIsNone(target([file]))
            self.assertIsNone(target([file], dir_files={"test_example"}))
            self.assertIsNone(target([file, node], dir_files={"test_example"}))
            self.assertIsNone(target([node], args=["-k", "value"]))
        self.assertIsNone(test._device_target(node, times.digest("different snapshot")))
        names = "names = dir(TestExampleCUDA)\nif __name__"
        conditional = "if enabled: instantiate_device_type_tests(Other, globals())\n"
        for unsafe in (
            source.replace("if __name__", names),
            conditional + source,
            source.replace("pass", "self.test_other_cuda()", 1),
            source.replace("pass", "hasattr(self, 'test_other_cuda')", 1),
        ):
            self.write(file, unsafe)
            self.assertIsNone(test._device_target(node, times.digest(unsafe)))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_run_tests_named(self) -> None:
        for name in ("direct", "direct_b"):  # no test of these is collected
            self.write(f"test/test_{name}.py", "raise ImportError('not collected')\n")
        self.write("test/test_scoped.py", SCOPED)
        self.write("test/test_full.py", "print('test/test_full.py::TestF::test_x')\n")
        direct_a = "test/test_direct.py::TestD::test_one"
        direct_b = "test/test_direct_b.py::TestB::test_two"
        scoped, full = "test/test_scoped.py", "test/test_full.py"
        runs = ["test_direct", "test_direct_b", "test_scoped", "test_full"]
        local = LocalModal(self, runs, cores=8, built="0.00")
        classes = local.modal.App.return_value.cls

        def ran() -> list[Any]:
            """Each shard's files, and the variables its call was told to unset."""
            shards = [(sorted(tests), how) for tests, how in local.ran]
            return sorted((files, how.get("unset_env", [])) for files, how in shards)

        def counts(document: Any) -> tuple[int, int]:
            """The tests of a run's document, and those that passed."""
            return document["tests"], document["outcomes"]["passed"]

        # Tests that are named by their ids need no collecting. Listing them starts
        # no container: it only reads the shared timing history
        code, document, _ = local.run_tests({"test_direct": [direct_a]}, listing=True)
        local.modal.App.assert_not_called()
        local.fetch.assert_called_once()
        shards = [(shard["pool"], shard["tests"]) for shard in document["shards"]]
        self.assertEqual((code, shards), (0, [("solo", [direct_a])]))
        self.assertEqual((document["tests"], document["modal"]), (1, None))
        # A run of few needs no times either: each file is a shard of its own, on
        # one class of containers
        local.fetch.reset_mock()
        two = {"test_direct": [direct_a], "test_direct_b": [direct_b]}
        code, document, _ = local.run_tests(two, ["-s", "-v"])
        self.assertEqual((code, *counts(document)), (0, 2, 2))
        self.assertEqual((local.collected, local.fetch.call_count), ([], 0))
        self.assertEqual(ran(), [(["test_direct"], []), (["test_direct_b"], [])])
        self.assertEqual(classes.call_count, 1)
        self.assertIsNone(classes.call_args.kwargs["max_containers"])
        # A test or a class that is named runs without ramjet's defaults for a GPU,
        # which the files of a directory keep: in shards of their own
        both = ["PYTORCH_TESTING_DEVICE_ONLY_FOR"]
        both += ["PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION"]
        mixed = {"test_direct": [direct_a], "test_scoped": [f"{scoped}::TestCls"]}
        mixed["test_full"] = [full]
        code, document, _ = local.run_tests(mixed, dir_files={"test_full"})
        self.assertNotIn(worker.DEVICE_TARGET, classes.call_args.kwargs["env"])
        asked = {"test_scoped": [f"{scoped}::TestCls"]}, {"test_scoped": both}
        self.assertEqual(local.collected, [(["test_scoped", "test_full"], [], *asked)])
        shards = [(["test_direct"], both), (["test_full"], []), (["test_scoped"], both)]
        self.assertEqual(ran(), shards)
        self.assertEqual((code, *counts(document)), (0, 3, 3))
        # A file's own tests and those named in it: the named ones run without the
        # defaults, but for those that the file's collection has
        cpu_only = f"{full}::TestCPU::test_cpu_only"
        same = {"test_full": [full, f"{full}::TestF::test_x", cpu_only]}
        same["test_scoped"] = [scoped, f"{scoped}::TestOther"]
        whole = {"test_full", "test_scoped"}
        code, document, _ = local.run_tests(same, dir_files=whole)
        self.assertEqual((code, *counts(document)), (0, 4, 4))
        shards = [(["test_full"], both), (["test_full", "test_scoped"], [])]
        self.assertEqual(ran(), shards)
        self.assertIn({"test_scoped": both}, [unset for *_, unset in local.collected])
        # A class that its file lacks fails the run, loudly. The tests beside it
        # still run: the file is collected whole for them
        missing = f"{scoped}::TestMissing"
        alone = {"test_direct": [direct_a], "test_scoped": [missing]}
        for named in (alone, {"test_scoped": [f"{scoped}::TestCls", missing]}):
            code, document, messages = local.run_tests(named)
            self.assertEqual((code, document["not_collected"]), (1, [scoped]))
            self.assertEqual(counts(document), (1, 1))
            self.assertIn("ERROR: not found:", "\n".join(messages))
        # --no-periodic adds its marker to yours
        asked = {"listing": True, "no_periodic": True}
        code, _, _ = local.run_tests({"test_full": [full]}, ["-m", "cuda"], **asked)
        marker = f"(cuda) and ({test.EXCLUDE_PERIODIC_MARKER})"
        self.assertEqual(code, 0)
        self.assertEqual([args for _, args, *_ in local.collected], [["-m", marker]])

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    @unittest.skipUnless(shutil.which("setsid"), "needs util-linux's setsid")
    def test_execute(self) -> None:
        (self.repo / "sub").mkdir()
        script = 'printf %s "$1" > out; echo to stdout; echo to stderr >&2; exit 3'
        command = ["sh", "-c", script, "sh", "a b"]
        said = io.TextIOWrapper(io.BytesIO())
        with mock.patch.object(run, "PID_FILE", str(self.tmp / "pid")):
            with mock.patch.object(sys, "stdout", said):
                self.assertEqual(run.execute(LocalRunner(self.repo), command, "sub"), 3)
        self.assertEqual((self.repo / "sub/out").read_text(), "a b")  # as given
        # Both of its streams, whole and in the order it wrote them
        self.assertEqual(said.buffer.getvalue(), b"to stdout\nto stderr\n")
        self.assertRegex((self.tmp / "pid").read_text(), r"^\d+\n$")


class TestLineage(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_build_config(self) -> None:
        environ = {
            "BUILD_TEST": "0",
            "CMAKE_PREFIX_PATH": "/opt/conda",
            "CUDA_PATH": "/usr/local/cuda",
            "DEBUG": "1",
            "MAX_JOBS": "8",
            "TORCH_CUDA_ARCH_LIST": "9.0",
            "USE_CUDA": "1",
        }
        names = ["BUILD_TEST", "DEBUG", "TORCH_CUDA_ARCH_LIST", "USE_CUDA"]
        config = {name: environ[name] for name in names}
        self.assertEqual(lineage.build_config(environ), config)
        # ... but for those that name a secret, which a KEY in a name alone is not
        secrets = ["BUILD_API_KEY", "USE_SECRET_TOKEN", "PYTORCHBOT_TOKEN"]
        secrets += ["TORCH_TCPSTORE_TLS_KEY"]
        yours = {**environ, **dict.fromkeys(secrets, "secret")}
        self.assertEqual(lineage.build_config(yours), config)
        public = ["PYTORCH_TESTING_DEVICE_ONLY_FOR_KEY", "TORCH_COMPILE_CACHE_KEY_TAG"]
        kept = [name for name in (*secrets, *public) if not lineage.is_secret_env(name)]
        self.assertEqual(kept, public)

    def test_key(self) -> None:
        config = {"USE_CUDA": "1", "DEBUG": "1"}
        key = lineage.key("ci-image:a", config)
        self.assertEqual(key, lineage.key("ci-image:a", dict(reversed(config.items()))))
        self.assertNotEqual(key, lineage.key("ci-image:b", config))
        self.assertNotEqual(key, lineage.key("ci-image:a", {"USE_CUDA": "1"}))

    def test_usable_and_due(self) -> None:
        build = lineage.Build("im-1", "abc", taken=0.0)
        self.assertIsNone(lineage.usable(None, 0.0))
        self.assertIs(lineage.usable(build, lineage.EXPIRES_AFTER - 1), build)
        self.assertIsNone(lineage.usable(build, lineage.EXPIRES_AFTER))
        self.assertFalse(lineage.due(build, lineage.RENEW_AFTER))
        self.assertTrue(lineage.due(build, lineage.RENEW_AFTER + 1))

    def test_read_by_build(self) -> None:
        read = frozenset({"aten/src/ATen/native/Linear.cpp", "torchgen/gen.py"})
        cases = [
            ("torch/nn/modules/linear.py", "M", False),
            ("test/test_new.py", "A", False),
            ("torch/csrc/README.md", "M", False),
            ("aten/src/ATen/native/Linear.cpp", "M", True),
            ("torchgen/gen.py", "D", True),
            ("torch/csrc/new.cpp", "A", True),
            ("caffe2/CMakeLists.txt", "M", True),
            ("cmake/Modules/FindFoo.cmake", "M", True),
            ("setup.py", "M", True),
            (".ci/docker/ci_commit_pins/triton.txt", "M", True),  # a Triton pin bump
            ("third_party/fbgemm", "M", True),  # a submodule bump
            ("torch/_native/ops.py", "M", True),
        ]
        for path, status, builds in cases:
            with self.subTest(path=path, status=status):
                found = lineage.read_by_build({path: status}, read)
                self.assertEqual(found, [path] if builds else [])
        changes = {
            "setup.py": "M",
            "torch/nn/functional.py": "M",
            "aten/src/ATen/native/Linear.cpp": "M",
        }
        found = lineage.read_by_build(changes, read)
        self.assertEqual(found, ["setup.py", "aten/src/ATen/native/Linear.cpp"])

    def test_load_and_save(self) -> None:
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch, "lineage.json")
            self.assertEqual(lineage.load(path), {})
            builds = {"key": lineage.Build("im-1", "abc", 1.5)}
            lineage.save(path, builds)
            self.assertEqual(lineage.load(path), builds)


@skipIfWindows(msg="ramjet runs on Linux and macOS")
@unittest.skipUnless(shutil.which("cmake") and shutil.which("ninja"), "needs CMake")
class TestInputs(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_build_inputs(self) -> None:
        sources = {
            "CMakeLists.txt": CMAKE_LISTS,
            "demo.c": '#include "demo.h"\nint demo(void) { return DEMO; }\n',
            "demo.h": "#define DEMO 1\n",
        }
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch).resolve()
            for name, text in sources.items():
                (root / name).write_text(text)
            build = root / "build"
            cmake = ["cmake", "-G", "Ninja", "-S", root, "-B", build]
            subprocess.run(cmake, check=True, capture_output=True)
            subprocess.run(["ninja", "-C", build], check=True, capture_output=True)
            self.assertEqual(inputs.build_inputs(str(root)), sorted(sources))


@unittest.skipUnless(HAS_MODAL, "needs modal")
class TestRun(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_resources(self) -> None:
        self.assertEqual(run.resources(None, None, None), (None, 8, 65536))
        self.assertEqual(run.resources("H100:2", None, None), ("H100:2", 16, 131072))
        self.assertEqual(run.resources("B200:8", None, None), ("B200:8", 64, 344064))
        self.assertEqual(run.resources(None, 32, None), (None, 32, 262144))
        self.assertEqual(run.resources("B200:8", 2, None), ("B200:8", 2, 16384))
        self.assertEqual(run.resources("H100", 64, 8192), ("H100", 64, 8192))

        def sized(gpu: str | None, cpu: int | None = None) -> Any:
            """One of test's containers: by default, the cores that fit 9 in 10 of
            the processes its GPUs have room for, and 4 GiB for each."""
            sizes = test.default_cores_per_gpu(gpu), test.MIB_PER_CORE
            return run.resources(gpu, cpu, None, *sizes)

        small, large = (4, 16384), (8, 32768)
        sizes = {None: large, "T4": small, "L4": small, "A10": small, "L4:2": small}
        sizes |= {"A100-40GB": large, "L40S": large, "H100": (16, 65536)}
        sizes |= {"H100:2": (16, 65536), "B200": (32, 131072)}
        self.assertEqual({gpu: sized(gpu)[1:] for gpu in sizes}, sizes)
        self.assertEqual(sized("L4", 4), ("L4", 4, 16384))
        # What they bill an hour, and for each test process: pinned, so that no
        # change inflates what a run spends unseen
        rates = {"L4": ("1.1172", "0.3724"), "L4:2": ("1.9172", "0.6391")}
        rates |= {"H100": ("5.2188", "0.4744"), "H100:2": ("9.1688", "0.8335")}
        for gpu, (hourly, each) in rates.items():
            rate = run.hourly_rate(sized(gpu), RATES, kind="")
            procs = test.at_once(sized(gpu), quiet=True)
            self.assertAlmostEqual(float(rate), float(hourly), places=3)
            self.assertAlmostEqual(float(rate / procs), float(each), places=3)

    def test_hourly_rate(self) -> None:
        def rate(*request: Any) -> Decimal:  # from --gpu, --cpu and --memory
            return run.hourly_rate(run.resources(*request), RATES)

        core, gib = RATES["cpu_hour_cost_sandbox"], RATES["mem_gib_hour_cost_sandbox"]
        host = 8 * core + 64 * gib  # 8 cores and 64 GiB
        self.assertEqual(rate(None, None, None), host)
        self.assertEqual(rate(None, 32, None), 32 * core + 256 * gib)
        self.assertEqual(rate(None, 8, 8192), 8 * core + 8 * gib)
        gpus = {
            "H100": "h100",
            "H100!": "h100",
            "A10": "a10g",
            "A100": "a100_40gb",
            "A100-80GB": "a100_80gb",
            "RTX-PRO-6000": "rtx6000",
            "B200+": "b200",
        }
        for gpu, name in gpus.items():
            with self.subTest(gpu=gpu):
                gpu_rate = RATES[f"gpu_hour_cost_{name}"]
                self.assertEqual(rate(gpu, None, None), host + gpu_rate)
        no_h100 = {k: v for k, v in RATES.items() if k != "gpu_hour_cost_h100"}
        with exits(self, "no GPU named h100"):
            run.hourly_rate(run.resources("H100", None, None), no_h100)
        # One of test's containers bills its cores and memory as a Function
        small = run.resources("L4", 4, 16384)
        function = 4 * RATES["cpu_hour_cost"] + 16 * RATES["mem_gib_hour_cost"]
        billed = run.hourly_rate(small, RATES, kind="")
        self.assertEqual(billed, function + RATES["gpu_hour_cost_l4"])
        # The builder bills its actual CPU and memory seconds at sandbox rates
        usage = build.Usage(180.0 * build.BUILDER_CORES, 180.0 * build.BUILDER_GIB)
        floor = build.BUILDER_CORES * core + build.BUILDER_GIB * gib
        self.assertEqual(build.cost(usage, RATES), floor / 20)

    def test_start(self) -> None:
        size = run.resources("L4", None, None)
        with mock.patch.object(run, "modal") as modal:
            run.start(lineage.Build("im-1", "commit", 0.0), size, 60)
        # Runners have an app of their own, and each says whose it is
        modal.App.lookup.assert_called_once_with("ramjet-run", create_if_missing=True)
        asked = modal.Sandbox.create.call_args.kwargs
        self.assertEqual((asked["gpu"], asked["idle_timeout"]), ("L4", 60))
        self.assertEqual(asked["tags"], {"user": getpass.getuser()})

    def test_idle_timeout(self) -> None:
        def idle(gpu: str | None) -> int:
            return run.idle_timeout(run.resources(gpu, None, None), RATES)

        self.assertEqual(idle(None), run.IDLE_MAX_SECONDS)
        self.assertEqual(idle("H100"), run.IDLE_MAX_SECONDS)
        # 8 B200s with 64 cores and 336 GiB bill $67.15 an hour: $2.50 is 134 s
        self.assertEqual(idle("B200:8"), 134)

    def test_show(self) -> None:
        h100, cpu = run.resources("H100:8", None, None), run.resources(None, None, None)
        with self.assertLogs(run.log, "INFO") as logs:
            run.show("sb-new", False, h100, Decimal("48.75"))
            run.show("sb-warm", True, cpu, Decimal("2.672"))
        self.assertEqual(
            [record.getMessage() for record in logs.records],
            [
                "sandbox sb-new (new): \033[31m$48.75/h\033[0m • H100 × 8 • 64 cores • 336 GiB",
                "sandbox sb-warm (warm): \033[31m$2.67/h\033[0m • no GPU • 8 cores • 64 GiB",
            ],
        )

    def test_runs_on(self) -> None:
        cuda13 = "7.5;8.0;8.6;9.0;10.0;12.0+PTX"
        cuda12 = "5.0;6.0;7.0;7.5;8.0;8.6;9.0"
        for name, gpu in run.GPUS.items():
            with self.subTest(gpu=name):
                blackwell = gpu.capability >= (10, 0)
                self.assertTrue(run.runs_on(gpu.capability, cuda13))
                self.assertEqual(run.runs_on(gpu.capability, cuda12), not blackwell)
        self.assertFalse(run.runs_on((10, 0), "9.0"))
        self.assertTrue(run.runs_on((10, 0), "9.0+PTX"))  # the driver compiles PTX
        self.assertTrue(run.runs_on((8, 9), "7.5 8.6"))  # CI separates with spaces
        self.assertTrue(run.runs_on((10, 0), "Hopper"))  # not judged
        with exits(self, "can't run on B200:8"):
            run.check_archs("B200:8", cuda12)
        run.check_archs(None, cuda12)
        for name, gpu in run.GPUS.items():
            with self.subTest(build_arch=name):
                self.assertTrue(run.runs_on(gpu.capability, run.build_arch(name)))
        self.assertEqual(run.build_arch("L4:2"), "8.9")
        self.assertEqual(run.build_arch("H100!"), "9.0")
        self.assertEqual(run.build_arch("B300"), "10.0")


@unittest.skipUnless(HAS_MODAL, "needs modal")
class TestBuild(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_ci_image_name(self) -> None:
        names = [
            "pytorch-linux-jammy-cuda12.6-cudnn9-py3.11-gcc11",
            "pytorch-linux-jammy-cuda13.2-cudnn9-py3-gcc11",
            "pytorch-linux-jammy-cuda13.2-cudnn9-py3-gcc11-inductor-benchmarks",
            "pytorch-linux-jammy-cuda13.2-cudnn9-py3.12-gcc11",
            "pytorch-linux-jammy-cuda13.4-cudnn9-py3.11-clang20",
        ]
        found = build.CI_IMAGE_NAME.findall(",\n".join(names) + ",")
        self.assertEqual(found, [(names[0], "12.6"), (names[1], "13.2")])

    def test_ci_python(self) -> None:
        script = (
            "  pytorch-linux-jammy-cuda13.2-cudnn9-py3-gcc11)\n"
            "    CUDA_VERSION=13.2.2\n"
            "    ANACONDA_PYTHON_VERSION=3.11\n"
            "    ;;\n"
            "  pytorch-linux-jammy-cuda13.2-cudnn9-py3.12-gcc11)\n"
            "    ANACONDA_PYTHON_VERSION=3.12\n"
            "    ;;\n"
        )
        name = "pytorch-linux-jammy-cuda13.2-cudnn9-py3-gcc11"
        self.assertEqual(build.ci_python(script, name), "3.11")
        with exits(self, "no Python"):
            build.ci_python(script, name.replace("13.2", "12.8"))

    def test_default_config(self) -> None:
        self.assertEqual(build.default_config("13.2", None), {"USE_CUDA": "0"})
        self.assertEqual(
            build.default_config("13.2", "H100"),
            {"USE_FBGEMM": "0", "TORCH_CUDA_ARCH_LIST": "9.0"},
        )
        self.assertEqual(
            build.default_config("12.6", "L4"), {"TORCH_CUDA_ARCH_LIST": "8.9"}
        )
        with mock.patch.object(build, "official_archs", return_value="8.0;9.0"):
            self.assertEqual(
                build.default_config("13.2", None, {"USE_CUDA": "1"}),
                {
                    "USE_CUDA": "1",
                    "TORCH_CUDA_ARCH_LIST": "8.0;9.0",
                    "USE_FBGEMM": "0",
                },
            )
            self.assertEqual(
                build.default_config("12.6", None, {"TORCH_CUDA_ARCH_LIST": "9.0"}),
                {"USE_CUDA": "1", "TORCH_CUDA_ARCH_LIST": "8.0;9.0"},
            )

    def test_build(self) -> None:
        def built(seconds: float = 10.0, **how: Any) -> tuple[Any, Any, list[str]]:
            """Build on a stand-in for Modal's builder, which is there for so long.
            Returns what build() does, Modal's stand-in, and the builder's scripts."""
            builder = mock.MagicMock()
            builder.exec.return_value.stdout = []
            builder.exec.return_value.wait.return_value = 0
            builder.snapshot_filesystem.return_value.object_id = "im-1"
            # The builder bills from when Modal is asked for it until it is gone
            ticks = [10.0, 10.0 + seconds]
            clock = mock.patch.object(build.time, "monotonic", side_effect=ticks)
            with tempfile.TemporaryDirectory() as tmp, clock:
                bundle, inputs = Path(tmp) / "build.bundle", Path(tmp) / "inputs"
                with mock.patch.object(build, "modal") as modal:
                    modal.Sandbox.create.return_value = builder
                    image = build.build(None, bundle, {}, inputs, **how)
            ran = builder.exec.call_args_list
            return image, modal, [c.args[2] for c in ran if c.args[0] == "bash"]

        changes = {"aten/src/ATen/Foo.cpp": "M"}
        image, modal, scripts = built(180.0, clone=False, changes=changes)
        usage = build.Usage(180.0 * build.INCR_CORES, 180.0 * build.INCR_GIB)
        self.assertEqual(image, ("im-1", usage))
        builder = modal.Sandbox.create.return_value
        builder.terminate.assert_called_once()
        # Builders have an app of their own, and each says whose it is
        modal.App.lookup.assert_called_once_with("ramjet-build", create_if_missing=True)
        asked = modal.Sandbox.create.call_args.kwargs
        self.assertEqual(asked["tags"], {"user": getpass.getuser()})
        self.assertEqual(asked["cpu"], (build.INCR_CORES, run.MAX_CORES))
        self.assertEqual(asked["memory"], (build.INCR_GIB * 1024, run.MAX_GIB * 1024))
        # An incremental build of a C++ edit skips the steps that it can't change.
        # Its checkout cleans third_party and CMake's cache only if .gitmodules changed
        guard = 'git diff --quiet "$prev" HEAD -- .gitmodules'
        cleaned = "git clean -q -ffd third_party && rm -f build/CMakeCache.txt"
        checkout = next(script for script in scripts if "git checkout" in script)
        self.assertTrue(guard in checkout and cleaned in checkout, checkout)
        skipped = ["submodule update", "requirements-build.txt", "install_triton_wheel"]
        skipped += ["build_stage2.py", "compileall"]
        self.assertEqual([step for step in skipped if step in "\n".join(scripts)], [])
        self.assertIn("pip install -e .", "\n".join(scripts))
        # /ccache is flushed before the builder ends
        self.assertIn(mock.call("sync", build.CACHE_MOUNT), builder.exec.call_args_list)
        # A build from the workspace's base, whose changes are unknown, has the
        # same guard, and updates the submodules
        scripts = built(clone=False, changes=None)[2]
        checkout = next(script for script in scripts if "git checkout" in script)
        self.assertIn(guard, checkout)
        self.assertIn("submodule update", "\n".join(scripts))
        # A cold build's clone has nothing to clean
        self.assertNotIn("git clean", "\n".join(built(clone=True)[2]))

    def test_read_vm_stats(self) -> None:
        scripts: list[str] = []
        python = {"capture_output": True, "text": True, "check": True}

        def exec_here(*args: str) -> Any:
            """Stands in for the builder's exec: its Python is this one."""
            scripts.append(args[2])
            ran = subprocess.run([sys.executable, "-c", args[2]], **python)
            return mock.Mock(stdout=[ran.stdout], wait=mock.Mock(return_value=0))

        cpu_seconds, gib = build._read_vm_stats(mock.Mock(exec=exec_here))
        if Path("/proc/stat").exists():
            self.assertGreater(cpu_seconds, 0.0)
        if Path("/proc/meminfo").exists():
            self.assertGreater(gib, 0.0)
        # The memory is the most that the builder's cgroup used, as v2 says it, else
        # v1: without either, all that the VM has
        peak = "/sys/fs/cgroup/memory.peak"
        old = "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"
        vm = {"/proc/stat": "cpu 100 0 50 1000 10 0 0 0 0 0\n"}
        vm["/proc/meminfo"] = "MemTotal:       4194304 kB\nMemFree: 0 kB\n"
        used = {peak: str(12 * 1024**3), old: str(8 * 1024**3)}
        for cgroup, expected in [(used, 12.0), ({old: used[old]}, 8.0), ({}, 4.0)]:
            opened = f"import builtins, io\nfiles = {vm | cgroup!r}\n"
            opened += "builtins.open = lambda path: io.StringIO(files[path])\n"
            ran = subprocess.run([sys.executable, "-c", opened + scripts[0]], **python)
            self.assertEqual(float(ran.stdout.split()[1]), expected)

    def test_build_terminates_on_second_interrupt(self) -> None:
        builder = mock.MagicMock()
        builder.filesystem.copy_from_local.side_effect = KeyboardInterrupt
        builder.exec.return_value.wait.side_effect = KeyboardInterrupt
        with tempfile.TemporaryDirectory() as tmp:
            bundle, inputs = Path(tmp) / "build.bundle", Path(tmp) / "inputs"
            with mock.patch.object(build, "modal") as modal:
                modal.Sandbox.create.return_value = builder
                with self.assertRaises(KeyboardInterrupt):
                    build.build(None, bundle, {}, inputs, clone=False)
        builder.terminate.assert_called_once()


@unittest.skipUnless(HAS_MODAL, "needs modal")
class TestCli(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_stress(self) -> None:
        image = lineage.Build("im-1", "base", 0)
        usage = build.Usage()
        built = image, usage, "ci:a"
        user = {"DEBUG": "1", "USE_CUDA": "0", "TORCH_CUDA_ARCH_LIST": "7.5"}
        self.addCleanup(cli.log.setLevel, cli.log.level)
        with (
            mock.patch.object(sys, "argv", ["ramjet", "--build-force", "stress"]),
            mock.patch.object(cli, "setup_logger"),
            mock.patch.object(cli.modal, "Workspace") as workspace,
            mock.patch.object(cli.stress, "benchmark", return_value=7) as benchmark,
            mock.patch.object(cli, "image_for", return_value=built) as build_image,
            mock.patch.dict(os.environ, user),
        ):
            self.assertEqual(cli.main(), 7)
            workspace.from_context.assert_not_called()
            build_image.assert_not_called()
            options, prepare = benchmark.call_args.args
            args = "snapshot", Path("ramjet")
            config, timing = cli._build_configs(options.build_cuda, "L4", {})
            result = prepare(*args, run.Resources("L4", 4, 16384))
            self.assertEqual(result, (image, usage, lineage.key("ci:a", timing)))
            build_image.assert_called_once_with(
                *args, options.build_cuda, None, config, True
            )

    def test_related_gpu_build_configs(self) -> None:
        l4, timing = cli._build_configs("13.2", "L4", {})
        t4, related = cli._build_configs("13.2", "T4", {})
        self.assertNotEqual(lineage.key("ci:a", l4), lineage.key("ci:a", t4))
        self.assertEqual(timing, {"USE_FBGEMM": "0"})
        self.assertEqual(timing, related)
        # Even an explicit request for the default arch stays in the timing key.
        arch = {"TORCH_CUDA_ARCH_LIST": "8.9"}
        self.assertEqual(cli._build_configs("13.2", "L4", arch), (l4, l4))
        _, debug = cli._build_configs("13.2", "L4", {"DEBUG": "1"})
        self.assertEqual(debug, {**timing, "DEBUG": "1"})
        cpu, timings = cli._build_configs("13.2", None, {"USE_CUDA": "1"})
        self.assertEqual(cpu, timings)

    def test_parse_args(self) -> None:
        def parse(*argv: str) -> tuple[object, ...]:
            options, command = cli.parse_args(list(argv))
            return (*vars(options).values(), command)  # in the order they're added

        cudas, stable = list(build.ci_images()), build.stable_cuda()
        pythons = build.python_versions()
        self.assertIn(stable, cudas)
        defaults = (None, None, stable, False, None, "info")  # every option but --gpu
        self.assertEqual(parse("run", "ls"), (None, *defaults, "run", ["ls"]))
        command = ["pytest", "test/test_nn.py", "-k", "linear or conv"]
        argv = ["--gpu", "H100", "run", *command]
        self.assertEqual(parse(*argv), ("H100", *defaults, "run", command))
        cuda, python = f"--build-cuda={cudas[-1]}", f"--python-version={pythons[-1]}"
        options = ["--cpu=16", "--memory=131072", cuda, "--build-force", python]
        options += ["--log-level=debug"]
        argv = ["--gpu=b200+:8", *options, "run", "nvidia-smi"]  # in any case
        expected = ("B200+:8", 16, 131072, cudas[-1], True, pythons[-1], "debug", "run")
        self.assertEqual(parse(*argv), (*expected, argv[-1:]))
        # What follows run is the command's, its options and its --s too
        command = ["a", "--gpu", "L4", "-h", "--", "b", "--", "test"]
        self.assertEqual(parse("run", *command), (None, *defaults, "run", command))
        argv = ["run", "--", "a", "--", "b"]  # a -- right after run is not
        self.assertEqual(parse(*argv), (None, *defaults, "run", ["a", "--", "b"]))
        # test: its own options and the paths, then pytest's arguments after --
        paths = ["test/dynamo", "test/test_nn.py::TestNN"]
        listing = ("test", True, None, False, paths)
        argv = ["--gpu", "L4", "test", "--list", *paths]
        self.assertEqual(parse(*argv), ("L4", *defaults, *listing, []))
        argv = ["test", *paths, "--list", "--", "-k", "linear", "--", "-x"]
        pytest_args = ["-k", "linear", "--", "-x"]
        self.assertEqual(parse(*argv), (None, *defaults, *listing, pytest_args))
        running = ("test", False, None, False, paths)  # without --list, test runs them
        self.assertEqual(parse("test", *paths), (None, *defaults, *running, []))
        capped = ("test", False, 10, False, paths)
        self.assertEqual(
            parse("test", "--max-containers", "10", *paths),
            (None, *defaults, *capped, []),
        )
        for unbounded in (0, -1):
            with self.subTest(max_containers=unbounded):
                self.assertEqual(
                    parse("test", "--max-containers", str(unbounded), *paths),
                    (None, *defaults, "test", False, unbounded, False, paths, []),
                )
        no_periodic = ("test", False, None, True, paths)
        self.assertEqual(
            parse("test", "--no-periodic", *paths),
            (None, *defaults, *no_periodic, []),
        )
        self.assertEqual(parse("stress"), (None, *defaults, "stress", 4, []))
        self.assertEqual(
            parse("stress", "--round", "1"), (None, *defaults, "stress", 1, [])
        )
        tail = (*defaults[2:], "stress", 4, [])
        self.assertEqual(parse("--cpu", "32", "stress"), (None, 32, None, *tail))
        self.assertEqual(parse("--memory=65536", "stress"), (None, None, 65536, *tail))
        self.assertEqual(parse("--gpu=L4", "stress"), ("L4", None, None, *tail))
        argv = ["--gpu=a10", "--cpu=16", "--memory=32768", "stress"]
        self.assertEqual(parse(*argv), ("A10", 16, 32768, *tail))
        bad = [
            ["run"],  # no command
            ["--gpu", "L4", "run", "--"],
            ["ls"],  # the command follows run
            ["run", "--gpu", "L4", "ls"],  # --gpu goes before run
            ["--gpu", "run", "ls"],
            ["--gpu", "Z100", "run", "ls"],
            ["--gpu", "A10:5", "run", "ls"],  # A10s go up to 4
            ["--cpu=3", "run", "ls"],
            ["--memory=1000", "run", "ls"],
            ["--build-cuda=9.9", "run", "ls"],
            ["--python-version=3.9", "run", "ls"],
            ["--log-level=dev", "run", "ls"],
            ["test", "--list"],  # no paths
            ["test"],
            ["test", "--gpu", "L4", "--list", "test/dynamo"],  # --gpu goes before test
            ["test/dynamo"],
            ["--gpu", "H100", "stress"],
            ["--gpu", "A10:2", "stress"],
            ["stress", "--round", "0"],
            ["stress", "--round", "-1"],
            ["stress", "--round", "1.5"],
            ["stress", "test/test_nn.py"],
            ["stress", "--", "-k", "linear"],
        ]
        for argv in bad:
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                parse(*argv)
        # Without a subcommand, the help on stderr
        for argv in [[], ["--gpu", "L4"], ["--", "ls"]]:
            said = io.StringIO()
            with self.subTest(argv=argv), contextlib.redirect_stderr(said):
                with self.assertRaises(SystemExit) as stop:
                    parse(*argv)
                self.assertEqual(stop.exception.code, 2)
                self.assertIn("subcommands:", said.getvalue())


class TestLogger(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_lines(self) -> None:
        log, level, written = logger.log, logger.log.level, io.StringIO()
        log.addHandler(logger._HANDLER)
        self.addCleanup(log.removeHandler, logger._HANDLER)
        self.addCleanup(log.setLevel, level)
        log.setLevel("INFO")
        previous = logger._HANDLER.stream
        # A terminal shows the log: the line that asks for it rings its bell
        with mock.patch.object(logger.sys, "stderr") as stderr:
            self.assertIs(logger.terminal(), stderr)
            with logger.through(written):
                log.info("5 tests: %s", logger.bold("1 failed"), extra=logger.RING)
                log.info("4 passed", extra=logger.CONTINUED)
                log.info("/tmp/kept", extra={**logger.CONTINUED, "margin": "Logs"})
                log.info("as it is", extra=logger.VERBATIM)
            stderr.isatty.return_value = False
            self.assertIsNone(logger.terminal())
        rung, under, named, verbatim = written.getvalue().splitlines()
        start = r"^\aramjet \d\d:\d\d:\d\d  info "
        self.assertRegex(plain(rung), start + "5 tests: 1 failed$")
        self.assertIn("\033[1m1 failed\033[0m", rung)
        self.assertEqual(logger.MARGIN, len(plain(rung)) - len("\a5 tests: 1 failed"))
        self.assertEqual(under, " " * logger.MARGIN + "4 passed")
        # A row's name ends where the level does
        self.assertEqual(plain(named), " " * (logger.MARGIN - 5) + "Logs /tmp/kept")
        self.assertIn("\033[2mLogs\033[0m", named)
        self.assertEqual(verbatim, "as it is")
        # through() restores the handler's prior stream; no terminal shows a log
        # that is not set up or that stops at warnings
        self.assertIs(logger._HANDLER.stream, previous)
        with mock.patch.object(logger.sys, "stderr"):
            log.setLevel("WARNING")
            self.assertIsNone(logger.terminal())
            log.setLevel("INFO")
            log.removeHandler(logger._HANDLER)
            self.assertIsNone(logger.terminal())


@skipIfWindows(msg="ramjet runs on Linux and macOS")
@unittest.skipIf(IS_SANDCASTLE, "Skipping because doesn't work on sandcastle")
@skipIfTorchDynamo("test runner integration does not need Dynamo coverage")
@unittest.skipIf(
    TEST_WITH_CROSSREF, "test runner integration does not need crossref coverage"
)
class TestPytestIntegration(TestCase):
    """Tests for the small non-ramjet hooks ramjet relies on (runs in CI without modal)."""

    hw_classification = HardwareClassification.GENERIC

    def test_nodeid_file_plugin(self) -> None:
        import pytest

        sys.path.insert(0, str(REPO_ROOT / "test"))
        try:
            import conftest
        finally:
            sys.path.remove(str(REPO_ROOT / "test"))
        with tempfile.TemporaryDirectory() as tmp:
            ids = Path(tmp, "ids")
            ids.write_text("test/test_a.py::T::test_x\n")
            plugin = conftest.NodeidFilePlugin(str(ids))
            # Empty collection (e.g. backend-guarded suite) exits 5 cleanly
            items: list[Any] = []
            plugin.pytest_collection_modifyitems(mock.Mock(), items)
            self.assertEqual(items, [])
            # Non-empty collection with no match still fails loudly
            other = mock.Mock(nodeid="test/test_a.py::T::test_other")
            with self.assertRaises(pytest.UsageError):
                plugin.pytest_collection_modifyitems(mock.Mock(), [other])
            # JSON array format preserves nodeids containing embedded newlines
            multiline = "test/test_a.py::T::test_line1\nline2"
            ids.write_text(json.dumps([multiline]))
            json_plugin = conftest.NodeidFilePlugin(str(ids))
            hit = mock.Mock(nodeid=multiline)
            picked = [hit, other]
            json_plugin.pytest_collection_modifyitems(mock.Mock(), picked)
            self.assertEqual(picked, [hit])
            # Malformed JSON and non-string entries raise UsageError
            for bad in ("[truncated", json.dumps([123])):
                ids.write_text(bad)
                with self.assertRaises(pytest.UsageError):
                    conftest.NodeidFilePlugin(str(ids))

    def test_pytest_single_test_append_with_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ran_log = Path(tmp, "ran.txt")
            Path(tmp, "conftest.py").write_text(
                "def pytest_addoption(parser):\n"
                "    parser.addoption('--use-main-module', action='store_true')\n"
            )
            suite = Path(tmp, "test_multi_single.py")
            suite.write_text(
                "from pathlib import Path\n"
                "from torch.testing._internal.common_utils import run_tests, TestCase\n"
                f"LOG = Path({str(ran_log)!r})\n"
                "class T(TestCase):\n"
                "    def test_a(self):\n"
                "        with open(LOG, 'a') as f: f.write('a\\n')\n"
                "    def test_b(self):\n"
                "        with open(LOG, 'a') as f: f.write('b\\n')\n"
                "    def test_c(self):\n"
                "        with open(LOG, 'a') as f: f.write('c\\n')\n"
                "if __name__ == '__main__':\n"
                "    run_tests()\n"
            )
            env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("PYTEST_ADDOPTS", "CI")
                and not k.startswith("PYTORCH_TEST_")
            }
            cmd = [
                sys.executable,
                str(suite),
                "--use-pytest",
                "--subprocess",
                "--pytest-single-test",
                f"{suite}::T::test_a",
                "--pytest-single-test",
                f"{suite}::T::test_c",
                "-p",
                "no:xdist",
                "-p",
                "no:cacheprovider",
            ]
            done = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertEqual(ran_log.read_text().splitlines(), ["a", "c"])

    def test_run_tests_skips_parallel_pool_when_empty(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "test"))
        try:
            import run_test
        finally:
            sys.path.remove(str(REPO_ROOT / "test"))
        opts = types.SimpleNamespace(
            pytest_xdist_workers=None,
            multigpu_filter=None,
            multigpu_min_gpus=0,
            cpp=False,
            upload_artifacts_while_running=False,
            continue_through_error=True,
            additional_args=[],
        )
        selected = [run_test.ShardedTest("test_dummy", 1, 1)]
        with (
            mock.patch.dict(os.environ, {"PYTORCH_TEST_RUN_EVERYTHING_IN_SERIAL": "1"}),
            mock.patch.object(run_test, "run_test_module", return_value=None) as run_m,
            mock.patch.object(run_test, "get_context") as get_ctx,
        ):
            run_test.run_tests(selected, str(REPO_ROOT / "test"), opts, [])
        run_m.assert_called_once()
        get_ctx.assert_not_called()

    def test_torchci_inflight_and_run_record_schema(self) -> None:
        from torch.testing._internal.torchci import plugin, report

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            reports_dir = tmp_path / "reports"
            reports_dir.mkdir()
            rpt_path = reports_dir / "test_a-11111111.report.jsonl"
            cache_dir = tmp_path / ".pytest_cache/v/cache/stepcurrent/test_a_key"
            cache_dir.mkdir(parents=True)
            inflight_file = cache_dir / plugin._INFLIGHT_FILE

            class _FakeCache:
                def set(self, key: str, value: Any) -> None:
                    inflight_file.write_text(json.dumps(value))

            tid = report.TestId(
                "test/test_a.py", "TestA", "test_hang", "python", "test_hang"
            )
            writer = plugin.ReportWriter(str(rpt_path), "11111111")
            with open(rpt_path, "w", encoding="utf-8", newline="\n") as report_f:
                writer.file = report_f
                report_f.write(json.dumps({"type": "report"}) + "\n")
                report_f.flush()
                writer.cache = _FakeCache()  # type: ignore[assignment]
                writer.inflight_key = "cache/stepcurrent/test_a_key/report_inflight"
                writer.tests["test/test_a.py::TestA::test_hang"] = tid
                writer.pytest_runtest_logstart("test/test_a.py::TestA::test_hang")
                report_f.flush()

            flight = json.loads(inflight_file.read_text())
            fields = {"path", "report_size", "test", "rerun_number", "started_at"}
            self.assertEqual(set(flight), fields)
            self.assertEqual(flight["path"], str(rpt_path))
            self.assertEqual(flight["report_size"], rpt_path.stat().st_size)
            identity = {"file", "suite", "case_name", "language", "declared_case_name"}
            self.assertEqual(set(flight["test"]), identity)
            ref = report.run_record(
                tid, 0, "timed_out", 10.0, 20.0, "timed out after 10s"
            )
            # Guard upstream schema drift even in CI where modal is not installed
            self.assertEqual(report.SCHEMA_VERSION, "1.0")
            keys = "type schema_version id file suite case_name language"
            keys += " declared_case_name rerun_number outcome outcome_summary"
            keys += " started_at ended_at properties"
            self.assertEqual(list(ref), keys.split())
            if HAS_MODAL:
                out_log = tmp_path / "out.log"
                out_log.write_text(
                    "Running test_a 1/1 ... [2026-11-11 17:04:43][1.0]\n"
                )
                names = {("test/test_a.py", "TestA", "test_hang"): "test_a"}
                with mock.patch.object(worker, "ROOT", str(tmp_path)):
                    watch = worker.Watch(reports_dir, out_log, names)
                    watch.look()
                    active = watch.active_inflight()
                # A report that is gone by the time it is read has no news
                self.assertEqual(watch.fresh(reports_dir / "gone.jsonl"), [])
                if active is None:
                    raise AssertionError("expected active inflight")
                self.assertEqual(active[0], inflight_file)
                self.assertEqual(active[2], ("test/test_a.py", "TestA", "test_hang"))
                ok = worker._append_timeout_run(active[0], active[1], "10s")
                self.assertTrue(ok)
                self.assertFalse(inflight_file.exists())
                appended = json.loads(rpt_path.read_text().splitlines()[-1])
                self.assertEqual(list(appended), list(ref))
                self.assertEqual(
                    {k: type(v) for k, v in appended.items()},
                    {k: type(v) for k, v in ref.items()},
                )
                self.assertEqual(appended["outcome"], "timed_out")
                self.assertEqual(appended["outcome_summary"], "timed out after 10s")


@skipIfWindows(msg="ramjet runs on Linux and macOS")
@unittest.skipUnless(HAS_MODAL, "needs modal")
@instantiate_parametrized_tests
class TestTest(TestCase):
    hw_classification = HardwareClassification.GENERIC
    THIS = "tools/ramjet/test_ramjet"  # this file, as run_test.py names it

    def setUp(self) -> None:
        super().setUp()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(REPO_ROOT)
        common.repo_root.cache_clear()
        self.addCleanup(common.repo_root.cache_clear)

    def test_names(self) -> None:
        file_id = f"test/{self.THIS}.py"
        self.assertEqual(test.names([file_id]), {self.THIS: [file_id]})
        files = {
            self.THIS,
            "tools/ramjet/test_stress",
            "tools/ramjet/test_times",
            "tools/ramjet/test_timing_store",
            "tools/ramjet/test_worker_sample",
        }
        self.assertEqual(
            test.names(["test/tools/ramjet"]), {f: [f"test/{f}.py"] for f in files}
        )
        node_id = f"{file_id}::TestCli::test_parse_args"
        both = [node_id, file_id]
        self.assertEqual(test.names(both), {self.THIS: both})
        os.chdir("test/tools")  # paths are from where you are
        self.assertEqual(test.names(["ramjet/test_ramjet.py"]), {self.THIS: [file_id]})
        os.chdir(REPO_ROOT)
        everything = test.names(["test"])
        self.assertIn(self.THIS, everything)
        self.assertIn("test_torch", everything)
        # run_test.py also knows names that are not test files, such as doctests
        no_file = [n for n in everything if not Path(f"test/{n}.py").is_file()]
        self.assertEqual(no_file, [])
        bad = [
            "test/fx",  # run by test_fx.py, not on their own
            "test/fx/test_common_passes.py",
            "test/missing.py",
            "test/tools/ramjet::TestCli",  # a node id names a file
            "tools/ramjet",  # not under test/
        ]
        for path in bad:
            with self.subTest(path=path), exits(self, f"run pytest {path}"):
                test.names([path])
        # The files that only a directory names: one that is named too is not
        # its directory's, whereas a node id in it changes nothing
        directory = "test/tools/ramjet"
        asked = [([directory], files), ([directory, node_id], files)]
        asked += [([file_id], set()), ([directory, file_id], files - {self.THIS})]
        for paths, named in asked:
            self.assertEqual(test.directory_files(paths), named)

    def test_collect(self) -> None:
        rules: dict[str, Any] = {}
        real, queues = worker.allows, mock.patch.object(worker.modal, "Queue")

        def allows() -> dict[str, Any]:
            """How run_test.py runs files here, as if it ran one that is not there."""
            rules.update(real())
            return {**rules, "runs": [*rules["runs"], "tools/ramjet/missing"]}

        with tempfile.NamedTemporaryFile() as nothing, queues as queue:
            # No file changed or deleted
            here = {"ROOT": str(REPO_ROOT), "CHANGES": nothing.name, "allows": allows}
            with mock.patch.multiple(worker, DELETED=nothing.name, **here):
                started = worker.Worker()
                started.sync()
                # This file, launched as run_test.py launches it, one not there, and
                # one that run_test.py doesn't run here, which is not launched
                three = [self.THIS, "tools/ramjet/missing", "tools/ramjet/unrun"]
                args = ["-k", "test_names", "-v"]
                collected, missing, unrun = started.collect(three, args, "qu-1")
                done = told(queue)
                # More than it lists at once: by forks of one process, and the file
                # that fails there by a process of its own after all
                with mock.patch.object(worker, "AT_ONCE", 1):
                    forked, failed, _ = started.collect(three, args, "qu-1")
                # One that can't say how far it is collects all the same
                queue.from_id.return_value.put.side_effect = ConnectionError("no queue")
                with mock.patch.object(worker, "COLLECT_SECONDS", 0.01):
                    (slow,) = started.collect([self.THIS], [], "qu-1")
        queue.from_id.assert_called_with("qu-1")
        ids = [f"test/{self.THIS}.py::TestTest::test_names"]
        self.assertEqual((collected["ids"], collected["error"]), (ids, ""))
        self.assertEqual((collected["serial"], collected["alone"]), ([], False))
        self.assertGreater(collected["seconds"], 0)
        # On the queue: each file, as it is done
        self.assertEqual(done, [three[2], *three[:2]])
        self.assertEqual((unrun["ids"], unrun["error"], unrun["seconds"]), ([], "", 0))
        runs = [file["runs"] for file in (collected, missing, unrun)]
        self.assertEqual(runs, [True, True, False])
        took = {"seconds": forked["seconds"]}
        self.assertEqual(forked, {**collected, **took, "forked": True})
        self.assertEqual(failed, {**missing, "seconds": failed["seconds"]})
        self.assertEqual(missing["ids"], [])
        self.assertIn("missing.py", missing["error"])
        gave_up = ([], "still collecting after 0.01 s")
        self.assertEqual((slow["ids"], slow["error"]), gave_up)
        # run_test.py says which files have each test run in a process of its own,
        # and which run once for each backend
        sub = "distributed/test_c10d_common"
        self.assertLessEqual({sub, "test_cuda_primary_ctx"}, set(rules["subproc"]))
        answers = [started.answer(name, ("", ""), "", 0.0) for name in (sub, self.THIS)]
        self.assertEqual([answer["subproc"] for answer in answers], [True, False])
        spawn = "distributed/test_distributed_spawn"
        quantization = "distributed/algorithms/quantization/test_quantization"
        self.assertLessEqual({spawn, quantization}, rules["distributed"].keys())

    def test_answer(self) -> None:
        started, two = worker.Worker(), ["distributed/a", "distributed/b"]
        backends = [{"BACKEND": name, "WORLD_SIZE": "2"} for name in ("nccl", "gloo")]
        rules = {"alone": [], "runs": ["test_ml", *two], "subproc": []}
        started.allows = {**rules, "distributed": dict.fromkeys(two, backends)}
        # What the plugin writes keeps the newlines of an id: if it can't be read,
        # the file has no tests
        test_id, serial = (f"test/test_ml.py::T::test_{case}\nb" for case in "as")
        wrote = f"{test_id}\n", json.dumps({"ids": [test_id], "serial": [serial]})
        found = started.answer("test_ml", wrote, "", 0.0)
        self.assertEqual((found["ids"], found["serial"]), ([test_id], [serial]))
        found = started.answer("test_ml", ("", "{truncated"), "", 0.0)
        self.assertEqual((found["ids"], found["serial"]), ([], []))
        self.assertIn("unreadable", found["error"])
        # A file that runs once for each backend is collected for each, by a process
        # of its own with the backend's variables: its tests are those of them all.
        # More such files than are collected at once are not for forks either
        seen: list[str] = []

        def collected(name: str, args: Any, targets: Any, unset: Any, env: Any) -> Any:
            """Stands in for the process: a test of both backends, and one of its
            own, which gloo's marks serial."""
            made = sorted(p.name for p in Path(env["TEMP_DIR"]).iterdir() if p.is_dir())
            self.assertEqual(made, ["barrier", "test_dir"])
            backend = env["BACKEND"]
            seen.append(backend)
            case = f"test/{name}.py::T::test_"
            own = f"{case}{backend}\n"
            return 0, (f"{case}both\n{own}", own if backend == "gloo" else ""), ""

        patched = mock.patch.object(started, "_run_collect", side_effect=collected)
        with patched, mock.patch.object(started, "fork") as fork:
            with mock.patch.object(worker, "AT_ONCE", 1):
                found = list(started.files(two, []))
        fork.assert_not_called()
        self.assertEqual(seen, ["nccl", "gloo"] * 2)
        cases = ("both", "nccl", "gloo")
        for name, file in zip(two, found):
            ids = [f"test/{name}.py::T::test_{case}" for case in cases]
            tests = file["ids"], file["serial"], file["error"]
            self.assertEqual(tests, (ids, ids[2:], ""))

    def test_fork(self) -> None:
        # Stand-ins for test files in a container's /pytorch: most lead with
        # common_utils, which collect.py then imports before it forks them
        leading = "import torch.testing._internal.common_utils\n"
        files = {
            "test_env": ENV,
            "test_how": HOW,
            "test_quiet": leading,
            "test_same": leading,
            "test_signal": "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n",
            "test_slow": f"{HOW}import time\ntime.sleep(600)\n",
        }
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        (root / "test").mkdir()
        (root / "nothing").touch()  # changed or deleted
        (root / "dies.py").write_text("raise SystemExit(1)\n")
        for name, text in files.items():
            (root / f"test/{name}.py").write_text(text)
        here = {"ROOT": str(root), "CHANGES": str(root / "nothing")}
        allows = {"alone": ["test_quiet"], "runs": list(files)}
        allows |= {"subproc": [], "distributed": {}}
        for patcher in [
            mock.patch.multiple(worker, DELETED=str(root / "nothing"), **here),
            mock.patch.object(worker, "allows", return_value=allows),
            mock.patch.object(worker, "AT_ONCE", 2),
        ]:
            patcher.start()
            self.addCleanup(patcher.stop)
        queue = mock.patch.object(worker.modal, "Queue").start()
        self.addCleanup(mock.patch.stopall)
        started = worker.Worker()
        started.sync()
        worker.allows.assert_not_called()  # which only collecting has a use for
        two = ["test_env", "test_how"]  # each by a process of its own
        usual = started.collect(two, [], "qu-1")
        told(queue)
        env, how, quiet, _, killed = started.collect(list(files)[:5], [], "qu-1")
        done = told(queue)
        # Done first: the files whose forks end, as they do, then the one that
        # fails in its fork, which a signal ends: it says nothing
        self.assertEqual(sorted(done[:4]), list(files)[:4])
        self.assertEqual(done[4], "test_signal")
        self.assertEqual(killed["error"], "python exited with -9")
        # A file is forked once collect.py has imported what the file leads with,
        # and no more: one that sets the environment first finds it read as it set it
        self.assertEqual(env["ids"], ["test/test_env.py::slow tests True"])
        said = "__main__ test_how.py --use-pytest test_how.py . True True"
        self.assertEqual(how["ids"], [f"test/test_how.py::{said}"])
        both = [{**file, "seconds": 0, "forked": False} for file in (env, how)]
        self.assertEqual(both, [{**file, "seconds": 0} for file in usual])
        self.assertTrue(env["forked"] and how["forked"])
        # A file that starts no pytest has no tests
        nothing = {"name": "test_quiet", "ids": [], "alone": True}
        self.assertEqual(quiet, {**how, **nothing, "seconds": quiet["seconds"]})
        # A second for each file: enough in a fork that has common_utils already.
        # The file that takes longer is ended, and then fails on its own too
        three = ["test_how", "test_slow", "test_quiet"]
        with mock.patch.object(worker, "COLLECT_SECONDS", 1):
            again, slow, _ = started.collect(three, [], "qu-1")
            done = told(queue)
            # If collect.py dies, each file is listed by a process of its own
            with mock.patch.object(worker, "FORKS", str(root / "dies.py")):
                alone = started.collect(three, [], "qu-1")
        self.assertEqual(done, [three[0], three[2], three[1]])
        self.assertEqual(again["ids"], how["ids"])
        self.assertEqual(slow["error"], "still collecting after 1 s")
        self.assertEqual([found["name"] for found in alone], three)
        self.assertEqual(alone[1]["error"], slow["error"])

    def test_leads(self) -> None:
        # What a file imports of torch before it does anything else, with the
        # packages: what it imports after a statement, or after a module beside it,
        # is not what it leads with
        texts = {
            "a.py": '"""Its docstring."""\nimport os, torch.nn as nn\nfrom torch import fx\n',
            "b.py": "# -*- coding: utf-8 -*-\nfrom torch.fx import (\n    Graph,\n)\nX = 1\nimport torch.nn\n",
            "c.py": "import numpy\nimport typing\nfrom a import nn\nimport torch\n",
            "d.py": "import os\nif os.name:\n    import torch\n",
            "e.py": "from . import a\nimport torch\n",
            "f.py": "not python\n",
        }
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "typing").mkdir()  # as test/typing, which is no package
            for name, text in texts.items():
                Path(tmp, name).write_text(text)
            paths = [f"{tmp}/{name}" for name in [*texts, "none.py"]]
            led = [sorted(collect.leads(path)) for path in paths]
            torch_nn, torch_fx = ["torch", "torch.nn"], ["torch", "torch.fx"]
            self.assertEqual(led, [torch_nn, torch_fx, [], [], [], [], []])
            # A module that needs CUDA to import is left to each file, as is one that
            # fails to import
            Path(tmp, "needs_cuda.py").write_text("import torch\ntorch.cuda.init()\n")
            with mock.patch.object(sys, "path", [tmp, *sys.path]):
                for name in ("needs_cuda", "no_such_module", "json"):
                    collect.bring(name)
        self.assertNotIn("needs_cuda", sys.modules)
        self.assertNotIn(collect.NVML_CHECK, os.environ)

    def test_serial(self) -> None:
        # pytest's plugin, as a container loads it to collect a file: it writes JSON
        # with the final collected ids (preserving embedded newlines) and the tests
        # marked @serialTest (including those that -k leaves out)
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "test_marked.py").write_text(
                MARKED
                + '\n\ndef _multiline(): ...\n_multiline.__name__ = "test_plain_a\\nb"\n'
                + 'globals()["test_plain_a\\nb"] = _multiline\n'
            )
            plugin = ["-p", worker.SERIAL, f"--ramjet-serial={tmp}/marked"]
            pytest = [sys.executable, "-m", "pytest", "--collect-only", "-q", tmp]
            output = {"capture_output": True, "text": True}
            collect = [*pytest, *plugin, "-k", "plain"]
            done = subprocess.run(collect, cwd=REPO_ROOT, **output)
            data = json.loads(Path(tmp, "marked").read_text())
        self.assertEqual(done.returncode, 0, done.stderr + done.stdout)
        self.assertEqual(
            data["ids"],
            ["test_marked.py::test_plain", "test_marked.py::test_plain_a\nb"],
        )
        both = ["test_marked.py::test_alone", "test_marked.py::TestClass::test_alone"]
        self.assertEqual(data["serial"], both)

    def test_ci_file_times(self) -> None:
        stats = {
            "default": {"default": {"a": 100, "b": 20, "c": -1, "outside": 600}},
            "linux-cuda-gcc": {"default": {"a": 40, "b": 60}},
            "linux-cuda-gcc-debug": {"default": {"a": 900}},
            "linux-cpu-gcc": {"default": {"a": 500, "b": 10}},
        }
        with mock.patch.object(test, "urlopen") as read:
            body = read.return_value.__enter__.return_value.read
            body.return_value = json.dumps(stats).encode()
            totals = test._ci_times(["a", "b", "c"])
            read.assert_called_once()
            self.assertEqual(totals[True], {"a": 100, "b": 60})
            self.assertEqual(totals[False], {"a": 500, "b": 20})
            read.side_effect = TimeoutError()
            self.assertEqual(test._ci_times(["a"]), {False: {}, True: {}})

    def test_prefetch_deadline(self) -> None:
        timings = test.RunTimes("cpu", {})
        with mock.patch.object(test.threading, "Thread") as thread:
            finish = test._prefetch(timings)
            with self.assertLogs(test.log, "DEBUG") as logs:
                finish()
        thread.return_value.join.assert_called_once_with(5)
        self.assertIn("without shared test timings", logs.output[-1])

    @parametrize("limit", [None, 0, 1])
    @parametrize("online", [True, False])
    def test_cold_compiler_file(self, limit: int | None, online: bool) -> None:
        name = "inductor/test_aot_inductor"
        ids = [f"test/{name}.py::T::test_{i}" for i in range(1146)]
        totals = {name: 2744} if online else {}
        found = test.Found(kept={name: ids}, ci_seconds=totals)
        resources = run.resources("L4", 4, 16384)
        shards, _ = test.plan(
            found, resources, 3, limit, test.RunTimes("empty", {}), {}, rate=Decimal(1)
        )
        self.assertCountEqual([nid for s in shards for nid in s.nodeids()], ids)
        # The 8,172 seconds in an L4 CI run would exceed one worker's limit.
        longest = max(s.size for s in shards) * 8172 / len(ids)
        self.assertLess(longest, worker.GIVE_UP_SECONDS)

    def test_timed(self) -> None:
        ids = [f"test/test_a.py::T::test_{n}" for n in range(7)]
        found = test.Found(kept={"test_a": ids}, serial={"test_a": {ids[-1]}})
        timings = test.RunTimes("cpu", {"test_a": times.digest("content")})
        pool = timings.group("test_a", "pool")
        exact = {times.digest(n): (i + 1) * 1000 for i, n in enumerate(ids[:4])}
        related = {times.digest(ids[0]): 6000, times.digest(ids[4]): 5000}
        for history, values in [(timings.history, exact), (timings.related, related)]:
            raw = times.encode(timings.profile, {pool: values})
            history.merge(json.loads(gzip.decompress(raw)))
        with self.assertLogs(test.log, "DEBUG") as logs:
            estimates = test.timed(found.kept, timings, found)
        # The file median is specific to this pool. Serial work remains cold.
        self.assertEqual(estimates["test_a"], list(zip(ids, [1, 2, 3, 4, 5, 3, 1.0])))
        self.assertIn("4 exact, 1 related GPU, 1 file median, 1 cold", logs.output[-1])
        timings.sources["test_a"] = times.digest("modified")
        self.assertEqual(
            test.timed(found.kept, timings, found)["test_a"],
            list(zip(ids, [1, 2, 3, 4] + [1.0] * 3)),
        )

    def test_timed_subprocess_and_slow(self) -> None:
        suite = "test/test_s.py::MySuiteCUDA::test_"
        huge, fast = f"{suite}huge", f"{suite}fast"
        tests = {"test_s": [huge, fast]}
        found = test.Found(kept=tests, starts={"test_s": 12.0})
        timings = measurements({huge: 600.0, fast: 2.0})
        timings.subproc.add("test_s")
        with mock.patch.object(
            test, "_load_slow_tests", return_value={"test_huge": ("MySuite",)}
        ):
            skipped = test.timed(tests, timings, found)
            timings.slow = True
            ran = test.timed(tests, timings, found)
        self.assertEqual(skipped, {"test_s": [(huge, 12.0), (fast, 14.0)]})
        self.assertEqual(ran, {"test_s": [(huge, 612.0), (fast, 14.0)]})

    @parametrize("hits", [0, 5])
    def test_cold_plan(self, hits: int) -> None:
        ids = [f"test/test_a.py::test_op[{i}]" for i in range(25399)]
        found = test.Found(kept={"test_a": ids}, ci_seconds={"test_a": 360})
        resources = run.resources("T4", 4, 16384)
        timings = measurements(dict.fromkeys(ids[:hits], 8.38))
        shards, cap = test.plan(found, resources, 2, None, timings, {}, rate=Decimal(1))
        self.assertCountEqual([nid for s in shards for nid in s.nodeids()], ids)
        workers = test.containers_needed(shards, cap, 2)
        self.assertGreater(workers, 1)
        self.assertLess(workers, 10)

    @parametrize("startup,expected", [(8, 3), (25, 1)])
    def test_cold_file_uses_idle_slots(self, startup: int, expected: int) -> None:
        ids = [f"test/x.py::T::test_{i}" for i in range(1200)]
        found = test.Found(
            kept={"x": ids}, starts={"x": startup}, ci_seconds={"x": 120}
        )
        resources = run.resources("L4", 4, 16384)
        shards, cap = test.plan(
            found, resources, 3, None, test.RunTimes("empty", {}), {}, rate=Decimal(1)
        )
        self.assertEqual(len(shards), expected)
        self.assertEqual(test.containers_needed(shards, cap, 3), 1)
        self.assertCountEqual([nid for s in shards for nid in s.nodeids()], ids)

    @parametrize("mode", ["slow", "fast", "outlier", "mixed", "partial", "lost"])
    def test_sample_plan(self, mode: str) -> None:
        ids = [f"test/x.py::Suite{i % 4}::test_{i}" for i in range(6200)]
        solo = "test/x.py::Serial::test_alone"
        found = test.Found(kept={"x": ids + [solo]}, serial={"x": {solo}})
        resources = run.resources("L4", 4, 16384)
        sampling = test.Sampling(3, Decimal(1))
        unset = ("PYTORCH_TESTING_DEVICE_ONLY_FOR",)
        old, cap = test.plan(
            found,
            resources,
            3,
            None,
            measurements({ids[0]: 4}),
            {},
            rate=sampling.rate,
            unset_env={"x": unset},
            sampling=sampling,
        )
        pilots = sampling.samples["x"]
        selected = [nid for n in pilots for nid in sampling.shards[n - 1].nodeids()]
        self.assertLessEqual(len(selected), test.SAMPLE_SIZE)
        self.assertNotIn(ids[0], selected)
        self.assertNotIn(solo, selected)
        self.assertEqual(len({worker.identity(nid)[1] for nid in selected}), 4)
        if mode == "partial":
            # One straggler, one missing process and several partial reports.
            sampling.seconds = {n: [4.0, 8.0] for n in pilots[:-1]}
            sampling.seconds[pilots[0]] = [120.0]
            self.assertTrue(sampling.ready(test.SAMPLE_DEADLINE, 0))
        elif mode != "lost":
            sampling.finished.update(pilots)
            sampling.seconds = {
                n: [0.5 if mode == "slow" else 0.01] * 10 for n in pilots
            }
            if mode == "outlier":
                for row in sampling.seconds.values():
                    row[0] = 8.0
            elif mode == "mixed":
                for row in sampling.seconds.values():
                    row[:3] = [3.0] * 3
            self.assertTrue(sampling.ready(4, 0))
        else:
            self.assertFalse(sampling.ready(4, 0))
            self.assertTrue(sampling.ready(test.SAMPLE_DEADLINE, 0))
        first = sampling.sent
        with self.assertLogs("ramjet", "DEBUG") as logs:
            sampling.advance(test.SAMPLE_DEADLINE, 0)
        self.assertFalse(sampling.pending)
        shards = sampling.shards
        self.assertEqual(sampling.sent, len(shards))
        tail = shards[first:]
        self.assertEqual(len(tail) > len(old), mode in ("slow", "mixed", "partial"))
        if mode == "partial":
            reported = f"{len(pilots) - 1}/{len(pilots)} processes reported"
            self.assertIn(reported, logs.output[0])
            work = sum(s.seconds - test.START_SECONDS for s in tail)
            self.assertEqual(work, 4.0 + 6.0 * (len(ids) - len(selected) - 1))
        self.assertCountEqual(
            [nid for s in shards for nid in s.nodeids()], ids + [solo]
        )
        self.assertTrue(all(s.unset_env == unset for s in shards))
        self.assertEqual([s.nodeids() for s in shards if s.pool == "solo"], [[solo]])

    def test_share_sample_budget(self) -> None:
        cases = {
            name: [f"test/{name}.py::T::test_{i}" for i in range(25400)]
            for name in ("a", "b")
        }
        found = test.Found(kept=cases, starts={"b": 32})
        sampling = test.Sampling(3, Decimal(1))
        test.plan(
            found,
            run.resources("L4", 4, 16384),
            3,
            None,
            test.RunTimes("empty", {}),
            {"direct": ["test/direct.py::test_x"]},
            rate=sampling.rate,
            sampling=sampling,
        )
        self.assertEqual(set(sampling.samples), set(cases))
        self.assertEqual(sampling.timeout, 52)
        chosen = [n for group in sampling.samples.values() for n in group]
        self.assertEqual(
            sum(sampling.shards[n - 1].size for n in chosen), test.SAMPLE_SIZE
        )
        for n in sampling.samples["a"]:
            sampling.seconds[n] = [0.4] * 9
        self.assertFalse(sampling.ready(1, 0))
        self.assertIsNone(sampling.deadline)
        for n in sampling.samples["b"]:
            sampling.seconds[n] = [0.01] * 9
        self.assertFalse(sampling.ready(15, 0))
        self.assertTrue(sampling.ready(25, 0))
        sampling.finished.update(chosen)
        first = sampling.sent
        sampling.advance(25, 0)
        expected = [nid for values in cases.values() for nid in values] + [
            "test/direct.py::test_x"
        ]
        self.assertCountEqual(
            [nid for s in sampling.shards for nid in s.nodeids()], expected
        )
        rest = sampling.shards[first:]
        self.assertGreater(
            sum("a" in s.tests for s in rest), sum("b" in s.tests for s in rest)
        )

    def test_sample_respects_dispatched_work(self) -> None:
        ids = [f"test/x.py::T::test_{i}" for i in range(6200)]
        sampling = test.Sampling(3, Decimal(1))
        test.plan(
            test.Found(kept={"x": ids}),
            run.resources("L4", 4, 16384),
            3,
            None,
            test.RunTimes("empty", {}),
            {},
            rate=sampling.rate,
            sampling=sampling,
        )
        for n in sampling.samples["x"]:
            sampling.seconds[n] = [0.4] * 11
            sampling.finished.add(n)
        first = sampling.sent
        sampling.advance(10, 0, concurrent=250)
        tail = sampling.shards[first:]
        self.assertLessEqual(test.wall_seconds(tail, None, 3), 250)
        self.assertLess(test.containers_needed(tail, None, 3), 7)

    def test_sample_dispatch(self) -> None:
        ids = [f"test/x.py::T::test_{i}" for i in range(9000)]
        found = test.Found(kept={"x": ids})
        sampling = test.Sampling(3, Decimal(1))
        test.plan(
            found,
            run.resources("L4", 4, 16384),
            3,
            None,
            measurements({}),
            {},
            rate=sampling.rate,
            sampling=sampling,
        )
        pilots = sampling.sent
        late = threading.Event()
        waves = []
        phases = []
        workers = mock.MagicMock()
        method = workers.return_value.run
        method.get_current_stats.return_value.num_total_runners = 3
        state = progress.Running(
            progress.Meter("L4", sampling.rate), sampling.shards, procs=3
        )
        # The first worker started just before the dispatch timeout. Give it
        # time to report before releasing the entire tail at the cold guess.
        state.began -= test.SAMPLE_DEADLINE
        state.report(pilots, "ta-1", 1, {}, {})

        def dispatch(calls: Any, **options: Any) -> Any:
            waves.append([n for n, *_ in calls])
            phases.append(progress.line(state, time.monotonic()).split()[0])
            if options["kwargs"].get("sample"):
                # The last pilot keeps running until some more work goes out.
                for n, *_ in calls[:-1]:
                    yield result(n, sample_seconds=[0.4] * 10)
                if not late.wait(5):
                    raise AssertionError("tail blocked behind a sample")
                yield result(calls[-1][0], sample_seconds=[0.01] * 10)
            else:
                late.set()
                yield from (result(n) for n, *_ in calls)

        method.starmap.side_effect = dispatch
        fleet = test.Fleet(workers, workers, "")
        with (
            mock.patch.object(test.modal, "Queue") as queue,
            mock.patch.object(progress, "POLL_SECONDS", 0.01),
        ):
            messages = queue.ephemeral.return_value.__enter__.return_value
            messages.get_many.return_value = [(pilots, "ta-1", 1, {}, {}, [10.0])]
            results = list(test.run(fleet, {}, state, sampling))
        self.assertEqual(phases, ["testing"] * 3)
        self.assertEqual(
            [n for wave in waves for n in wave], list(range(1, len(results) + 1))
        )
        self.assertCountEqual(
            [r["shard"] for r in results], list(range(1, len(results) + 1))
        )
        self.assertEqual(state.tests(), (len(ids), len(ids)))
        self.assertCountEqual(
            [nid for s in sampling.shards for nid in s.nodeids()], ids
        )

    def test_at_once(self) -> None:
        cores = "running 6 test processes at once: 8 cores fit no more"
        memory = "running 3 test processes at once: 16 GiB fit no more"
        one = "running 1 test process at once: 1 core fits no more"
        vram = "running 3 test processes at once: L4's 23 GiB fits no more"
        half = "running 12 test processes at once: 16 cores fit no more"
        both = "H100 fits 11 with --cpu 16 --memory 65536"
        # By default, a GPU has the cores that fit its processes: fewer each where
        # a container has several
        each = {None: 8, "T4": 4, "L4": 4, "L4:2": 2, "L40S": 8, "H100": 16}
        each |= {"H100:2": 8, "B200": 32, "B300": 64}
        self.assertEqual({gpu: test.default_cores_per_gpu(gpu) for gpu in each}, each)
        # --gpu, --cpu and --memory, the test processes a container runs at once,
        # and what ramjet says when its GPU has room for more than its cores and
        # memory fit
        cases = [
            ((None, None, None), 6, []),
            ((None, 64, None), 48, []),
            ((None, 2, None), 1, []),
            ((None, 1, None), 1, []),  # one at least
            ((None, 16, 16384), 3, []),  # 16 GiB / 5 GiB fits 3 procs
            (("L4", None, None), 3, []),  # 4 cores / 16 GiB fits 3 procs
            (("T4", None, None), 2, []),  # 4 cores / 16 GiB fits 2 procs
            (("L4", 16, None), 3, [vram, "4 cores fit as many (--cpu 4)"]),
            (("L4:2", None, None), 3, []),
            (("A100-40GB", None, None), 5, []),
            (("L40S", None, None), 6, []),
            (("H100", None, None), 11, []),  # 16 cores / 64 GiB fits all 11 procs
            (("H100", 8, None), 6, [cores, "H100 fits 11 with --cpu 16"]),
            (("H100", 8, 16384), 3, [memory, both]),
            (("H100", 16, 16384), 3, [memory, "H100 fits 11 with --memory 65536"]),
            (("B200", 16, None), 12, [half, "B200 fits 24 with --cpu 32"]),
            # 32 cores fit only 24 procs, so --cpu 64 on B200 (25) / B300 (35)
            # must not falsely claim 32 cores fit as many
            (("B200", 64, None), 25, []),
            (("B300", None, None), 35, []),
            (("B300", 64, None), 35, []),
            (("A10", 1, None), 1, [one, "A10 fits 3 with --cpu 4"]),
        ]
        for asked, procs, says in cases:
            sizes = (test.default_cores_per_gpu(asked[0]), test.MIB_PER_CORE)
            with self.subTest(asked=asked), self.assertLogs(test.log, "DEBUG") as logs:
                resources = run.resources(*asked, *sizes)
                self.assertEqual(test.at_once(resources), procs)
            said = [r for r in logs.records if r.levelname == "INFO"]
            self.assertEqual([r.getMessage() for r in said], says)
            # What to ask for goes on under the line
            under = [getattr(r, "continued", False) for r in said]
            self.assertEqual(under, [False, True][: len(said)])
        fit = "test processes that fit: 0 in 1 core, 0 in 4 GiB, 3 in a GPU's 23 GiB"
        self.assertEqual(logs.records[-1].getMessage(), fit)

    def test_meter(self) -> None:
        spans = {0.2: "1 s", 40: "40 s", 59.6: "1 min", 359: "6 min", 3600: "1 h"}
        spans[4350] = "1 h 12 min"
        self.assertEqual({s: progress.span(s) for s in spans}, spans)
        self.assertEqual(progress.clock(149.9), "2:29")
        meter = progress.Meter("L4", Decimal("3.60"), began=0.0, asked=0.0)
        asked = [10.0, 70.0, 100.0]
        with mock.patch.object(progress.time, "monotonic", side_effect=asked):
            meter.told(2, "collecting")  # after 10 s without a container
            meter.told(1, "collecting")  # after a minute with two
            meter.told(0, "running")  # after 30 s with one
        self.assertEqual((meter.containers, meter.billed), (0, 150.0))
        spent = {"waiting": 10.0, "collecting": 60.0, "running": 30.0}
        self.assertEqual(meter.spent, spent)
        self.assertEqual(meter.cost(100.0), "~$0.15")
        meter.containers = 2  # which bill since Modal last said
        self.assertEqual(meter.cost(150.0), "~$0.25")
        meter.built = Decimal("0.65")  # the run's build, which its price starts at
        self.assertEqual(meter.cost(150.0), "~$0.90")
        self.assertEqual([meter.named(n) for n in range(3)], ["no L4", "1 L4", "2 L4"])
        cpu = progress.Meter(None, Decimal("0.25"))
        named = ["no container", "1 container", "2 containers"]
        self.assertEqual([cpu.named(n) for n in range(3)], named)
        # Of those the run can use now, which the two there are may be more than
        of = [
            plain(progress.paint(progress.fleet(meter.containers, n, meter.gpu)))
            for n in (0, 1, 7)
        ]
        self.assertEqual(of, ["2 L4", "1/1 L4", "2/7 L4"])
        of = [
            plain(progress.paint(progress.fleet(cpu.containers, n)))
            for n in (0, 1, 1500)
        ]
        self.assertEqual(of, ["no container", "0/1 container", "0/1,500 containers"])
        self.assertEqual(
            progress.paint(progress.fleet(2, 7, "L4")), "2/7\033[2m L4\033[0m"
        )
        where = "10 s with no L4 • 1 min collecting • 30 s running"
        self.assertEqual(meter.where(), where)

    def test_collecting(self) -> None:
        def rows(state: Any, now: float, width: int = 60) -> list[str]:
            columns = width + logger.MARGIN + 1
            drawn = progress.drawn([state], now, 0, 0, columns)
            return [plain(row)[logger.MARGIN :] for row in drawn]

        meter = progress.Meter("L4", Decimal("1.12"), began=0.0, asked=0.0)
        state = progress.Collecting(meter, 152)
        waited = "no L4 yet • %s • nothing billed"
        self.assertEqual(rows(state, 120.0), [waited % "2:00"])
        # After TIP_SECONDS: the other GPUs CI tests on, if it tests on this one
        free = "Ctrl-C is free while nothing runs"
        tip = [waited % "9:22", f"try --gpu A10 or T4: {free}"]
        self.assertEqual(rows(state, 562.0), tip)
        other = progress.Meter("H100", Decimal("4.50"), began=0.0, asked=0.0)
        self.assertEqual(rows(progress.Collecting(other, 152), 562.0)[1], free)
        self.assertEqual(progress.line(state, 562.0), waited % "9:22")
        # A run that built has billed its build by then
        built = progress.Meter("L4", Decimal("1.12"), Decimal("0.65"), 0.0, 0.0)
        after = progress.Collecting(built, 152)
        self.assertEqual(rows(after, 120.0), ["no L4 yet • 2:00 • ~$0.65"])
        self.assertEqual(state.title(), "ramjet: no L4 yet")
        self.assertFalse(state.working())
        self.assertEqual(state.news(), (0, 0))
        # The container has 52 files back, and how long collecting has taken goes on
        # from the wait for it
        meter.containers, meter.asked, meter.billed = 1, 900.0, 120.0
        state.back.update(map(str, range(52)))
        facts = "collecting 34% • 52/152 files • 1/1 L4 • 15:01 • ~$0.04"
        self.assertEqual(rows(state, 901.0), [facts])
        self.assertEqual(progress.line(state, 901.0), facts)
        # Keep the percentage until only the file count fits.
        narrow = {
            54: "collecting 34% • 52/152 files • 1/1 L4 • 15:01",
            45: "collecting 34% • 52/152 files • 1/1 L4",
            37: "collecting 34% • 52/152 files",
            28: "collecting 52/152 files",
        }
        self.assertEqual({w: rows(state, 901.0, w)[0] for w in narrow}, narrow)
        self.assertEqual(rows(state, 901.0, 5), ["collecting 52/152 files"])
        self.assertEqual(state.title(), "ramjet: collecting")
        self.assertTrue(state.working())
        self.assertEqual(state.news(), (1, 3))
        # On a terminal: after the start of a line of the log, with a mark that
        # turns, and to a space short of the terminal's end at most
        (first,) = progress.drawn([state], 901.0, 13, progress.ROWS, 120)
        start = r"^ramjet \d\d:\d\d:\d\d     ⠸ "
        self.assertRegex(plain(first), start + re.escape(facts) + "$")
        self.assertIn("collecting \033[1m34%\033[0m", first)
        self.assertIn("52\033[2m/152 files\033[0m", first)
        self.assertTrue(first.endswith("\033[35m~$0.04\033[0m"))
        (first,) = progress.drawn([state], 901.0, 13, progress.ROWS, 71)
        self.assertTrue(plain(first).endswith(f" ⠸ {narrow[54]}"))
        meter.containers = 0  # the mark turns only while containers work
        (first,) = progress.drawn([state], 901.0, 13, 8, 80)
        self.assertRegex(plain(first), r"   · collecting 34% • 52/152 files")
        self.assertIn(" • 0/1 L4 • 15:01 • ~$0.04", rows(state, 901.0)[0])
        # Of three calls that aren't back, two have a container
        state.calls, meter.containers = 3, 2
        self.assertIn(" • 2/3 L4 • 15:01 • ~$0.04", rows(state, 901.0)[0])

    def test_running(self) -> None:
        def rows(now: float, width: int = 66, *, run: Any = None) -> list[str]:
            columns = width + logger.MARGIN + 1
            drawn = progress.drawn([run or state], now, 0, 0, columns)
            return [plain(row)[logger.MARGIN :] for row in drawn]

        def wide(now: float, most: int = progress.ROWS, width: int = 60) -> list[str]:
            return [
                plain(progress.paint(r))
                for r in progress.process_rows([state], now, most, width)
            ]

        def shard(*files: tuple[str, int]) -> test.Shard:
            """A shard of 100 s whose test files each run so many tests."""
            tests = {
                name: [f"{name}::{n}" for n in range(size)] for name, size in files
            }
            return test.Shard(100.0, tests)

        wrapped = "dynamo/test_nested_graph_breaks_wrapped_once_more"
        a, c = "dynamo/test_a", "nn/test_c"
        b1, b2 = "test_b1", "test_b2"
        d, e = "dynamo/test_d", "test_e"
        shards = [
            shard((a, 10)),
            shard((b1, 12), (b2, 7), (c, 1)),
            shard((d, 30)),
            shard((wrapped, 38), (e, 2)),
        ]
        meter = progress.Meter("L4", Decimal("3.60"), began=0.0, asked=180.0)
        meter.containers, meter.billed = 2, 100.0
        state = progress.Running(meter, shards, began=60.0)
        self.assertEqual(state.sizes, [10, 20, 30, 40])
        self.assertEqual(state.shares[1], {b1: 12, b2: 7, c: 1})
        state.back.append({"shard": 1, "seconds": 160.0})
        # A container is on a shard since it first said so, in the slot it names:
        # ta-1 takes the third shard beside its first, in its second slot. Then it
        # says how far the shard's test files are: how many tests of each have
        # ended, and which run. One runs since it was first heard of
        case = ("test/test_b2.py", "TestB", "test_case")
        on_d = {d: ("test/dynamo/test_d.py", "TestD", "test_case")}
        # test_b1 has ended its tests. An extra file is not of the shard
        done, extra = {b1: 12, b2: 3}, "test_extra"
        running = {b1: None, b2: case, c: None, extra: None}
        times = [0.0, 100.0, 150.0, 160.0, 170.0, 175.0]
        with mock.patch.object(progress.time, "monotonic", side_effect=times):
            state.report(1, "ta-1", 1, {}, {})
            state.report(2, "ta-2", 1, {}, {})
            state.report(3, "ta-1", 2, {}, {})
            state.report(2, "ta-2", 1, {}, {b1: None, b2: None})
            state.report(2, "ta-2", 1, done, running)
            state.report(3, "ta-1", 2, {d: 5}, on_d)
        # The shards that aren't back, the longest on its shard first
        on = progress.Flight
        heard = {b1: 160.0, b2: 160.0, c: 170.0, extra: 170.0}
        on_b = on(2, "ta-2", 100.0, 1, done, running, heard)
        beside = on(3, "ta-1", 150.0, 2, {d: 5}, on_d, {d: 175.0})
        self.assertEqual(state.flying(), [on_b, beside])
        state.failed = 2
        # The tests that have ended: a shard's 10, and 20 of the shards that run.
        # The two containers are of the three that the shards not back could each
        # have. The shards went out two minutes ago
        facts = "testing 30% • 30/100 tests • 2 FAILED • 2/3 L4 • 2:00 • ~$0.10"
        self.assertEqual(rows(180.0), [facts])
        # The price is the run's, not the tests': it starts at what collecting cost
        collected = progress.Collecting(meter, 152, back={"test_a"})
        self.assertEqual(
            progress.facts([state], 180.0)["cost"],
            progress.facts([collected], 180.0)["cost"],
        )
        painted = progress.fitted(progress.facts([state], 180.0), 66)
        styled = "\033[1m30%\033[0m", "30\033[2m/100 tests\033[0m"
        styled += "\033[31m2 FAILED\033[0m", "\033[35m~$0.10\033[0m"
        self.assertEqual([s for s in styled if s in progress.paint(painted)], [*styled])
        self.assertEqual(state.title(), "ramjet 30% • 2 failed")
        self.assertEqual(state.news(), (2, 3))
        # Unbounded (max_containers=0) accounts for concurrent procs per container
        # and counts solo shards at 1 container each instead of 1/procs
        concurrent = progress.Running(
            meter,
            [*shards, shard(("extra", 10))],
            max_containers=0,
            procs=3,
            began=60.0,
        )
        self.assertIn("2/2 L4", rows(180.0, run=concurrent)[0])
        mixed_pools = progress.Running(
            meter,
            [
                test.Shard(100.0, {"p1": ["p1::0"]}, "pool"),
                test.Shard(100.0, {"p2": ["p2::0"]}, "pool"),
                test.Shard(100.0, {"p3": ["p3::0"]}, "pool"),
                test.Shard(100.0, {"s1": ["s1::0"]}, "solo"),
                test.Shard(100.0, {"s2": ["s2::0"]}, "solo"),
            ],
            max_containers=0,
            procs=3,
            began=60.0,
        )
        # 3 pool shards / 3 procs = 1 container + 2 solo shards = 3 containers wanted
        self.assertIn("2/3 L4", rows(180.0, run=mixed_pools)[0])
        # Total max_containers caps combined pool + solo containers wanted
        capped_pools = progress.Running(
            meter,
            mixed_pools.shards,
            max_containers=2,
            procs=3,
            began=60.0,
        )
        self.assertIn("2/2 L4", rows(180.0, run=capped_pools)[0])
        narrow = {
            61: "testing 30% • 30/100 tests • 2 FAILED • 2/3 L4 • 2:00",
            52: "testing 30% • 30/100 tests • 2 FAILED • 2/3 L4",
            45: "testing 30% • 30/100 tests • 2 FAILED",
            36: "testing 30/100 tests • 2 FAILED",
        }
        self.assertEqual(progress.line(state, 180.0), narrow[61])
        self.assertEqual({w: rows(180.0, w)[0] for w in narrow}, narrow)
        self.assertEqual(rows(180.0, 5), ["testing 30/100 tests • 2 FAILED"])
        self.assertIn("2/3 L4 • 4:00 • ", rows(300.0)[0])
        # A row for each test process that runs and has tests left, the longest on
        # its file first: where it runs, how long it has been on its file, how many
        # of its tests have ended, and the test it runs, or before its first, its
        # file. Where it runs is its runner's name, then its container's number, in
        # the order the containers came (ta-2 is the second), and its shard's slot
        processes = [
            " L4 (2.1)  0:20 [ 3/ 7] test_b2.py::TestB::test_case",
            " L4 (2.1)  0:10 [ 0/ 1] test_c.py",
            " L4 (1.2)  0:05 [ 5/30] test_d.py::TestD::test_case",
        ]
        self.assertEqual(wide(180.0), processes)
        # Where it runs is dim, as the count of tests is
        dimmed = "\033[2m L4 (2.1) \033[0m 0:20 \033[2m[ 3/ 7] \033[0mtest_b2.py"
        self.assertIn(
            dimmed,
            progress.paint(progress.process_rows([state], 180.0, progress.ROWS, 60)[0]),
        )
        # As wide as the terminal at most, less a space: a name is cut at its end
        self.assertEqual(wide(180.0, width=30)[0], " L4 (2.1)  0:20 [ 3/ 7] test…")
        drawn = progress.drawn([state], 180.0, 0, progress.ROWS, 89)
        self.assertEqual([plain(row) for row in drawn[1:]], processes)
        self.assertTrue(plain(drawn[0]).endswith(f" ⠋ {facts}"))
        # No more rows than fit: the other processes are counted, from the column
        # the containers start in
        more = " … and 2 more running"
        short = [" L4 (2.1)  0:20 [3/7] test_b2.py::TestB::test_case", more]
        self.assertEqual(wide(180.0, most=1), short)
        self.assertEqual(wide(180.0, most=0), [])
        # Modal moves a shard to another container: the first one's rows go, and
        # the next shard there has the slot it left. A process has ended no more
        # tests than it has
        long = (f"test/{wrapped}.py", "TestW", "test_case")
        with mock.patch.object(progress.time, "monotonic", return_value=190.0):
            state.report(2, "ta-3", 1, {}, {})
            state.report(4, "ta-2", 1, {wrapped: 9, e: 99}, {wrapped: long, e: None})
        moved = [
            " L4 (1.2)  0:25 [ 5/30] test_d.py::TestD::test_case",
            " L4 (2.1)  0:10 [ 9/38] test_nested_graph_breaks_wrapped_o…",
        ]
        self.assertEqual(wide(200.0), moved)
        self.assertEqual(state.tests(), (26, 100))
        # A file that has ended has no row, whatever tests it has left
        with mock.patch.object(progress.time, "monotonic", return_value=210.0):
            state.report(3, "ta-1", 2, {d: 20}, {})
            self.assertEqual(wide(220.0), [moved[1].replace("0:10", "0:30")])
            state.report(3, "ta-1", 2, {d: 21}, {d: on_d[d]})
        last = "0:10 [21/30] test_d.py::TestD::test_case"
        self.assertEqual(wide(220.0)[1], f" L4 (1.2)  {last}")
        # The shard moves on until the tenth container has it: in every row, where
        # the process runs is then as wide as in that one. Without a GPU, a runner
        # is a CPU
        with mock.patch.object(progress.time, "monotonic", return_value=210.0):
            for n in range(4, 11):
                state.report(3, f"ta-{n}", 1, {d: 21}, {d: on_d[d]})
        tenth = [
            " L4 (2.1)   0:30 [ 9/38] test_nested_graph_breaks_wrapped_…",
            f" L4 (10.1)  {last}",
        ]
        self.assertEqual(wide(220.0), tenth)
        with mock.patch.object(meter, "gpu", None):
            self.assertEqual(wide(220.0)[1], f" CPU (10.1)  {last}")
        # A container more than the shards not back isn't counted. With every shard
        # back, the run can use none: those there are
        state.back.append({"shard": 4, "seconds": 20.0})
        meter.containers = 3
        self.assertIn(" • 2/2 L4 • 15:40 • ~$", rows(1000.0)[0])
        state.back.extend({"shard": shard, "seconds": 20.0} for shard in (2, 3))
        self.assertIn(" • 3 L4 • 15:40 • ~$", rows(1000.0)[0])
        self.assertEqual(progress.Running(meter, shards).working(), False)

    def test_block(self) -> None:
        terminal = io.StringIO()
        with progress.Block(terminal) as block:
            self.assertEqual(terminal.getvalue(), "\033[?25l\033[22;2t")  # no cursor
            block.draw(["one", "two"], "ramjet 1%")
            drawn = terminal.getvalue()
            self.assertEqual(shows(drawn), ["one", "two", ""])
            self.assertIn("\033]2;ramjet 1%\a\033[?7l", drawn)  # named; rows are cut
            block.draw(["one", "two"], "ramjet 1%")
            self.assertEqual(terminal.getvalue(), drawn)  # the same: nothing to draw
            block.write("a long line of the log\nand its second\n")
            block.draw(["three"], "ramjet 1%")
            rows = ["a long line of the log", "and its second", "three", ""]
            self.assertEqual(shows(terminal.getvalue()), rows)
            self.assertEqual(terminal.getvalue().count("\033]2;"), 1)
            size = (progress.ROWS, progress.COLUMNS)  # as in 24 rows of 80
            self.assertEqual(block.room(), size)
        self.assertEqual(shows(terminal.getvalue()), rows[:2] + [""])
        self.assertTrue(terminal.getvalue().endswith("\033[23;2t\033[?25h"))

    def test_combined_progress(self) -> None:
        def rows(states: Sequence[Any], most: int = 4, width: int = 120) -> list[str]:
            with mock.patch.object(progress.time, "strftime", return_value="01:02:03"):
                return list(map(plain, progress.drawn(states, 120, 0, most, width)))

        rate = Decimal("3.60")
        cpu = progress.Meter(None, rate, began=15, asked=110, containers=4)
        a10 = progress.Meter("A10", rate, began=0, asked=100, containers=1)
        l4 = progress.Meter("L4", rate, began=70, asked=90, containers=1)
        first = progress.Collecting(cpu, 5, calls=1, back={"a", "b"})
        second = progress.Collecting(a10, 2, calls=2, back={"a"})
        prefix = "ramjet 01:02:03     ⠋ "
        # The CPU's spare containers cannot do the A10's remaining work.
        self.assertEqual(
            rows([first, second]),
            [prefix + "collecting 42% • 3/7 files • 2/3 containers • 2:00 • ~$0.06"],
        )

        short = test.Shard(tests={"test_short": ["a", "b"]})
        long = test.Shard(tests={"test_long": list("abcdefghij")})
        shards = [short, long]
        host = progress.Running(cpu, shards, procs=2, began=50, failed=1)
        gpu = progress.Running(a10, shards, began=20, failed=2)
        collecting = progress.Collecting(l4, 3, calls=2, back={"a"})
        starts = [21, 45, 60, 115]
        with mock.patch.object(progress.time, "monotonic", side_effect=starts):
            gpu.report(1, "ta-1", 1, {"test_short": 1}, {"test_short": None})
            gpu.report(2, "ta-2", 1, {"test_long": 4}, {"test_long": None})
            host.report(2, "ta-3", 1, {"test_long": 3}, {"test_long": None})
            host.report(1, "ta-3", 2, {"test_short": 1}, {"test_short": None})
        collecting_row, testing_row, *workers = rows([host, gpu, collecting])
        self.assertEqual(
            collecting_row,
            prefix + "collecting 33% • 1/3 files • 1/2 L4 • 0:50 • ~$0.03",
        )
        self.assertEqual(
            testing_row,
            prefix
            + "testing 37% • 9/24 tests • 3 FAILED • 2/3 containers • 1:40 • ~$0.06",
        )
        self.assertIn("testing 37% • 9/24 tests", rows([host, gpu], width=80)[0])
        self.assertEqual(
            workers,
            [
                " A10 (1.1)  1:39 [ 1/ 2] test_short.py",
                " A10 (2.1)  1:15 [ 4/10] test_long.py",
                " CPU (1.1)  1:00 [ 3/10] test_long.py",
                " CPU (1.2)  0:05 [ 1/ 2] test_short.py",
            ],
        )
        self.assertEqual(
            rows([host, gpu], most=2, width=32)[1:],
            [
                " A10 (1.1)  1:39 [ 1/ 2] test_…",
                " A10 (2.1)  1:15 [ 4/10] test_…",
                " … and 2 more running",
            ],
        )

    def test_parallel_progress(self) -> None:
        terminal = io.StringIO()
        logger.log.addHandler(logger._HANDLER)
        self.addCleanup(logger.log.removeHandler, logger._HANDLER)
        stream = logger._HANDLER.stream
        cpu = progress.Collecting(progress.Meter(None, Decimal(1), containers=1), 2)
        shard = test.Shard(tests={"test_a": ["test/test_a.py::test_x"]})
        gpu = progress.Running(progress.Meter("A10", Decimal(1)), [shard])
        gpu.report(1, "ta-1", 1, {}, {"test_a": None})
        done = threading.Event()

        def run_gpu() -> None:
            with progress.shown(gpu, mock.Mock()):
                done.wait()

        def visible(*parts: str) -> list[str]:
            deadline = time.monotonic() + 10
            while True:
                rows = shows(plain(terminal.getvalue()))[:-1]
                if len(rows) == len(parts) and all(
                    part in row for part, row in zip(parts, rows)
                ):
                    return rows
                self.assertLess(time.monotonic(), deadline, rows)
                time.sleep(0.01)

        with (
            mock.patch.object(progress, "terminal", return_value=terminal),
            mock.patch.object(progress, "FRAME_SECONDS", 0.01),
            progress.display(["CPU", "L4", "A10"]),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            task = pool.submit(copy_context().run, run_gpu)
            try:
                visible("testing 0% • 0/1 test", "A10 (1.1)")
                with progress.shown(cpu, mock.Mock()):
                    visible(
                        "collecting 0% • 0/2 files",
                        "testing 0% • 0/1 test",
                        "A10 (1.1)",
                    )
                    logger.log.error("a line")
                    visible("error a line", "collecting", "testing", "A10 (1.1)")
                line, _, _ = visible(
                    "error a line", "testing 0% • 0/1 test", "A10 (1.1)"
                )
            finally:
                done.set()
            task.result()
        self.assertTrue(line.endswith("error a line"))
        self.assertEqual(shows(plain(terminal.getvalue())), [line, ""])
        self.assertEqual(terminal.getvalue().count(progress.CURSOR.format("l")), 1)
        self.assertIs(logger._HANDLER.stream, stream)

    def test_shown(self) -> None:
        meter = progress.Meter("L4", Decimal("1.12"))
        state = progress.Collecting(meter, 10)
        asked: list[int] = []

        def ask() -> None:
            asked.append(len(asked))
            if len(asked) == 2:  # as when Modal can't be asked
                raise ConnectionError("no answer")
            meter.containers = min(len(asked), 3)

        # No terminal: a line when there is news, and never two within APART_SECONDS
        often = mock.patch.multiple(progress, POLL_SECONDS=0.01, APART_SECONDS=0)
        with often, self.assertLogs(progress.log, "DEBUG") as logs:
            with progress.display(["CPU", "L4"]), progress.shown(state, ask):
                deadline = time.monotonic() + 60
                while len(logs.records) < 3:  # the third poll's containers are news
                    self.assertLess(time.monotonic(), deadline, "no third line")
                    time.sleep(0.01)
                time.sleep(0.05)  # no line without news
            first, second, third = (record.getMessage() for record in logs.records)
            self.assertEqual(second, "no word from Modal: ConnectionError('no answer')")
            line = r"^  collecting 0% • 0/10 files • 1/1 L4 • 0:\d\d • ~\$0\.0\d$"
            self.assertRegex(first, line)
            self.assertRegex(third, line)
            polls = len(asked)
            time.sleep(0.05)
            self.assertEqual(len(asked), polls)  # it stopped with the block
        # ... but one after QUIET_SECONDS without any
        quiet = {"POLL_SECONDS": 0.01, "APART_SECONDS": 0, "QUIET_SECONDS": 0.03}
        heard = self.assertLogs(progress.log, "INFO")
        with mock.patch.multiple(progress, **quiet):
            with heard as logs, progress.shown(state, ask):
                deadline = time.monotonic() + 60
                while len(logs.records) < 2:
                    self.assertLess(time.monotonic(), deadline, "no second line")
                    time.sleep(0.01)
        for record in logs.records[:2]:  # the same, but for how long it has taken
            self.assertRegex(record.getMessage(), line)
        # Modal is asked once more as the block ends
        del asked[:]
        with progress.shown(state, ask):
            pass
        self.assertEqual(asked, [0])
        # On a terminal: the block under the log's lines, gone when it ends
        terminal = io.StringIO()
        logger.log.addHandler(logger._HANDLER)
        self.addCleanup(logger.log.removeHandler, logger._HANDLER)
        fast = mock.patch.object(progress, "FRAME_SECONDS", 0.01)
        with fast, mock.patch.object(progress, "terminal", return_value=terminal):
            with progress.shown(state, ask):
                deadline = time.monotonic() + 60
                while "0/10 files" not in plain(terminal.getvalue()):
                    self.assertLess(time.monotonic(), deadline, "no block")
                    time.sleep(0.01)
                logger.log.error("a line")
                line, facts, _ = shows(plain(terminal.getvalue()))
        self.assertRegex(line, r"^ramjet \d\d:\d\d:\d\d error a line$")
        start = r"^ramjet \d\d:\d\d:\d\d     . "
        row = r"collecting 0% • 0/10 files • 1/1 L4 • \d:\d\d • ~\$0\.0\d$"
        self.assertRegex(facts, start + row)
        self.assertEqual(shows(plain(terminal.getvalue())), [line, ""])
        self.assertIs(logger._HANDLER.stream, sys.stderr)

    def test_calls(self) -> None:
        workers = mock.MagicMock()  # stands in for the class on Modal
        lost = ConnectionError("container lost")
        names = ["test_a", "test_b", "test_c", "test_d", "test_e"]
        files = [{"name": name, "ids": [f"{name}::test"]} for name in names]
        collector = workers.return_value.collect
        collector.get_current_stats.return_value.num_total_runners = 0
        queues = mock.patch.object(test.modal, "Queue").start()
        self.addCleanup(mock.patch.stopall)
        queue = queues.ephemeral.return_value.__enter__.return_value
        queue.get_many.return_value = []

        def collect(calls: Any, **options: Any) -> Any:
            # Two files a call at most: three calls at once, each with files that
            # follow each other, and with the queue to say on how far it is
            shares = [names[:1], names[1:3], names[3:]]
            given = [(share, ["-v"], queue.object_id, {}, {}) for share in shares]
            unordered = {"order_outputs": False, "return_exceptions": True}
            self.assertEqual((calls, options), (given, unordered))
            wait_for(self, logs, r"  no L4 yet • 0:\d\d • nothing billed")
            collector.get_current_stats.return_value.num_total_runners = 2
            took = r" L4 • 0:\d\d • ~\$0\.00"
            wait_for(self, logs, r"  collecting 0% • 0/5 files • 2/3" + took)
            # Each file as it is done, which is in no order: read again at the next
            # poll, as when Modal starts a call anew and its container says it again
            queue.get_many.return_value = ["test_e", "test_b"]
            wait_for(self, logs, r"  collecting 40% • 2/5 files • 2/3" + took)
            yield files[3:]  # the calls come back in no order either
            wait_for(self, logs, r"  collecting 60% • 3/5 files • 2/2" + took)
            yield lost
            yield files[:1]

        collector.starmap = collect
        meter = progress.Meter("L4", Decimal("1.12"))
        # A line at every poll, as if each had news
        often = {"POLL_SECONDS": 0.01, "APART_SECONDS": 0, "QUIET_SECONDS": 0}
        often = mock.patch.multiple(progress, **often)
        few = mock.patch.object(test, "CALL_FILES", 2)
        with few, often, self.assertLogs(test.log, "INFO") as logs:
            found = test.collect(workers, names, ["-v"], meter)
        # In the order of names, without the files of the call that Modal lost
        self.assertEqual(found, [files[0], *files[3:]])
        failed = f"collecting failed:\n{lost!r}"
        self.assertIn(failed, [record.getMessage() for record in logs.records])
        queue.get_many.assert_called_with(test.QUEUE_ITEMS, block=False)
        queue.get_many.return_value = []
        # If Modal takes no call, no file's tests are back
        collector.starmap = mock.Mock(side_effect=lost)
        with self.assertLogs(test.log, "ERROR") as logs:
            self.assertEqual(test.collect(workers, names, ["-v"], meter), [])
        self.assertEqual(logs.records[0].getMessage(), failed)
        # Shards: one call each, to the same containers, first done first. Each
        # container says on a queue how far its shard's test files are
        long, short = {"test_a": ["a1", "a2"]}, {"test_b": ["b1"]}
        shards = [test.Shard(9.0, long), test.Shard(5.0, short)]
        state = progress.Running(meter, shards)
        runner = workers.return_value.run
        stats = runner.get_current_stats.return_value
        stats.num_total_runners = 0

        def ran(calls: Any, **options: Any) -> Any:
            asked = {"kwargs": told_all, "return_exceptions": True}
            started = queue.object_id
            self.assertEqual(calls, [(1, long, started), (2, short, started)])
            self.assertEqual(options, {**asked, "order_outputs": False})
            took = r" L4 • 0:\d\d • ~\$0\.00"
            wait_for(self, logs, r"  testing 0% • 0/3 tests • 0/2" + took)
            stats.num_total_runners = 1
            queue.get_many.return_value = [(2, "ta-1", 1, {}, {})]
            wait_for(self, logs, r"  testing 0% • 0/3 tests • 1/2" + took)
            self.assertEqual(state.flying()[0].shard, 2)
            yield {"shard": 2, "seconds": 4.0}
            # The tests that have ended: the shard's, and one of the next shard
            a2 = ("test/test_a.py", "A", "a2")
            word = (1, "ta-1", 1, {"test_a": 1}, {"test_a": a2})
            queue.get_many.return_value = [word]
            wait_for(self, logs, r"  testing 66% • 2/3 tests • 1/1" + took)
            yield lost

        runner.starmap = ran
        told_all = {"args": ["-v"], "threads": 4}
        fleet = test.Fleet(workers, workers, "")
        with often, self.assertLogs(test.log, "INFO") as logs:
            results = list(test.run(fleet, told_all, state))
        self.assertEqual(results, [{"shard": 2, "seconds": 4.0}, lost])
        queue.get_many.assert_called_with(test.QUEUE_ITEMS, block=False)
        self.assertEqual(meter.spent.keys(), {"waiting", "collecting", "running"})

    def test_skip_timings(self) -> None:
        ids = [f"test/test_a.py::test_{i}" for i in range(5)]
        found = test.Found(kept={"test_a": ids})
        timings = test.RunTimes("test", {"test_a": times.digest("source")})
        lines = [
            json.loads(run_line(nid, state, at=10))
            for nid, state in zip(
                ids, ["passed", "skipped", "passed", "passed", "skipped"]
            )
        ]
        lines[0]["ended_at"] = lines[1]["ended_at"] = 10
        lines[2]["ended_at"] = 9
        lines[3]["rerun_number"] = 1
        lines.append(lines[4])
        durations: dict[str, int] = {}
        reports = {"one.jsonl": "\n".join(map(json.dumps, lines))}
        verdicts = test.outcomes(reports, ids, durations)
        self.assertEqual(durations, {ids[0]: 1, ids[1]: 1})
        timings.record(test.Shard(1.0, found.kept), durations, verdicts)
        data = times.encode(timings.profile, timings.observed)
        timings.history.merge(json.loads(gzip.decompress(data)))
        local = test.timed(found.kept, timings, found)["test_a"]
        self.assertEqual(local[:2], [(ids[0], 0.001), (ids[1], 0.001)])
        timings.related, timings.history = timings.history, times.History()
        other = test.timed(found.kept, timings, found)["test_a"]
        self.assertEqual(other[:2], [(ids[0], 0.001), (ids[1], 1.0)])

    def test_timing_modes(self) -> None:
        resources = run.resources(None, 8, 32768)
        release = lineage.key("ci:a", {})
        debug = lineage.key("ci:a", {"DEBUG": "1"})
        env = {"PYTORCH_TEST_WITH_SLOW": "1", "PYTORCH_TEST_SKIP_FAST": "1"}
        sources = {"test_a": times.digest("source")}
        timings = test._timings(resources, 6, 4, env, sources, release)
        node = "test/test_a.py::test_fast"
        kept = {"test_a": [node]}
        timings.record(test.Shard(1.0, kept), {node: 1}, {node: ("skipped", "")})
        raw = times.encode(timings.profile, timings.observed)
        record = times.decode(raw, timings.profile)
        self.assertIsNotNone(record)
        self.assertNotIn(b"PYTORCH_TEST_", gzip.decompress(raw))
        history = times.History()
        history.merge(record)

        def skipped(settings: dict[str, str], key: str = release) -> float | None:
            current = test._timings(resources, 6, 4, settings, sources, key)
            group = test._skip_group(current.group("test_a", "pool"))
            return history.seconds(group, times.digest(node))

        same = dict(reversed(env.items()))
        self.assertEqual(skipped({**same, "TORCH_LOGS": "+dynamo"}), 0.001)
        self.assertIsNone(skipped({"PYTORCH_TEST_WITH_SLOW": "1"}))
        self.assertIsNone(skipped({**env, "PYTORCH_TEST_SKIP_FAST": "0"}))
        self.assertIsNone(skipped(env, debug))
        self.assertIsNone(skipped({**env, "PYTORCH_TEST_NEW_SETTING": "some value"}))

    def test_timing_overrides(self) -> None:
        resources = run.resources("L4", 4, 16384)
        exclude = "PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION"
        sources = {"test_a": times.digest("source")}
        env = {exclude: "GENERIC"}
        timings = test._timings(resources, 3, 4, env, sources, "build")
        explicit = test._timings(resources, 3, 4, {}, sources, "build")
        node = "test/test_a.py::test_named"
        found = test.Found(kept={"test_a": [node]})
        shard = test.Shard(1.0, found.kept, unset_env=(exclude,))
        timings.record(shard, {node: 3000}, {node: ("passed", "")})
        self.assertEqual(
            timings.observed,
            {explicit.group("test_a", "pool"): {times.digest(node): 3000}},
        )
        raw = times.encode(timings.profile, timings.observed)
        timings.history.merge(times.decode(raw, timings.profile))
        unset = {"test_a": (exclude,)}
        estimates = test.timed(found.kept, timings, found, unset_env=unset)
        self.assertEqual(estimates, {"test_a": [(node, 3.0)]})
        self.assertNotIn(timings.group("test_a", "pool"), timings.observed)

    def test_outcomes(self) -> None:
        a = "test/test_a.py::A::"
        boom = "AssertionError: boom\n\nmore"
        first = [
            json.dumps({"type": "report", "schema_version": "1.0"}),
            run_line(f"{a}test_pass", "passed"),
            run_line(f"{a}test_fail", "failed", "AssertionError: first", at=10),
            run_line(f"{a}test_flaky", "passed", at=21),  # after it failed, below
            run_line(f"{a}test_flaky", "error", "RuntimeError: once", at=20),
            run_line(f"{a}test_skip", "skipped", "no CUDA"),
            run_line(f"{a}test_other", "failed", "not sent"),
            run_line("test/test_a.py::test_function", "xfailed", "known"),
            run_line("test/test_a.py::Outer::Inner::test_nested", "passed"),
            run_line(f"{a}test_param[a::b]", "passed"),
        ]
        # A later process ran the failure again, and died on the test after it
        second = [
            run_line(f"{a}test_fail", "failed", boom, at=50),
            run_line(f"{a}test_crash", "crashed", "exit code -6 (SIGIOT)", at=60),
            run_line(f"{a}test_missing", "passed")[:40],
        ]
        reports = {"1.jsonl": "\n".join(first), "2.jsonl": "\n".join(second)}
        sent = {
            f"{a}test_pass": ("passed", ""),
            f"{a}test_fail": ("failed", boom),
            f"{a}test_flaky": ("flaky", "RuntimeError: once"),
            f"{a}test_skip": ("skipped", "no CUDA"),
            "test/test_a.py::test_function": ("xfailed", "known"),
            "test/test_a.py::Outer::Inner::test_nested": ("passed", ""),
            f"{a}test_param[a::b]": ("passed", ""),
            f"{a}test_crash": ("crashed", "exit code -6 (SIGIOT)"),
            f"{a}test_missing": ("not_run", ""),  # the line of its run is torn
        }
        durations: dict[str, int] = {}
        self.assertEqual(test.outcomes(reports, list(sent), durations), sent)
        expected = {
            nid: 15
            for nid, (state, _) in sent.items()
            if state in ("passed", "skipped")
        }
        self.assertEqual(durations, expected)
        # Multi-backend runs (test_distributed): a trailing skip from another
        # backend must not mask an earlier pass, failure, or flaky outcome
        multi = {
            "nccl.jsonl": "\n".join(
                [
                    run_line(f"{a}test_pass", "passed", at=10),
                    run_line(f"{a}test_fail", "failed", "nccl boom", at=11),
                    run_line(f"{a}test_flaky", "failed", "once", at=12),
                    run_line(f"{a}test_flaky", "passed", at=13),
                    run_line(f"{a}test_skip", "skipped", "nccl skip", at=14),
                ]
            ),
            "gloo.jsonl": "\n".join(
                [
                    run_line(f"{a}test_pass", "skipped", "nccl only", at=20),
                    run_line(f"{a}test_fail", "skipped", "nccl only", at=21),
                    run_line(f"{a}test_flaky", "skipped", "nccl only", at=22),
                    run_line(f"{a}test_skip", "skipped", "gloo skip", at=23),
                ]
            ),
        }
        self.assertEqual(
            test.outcomes(
                multi,
                [f"{a}test_pass", f"{a}test_fail", f"{a}test_flaky", f"{a}test_skip"],
            ),
            {
                f"{a}test_pass": ("passed", ""),
                f"{a}test_fail": ("failed", "nccl boom"),
                f"{a}test_flaky": ("flaky", "once"),
                f"{a}test_skip": ("skipped", "gloo skip"),
            },
        )

    def test_multi_backend_timings(self) -> None:
        file = "test/distributed/test_example.py"
        cases = ["pass", "skip", "fail", "retry", "overlap", "same", "extra", "large"]
        ids = {name: f"{file}::A::test_{name}" for name in cases}
        first = [
            run_line(nid, "skipped" if name == "skip" else "passed")
            for name, nid in ids.items()
        ]
        first.append(run_line(ids["same"], "passed", at=20))
        retry = json.loads(run_line(ids["retry"], "passed", at=20))
        retry["rerun_number"] = 1
        large = json.loads(run_line(ids["large"], "passed", at=20))
        large["ended_at"] = 20 + times.MAX_MS
        second = [
            run_line(ids["pass"], "skipped", at=20),
            run_line(ids["skip"], "skipped", at=20),
            run_line(ids["fail"], "failed", at=20),
            json.dumps(retry),
            run_line(ids["overlap"], "passed", at=10),
            run_line(ids["extra"], "passed", at=20),
            json.dumps(large),
        ]
        reports = {
            "gloo.jsonl": "\n".join(second),
            "nccl.jsonl": "\n".join(first),
            "other.jsonl": run_line(ids["extra"], "passed", at=40),
        }
        durations: dict[str, int] = {}
        test.outcomes(reports, list(ids.values()), durations)
        self.assertEqual(durations, {})
        test.outcomes(reports, list(ids.values()), durations, {file: 2})
        self.assertEqual(durations, {ids["pass"]: 30, ids["skip"]: 30})

    def test_ambiguous_timings(self) -> None:
        a = "test/test_a.py::Outer::Inner::test_something"
        b = a.replace("Outer", "Other")
        c = "test/test_a.py::test_unique"
        reports = {"a.jsonl": run_line(a, "passed") + "\n" + run_line(c, "passed")}
        durations: dict[str, int] = {}
        test.outcomes(reports, [a, b, c], durations)
        self.assertEqual(durations, {c: 15})

    @parametrize("problem", ["case", "shard", "retry", "restart", "clean"])
    def test_stress_execution(self, problem: str) -> None:
        meter = progress.Meter(None, Decimal(1))
        trial = stress.Trial(meter, times.History(), {})
        shards = []
        results = []
        for number, name in enumerate(stress.FILES, 1):
            node = f"test/{name}.py::test_case"
            trial.collected[name] = [node]
            shards.append(test.Shard(tests={name: [node]}))
            results.append(
                result(number, {f"{number}.jsonl": run_line(node, "passed")})
            )
        if problem == "case":
            results[0]["reports"].update(results[1]["reports"])
        elif problem == "shard":
            results.append(results[0])
        elif problem == "retry":
            retry = json.loads(run_line(shards[0].nodeids()[0], "xfailed"))
            results[0]["reports"] = {
                "1.jsonl": json.dumps({**retry, "rerun_number": 1})
            }

        def dispatch(workers, told, state, sampling):
            if problem == "restart":
                state.report(1, "ta-lost", 1, {}, {})
                state.report(2, "ta-lost", 2, {}, {})
            state.report(1, "ta-1", 1, {}, {})
            state.report(1, "ta-1", 1, {}, {})
            state.back.extend(results)
            return results

        resources = run.Resources(None, 8, 32768)
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(test, "run", dispatch),
            self.assertLogs(test.log, "DEBUG") as logs,
        ):
            test.execute(
                mock.Mock(), shards, {}, Path(tmp), meter, resources, [], trial=trial
            )
        if problem in ("case", "shard", "retry"):
            message = (
                "retried tests" if problem == "retry" else "expected 8 test runs, got 9"
            )
            self.assertIn(message, " ".join(logs.output))
            self.assertFalse(trial.result)
        else:
            restart = problem == "restart"
            self.assertEqual(
                trial.result["restarted_shards"], [1, 2] if restart else []
            )
            self.assertEqual(trial.result["containers"], 2 if restart else 1)
            self.assertEqual(len(trial.result["shard_stats"]), len(shards))

    def test_execute(self) -> None:
        a, flaky = "test/test_a.py::A::", "test/test_b.py::B::test_flaky"
        ok, bad, gone = f"{a}test_pass", f"{a}test_fail", f"{a}test_gone"
        lost = "test/test_c.py::C::test_lost"
        shards = [
            test.Shard(120.0, {"test_a": [ok, bad, gone]}),
            test.Shard(60.0, {"test_b": [flaky]}),
            test.Shard(30.0, {"test_c": [lost]}),
        ]
        boom = "AssertionError: boom\n\nand more"
        one = [run_line(ok, "passed"), run_line(bad, "failed", boom)]
        two = [run_line(flaky, "failed", "once", at=1), run_line(flaky, "passed", at=2)]
        told = {"a.jsonl": "\n".join(one), "b.jsonl": "\n".join(two)}
        reports = {1: {"a.jsonl": told["a.jsonl"]}, 2: {"b.jsonl": told["b.jsonl"]}}
        codes = {1: 1, 2: 0}
        error = ConnectionError("container lost")

        def ran(number: int, seconds: float) -> Any:
            done = {"shard": number, "code": codes[number], "seconds": seconds}
            output = gzip.compress(f"output {number}\n".encode())
            told = {"reports": reports[number], "output": output}
            # Shard 2 used more cores and memory than a container asks for
            used = {"cores": 2.5 * number, "memory": 9000 * number, "gpu_memory": 512}
            return {**done, **told, **used, "container": f"ta-{number}"}

        workers = mock.MagicMock()
        results = [ran(2, 50.0), error, ran(1, 130.0)]
        runner = workers.return_value.run
        runner.starmap.return_value = results
        runner.get_current_stats.return_value.num_total_runners = 0
        queues = mock.patch.object(test.modal, "Queue").start()
        self.addCleanup(mock.patch.stopall)
        queues.ephemeral.return_value.__enter__.return_value.get_many.return_value = []
        fleet = test.Fleet(workers, workers, APP)
        meter = progress.Meter("L4", Decimal("3.60"))
        asked = run.resources("L4", 4, 16384, test.DEFAULT_CPU_CORES, test.MIB_PER_CORE)
        told_all = {"args": ["-v"], "threads": 4}
        with tempfile.TemporaryDirectory() as tmp:
            kept = Path(tmp, "test-1")
            work = (fleet, shards, told_all, kept, meter, asked, [])
            with self.assertLogs(test.log, "DEBUG") as logs:
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    self.assertEqual(test.execute(*work), 1)
            saved = {str(p.relative_to(kept)): p.read_text() for p in kept.rglob("*.*")}
        logged = [f"{r.levelname} {plain(r.getMessage())}" for r in logs.records]
        expected = [
            "DEBUG shard 2 took 50 s on container ta-2: exit code 0",
            "DEBUG shard 2 used 5.0 cores, 18000 MiB, and 512 MiB of a GPU",
            f"WARNING flaky: {flaky}",
            "ERROR Modal lost a shard: ConnectionError('container lost')",
            "DEBUG shard 1 took 130 s on container ta-1: exit code 1",
            "DEBUG shard 1 used 2.5 cores, 9000 MiB, and 512 MiB of a GPU",
            f"ERROR failed: {bad}",
            "ERROR   AssertionError: boom",
            f"ERROR shard 1 exited 1: 1 test didn't run, see {kept}/shard-1.log",
            "WARNING 1 shard used more than a container's 4 cores",
            "WARNING shard 2 the most, 5.0 cores: see --cpu",
            "WARNING 1 shard used more than a container's 16 GiB of memory",
            "WARNING shard 2 the most, 17.6 GiB: see --memory",
            "DEBUG on 2 L4: 1 s with no L4",  # where the time went: no container came
            # The summary, which nothing follows: the states that need no look, those
            # that fail the run, the directory and the app's address
            "INFO ~$0.00 for 5 tests in 1 s:",
            "INFO 1 passed • 1 flaky",
            "INFO 1 FAILED • 2 NOT RUN",
            f"INFO {kept}",
            f"INFO {APP}",
        ]
        self.assertEqual(logged, expected)
        # Of the states, only those that fail the run have a color
        fine, failed = (r.getMessage() for r in logs.records[15:17])
        dot = logger.dim(" • ")
        self.assertEqual(fine, dot.join(["1 passed", "1 flaky"]))
        self.assertEqual(failed, dot.join(map(logger.red, ["1 FAILED", "2 NOT RUN"])))
        # The first failure and the summary ring the bell. The rows that go on under
        # a line have no start of their own: the last two have a name there
        records = list(enumerate(logs.records))
        ringing = [i for i, r in records if getattr(r, "ring", False)]
        self.assertEqual(ringing, [6, 14])
        under = [i for i, r in records if getattr(r, "continued", False)]
        self.assertEqual(under, [10, 12, 15, 16, 17, 18])
        names = [getattr(r, "margin", None) for r in logs.records[15:]]
        self.assertEqual(names, [None, None, "Logs", "Modal"])
        # The document, on stdout: each test that fails the run, in the shards' order,
        # with the first line of what it said and its shard's output, which a shard
        # that Modal lost has none of
        document = json.loads(stdout.getvalue())
        self.assertLessEqual(document.pop("seconds"), 1)
        states = dict.fromkeys((*test.FINE, *test.FAILED, "not_run"), 0)
        states.update(passed=1, flaky=1, failed=1, not_run=2)
        failing = [
            {"nodeid": bad, "outcome": "failed", "message": "AssertionError: boom"},
            {"nodeid": gone, "outcome": "not_run", "message": ""},
            {"nodeid": lost, "outcome": "not_run", "message": ""},
        ]
        outputs = [f"{kept}/shard-1.log"] * 2 + [None]
        failing = [{**row, "log": log} for row, log in zip(failing, outputs)]
        ended = {
            "exit_code": 1,
            "tests": 5,
            "cost_usd": 0.0,
            "outcomes": states,
            "failures": failing,
            "flaky": [flaky],
            "not_collected": [],
            "logs": str(kept),
            "modal": APP,
        }
        self.assertEqual(document, ended)
        self.assertEqual(list(document), list(ended))  # in this order
        files = {"shard-1.log": "output 1\n", "shard-2.log": "output 2\n"}
        kept_reports = {f"reports/{name}": report for name, report in told.items()}
        self.assertEqual(saved, {**files, **kept_reports})

        # Ctrl-C, before a shard is back, while one is awaited or while one that is
        # back is handled: the summary of the shards handled before, without states
        # if there are none, and the Ctrl-C goes on
        def awaited(calls: Any, **options: Any) -> Any:
            yield ran(2, 50.0)
            raise KeyboardInterrupt

        def handled(calls: Any, **options: Any) -> Any:
            yield ran(2, 50.0)
            with mock.patch.object(test, "outcomes", side_effect=KeyboardInterrupt):
                yield ran(1, 130.0)

        none = mock.Mock(side_effect=KeyboardInterrupt)
        one = ["INFO ~$0.00 for 1 test in 1 s:", "INFO 1 flaky"]
        cases = [
            (none, "no", 5, ["INFO ~$0.00 for 0 tests in 1 s"]),
            (awaited, 1, 4, one),
            (handled, 2, 4, one),
        ]
        for starmap, used, left, counted in cases:
            runner.starmap = starmap
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp, "out")
                work = (fleet, shards, told_all, out, meter, asked, [])
                with self.assertLogs(test.log, "DEBUG") as logs:
                    with contextlib.redirect_stdout(io.StringIO()) as stdout:
                        with self.assertRaises(KeyboardInterrupt):
                            test.execute(*work)
            logged = [f"{r.levelname} {plain(r.getMessage())}" for r in logs.records]
            warned = f"WARNING stopped by Ctrl-C: {left} of 5 tests did not run"
            self.assertIn(warned, logged)
            where = f"DEBUG on {used} L4: 1 s with no L4"
            stopped = [where, *counted, f"INFO {tmp}/out", f"INFO {APP}"]
            self.assertEqual(logged[-len(stopped) :], stopped)
            # The document of those: none failed, and the exit code is Ctrl-C's
            document = json.loads(stdout.getvalue())
            ended = document["exit_code"], document["tests"], document["failures"]
            self.assertEqual(ended, (common.INTERRUPTED, 5 - left, []))
            self.assertEqual(document["flaky"], [flaky] * (5 - left))
            self.assertFalse(any(getattr(r, "ring", False) for r in logs.records))
        # Every state a test can end in, in the summary's order
        d, again = "test/test_d.py::D::test_", "test/test_d.py::D::test_flaky"
        ended = ["passed", "xfailed", "skipped", *test.FAILED]
        lines = [run_line(d + state, state) for state in ended]
        lines += [run_line(again, "failed"), run_line(again, "passed", at=1)]
        reports[1] = {
            "d.jsonl": "\n".join(lines),
            "other.jsonl": run_line(d + "passed", "skipped", at=20),
        }
        back = ran(1, 9.0)
        back["backend_counts"] = {"test/test_d.py": 2}
        runner.starmap = mock.Mock(return_value=[back])
        sent = [d + state for state in (*ended, "flaky", "not_run")]
        shards = [test.Shard(60.0, {"test_d": sent})]
        timings = test.RunTimes("test", {"test_d": times.digest("d")})
        with tempfile.TemporaryDirectory() as tmp:
            # A file that couldn't be collected is in the document as well
            broken = ["test/test_e.py"]
            work = (fleet, shards, told_all, Path(tmp, "out"), meter, asked)
            with self.assertLogs(test.log, "INFO") as logs:
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    self.assertEqual(test.execute(*work, broken, timings=timings), 1)
        group = timings.group("test_d", "pool")
        self.assertEqual(
            timings.observed,
            {
                group: {times.digest(d + "passed"): 30},
                test._skip_group(group): {times.digest(d + "skipped"): 15},
            },
        )
        document = json.loads(stdout.getvalue())
        self.assertEqual(document["outcomes"], dict.fromkeys(states, 1))
        failed = [failure["outcome"] for failure in document["failures"]]
        self.assertEqual(failed, [*test.FAILED, "not_run"])
        self.assertEqual(document["not_collected"], broken)
        summary = [
            "~$0.00 for 10 tests in 1 s:",
            "1 passed • 1 flaky • 1 xfailed • 1 skipped",
            "1 FAILED • 1 ERROR • 1 CRASHED • 1 TIMED OUT • 1 XPASSED • 1 NOT RUN",
        ]
        self.assertEqual([plain(r.getMessage()) for r in logs.records[-5:-2]], summary)
        # A shard that fails though each of its tests reported, as when its process
        # hangs or crashes on its way out, fails the run on its own
        passed = "test/test_e.py::E::test_pass"
        shards = [test.Shard(60.0, {"test_e": [passed]})]
        for code, outcome in ((124, "timed_out"), (1, "crashed")):
            back = result(1, {"e.jsonl": run_line(passed, "passed")}, code=code)
            runner.starmap = mock.Mock(return_value=[back])
            with tempfile.TemporaryDirectory() as tmp:
                work = (fleet, shards, told_all, Path(tmp, "out"), meter, asked, [])
                with self.assertLogs(test.log, "INFO") as logs:
                    with contextlib.redirect_stdout(io.StringIO()) as stdout:
                        timings = test.RunTimes("test", {"test_e": times.digest("e")})
                        self.assertEqual(test.execute(*work, timings=timings), 1)
            group = timings.group("test_e", "pool")
            self.assertEqual(timings.observed, {group: {times.digest(passed): 15}})
            document = json.loads(stdout.getvalue())
            failure = {"nodeid": "shard 1", "outcome": outcome}
            failure |= {"message": f"exited {code}", "log": f"{tmp}/out/shard-1.log"}
            self.assertEqual(document["outcomes"]["passed"], 1)
            self.assertEqual(document["failures"], [failure])
            logged = [plain(record.getMessage()) for record in logs.records]
            self.assertIn("1 SHARD ERROR", logged)

    def test_run_shard(self) -> None:
        one, two = "test/test_a.py::A::test_one", "test/test_a.py::A::test_two"
        three = "test/nn/test_b.py::B::test_three"
        tests = {"test_a": [one, two], "nn/test_b": [three]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "test").mkdir()
            (root / "test/run_test.py").write_text(RUN_TEST)
            there = {"ROOT": str(root), "DISABLED": "print('fetched', flush=True)"}
            modal_sets = {"PYTHONPATH": "/pkg/:/root/", "MODAL_TASK_ID": "ta-9"}
            # As many threads as the container has cores, for each library
            modal_sets |= {"OMP_NUM_THREADS": "64", "OPENBLAS_NUM_THREADS": "64"}
            there["TELL_SECONDS"] = 0.1
            there["GPU_MEMORY"] = "echo 512 4096"  # stands in for nvidia-smi
            queues = mock.patch.object(worker.modal, "Queue")
            with mock.patch.multiple(worker, **there), queues as queue:
                with mock.patch.dict(os.environ, modal_sets):
                    started = worker.Worker()
                    # Single-process shard with 5 threads and 3 concurrent slots
                    ran = started.run(3, tests, "qu-1", 5, ["-k", "x"], slots=3)
                    # The container says on the queue that it starts the shard, in
                    # which of its slots, and then how far its test files are: one
                    # test of test_a has ended, test_a is still running with test_two
                    # in flight, and nn/test_b finished
                    queue.from_id.assert_called_once_with("qu-1")
                    put = queue.from_id.return_value.put
                    said = [call.args[0] for call in put.call_args_list]
                    self.assertEqual(said[0], (3, "ta-9", 1, {}, {}))
                    running = {"test_a": worker.identity(two)}
                    self.assertEqual(said[-1], (3, "ta-9", 1, {"test_a": 1}, running))
                    put.assert_called_with(said[-1], block=False)
                    # A shard has the lowest slot that no shard beside it has: the
                    # one this shard had, and again the one that a shard leaves
                    with contextlib.ExitStack() as beside:
                        with worker.slot() as left:
                            taken = left, beside.enter_context(worker.slot())
                            self.assertEqual(taken, (1, 2))
                        with worker.slot() as freed:
                            self.assertEqual(freed, 1)
                    # One that hangs is given up on, with every process it started,
                    # and one that can't say how far it is runs all the same
                    put.side_effect = ConnectionError("no queue")
                    with mock.patch.object(worker, "GIVE_UP_SECONDS", 2):
                        hung = started.run(4, tests, "qu-1", 5, ["--hang"])
        self.assertEqual((ran["shard"], ran["code"], ran["container"]), (3, 3, "ta-9"))
        printed = gzip.decompress(ran["output"]).decode().splitlines()
        self.assertEqual((printed[0], printed[-1], len(printed)), ("fetched", "ran", 6))
        self.assertGreater(ran["seconds"], 0)
        # What the shard used: memory is the machine's, as a container reads its own
        self.assertGreater(ran["memory"], 0)
        self.assertGreaterEqual(ran["cores"], 0)
        self.assertEqual(ran["gpu_memory"], 4096)
        launched = json.loads(ran["reports"]["test_a-1.report.jsonl"])
        ours, theirs = launched["argv"][:6], launched["argv"][6:]
        reports = ours.pop(2).removeprefix("--save-torchci-reports=")
        self.assertEqual(Path(reports).name, "reports")
        named = ["--keep-going", "--pipe-logs", "-i", "test_a", "nn/test_b"]
        self.assertEqual(ours, named)
        ids = theirs.pop(1).removeprefix("--nodeid-file=")
        self.assertEqual(Path(ids).parent, Path(reports).parent)
        lists = ["--", "-p", "no:prune_skips_plugin", "--import-slow-tests"]
        self.assertEqual(theirs, [*lists, "--import-disabled-tests", "-k", "x"])
        self.assertEqual(json.loads(launched["ids"]), [one, two, three])
        self.assertEqual((launched["cwd"], launched["PYTHONPATH"]), (str(root), None))
        # run_test.py runs serially with NUM_PARALLEL_PROCS=slots, and every
        # library gets the requested thread count
        sized = launched["sized"]
        self.assertEqual(sized.pop("PYTORCH_TEST_RUN_EVERYTHING_IN_SERIAL"), "1")
        self.assertEqual(sized.pop("NUM_PARALLEL_PROCS"), "3")
        libraries = {"OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"}
        self.assertLessEqual(libraries, sized.keys())
        self.assertEqual(set(sized.values()), {"5"})
        hung_launched = json.loads(hung["reports"]["test_a-1.report.jsonl"])
        self.assertNotIn("NUM_PARALLEL_PROCS", hung_launched["sized"])
        self.assertEqual((hung["shard"], hung["code"]), (4, None))
        # A container fetches CI's list of disabled tests once
        self.assertNotIn(b"fetched", gzip.decompress(hung["output"]))
        gone(self, hung_launched["child"])

    def test_allows(self) -> None:
        # What ALLOWS reads of run_test.py: the backends that test_distributed runs
        # a file on here, and the files whose handler runs each test in a process
        mpiexec = "/usr/bin/mpiexec"
        cases = [
            ("linux", None, ["test", "gloo", "nccl"]),
            ("linux", mpiexec, ["test", "mpi", "gloo", "nccl"]),
            ("win32", mpiexec, ["gloo"]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "run_test.py").write_text(RULES)
            for platform, found, backends in cases:
                here = f"import shutil, sys; sys.platform = {platform!r}; "
                here += f"shutil.which = lambda name: {found!r}; "
                command = [sys.executable, "-c", here + worker.ALLOWS]
                output = {"capture_output": True, "text": True, "check": True}
                allows = json.loads(subprocess.run(command, cwd=tmp, **output).stdout)
                (envs,) = allows["distributed"].values()
                self.assertEqual([env["BACKEND"] for env in envs], backends)
                self.assertEqual(allows["subproc"], ["test_sub", "test_sup"])

    def test_sharded(self) -> None:
        slow = [("big::slow1", 90.0), ("big::slow2", 90.0)]
        timed = {
            "big": [*slow, *((f"big::s{n}", 30.0) for n in range(1, 5))],
            "small_a": [("small_a::0", 20.0)],
            "small_b": [("small_b::0", 25.0)],
            "solo": [("solo::0", 15.0), ("solo::1", 15.0)],
            "huge": [("huge::0", 400.0)],
        }
        serial, starts = {"big": {"big::s4"}}, {"big": 20.0}
        shards = test.sharded(timed, ["solo"], serial, 10, starts=starts, solo_slots=4)
        # Each test is in one shard: a solo one if its file runs alone, or if it is
        # marked @serialTest
        sent = sorted(nodeid for shard in shards for nodeid in shard.nodeids())
        self.assertEqual(sent, sorted(n for tests in timed.values() for n, _ in tests))
        solo = [n for shard in shards if shard.pool == "solo" for n in shard.nodeids()]
        self.assertEqual(sorted(solo), ["big::s4", "solo::0", "solo::1"])
        # The longest shard first, with its file's start
        first = shards[0].tests, shards[0].seconds
        self.assertEqual(first, ({"huge": ["huge::0"]}, 400.0 + test.START_SECONDS))
        # A file is cut by its work: big's 270 s for the pool, which take 20 s to
        # start, in two, each with one of its slow tests
        pool = [shard.tests for shard in shards if shard.pool == "pool"]
        halves = [tests["big"] for tests in pool if "big" in tests]
        self.assertEqual([sum("slow" in n for n in half) for half in halves], [1, 1])
        # A cut keeps the tests in the order they were collected in
        ordered = [("A::t1", 10.0), ("A::t2", 50.0), ("B::t1", 40.0), ("B::t2", 20.0)]
        cut = [ids for _, _, ids in test._pack_file("f", ordered, 5.0, 2)]
        self.assertEqual(cut, [["A::t1", "A::t2"], ["B::t1", "B::t2"]])
        # Tests that take no time, as those that skip, are spread over the cuts
        idle = [(f"zero_{i}", 0.0) for i in range(30)]
        skewed = [("a", 10.02), ("b", 10.01), ("c", 10.00), *idle]
        cut = test._pack_file("f", skewed, 5.0, 3)
        self.assertEqual([len(ids) for _, _, ids in cut], [11, 11, 11])
        # A test longer than a shard is one of its own, and makes no more of the
        # rest: 600 s beside 790 s of short tests are 1 + 7 shards
        short = [(f"x::{i}", 10.0) for i in range(79)]
        shards = test.sharded({"x": [("x::big", 600.0), *short]}, [], {}, None)
        self.assertEqual((len(shards), shards[0].tests), (8, {"x": ["x::big"]}))
        rest = [shard.seconds - test.START_SECONDS for shard in shards[1:]]
        self.assertTrue(110.0 <= min(rest) <= max(rest) <= 120.0, rest)
        # ... nor where the slots are few
        short = [(f"x::{i}", 20.0) for i in range(4)]
        shards = test.sharded({"x": [("x::big", 600.0), *short]}, [], {}, 1)
        self.assertEqual(len(shards), 2)
        x = [("x::big", 600.0), *((f"x::{i}", 10.0) for i in range(24))]
        y = [(f"y::{i}", 10.0) for i in range(36)]
        shards = test.sharded({"x": x, "y": y}, [], {}, 3)
        self.assertEqual(sorted(file for s in shards for file in s.tests), list("xxyy"))

    def test_capped(self) -> None:
        # Slots that bind a little make shards longer, MAX_BOUND_SHARD_SECONDS at
        # most, before they come in waves: 800 s on 4 slots are 4 shards
        heavy = {"f": [(f"f::t{i}", 10.0) for i in range(80)]}
        bound = test.sharded(heavy, [], {}, slots=4, starts={"f": 20.0})
        self.assertEqual(len(bound), 4)
        longest = round(bound[0].seconds)
        self.assertEqual(test.wall_seconds(bound, cap=2, procs=2), longest)
        # 2000 s on 2 slots come in waves, which a run's estimate counts
        heavier, starts = {"f": [(f"f::t{i}", 20.0) for i in range(100)]}, {"f": 10.0}
        waves = test.sharded(heavier, [], {}, slots=2, starts=starts)
        self.assertEqual(len(waves), 10)
        longest = round(waves[0].seconds)
        self.assertGreater(test.wall_seconds(waves, cap=1, procs=2), longest)
        # Without a cap, the work alone sizes the shards: MIN_SHARD_SECONDS each,
        # and SOLO_MIN_SHARD_SECONDS for those that have a container to themselves
        free = {"slots": None, "starts": starts, "solo_slots": None}
        shards = test.sharded(heavier, [], {}, **free)
        self.assertEqual(len(shards), round(2000.0 / test.MIN_SHARD_SECONDS))
        longest = round(shards[0].seconds)
        self.assertEqual(test.wall_seconds(shards, cap=None, procs=3), longest)
        solo = test.sharded(heavier, ["f"], {}, **free)
        self.assertEqual(len(solo), round(2000.0 / test.SOLO_MIN_SHARD_SECONDS))
        # What they cost: their seconds, and each container's handover
        rate, seconds = Decimal("3.60"), sum(shard.seconds for shard in solo)
        for cap, containers in ((None, len(solo)), (2, 2)):
            billed = seconds + containers * test.HANDOVER_SECONDS
            price = float(test.priced(solo, rate, procs=3, cap=cap))
            self.assertAlmostEqual(price, float(rate) * billed / 3600, places=6)
        # A big file among small ones: where the slots bind, neither starves the
        # other of them
        mixed = {f"small_{i}": [(f"small_{i}::t0", 90.0)] for i in range(50)}
        mixed["big"] = [(f"big::t{i}", 10.0) for i in range(500)]
        shards = test.sharded(mixed, [], {}, slots=50, starts={"big": 20.0})
        self.assertLessEqual(len(shards), 50)
        longest = max(shard.seconds for shard in shards)
        self.assertLessEqual(longest, test.MAX_BOUND_SHARD_SECONDS + 20.0)
        # However small its files, a shard has MAX_FILES_PER_SHARD at most
        tiny = {f"t{i}": [(f"t{i}::0", 2.0)] for i in range(500)}
        shards = test.sharded(tiny, [], {}, slots=20)
        self.assertEqual(len(shards), math.ceil(500 / test.MAX_FILES_PER_SHARD))
        varied = {f"med_{i}": [(f"med_{i}::0", 120.0)] for i in range(8)}
        varied |= {f"tiny_{i}": [(f"tiny_{i}::0", 1.0)] for i in range(56)}
        for packed in (shards, test.sharded(varied, [], {}, slots=4)):
            most = max(len(shard.tests) for shard in packed)
            self.assertLessEqual(most, test.MAX_FILES_PER_SHARD)
        # A packing that caps what a bucket holds counts what takes no time too
        sizes = [10.0, 10.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        buckets = [bucket for _, bucket in test._lpt_pack(sizes, float, 2, max_items=3)]
        packed = [size for bucket in buckets for size in bucket]
        self.assertEqual(sorted(packed), sorted(sizes))
        self.assertEqual((len(buckets), max(map(len, buckets))), (3, 3))
        # Only positive limits apply to collection
        caps = [test.container_cap(n) for n in (None, 0, -5, 12)]
        self.assertEqual(caps, [None, None, None, 12])
        # It caps the containers of both pools: with one, the pools take turns
        pool = test.Shard(100.0, {"p": ["p::0"]}, "pool")
        both = [pool, test.Shard(100.0, {"s": ["s::0"]}, "solo")]
        turns = [(1, 1, 1, 200), (1, 3, 1, 200), (2, 3, 2, 100)]
        for cap, procs, containers, seconds in turns:
            self.assertEqual(test.containers_needed(both, cap, procs), containers)
            self.assertEqual(test.wall_seconds(both, cap, procs), seconds)
        # The pools share it by their work, as for all of test/: 960 pool shards
        # and 139 solo ones under 160. A pool on its own has all of it
        split = test.split_cap(960, 139, 203_128.0, 32_591.0, 160, 3)
        self.assertEqual(split, (108, 52))
        self.assertEqual(test.split_cap(600, 0, 100_000.0, 0.0, 160, 3), (160, 0))
        self.assertEqual(test.split_cap(0, 200, 0.0, 50_000.0, 160, 3), (0, 160))
        # A cap that doesn't bind changes nothing of the plan
        names = [f"f{i}" for i in range(10)]
        files = {n: [f"test/{n}.py::T::t{j}" for j in range(18)] for n in names}
        history = measurements({nid: 10.0 for ids in files.values() for nid in ids})
        found = test.Found(kept=files, starts=dict.fromkeys(files, test.START_SECONDS))
        size = run.resources("L4", 4, 16384)
        plans = [
            test.plan(found, size, 3, cap, history, {}, rate=rate)[0]
            for cap in (160, 0)
        ]
        capped, free = ([shard.seconds for shard in plan] for plan in plans)
        self.assertEqual(capped, free)

    @parametrize(
        "gpu,number,seconds,expected",
        [
            (None, 80, 155, 1),
            ("L4", 80, 155, 2),
            ("L4", 200, 155, 5),
            ("L4", 80, 140, None),
        ],
    )
    def test_auto_containers(
        self, gpu: str | None, number: int, seconds: int, expected: int | None
    ) -> None:
        names = {"a": [f"a::{i}" for i in range(number)], "b": ["b::0"]}
        found = test.Found(kept=names)
        timings = measurements({**dict.fromkeys(names["a"], 10), "b::0": seconds})
        size = run.resources(gpu, 8, 32768)
        procs = test.at_once(size, quiet=True)
        rate = Decimal(1)

        def plan(cap: int | None) -> tuple[list[test.Shard], int | None]:
            return test.plan(found, size, procs, cap, timings, {}, rate=rate)

        free, limit = plan(0)
        self.assertIsNone(limit)
        shards, cap = plan(None)
        self.assertEqual(cap, expected)
        self.assertCountEqual(
            [nid for shard in shards for nid in shard.nodeids()], [*names["a"], "b::0"]
        )
        if cap is None:
            self.assertEqual(shards, free)
        else:
            self.assertLessEqual(test.containers_needed(shards, None, procs), cap)
            self.assertLess(
                test.priced(shards, rate, procs), test.priced(free, rate, procs)
            )
            self.assertLessEqual(
                test.wall_seconds(shards, cap, procs),
                1.05 * test.wall_seconds(free, None, procs),
            )
        self.assertEqual(plan(-1), (free, None))
        self.assertEqual(plan(1)[1], 1)

    @parametrize("isolated", [1, 2])
    def test_auto_containers_direct(self, isolated: int) -> None:
        batch = [f"a::{i}" for i in range(80)]
        found = test.Found(kept={"a": batch, "b": ["b::slow"]})
        direct = {f"c{i}": [f"c{i}::named"] for i in range(isolated)}
        ids = [*batch, *(tests[0] for tests in direct.values())]
        timings = measurements({**dict.fromkeys(ids, 10), "b::slow": 155})
        shards, cap = test.plan(
            found,
            run.resources("L4", 8, 32768),
            3,
            None,
            timings,
            direct,
            rate=Decimal(1),
        )
        # Each named test needs its own container, however little work it adds.
        self.assertEqual(cap, 2 + isolated)
        self.assertEqual(test.shard_caps(shards, cap, 3), (2, isolated))
        self.assertEqual(test.containers_needed(shards, None, 3), cap)
        self.assertEqual(test.wall_seconds(shards, cap, 3), 168)

    def test_auto_containers_partial_occupancy(self) -> None:
        durations = [10, 10, 10, 70, 120, 120, 190, 240, 240]
        ids = [f"test/f{i}.py::test_x" for i in range(len(durations))]
        found = test.Found(kept={f"f{i}": [nid] for i, nid in enumerate(ids)})
        resources = run.resources("L4", 4, 16384)
        timings = measurements(dict(zip(ids, durations)))
        rate = Decimal(3600)
        shards, cap = test.plan(found, resources, 3, None, timings, {}, rate=rate)
        # The last container only runs one short file. Packing it into the others
        # would extend their lifetime by more than the cost of that container.
        self.assertIsNone(cap)
        self.assertEqual(test.priced(shards, rate, 3), 248 + 128 + 18 + 3 * 15)
        self.assertEqual(test.priced(shards[:1], rate, 3), 248 + 15)

    @parametrize("limit,parts", [(None, 6), (0, 4), (2, 4)])
    def test_auto_containers_fill_slots(self, limit: int | None, parts: int) -> None:
        ids = [f"test/a.py::test_{i}" for i in range(48)]
        found = test.Found(kept={"a": ids})
        timings = measurements(dict.fromkeys(ids, 10))
        resources = run.resources("L4", 4, 16384)
        rate = Decimal(3600)
        shards, cap = test.plan(found, resources, 3, limit, timings, {}, rate=rate)
        self.assertCountEqual([nid for s in shards for nid in s.nodeids()], ids)
        self.assertEqual(len(shards), parts)
        self.assertEqual(test.containers_needed(shards, cap, 3), 2)
        wall = 88 if limit is None else 128
        self.assertEqual(test.wall_seconds(shards, cap, 3), wall)
        self.assertEqual(test.priced(shards, rate, 3), 2 * (wall + 15))

    def test_auto_containers_mixed(self) -> None:
        shared = [f"a::{i}" for i in range(80)]
        found = test.Found(
            kept={"a": [*shared, "a::serial"]}, serial={"a": {"a::serial"}}
        )
        timings = measurements(
            {**dict.fromkeys(shared, 10), "a::serial": 500, "b::named": 10}
        )
        extra = test.Shard(10, {"a": ["a::extra"]}, "solo", ("A",))
        shards, cap = test.plan(
            found,
            run.resources("L4", 4, 16384),
            3,
            None,
            timings,
            {"b": ["b::named"]},
            rate=Decimal(1),
            extra_shards=[extra],
            unset_env={"b": ("B",)},
        )
        # A long serial test leaves room for a second wave in the time budget.
        # Automatic sizing still leaves room to start every shard at once.
        self.assertEqual(cap, 5)
        self.assertEqual(test.shard_caps(shards, cap, 3), (2, 3))
        pool, solo = test.by_pool(shards)
        self.assertEqual(len(pool), 6)
        self.assertCountEqual([nid for s in pool for nid in s.nodeids()], shared)
        self.assertCountEqual(
            [(s.nodeids(), s.unset_env) for s in solo],
            [(["a::serial"], ()), (["a::extra"], ("A",)), (["b::named"], ("B",))],
        )

    def test_run_pools(self) -> None:
        queues = mock.patch.object(test.modal, "Queue").start()
        mock.patch.object(progress, "POLL_SECONDS", 0.01).start()
        self.addCleanup(mock.patch.stopall)
        queues.ephemeral.return_value.__enter__.return_value.get_many.return_value = []
        order: list[str] = []  # the pools, as each starts on its shards and ends

        def pool_of(name: str) -> Any:
            """Stands in for a pool's class on Modal: its shards come back at once."""
            workers = mock.MagicMock()
            method = workers.return_value.run
            method.get_current_stats.return_value.num_total_runners = 2

            def starmap(calls: Any, **options: Any) -> Any:
                order.append(name)
                yield from (result(number, container=name) for number, *_ in calls)
                order.append(name)

            method.starmap.side_effect = starmap
            return workers

        def ran(shards: list[Any], cap: int, procs: int, same: bool = False) -> Any:
            """The state of a run of the shards, and its pools' methods."""
            pool = pool_of("pool")
            solo = pool if same else pool_of("solo")
            meter = progress.Meter("L4", Decimal("1.00"))
            state = progress.Running(meter, shards, max_containers=cap, procs=procs)
            back = test.run(test.Fleet(solo, pool, ""), {"threads": 4}, state)
            numbers = list(range(1, len(shards) + 1))
            self.assertEqual(sorted(shard["shard"] for shard in back), numbers)
            return state, pool.return_value.run, solo.return_value.run

        # The pools run at once, each on its own shards. Those of the concurrent
        # pool are told how many share a container
        shards = [test.Shard(10.0, {"a": ["a::1"]}, "pool")]
        shards += [test.Shard(5.0, {"b": ["b::1"]}, "solo")]
        _, *methods = ran(shards, cap=4, procs=2)
        told = [method.starmap.call_args.kwargs["kwargs"] for method in methods]
        self.assertEqual(told, [{"threads": 4, "slots": 2}, {"threads": 4}])
        self.assertEqual([method.starmap.call_count for method in methods], [1, 1])
        # A cap that binds is split between them
        many = [test.Shard(100.0, {f"p{i}": [f"p{i}::0"]}, "pool") for i in range(12)]
        many += [test.Shard(100.0, {f"s{i}": [f"s{i}::0"]}, "solo") for i in range(6)]
        for method in ran(many, cap=4, procs=3)[1:]:
            method.autoscaler.update.assert_called_once_with(max_containers=2)
        legacy = mock.Mock(spec=["run", "update_autoscaler"])
        legacy.run = mock.Mock(spec=["update_autoscaler"])
        test._set_max_containers(legacy, 7)
        legacy.update_autoscaler.assert_called_once_with(max_containers=7)
        legacy.run.update_autoscaler.assert_not_called()
        # The selected cap also reaches a fleet booted with no limit for collection.
        _, pool, _ = ran(many[:12], cap=3, procs=3)
        pool.autoscaler.update.assert_called_once_with(max_containers=3)
        _, _, solo = ran(many[12:], cap=2, procs=3)
        solo.autoscaler.update.assert_called_once_with(max_containers=2)
        # With one container, the pools take turns
        del order[:]
        ran(shards, cap=1, procs=3)
        self.assertEqual(order, ["pool", "pool", "solo", "solo"])
        # Without a concurrent pool, the shards are one pool's: its containers
        # are counted once, if Modal was asked for them before the shards were back
        state, method, _ = ran(shards, cap=4, procs=1, same=True)
        self.assertEqual(method.starmap.call_count, 1)
        self.assertEqual(method.starmap.call_args.kwargs["kwargs"], {"threads": 4})
        self.assertLessEqual(state.meter.containers, 2)

    def test_targets(self) -> None:
        a = "test/a.py"
        # A target that a broader one covers goes: a file covers its classes and
        # tests, a class its tests, and a test its parametrizations
        tests, classes = [f"{a}::Cls::test_1", f"{a}::Cls::test_10"], [f"{a}::Cls"]
        classes += [f"{a}::ClsExtended"]  # neither covers the other, as for the tests
        cases = [
            ([f"{a}::Cls::test_1", a, a], [a]),
            ([f"{a}::Cls::test_1", f"{a}::Cls"], [f"{a}::Cls"]),
            ([f"{a}::Cls::test_1[x]", f"{a}::Cls::test_1"], [f"{a}::Cls::test_1"]),
            (tests, tests),
            (classes, classes),
        ]
        for targets, kept in cases:
            self.assertEqual(test.prune_targets(targets), kept)
        # A node id names one test, a :: in its name or not, or a class or a file
        cuspy = "test/profiler/test_cuspy.py::TestCuspyRecordsCUDA::test_cuspy_external_correlation_not_started"
        tests = [
            cuspy,
            "test/test_nn.py::TestNN::testBroadcast",
            "test/test_nn.py::Outer::Inner::test_nested",
            "test/test_foo.py::test_standalone[1]",
            "test/test_nn.py::TestNN::test_param[a::b]",
            "test/a.py::TestA::testFoo_at::kCPU",
            "test/test_a.py::test_fn_at::kCPU",
        ]
        ser, ops = "test/test_serialization.py::TestSerialization", "test/test_ops.py"
        others = [ops, ser, "test/test_nn.py::Outer::Inner"]
        self.assertEqual([t for t in tests if not test.is_qualified_test(t)], [])
        self.assertEqual([t for t in others if test.is_qualified_test(t)], [])
        # pytest's arguments that can leave tests out, and those that can't
        filters = [["-k", "linear"], ["-klinear"], ["-m", "not slow"], ["--lf"]]
        filters += [["-p", "my_plugin"], ["--deselect=test/a.py::test_x"]]
        filters += [["--hw-classification", "CUDA"]]
        shows = [[], ["-s", "-vv"], ["--tb=short", "-x"], ["-rfEX"], ["-rp"], ["--pdb"]]
        self.assertEqual([args for args in filters if not test.filters_tests(args)], [])
        self.assertEqual([args for args in shows if test.filters_tests(args)], [])
        # Tests named in full run without collecting their file. Unless something
        # could leave one out, or make several of one: pytest's arguments, your
        # variables, or pytest's own parametrization, which a test without its
        # brackets may have
        transforms = "test/distributions/test_transforms.py::test_inv_shape_cache"
        named = {"profiler/test_cuspy": [cuspy]}
        asked = {"test_serialization": [ser], "test_ops": [ops]}
        asked["distributions/test_transforms"] = [transforms]
        self.assertEqual(test.partition(named | asked, ["-s", "-v"]), (named, asked))
        bracketed = {"distributions/test_transforms": [f"{transforms}[ExpTransform]"]}
        self.assertEqual(test.partition(bracketed, []), (bracketed, {}))
        self.assertEqual(test.partition(named, ["-k", "foo"]), ({}, named))
        yours = {"PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION": "GENERIC"}
        self.assertEqual(test.partition(named, [], caller_env=yours), ({}, named))
        # --no-periodic's marker joins the one among pytest's arguments
        marker = test.EXCLUDE_PERIODIC_MARKER
        self.assertEqual(test.with_marker(["-v"], marker), ["-v", "-m", marker])
        for args in (["-m", "cuda", "-v"], ["-mcuda", "-v"]):
            joined = ["-v", "-m", f"(cuda) and ({marker})"]
            self.assertEqual(test.with_marker(args, marker), joined)
        # The node ids of a file that also runs whole, under ramjet's defaults: they
        # run without them
        torch = "test/test_torch.py"
        both = {"test_torch": [torch, f"{torch}::TestCPU::test_x"]}
        names = {**both, "test_only_node": ["test/test_only_node.py::TestA::test_y"]}
        cuda = {"PYTORCH_TESTING_DEVICE_ONLY_FOR": "cuda"}
        extra = {"test_torch": [f"{torch}::TestCPU::test_x"]}
        self.assertEqual(test.overridden_targets(names, cuda), extra)
        self.assertEqual(test.overridden_targets(both, {}), {})

    def test_narrow_targets(self) -> None:
        # How torchci identifies a test: by its file, innermost class and name,
        # which a :: may be part of
        identities = {
            "test/a.py::Outer::Inner::test_fn[x::y]": ("Inner", "test_fn[x::y]"),
            "test/a.py::test_fn_at::kCPU": ("", "test_fn_at::kCPU"),
            "test/a.py::TestA::testFoo_at::kCPU": ("TestA", "testFoo_at::kCPU"),
        }
        for nodeid, named in identities.items():
            self.assertEqual(worker.identity(nodeid), ("test/a.py", *named))
        # pytest's targets for a shard of one file's tests: the tests, if they are
        # few, else the one class or function they are of. None where there is
        # none, or where pytest can't take one: with a :: or a newline in a test's
        # name, the test's class at most
        a, many = "test/test_a.py::", range(worker.DIRECT_TARGET_LIMIT + 1)
        cases = [
            ([f"{a}A::test_1", f"{a}B::test_2"], ["A::test_1", "B::test_2"]),
            ([f"{a}Outer::Inner::test_x"], ["Outer::Inner::test_x"]),
            ([f"{a}A::test_{i}" for i in many], ["A"]),
            ([f"{a}Outer::Inner::test_{i}" for i in many], ["Outer"]),
            ([f"{a}test_fn[{i}]" for i in many], ["test_fn"]),
            ([*(f"{a}A::test_{i}" for i in many), f"{a}B::test_0"], []),
            ([f"{a}A::test_at::kCPU"], ["A"]),
            ([f"{a}A::test_# CHECK: 1\n# CHECK: 2"], ["A"]),
            ([f"{a}test_fn_at::kCPU"], []),
        ]
        for ids, targets in cases:
            narrowed = worker.narrow_targets({"test_a": ids})
            self.assertEqual(narrowed, [f"test_a.py::{target}" for target in targets])
        files = {"test_a": [f"{a}A::test_1"], "test_b": ["test/test_b.py::B::test_2"]}
        self.assertEqual(worker.narrow_targets(files), [])

    def test_gather(self) -> None:
        # A file's start in a shard, from how long listing its tests took: a fork
        # of collect.py had torch imported, a process of its own did not
        def listed(name: str, seconds: float, **how: bool) -> Any:
            ran = {"alone": False, "runs": True, "forked": False, "subproc": False}
            said = {"ids": [f"test/{name}.py::T::test"], "serial": [], "error": ""}
            took = {"seconds": seconds, "container": "ta-1"}
            return {"name": name, **took, **said, **ran, **how}

        files = [listed("test_forked", 4.0, forked=True), listed("test_cold", 4.0)]
        files += [listed("test_slow", 30.0, subproc=True)]
        expected = {file["name"]: file["ids"].copy() for file in files}
        # pytest plugins can repeat an item. Each shard selects every copy of an ID.
        files[0]["ids"] *= test.MIN_COLD_TESTS
        asked = {file["name"]: [f"test/{file['name']}.py"] for file in files}
        meter = progress.Meter("L4", Decimal("1.00"))
        with mock.patch.object(test, "collect", return_value=files):
            size = run.resources("L4", 8, None)
            found = test.gather(mock.MagicMock(), size, asked, [], meter)
        start, share = test.START_SECONDS, test.COLLECT_STARTUP_RATIO
        starts = {"test_forked": start + share * 4.0, "test_cold": start}
        self.assertEqual(found.starts, {**starts, "test_slow": share * 30.0})
        self.assertEqual(found.subproc, {"test_slow"})
        self.assertEqual(found.kept, expected)

    def test_container_env(self) -> None:
        only = "PYTORCH_TESTING_DEVICE_ONLY_FOR"
        exclude = "PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION"
        cuda, generic = {only: "cuda"}, {exclude: "GENERIC"}
        whole = {"test_nn": ["test/test_nn.py"]}

        def env(environ: dict[str, str], gpu: str | None = "L4", **asked: Any) -> Any:
            """What the containers get for a file of a directory, or as asked."""
            names, args = asked.get("names", whole), asked.get("args", [])
            dirs = asked.get("dirs", {"test_nn"})
            return test.container_env(environ, gpu, names, args, dir_files=dirs)

        # Of your variables, those that torch and its tests read, but for secrets
        yours = {"PYTORCH_TEST_WITH_SLOW": "1", "TORCH_LOGS": "+dynamo"}
        others = {"PATH": "/bin", "TORCH_TCPSTORE_TLS_KEY": "secret"}
        self.assertEqual(env(yours | others, gpu=None), (yours, {}, {}))
        # On a GPU, CUDA CI's defaults: a directory's files run without their CPU
        # tests and their GENERIC classes, which a file named on its own keeps
        self.assertEqual(env({}), ({}, cuda | generic, {}))
        self.assertEqual(env({}, dirs=set()), ({}, cuda, {}))
        # Your own value takes a default's place, an empty one too
        for value in ("", "cpu"):
            yours = {only: value, exclude: value}
            self.assertEqual(env(yours), (yours, {}, {}))
        yours = {"PYTORCH_TESTING_DEVICE_EXCEPT_FOR": "cuda"}
        self.assertEqual(env(yours), (yours, generic, {}))
        # The GENERIC classes stay where CI keeps them, or pytest is told which run
        keeps = [({}, ["--hw-classification", "GENERIC"])]
        keeps += [({}, ["--hw-classification=GENERIC"])]
        keeps += [({}, ["--rerun-disabled-tests"])]
        keeps += [({"PYTORCH_TEST_RERUN_DISABLED_TESTS": "1"}, [])]
        keeps += [({"PYTORCH_TEST_WITH_SLOW_GRADCHECK": "1"}, [])]
        for yours, args in keeps:
            self.assertEqual(env(yours, args=args), (yours, cuda, {}))
        # Node ids get neither default: beside files that do, they run without
        specific = {"test_a": ["test/test_a.py::A::test_1"]}
        specific["test_b"] = ["test/test_b.py::B"]
        self.assertEqual(env({}, names=specific), ({}, {}, {}))
        mixed = {"test_dir": ["test/test_dir.py"], "test_named": ["test/test_named.py"]}
        mixed["test_node"] = ["test/test_node.py::TestCPU::test_x"]
        unset = {"test_named": (exclude,), "test_node": (only, exclude)}
        got = env({}, names=mixed, dirs={"test_dir"})
        self.assertEqual(got, ({}, cuda | generic, unset))
        # In a container, a shard runs without the variables it is to drop, and
        # without Modal's PYTHONPATH
        there = {"PYTHONPATH": "/root", only: "cuda", "PYTORCH_TEST_WITH_SLOW": "1"}
        with mock.patch.dict(os.environ, there):
            kept = worker.environ([only])
        self.assertEqual(kept.keys() & there.keys(), {"PYTORCH_TEST_WITH_SLOW"})

    def test_kill_tree_kills_nested_session_grandchild(self) -> None:
        if not Path("/proc").is_dir():
            self.skipTest("Linux /proc required")
        for hard_root in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                grandchild_pid_file = Path(tmp) / "grandchild.pid"
                grandchild_code = (
                    "import signal, time; "
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    "signal.signal(signal.SIGINT, signal.SIG_IGN); "
                    "time.sleep(120)"
                )
                child_code = (
                    "import signal, subprocess, sys, time; "
                    "from pathlib import Path; "
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    f"p = subprocess.Popen([sys.executable, '-c', {grandchild_code!r}], "
                    "start_new_session=True); "
                    f"Path({str(grandchild_pid_file)!r}).write_text(str(p.pid)); "
                    "time.sleep(120)"
                )
                proc = subprocess.Popen(
                    [sys.executable, "-c", child_code], start_new_session=True
                )
                deadline = time.monotonic() + 10
                while not grandchild_pid_file.exists():
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.05)
                grandchild_pid = int(grandchild_pid_file.read_text())
                status, _ = worker.kill_tree(proc, grace=0.2, hard_root=hard_root)
                self.assertNotEqual(os.waitstatus_to_exitcode(status), 0)
                gone(self, grandchild_pid)


@skipIfWindows(msg="ramjet runs on Linux and macOS")
@unittest.skipUnless(HAS_MODAL, "needs modal")
class TestShard(TestCase):
    """What a container makes of a shard that goes wrong. SHARD stands in for
    run_test.py, and a test gets 2 s."""

    hw_classification = HardwareClassification.GENERIC

    def setUp(self) -> None:
        super().setUp()
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        (self.root / "test/test-reports").mkdir(parents=True)
        (self.root / "test/run_test.py").write_text(SHARD)
        there = {"ROOT": str(self.root), "TELL_SECONDS": 0.1, "GPU_MEMORY": "true"}
        there |= {"TEST_TIMEOUT_SECONDS": 2, "SLOW_TEST_TIMEOUT_SECONDS": 6}
        for patcher in [
            mock.patch.multiple(worker, **there),
            mock.patch.object(worker.modal, "Queue"),
            mock.patch.dict(os.environ),
        ]:
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop("PYTORCH_TEST_WITH_SLOW", None)

    def run_shard(
        self, tests: dict[str, list[str]], **env: str
    ) -> tuple[Any, str, dict[str, str]]:
        """A shard's answer, what it printed, and how each of its tests ended."""
        started = worker.Worker()
        started.fetched = True  # CI's list of disabled tests
        with mock.patch.dict(os.environ, env):
            ran = started.run(1, tests, "qu-1", 2, [])
        sent = [nodeid for ids in tests.values() for nodeid in ids]
        verdicts = test.outcomes(ran["reports"], sent)
        ended = {nodeid: outcome for nodeid, (outcome, _) in verdicts.items()}
        return ran, gzip.decompress(ran["output"]).decode(), ended

    def launches(self) -> list[list[str]]:
        """The arguments of each launch of run_test.py."""
        lines = (self.root / "launches").read_text().splitlines()
        return [json.loads(line) for line in lines]

    def test_missing_target(self) -> None:
        # The few tests of one file are pytest's targets. One that isn't there ends
        # pytest before any runs: without the targets, the others run after all
        good, missing = (f"test/test_a.py::A::test_{n}" for n in ("good", "missing"))
        tests = {"test_a": [good, missing]}
        ran, printed, ended = self.run_shard(tests, STUB_MISSING=missing)
        self.assertEqual(ran["code"], 0)
        self.assertEqual(ended, {good: "passed", missing: "not_run"})
        self.assertIn(f"ERROR: not found: {missing}", printed)
        self.assertIn("[ramjet] retrying without --pytest-single-test", printed)
        first, again = self.launches()
        targets = ["--pytest-single-test", "test_a.py::A::test_good"]
        targets += ["--pytest-single-test", "test_a.py::A::test_missing"]
        self.assertEqual(first[first.index("--") + 1 :][:4], targets)
        self.assertNotIn("--pytest-single-test", again)
        # Any other failure is the shard's own
        (self.root / "launches").unlink()
        ran, _, _ = self.run_shard(tests, STUB_CRASH="1")
        self.assertEqual((ran["code"], len(self.launches())), (1, 1))

    def test_device_target_retry(self) -> None:
        node = "test/test_a.py::ACPU::test_good_cpu"
        tests = {"test_a": [node]}
        target = node.removeprefix("test/")
        env = {worker.DEVICE_TARGET: target}
        ran, _, ended = self.run_shard(tests, STUB_DEVICE_MISS="1", **env)
        self.assertEqual((ran["code"], ended), (0, {node: "passed"}))
        first, again = self.launches()
        self.assertEqual(first, again)
        self.assertIn(target, again)
        (self.root / "launches").unlink()
        ran, _, _ = self.run_shard(tests, STUB_CRASH="1", **env)
        self.assertEqual((ran["code"], len(self.launches())), (1, 1))

    def test_hung_test(self) -> None:
        # A test that hangs is ended with the processes it started and recorded as
        # timed out. The tests after it still run, in a new process
        first, hang, after = (
            f"test/test_a.py::A::test_{n}" for n in ("first", "hang", "after")
        )
        ran, printed, ended = self.run_shard({"test_a": [first, hang, after]})
        self.assertEqual(ran["code"], 124)
        self.assertEqual(ended, {first: "passed", hang: "timed_out", after: "passed"})
        said = test.outcomes(ran["reports"], [hang])[hang][1]
        self.assertEqual(said, "timed out after 2s")
        said = [worker._format_timeout(seconds) for seconds in (90, 600)]
        self.assertEqual(said, ["90s", "10min"])
        self.assertIn(f"[ramjet] timed out after 2s: {hang}", printed)
        gone(self, int((self.root / "child").read_text()))
        # With PYTORCH_TEST_WITH_SLOW=1 a test gets SLOW_TEST_TIMEOUT_SECONDS
        slow = {"PYTORCH_TEST_WITH_SLOW": "1", "STUB_HANG_SECONDS": "2.5"}
        ran, _, ended = self.run_shard({"test_a": [hang]}, **slow)
        self.assertEqual((ran["code"], ended), (0, {hang: "passed"}))

    def test_hung_retry(self) -> None:
        # run_test.py runs a failure again: if it hangs then, it times out too
        case = "test/test_r.py::R::test_"
        hang, after = f"{case}fail_then_hang", f"{case}after"
        ran, _, ended = self.run_shard({"test_r": [hang, after]})
        self.assertEqual(ran["code"], 124)
        self.assertEqual(ended, {hang: "timed_out", after: "passed"})

    def test_hung_file(self) -> None:
        # A file that hangs before its first test is left out, with no test to
        # blame: a test in flight that is another shard's is not its own. The
        # shard's other files still run
        innocent = "test/test_startup_hang.py::H::test_innocent"
        good = "test/test_ok.py::O::test_good"
        tests = {"test_startup_hang": [innocent], "test_ok": [good]}
        ran, printed, ended = self.run_shard(tests)
        self.assertEqual(ran["code"], 124)
        self.assertEqual(ended, {innocent: "not_run", good: "passed"})
        self.assertIn("timed out during startup after 2s: test_startup_hang", printed)
        # One that hangs after its last test fails the shard, though its tests passed
        passed = "test/test_exit_hang.py::T::test_pass"
        ran, printed, ended = self.run_shard({"test_exit_hang": [passed]})
        self.assertEqual((ran["code"], ended), (124, {passed: "passed"}))
        self.assertIn("timed out outside a test after 2s: test_exit_hang", printed)

    def test_resume(self) -> None:
        # After a test that hangs, the files that are done don't run again. What
        # the hung process had buffered for --pipe-logs goes to the shard's output:
        # what another shard has is not this one's to take
        other = self.root / "test/test-reports/other_toprint.log"
        other.write_text("another shard's\n")
        one = "test/test_first.py::F::test_one"
        a, hang, c = (f"test/test_second.py::S::test_{n}" for n in ("a", "b_hang", "c"))
        tests = {"test_first": [one], "test_second": [a, hang, c]}
        ran, printed, ended = self.run_shard(tests)
        self.assertEqual(ran["code"], 124)
        passed = dict.fromkeys([one, a, c], "passed")
        self.assertEqual(ended, {**passed, hang: "timed_out"})
        launches = self.launches()
        files = [args[args.index("-i") + 1 : args.index("--")] for args in launches]
        self.assertEqual(files, [["test_first", "test_second"], ["test_second"]])
        self.assertNotIn("another shard's", printed)
        if Path("/proc").is_dir():  # which says the files that a process has open
            self.assertIn("buffered by test_b_hang", printed)
            self.assertEqual(list(other.parent.iterdir()), [other])

    def test_distributed(self) -> None:
        # test_distributed runs a file once per backend, so its tests are no targets
        # of pytest's. One that hangs on a later backend times out, though it passed
        # on an earlier one, and the file's other tests run again on every backend
        name = "distributed/test_distributed_spawn"
        ok, hang = (f"test/{name}.py::TestDist::test_{n}" for n in ("ok", "hang_gloo"))
        allows = {"distributed": {name: [{"BACKEND": "nccl"}, {"BACKEND": "gloo"}]}}
        with mock.patch.object(worker.Worker, "_allows", return_value=allows):
            backends = {"STUB_BACKENDS": "nccl,gloo"}
            ran, _, ended = self.run_shard({name: [ok, hang]}, **backends)
            self.assertNotIn("backend_counts", ran)
            launches = self.launches()
            complete, _, _ = self.run_shard({name: [ok]}, **backends)
            self.assertEqual(complete["backend_counts"], {f"test/{name}.py": 2})
        self.assertEqual((ran["code"], ended), (124, {ok: "passed", hang: "timed_out"}))
        self.assertEqual(len(launches), 2)
        self.assertNotIn("--pytest-single-test", [a for args in launches for a in args])
        # A multi-file shard only reads the handlers for optional timings.
        other = "test/test_a.py::A::test_other"
        with mock.patch.object(worker.Worker, "_allows", side_effect=RuntimeError):
            ran, _, _ = self.run_shard({name: [ok], "test_a": [other]}, **backends)
        self.assertEqual(ran["code"], 0)
        self.assertNotIn("backend_counts", ran)

    def test_error(self) -> None:
        # Whatever ends a container's watch of a shard, the shard's processes end
        child = self.root / "child"

        def fails(watch: Any) -> Any:
            while not (child.exists() and child.read_text()):  # its pid, once written
                time.sleep(0.01)
            raise RuntimeError("no look")

        with mock.patch.object(worker.Watch, "look", fails):
            with self.assertRaisesRegex(RuntimeError, "no look"):
                self.run_shard({"test_a": ["test/test_a.py::A::test_hang"]})
        gone(self, int(child.read_text()))


if __name__ == "__main__":
    run_tests()
