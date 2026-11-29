"""Run the tests of one shard of the plan: those that run alone, a file after the
other, then the shard's lanes side by side, a file after the other in each. A file
is launched as itself, as collect lists it. When the plan has only some of a file's
tests for it, the file gets them through --nodeid-file, an option of
test/conftest.py. One piece of such a file also runs the tests that no piece names,
those that exist here and not where they were listed: it gets the tests of the other
pieces through --except-nodeid-file. A file marked subprocess gets --subprocess: it
then starts a process for each of its tests. Every test file gets the -m and -k
expressions of its listing: one that runs all its tests has no other filter. A test
that fails is run again in the same process, twice at most, and has passed if one of
its runs has. A test that fails those runs too ends the file's process, as on main,
and so does a test in which the process dies, which is recorded as crashed: the test
runs again alone in a new process, twice at most, and the tests after it then run in
another. A process that dies with no test in flight, before its first test or after
its last, runs its tests again in a new one, twice at most for the file: main runs a
file again whose process died after its last test. Once a test has passed in none of
its processes the file has failed, and the rest of its tests run in one process. A
C++ test binary of the plan is given to pytest whole, as on main: its plugin
pytest-cpp starts the binary once for each test, so a test that fails or dies there
fails alone, and it too runs again, twice at most. One that has not ended after a
file's time has failed: the run it was in is not in its report, and the tests it had
left do not run. Every file writes a report of its test runs, for the job to upload:
it has each run of such a test."""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TYPE_CHECKING

from tools.stats.import_test_stats import get_disabled_tests
from tools.tci.collect import cpus, fresh, installed, with_libraries
from tools.tci.shard import LONG, minutes, TIMEOUT


if TYPE_CHECKING:
    import argparse


TEST_DIR = Path(__file__).resolve().parents[2] / "test"
# What pytest gets to run tests, with a line per test: a test file runs its tests
# through it with --use-pytest. Without xdist, as on main for a test file: with it
# loaded the plugin for reruns starts a thread, and the tests of the profiler count
# the threads of the process. With two more runs for a test that fails, as on main
# (NUM_PYTEST_RERUNS of test/run_test.py), and with pytest.ini's summary and a line in
# it for each of those runs: RERUN <test>.
RUN = ["-v", "-p", "no:xdist", "--reruns=2", "-rEfXR"]
# The lists of the tests that main skips: the slow ones (test/slow_tests.json) and
# those an issue disabled.
SKIP = ["--import-slow-tests", "--import-disabled-tests"]
# Where each file writes the report of its test runs (torch/testing/_internal/torchci).
# The HUD's test pages show them once the job has uploaded them, under its id in JOB_ID.
REPORTS = f"--save-torchci-reports={TEST_DIR / 'torchci-reports'}"
# What pytest gets besides for a C++ test binary: no cache, which it would write
# beside the binary, and by name the plugin of the reports, which a test file loads
# itself for REPORTS, as on main (test/run_test.py).
BINARY = ["-p", "no:cacheprovider", "-p", "torch.testing._internal.torchci.plugin"]
# What main's test jobs set and tests rely on: test_serialization.py checks the first.
# Where the runner has its cache of Hugging Face models, which is read-only, nothing
# is downloaded, as on main (_linux-test.yml): elsewhere a test fetches its model.
ENVIRONMENT = {"TORCH_SERIALIZATION_DEBUG": "1"}
if Path("/mnt/hf_cache").is_dir():
    ENVIRONMENT["TRANSFORMERS_OFFLINE"] = "1"
# Held to print, so that the lines of a file stay together.
PRINTING = threading.Lock()
# The line of pytest's summary for a run of a test that was repeated.
REPEATED = re.compile(rb"^RERUN (.+?)\r?$", re.MULTILINE)
# The exit codes with which pytest ends a file's process itself: with another, the
# process died.
PYTEST = range(6)
# Where test/conftest.py keeps, under the key a process gets with --sc, the name of its
# test in flight (lastrun), and the plugin of the reports the run of that test.
IN_FLIGHT = TEST_DIR.parent / ".pytest_cache/v/cache/stepcurrent"
# The name of the signal that ended a process, by the exit code it then has.
SIGNALS = {-int(number): f" ({number.name})" for number in signal.Signals}
# Appends to a file's report the run of the test that its process left in flight: for a
# process of its own in test/. The plugin of the reports imports torch, which at the
# repository root, where this runs, is the source tree and not the installed wheel.
RECORD = (
    "import sys; from torch.testing._internal.torchci import plugin; "
    "flight = plugin.take_inflight(sys.argv[1]); "
    "flight and plugin.append_run(flight, *sys.argv[2:])"
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--plan", required=True, help="the plan that shard wrote")
    parser.add_argument("--shard", type=int, required=True, help="its number, from 0")
    parser.add_argument("--timeout", type=int, default=TIMEOUT, help="seconds per file")


def process(argv: list[str], out: Any, env: dict[str, str], left: float) -> int | None:
    """Run a process of a test file: its exit code, or None when it has not ended
    after `left` seconds. What it started ends with it."""
    where: dict[str, Any] = {"cwd": TEST_DIR, "env": env}
    where |= {"stdout": out, "stderr": subprocess.STDOUT}
    # A session of its own, so that what the file started ends with it.
    started = subprocess.Popen(argv, start_new_session=True, **where)
    try:
        code = started.wait(timeout=max(left, 0))
    except subprocess.TimeoutExpired:
        code = None
    if sys.platform == "win32":
        # Windows has no sessions: the processes that the file's started.
        tree = ["taskkill", "/T", "/F", "/PID", str(started.pid)]
        subprocess.run(tree, capture_output=True)
    else:
        # macOS answers with a permission error when all that is left of the
        # session has ended and waits to be collected.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(started.pid, signal.SIGKILL)
    started.wait()
    return code


def in_flight(key: str) -> Any:
    """The test that a process had in flight when it ended: with -x, when pytest ended
    the process, the test that failed. None when it had started no test."""
    try:
        return json.loads((IN_FLIGHT / key / "lastrun").read_text())
    except (OSError, ValueError):
        return None


def unended(key: str, code: int | None, limit: int) -> tuple[Any, str]:
    """The test that a process left in flight, and how the process ended: with
    this exit code, or with None after the file's time. No test when it had started
    none. The run of the test goes into the file's report, as on main (run_test.py):
    crashed, or timed out."""
    how = f"timed out after {limit // 60}min"
    if code is not None:
        how = f"exit code {code}{SIGNALS.get(code, '')}"
    test = in_flight(key)
    if test is None:
        return None, how
    outcome = "timed_out" if code is None else "crashed"
    record = [sys.executable, "-c", RECORD, str(IN_FLIGHT / key), outcome, how]
    done = subprocess.run(record, cwd=TEST_DIR, capture_output=True, text=True)
    if done.returncode:
        why = done.stderr.strip().rsplit("\n", 1)[-1]
        print(f"no run of {test} in the report: {why}", flush=True)
    return test, how


def run(args: argparse.Namespace) -> None:
    plan = json.loads(Path(args.plan).read_text())
    shard = plan["shards"][args.shard]
    alone, lanes = shard["alone"], shard["lanes"]
    # Longer shards have longer files: a file's limit grows with them.
    limit = max(args.timeout, round(LONG * plan["target"]))
    # The tests an issue disabled, fetched into test/ as run_test.py fetches them.
    get_disabled_tests(str(TEST_DIR))
    # As .ci/pytorch/test.sh sets it on main: with a thread per CPU in each, files
    # side by side keep each other waiting. With fewer than 4 threads sums are added
    # in another order, which changes results.
    threads = max(4, cpus() // (len(lanes) + 1))
    env = {"OMP_NUM_THREADS": str(threads), **os.environ, **ENVIRONMENT}
    # Unbuffered, so that a file that crashes or hangs leaves its last lines.
    env["PYTHONUNBUFFERED"] = "1"
    # A plan for a machine with a GPU would pass on one without: the tests of the
    # device are not there to fail.
    planned_for = plan["environment"]
    if planned_for["device_count"] and not fresh(env)[1]["device_count"]:
        sys.exit(f"the plan is for {planned_for['device_name']}: no device here")
    # The folder of the installed torch, where the plan's C++ test binaries are.
    home = installed()
    failed: list[str] = []
    # The tests that ran again after a failure, whatever their last run said.
    again: set[str] = set()
    # The files whose tests ran again after a process that died with none in flight.
    replayed: set[str] = set()
    start = time.monotonic()
    parts = [part for s in plan["shards"] for part in (s["alone"], *s["lanes"])]

    def named(file: str) -> list[str]:
        """The tests of a file that its pieces in the plan name."""
        pieces = [part[file] for part in parts if part.get(file) is not None]
        pieces = [p["and_unnamed"] if isinstance(p, dict) else p for p in pieces]
        return [test for piece in pieces for test in piece]

    def launch(file: str, tests: Any, env: dict[str, str]) -> None:
        """Run a file's tests: all of them, those the plan names, or all but those
        that the plan names for the file's other pieces. In a process, and in a new
        one after a test that failed its runs there or in which the process died."""
        scratch = Path(tempfile.mkdtemp(dir=scratches))
        command = [sys.executable, "-bb", file, "--use-pytest", *RUN, REPORTS, *SKIP]
        binary = file in plan["binaries"]
        if binary:
            # The binary's folder is pytest's root, as where its tests were listed.
            # Its report is named as main names it: cpp.<binary>-<uuid>.report.jsonl.
            path = home / plan["binaries"][file]
            report = TEST_DIR / "torchci-reports" / file.replace("/", ".")
            command = [sys.executable, "-m", "pytest", str(path), *RUN, *BINARY]
            command += [f"--rootdir={path.parent}", f"--torchci-report-prefix={report}"]
            env = with_libraries(env, home)
        # Not a binary: pytest finds no mark on a C++ test, and the expression kept
        # them all where they were listed.
        if plan["markers"] and not binary:
            command += ["-m", plan["markers"]]
        # pytest's -k chooses among a binary's tests as among a test file's.
        if plan["keywords"]:
            command += ["-k", plan["keywords"]]
        if file in plan["subprocess"]:
            command.append("--subprocess")
        what = "all its tests"
        if tests is not None:
            if isinstance(tests, dict):
                mine = set(tests["and_unnamed"])
                tests = [test for test in named(file) if test not in mine]
                option, what = (
                    "--except-nodeid-file",
                    f"all but {len(tests)} of its tests",
                )
            else:
                option, what = "--nodeid-file", f"{len(tests)} of its tests"
            ids = scratch / "ids"
            ids.write_text("".join(f"test/{file}::{test}\n" for test in tests))
            command.append(f"{option}={ids}")
        what = f"{file}, {what}"
        with PRINTING:
            print(f"started: {what}", flush=True)
        began = time.monotonic()
        # The options of test/conftest.py: --sc keeps the test in flight under the key,
        # --rs runs that test alone, --scs the tests after it. The tests that passed
        # in none of their three processes: `lost`.
        key, step, test, alone, lost = scratch.name, "--sc", "", 0, []
        # The processes that died with no test in flight.
        outside = 0
        with open(scratch / "printed", "wb") as printed:
            while True:
                left = limit - (time.monotonic() - began)
                if binary:
                    code = process(command, printed, env, left)
                    break
                # As on main (test/run_test.py): the first test that fails its runs
                # ends the process. Not once the file has failed: the rest of its
                # tests then run to the last.
                stop = ["-x"] if not lost else []
                code = process([*command, *stop, f"{step}={key}"], printed, env, left)
                if code in PYTEST and step != "--rs" and (code != 1 or not stop):
                    break
                last, ended = test, "failed" if code == 1 else f"exit code {code}"
                if code not in PYTEST:
                    test, ended = unended(key, code, limit)
                elif step != "--rs":
                    test = in_flight(key)
                # No test in flight, or the same as before: no way on, but for a
                # process that died before its first test or after its last. It has
                # left what it started from: nothing, or with --scs the test to go on
                # after. Its tests then run again in a new process, twice at most for
                # the file. Not after --rs, nor where --scs has lost that test: the
                # next process would run other tests than this one.
                after = step == "--scs" and test == last
                stuck = test is None or after
                same = test is None if step == "--sc" else after
                if same and code is not None and code not in PYTEST and outside < 2:
                    outside, test = outside + 1, last
                    replayed.add(what)
                    then = "its tests" if step == "--sc" else f"the tests after {test}"
                    then = f"no test in flight: {then} run again in a new process"
                    printed.write(f"\n{ended}, {then}\n".encode())
                    printed.flush()
                    continue
                if code is None or stuck:
                    break
                if code == 0:
                    again.add(test)
                    ended = "passed"
                if code and alone < 2:
                    step, alone, then = "--rs", alone + 1, "it runs alone"
                else:
                    lost += [f"{test} ({ended})"] if code else []
                    step, alone, then = "--scs", 0, "the tests after it run"
                printed.write(f"\n{test}, {ended}: {then} in a new process\n".encode())
                printed.flush()
        how = "passed"
        if code is None:
            how = f"FAILED, no end after {limit}s"
        elif lost:
            how = f"FAILED, no passing run of {', '.join(lost)}"
        elif code:
            how = f"FAILED with exit code {code}"
        took = minutes(time.monotonic() - began)
        with PRINTING:
            # GitHub folds the lines between these two in the job's log.
            print(f"::group::{what}", flush=True)
            lines = (scratch / "printed").read_bytes()
            sys.stdout.buffer.write(lines if lines.endswith(b"\n") else lines + b"\n")
            print("::endgroup::")
            print(f"{how} in {took}: {what}", flush=True)
        again.update(t.decode(errors="replace") for t in REPEATED.findall(lines))
        if how != "passed":
            failed.append(what)

    def lane(files: dict[str, Any], env: dict[str, str]) -> None:
        for file, tests in files.items():
            launch(file, tests, env)

    # As main sets it for the files it runs side by side: where there is a GPU, a
    # file's process then takes no more than its share of the GPU's memory. For that
    # the test utilities start CUDA when a file imports them, which the files that
    # main runs alone do not allow: a lane without another beside it has none.
    beside = {"NUM_PARALLEL_PROCS": str(len(lanes))} if len(lanes) > 1 else {}
    shared = {**env, **beside}
    with tempfile.TemporaryDirectory() as scratches:
        lane(alone, env)
        with ThreadPoolExecutor(len(lanes)) as side_by_side:
            list(side_by_side.map(lambda files: lane(files, shared), lanes))
    took, planned = minutes(time.monotonic() - start), minutes(shard["seconds"])
    count = len(alone) + sum(len(files) for files in lanes)
    print(f"shard {args.shard}: {count} files in {took}, planned {planned}")
    if again:
        names = ", ".join(sorted(again))
        print(f"{len(again)} tests ran again after a failure: {names}")
    if replayed:
        names = "; ".join(sorted(replayed))
        print(f"ran again after a process that died with no test in flight: {names}")
    if failed:
        sys.exit("failed: " + "; ".join(failed))
