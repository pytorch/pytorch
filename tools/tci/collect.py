"""List the tests of every test file, and which of them are marked serial (@serialTest
on a test, serialTestFile() for a file): those run with no other test beside them.
Also which files are marked subprocess (subprocessTestFile()): each of their tests
runs in a process of its own. With --markers, only the tests that pytest's -m keeps
for it: an environment lists the tests whose marks say they are for it. With
--keywords, of those only the tests that pytest's -k keeps for it, by their names.
Not those of a test file that --not-files names.
On Linux, processes that have imported what files share fork a child for each file
(forks.py). A file that fails there is listed again by a process of its own, so that
a file's failure is always that of its own process. So is every file on macOS, where
a fork cannot use the Metal that its parent has started, and on Windows, which has
no fork. A run starts a process for every file, so how long one takes to import torch
and the test utilities is timed for the plan.
Also the tests of the C++ test binaries that the wheel has beside the library, under
the name that main's reports have for a binary: cpp/<binary>. One is an executable
with the flags of Google Test in it: no program is started to find out what it is.
pytest lists its tests, whose plugin pytest-cpp starts the binary to ask it. A C++
test has one mark, `cpp`, which no test file's has: where --markers leaves it out,
no binary is listed. --keywords keeps of a binary's tests as of a test file's. No
binary is listed where files are named, nor where the wheel is built for an
accelerator and the machine has none: its binaries are built to test one. Nor a
binary that --not-files names, as cpp/<binary>.
A file that cannot be listed fails the listing. One that has no tests for a machine
says so itself and ends before what it cannot import there, as the files of
test/distributed do where torch is built without it."""

from __future__ import annotations

import ast
import contextlib
import gzip
import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, TYPE_CHECKING

from tools.testing.discover_tests import TESTS


if TYPE_CHECKING:
    import argparse


TEST_DIR = Path(__file__).resolve().parents[2] / "test"
FORKS = str(Path(__file__).with_name("forks.py"))
# What pytest gets to list tests: their ids, a line each, and no cache, which every
# file would write. A test file is launched as itself, so its __main__ guard decides
# as it does in a run, and with --use-pytest it lists through pytest, whose ids a run
# uses. A C++ test binary is given to pytest.
LIST = ["--collect-only", "--verbosity=-1", "-p", "no:cacheprovider"]
# The fields the ci database files a test run under, and the variables of the tests
# that it files it with. The process that prints them imports torch and the test
# utilities, as a test file's own process does first.
ENVIRONMENT = (
    "import json; from torch.testing._internal.torchci.environment import capture; "
    "found = capture(); "
    "print('tci-environment', json.dumps([found.identity(), found.flags]))"
)


def cpus() -> int:
    """The CPUs this process may use: Linux says which, elsewhere all of them count."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def add_arguments(parser: argparse.ArgumentParser) -> None:
    files = "test files, from test/ (default: all, and the C++ test binaries)"
    parser.add_argument("files", nargs="*", help=files)
    left_out = "test files and cpp/<binary> names to leave out, a space between them"
    parser.add_argument("--not-files", default="", help=left_out)
    parser.add_argument("--output", required=True, help="gzipped JSON to write")
    parser.add_argument("--jobs", type=int, default=cpus(), help="files at once")
    parser.add_argument("--timeout", type=int, default=120, help="seconds per file")
    markers = "a pytest -m expression: only the tests that it keeps (default: all)"
    parser.add_argument("--markers", default="", help=markers)
    keywords = "a pytest -k expression: of those, only the tests that it keeps"
    parser.add_argument("--keywords", default="", help=keywords)


def fresh(env: dict[str, str]) -> tuple[float, dict[str, Any], dict[str, str]]:
    """Start a process of its own that imports torch and the test utilities: how long
    it takes, the fields the ci database files a test run of this machine under, and
    the variables it files it with, those that are set."""
    began = time.monotonic()
    where: dict[str, Any] = {"cwd": TEST_DIR, "env": env, "text": True}
    probe = [sys.executable, "-c", ENVIRONMENT]
    done = subprocess.run(probe, stdout=subprocess.PIPE, **where)
    said = done.stdout.rsplit("tci-environment ", 1)
    if done.returncode or len(said) != 2:
        sys.exit("cannot import the installed torch from test/")
    identity, flags = json.loads(said[1].split("\n", 1)[0])
    return time.monotonic() - began, identity, {k: v for k, v in flags.items() if v}


def installed() -> Path:
    """The folder of the installed torch. Asked in test/, where the tests import it:
    at the repository root `torch` is the source tree."""
    ask = "import importlib.util; print(importlib.util.find_spec('torch').origin)"
    where: dict[str, Any] = {"cwd": TEST_DIR, "text": True, "check": True}
    found = subprocess.run([sys.executable, "-c", ask], stdout=subprocess.PIPE, **where)
    return Path(found.stdout.strip()).parent


def with_libraries(env: dict[str, str], home: Path) -> dict[str, str]:
    """`env` for a C++ test binary of the torch in `home`: with the folder of torch's
    libraries where the system looks for those of a program it starts, PATH on
    Windows and LD_LIBRARY_PATH on Linux. Not every binary finds the folder on its
    own: test_shim is installed without it in its INSTALL_RPATH, and main starts
    it with LD_LIBRARY_PATH too."""
    name = "PATH" if sys.platform == "win32" else "LD_LIBRARY_PATH"
    folders = [str(home / "lib"), env.get(name, "")]
    return {**env, name: os.pathsep.join(filter(None, folders))}


def tests(of: str, printed: str) -> list[str]:
    # pytest prints a node id per line, relative to its rootdir: a test file's starts
    # with its path from the repository root, a binary's with its name.
    ids = [line for line in printed.split("\n") if line.startswith(f"{of}::")]
    return [nodeid.split("::", 1)[1] for nodeid in ids]


def keeps(expression: str, mark: str) -> bool:
    """Whether pytest's -m `expression` keeps a test whose only mark is `mark`: the
    names of marks, with `and`, `or`, `not` and parentheses. None keeps every test."""

    def true(node: ast.expr) -> bool:
        if isinstance(node, ast.Name):
            return node.id == mark
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not true(node.operand)
        if isinstance(node, ast.BoolOp):
            values = [true(value) for value in node.values]
            return all(values) if isinstance(node.op, ast.And) else any(values)
        sys.exit(f"--markers: no names of marks with and, or, not: {expression}")

    expression = expression.strip()
    return not expression or true(ast.parse(expression, mode="eval").body)


def spelled(file: str) -> bool:
    """Whether a name is a test file's path from test/ with each part as its folder
    spells it: so the list of tests has it, a link under its own name wherever it
    leads. Under another spelling the file's tests are not found in what pytest
    prints, and --not-files does not find the file in the list."""
    folder = TEST_DIR
    for part in file.split("/"):
        if not folder.is_dir() or part not in os.listdir(folder):
            return False
        folder /= part
    return folder.is_file()


def alone(
    argv: list[str], of: str, wait: int, env: dict[str, str], none: int = 0
) -> dict[str, Any]:
    """List a file's tests with a process of its own, which has `wait` seconds: their
    ids start with `of`. `none` is its exit code where it has no test to list:
    pytest's is 5, which a test file turns into 0."""
    start, printed, error = time.monotonic(), "", ""
    try:
        done = subprocess.run(
            [sys.executable, *argv],
            cwd=TEST_DIR,
            env=env,
            capture_output=True,
            text=True,
            errors="backslashreplace",
            timeout=wait,
        )
        if done.returncode not in (0, none):
            tail = done.stdout[-2000:] + done.stderr[-2000:]
            error = f"exit code {done.returncode}\n{tail}"
        elif none and not done.returncode and not tests(of, done.stdout):
            # pytest's own 0 says that it listed tests.
            error = f"no id starts with {of}::\n{done.stdout[-2000:]}"
        else:
            printed = done.stdout
    except subprocess.TimeoutExpired:
        error = f"no result after {wait}s"
    seconds = round(time.monotonic() - start, 2)
    result: dict[str, Any] = {"seconds": seconds, "tests": tests(of, printed)}
    if error:
        result["error"] = error
    return result


def run(args: argparse.Namespace) -> None:
    # A copy of CPython's tests is for its version of Python only, as in run_test.py.
    cpython = f"cpython/v{sys.version_info[0]}_{sys.version_info[1]}/"
    names = [t for t in TESTS if not t.startswith("cpython/") or t.startswith(cpython)]
    # This file fails on purpose: with it run_test.py checks that CI sees a failure.
    names = [t for t in names if t != "test_ci_sanity_check_fail"]
    listed = sorted(f"{t}.py" for t in names if (TEST_DIR / f"{t}.py").is_file())
    left_out = args.not_files.split()
    # A C++ test binary is left out under the name it is listed with, cpp/<binary>:
    # no test file's path, which ends in .py.
    others = [name for name in left_out if not name.endswith(".py")]
    not_binaries = {name for name in others if name.startswith("cpp/")}
    named = [*args.files, *(file for file in left_out if file not in not_binaries)]
    if wrong := [file for file in named if not spelled(file)]:
        sys.exit(f"no path of a test file from test/: {' '.join(wrong)}")
    files = [file for file in args.files or listed if file not in left_out]
    # A C++ test has one mark, `cpp`: no binary where -m leaves it out, nor where
    # files are named.
    with_binaries = not args.files and keeps(args.markers, "cpp")
    # pytest's -k, for a test file and for a binary: without it every test is kept.
    by_name = ["-k", args.keywords] if args.keywords else []
    # Listing tests computes nothing: one thread each, or the processes fight over
    # the CPUs with their thread pools.
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    # In test/, like the tests themselves: at the repository root `import torch`
    # finds the source tree instead of the installed wheel.
    where: dict[str, Any] = {"cwd": TEST_DIR, "env": env, "text": True}
    start = time.monotonic()
    results: dict[str, dict[str, Any]] = {}
    retries: dict[str, Future[dict[str, Any]]] = {}
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch,
        ThreadPoolExecutor(args.jobs) as pool,
    ):
        # What a run pays for every file and a listing does not: almost every fork
        # finds torch and the test utilities imported, a process of its own imports
        # them first.
        # What a file makes as it is imported goes with the listing: a fork ends
        # without the cleanup that would remove it.
        env["TMPDIR"] = scratch
        started = pool.submit(fresh, env)

        def binaries() -> dict[Path, Future[dict[str, Any]]]:
            """The listing of each executable that the wheel has beside the library,
            once the machine is known."""
            machine = started.result()[1]
            no_device = machine["accelerator"] != "cpu" and not machine["device_count"]
            if not with_binaries or no_device:
                return {}
            folders = [d for d in (home / "bin", home / "test") if d.is_dir()]
            inside = [p for d in folders for p in sorted(d.iterdir()) if p.is_file()]
            # What pytest-cpp takes for an executable, on Windows too.
            found = [p for p in inside if p.stat().st_mode & stat.S_IXUSR]
            # A Google Test binary has the help of its flags in it. None is started
            # to find out: the wheel also has protoc there, and a test of MPI that
            # starts mpiexec whatever it is asked.
            found = [p for p in found if b"--gtest_list_tests" in p.read_bytes()]
            if wrong := not_binaries - {f"cpp/{p.stem}" for p in found}:
                sys.exit(f"--not-files: no C++ test binary: {' '.join(sorted(wrong))}")
            found = [p for p in found if f"cpp/{p.stem}" not in not_binaries]
            there = with_libraries(env, home)

            def listing(path: Path) -> Future[dict[str, Any]]:
                # The binary's folder as pytest's root, so that an id starts with the
                # binary's name wherever the folder is. Where the binary does not
                # start, or pytest has no pytest-cpp, pytest finds no test file in
                # it and the listing fails. No -m: pytest finds no mark on a C++
                # test, and --markers has kept them all.
                root = f"--rootdir={path.parent}"
                argv = ["-m", "pytest", str(path), root, *LIST, *by_name]
                return pool.submit(alone, argv, path.name, args.timeout, there, 5)

            return {path: listing(path) for path in found}

        home = installed()
        listings = pool.submit(binaries)
        folder = tempfile.mkdtemp(dir=scratch)
        out = {file: f"{folder}/{n}.out" for n, file in enumerate(files)}
        # conftest.py writes there which of the tests kept are marked serial.
        mark = {file: f"{folder}/{n}.serial" for n, file in enumerate(files)}
        chosen = ["-m", args.markers, *by_name]
        keep = {f: [*chosen, f"--serial-list-file={mark[f]}"] for f in files}
        # And there how many of the file's tests are marked subprocess.
        apart = {file: f"{folder}/{n}.apart" for n, file in enumerate(files)}
        tell = {f: f"--subprocess-report-file={apart[f]}" for f in files}
        ask = ["--use-pytest", *LIST]
        argv = {file: [file, *ask, *keep[file], tell[file]] for file in files}

        def again(file: str) -> None:
            mine = (["-bb", *argv[file]], f"test/{file}", args.timeout, env)
            retries[file] = pool.submit(alone, *mine)

        if sys.platform == "linux":
            jobs = [{"file": f, "argv": argv[f], "out": out[f]} for f in files]
            work = {"jobs": jobs, "at_once": args.jobs, "seconds": args.timeout}
            Path(folder, "work.json").write_text(json.dumps(work))
            command = [sys.executable, "-bb", FORKS, f"{folder}/work.json"]
            # A session of its own, so that its forks can be ended with it. What the
            # forks say on stderr is dropped: a file that fails is listed again alone.
            quiet = {"stdout": subprocess.PIPE, "stderr": subprocess.DEVNULL}
            forks = subprocess.Popen(command, start_new_session=True, **quiet, **where)

            def end(*_: object) -> None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(forks.pid, signal.SIGKILL)

            # The forks say how a file ended within its seconds. Silent for longer, they
            # are stuck: they are ended, and the files left are listed alone.
            signal.signal(signal.SIGALRM, end)
            try:
                signal.alarm(args.timeout + 30)
                for line in forks.stdout or ():
                    signal.alarm(args.timeout + 30)
                    file, code, seconds = json.loads(line)
                    if code:
                        again(file)
                        continue
                    printed = Path(out[file]).read_text(errors="replace")
                    ids = tests(f"test/{file}", printed)
                    results[file] = {"seconds": round(seconds, 2), "tests": ids}
                    if len(results) % 100 == 0:
                        elapsed = time.monotonic() - start
                        print(f"{len(results)} files, {elapsed:.0f}s", flush=True)
            finally:
                signal.alarm(0)
                end()
                forks.wait()
        forked = len(results)
        for file in files:
            if file not in results and file not in retries:
                again(file)
        results.update({file: retry.result() for file, retry in retries.items()})
        # A file's seconds are those beyond importing torch and the test utilities,
        # which a fork finds imported: a process of its own imports them first.
        for file in retries:
            beyond = results[file]["seconds"] - started.result()[0]
            results[file]["seconds"] = round(max(0.0, beyond), 2)

        def said(report: str) -> str:
            return Path(report).read_text() if Path(report).exists() else ""

        for file, result in results.items():
            marked = set(tests(f"test/{file}", said(mark[file])))
            if serial := [test for test in result["tests"] if test in marked]:
                result["serial"] = serial
            if any(map(int, said(apart[file]).split())):
                result["subprocess"] = True
        results = {file: results[file] for file in files}
        for path, listed_by in listings.result().items():
            relative = path.relative_to(home).as_posix()
            results[f"cpp/{path.stem}"] = listed_by.result() | {"binary": relative}
        files = list(results)
    took, environment, flags = started.result()
    content = {"environment": environment, "flags": flags, "markers": args.markers}
    content |= {"keywords": args.keywords, "start": round(took, 2), "files": results}
    with gzip.open(args.output, "wt") as f:
        json.dump(content, f)

    total = sum(len(result["tests"]) for result in results.values())
    elapsed = time.monotonic() - start
    print(f"{total} tests in {len(files)} files, {elapsed:.0f}s, {args.jobs} at a time")
    built = {file: r for file, r in results.items() if "binary" in r}
    cpp = [r["tests"] for r in built.values() if r["tests"]]
    print(f"{sum(map(len, cpp))} of them in {len(cpp)} C++ test binaries of the wheel")
    # A binary that starts and lists no test has none for this machine.
    bare = [file for file, r in built.items() if not (r["tests"] or "error" in r)]
    if bare:
        print(f"C++ test binaries that list no test here: {', '.join(bare)}")
    if args.markers:
        print(f"only the tests that pytest's -m keeps for: {args.markers}")
    if args.keywords:
        print(f"of those, the tests that pytest's -k keeps for: {args.keywords}")
    print(f"a new process imports torch and the test utilities in {took:.1f}s")
    counts = [len(r["serial"]) for r in results.values() if "serial" in r]
    print(f"{sum(counts)} of the tests are marked serial, in {len(counts)} files")
    processes = sum(1 for result in results.values() if "subprocess" in result)
    print(f"{processes} files are marked subprocess: a process for each of their tests")
    print(f"{forked} files listed by a fork, the others by a process of their own")
    slowest = sorted(files, key=lambda file: -results[file]["seconds"])[:5]
    print("slowest: " + ", ".join(f"{f} {results[f]['seconds']:.0f}s" for f in slowest))
    errors = {file: r["error"] for file, r in results.items() if "error" in r}
    if errors:
        print(f"{len(errors)} files could not be collected:")
        for file, error in errors.items():
            lines = [line for line in error.split("\n") if line.strip()]
            # pytest's summary line of a collection error, else the last thing said.
            summary = [line for line in lines if line.startswith("ERROR ")] or lines
            print(f"  {file}: {summary[-1][:200]}")
        sys.exit("a test file could not be collected")
    if not total:
        sys.exit("no tests collected")
