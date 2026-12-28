# Owner(s): ["module: ci"]

"""ptcloud's rules, as tables: what no run in test_end_to_end.py gets to, or gets to
slowly. EXPECTTEST_ACCEPT=1 writes the expected texts anew."""

import asyncio
import contextlib
import gzip
import io
import itertools
import json
import logging
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from datetime import date, datetime, UTC
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

from torch.testing._internal.common_utils import (
    HardwareClassification,
    IS_WINDOWS,
    run_tests,
    TestCase,
)


if IS_WINDOWS:  # ptcloud needs fcntl, so it can't be imported there
    if __name__ == "__main__":
        sys.exit(0)
    raise unittest.SkipTest("ptcloud runs on Linux and macOS")

import fcntl


HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "local_modal"), str(HERE.parents[2])]

import modal

from tools.ptcloud import (
    __main__,
    build,
    common,
    inputs,
    lineage,
    logger,
    progress,
    recipe,
    run,
    stats,
    stress,
    sync,
    test,
    times,
    worker,
)
from tools.ptcloud.logger import log
from tools.ptcloud.worker import Collected, Origin, Selection


RATES = modal.Workspace.from_context().billing.rates()


def plain(text: str) -> str:
    return re.sub(r"\033\[[\d;]*m", "", text).encode("ascii", "replace").decode()


@contextlib.contextmanager
def logged() -> Iterator[list[str]]:
    """The log's lines in the block, at any level."""
    lines: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(plain(record.getMessage()))
    log.addHandler(handler)
    level = log.level
    log.setLevel(logging.DEBUG)
    try:
        yield lines
    finally:
        log.setLevel(level)
        log.removeHandler(handler)


def refused(function: Any, *args: Any) -> str:
    """Why a function ends ptcloud: its last line, or what argparse says."""
    with logged() as lines, contextlib.redirect_stderr(io.StringIO()) as err:
        try:
            function(*args)
        except SystemExit:
            return (lines or [err.getvalue().strip().rpartition("error: ")[2]])[-1]
    return "fine"


@dataclass
class Listed(Collected):
    """A file whose tests take so long, by its history: see known."""

    times: list[float] = field(default_factory=list)


def listed(
    name: str, times: list[float], place: int = 0, env: worker.Env = (), **more: Any
) -> Listed:
    ids = [f"test/{name}.py::T::test_{n}" for n in range(len(times))]
    chosen = Selection(place, name, Origin.FILE, (), env)
    return Listed(chosen, "ok", ids=ids, times=times, **more)


def known(results: list[Listed]) -> test.RunTimes:
    """The history that has the seconds of these files' tests."""
    timings = test.RunTimes("cpu")
    for result in results:
        tests = zip(result.ids, result.times)
        seen = {nid.partition("::")[2]: round(1000 * s) for nid, s in tests}
        timings.history[result.selection.name] = seen
    return timings


class TestUnits(TestCase):
    hw_classification = HardwareClassification.GENERIC
    maxDiff = None

    def test_modal_names(self) -> None:
        self.assertEqual(
            (build.APP, build.CACHE_VOLUME, run.APP, test.APP, times.VOLUME),
            (
                "ptcloud-pytorch-build",
                "ptcloud-pytorch-ccache",
                "ptcloud-pytorch-run",
                "ptcloud-pytorch-test",
                "ptcloud-pytorch-timings",
            ),
        )

    def test_options(self) -> None:
        def said(line: str) -> str:
            answer = refused(__main__.parse_args, line.split()).partition(" (choose")[0]
            return answer.replace("'", "")  # which value it quotes depends on Python

        self.assertExpectedInline(
            "\n".join(
                f"{line}: {said(line)}"
                for line in (
                    "run",
                    "run --list-warm ls",
                    "run ls --list-warm",
                    "--gpu K80 run ls",
                    "--gpu L4:1 stress",
                    "--gpu A10:4 run ls",
                    "--gpu H100!:8 run ls",
                    "--gpu A10:5 run ls",
                    "--gpu L4:0 run ls",
                    "--gpu L4:02 run ls",
                    "--gpu L4:2:1 run ls",
                    "--cpu 3 run ls",
                    "--build-env A run ls",
                    "--build-env 1A=1 run ls",
                    "--build-env A=1 stress",
                    "test",
                    "test -e A test/",
                    "test -e A= test/",
                    "test --max-containers -1 test/",
                    "test --max-containers 0 test/ -- -k a",
                    "test --gpu L4 test/",
                    "test --bogus test/",
                    "run --gpu=L4 pytest",
                    "run pytest --gpu L4",
                    "stress --log-level debug --build-force",
                    "stress --round 0",
                    "stress -- -k a",
                    "--gpu T4 stress",
                    "--gpu A10 stress",
                    "stats",
                    "stats --start-date 2026-12-01 --end-date 2026-12-27",
                    "stats --start-date bad",
                    "stats --start-date 2026-02-01 --end-date 2026-01-01",
                    "stats -- -k a",
                )
            ),
            """\
run: the command to run goes after run
run --list-warm ls: --list-warm takes no command
run ls --list-warm: fine
--gpu K80 run ls: argument --gpu: invalid GPU K80: expected one of T4, L4, A10, L40S, A100, A100-40GB, A100-80GB, RTX-PRO-6000, H100, H100!, H200, B200, B200+, B300 (with optional :N count)
--gpu L4:1 stress: fine
--gpu A10:4 run ls: fine
--gpu H100!:8 run ls: fine
--gpu A10:5 run ls: argument --gpu: invalid GPU A10:5: expected one of T4, L4, A10, L40S, A100, A100-40GB, A100-80GB, RTX-PRO-6000, H100, H100!, H200, B200, B200+, B300 (with optional :N count, up to 4 for A10)
--gpu L4:0 run ls: argument --gpu: invalid GPU L4:0: expected one of T4, L4, A10, L40S, A100, A100-40GB, A100-80GB, RTX-PRO-6000, H100, H100!, H200, B200, B200+, B300 (with optional :N count, up to 8 for L4)
--gpu L4:02 run ls: argument --gpu: invalid GPU L4:02: expected one of T4, L4, A10, L40S, A100, A100-40GB, A100-80GB, RTX-PRO-6000, H100, H100!, H200, B200, B200+, B300 (with optional :N count, up to 8 for L4)
--gpu L4:2:1 run ls: argument --gpu: invalid GPU L4:2:1: expected one of T4, L4, A10, L40S, A100, A100-40GB, A100-80GB, RTX-PRO-6000, H100, H100!, H200, B200, B200+, B300 (with optional :N count, up to 8 for L4)
--cpu 3 run ls: argument --cpu: invalid choice: 3
--build-env A run ls: argument --build-env: expected NAME=VALUE
--build-env 1A=1 run ls: argument --build-env: expected NAME=VALUE
--build-env A=1 stress: stress takes no --build-env
test: the following arguments are required: PATH
test -e A test/: argument -e/--env: expected NAME=VALUE
test -e A= test/: fine
test --max-containers -1 test/: --max-containers must be 0 (unbounded) or more
test --max-containers 0 test/ -- -k a: fine
test --gpu L4 test/: unrecognized arguments: --gpu (hint: put --gpu before test)
test --bogus test/: unrecognized arguments: --bogus
run --gpu=L4 pytest: unrecognized arguments: --gpu=L4 (hint: put --gpu before run)
run pytest --gpu L4: fine
stress --log-level debug --build-force: unrecognized arguments: --log-level debug --build-force (hint: put --log-level, --build-force before stress)
stress --round 0: --round must be at least 1
stress -- -k a: stress takes no pytest arguments
--gpu T4 stress: stress supports only --gpu L4 or --gpu A10
--gpu A10 stress: fine
stats: fine
stats --start-date 2026-12-01 --end-date 2026-12-27: fine
stats --start-date bad: argument --start-date: expected YYYY-MM-DD
stats --start-date 2026-02-01 --end-date 2026-01-01: --start-date must not be after --end-date
stats -- -k a: stats takes no extra arguments""",
        )
        options, rest = __main__.parse_args(["--gpu", "l4:2", "run", "ls", "--", "-l"])
        self.assertEqual((options.gpu, rest), ("L4:2", ["ls", "--", "-l"]))
        self.assertEqual(__main__.parse_args(["run", "--", "ls"])[1], ["ls"])
        options, _ = __main__.parse_args(
            [
                "--build-env",
                "A=1",
                "--build-env",
                "A=2",
                "test",
                "-e",
                "B=x=y",
                "-e",
                "C=",
                "test/",
            ]
        )
        self.assertEqual(options.build_env, {"A": "2"})
        self.assertEqual(options.env, {"B": "x=y", "C": ""})

    def test_help(self) -> None:
        """Each subcommand's usage has all of its options, and the GPUs are not expanded."""

        def shown(*args: str) -> str:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertRaises(SystemExit, __main__.parse_args, [*args, "--help"])
            return plain(out.getvalue())

        with mock.patch.dict("os.environ", COLUMNS="80"):
            top = shown()
            for name in ("run", "test", "stress", "stats"):
                said = shown(name)
                usage = re.search(r"^usage: (.*)", said, re.MULTILINE)[1]
                self.assertIn(usage, top)
                flags = re.findall(r"^  (-[\w-]+)", said, re.MULTILINE)
                self.assertEqual([f for f in flags if f not in usage], ["-h"], name)
        self.assertNotIn("L4:2", top)

    def test_sizes(self) -> None:
        """What a container has by default, with a build for its GPU, and how many test
        processes it runs at once."""
        rows = []
        for gpu in (None, *run.GPUS, "L4:4", "H100:8"):
            size = test.resources(gpu, None, None)
            runner = run.resources(gpu, None, None)
            arch = run.build_arch(gpu) if gpu else ""
            shown = f"{size.cpu} cores {size.memory // 1024} GiB"
            fits, warm = test.at_once(size), f"{runner.cpu} {runner.memory // 1024}"
            rows.append(f"{gpu} {arch}: {shown} {fits} at once; run {warm}")
        self.assertExpectedInline(
            "\n".join(rows),
            """\
None : 8 cores 32 GiB 6 at once; run 8 64
T4 7.5: 4 cores 16 GiB 2 at once; run 8 64
L4 8.9: 4 cores 16 GiB 3 at once; run 8 64
A10 8.6: 4 cores 16 GiB 3 at once; run 8 64
L40S 8.9: 8 cores 32 GiB 6 at once; run 8 64
A100 8.0: 8 cores 32 GiB 5 at once; run 8 64
A100-40GB 8.0: 8 cores 32 GiB 5 at once; run 8 64
A100-80GB 8.0: 16 cores 64 GiB 11 at once; run 8 64
RTX-PRO-6000 12.0: 16 cores 64 GiB 12 at once; run 8 64
H100 9.0: 16 cores 64 GiB 11 at once; run 8 64
H100! 9.0: 16 cores 64 GiB 11 at once; run 8 64
H200 9.0: 32 cores 128 GiB 19 at once; run 8 64
B200 10.0: 32 cores 128 GiB 24 at once; run 8 64
B200+ 10.0: 32 cores 128 GiB 24 at once; run 8 64
B300 10.0: 64 cores 256 GiB 35 at once; run 8 64
L4:4 8.9: 4 cores 16 GiB 3 at once; run 32 256
H100:8 9.0: 16 cores 64 GiB 11 at once; run 64 336""",
        )

    def test_archs(self) -> None:
        l4 = (8, 9)
        for archs, runs in {
            "8.9": True,
            "8.0": True,  # its major version, from a lower minor up
            "9.0": False,
            "7.5": False,
            "7.5+PTX": True,
            "9.0+PTX": False,
            "7.5 8.6": True,
            "Hopper": True,  # passes unjudged
        }.items():
            self.assertEqual(run.runs_on(l4, archs), runs, archs)

    def test_user_tag(self) -> None:
        """Modal username goes into tags, sanitized and omitted if Modal can't tell it."""
        self.assertEqual(common.user_tag(), {"user": "someone"})
        with mock.patch.dict(modal.config.config, token_id="ak-3"):  # not a member's
            self.assertEqual(common.user_tag(), {})
        self.assertEqual(common._modal_name("Jane Doe"), "Jane-Doe")
        self.assertEqual(common._modal_name("  !!!  "), "")
        self.assertEqual(len(common._modal_name("a" * 80)), 63)

    def test_rates(self) -> None:
        l4 = test.resources("L4:2", 8, 32768)
        self.assertEqual(rate := run.hourly_rate(l4, RATES), Decimal("2.24"))
        self.assertEqual(run.idle_timeout(rate), 300)
        self.assertEqual(run.idle_timeout(rate + 78 * RATES["gpu_hour_cost_l4"]), 139)
        usage = build.Usage(7200, 7200)
        self.assertEqual(build.cost(usage, RATES), Decimal("0.10"))
        # A builder's VM has the hundredths of a second that its cores worked, and KiB
        said = "cpu  100 20 30 999 9 4 6 0 0 0\ncpu0 1 1 1 1\nMemTotal:  3145728 kB\n"
        builder = mock.Mock(**{"exec.return_value.stdout.read.return_value": said})
        self.assertEqual(build._read_vm_stats(builder), (1.6, 3.0))

    def test_variables(self) -> None:
        """Which of ptcloud's defaults and of your variables the tests run under."""
        only = "PYTORCH_TESTING_DEVICE_ONLY_FOR"
        exclude = "PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION"
        for yours, args, file, directory in (
            ({}, [], {only}, {only, exclude}),
            ({only: ""}, [], set(), {exclude}),
            ({"PYTORCH_TESTING_DEVICE_EXCEPT_FOR": "cpu"}, [], set(), {exclude}),
            ({exclude: ""}, [], {only}, {only}),
            ({}, ["--hw-classification=X"], {only}, {only}),
            ({"PYTORCH_TEST_WITH_SLOW_GRADCHECK": "1"}, [], {only}, {only}),
        ):
            table = test.default_env(yours, "L4", args)
            named = {origin: set(dict(env)) for origin, env in table.items()}
            want = {Origin.FILE: file, Origin.DIRECTORY: directory, Origin.NODE: set()}
            self.assertEqual(named, want, yours)
        self.assertEqual(set(test.default_env({}, None, []).values()), {()})
        slow = {"PYTORCH_TEST_WITH_SLOW": "1"}
        self.assertEqual(refused(test.check_env, slow), "fine")
        for name, value in (
            ("PYTORCH_COMPARE_XLA", "0"),
            ("PYTORCH_COLLECT_EXPECT", "1"),
            ("EXPECTTEST_ACCEPT", "0"),  # which expecttest takes for a yes
            ("OMP_NUM_THREADS", "1"),
            ("PYTHONPATH", "/tmp"),
            ("NUM_PARALLEL_PROCS", "2"),
            ("PYTORCH_TEST_RUN_EVERYTHING_IN_SERIAL", "0"),
            ("PTCLOUD_RUN_DIR", "/tmp"),
        ):
            instead = f"use `python -m tools.ptcloud run env {name}={value} "
            self.assertIn(instead, refused(test.check_env, {name: value}))
        self.assertIn("--accept", refused(test.check_env, {}, ["--accept"]))
        self.assertEqual(refused(test.check_env, {}, ["-k", "foo"]), "fine")

    def test_config(self) -> None:
        """What a build has for a GPU, or for none, where you say nothing of it."""
        l4 = {"TORCH_CUDA_ARCH_LIST": "8.9"}
        every = {"USE_CUDA": "1", "TORCH_CUDA_ARCH_LIST": "all"}
        images = dict.fromkeys(("12.6", "13.2"), build.CIImage("", "", "all"))
        ci = build.CI("", Path(), "", images, [], "13.2")
        for cuda, gpu, yours, config in (
            ("12.6", None, {}, {"USE_CUDA": "0"}),
            ("12.6", "L4", {}, l4),
            ("13.2", "L4", {}, {**l4, "USE_FBGEMM": "0"}),
            ("12.6", None, {"USE_CUDA": "1"}, every),
            ("12.6", None, {"TORCH_CUDA_ARCH_LIST": "8.0"}, every),
        ):
            self.assertEqual(build.default_config(ci, cuda, gpu, yours), config)

        def archive(_: str, paths: list[str], tar: Path) -> None:
            with tarfile.open(tar, "w") as out:
                for path in paths:
                    out.add(HERE.parents[2] / path, arcname=path)

        with (
            tempfile.TemporaryDirectory() as a,
            tempfile.TemporaryDirectory() as b,
            mock.patch.object(sync, "archive", archive),
        ):
            clean = build.facts("HEAD", Path(a))
            with mock.patch.dict("os.environ", PYTORCH_BUILD_VERSION="2.99.0"):
                dirty = build.facts("HEAD", Path(b))
                self.assertEqual(os.environ["PYTORCH_BUILD_VERSION"], "2.99.0")
            self.assertEqual(clean.images, dirty.images)

    def test_direct(self) -> None:
        """Which names run without a listing: a test's in full, unless it can be several."""
        plain, many = "test_nn", "test_testing"  # which has pytest's parametrization
        with mock.patch.object(test, "has_pytest_parametrize", lambda n, _: n == many):
            for name, node, direct in (
                (plain, "TestA::test_b", True),
                (plain, "test_b", True),
                (plain, "TestA", False),
                (plain, "TestA::TestB", False),
                (many, "TestA::test_b", False),
                (many, "TestA::test_b[c]", True),
                ("a[b]/test_c", "TestA", False),
            ):
                target = f"test/{name}.py::{node}"
                chosen = Selection(0, name, Origin.NODE, (target,), ())
                named, collected = test.partition([chosen], False, "HEAD")
                went = bool(named), bool(collected)
                self.assertEqual(went, (direct, not direct), node)
                all_of_it = test.partition([chosen], True, "HEAD")
                self.assertEqual(all_of_it, ([], [chosen]))
        # What a file has is read from the snapshot, whatever became of it since
        texts = {"test_a": b"pytest.fixture \xe9", "test_b": b"", "in/test_c": b""}
        with tempfile.TemporaryDirectory() as place, contextlib.chdir(place):
            Path("test/in").mkdir(parents=True)
            for name, text in {**texts, "in/conftest": b"mark.parametrize"}.items():
                Path(f"test/{name}.py").write_bytes(text)
            Path("test/test_d.py").symlink_to("test_a.py")
            sync.git("init", "-q")
            sync.git("add", ".")
            tree = sync.git("write-tree")
            shutil.rmtree("test")
            names = *texts, "test_d", "test_e"
            some = [name for name in names if test.has_pytest_parametrize(name, tree)]
        self.assertEqual(some, ["test_a", "in/test_c", "test_d"])
        for args in (["-k", "a"], ["-ka"], ["--deselect=a"], ["--lf"], ["-vm", "a"]):
            self.assertTrue(test.filters_tests(args), args)
        self.assertFalse(test.filters_tests(["-v", "--maxfail=1", "-x"]))

    def test_outcomes(self) -> None:
        """How a test ended, from each of its runs."""
        for runs, outcome in {
            "mpi:skipped nccl:passed gloo:skipped": "passed",
            "nccl:failed nccl:skipped gloo:passed": "failed",
            "nccl:passed gloo:failed gloo:passed": "flaky",
            "nccl:failed gloo:crashed": "failed",
            "failed xfailed": "xfailed",
            "failed passed skipped": "flaky",
            "failed crashed": "crashed",
            "nccl:failed nccl:passed gloo:not_run": "not_run",
        }.items():
            tried = []
            for n, each in enumerate(runs.split()):
                backend, _, ended = each.rpartition(":")
                tried.append({"backend": backend, "outcome": ended, "said": f"{n}"})
            found = test.outcomes({"f::t": tried}, {"f": "why"})["f::t"]
            fails = [outcome] if outcome in test.FAILED else test.FAILED
            last = [run["said"] for run in tried if run["outcome"] in fails][-1:]
            said = "why" if outcome == "not_run" else (last or [""])[0]
            self.assertEqual(found, (outcome, said), runs)
        # A backend had the test and never ran it. And no later run undoes an unexpected pass
        first = {"backend": "nccl", "runs": "skipped"}
        for notes, outcome in (
            ([first, {"backend": "gloo", "tests": ["f::t"]}], "not_run"),
            ([{"runs": "xpassed"}, {"runs": "xfailed"}], "xpassed"),
        ):
            processes = []
            for note in notes:
                run = {"nodeid": "f::t", "backend": note.get("backend", ""), "said": ""}
                ran = [{**run, "outcome": end} for end in note.get("runs", "").split()]
                processes.append({**note, "runs": ran})
            found = test.outcomes(test.runs_of({"processes": processes}, ["f::t"]), {})
            self.assertEqual(found, {"f::t": (outcome, "")}, notes)
        # Its time counts for later runs if it ran once, and passed or was skipped: below 0
        once = lambda outcome: [{"outcome": outcome, "ms": 7}]  # noqa: E731
        runs = {"f::a": once("passed"), "f::b": once("skipped"), "f::c": once("failed")}
        runs["f::d"] = once("failed") + once("passed")
        timings = test.RunTimes("cpu")
        timings.record(test.Shard(tests={"f": [*runs]}), runs)
        self.assertEqual(timings.seen, {"f": {"a": 7, "b": -7}})
        # Others go by a file that ran whole, once all of its tests have ended somehow
        timings.whole = {"f": [*runs]}
        ended = dict.fromkeys(runs, ("failed", ""))
        self.assertEqual(timings.full(ended), timings.seen)
        self.assertEqual(timings.full({**ended, "f::d": ("not_run", "")}), {})
        self.assertEqual(timings.full({"f::a": ("passed", "")}), {})  # then a Ctrl-C

    def test_shard_errors(self) -> None:
        """What is wrong with a shard beside its tests, and why those without a run have
        none."""
        shard = test.Shard(tests={"f": ["test/f.py::t"]})
        limits = {"shard": 1, "limit": 120, "test_limit": 30}
        more = "f failed, and run_test.py said more: ?"
        late = "nothing moved for 30s in test/f.py::t"
        for how, outcome, wrong in (
            (("exited", 1, {"f": " ?"}), "failed", more),
            (("exited", 1), "failed", "run_test.py exited with 1, and named no file"),
            (("exited", -9), "failed", "run_test.py exited with -9"),
            (("gave_up",), "passed", "ended at the shard's limit of 2min"),
            # The test ended after all, as its launch did
            (("stalled", None, {}, "f", "test/f.py::t"), "passed", late),
        ):
            ran = {**limits, "launches": [worker.Launch(*how)]}
            found = {"test/f.py::t": (outcome, "")}
            errors = test.shard_errors(ran, shard, found, "log")
            self.assertEqual([e["message"] for e in errors], [wrong], how)
        early = "a process of its file ended before its tests were done"
        hung = "its file was ended after 30s in which nothing moved"
        stops = "its file failed, maybe before this test's distributed backend"
        for how, processes, why in (
            (("exited", 0), [], "its file never got to pytest"),
            (("exited", 0), [{"status": 0}], None),
            (("exited", 1), [{}], early),
            (("stalled", None, {}, "f"), [{}], hung),
            (("exited", 1, {"f": ""}), [{"status": 1}], None),
            (("exited", 1, {"f": ""}), [{"status": 5, "backend": "test"}], stops),
            (("missed", 1, {"f": ""}), [{"status": 5, "backend": "test"}], None),
        ):
            of = [{"file": "test/f.py", **process} for process in processes]
            ran = {**limits, "launches": [worker.Launch(*how)], "processes": of}
            self.assertEqual(test.unrun(ran, ["f"]).get("test/f.py"), why)

    def test_watch(self) -> None:
        """How far a shard is, from what its processes note and what run_test.py prints."""
        with tempfile.TemporaryDirectory() as directory:
            notes, output = Path(directory, "notes"), Path(directory, "output")
            notes.mkdir()
            output.touch()
            where = {"a b.py::t1": "a b", "a b.py::t2": "a b", "c.py::t": "c"}
            watch = worker.Watch(notes, output, where)
            watch.begin(0)
            begins = '{"start": "a b.py::t1", "at": 1}\n'
            ends = '{"end": "a b.py::t1", "outcome": "passed", "said": "", "ms": 5}\n'
            at_c = {"a b": 1}, "c", "c.py::t"
            for path, text, said in (
                (output, "Running a b 1/2 ... [", ({}, None, None)),
                (output, "now]\n", ({}, "a b", None)),
                (notes / "1", begins, ({}, "a b", "a b.py::t1")),
                (notes / "1", ends, ({"a b": 1}, "a b", None)),
                (output, "a b 1/2 failed! Killed\n", ({"a b": 1}, None, None)),
                (output, "Running c 2/2 ... [now]\n", ({"a b": 1}, "c", None)),
                (notes / "2", begins.replace("a b.py::t1", "c.py::t"), at_c),
                # Printed by a test that runs a run_test.py of its own
                (output, "Running d 1/1 ... [now]\nd 1/1 failed! Killed\n", at_c),
                (output, "Finished c 2/2 ... [now]\n", ({"a b": 1}, None, None)),
            ):
                with open(path, "a") as file:
                    file.write(text)
                self.assertEqual(watch.look(), said, text)
            self.assertEqual(watch.failed, {"a b": " Killed"})

    def test_pace(self) -> None:
        """A container says that its machine is slow when most of its last twelve looks took
        four times as long as usual, and it looks every ten seconds, however long it takes."""

        def look() -> float:
            now[0] += (took := next(looks))
            return took

        def nap(seconds: float) -> None:
            self.assertGreaterEqual(seconds, 0)
            now[0] += seconds

        for paces, said in (
            ([0.4] * 12, [4.0]),
            ([0.39] * 9 + [15.0] * 6, []),  # half of them were fine
            ([0.1] * 9 + [0.4] * 7, [4.0]),
        ):
            told, looks = mock.Mock(), iter(paces)
            with self.clock() as now, mock.patch.object(worker, "pace", look):
                with mock.patch.object(worker.time, "sleep", nap):
                    self.assertRaises(StopIteration, worker.watch_pace, told, "ta-1")
            words = [call.args[0] for call in told.put.call_args_list]
            self.assertEqual(words, [(0, "ta-1", times) for times in said], paces)
            self.assertAlmostEqual(now[0] - 100, sum(max(took, 10) for took in paces))
        # What it takes is CPU time, which a busy container leaves alone
        with mock.patch.object(worker.time, "thread_time", side_effect=[1.0, 1.5]):
            self.assertEqual(worker.pace(), 0.5)

    def test_slow_machines(self) -> None:
        """The shards of a container on a slow machine start again on another: each shard
        once, and few containers of a run are stopped."""

        def word(number: int, container: str) -> tuple[Any, ...]:
            return number, container, 1, {}, None, None

        def hear(*words: tuple[Any, ...], modal: str = "true") -> list[str]:
            """What the log says to these words."""
            queue = mock.Mock(get_many=mock.Mock(return_value=words))
            with mock.patch.object(sys, "executable", modal), logged() as lines:
                test.hear(queue, running)
            return lines

        moved = " is 5 times slower than usual: moving its 2 shards to another"
        meter = progress.Meter(None, Decimal(1))
        running = progress.Running(meter, [test.Shard()] * 45, procs=2)
        hear(*(word(n, c) for n, c in enumerate("aabbc", 1)))
        running.back.append({"shard": 5})
        self.assertEqual(hear((0, "c", 5.0)), [])  # nothing runs there
        # Without Modal's word all stays as it was, and the next word tries again
        slow = (0, "a", 4.0), (0, "a", 5.0), (0, "b", 5.0)  # one try for each container
        for seconds, said in ((30, "cat: "), (-1, "Command ")):  # cat knows no -m
            with mock.patch.object(test, "STOP_SECONDS", seconds):
                lines = hear(*slow, modal="cat")
            for name, line in zip("ab", lines, strict=True):
                self.assertIn(f"could not stop container {name}: {said}", line)
        self.assertEqual(hear(*slow[:2]), ["container 1" + moved])
        self.assertEqual([*running.flying()], [3, 4])
        hear(word(1, "d"), word(1, "a"))  # late from a
        self.assertEqual(running.started[1].container, "d")
        self.assertEqual(hear((0, "b", 5.0)), [])  # one in twenty, but at least one
        more = [word(n, f"e{n}") for n in range(6, 46)]
        # a says so until it is gone, and shard 1, now on d, has moved before. With what
        # comes after its word, b may be stopped too
        slow = (0, "a", 5.0), (0, "d", 5.0), (0, "b", 5.0)
        self.assertEqual(hear(*slow, *more), ["container 2" + moved])
        self.assertEqual(hear((0, "e6", 5.0)), [])

    def test_calls(self) -> None:
        """How files are shared out to containers: evenly, and all that is asked of a file
        to one. In another, the file could have other tests."""
        names = [f"test_{n % 96}" for n in range(110)]
        some = [Selection(n, a, Origin.FILE, (), ()) for n, a in enumerate(names)]
        workers, meter = mock.Mock(), progress.Meter(None, Decimal(1))
        listing = workers.return_value.collect.starmap
        listing.return_value = []
        with tempfile.TemporaryDirectory() as place:
            with mock.patch.dict("os.environ", LOCAL_MODAL=place):
                test.collect(workers, some, [], meter)
        given = listing.call_args[0][0]
        files = [{one.name for one in share} for share, *_ in given]
        self.assertEqual([len(each) for each in files], [16] * 6)  # each once

    def test_guesses(self) -> None:
        """What a test should take: what it last took, what its file's other tests take, or
        what CI says of the file."""
        times = [1.0, 2.0, 3.0, 4.0, 10.0, -9.0]  # the last one was skipped
        result = listed("test_a", times)
        history = known([result])

        def guess(tests: int, ci: float = 0.0, **more: Any) -> list[float]:
            asked = replace(listed("test_a", [1.0] * tests), **more)
            history.ci = {"test_a": ci}
            return [seconds for _, seconds in test.timed([asked], history, False)[0]]

        # What is known, and the mean of those that passed
        self.assertEqual(guess(8, 60.0), [*map(abs, times), 4.0, 4.0])
        # Too few are known for a mean
        self.assertEqual(guess(13, 65.0)[6:], [5.0] * 7)
        history.history = {}
        self.assertEqual(guess(100, 500.0)[0], 5.0)
        self.assertEqual(guess(2500, 500.0)[0], 0.4)  # twice CI's
        part = replace(result.selection, targets=("test/test_a.py::T",))
        self.assertEqual(guess(100, 500.0, selection=part)[0], 1.0)
        self.assertEqual(guess(1)[0], 1.0)
        self.assertEqual(guess(6400)[0], 0.4)
        # A process for each test, and how long one takes to start
        self.assertEqual(guess(1, subproc=True, seconds=40.0)[0], 21.0)

    def test_ci_times(self) -> None:
        stats = {
            "default": {"default": {"a": 5.0, "b": 1.0}},
            "linux-jammy-py3.12-gcc11": {"default": {"a": 9.0}},
            "linux-jammy-cuda13-py3.12-gcc11": {"default": {"a": 7.0, "c": 8.0}},
            "linux-jammy-py3.12-gcc11-debug": {"default": {"a": 99.0}},
            "linux-jammy-py3.12-clang18": {"default": {"a": 99.0}},
            "win-vs2022": {"default": {"a": 99.0}},
        }
        answer = io.BytesIO(json.dumps(stats).encode())
        of_each = {False: {"a": 9.0, "b": 1.0}, True: {"a": 7.0, "b": 1.0}}
        with mock.patch.object(test, "urlopen", return_value=answer):
            self.assertEqual(test._ci_times({"a", "b"}), of_each)
        with mock.patch.object(test, "urlopen", side_effect=OSError):
            self.assertEqual(test._ci_times({"a"}), {False: {}, True: {}})

    def test_plan(self) -> None:
        """A plan has each test once, and keeps apart what must not run together."""
        choose = random.Random(0)
        for trial in range(60):
            results = []
            for n in range(choose.randint(1, 12)):
                size = choose.choice([1, 3, 40, 400])
                seconds = [choose.choice([0.01, 0.5, 9, 200]) for _ in range(size)]
                env = choose.choice([(), (("A", "1"),)])
                alone = choose.random() < 0.2
                result = listed(f"f{n}", seconds, n, env=env, alone=alone)
                result.serial = set(result.ids[: choose.choice([0, 0, 2])])
                result.status = choose.choice(["ok", "ok", "ok", "direct"])
                results.append(result)
            cap, procs = choose.choice([None, 1, 2, 7]), choose.choice([1, 6])
            how = {"auto": cap is None, "rate": Decimal(1)}
            shards, _ = test.plan(results, procs, cap, known(results), **how)
            due = [nid for result in results for nid in result.ids]
            test.check_plan(shards, due)
            by_id = {nid: result for result in results for nid in result.ids}
            for shard in shards:
                self.assertLessEqual(len(shard.tests), test.MAX_FILES_PER_SHARD)
                want = set()
                for nid in shard.nodeids():
                    result = by_id[nid]
                    ok = result.status == "ok"
                    solo = result.alone or nid in result.serial or not ok
                    want.add((result.selection.env, ok, "solo" if solo else "pool"))
                self.assertEqual(want, {(shard.env, shard.collected, shard.pool)})
        held = [test.Shard(tests={"a": ["a::b"]}), test.Shard(tests={"a": ["a::b"]})]
        wrong = refused(test.check_plan, held, ["a::b"])
        self.assertEqual(
            wrong, "ptcloud's plan is wrong: a::b is in 2 shards, not in 1"
        )

    def test_plan_sizes(self) -> None:
        """How plans of four kinds of run look: small, one big file, one of each, and a file
        with a test that takes far longer than its others."""
        small = [listed(f"s{n}", [1.0] * 20, n) for n in range(4)]
        big = [listed("big", [2.0] * 3000, 9)]
        odd = [listed("odd", [600.0, *[1.0] * 2000], 8)]
        rows = []
        for results in (small, big, [*small, *big], odd):
            took = {}
            for cap in (None, 0, 2):
                how = {"auto": cap is None, "rate": Decimal(1)}
                planned = test.plan(results, 6, cap or None, known(results), **how)
                shards, most = planned
                sizes = Counter((round(s.seconds), len(s.tests)) for s in shards)
                took[cap] = test.estimated(*test.durations(shards), most, 6)
                comes_to = f"{took[cap].seconds} s, {took[cap].containers} up"
                rows.append(f"{cap}: {comes_to}, {dict(sizes)}")
            # What is picked is at most 5% slower than the plain plan, and no dearer
            self.assertLessEqual(took[None].seconds, 1.05 * took[0].seconds)
            self.assertLessEqual(took[None].billed, took[0].billed)
        # The last small file, which just doesn't fit beside the others, takes no container
        near = [listed("near", [1.0] * 840, 7), listed("last", [0.3], 6)]
        near += [listed(f"n{n}", [1.0] * 14, n) for n in range(5)]
        how = {"auto": True, "rate": Decimal(1)}
        shards, most = test.plan(near, 3, None, known(near), **how)
        self.assertEqual((len(shards), most), (9, 3))
        self.assertExpectedInline(
            "\n".join(rows),
            """\
None: 28 s, 1 up, {(28, 1): 4}
0: 112 s, 1 up, {(112, 4): 1}
2: 28 s, 1 up, {(28, 1): 4}
None: 122 s, 9 up, {(122, 1): 32, (120, 1): 21}
0: 128 s, 9 up, {(128, 1): 50}
2: 508 s, 2 up, {(508, 1): 12}
None: 122 s, 9 up, {(122, 1): 32, (120, 1): 21, (112, 4): 1}
0: 128 s, 9 up, {(128, 1): 50, (112, 4): 1}
2: 538 s, 2 up, {(270, 1): 10, (268, 1): 13, (112, 4): 1}
None: 608 s, 1 up, {(608, 1): 1, (408, 1): 5}
0: 608 s, 3 up, {(608, 1): 1, (126, 1): 11, (125, 1): 6}
2: 608 s, 1 up, {(608, 1): 1, (408, 1): 5}""",
        )

    def test_caps(self) -> None:
        """How the containers of a limit are shared: by the work of each pool."""
        for pool, solo, cap, caps in (
            (60 * [10.0], [], 4, (4, 0)),
            ([], 9 * [100.0], 4, (0, 4)),
            (12 * [8.0], [100.0], 3, (2, 1)),
            (60 * [100.0], 9 * [111.0], 4, (2, 2)),
            (60 * [100.0], 9 * [1000.0], 4, (1, 3)),
            (60 * [10.0], 9 * [100.0], 1, (1, 1)),  # one after the other
            (60 * [10.0], 9 * [100.0], None, (None, None)),
        ):
            self.assertEqual(test.split_cap(pool, solo, cap, 6), caps)
        # One container takes the pools in turn, and any that runs one shard takes both
        both = 6 * [60.0], [100.0]
        self.assertEqual(test.estimated(*both, 1, 6), (160, 190.0, 1))
        self.assertEqual(test.estimated(*both, 2, 1), (240, 490.0, 2))

    def test_history_files(self) -> None:
        """A run adds a file for each test file, with its own times, and changes none. Of a
        test, the mean of the newest three files counts."""
        now, real = [1.8e9], modal.Volume._listdir

        async def far(volume: Any, path: str) -> Any:
            if "test_b" in path:
                raise OSError("no network")
            await asyncio.sleep(9 if "test_c" in path else 0.2)
            return await real(volume, path)

        def save(seen: times.History) -> None:
            now[0] += 1
            times.save("cpu", "key", seen)

        def load(machine: str = "cpu", settings: str = "key") -> times.History:
            files = {"nn/test_a", "test_b", "test_c"}
            loading = times.Loading(machine, settings, files)
            history = loading.end(1)
            self.assertTrue(loading.done.is_set())
            return {file: tests for file, tests in history.items() if tests}

        with (
            tempfile.TemporaryDirectory() as place,
            mock.patch.dict("os.environ", LOCAL_MODAL=place),
            mock.patch.object(time, "time", lambda: now[0]),
        ):
            volume = modal.Volume(times.VOLUME)
            self.assertEqual(load(), {})
            save({"nn/test_a": {"T::test_1": 1}})
            now[0] += times.TTL
            self.assertEqual(load(), {})
            for ms in (400, 10, 20, 60):
                save({"nn/test_a": {"T::test_1": ms, "T::test_2": ms}})
            self.assertEqual(load(), {"nn/test_a": {"T::test_1": 30, "T::test_2": 30}})
            # Times are saved even if Modal doesn't say whose they are
            tests = {"T::test_1": -3, "T::test_2": 40}
            seen = dict.fromkeys(["nn/test_a", "test_b", "test_c"], tests)
            with mock.patch.object(modal, "Workspace", None):
                save(seen)
            self.assertEqual(load(), seen)
            self.assertEqual((load("l4"), load(settings="other")), ({}, {}))
            save({"nn/test_a": {"T::test_1": 8, "T::test_3": -5}})
            want = {"T::test_1": 34, "T::test_2": 50, "T::test_3": -5}  # 34 of 8 and 60
            self.assertEqual(load()["nn/test_a"], want)
            folder = Path(volume.place, times.FOLDER.format("cpu", "nn/test_a", "key"))
            newest = max(folder.iterdir(), key=lambda path: path.stat().st_mtime)
            self.assertExpectedInline(
                gzip.decompress(newest.read_bytes()).decode(),
                """\
{
 "user": {
  "name": "someone",
  "id": "us-1"
 },
 "saved": "2027-02-14T08:00:07Z",
 "file": "nn/test_a",
 "settings": "key",
 "passed_ms": {
  "T::test_1": 8
 },
 "skipped_ms": {
  "T::test_3": 5
 }
}""",
            )
            # What can't be read is left out alone: another format, no network, too slow
            now[0] += 1
            another = io.BytesIO(gzip.compress(b'{"another": "format"}'))
            volume.put_file(another, f"{folder}/another.json.gz")
            want = {"T::test_1": 8, "T::test_2": 40, "T::test_3": -5}
            with mock.patch.object(modal.Volume, "_listdir", far):
                self.assertEqual(load(), {"nn/test_a": want})
                # A Ctrl-C ends the load too
                loading = times.Loading("cpu", "key", ["test_c"])
                ctrl_c = [KeyboardInterrupt, None]
                with mock.patch.object(loading.done, "wait", side_effect=ctrl_c):
                    self.assertRaises(KeyboardInterrupt, loading.end, 9)
                self.assertTrue(loading.done.wait(5))

    @contextlib.contextmanager
    def clock(self) -> Iterator[list[float]]:
        """For the block, the time is what the list says."""
        now = [100.0]
        with mock.patch.object(progress.time, "monotonic", lambda: now[0]):
            yield now

    def test_meter(self) -> None:
        """Containers cost from one count of them to the next, until the run ends."""
        with self.clock() as now:
            meter = progress.Meter(None, Decimal(3600), Decimal(5), began=100.0)
            meter.look()  # nothing to ask yet
            self.assertEqual((meter.seconds(130.0), meter.where()), (0.0, ""))
            answers = iter([0, 2, 3])
            meter.ask, meter.doing = lambda: next(answers), "collecting"
            self.assertEqual(progress.price([meter], 100.0), "cost unknown")
            for now[0] in (110.0, 120.0, 130.0):
                meter.look()
            self.assertEqual((meter.up, meter.seconds(130.0)), (3, 20.0))
            now[0] = 140.0
            with self.assertRaises(StopIteration):
                meter.look()  # no answer: as many as before
            self.assertEqual(meter.seconds(140.0), 50.0)
            meter.ask, meter.doing = lambda: 0, "running"
            meter.look()  # they are gone before the run is
            now[0] = 150.0
            meter.end()
            now[0] = 160.0  # which has ended it for good
            meter.end()
            self.assertEqual(progress.price([meter, meter], 999.0), "~$110.00")
            said = "30 s with no container ? 10 s collecting ? 10 s running"
            self.assertEqual(plain(meter.where()), said)
            late = progress.Meter(None, Decimal(1))
            # A run that ends before Modal has answered
            told: dict[str, Any] = {}
            short = test.Run(late, tell=told.update)
            late.ask = lambda: short.end(0, 0, {}) or 2
            late.look()
            self.assertEqual((late.known(), late.up), (False, 0))
            self.assertEqual((told["cost_usd"], told["cost_incomplete"]), (None, True))
            # A benchmark's trial tells no one, and costs until its app has ended
            trial = test.Run(progress.Meter(None, Decimal(1)))
            trial.end(0, 0, {})
            self.assertIsNone(trial.meter.ended)

    def test_progress(self) -> None:
        """The block while files are collected, and while shards run."""

        def frame(*states: Any, width: int = 100, most: int = 3) -> str:
            rows = progress.drawn(states, now[0], 0, most, width)
            return re.sub(r"\d\d:\d\d:\d\d", "<now>", plain("\n".join(rows))) + "\n"

        with self.clock() as now:
            meter = progress.Meter("L4", Decimal(3600), Decimal("0.5"), began=100.0)
            collecting = progress.Collecting(meter, 40, calls=2)
            now[0] = 300.0
            said = [frame(collecting), collecting.title()]
            collecting.back |= {1, 2, 3, 4}  # before Modal counts a container
            said += [frame(collecting)]
            meter.ask = lambda: 1
            meter.look()
            now[0] = 310.0
            said += [frame(collecting), collecting.title()]
            meter.ask = lambda: 0  # it is gone, and what it cost isn't
            meter.look()
            said += [frame(collecting)]
            meter.ask = lambda: 2
            meter.look()
            shards = [
                test.Shard(tests={"nn/test_a": ["test/nn/test_a.py::T::test_1"] * 200}),
                test.Shard(tests={"test_b": ["test/test_b.py::T::test_2"] * 9}),
                test.Shard(tests={"test_c": ["test/test_c.py::test_3"]}, pool="solo"),
                test.Shard(tests={"test_d": ["test/test_d.py::test_4"]}, pool="solo"),
            ]
            running = progress.Running(meter, shards, procs=2, began=now[0])
            for number, container, slot in ((1, "a", 1), (2, "a", 2), (3, "b", 1)):
                running.report(number, container, slot, {"test_c": 1}, None, None)
            now[0] = 340.0
            on = "nn/test_a", "nn/test_a.py::T::test_1"
            running.report(1, "a", 1, {"nn/test_a": 50}, *on)
            running.report(2, "a", 2, {"test_b": 1}, "test_b", None)
            running.back.append({"shard": 3})
            running.failed = 2
            now[0] = 420.0
            running.report(1, "a", 1, {"nn/test_a": 50}, *on)  # its time goes on
            said += [frame(running), plain(running.title())]
            said.append(frame(running, width=60, most=1))
            said.append(plain(progress.line(running, now[0])))
            free = progress.Meter(None, Decimal(1), began=now[0], ask=lambda: 2)
            free.look()
            running = progress.Running(free, shards, max_containers=2, began=now[0])
            running.report(4, "b", 1, {}, "test_d", None)
            said.append(frame(running))
        self.assertExpectedInline(
            "\n".join(said),
            """\
ptcloud <now> ????? no L4 yet ? 3:20 ? build ~$0.50
                       try --gpu A10 or T4: Ctrl-C is free while nothing runs

ptcloud: no L4 yet
ptcloud <now> ????? collecting 10% ? 4/40 files ? 0/2 L4 ? 3:20 ? ~$0.50

ptcloud <now> ????? collecting 10% ? 4/40 files ? 1/2 L4 ? 3:30 ? ~$10.50

ptcloud: collecting
ptcloud <now> ????? collecting 10% ? 4/40 files ? 0/2 L4 ? 3:30 ? ~$10.50

ptcloud <now> ????? testing 24% ? 52/211 tests ? 2 FAILED ? 2/2 L4 ? 1:50 ? ~$230.50
 L4 (1.1) 1:20 [ 50/200] test_a.py::T::test_1
 L4 (1.2) 1:20 [  1/  9] test_b.py

ptcloud 24% ? 2 failed
ptcloud <now> ????? testing 52/211 tests ? 2 FAILED
 L4 (1.1) 1:20 [ 50/200] test_a.py::T::test_1
 ? and 1 more running

testing 24% ? 52/211 tests ? 2 FAILED ? 2/2 L4 ? 1:50
ptcloud <now> ????? testing 0% ? 0/211 tests ? 2/2 containers ? 0:00 ? ~$0.00
 CPU (1.1) 0:00 [0/1] test_d.py
""",
        )

    def test_arrows(self) -> None:
        """A light with a tail runs over the arrows: in orange to the left while files are
        collected, in green to the right while tests run. They are dark in a phase in
        which no container works."""
        idle = progress.Meter(None, Decimal(1), last=(0.0, 1.0, 0))
        meter = progress.Meter(None, Decimal(1), last=(0.0, 1.0, 1))
        shard = test.Shard(tests={"test_a": ["test/test_a.py::T::test_1"]})
        running = progress.Running(idle, [shard])
        running.report(1, "a", 1, {}, None, None)
        states = [progress.Collecting(idle, 1), progress.Collecting(meter, 1), running]
        orange = {"38;5;215": "1", "38;5;208": "2", "38;5;130": "3", "2": "<"}
        green = {"1;92": "1", "32": "2", "2;32": "3", "2": ">"}

        def lights(turn: int) -> str:
            """The arrows of both rows: a 1 for the light, a 2 and a 3 for its tail."""
            said = []
            rows = progress.drawn(states, 1.0, turn, 0, 80)
            for row, arrow, signs in zip(rows, "\u2039\u203a", (orange, green)):
                codes = re.findall(rf"\033\[([\d;]+)m{arrow}\033\[0m", row)
                said.append("".join(signs[code] for code in codes))
            return " ".join(said)

        said = [lights(turn) for turn in range(9)]
        meter.last = (0.0, 1.0, 0)
        said.append(lights(2))
        running.back.append({"shard": 1})
        said.append(lights(2))
        self.assertExpectedInline(
            "\n".join(said),
            """\
<<<<1 1>>>>
<<<12 21>>>
<<123 321>>
<123< >321>
123<< >>321
23<<< >>>32
3<<<< >>>>3
<<<<< >>>>>
<<<<1 1>>>>
<<<<< 321>>
<<<<< >>>>>""",
        )

    def test_lines(self) -> None:
        """Without a terminal a line says how far a run is as that moves, and after five
        minutes in which nothing did."""
        ended = threading.Event()
        tests = [f"test/test_a.py::T::test_{n}" for n in range(9)]

        def hear() -> None:  # ten seconds a time
            now[0] = min(now[0] + 10, 800)
            done = {"test_a": min(int(now[0]) // 10 - 10, 5)}
            running.report(1, "a", 1, done, None, None)
            if now[0] == 800:
                ended.set()
            if now[0] > 120:  # Modal soon stops to answer
                raise ConnectionError("no answer")

        with self.clock() as now, logged() as lines:
            meter = progress.Meter(None, Decimal(1), began=now[0], ask=lambda: 1)
            with progress.polled(meter.look):
                pass  # over before Modal is asked: it is once more at the end
            self.assertEqual(meter.up, 1)
            shard = test.Shard(tests={"test_a": tests})
            running = progress.Running(meter, [shard], began=now[0])
            with mock.patch.object(progress, "POLL_SECONDS", 0):
                with progress.shown(running, hear):
                    ended.wait(10)
            self.assertNotIn(
                "ptcloud-progress", [t.name for t in threading.enumerate()]
            )
        self.assertExpectedInline(
            "\n".join(line for line in lines if "no answer" not in line),
            """\
  testing 22% ? 2/9 tests ? 1/1 container ? 0:20 ? ~$0.01
  testing 44% ? 4/9 tests ? 1/1 container ? 0:40 ? ~$0.01
  testing 55% ? 5/9 tests ? 1/1 container ? 1:00 ? ~$0.02
  testing 55% ? 5/9 tests ? 1/1 container ? 6:00 ? ~$0.10
  testing 55% ? 5/9 tests ? 1/1 container ? 11:00""",
        )

    def test_colors(self) -> None:
        """A terminal gets the log's lines in color, unless you want none or it has none."""
        kinds = logger.RING, {**logger.CONTINUED, "margin": "Logs"}, logger.VERBATIM
        told = {"levelno": logging.INFO, "msg": logger.magenta("$1") + "\033[K"}
        records = [logging.makeLogRecord({**told, **kind}) for kind in kinds]

        def lines(tty: bool, **env: str) -> str:
            stderr = mock.Mock(**{"isatty.return_value": tty})
            with (
                mock.patch.dict("os.environ", env, clear=True),
                mock.patch.object(sys, "stderr", stderr),
            ):
                said = "\n".join(map(logger._Formatter().format, records))
            said = re.sub(r"\d\d:\d\d:\d\d", "<now>", said)
            return said.replace("\033", "^").replace("\a", "$")

        self.assertExpectedInline(
            lines(True, TERM="xterm"),
            """\
$^[2mptcloud^[0m ^[2m<now>^[0m ^[32m info^[0m ^[35m$1^[0m^[K
                  ^[2mLogs^[0m ^[35m$1^[0m^[K
^[35m$1^[0m^[K""",
        )
        self.assertExpectedInline(
            lines(False, TERM="xterm"),
            """\
ptcloud <now>  info $1
                  Logs $1
$1""",
        )
        for env in ({"NO_COLOR": "1"}, {"TERM": "dumb"}):
            self.assertEqual(lines(True, **env), f"${lines(False)}", env)
        # NO_COLOR also strips colors from progress.Block's live rows on a terminal
        screen, plain = io.StringIO(), {"NO_COLOR": "1", "TERM": "xterm"}
        with (
            mock.patch.object(screen, "isatty", return_value=True),
            mock.patch.dict("os.environ", plain, clear=True),
            progress.Block(screen) as block,
        ):
            block.draw([logger.magenta("$1")], "title")
        self.assertIn("$1\033[K\n", screen.getvalue())
        self.assertNotIn("\033[35m", screen.getvalue())

    def test_block(self) -> None:
        """What a terminal gets: rows that are drawn again in place, under the log."""
        terminal = io.StringIO()
        with progress.Block(terminal) as block:
            block.draw(["one", "two"], "title")
            block.draw(["one", "two"], "title")  # the same: nothing is written
            block.write("a line\n")
            block.draw(["three"], "title")
        self.assertExpectedInline(
            terminal.getvalue()
            .replace("\033", "^")
            .replace("\a", "$")
            .replace("\r", "<"),
            """\
^[?25l^[22;2t^]2;title$^[?7lone^[K
two^[K
^[?7h^[J<^[2Aa line^[K
^[?7lone^[K
two^[K
^[?7h^[J<^[2A^[?7lthree^[K
^[?7h^[J<^[1A^[?7l^[?7h^[J^[23;2t^[?25h""",
        )

    def test_reads(self) -> None:
        """Which changes a build reads."""
        reads = frozenset({"torch/csrc/a.cpp"})
        for path, status, read in (
            ("torch/csrc/a.cpp", "M", True),
            ("torch/csrc/unread.cpp", "M", False),
            ("torch/csrc/new.cpp", "A", True),
            ("aten/src/ATen/new.cpp", "A", True),
            ("c10/core/new.h", "A", True),
            ("functorch/csrc/new.cpp", "A", True),
            ("torch/nn/a.py", "A", False),
            ("test/test_nn.py", "M", False),
            ("setup.py", "M", True),
            ("third_party/fbgemm", "M", True),
            ("cmake/a.cmake", "M", True),
            ("torchgen/gen.py", "M", False),
            (".ci/docker/triton_version.txt", "M", True),
            (".ci/docker/triton_xpu_version.txt", "M", False),
        ):
            changes = {path: status}
            found = lineage.read_by_build(changes, reads, {})
            self.assertEqual(found, [path] * read, path)
        pins = {".ci/docker/triton_xpu_version.txt": "M"}
        self.assertTrue(lineage.read_by_build(pins, reads, {"USE_XPU": "1"}))
        self.assertFalse(lineage.read_by_build(pins, reads, {"USE_XPU": "OFF"}))

    def test_records(self) -> None:
        """A build's record comes back only whole."""
        built = lineage.Build("im-1", "a" * 40, 2.0, frozenset({"x"}), "ci:img-1")
        path = Path(self.enterContext(tempfile.TemporaryDirectory()), "key.json.gz")
        self.assertIsNone(lineage.read(path))
        lineage.write(path, built)
        self.assertEqual(lineage.read(path), built)
        raw = path.read_bytes()
        for broken in (b"", raw[:-9], raw[:10] * 2, gzip.compress(b"{}")):
            path.write_bytes(broken)
            self.assertIsNone(lineage.read(path))

    def test_hints(self) -> None:
        """What to do when Modal has lost a build image, which two of its errors can say."""
        gone = "the build image is gone: pass --build-force to build a new one"
        for name, said, hints in (
            ("NotFoundError", "Image im-1a not found", [gone]),
            ("ConflictError", "Could not find image with ID im-1a", [gone]),
            ("NotFoundError", "Sandbox sb-1a not found", []),
            ("NotFoundError", "Environment 'sim-1' not found", []),
            ("ConflictError", "Sandbox already finished", []),
            ("ImageBuildError", "Image build for im-1a failed", []),
        ):
            with logged() as lines:
                build.hint(getattr(modal.exception, name)(said))
            self.assertEqual(lines, hints, said)

    def test_upstream(self) -> None:
        """Which remote URLs point at pytorch/pytorch: github.com or an SSH host alias."""
        for url, found in (
            ("https://GitHub.com/PyTorch/PyTorch/", True),
            ("github.com:pytorch/pytorch", True),
            ("git@github-work:pytorch/pytorch.git", True),
            ("ssh://git@ssh.github.com:443/pytorch/pytorch.git", True),
            ("https://github.com/pytorch/pytorch-canary", False),
            ("https://github.com/notpytorch/pytorch", False),
            ("https://github.example.com/pytorch/pytorch", False),
            ("https://github-enterprise.corp.com/pytorch/pytorch", False),
            ("ssh://git@github-enterprise.corp.com/pytorch/pytorch", False),
            ("/home/me/github/pytorch/pytorch", False),
            ("github/pytorch/pytorch", False),
        ):
            self.assertEqual(bool(sync.UPSTREAM.search(url)), found, url)

    @unittest.skipUnless(shutil.which("cmake") and shutil.which("ninja"), "needs CMake")
    def test_inputs(self) -> None:
        """What a build says it read: its sources, their headers, and CMake's files."""
        project = "cmake_minimum_required(VERSION 3.18)\nproject(demo C)\n"
        sources = {
            "CMakeLists.txt": f"{project}add_library(demo demo.c)\n",
            "demo.c": '#include "demo.h"\nint demo(void) { return DEMO; }\n',
            "demo.h": "#define DEMO 1\n",
        }
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        for name, text in sources.items():
            (root / name).write_text(text)
        for command in ("cmake -G Ninja -S . -B build", "ninja -C build"):
            subprocess.run(command.split(), cwd=root, check=True, capture_output=True)
        self.assertEqual(inputs.build_inputs(str(root)), sorted(sources))

    def test_steps(self) -> None:
        """What a builder does: the first words of each step."""

        def steps(config: dict[str, str], *changed: str, clone: bool = False) -> str:
            changes = None if clone else dict.fromkeys(changed, "M")
            files = {"script": Path("/s/inputs.py"), "inputs": Path("/s/inputs")}
            told = recipe.plan(config, changes, bundle=Path("/s/bundle"), **files)
            self.assertEqual(told.env.items() & config.items(), config.items())
            shell = "source .ci/pytorch/common_utils.sh && "  # before its words
            each = [step.command.removeprefix(shell).split()[:3] for step in told.steps]
            return " | ".join(map(" ".join, each))

        cpu, cuda = {"USE_CUDA": "0"}, {"TORCH_CUDA_ARCH_LIST": "8.9"}
        self.assertExpectedInline(
            "\n".join(
                (
                    steps(cpu, clone=True),
                    steps(cuda, clone=True),
                    steps(cpu, "torch/csrc/a.cpp"),
                    steps(cpu, "third_party/fbgemm", "torch/a.py"),
                    steps(cpu, ".gitmodules"),
                    steps(cuda, "requirements-build.txt", "torchgen/gen.py"),
                    steps(cpu, ".ci/docker/triton_version.txt"),
                )
            ),
            """\
for t in | git fetch -q | git checkout -q | git submodule sync | nested() { set | pip install -q | ccache -z && | retry bash scripts/install_triton_wheel.sh | python -m compileall | python -c 'from | python /s/inputs.py /pytorch
for t in | git fetch -q | git checkout -q | git submodule sync | nested() { set | pip install -q | ccache -z && | retry bash scripts/install_triton_wheel.sh | python tools/native_aot/build_stage2.py | python -m compileall | python -c 'from | python /s/inputs.py /pytorch
git fetch -q | git checkout -q | ccache -z && | python /s/inputs.py /pytorch
git fetch -q | git checkout -q | git submodule sync | nested() { set | ccache -z && | python -m compileall | python /s/inputs.py /pytorch
git fetch -q | git checkout -q | git clean -q | git submodule sync | nested() { set | ccache -z && | python /s/inputs.py /pytorch
git fetch -q | git checkout -q | pip install -q | ccache -z && | python tools/native_aot/build_stage2.py | python /s/inputs.py /pytorch
git fetch -q | git checkout -q | ccache -z && | retry bash scripts/install_triton_wheel.sh | python /s/inputs.py /pytorch""",
        )

    def test_builder_ends(self) -> None:
        """A builder costs money until it ends. Ctrl-C ends it, also if it comes once as the
        builder gets its files, and again as its cache is saved."""
        how: dict[str, Any] = {"changes": {}}
        with tempfile.TemporaryDirectory() as tmp:
            bundle, output = Path(tmp, "bundle"), sys.stderr
            with mock.patch.object(build, "modal") as sdk:
                builder = sdk.Sandbox.create.return_value
                builder.filesystem.copy_from_local.side_effect = KeyboardInterrupt
                builder.exec.return_value.wait.side_effect = KeyboardInterrupt
                with self.assertRaises(KeyboardInterrupt):
                    build.build(None, bundle, {}, output, **how)
                builder.terminate.assert_called_once()
                # What can fail without a builder does so before there is one
                sdk.Sandbox.create.reset_mock()
                with self.assertRaises(OSError):
                    build.build(None, Path(tmp, "no", "bundle"), {}, output, **how)
                sdk.Sandbox.create.assert_not_called()
                # SIGTERM leaves no time to save the cache
                builder.reset_mock()
                builder.filesystem.copy_from_local.side_effect = common.Killed(143)
                with self.assertRaises(common.Killed):
                    build.build(None, bundle, {}, output, **how)
                builder.exec.assert_not_called()
                builder.terminate.assert_called_once()

    def test_killable(self) -> None:
        """SIGTERM and SIGHUP end ptcloud once, with their exit code, also if Modal's SDK
        drops the exception, and leave no trace. nohup keeps SIGHUP away."""
        both = signal.SIGTERM, signal.SIGHUP
        self.addCleanup(signal.signal, both[1], signal.signal(both[1], signal.SIG_DFL))

        def handlers() -> list[Any]:
            return [signal.getsignal(each) for each in (*both, signal.SIGALRM)]

        before = handlers()
        for signum, code in zip(both, (143, 129)):
            with self.assertRaises(common.Killed) as caught, common.killable():
                try:
                    signal.raise_signal(signum)
                finally:  # which nothing cuts short
                    ignored = handlers()[:2]
                    signal.raise_signal(signal.SIGALRM)
            self.assertEqual(ignored, [signal.SIG_IGN] * 2)
            self.assertEqual(caught.exception.code, code)
            self.assertEqual(handlers(), before)
        with self.assertRaises(common.Killed) as caught, common.killable():
            with contextlib.suppress(common.Killed):
                signal.raise_signal(signal.SIGHUP)
            self.assertTrue(signal.alarm(0))
            signal.raise_signal(signal.SIGALRM)
        self.assertEqual(caught.exception.code, 129)
        # SIGHUP arriving while another error is unwinding must not cut cleanup short
        cleaned = False
        with self.assertRaises(OSError), common.killable():
            try:
                raise OSError("terminal gone")
            finally:
                signal.raise_signal(signal.SIGHUP)
                signal.raise_signal(signal.SIGALRM)
                cleaned = True
        self.assertTrue(cleaned)
        # Waiting on build.locked() is still interruptible by SIGTERM
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root / "lock").open("w") as held:
                fcntl.flock(held, fcntl.LOCK_EX)
                timer = threading.Timer(0.1, os.kill, [os.getpid(), signal.SIGTERM])
                timer.start()
                try:
                    with self.assertRaises(common.Killed) as caught, common.killable():
                        with build.locked(root):
                            pass
                finally:
                    timer.cancel()
        self.assertEqual(caught.exception.code, 143)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        with common.killable():
            signal.raise_signal(signal.SIGHUP)

    def test_step_files(self) -> None:
        """A sync and build finds nothing in builds/ but the records, whatever a killed
        one left there, and leaves nothing but them, also when it is interrupted."""
        with tempfile.TemporaryDirectory() as tmp:
            builds, records = Path(tmp, "builds"), ["key.json.gz", "key.log"]
            left = "index.lock", "build.bundle.lock", ".modal-sandbox-fs-tmp-a"
            (builds / "ci/.github").mkdir(parents=True)
            for name in (*left, "key.json.tmp", *records):
                (builds / name).touch()
            stopped = self.assertRaises(KeyboardInterrupt)
            with stopped, build.locked(Path(tmp)) as scratch:
                self.assertEqual(sorted(os.listdir(scratch)), records)
                (scratch / "ci").mkdir()
                made = "index", "ci.tar", "build.bundle", "inputs.py", "build.inputs"
                for name in made:
                    (scratch / name).touch()
                raise KeyboardInterrupt
            self.assertEqual(sorted(os.listdir(builds)), records)

    def test_snapshot_index(self) -> None:
        """A snapshot leaves your index alone: git works on a copy of it, in the
        directory that the snapshot is given."""
        envs: list[dict[str, str] | None] = []
        with tempfile.TemporaryDirectory() as tmp:
            yours = Path(tmp, "yours")
            yours.write_text("index")

            def git(*args: str, env: Any = None, stdin: str = "") -> str:
                envs.append(env)
                modified = "a.py\0" if "-m" in args else ""  # one file, so that it adds
                return str(yours) if args[0] == "rev-parse" else modified

            with mock.patch.object(sync, "git", git):
                sync.snapshot_tree(Path(tmp))
            self.assertEqual(Path(tmp, "index").read_text(), "index")
            # Between finding your index and the commit, every call is on the copy
            used = [env and env.get("GIT_INDEX_FILE") for env in envs[1:-1]]
            self.assertEqual(used, [f"{tmp}/index"] * 4)

    def test_runner_ends(self) -> None:
        """A runner stays warm after a command that ended by itself, and after nothing else.
        The one that a run gets beside a busy one always ends, and that one is left alone."""
        size, image = run.resources(None, 1, None), mock.Mock(image_id="im", commit="c")
        ends = [("execute", None), ("sync_files", SystemExit(1)), ("show", OSError())]
        ends += [("execute", KeyboardInterrupt()), ("execute", common.Killed(143))]
        for (step, error), state in itertools.product(ends, ("new", "warm", "busy")):
            with (
                self.subTest(step=step, error=error, state=state),
                tempfile.TemporaryDirectory() as tmp,
                mock.patch.multiple(run, modal=mock.DEFAULT, sync_files=mock.DEFAULT),
                mock.patch.object(run, "ptcloud_dir", return_value=Path(tmp)),
                mock.patch.object(run, "execute", return_value=3),
                mock.patch.object(run, step, side_effect=error, return_value=3),
                open(Path(tmp, "no-gpu-1-8192.lock"), "w") as lock,
            ):
                started = run.modal.Sandbox.create.return_value
                noted = run.modal.Sandbox.from_id.return_value
                started.object_id, noted.object_id = "sb-new", "sb-old"
                noted.poll.return_value = None
                saved = Path(tmp, "no-gpu-1-8192.json")
                if state != "new":
                    old = {"sandbox": "sb-old", "image": "im", "commit": "c"}
                    saved.write_text(json.dumps(old))
                if state == "busy":
                    fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    code = run.command(image, "d", size, Decimal(1), ["ls"], "")
                except BaseException as raised:
                    self.assertIs(raised, error)
                else:
                    self.assertEqual(code, 3)
                runner = noted if state == "warm" else started
                ended = bool(error) or state == "busy"
                self.assertEqual(runner.terminate.call_count, ended)
                self.assertEqual(saved.exists(), state == "busy" or not error)
                if state == "busy":
                    noted.terminate.assert_not_called()
                    self.assertEqual(json.loads(saved.read_text()), old)

    def test_time_out(self) -> None:
        """A command that ran out of time, as Modal says it in one of two ways, ends ptcloud
        with a code of its own. SIGKILL can also be the end of one that had time left."""
        for said, limit, code in (
            (-1, 9, 124),
            (137, 0, 124),
            (137, 9, 137),
            (0, 0, 0),
        ):
            process = mock.Mock(stdout=[], **{"wait.return_value": said})
            sandbox = mock.Mock(object_id="sb-1", **{"exec.return_value": process})
            own = mock.patch.object(run, "ptcloud_dir", return_value=Path("/own"))
            limited = mock.patch.object(run, "COMMAND_TIMEOUT", limit)
            with own, limited, logged() as lines:
                try:
                    got, late = run.execute(sandbox, ["pytest"], ""), False
                except SystemExit as end:
                    got, late = end.code, True
            self.assertEqual((got, late), (code, said == -1 or not limit and said > 0))
            self.assertEqual("timed out" in "".join(lines), late)
            self.assertEqual(sandbox.exec.call_args.kwargs["timeout"], limit)

    def test_full_disk(self) -> None:
        """A full disk ends ptcloud with an error: only a closed pipe is none."""
        process = mock.Mock(stdout=[b"a"], **{"wait.return_value": 0})
        sandbox = mock.Mock(object_id="sb-1", **{"exec.return_value": process})
        full = mock.Mock(**{"buffer.flush.side_effect": OSError(28, "disk full")})
        own = mock.patch.object(run, "ptcloud_dir", return_value=Path("/own"))
        with own, mock.patch.object(sys, "stdout", full), self.assertRaises(OSError):
            run.execute(sandbox, ["cat"], "")

    def test_sync_files(self) -> None:
        """What a runner is fed is in the sandbox's own directory under sandboxes/,
        which is gone afterwards, also when the feeding fails."""
        fed: list[str] = []

        def feed(sandbox: Any, file: str, command: str) -> None:
            self.assertTrue(os.path.exists(file), file)
            fed.append(file)
            if file.endswith(".tar"):
                sys.exit(1)  # as when the runner's command fails

        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(run, "ptcloud_dir", return_value=Path(tmp)) as where,
                mock.patch.object(sync, "diff", return_value={"a": "D", "b": "M"}),
                mock.patch.object(sync, "archive", lambda _, paths, tar: tar.touch()),
                mock.patch.object(run, "feed", feed),
                self.assertRaises(SystemExit),
            ):
                run.sync_files(mock.Mock(object_id="sb-1"), "old", "new")
            where.assert_called_once_with("sandboxes")
            self.assertEqual(fed, [f"{tmp}/sb-1/deleted", f"{tmp}/sb-1/changes.tar"])
            self.assertEqual(os.listdir(tmp), [])

    def test_list_warm(self) -> None:
        """Another run may end a warm runner just as list_warm looks at it."""
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a/sandboxes").mkdir(parents=True)
            Path(tmp, "a/sandboxes/gone.json").symlink_to("nowhere")
            with mock.patch.object(run, "ptcloud_dir", return_value=Path(tmp, "a")):
                self.assertEqual(run.list_warm(), [])

    def test_secrets(self) -> None:
        for path in (".env", "a/.env.local", "id_rsa", "b/key.PEM", "credentials.json"):
            self.assertTrue(sync.is_secret_path(path), path)
        for ending in ["pem", "key", "p12", "pfx", "jks", "keystore", "kdbx"]:
            self.assertTrue(sync.is_secret_path(f"a/mine.{ending}"), ending)
        for path in ("test/env.py", "keys.py", "tokens.txt"):
            self.assertFalse(sync.is_secret_path(path), path)

    def test_stress_checks(self) -> None:
        """What makes a benchmark's run count for nothing."""
        ids = [f"test/{name}.py::T::test_a" for name in stress.FILES]
        said, skip = {}, {ids[0]: ("skipped", "")}
        silent = progress.Meter(None, Decimal(1), ask=lambda: 1)
        for name, change in {
            "fine": lambda run: None,
            "a file without tests": lambda run: run.verdicts.pop(ids[0]),
            "a retry": lambda run: tries.append({"nodeid": ids[0]}),
            "a time is missing": lambda run: seen.popitem(),
            "a flaky test": lambda run: run.result.update(flaky=[ids[0]]),
            "other outcomes": lambda run: run.verdicts.update(skip),
            "no history": lambda run: setattr(run.timings, "hits", 3),
            "no word from Modal": lambda run: setattr(run, "meter", silent),
        }.items():
            machine = stress.Machine(None, Decimal(1), None, "", [], {})
            for warm in (False, True):
                seen, tries = dict.fromkeys(ids, 1), [{"nodeid": nid} for nid in ids]
                shard = test.Shard(tests={"all": ids})
                ran = {"shard": 1, "container": "a", "seconds": 1.0, "cores": 1.0}
                run = test.Run(progress.Meter(None, Decimal(1), last=(9.0, 0.0, 0)))
                run.timings = test.RunTimes("cpu", seen={"g": seen})
                run.timings.hits = len(ids) if warm else 0
                run.state = progress.Running(run.meter, [shard])
                run.state.back.append({**ran, "processes": [{"runs": tries}]})
                run.verdicts = dict.fromkeys(ids, ("passed", ""))
                counts = {"passed": len(ids), "skipped": 0}
                run.result = {"flaky": [], "outcomes": counts}
                if warm:
                    change(run)
                with logged() as lines:
                    fine = machine.record(run, 0)
            said[name] = "counts" if fine else lines[0]
        self.assertIsNone(machine.trials[-1]["cost_usd"])
        self.assertExpectedInline(
            json.dumps(said, indent=1),
            """\
{
 "fine": "counts",
 "a file without tests": "stress did not collect tests in test_binary_ufuncs",
 "a retry": "stress needs a complete run without failures or retries",
 "a time is missing": "stress needs one timing per passed or skipped test",
 "a flaky test": "stress needs a complete run without failures or retries",
 "other outcomes": "stress test IDs or outcomes changed between runs",
 "no history": "stress did not reuse the warm timing history",
 "no word from Modal": "stress could not measure container usage"
}""",
        )

    def test_stats(self) -> None:
        """Spend by user email across build, run, test, and other apps."""
        now = datetime(2026, 3, 15, 12, 0, tzinfo=UTC)
        day1 = datetime(2026, 3, 1, tzinfo=UTC)
        day15 = datetime(2026, 3, 15, tzinfo=UTC)

        def row(
            app_id: str, desc: str, when: datetime, cost: str, tags: dict[str, str]
        ) -> Any:
            return SimpleNamespace(
                object_id=app_id,
                description=desc,
                interval_start=when,
                cost=Decimal(cost),
                tags=tags,
            )

        rows = [
            row("ap-build", build.APP, day1, "1.50", {}),
            row("ap-build", build.APP, day15, "2.00", {}),
            row("ap-run", run.APP, day15, "3.00", {}),
            row("ap-run-empty", run.APP, day15, "1.25", {}),
            row("ap-t1", test.APP, day15, "4.00", {"user": "alice"}),
            row("ap-t2", test.APP, day1, "5.00", {}),
            row("ap-o1", "custom-exp", day1, "6.00", {}),
            row("ap-o2", "old-deployed", day15, "7.00", {}),
            row("ap-o3", "orphan-app", day15, "0.50", {}),
            row("ap-o4", "ambig-app", day15, "1.00", {"user": "Alex"}),
        ]
        members = [
            SimpleNamespace(name="alice", email="alice@ex.com"),
            SimpleNamespace(name="Alex", email="alex1@ex.com"),
            SimpleNamespace(name="Alex", email="alex2@ex.com"),
        ]
        events = [
            SimpleNamespace(
                action="app.run",
                status="success",
                timestamp=day1,
                actor=SimpleNamespace(name="Bob Smith", email="bob@ex.com", id="us-2"),
                targets=[SimpleNamespace(type="app", id="ap-t2")],
            ),
            SimpleNamespace(
                action="app.run",
                status="success",
                timestamp=day1,
                actor=SimpleNamespace(name="alice", email="alice@ex.com", id="us-1"),
                targets=[SimpleNamespace(type="app", id="ap-o1")],
            ),
            SimpleNamespace(
                action="app.deploy",
                status="success",
                timestamp=datetime(2026, 1, 20, tzinfo=UTC),
                actor=SimpleNamespace(name="Bob Smith", email="bob@ex.com", id="us-2"),
                targets=[SimpleNamespace(type="app", id="ap-o2")],
            ),
            # Failed newer deploy must not hijack ownership of ap-o2
            SimpleNamespace(
                action="app.deploy",
                status="error",
                timestamp=day15,
                actor=SimpleNamespace(name="eve", email="eve@ex.com", id="us-9"),
                targets=[SimpleNamespace(type="app", id="ap-o2")],
            ),
        ]
        sb_calls: list[tuple[str, datetime, datetime | None]] = []
        sb_data = {
            # 3 chunks * (0.70 + 0.30) = 3.00 vs 3.50 billed -> 0.50 unattributed
            "ap-build": [
                SimpleNamespace(tags={"user": "alice"}, cost=Decimal("0.70")),
                SimpleNamespace(tags={"user": "Bob-Smith"}, cost=Decimal("0.30")),
            ],
            "ap-run": [
                SimpleNamespace(tags={"user": "alice"}, cost=Decimal("3.00")),
            ],
            "ap-run-empty": [],
        }
        report_attempts = 0

        async def fake_report(
            *, start: datetime, end: datetime, resolution: str, tag_names: list[str]
        ) -> list[Any]:
            nonlocal report_attempts
            report_attempts += 1
            if report_attempts == 1:
                raise modal.exception.ResourceExhaustedError("slow down")
            return [r for r in rows if start <= r.interval_start < end]

        async def fake_audit(query: str, *, since: datetime, until: datetime) -> Any:
            for ev in events:
                if ev.action in query and since <= ev.timestamp < until:
                    yield ev

        async def fake_members() -> list[Any]:
            return members

        async def fake_lookup(app_id: str) -> Any:
            async def fake_stats(
                *, since: datetime, until: datetime | None, group_by_tags: list[str]
            ) -> Any:
                sb_calls.append((app_id, since, until))
                for group in sb_data[app_id]:
                    yield group

            sandboxes = SimpleNamespace(stats=SimpleNamespace(aio=fake_stats))
            return SimpleNamespace(sandboxes=sandboxes)

        ws = SimpleNamespace(
            billing=SimpleNamespace(report=SimpleNamespace(aio=fake_report)),
            audit_logs=SimpleNamespace(fetch=SimpleNamespace(aio=fake_audit)),
            members=SimpleNamespace(list=SimpleNamespace(aio=fake_members)),
        )
        with (
            mock.patch.object(modal.Workspace, "from_context", return_value=ws),
            mock.patch.object(modal.App, "lookup", SimpleNamespace(aio=fake_lookup)),
            mock.patch.object(stats, "RETRY_DELAYS", (0,)),
            mock.patch.object(stats, "AUDIT_INTERVAL", 0.0),
            logged() as lines,
        ):
            got = stats.report(now=now)
        self.assertEqual(got["start_date"], "2026-01-01")
        self.assertEqual(got["end_date"], "2026-03-15")
        # ap-build spanned 15 days -> 3 chunks of <=7d, final chunk uses until=None
        build_calls = [c for c in sb_calls if c[0] == "ap-build"]
        self.assertEqual(len(build_calls), 3)
        self.assertIsNone(build_calls[-1][2])
        self.assertIn("no sandbox stats for ap-run-empty", "\n".join(lines))
        # alice@ex.com: build=2.10, run=3.00, test=4.00, other=6.00 -> 15.10
        # bob@ex.com: build=0.90, run=0, test=5.00, other=7.00 -> 12.90
        # unknown: build=0.50 (unattributed), run=1.25 (empty), other=0.50 -> 2.25
        # Alex (ambiguous display name): other=1.00
        self.assertEqual(
            list(got["users"]), ["alice@ex.com", "bob@ex.com", "unknown", "Alex"]
        )
        self.assertEqual(got["users"]["alice@ex.com"]["total_usd"], 15.1)
        self.assertEqual(got["users"]["alice@ex.com"]["build_usd"], 2.1)
        self.assertEqual(got["users"]["alice@ex.com"]["run_usd"], 3.0)
        self.assertEqual(got["users"]["alice@ex.com"]["test_usd"], 4.0)
        self.assertEqual(got["users"]["alice@ex.com"]["other_usd"], 6.0)
        self.assertEqual(got["users"]["bob@ex.com"]["build_usd"], 0.9)
        self.assertEqual(got["users"]["bob@ex.com"]["other_usd"], 7.0)
        self.assertEqual(got["users"]["bob@ex.com"]["test_usd"], 5.0)
        self.assertEqual(got["users"]["unknown"]["build_usd"], 0.5)
        self.assertEqual(got["users"]["unknown"]["run_usd"], 1.25)
        self.assertEqual(got["users"]["unknown"]["other_usd"], 0.5)
        self.assertEqual(got["users"]["Alex"]["other_usd"], 1.0)
        self.assertEqual(got["total_usd"], 31.25)
        # Future start date after default end date refuses cleanly
        with logged() as err, self.assertRaises(SystemExit):
            stats.report(start_date=date(2026, 4, 1), now=now)
        self.assertIn("--start-date", err[0])


if __name__ == "__main__":
    run_tests()
