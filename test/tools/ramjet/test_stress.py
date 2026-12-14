# Owner(s): ["module: devx"]

import contextlib
import importlib.util
import io
import json
import logging
import re
import statistics
import sys
import tempfile
import threading
import time
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


HAS_MODAL = importlib.util.find_spec("modal") is not None
if HAS_MODAL:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from tools.ramjet import (
        __main__ as cli,
        build,
        lineage,
        logger,
        progress,
        stress,
        test,
        times,
    )

    sys.path.pop(0)


@unittest.skipUnless(HAS_MODAL, "requires modal")
@instantiate_parametrized_tests
class TestStress(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_warm_skip_cannot_mask_a_missing_pass(self):
        cpu = stress.run.Resources(None, 8, 32768)
        image = lineage.Build("id", "base", 0)
        machine = stress.Machine(cpu, Decimal(1), image, "key", {})
        kept = {"a": ["test_a"], "b": ["test_b"]}
        shard = test.Shard(tests=kept)
        verdicts = {"test_a": ("passed", ""), "test_b": ("skipped", "")}
        result = test.tallied(verdicts, dict.fromkeys(verdicts))

        def record(source):
            sources = {"a": times.digest(source), "b": times.digest("unchanged")}
            timings = test.RunTimes("cpu", sources, slow=True, history=machine.history)
            test.timed(kept, timings, test.Found(kept=kept))
            timings.record(shard, {"test_a": 500, "test_b": 1}, verdicts)
            meter = progress.Meter(None, machine.rate)
            meter.told(1, "collecting")
            meter.told(1, "running")
            meter.told(0, "running")
            trial = stress.Trial(meter, machine.history, {}, timings=timings)
            trial.result = {
                **result,
                "outcome_digest": "same",
                "sampled": 0,
                "restarted_shards": [],
            }
            return machine.record(trial, 0, Decimal(0))

        self.assertTrue(record("original"))
        self.assertTrue(record("original"))
        with self.assertLogs(stress.log, "ERROR"):
            self.assertFalse(record("changed"))
        self.assertEqual([t["timing_hits"] for t in machine.trials], [0, 1, 0])

    @parametrize(
        "flags,targets",
        [
            ([], [(None, 8, 32768), ("L4", 4, 16384)]),
            (["--cpu", "32"], [(None, 32, 131072)]),
            (["--gpu", "L4"], [("L4", 4, 16384)]),
            (["--gpu", "A10"], [("A10", 4, 16384)]),
            (["--memory", "16384"], [(None, 8, 16384)]),
            (["--gpu", "A10", "--cpu", "8"], [("A10", 8, 32768)]),
        ],
    )
    def test_targets(self, flags, targets):
        options, _ = cli.parse_args([*flags, "stress"])
        self.assertEqual(stress._resources(options), targets)

    def test_archs_before_builds(self):
        options, _ = cli.parse_args(["stress"])
        prepare = mock.Mock()
        with (
            contextlib.chdir(Path.cwd()),
            mock.patch.object(build, "official_archs", return_value="9.0"),
            self.assertLogs(stress.log, "ERROR") as logs,
            self.assertRaises(SystemExit),
        ):
            stress.benchmark(options, prepare)
        self.assertIn("can't run on L4", " ".join(logs.output))
        prepare.assert_not_called()

    @parametrize("problem", ["missing", "duplicate", "unreported", "empty"])
    def test_bad_coverage(self, problem):
        trial = stress.Trial(progress.Meter(None, Decimal(1)), times.History(), {})
        trial.collected = {name: [name] for name in stress.FILES}
        verdicts = dict.fromkeys(stress.FILES, ("passed", ""))
        ids = list(verdicts)
        if problem == "missing":
            ids.pop()
        elif problem == "duplicate":
            ids.append(ids[0])
        elif problem == "unreported":
            verdicts.pop(ids[0])
        else:
            trial.collected[ids[0]] = []
            del verdicts[ids.pop(0)]
        trial.executions = len(verdicts)
        state = progress.Running(trial.meter, [test.Shard(tests={"file": ids})])
        with self.assertLogs(stress.log, "ERROR"):
            trial.finish(state, verdicts, {}, 0)
        self.assertFalse(trial.result)

    def simulate(self, problem="", rounds=None, level="INFO"):
        flags = [] if rounds is None else ["--round", str(rounds)]
        options, _ = cli.parse_args(["stress", *flags])
        self.assertEqual(options.rounds, rounds or 4)
        image = lineage.Build("id", "base", 0)
        usage = build.Usage(7200, 0)
        prepare = mock.Mock(return_value=(image, usage, "key"))
        order = []
        cold = threading.Barrier(2, timeout=10)
        cpu_warm = threading.Event()
        gpu_app = mock.Mock()
        key = times.digest("case")
        group = times.Group("a" * 32, "b" * 32, "pool", False, False, ())
        rates = dict.fromkeys(
            (
                "cpu_hour_cost_sandbox",
                "mem_gib_hour_cost_sandbox",
                "cpu_hour_cost",
                "mem_gib_hour_cost",
                "gpu_hour_cost_l4",
            ),
            Decimal(1),
        )

        def dispatch(
            image,
            commit,
            resources,
            names,
            args,
            root,
            env,
            listing,
            rate,
            built,
            *,
            build_key,
            trial,
        ):
            self.assertEqual((commit, env, listing, built), ("tree", {}, False, 0))
            self.assertEqual(list(names), list(stress.FILES))
            self.assertEqual(logger.detail_level.get(), logging.DEBUG)
            gpu = resources.gpu
            index = order.count(gpu)
            self.assertEqual(root.name, f"{gpu or 'CPU'}-{index}")
            order.append(gpu)
            stopped = threading.Event()
            if problem == "interrupt" and gpu:

                def stop():
                    stopped.set()
                    raise OSError("stop response lost")

                gpu_app.stop.side_effect = stop
                trial.app = gpu_app
            if not index:
                cold.wait()
            if gpu and problem == "startup":
                raise stress.modal.exception.Error("app failed to start")
            if gpu and problem == "collection":
                return 1
            if not problem and options.rounds > 1:
                if gpu and not index:
                    self.assertTrue(cpu_warm.wait(10))
                elif not gpu and index == 1:
                    cpu_warm.set()
            ms = 20 if gpu else 10
            self.assertEqual(
                trial.history.seconds(group, key), ms / 1000 if index else None
            )
            trial.timings = test.RunTimes(gpu or "cpu", {})
            if problem != "gap":
                trial.timings.observed = {group: {key: ms + index}}
            trial.timings.hits = int(index > 0 and problem != "unused")
            trial.result = {
                "tests": 1,
                "outcomes": {"passed": 1, "skipped": 0},
                "outcome_digest": "different"
                if problem == "drift" and index
                else "same",
                "sampled": 3 if problem == "resample" or not index else 0,
                "flaky": ["case"] if problem == "retry" else [],
                "restarted_shards": [1] if problem == "restart" else [],
            }
            meter = trial.meter
            meter.began = time.monotonic() - [150, 90, 110, 400][index]
            if problem != "unmetered":
                meter.told(1, "collecting")
                if problem != "stale":
                    meter.told(1, "running")
                meter.told(0, "running")
                meter.billed = [360, 180, 540, 1440][index]
            if problem == "interrupt":
                if not gpu:
                    raise KeyboardInterrupt
                self.assertTrue(stopped.wait(10))
                return 130
            return int(problem == "failure" or (problem == "gpu" and gpu == "L4"))

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(stress.common, "ramjet_dir", return_value=Path(tmp)),
            mock.patch.object(
                stress.common,
                "git",
                return_value=str(Path(__file__).resolve().parents[3]),
            ),
            mock.patch.object(
                stress.sync, "snapshot_tree", return_value="tree"
            ) as snapshot,
            mock.patch.object(stress.modal, "Workspace") as workspace,
            mock.patch.object(
                stress,
                "_worker_sources",
                side_effect=lambda: problem == "edit" and len(order) >= 2,
            ),
            mock.patch.object(test, "_ci_times") as ci,
            mock.patch.object(test, "run_tests", dispatch),
            self.assertLogs(stress.log, level) as logs,
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.chdir(Path.cwd()),
        ):
            ci.return_value = {False: {}, True: {}}
            workspace.from_context.return_value.billing.rates.return_value = rates
            if problem == "interrupt":
                with self.assertRaises(KeyboardInterrupt):
                    stress.benchmark(options, prepare)
                gpu_app.stop.assert_called_once_with()
                status = 130
            else:
                status = stress.benchmark(options, prepare)
            snapshot.assert_called_once()
            ci.assert_called_once_with(stress.FILES)
            self.assertEqual(prepare.call_count, 2)
            self.assertEqual(output.getvalue(), "")
            messages = [record.getMessage() for record in logs.records]
            path = next(Path(tmp).glob("stress-*/report.json"))
            report = json.loads(path.read_text())
            if level != "INFO":
                self.assertEqual(messages[-1], f"stress report {path}")
                return status, order, "", report
            self.assertEqual(logs.records[0].levelno, logging.WARNING)
            self.assertEqual(
                messages.pop(0),
                "using fallback estimates for missing CI file times on CPU, L4",
            )
            announced = [
                r.levelno for r in logs.records if r.getMessage().startswith("testing ")
            ]
            started = max(order.count(gpu) for gpu in (None, "L4"))
            self.assertEqual(announced, [logging.INFO] * started)
            if not problem:
                expected = ["testing cold on: CPU, L4"]
                expected += [
                    f"testing {i}/{options.rounds - 1} warm on: CPU, L4"
                    for i in range(1, options.rounds)
                ]
                self.assertEqual(messages[:started], expected)
                self.assertTrue(messages[started].startswith("stress results "))
            elif problem == "gpu":
                dropped = messages.index("dropping L4 from stress")
                for message in messages[dropped + 1 :]:
                    if message.startswith("testing "):
                        self.assertTrue(message.endswith("on: CPU"))
            formatter = logger._Formatter()
            lines = "\n".join(formatter.format(record) for record in logs.records)
            plain = re.sub(r"\033\[[\d;]*m", "", lines)
            _, heading, summary = plain.partition("stress results")
            self.assertEqual(plain.count(str(path)), 1)
            if heading:
                self.assertTrue(summary.endswith(f"\n\n               Report  {path}"))
            else:
                self.assertTrue(plain.endswith(f"info stress report {path}"))
            self.assertEqual(report["rounds"], options.rounds)
            return status, order, heading + summary, report

    @parametrize("level", ["WARNING", "ERROR"])
    def test_quiet_report(self, level):
        status, _, _, report = self.simulate(rounds=1, level=level)
        self.assertEqual(status, 0)
        self.assertTrue(report["complete"])

    @parametrize(
        "requested,total,warm",
        [
            (None, 46.70, "1m 50s  $6.0000  (median of 3 • 1m 30s – 6m 40s)"),
            (1, 10.10, None),
            (2, 13.15, "1m 30s  $2.0000"),
            (3, 22.30, "1m 40s  $4.0000  (median of 2 • 1m 30s – 1m 50s)"),
        ],
    )
    def test_repeat(self, requested, total, warm):
        status, order, summary, report = self.simulate(rounds=requested)
        rounds = requested or 4
        self.assertEqual(status, 0)
        self.assertCountEqual(order, [None, "L4"] * rounds)
        self.assertTrue(report["parallel"])
        self.assertTrue(report["complete"])
        self.assertAlmostEqual(report["total_cost_usd"], total)
        expected = [
            f"stress results • ~${total:.2f} total (${total - 4:.2f} tests + $4.00 builds)",
            "                  CPU  8 cores • 32 GiB • 1 test",
            "                       Cold    2m 30s  $4.0000",
        ]
        if warm:
            expected.append(f"                       Warm    {warm}")
        expected += ["", "                   L4  4 cores • 16 GiB • 1 test"]
        self.assertEqual(summary.splitlines()[: len(expected)], expected)
        self.assertEqual(summary.count(" Warm "), 2 if warm else 0)
        self.assertEqual(list(report["machines"]), ["CPU", "L4"])
        for name in ("CPU", "L4"):
            machine = report["machines"][name]
            trials = machine["trials"]
            phases = ["cold"] + ["warm"] * (rounds - 1)
            self.assertEqual([t["phase"] for t in trials], phases)
            if not warm:
                self.assertNotIn("warm", machine)
                continue
            for key in ("seconds", "cost_usd"):
                median = statistics.median(t[key] for t in trials[1:])
                self.assertEqual(machine["warm"][f"median_{key}"], median)

    @parametrize(
        "problem,attempts",
        [
            ("failure", 2),
            ("retry", 2),
            ("restart", 2),
            ("drift", 4),
            ("resample", 4),
            ("gap", 2),
            ("unused", 4),
            ("unmetered", 2),
            ("stale", 2),
            ("edit", 2),
        ],
    )
    def test_incomplete(self, problem, attempts):
        status, order, summary, report = self.simulate(problem)
        self.assertEqual(status, 1)
        self.assertFalse(summary)
        self.assertFalse(report["complete"])
        self.assertEqual(len(order), attempts)

    @parametrize("problem", ["gpu", "startup", "collection"])
    def test_partial(self, problem):
        status, order, summary, report = self.simulate(problem)
        self.assertEqual(status, 1)
        self.assertCountEqual(order, [None] * 4 + ["L4"])
        self.assertFalse(report["complete"])
        self.assertFalse(report["machines"]["L4"]["complete"])
        self.assertNotIn("L4", summary)
        self.assertIn("CPU", summary)

    def test_interrupted(self):
        status, order, _, report = self.simulate("interrupt")
        self.assertEqual(status, 130)
        self.assertCountEqual(order, [None, "L4"])
        self.assertFalse(report["complete"])
        self.assertAlmostEqual(report["interrupted_cost_usd"], 6.1)
        self.assertAlmostEqual(report["total_cost_usd"], 10.1)


if __name__ == "__main__":
    run_tests()
