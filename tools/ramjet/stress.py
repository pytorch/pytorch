"""Benchmark ramjet's automatic test scheduling on a fixed mix of test files."""

import argparse
import json
import logging
import os
import statistics
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import as_completed, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import modal

from tools.ramjet import build, common, lineage, progress, run, sync, test, times
from tools.ramjet.logger import (
    bold,
    CONTINUED,
    detail_level,
    dim,
    log,
    magenta,
    VERBATIM,
)


FILES = (
    "test_binary_ufuncs",
    "test_maskedtensor",
    "test_stateless_rng",
    "test_sort_and_select",
    "test_shape_ops",
    "functorch/test_eager_transforms",
    "nn/test_load_state_dict",
    "nn/test_module_hooks",
)
Prepare = Callable[[str, Path, run.Resources], tuple[lineage.Build, build.Usage, str]]


@dataclass
class Trial:
    meter: progress.Meter
    history: times.History
    ci_seconds: dict[str, float]
    cancelled: threading.Event = field(default_factory=threading.Event)
    app: modal.App | None = None
    collected: dict[str, list[str]] = field(default_factory=dict)
    executions: int = 0
    retried: bool = False
    initial_plan: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] = field(default_factory=dict)
    timings: test.RunTimes | None = None

    def finish(
        self,
        state: progress.Running,
        verdicts: dict[str, tuple[str, str]],
        report: dict[str, Any],
        sampled: int,
    ) -> None:
        expected = Counter(nid for ids in self.collected.values() for nid in ids)
        planned = Counter(nid for shard in state.shards for nid in shard.nodeids())
        missing = [name for name in FILES if not self.collected.get(name)]
        if missing:
            log.error("stress did not collect tests in %s", ", ".join(missing))
            return
        if expected != planned or planned != Counter(verdicts.keys()):
            log.error("stress test IDs changed between collection and execution")
            return
        if self.executions != len(verdicts):
            log.error(
                "stress expected %d test runs, got %d", len(verdicts), self.executions
            )
            return
        if self.retried:
            log.error("stress detected retried tests")
            return
        stats = []
        for ran in state.back:
            if isinstance(ran, Exception):
                continue
            number = ran["shard"]
            last = state.started.get(number)
            if last and last.container != ran["container"]:
                state.restarted.add(number)
            stats.append(
                {
                    "shard": number,
                    "pool": state.shards[number - 1].pool,
                    "tests": state.sizes[number - 1],
                    "container": ran["container"],
                    "seconds": ran["seconds"],
                    "cores": ran["cores"],
                }
            )
        outcomes = sorted((nid, outcome) for nid, (outcome, _) in verdicts.items())
        self.result = {
            "tests": len(verdicts),
            "outcome_digest": times.digest(json.dumps(outcomes)),
            "initial_plan": self.initial_plan,
            "shards": len(state.shards),
            "shard_stats": stats,
            "restarted_shards": sorted(state.restarted),
            "sampled": sampled,
            **report,
        }


def _resources(options: argparse.Namespace) -> list[run.Resources]:
    single = options.gpu or options.cpu or options.memory
    return [
        test.resources(gpu, options.cpu, options.memory)
        for gpu in ((options.gpu,) if single else (None, "L4"))
    ]


def _worker_sources() -> dict[Path, bytes]:
    # Modal mounts these from the worktree each time an app starts.
    package = Path(__file__).resolve().parent
    paths = [package.parent / "__init__.py", *package.rglob("*.py")]
    return {path: path.read_bytes() for path in paths}


@dataclass
class Machine:
    resources: run.Resources
    rate: Decimal
    image: lineage.Build
    build_key: str
    ci_seconds: dict[str, float]
    history: times.History = field(default_factory=times.History)
    trials: list[dict[str, Any]] = field(default_factory=list)
    active: Trial | None = None
    spent: Decimal = Decimal(0)
    complete: bool = False

    def record(self, trial: Trial, code: int, cost: Decimal) -> bool:
        meter = trial.meter
        timings = trial.timings
        row: dict[str, Any] = {
            "phase": "warm" if self.trials else "cold",
            "exit_code": code,
            "seconds": round(meter.asked - meter.began, 3),
            "container_seconds": round(meter.billed, 3),
            "cost_usd": float(cost),
            "seconds_by_phase": meter.spent,
            "timing_hits": timings.hits if timings else 0,
            **trial.result,
        }
        self.trials.append(row)
        if (
            code
            or not trial.result
            or row["flaky"]
            or row["restarted_shards"]
            or not timings
        ):
            log.error("stress needs a complete run without failures or retries")
            return False
        if not meter.billed or not {"collecting", "running"} <= meter.observed:
            log.error("stress could not measure container usage in both phases")
            return False
        # A duplicate attempt or missing timestamp makes a duration unusable.
        counts = row["outcomes"]
        measured = sum(map(len, timings.observed.values()))
        if not counts["passed"] or measured != counts["passed"] + counts["skipped"]:
            log.error("stress needs one timing per passed or skipped test")
            return False
        if len(self.trials) == 1:
            # Freeze the first run's timings. Every repeat sees the same inputs.
            record = times.decode(
                times.encode(timings.profile, timings.observed), timings.profile
            )
            if not record or timings.hits:
                log.error("stress could not seed the timing history")
                return False
            self.history.merge(record)
        elif row["outcome_digest"] != self.trials[0]["outcome_digest"]:
            log.error("stress test IDs or outcomes changed between runs")
            return False
        elif row["sampled"] or timings.hits != counts["passed"]:
            log.error("stress did not reuse the warm timing history")
            return False
        return True


def _measure(
    machines: list[Machine],
    names: dict[str, list[str]],
    commit: str,
    directory: Path,
    sources: dict[Path, bytes],
    rounds: int,
) -> bool:
    cancelled = threading.Event()
    labels = [m.resources.gpu or "CPU" for m in machines]
    scheduled = labels.copy()
    announcements = threading.Lock()
    announced = -1

    def stopped() -> bool:
        if not cancelled.is_set() and _worker_sources() != sources:
            log.error("ramjet source changed during stress")
            cancelled.set()
        return cancelled.is_set()

    def sequence(machine: Machine) -> None:
        nonlocal announced
        resources = machine.resources
        name = resources.gpu or "CPU"
        for index in range(rounds):
            with announcements:
                if cancelled.is_set():
                    return
                if index > announced:
                    announced = index
                    round_name = f"{index}/{rounds - 1} warm" if index else "cold"
                    log.info("testing %s on: %s", round_name, ", ".join(scheduled))
            phase = f"warm {index}/{rounds - 1}" if index else "cold"
            log.debug("stress %s %s", name, phase)
            work = directory / f"{name}-{index}"
            work.mkdir()
            meter = progress.Meter(resources.gpu, machine.rate)
            trial = Trial(meter, machine.history, machine.ci_seconds, cancelled)
            machine.active = trial
            try:
                code = test.run_tests(
                    machine.image,
                    commit,
                    resources,
                    names,
                    [],
                    work,
                    {},
                    False,
                    machine.rate,
                    Decimal(0),
                    build_key=machine.build_key,
                    trial=trial,
                )
            except modal.exception.Error as error:
                log.error("stress %s %s failed: %s", name, phase, error)
                code = 1
            finally:
                trial.app = None
                meter.told(0, "running")
            if cancelled.is_set():
                return
            cost = meter.dollars(meter.asked)
            machine.spent += cost
            machine.active = None
            valid = machine.record(trial, code, cost)
            if stopped():
                return
            if not valid:
                with announcements:
                    scheduled.remove(name)
                    log.error("dropping %s from stress", name)
                return
        machine.complete = True

    if stopped():
        return False
    if len(machines) == 1:
        sequence(machines[0])
        return not cancelled.is_set()

    with (
        progress.display(labels),
        ThreadPoolExecutor(max_workers=len(machines)) as pool,
    ):
        try:
            jobs = [pool.submit(copy_context().run, sequence, m) for m in machines]
            for job in as_completed(jobs):
                job.result()
                if cancelled.is_set():
                    return False
            return True
        finally:
            # Ctrl-C only reaches the main thread. Stop apps before joining workers.
            cancelled.set()
            for machine in machines:
                trial = machine.active
                app = trial.app if trial else None
                if app is not None:
                    try:
                        app.stop()
                    except Exception as error:
                        log.warning("could not stop stress app: %s", error)


def _duration(seconds: float) -> str:
    minutes, seconds_left = divmod(int(seconds + 0.5), 60)
    return f"{minutes}m {seconds_left:02d}s"


def _summary(report: dict[str, Any], total: Decimal, builds: Decimal) -> None:
    total, builds = round(total, 2), round(builds, 2)
    log.info(
        "stress results %s %s total (%s tests + %s builds)",
        dim("•"),
        magenta(f"~${total:.2f}"),
        magenta(f"${total - builds:.2f}"),
        magenta(f"${builds:.2f}"),
    )
    first = True
    for name, machine in report["machines"].items():
        if not machine["complete"]:
            continue
        cold, *warm = machine["trials"]
        rows = [("Cold", _duration(cold["seconds"]), cold["cost_usd"], "")]
        if warm:
            seconds = [row["seconds"] for row in warm]
            took = statistics.median(seconds)
            cost = statistics.median(row["cost_usd"] for row in warm)
            low, high = min(seconds), max(seconds)
            machine["warm"] = {
                "median_seconds": took,
                "min_seconds": low,
                "max_seconds": high,
                "median_cost_usd": cost,
            }
            spread = ""
            if len(warm) > 1:
                span = f"{_duration(low)} – {_duration(high)}"
                spread = "  " + dim(f"(median of {len(warm)} • {span})")
            rows.append(("Warm", _duration(took), cost, spread))
        if not first:
            log.info("", extra=VERBATIM)
        first = False
        specs = (
            common.count(machine["cpu"], "core"),
            f"{machine['memory'] / 1024:g} GiB",
            common.count(cold["tests"], "test"),
        )
        label = {**CONTINUED, "margin": name, "margin_style": bold}
        log.info(" %s", dim(" • ").join(specs), extra=label)
        width = max(len(duration) for _, duration, _, _ in rows)
        for phase, duration, cost, spread in rows:
            log.info(
                " %s    %s  %s%s",
                phase,
                bold(duration.rjust(width)),
                magenta(f"${cost:.4f}"),
                spread,
                extra=CONTINUED,
            )


def benchmark(options: argparse.Namespace, prepare: Prepare) -> int:
    os.chdir(common.repo_root())
    names = test.names([f"test/{name}.py" for name in FILES])
    selected = _resources(options)
    for target in selected:
        if target.gpu:
            run.check_archs(target.gpu, build.official_archs(options.build_cuda))
    rates = modal.Workspace.from_context().billing.rates()
    targets = {r: run.hourly_rate(r, rates, kind="") for r in selected}
    peak = run.hourly_rate(
        run.Resources(None, run.MAX_CORES, run.MAX_GIB * 1024), rates
    )
    root = common.ramjet_dir()
    directory = Path(tempfile.mkdtemp(prefix="stress-", dir=root))
    path = directory / "report.json"
    machines: list[Machine] = []
    finished = summarized = False
    meter: progress.Meter | None = None
    builds = Decimal(0)
    report: dict[str, Any] = {
        "files": FILES,
        "rounds": options.rounds,
        "parallel": len(targets) > 1,
        "machines": {},
        "complete": False,
    }
    ci = test._ci_times(FILES)
    missing = [r.gpu or "CPU" for r in targets if len(ci[bool(r.gpu)]) < len(FILES)]
    if missing:
        log.warning(
            "using fallback estimates for missing CI file times on %s",
            ", ".join(missing),
        )
    token = detail_level.set(logging.DEBUG)
    try:
        with build.locked(root):
            sources = _worker_sources()
            commit = sync.snapshot_tree()
            report["head"] = common.git("rev-parse", "HEAD")
            report["tree"] = common.git("rev-parse", f"{commit}^{{tree}}")
            for resources, rate in targets.items():
                name = resources.gpu or "CPU"
                log.debug("stress preparing %s", name)
                meter = progress.Meter(None, peak, containers=1)
                image, usage, key = prepare(commit, root, resources)
                cost = build.cost(usage, rates)
                builds += cost
                meter = None
                machine = Machine(resources, rate, image, key, ci[bool(resources.gpu)])
                machines.append(machine)
                report["machines"][name] = {
                    **resources._asdict(),
                    "image_id": image.image_id,
                    "image_commit": image.commit,
                    "build_key": key,
                    "build_cost_usd": float(cost),
                    "hourly_rate_usd": float(rate),
                    "ci_seconds": machine.ci_seconds,
                    "trials": machine.trials,
                    "complete": False,
                }
        finished = _measure(machines, names, commit, directory, sources, options.rounds)
    finally:
        detail_level.reset(token)
        total = builds
        interrupted = Decimal(0)
        if meter is not None:
            interrupted += meter.dollars(time.monotonic())
        for machine in machines:
            name = machine.resources.gpu or "CPU"
            report["machines"][name]["complete"] = machine.complete
            total += machine.spent
            if machine.active is not None:
                interrupted += machine.active.meter.dollars(time.monotonic())
        if interrupted:
            total += interrupted
            report["interrupted_cost_usd"] = float(interrupted)
        if finished:
            report["complete"] = all(machine.complete for machine in machines)
            if any(machine.complete for machine in machines):
                _summary(report, total, builds)
                summarized = True
        report["total_cost_usd"] = float(total)
        path.write_text(json.dumps(report, indent=2) + "\n")
        if not log.isEnabledFor(logging.INFO):
            log.log(log.getEffectiveLevel(), "stress report %s", path, extra=VERBATIM)
        elif summarized:
            log.info("", extra=VERBATIM)
            log.info(" %s", path, extra={**CONTINUED, "margin": "Report"})
        else:
            log.info("stress report %s", path)
    return 0 if report["complete"] else 1
