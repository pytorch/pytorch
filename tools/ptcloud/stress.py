"""Benchmark ptcloud's automatic test scheduling on a fixed mix of test files."""

import argparse
import hashlib
import json
import logging
import os
import statistics
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import as_completed, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import modal

from tools.ptcloud import build, common, lineage, progress, run, sync, test, times
from tools.ptcloud.logger import (
    bold,
    CONTINUED,
    detail_level,
    dim,
    log,
    magenta,
    VERBATIM,
)
from tools.ptcloud.recipe import MAX_JOBS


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
    chosen: list[test.Selection]
    ci_seconds: dict[str, float]
    history: times.History = field(default_factory=dict)
    trials: list[dict[str, Any]] = field(default_factory=list)
    active: test.Run | None = None
    # Each trial's, from when it starts: one that has no row in trials was cut
    meters: list[progress.Meter] = field(default_factory=list)
    complete: bool = False

    def record(self, trial: test.Run, code: int) -> bool:
        """Add what a run came to, and say whether it counts."""
        meter, timings, state = trial.meter, trial.timings, trial.state
        ended = meter.end()
        row: dict[str, Any] = {
            "phase": "warm" if self.trials else "cold",
            "exit_code": code,
            "seconds": round(ended - meter.began, 3),
            "container_seconds": round(meter.seconds(ended), 3),
            "cost_usd": float(meter.dollars(ended)) if meter.known() else None,
            "cost_incomplete": not meter.known(),
            "seconds_by_phase": meter.spent,
            "timing_hits": timings.hits if timings else 0,
        }
        self.trials.append(row)
        files = {nid.partition("::")[0] for nid in trial.verdicts}
        missing = [name for name in FILES if f"test/{name}.py" not in files]
        if missing or not timings or not state:
            log.error("stress did not collect tests in %s", ", ".join(missing))
            return False
        back = [ran for ran in state.back if not isinstance(ran, Exception)]
        for ran in back:
            last = state.started.get(ran["shard"])
            if last and last.container != ran["container"]:
                state.restarted.add(ran["shard"])
        outcomes = sorted(
            (nid, outcome) for nid, (outcome, _) in trial.verdicts.items()
        )
        digest = hashlib.sha256(json.dumps(outcomes).encode()).hexdigest()[:32]
        used = {ran["container"] for ran in back} | set(state.containers)
        row |= {
            "tests": len(trial.verdicts),
            "outcome_digest": digest,
            "initial_plan": trial.estimate,
            "shards": len(state.shards),
            "shard_stats": [
                {
                    "shard": ran["shard"],
                    "pool": state.shards[ran["shard"] - 1].pool,
                    "tests": state.shards[ran["shard"] - 1].size,
                    **{key: ran[key] for key in ("container", "seconds", "cores")},
                }
                for ran in back
            ],
            "restarted_shards": sorted(state.restarted),
            "containers": len(used),
            **trial.result,
        }
        runs = Counter(
            run["nodeid"]
            for ran in back
            for process in ran["processes"]
            for run in process["runs"]
        )
        retried = any(n > 1 for n in runs.values())
        if code or row["flaky"] or row["restarted_shards"] or retried:
            log.error("stress needs a complete run without failures or retries")
            return False
        if not meter.seconds(ended):
            log.error("stress could not measure container usage")
            return False
        counts = row["outcomes"]
        measured = sum(map(len, timings.seen.values()))
        if not counts["passed"] or measured != counts["passed"] + counts["skipped"]:
            log.error("stress needs one timing per passed or skipped test")
            return False
        if len(self.trials) == 1:
            # Freeze the first run's timings. Every repeat sees the same inputs.
            self.history = timings.seen
        elif digest != self.trials[0]["outcome_digest"]:
            log.error("stress test IDs or outcomes changed between runs")
            return False
        elif timings.hits != counts["passed"]:
            log.error("stress did not reuse the warm timing history")
            return False
        return True


def _measure(
    machines: list[Machine],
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
            log.error("ptcloud source changed during stress")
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
            machine.meters.append(meter)
            trial = test.Run(meter, history=machine.history, stopped=cancelled)
            trial.ci_seconds = machine.ci_seconds
            machine.active = trial
            try:
                code = test.run_tests(
                    trial,
                    machine.image,
                    commit,
                    resources,
                    machine.chosen,
                    [],
                    work,
                    {},
                    False,
                    build_key=machine.build_key,
                )
            except modal.exception.Error as error:
                log.error("stress %s %s failed: %s", name, phase, error)
                build.hint(error)
                code = 1
            finally:
                trial.app = None
                meter.end()  # the trial's bill: what Modal says later changes nothing
            if cancelled.is_set():
                return
            machine.active = None
            valid = machine.record(trial, code)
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
    if report["total_cost_usd"] is None:
        words = magenta("cost unknown"), magenta(f"${builds:.2f}")
        log.info("stress results %s %s (%s builds)", dim("•"), *words)
    else:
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
        rows = [("Cold", _duration(cold["seconds"]), f"${cold['cost_usd']:.4f}", "")]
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
            rows.append(("Warm", _duration(took), f"${cost:.4f}", spread))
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
        for phase, duration, price, spread in rows:
            log.info(
                " %s    %s  %s%s",
                phase,
                bold(duration.rjust(width)),
                magenta(price),
                spread,
                extra=CONTINUED,
            )


def benchmark(options: argparse.Namespace) -> int:
    os.chdir(common.repo_root())
    paths = [f"test/{name}.py" for name in FILES]
    single = options.gpu or options.cpu or options.memory
    gpus = (options.gpu,) if single else (None, "L4")
    selected = [test.resources(gpu, options.cpu, options.memory) for gpu in gpus]
    defaults = {r: test.default_env({}, r.gpu, []) for r in selected}
    chosen = {r: test.resolve(paths, defaults[r]) for r in selected}
    ws = modal.Workspace.from_context()
    rates = ws.billing.rates()  # ws has no name until this asks Modal
    targets = {r: run.hourly_rate(r, rates, kind="") for r in selected}
    # What a builder costs at most, for a build that is interrupted
    burst = run.Resources(None, MAX_JOBS, run.MAX_GIB * 1024)
    peak = run.hourly_rate(burst, rates)
    stamp, parent = time.strftime("%Y%m%d-%H%M%S-"), common.ptcloud_dir("stress")
    directory = Path(tempfile.mkdtemp(prefix=stamp, dir=parent))
    path = directory / "report.json"
    machines: list[Machine] = []
    finished = summarized = False
    began: float | None = None  # of a build that runs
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
        with build.locked(common.ptcloud_dir()) as scratch:
            sources = _worker_sources()
            commit = sync.snapshot_tree(scratch)
            report["head"] = common.git("rev-parse", "HEAD")
            report["tree"] = common.git("rev-parse", f"{commit}^{{tree}}")
            images = build.images(options, ws.name, commit, scratch, targets)
            for resources, rate in targets.items():
                name = resources.gpu or "CPU"
                log.debug("stress preparing %s", name)
                began = time.monotonic()
                image, usage, key = next(images)
                cost = build.cost(usage, rates)
                builds += cost
                began = None
                files, seconds = chosen[resources], ci[bool(resources.gpu)]
                machine = Machine(resources, rate, image, key, files, seconds)
                machines.append(machine)
                report["machines"][name] = {
                    **resources._asdict(),
                    "image_id": image.image_id,
                    "image_commit": image.commit,
                    "image_base": image.base,
                    "build_key": key,
                    "build_cost_usd": float(cost),
                    "hourly_rate_usd": float(rate),
                    "ci_seconds": machine.ci_seconds,
                    "trials": machine.trials,
                    "complete": False,
                }
        finished = _measure(machines, commit, directory, sources, options.rounds)
    finally:
        detail_level.reset(token)
        # A build that was cut, and each trial, those that were cut and have no row too
        lost = (
            Decimal(0)
            if began is None
            else peak * Decimal(time.monotonic() - began) / 3600
        )
        every = [meter for machine in machines for meter in machine.meters]
        cut = [meter for m in machines for meter in m.meters[len(m.trials) :]]
        total = builds + lost + sum(meter.dollars(meter.end()) for meter in every)
        lost += sum(meter.dollars(meter.end()) for meter in cut)
        for machine in machines:
            name = machine.resources.gpu or "CPU"
            report["machines"][name]["complete"] = machine.complete
        if lost or cut:
            known = all(meter.known() for meter in cut)
            report["interrupted_cost_usd"] = float(lost) if known else None
        known = all(meter.known() for meter in every)
        report["total_cost_usd"] = float(total) if known else None
        if finished:
            report["complete"] = all(machine.complete for machine in machines)
            if any(machine.complete for machine in machines):
                _summary(report, total, builds)
                summarized = True
        path.write_text(json.dumps(report, indent=2) + "\n")
        if not log.isEnabledFor(logging.INFO):
            log.log(log.getEffectiveLevel(), "stress report %s", path, extra=VERBATIM)
        elif summarized:
            log.info("", extra=VERBATIM)
            log.info(" %s", path, extra={**CONTINUED, "margin": "Report"})
        else:
            log.info("stress report %s", path)
    return 0 if report["complete"] else 1
