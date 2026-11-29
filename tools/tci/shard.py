"""Pack the collected tests into shards that take equally long, from how long they
took in the environment's runs: the ci database has that, and Grafana reads it for
a job that has GRAFANA_TOKEN. A shard runs a few test files at a time, each in a
lane of its own, and the tests marked serial with none beside them. How long a shard
takes follows how far its run is when it is planned, and the queues of the machines
that can run it: each shard goes to the first of them for which jobs wait about as
little as for any other."""

from __future__ import annotations

import gzip
import heapq
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    import argparse

# The jobs that wait for a machine: torchci's query queued_jobs_aggregate, which counts
# a job while its state is `queued`. Not queued_jobs_by_label, of HUD's metrics page:
# for the machines that start a job in a container it also counts jobs that run.
QUEUES = "https://hud.pytorch.org/api/clickhouse/queued_jobs_aggregate?parameters="
# Of the organization, of the last day, the jobs that have waited 5 minutes: where a
# machine has to start for a job, as on Windows, the job waits about as long. Fewer
# than two say nothing: the database misses now and then that a job has started, and
# has it wait until its run ends. HUD says a wait in whole minutes.
ASKED = {"queuedThresholdMinutes": 5, "maxAgeDays": 1, "orgs": ["pytorch"], "repo": ""}
# Jobs wait for a machine as long as the longest of ASKED has, or as the jobs that it
# just started had (STARTED below), whichever is more. A job goes to the first
# machine of its list for which that is at most these seconds more than for the best
# of the list: a few minutes are not worth another machine. And a machine is free
# while it is fewer than these seconds.
NEAR = 300
# What the ARC clusters say of each of their scale sets (named by its machine and five
# more characters): the runners it may have, which follows the jobs that are there
# for it. A cluster that hands out machines lets some scale set have runners. One
# that lets none have any hands none out: it is drained for maintenance
# (pytorch/ci-infra, osdc-drain.yml), or no job is there, and the two look the same.
# In Grafana's Prometheus, for a job that has a token for it.
GRAFANA = "https://pytorchci.grafana.net/api/datasources/proxy/uid/grafanacloud-prom"
SERIES = "sum by (cluster, name) (gha_capacity_advertised_max_runners)"
RUNNERS = GRAFANA + "/api/v1/query?query=" + urllib.parse.quote(SERIES)
# The machines of those clusters are named for the fleet that runs them: Meta's, the
# Linux Foundation's. Of no other machine can Grafana say whether it takes jobs.
CLUSTERED = ("mt-", "lf-")
# The ci database has every run of a test that a job reported, under the machine it
# ran on and the variables of the tests (torch/testing/_internal/torchci). Grafana
# asks it, its data source of this name, for a job that has a token.
DATABASE = "https://pytorchci.grafana.net/api/ds/query"
SOURCE = "ceczcsck1b20wb"
# The mean milliseconds of a passing run of each test in the last 7 days: of those
# that are `first` where it has any. Of every run where it has no passing one. By
# class: the tests that `named` names, and those it gives no name together.
TIMES = """\
WITH seen AS (
  SELECT tests_id,
    multiIf(
      countIf(outcome = 'passed' AND {first}) > 0,
      avgIf(dateDiff('millisecond', started_at, ended_at),
            outcome = 'passed' AND {first}),
      countIf(outcome = 'passed') > 0,
      avgIf(dateDiff('millisecond', started_at, ended_at), outcome = 'passed'),
      avg(dateDiff('millisecond', started_at, ended_at))) AS ms
  FROM ci.runs
  WHERE started_at >= now64(3, 'UTC') - INTERVAL 7 DAY AND {ran}
  GROUP BY tests_id
)
SELECT t.file AS file, t.suite AS suite, {named} AS test,
  toUInt32(count()) AS tests, toUInt64(round(sum(seen.ms))) AS ms
FROM seen INNER JOIN ci.tests AS t FINAL ON seen.tests_id = t.id
WHERE t.repo = 'pytorch/pytorch'
GROUP BY file, suite, test"""
# The runs of an environment: on a machine with its fields, with its variables.
MACHINE = ("os", "cpu_architecture", "accelerator", "device_count")
OWN = (
    "environments_id IN (SELECT id FROM ci.environments WHERE {machine}) "
    "AND env_vars_id IN (SELECT id FROM ci.env_vars WHERE arraySort(arrayFilter("
    "kv -> kv.2 != '', arrayZip(mapKeys(env_vars), mapValues(env_vars)))) "
    "= CAST([{flags}], 'Array(Tuple(String, String))'))"
)
# The runs with a Python. A test takes longer with one Python than with another:
# those that passed with 3.14 and with 3.14t took 12% to 19% longer with 3.14t.
PYTHON = "environments_id IN (SELECT id FROM ci.environments WHERE python_version = {})"
# A plan has the times that the ci database gave an earlier plan of its environment
# while they are fewer than these seconds old (--times): they are means of 7 days,
# and the database has no answer at times, as twice on 2 Dec 2026 for 10 minutes.
FRESH = 86400
# The runs of some files, wherever they ran.
ANYWHERE = (
    "tests_id IN (SELECT id FROM ci.tests WHERE repo = 'pytorch/pytorch' "
    "AND file IN ({files}))"
)
# The ci database has GitHub's jobs too, each about a minute after a machine takes it.
# Of each machine: the jobs that it started in the last 10 minutes, of every
# repository, and the median seconds that they had waited for it. Where its machines
# are all taken and the jobs that wait for it are new, ASKED has none yet.
STARTED = """\
SELECT label, toUInt32(count()) AS jobs,
  toUInt32(quantileExactInclusive(0.5)(waited)) AS seconds
FROM (
  SELECT arrayJoin(arrayIntersect(any(labels), [{machines}])) AS label,
    greatest(0, dateDiff('second', any(created_at), any(started_at))) AS waited
  FROM default.workflow_job
  WHERE started_at >= now() - INTERVAL 10 MINUTE AND runner_name != ''
    AND hasAny(labels, [{machines}])
  GROUP BY id
)
GROUP BY label"""
# Allowed for when shards are sized to end by a time: the seconds from a job's
# creation to its first test where --setup says none, and how much longer than
# planned the slowest shard takes.
SETUP, OVER = 300, 1.15
# A lane of a shard is full at this many times the mean of the lanes. Of tests that
# would end it later, it takes those that still fit, where they and the others both
# come to these seconds at least, and to what loading their file takes: fewer are
# not worth loading it once more.
FULL, LEAST = 1.05, 60
# `run` gives what a lane has of a file these seconds, its --timeout, or this many
# times the target where that is more, and ends it then.
TIMEOUT, LONG = 1800, 1.5


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tests", required=True, help="the list that collect wrote")
    parser.add_argument("--output", required=True, help="JSON plan to write")
    parser.add_argument("--target", type=float, default=1200, help="seconds per shard")
    queue = (
        "types of machine that can run the shards, in order of preference and with a "
        "space between them: a shard goes to the first for which jobs wait at most 5 "
        "minutes longer than for the best of them. Jobs wait for a type as long as "
        "the longest of those that have waited 5 minutes for it, where two or more "
        "have, or as the jobs that it started in the last 10 minutes had, whichever "
        "is more: HUD says the one, the ci database the other, to GRAFANA_TOKEN. A "
        "type is free while that is less than 5 minutes. For one that is not, each "
        "shard that it gets counts as a longer wait for the next, by 10 minutes over "
        "the jobs it started in the last 10: so the shards are split between types "
        "that are not free. Without the database's answer: by HUD's alone, and none "
        "counts as a longer wait. The seconds per shard then aim at an end by "
        "--goal, from three quarters of --target to one and a half times it, and are "
        "no fewer than --target where the type of the first shard is not free or "
        "their first test would not start before --goal. Where HUD's queues cannot "
        "be read: the first type that takes jobs. Where they cannot, or without "
        "--started: --target. A type whose clusters hand out no machine, as during "
        "maintenance, is passed over, unless all are: Grafana says it, to "
        "GRAFANA_TOKEN. Without its answer, no type of those clusters stands in for "
        "the first"
    )
    parser.add_argument("--queue", metavar="MACHINES", help=queue)
    goal = (
        "seconds after the start of the run by which the shards of --queue end, "
        "what jobs have waited for their machine included"
    )
    parser.add_argument("--goal", type=float, default=3600, help=goal)
    times = (
        "a file that keeps the times between the plans of an environment, as GitHub's "
        "cache does for the workflow: read where the ci database gave them less than "
        "a day ago, or gives none now, and written where it gives some"
    )
    parser.add_argument("--times", help=times)
    started = "when the run started, in seconds since 1970: --goal counts from it"
    parser.add_argument("--started", type=float, help=started)
    setup = "seconds from the creation of a job to its first test on a free machine"
    parser.add_argument("--setup", type=float, default=SETUP, help=setup)
    # 3 as on main (NUM_PROCS).
    at_once = "test files that a shard runs at a time"
    parser.add_argument("--at-once", type=int, default=3, help=at_once)
    parser.add_argument("--max-shards", type=int, default=256, help="GitHub's limit")
    matrix = (
        "FILE NAME FIELDS...: append to FILE what the jobs of a GitHub matrix that run "
        "the shards go by: `NAME=<a JSON list>`, of each shard its number as `shard` "
        "and as `tester` the machine of --queue that runs it. Each of FIELDS is a JSON "
        "object, what a workflow has for the build and for these tests: a field that "
        "the reports of the tests have too (os, cpu_architecture, accelerator, ...) "
        "must say what collect found"
    )
    parser.add_argument("--matrix", nargs="+", metavar="ARG", help=matrix)


def minutes(seconds: float) -> str:
    return f"{int(seconds // 60)}m {int(seconds % 60):02d}s"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """A token goes to the host it is for and no further: an answer that points to
    another address is an error."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def read(url: str, headers: dict[str, str], body: Any = None, wait: int = 30) -> Any:
    """What `url` answers, as JSON, to a request with `headers`: to `body`, sent as
    JSON, where there is one."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.build_opener(NoRedirect).open(request, timeout=wait) as answer:
        return json.load(answer)


def queues(machines: list[str]) -> tuple[dict[str, float], dict[str, int]]:
    """For each of `machines`, in their order: the seconds that the longest of the
    jobs that have waited long for it has (ASKED), and how many have. No seconds
    where fewer than two have."""
    token = os.environ.get("HUD_API_TOKEN")
    url = QUEUES + urllib.parse.quote(json.dumps(ASKED | {"runnerLabels": machines}))
    rows = read(url, {"x-hud-internal-bot": token} if token else {})
    if not isinstance(rows, list):
        raise ValueError("no list of rows")
    waits, jobs = dict.fromkeys(machines, 0.0), dict.fromkeys(machines, 0)
    for row in rows:
        machine = row["runner_label"]
        if machine in waits:
            wait = 60.0 * float(row["max_queue_time_minutes"])
            waits[machine] = max(waits[machine], wait)
            jobs[machine] += int(row["num_queued_jobs"])
    lone = [machine for machine in machines if jobs[machine] < 2]
    return waits | dict.fromkeys(lone, 0.0), jobs


def waiting(jobs: int, wait: float, begun: tuple[int, float] | None) -> str:
    """In words: how many `jobs` have waited long and, of two or more, the longest
    for `wait` seconds. And what `started` says of the machine, where it was read:
    how many jobs it just started, and the median seconds that they had waited."""
    asked = f"{ASKED['queuedThresholdMinutes']} minutes"
    said = f"{jobs or 'no'} job has waited {asked}"
    if jobs >= 2:
        said = f"{jobs} jobs have waited {asked}, the longest {minutes(wait)}"
    if begun is None:
        return said
    count, median = begun
    after = f", after a median of {minutes(median)}" if count else ""
    return f"{said}; {count or 'none'} started in the last 10 minutes{after}"


def closed(machines: list[str]) -> tuple[set[str] | None, str]:
    """Those of `machines` that take no job now: no cluster that has them lets a
    scale set have a runner. Not a machine that no cluster has: Grafana is asked
    only where one of them is of the clusters. None where that cannot be read, and
    why: it is then not known which machines of the clusters take jobs."""
    if not any(machine.startswith(CLUSTERED) for machine in machines):
        return set(), ""
    token = os.environ.get("GRAFANA_TOKEN")
    if not token:
        return None, "the runners: not read (no GRAFANA_TOKEN)"
    # By cluster: the runners its scale sets may have. By machine: its clusters.
    may: dict[str, float] = {}
    clusters: dict[str, set[str]] = {}
    try:
        answer = read(RUNNERS, {"Authorization": f"Bearer {token}"})
        for row in answer["data"]["result"]:
            cluster, name = row["metric"]["cluster"], row["metric"]["name"]
            may[cluster] = may.get(cluster, 0.0) + float(row["value"][1])
            clusters.setdefault(name.rsplit("-", 1)[0], set()).add(cluster)
    except urllib.error.HTTPError as error:
        return None, f"the runners: no answer (HTTP {error.code})"
    except Exception as error:  # whatever it is: as without the reading
        # Its kind, not its text: an error about a header has the token in it.
        return None, f"the runners: no answer ({type(error).__name__})"
    if not may:
        return None, "the runners: no answer (no scale set)"
    has = {m: clusters[m] for m in machines if m in clusters}
    return {m for m, of in has.items() if not any(may[c] for c in of)}, ""


def deal(
    jobs: int,
    waits: dict[str, float],
    begun: dict[str, tuple[int, float]] | None,
    shut: set[str] | None,
) -> list[tuple[str, float]]:
    """For each of `jobs` jobs: its machine, and the seconds that jobs wait for it.
    Of the machines of `waits`, which are in order of preference: a job goes to the
    first for which jobs wait at most NEAR longer than for the best. They wait as
    long as `waits` says, of `queues`, or as the jobs that the machine just started
    had, where `started` could read them (`begun`), whichever is more. For a machine
    of `begun` that is not free, each job that it gets counts as a longer wait for
    the next, by what the machine takes to start a job: so the jobs are split
    between machines that are not free. None of `shut`, which take no job, unless
    all are. Where `shut` is None, no machine of the clusters but the first: an
    empty queue does not say that a machine takes jobs."""
    if shut is None:
        shut = {m for m in list(waits)[1:] if m.startswith(CLUSTERED)}
    waits = {m: wait for m, wait in waits.items() if m not in shut} or dict(waits)
    more = dict.fromkeys(waits, 0.0)
    for machine, (count, median) in (begun or {}).items():
        if machine in waits:
            waits[machine] = max(waits[machine], median)
            if waits[machine] >= NEAR:
                # 10 minutes over the jobs that it started in them.
                more[machine] = 600 / count if count else math.inf
    dealt = []
    for _ in range(jobs):
        least = min(waits.values())
        machine = next(m for m in waits if waits[m] <= least + NEAR)
        dealt.append((machine, waits[machine]))
        waits[machine] += more[machine]
    return dealt


def literal(value: Any) -> str:
    """`value` as it stands in a query. A list's machine, variables and files are
    what a job that ran the tests' code wrote: only the characters that those have."""
    if type(value) is int:
        return str(value)
    if not re.fullmatch(r"[\w .,:=/+-]*", value):
        raise ValueError("a character that no field, variable or file has")
    return f"'{value}'"


def ask(sql: str, tries: int = 10, wait: int = 120) -> list[tuple[Any, ...]]:
    """The rows that the ci database answers `sql` with, through Grafana, to
    GRAFANA_TOKEN. Asked up to `tries` times where there is no answer, `wait`
    seconds apart: 18 to 20 minutes as they are here, about twice as long as it has
    had none for the times, for a plan that has none kept and so runs no test
    without them."""
    token = os.environ["GRAFANA_TOKEN"]
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    query = {"refId": "A", "datasource": {"uid": SOURCE}, "rawSql": sql, "format": 1}
    body = {"queries": [query], "from": "now-1h", "to": "now"}
    for left in reversed(range(tries)):
        began = time.monotonic()
        try:
            result = read(DATABASE, headers, body, wait)["results"]["A"]
            if "error" in result or result.get("status", 200) != 200:
                raise ValueError("the query failed")
            columns = result["frames"][0]["data"]["values"]
            return list(zip(*columns, strict=True))
        except Exception as error:
            if not left:
                raise
            # Its kind, not its text: an error about a header has the token in it.
            # It can come at once: the next try is `wait` seconds after this one.
            kind = type(error).__name__
            if isinstance(error, urllib.error.HTTPError):
                kind = f"HTTP {error.code}"
            print(f"the ci database: no answer ({kind})", file=sys.stderr, flush=True)
            time.sleep(max(0.0, began + wait - time.monotonic()))
    return []


def started(machines: list[str]) -> tuple[dict[str, tuple[int, float]] | None, str]:
    """For each of `machines`: how many jobs it started in the last 10 minutes, and
    the median seconds that they had waited for it (STARTED). None where that cannot
    be read, and why: the queues are then all that is known of a machine. Asked
    once, and not for long: the job that asks holds up the ones it chooses for."""
    if not os.environ.get("GRAFANA_TOKEN"):
        return None, "the jobs just started: not read (no GRAFANA_TOKEN)"
    try:
        names = ", ".join(literal(machine) for machine in machines)
        rows = ask(STARTED.format(machines=names), tries=1, wait=10)
        begun = {machine: (int(jobs), float(wait)) for machine, jobs, wait in rows}
        if not all(n >= 0 and 0 <= wait < math.inf for n, wait in begun.values()):
            raise ValueError("a count or a wait that is none")
    except urllib.error.HTTPError as error:
        return None, f"the jobs just started: no answer (HTTP {error.code})"
    except Exception as error:  # whatever it is: as without the reading
        # Its kind, not its text: an error about a header has the token in it.
        return None, f"the jobs just started: no answer ({type(error).__name__})"
    return dict.fromkeys(machines, (0, 0.0)) | begun, ""


def recorded(
    found: dict[str, Any],
    flags: dict[str, str],
    files: list[str],
    tries: int = 10,
    wait: int = 120,
) -> tuple[str, dict[str, Any]]:
    """The seconds of each test in the ci database, by file and class: `tests` has
    those of 0.1s and more by name, `others` is how many shorter ones the class has
    and `others_seconds` their time together. Of the runs of the environment: on
    machines with the MACHINE fields of `found`, which listed the tests, and with
    the variables `flags`. Of a test's passing runs with the Python of `found`,
    where it has any. Where the environment has no run, as a new one: of the runs
    of `files`, as the database names them, on every machine, by class: every test
    is among `others`. Also which of the two, in words. Each of the two is asked
    `tries` times at most where there is no answer, `wait` seconds apart (`ask`)."""
    machine = " AND ".join(f"{name} = {literal(found[name])}" for name in MACHINE)
    pairs = [f"({literal(name)}, {literal(flags[name])})" for name in sorted(flags)]
    own = OWN.format(machine=machine, flags=", ".join(pairs))
    first = PYTHON.format(literal(found["python_version"]))
    named = "if(seen.ms >= 100, t.case_name, '')"
    of = "the runs of the environment"
    rows = ask(TIMES.format(ran=own, first=first, named=named), tries, wait)
    if not rows:
        of = "no run of the environment: those of its files on every machine, by class"
        names = ", ".join(literal(file) for file in files)
        # No run is first: on every machine, those with its Python differ from the
        # others in their machines and variables too.
        anywhere = ANYWHERE.format(files=names)
        rows = ask(TIMES.format(ran=anywhere, first="false", named="''"), tries, wait)
    by_file: dict[str, Any] = {}
    for file, suite, test, tests, ms in rows:
        empty = {"tests": {}, "others": 0, "others_seconds": 0.0}
        cls = by_file.setdefault(file, {}).setdefault(suite, empty)
        if test:
            cls["tests"][test] = ms / tests / 1000
        else:
            cls["others"], cls["others_seconds"] = tests, ms / 1000
    return of, by_file


def remembered(path: str, asked: list[Any]) -> tuple[float, str, dict[str, Any]] | None:
    """The times that a plan kept in `path` (`remember`): the seconds since the ci
    database gave them, which runs they are of, and the times. None where no plan
    kept any there, or one of another environment than `asked`, or what is there
    is not times as `recorded` gives them: a later version of this tool may read
    the file of an earlier one. The query gives a count as a UInt32 and milliseconds
    as a UInt64."""
    try:
        with gzip.open(path, "rt") as f:
            last = json.load(f)
        classes = [cls for file in last["times"].values() for cls in file.values()]
        seconds = [last["at"], *(cls["others_seconds"] for cls in classes)]
        seconds += [s for cls in classes for s in cls["tests"].values()]
        counts = [cls["others"] for cls in classes]
        sound = all(type(s) in (int, float) and 0 <= s < 2**64 / 1000 for s in seconds)
        sound = sound and all(type(n) is int and 0 <= n < 2**32 for n in counts)
        if last["asked"] != asked or type(last["of"]) is not str:
            return None
        if not classes or not sound:
            return None
        return time.time() - last["at"], last["of"], last["times"]
    except Exception:  # no file, or not one that a plan wrote: as without it
        return None


def remember(path: str, asked: list[Any], of: str, taken: dict[str, Any]) -> None:
    """Keep in `path` the times that the ci database just gave, for `remembered`:
    with what they were `asked` by, and when. Whole or not at all: a plan does not
    need the file."""
    try:
        with gzip.open(f"{path}.new", "wt") as f:
            json.dump({"asked": asked, "at": time.time(), "of": of, "times": taken}, f)
        os.replace(f"{path}.new", path)
    except OSError as error:
        print(f"the times: not kept ({type(error).__name__})", file=sys.stderr)


def times(
    kept: str | None, found: dict[str, Any], flags: dict[str, str], files: list[str]
) -> tuple[str, dict[str, Any], str]:
    """The times to plan by: which runs they are of, the times, and how they were
    read, in words. Those that a plan kept in `kept`, while they are FRESH. Else
    those of the ci database, which are then kept: it is asked once, and not for
    long, where there are older ones, and a plan goes on with those where the
    database gives none now, or no token for it is there. Without either: no plan."""
    # What the times are asked by: the machine and the Python of the environment,
    # and its variables.
    asked: list[Any] = [{name: found[name] for name in (*MACHINE, "python_version")}]
    asked.append(flags)
    last = remembered(kept, asked) if kept else None
    ago = f"as the ci database gave them {last[0] / 3600:.1f} hours ago" if last else ""
    if last and 0 <= last[0] < FRESH:
        return last[1], last[2], ago
    why = "not read (no GRAFANA_TOKEN)"
    if os.environ.get("GRAFANA_TOKEN"):
        began = time.monotonic()
        try:
            tries, wait = (1, 60) if last else (10, 120)
            of, taken = recorded(found, flags, files, tries, wait)
        except Exception as error:  # whatever it is: the older ones, or no plan
            # Its kind, not its text: an error about a header has the token in it.
            kind = type(error).__name__
            if isinstance(error, urllib.error.HTTPError):
                kind = f"HTTP {error.code}"
            why = f"no answer ({kind})"
        else:
            if taken:
                if kept:
                    remember(kept, asked, of, taken)
                return of, taken, f"read in {time.monotonic() - began:.0f}s"
            why = "no run of these tests in the last 7 days"
    if not last:
        sys.exit(f"the times: {why}")
    return last[1], last[2], f"{why}: {ago}"


def mean_seconds(classes: list[dict[str, Any]], default: float) -> float:
    """Mean time of the tests of some classes of the recorded times."""
    count = sum(c["others"] + len(c["tests"]) for c in classes)
    total = sum(c["others_seconds"] + sum(c["tests"].values()) for c in classes)
    return total / count if count else default


def seconds_per_test(
    classes: dict[str, Any], default: float, tests: list[str]
) -> dict[str, float]:
    """The recorded time of each test of a file. A test without one gets the mean
    of the short tests of its class, else of the file, else `default`."""
    file_mean = mean_seconds(list(classes.values()), default)
    seconds = {}
    for test in tests:
        # Class::test_name[parameters]; a run is filed under its innermost class.
        head, bracket, parameters = test.partition("[")
        *outer, name = head.split("::")
        name += bracket + parameters
        cls = classes.get(outer[-1] if outer else "")
        if cls is None:
            seconds[test] = file_mean
        elif name in cls["tests"]:
            seconds[test] = cls["tests"][name]
        elif cls["others"]:
            seconds[test] = cls["others_seconds"] / cls["others"]
        else:
            seconds[test] = file_mean
    return seconds


def pack(
    beside: dict[str, tuple[float, dict[str, float]]],
    alone: dict[str, tuple[float, dict[str, float]]],
    target: float,
    at_once: int,
    max_shards: int,
) -> list[dict[str, Any]]:
    """`beside` maps a test file to the seconds it takes to load and the seconds of
    each of its tests that run beside those of other files; `alone` has the same for
    its tests that run with none beside them. A shard runs the latter one after the
    other, then `at_once` lanes of the former side by side. Returns the shards:
    `seconds`, `alone` and `lanes`, where a file has the tests that the shard runs of
    it, or None for all of them. One piece of a file that is in pieces has them as
    {"and_unnamed": tests}: it also runs the tests of the file that no piece names."""
    # What runs alone takes all the lanes of its shard.
    groups = [(file, *beside[file], 1) for file in beside]
    groups += [(file, *alone[file], at_once) for file in alone]
    work = [sum(tests.values()) for _, _, tests, _ in groups]
    budget = target
    for _ in range(10):
        # Tests that do not fit in a lane are cut, and every piece loads the file
        # again. That moves the total, and with it the size of a shard.
        rooms = [max(budget - load, budget / 2) for _, load, _, _ in groups]
        fit = [math.ceil(seconds / room) for seconds, room in zip(work, rooms)]
        pieces = [max(1, min(len(g[2]), n)) for g, n in zip(groups, fit)]
        takes = [(w + n * g[1]) * g[3] for g, w, n in zip(groups, work, pieces)]
        shards = min(max_shards, max(1, math.ceil(sum(takes) / (target * at_once))))
        if abs(sum(takes) / (shards * at_once) - budget) < 1:
            break
        budget = sum(takes) / (shards * at_once)

    # (seconds, file, its tests or None for all of the file's, whether they go to the
    # part of a shard that runs alone, the seconds of each test of the file that is
    # marked as they are)
    units: list[tuple[float, str, list[str] | None, bool, dict[str, float]]] = []
    for (file, load, tests, width), seconds, n in zip(groups, work, pieces):
        if n == 1:
            every = (file in beside) != (file in alone)
            whole = None if every else list(tests)
            units.append((load + seconds, file, whole, width > 1, tests))
            continue
        # Longest test first, each into the piece with the least so far.
        parts: list[tuple[float, int, list[str]]]
        parts = [(0.0, i, []) for i in range(n)]
        for test in sorted(tests, key=lambda test: -tests[test]):
            so_far, i, names = heapq.heappop(parts)
            names.append(test)
            heapq.heappush(parts, (so_far + tests[test], i, names))
        cut = [(s, names) for s, _, names in parts if names]
        units += [(load + s, file, names, width > 1, tests) for s, names in cut]
    units.sort(key=lambda unit: -unit[0])

    plan: list[dict[str, Any]]
    plan = [{"alone": {}, "lanes": [{} for _ in range(at_once)]} for _ in range(shards)]

    def put(into: dict[str, list[str] | None], unit: Any) -> float:
        seconds, file, tests_of_piece, _, _ = unit
        earlier_piece = into.get(file)
        if earlier_piece is None or tests_of_piece is None:
            into[file] = tests_of_piece
            return seconds
        # Two pieces of one file that run one after the other load the file once.
        earlier_piece += tests_of_piece
        return seconds - (beside.get(file) or alone[file])[0]

    # Longest first. What runs alone fills one shard after the other, so that the
    # lanes of the other shards keep their whole length for the largest pieces.
    starts = [0.0] * shards
    for unit in units:
        if unit[3]:
            fits = [i for i in range(shards) if starts[i] + unit[0] <= budget]
            i = fits[0] if fits else starts.index(min(starts))
            starts[i] += put(plan[i]["alone"], unit)
    # Each of the others is offered to the lane with the least so far. A lane starts
    # when what runs alone in its shard ends. Of a unit that would end it after it is
    # full, the lane takes the tests that still fit, and the others wait as a unit of
    # their own: else the last pieces of a few long files follow each other in one
    # lane, which then takes far longer than the others.
    lanes = [(start, i, k) for i, start in enumerate(starts) for k in range(at_once)]
    heapq.heapify(lanes)
    waiting = [(-unit[0], n, unit) for n, unit in enumerate(units) if not unit[3]]
    heapq.heapify(waiting)
    # The seconds of what each lane has of a file.
    ran: dict[tuple[int, int, str], float] = {}
    while waiting:
        _, n, unit = heapq.heappop(waiting)
        seconds, file, names, _, times = unit
        load = (beside.get(file) or alone[file])[0]
        so_far, i, k = heapq.heappop(lanes)
        # A file that the lane has already is not loaded again.
        room = FULL * budget - so_far - (0 if (i, k, file) in ran else load)
        if seconds - load > room:
            head: list[str] = []
            tail: list[str] = []
            took = 0.0
            for test in times if names is None else names:
                fits = took + times[test] <= room
                (head if fits else tail).append(test)
                took += times[test] if fits else 0
            least = max(LEAST, load)
            if took >= least and seconds - load - took >= least:
                rest = seconds - took
                heapq.heappush(waiting, (-rest, n, (rest, file, tail, False, times)))
                unit = (load + took, file, head, False, times)
            else:
                # The unit does not fit and is not cut: it goes whole to the lane with
                # the least so far. Rather to one where `run` would not end what the
                # lane then has of its file, and rather still to one where it would
                # not if that took `OVER` times what is planned.
                limit = max(TIMEOUT, round(LONG * target))
                heapq.heappush(lanes, (so_far, i, k))
                more = seconds - load
                takes = [ran.get((x[1], x[2], file), load) + more for x in lanes]
                late = [(t > limit, t * OVER > limit, x) for t, x in zip(takes, lanes)]
                so_far, i, k = min(late)[2]
                lanes.remove((so_far, i, k))
                heapq.heapify(lanes)
        adds = put(plan[i]["lanes"][k], unit)
        ran[i, k, file] = ran.get((i, k, file), 0) + adds
        heapq.heappush(lanes, (so_far + adds, i, k))
    for i, shard in enumerate(plan):
        shard["seconds"] = round(max(end for end, j, _ in lanes if j == i))
    # A test can exist where the tests run and not where they were listed: a GPU has
    # tests that an older one lacks. So one piece of each file that is in pieces
    # runs what no piece names too: one in a lane, if the file has a piece there.
    places = [lane for shard in plan for lane in shard["lanes"]]
    places += [shard["alone"] for shard in plan]
    unnamed: set[str] = set()
    for place in places:
        for file, tests in place.items():
            if tests is not None and file not in unnamed:
                place[file] = {"and_unnamed": tests}
                unnamed.add(file)
    # A test that cannot be cut can leave a shard with nothing: no job for it.
    full = [shard for shard in plan if shard["alone"] or any(shard["lanes"])]
    return full or plan[:1]


def run(args: argparse.Namespace) -> None:
    with gzip.open(args.tests, "rt") as f:
        collected = json.load(f)
    # What the workflow says of the environment is what its jobs are named by.
    given = [json.loads(fields) for fields in (args.matrix or ())[2:]]
    fields = {k: v for one in given for k, v in one.items() if not isinstance(v, list)}
    found = collected["environment"]
    wrong = {f: found[f] for f in fields.keys() & found.keys() if fields[f] != found[f]}
    if wrong:
        sys.exit(f"the fields of the workflow say otherwise: collect found {wrong}")
    # The tests of a device exist only where there is one.
    if fields.get("device", "cpu") != "cpu" and not found["device_count"]:
        sys.exit(f"the tests are for {fields['device']}: collect found no device")

    results = {file: r for file, r in collected["files"].items() if r["tests"]}
    # What the ci database files a file's tests under: a test file's path from the
    # repository root, a C++ test binary's name as it is listed.
    filed = {f: f if "binary" in r else f"test/{f}" for f, r in results.items()}
    files = sorted(filed.values())
    of, taken, how = times(args.times, found, collected["flags"], files)
    classes = [cls for file in taken.values() for cls in file.values()]
    default = mean_seconds(classes, 0)
    # A C++ test starts its binary, which takes several times the mean test of a
    # test file where a sanitizer slows the start of a process: a binary without
    # times takes the mean of the C++ tests that have them, filed as cpp/<binary>.
    timed = [known for file, known in taken.items() if file.startswith("cpp/")]
    default_cpp = mean_seconds([c for known in timed for c in known.values()], default)
    # A file's seconds are those of its listing, by a fork that found torch imported.
    # A run starts a process of its own for it: collect timed how long one takes.
    start = collected["start"]
    # The tests marked serial run alone, the others beside those of other files.
    beside: dict[str, tuple[float, dict[str, float]]] = {}
    alone: dict[str, tuple[float, dict[str, float]]] = {}
    for file, r in results.items():
        known = taken.get(filed[file], {})
        load = r["seconds"] + start
        # A C++ test binary runs whole, as one test: the option that names some of
        # a file's tests is test/conftest.py's, which pytest does not load for a
        # binary. Each of its tests takes the mean of those the database has.
        if "binary" in r:
            mean = mean_seconds(list(known.values()), default_cpp)
            beside[file] = (load, {"": mean * len(r["tests"])})
            continue
        seconds = seconds_per_test(known, default, r["tests"])
        marked = set(r.get("serial", ()))
        # A test of a file marked subprocess has a process of its own, which loads
        # the file again.
        each = load if r.get("subprocess") else 0
        # In the order of the list, so that the same list gives the same plan.
        for tests, serial in ((beside, False), (alone, True)):
            kept = {t: seconds[t] + each for t in r["tests"] if (t in marked) == serial}
            if kept:
                tests[file] = (load, kept)
    # A run ends with the last of its environments, and the others gain nothing by
    # ending sooner: a shard is as long as lets its job end by the goal, counted from
    # the start of the run, after what jobs have waited for its machine and the job's
    # way to its tests. So an environment is planned with the fewest shards that end
    # it in time, between three quarters of the usual length and one and a half times
    # it: shorter ones take many more machines to end a few minutes sooner. Where the
    # machine that runs them is not free, more shards would only wait with them: the
    # length is then the usual one at least. And so where a shard's first test would
    # not start before the goal: the run is late anyway.
    target, said = args.target, ""
    # The machines that can run the shards, and the one of each shard: the first for
    # which jobs wait about as little as for any of them (`deal`). The first where no
    # queue can be read.
    machines = str(args.queue or "").split()
    # Not one that takes no job: where the queues cannot be read, the first that does.
    shut, note = closed(machines) if machines else (None, "")
    waits, jobs = dict[str, float](), dict[str, int]()
    begun: dict[str, tuple[int, float]] | None = None
    unread = ""
    if machines:
        said = "the start of the run: not given"
        try:
            waits, jobs = queues(machines)
            begun, unread = started(machines)
            # What jobs wait for the machine of the first shard. Not where it is
            # free: --setup has that.
            wait = deal(1, waits, begun, shut)[0][1]
            wait = wait if wait >= NEAR else 0.0
            if args.started is not None:
                late = time.time() - args.started
                left = (args.goal - late - wait - args.setup) / OVER
                shortest = target if wait or left <= 0 else 0.75 * target
                target = min(max(left, shortest), target * 1.5)
                said = f"the run started {minutes(late)} ago"
        except urllib.error.HTTPError as error:
            said = f"the queues: no answer (HTTP {error.code})"
        except Exception as error:  # whatever it is: the usual length
            # Its kind, not its text: an error about a header has the token in it.
            said = f"the queues: no answer ({type(error).__name__})"
    shards = pack(beside, alone, target, args.at_once, args.max_shards)
    known = waits or dict.fromkeys(machines, 0.0)
    testers = [m for m, _ in deal(len(shards), known, begun, shut)] if machines else []
    # The files marked subprocess: `run` launches them with --subprocess.
    apart = [file for file, r in results.items() if r.get("subprocess")]
    plan = {"times": of, "subprocess": apart, "shards": shards, "target": target}
    # Where the wheel has each C++ test binary, from the folder of the installed
    # torch: `run` gives the binary to pytest.
    binaries = {file: r["binary"] for file, r in results.items() if "binary" in r}
    plan["binaries"] = binaries
    # The machine that listed the tests: `run` checks that its own has a device too.
    plan["environment"] = found
    # The -m and -k expressions the tests were listed with: `run` gives both to
    # every test file, and the second to a binary.
    plan["markers"], plan["keywords"] = collected["markers"], collected["keywords"]
    Path(args.output).write_text(json.dumps(plan))
    if args.matrix:
        on = [{"tester": tester} for tester in testers] or [{}] * len(shards)
        entries = [{"shard": n, **on[n]} for n in range(len(shards))]
        with open(args.matrix[0], "a") as f:
            f.write(f"{args.matrix[1]}={json.dumps(entries)}\n")

    print(f"times: {of}, of 7 days, {how}")
    like = ", ".join(f"{name} {found[name]}" for name in (*MACHINE, "python_version"))
    print(f"  the environment: {like}, variables {collected['flags']}")
    unknown = [file for file in results if filed[file] not in taken]
    print(
        f"{sum(len(r['tests']) for r in results.values())} tests in {len(results)} files; "
        f"no time for the {sum(len(results[file]['tests']) for file in unknown)} "
        f"tests of {len(unknown)} files"
    )
    folders = Counter(file.split("/")[0] if "/" in file else "." for file in unknown)
    if folders:
        print("  by folder: " + ", ".join(f"{d} {n}" for d, n in folders.most_common()))
    if machines:
        print(f"{said}: shards of {minutes(target)}")
        if note:
            print(f"{note}: no mt- or lf- machine stands in")
        if unread:
            print(f"{unread}: by the queues alone")
        for machine in machines:
            queue = "not read"
            if machine in waits:
                just = begun[machine] if begun else None
                queue = waiting(jobs[machine], waits[machine], just)
            if shut and machine in shut:
                queue += ", takes no job now"
            print(f"  {machine}: {queue}: {testers.count(machine)} shards")
    parts = [part for shard in shards for part in (shard["alone"], *shard["lanes"])]
    cut = Counter(file for part in parts for file, tests in part.items() if tests)
    seconds = [shard["seconds"] for shard in shards]
    print(
        f"{len(shards)} shards of {minutes(min(seconds))} to {minutes(max(seconds))}, "
        f"{args.at_once} files at a time; "
        f"{len(cut)} files cut into {sum(cut.values())} pieces"
    )
    marked_tests = sum(len(tests) for _, tests in alone.values())
    by_itself = sum(load + sum(tests.values()) for load, tests in alone.values())
    print(
        f"{marked_tests} tests of {len(alone)} files are marked serial and run "
        f"alone: {minutes(by_itself)}"
    )
    own = sum(len(results[file]["tests"]) for file in apart)
    print(f"{own} tests of {len(apart)} files are marked subprocess: a process each")
