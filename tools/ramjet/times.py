"""How long tests take in CI, for sizing the shards ramjet test runs: each test's mean
over the last 7 days of main, from ClickHouse's ci.health. The ci-metrics skill's
wrapper runs the query, which takes a gh login that HUD accepts."""

import json
import subprocess
import threading

from tools.ramjet.common import repo_root
from tools.ramjet.logger import log


WRAPPER = ".agents/skills/ci-metrics/gcx-wrapper.sh"
DATASOURCE = "ceczcsck1b20wb"  # ClickHouse, by the uid the skill gives it
# Tests a query may return: the wrapper stops a response at 50 MB, about 400,000
BATCH = 100_000
TIMEOUT = 120
TAIL = 1000  # characters of a failed query's output to show
# Each test's mean seconds on machines with these GPUs, where a skip counts as none
# since the test would skip here too, and its mean on any machine when it ran. Only
# runs with no variable but TEST_CONFIG count: the others wrap the test, in Dynamo
# for one. PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION and CI's periodic jobs
# (PYTORCH_TEST_WITH_PERIODIC, which CI pairs with PYTORCH_TEST_WITH_SLOW on
# periodic/periodic_daily jobs) are included so @periodic tests have timings too
QUERY = """
SELECT concat(t.file, '::', if(t.suite = '', '', concat(t.suite, '::')), t.case_name),
       {here_seconds},
       sum(h.total_duration_milliseconds) / greatest(sum(h.attempts), 1) / 1000
FROM ci.health AS h
JOIN ci.tests AS t FINAL ON h.tests_id = t.id
JOIN ci.environments AS e FINAL ON h.environments_id = e.id
JOIN ci.env_vars AS v FINAL ON h.env_vars_id = v.id
WHERE h.window = '7d' AND h.ran_on = 'main' AND t.repo = 'pytorch/pytorch'
  AND t.file IN ({files})
  AND (
      arrayFilter(k -> k != 'PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION',
                  mapKeys(v.env_vars)) = ['TEST_CONFIG']
      OR (
          mapContains(v.env_vars, 'PYTORCH_TEST_WITH_PERIODIC')
          AND arrayFilter(
              k -> k NOT IN (
                  'PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION',
                  'PYTORCH_TEST_WITH_PERIODIC',
                  'PYTORCH_TEST_WITH_SLOW'
              ),
              mapKeys(v.env_vars)
          ) = ['TEST_CONFIG']
      ){extra_env}
  )
GROUP BY 1
"""

_DEFAULT_HERE_SECONDS = """sumIf(h.total_duration_milliseconds, {here})
           / sumIf(h.attempts + h.skipped_runs, {here}) / 1000"""

# When PYTORCH_TEST_WITH_SLOW=1, also include CI's slow jobs and average over
# attempts so slow tests are not diluted to 0 s by default-job skips (nor fast
# tests by slow-job skips), while returning 0 s for tests that always skip here
_SLOW_HERE_SECONDS = """if(
           sumIf(h.attempts + h.skipped_runs, {here}) = 0,
           NULL,
           if(
               sumIf(h.attempts, {here}) = 0,
               0.0,
               sumIf(h.total_duration_milliseconds, {here})
                   / sumIf(h.attempts, {here}) / 1000
           )
       )"""

_SLOW_EXTRA_ENV = """
      OR (
          mapContains(v.env_vars, 'PYTORCH_TEST_WITH_SLOW')
          AND arrayFilter(
              k -> k NOT IN (
                  'PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION',
                  'PYTORCH_TEST_WITH_SLOW',
                  'PYTORCH_TEST_SKIP_FAST'
              ),
              mapKeys(v.env_vars)
          ) = ['TEST_CONFIG']
      )"""

Seconds = tuple[float | None, float]  # on machines with these GPUs, and on any


def literal(text: str) -> str:
    return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"


def query(
    files: list[str], device: str, gpus: int, *, slow: bool = False
) -> dict[str, Seconds] | str:
    """Each test's seconds by node id, or why CI gave none."""
    here = f"e.device_name = {literal(device)} AND e.device_count = {gpus}"
    here_expr = (_SLOW_HERE_SECONDS if slow else _DEFAULT_HERE_SECONDS).format(
        here=here
    )
    sql = QUERY.format(
        files=", ".join(map(literal, files)),
        here_seconds=here_expr,
        extra_env=_SLOW_EXTRA_ENV if slow else "",
    )
    wrapper = [repo_root() / WRAPPER, "datasources", "clickhouse", "query"]
    options = ["-d", DATASOURCE, "--limit", "0", "-o", "json"]
    output = {"capture_output": True, "text": True, "timeout": TIMEOUT}
    try:
        done = subprocess.run([*wrapper, *options, sql], **output)
    except OSError as error:
        return str(error)
    except subprocess.TimeoutExpired:
        return f"no answer in {TIMEOUT} s"
    if done.returncode != 0:
        # All it printed: gcx tells a person why on stderr, and an agent on stdout
        return (done.stderr + done.stdout).strip()[-TAIL:]
    rows = json.loads(done.stdout)["rows"] or []  # null when CI ran none of the files
    return {nodeid: (same, anywhere) for nodeid, same, anywhere in rows}


def fetch(
    files: dict[str, int], device: str, gpus: int, *, slow: bool = False
) -> dict[str, Seconds]:
    """CI's seconds for each test of these files, by node id; files maps each to how
    many tests it has here. Empty, with a warning, if CI can't be asked."""
    batches: list[list[str]] = [[]]
    room = BATCH
    for file, tests in files.items():
        if batches[-1] and tests > room:
            batches.append([])
            room = BATCH
        batches[-1].append(file)
        room -= tests
    answers: list[dict[str, Seconds] | str | None] = [None] * len(batches)
    limit = threading.Semaphore(8)

    def run_one(index: int, batch: list[str]) -> None:
        with limit:
            try:
                answers[index] = query(batch, device, gpus, slow=slow)
            except Exception as error:
                answers[index] = str(error)

    threads = [
        threading.Thread(target=run_one, args=(i, b), daemon=True)
        for i, b in enumerate(batches)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    times: dict[str, Seconds] = {}
    for answer in answers:
        if isinstance(answer, str):
            log.warning(
                "unable to fetch CI test times from Grafana "
                "(check gh auth / HUD access); falling back to default estimates, "
                "so runs may be slower"
            )
            log.debug("Grafana query error:\n%s", answer)
            return {}
        if answer is not None:
            times.update(answer)
    return times
