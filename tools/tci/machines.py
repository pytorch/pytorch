"""Choose the machines of jobs that are about to start. A build names its builders,
and each entry of its tests, which a job of its own lists, names that job's
collectors, in order of preference: a job gets the first for which jobs wait about
as little as for any of them, and none whose clusters take no job, as during
maintenance (`deal` and `closed` of shard.py). Prints `machines=<JSON>` for
GITHUB_OUTPUT: the machine of each such list, under the names of its machines with a
space between them. Where the queues cannot be read: the first of each list that
takes jobs. Where it cannot be read which take jobs: no machine of the clusters but
the first of its list.

python -m tools.tci.machines ROLE BUILDS    (ROLE: builder or collector, the lists
to choose from; BUILDS: builds of the workflow, as JSON)"""

from __future__ import annotations

import json
import sys
import urllib.error
from pathlib import Path

from tools.tci.shard import closed, deal, queues, started, waiting


def main() -> None:
    role, path = sys.argv[1:]
    chosen: dict[str, str] = {}
    try:
        builds = json.loads(Path(path).read_text())
        entries = [t for build in builds for t in (build, *build.get("tests", ()))]
        lists = [entry[role] for entry in entries if role in entry]
        machines = sorted({machine for names in lists for machine in names})
        shut, note = closed(machines)
        if note:
            print(f"{note}: no mt- or lf- machine stands in", file=sys.stderr)
        for names in lists:
            unknown = dict.fromkeys(names, 0.0)
            chosen[" ".join(names)] = deal(1, unknown, None, shut)[0][0]
        waits, jobs = queues(machines)
        begun, unread = started(machines)
        if unread:
            print(f"{unread}: by the queues alone", file=sys.stderr)
        for machine, wait in waits.items():
            no = ", takes no job now" if shut and machine in shut else ""
            words = waiting(jobs[machine], wait, begun[machine] if begun else None)
            print(f"{machine}: {words}{no}", file=sys.stderr)
        for names in lists:
            of = {name: waits[name] for name in names}
            chosen[" ".join(names)] = deal(1, of, begun, shut)[0][0]
    except urllib.error.HTTPError as error:
        print(f"no answer (HTTP {error.code})", file=sys.stderr)
    except Exception as error:  # whatever it is: what was chosen so far
        # Its kind, not its text: an error about a header has the token in it.
        print(f"no answer ({type(error).__name__})", file=sys.stderr)
    print("machines=" + json.dumps(chosen))


if __name__ == "__main__":
    main()
