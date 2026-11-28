"""shadow_sum.py REPORT...: the table of the shadow meter (TORCH_RUST_TRACE=both
with TORCH_RUST_TRACE_REPORT=REPORT; torch/_rust_inductor/shadow.py says what
a row is). Per file and in total: traces by what today's trace made of them;
of those it traced, how the built graph compares (equal, equal but for float
inputs, different by class, refused by build.py by reason); what
build.py says of the traces that today refused or gave up; and the places with a
float that is an input of today's graph, with how many of them were traced
with two different values of it."""

import collections
import json
import sys


def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def table(title, rows, out):
    out.append(
        f"{title}: {len(rows)} traces of {len({r['place'] for r in rows})} places"
    )
    kinds = collections.Counter(r["fx"].split(":")[0] for r in rows)
    out.append(
        "  today's trace: " + ", ".join(f"{k} {n}" for k, n in kinds.most_common())
    )
    traced = [r for r in rows if r["fx"] == "traced"]
    counts: collections.Counter = collections.Counter()
    firsts = collections.defaultdict(collections.Counter)
    for r in traced:
        if r["b"] == "built":
            key = {"equal": "EQUAL", "float-input": "EQUAL but for float inputs"}.get(
                r["cls"], f"DIFFERENT: {r['cls']}"
            )
        else:
            key = f"REFUSED by build: {r['b']}"
        counts[key] += 1
        firsts[key][(r.get("first") or r.get("detail") or "")[:110]] += 1
    out.append(f"  of the {len(traced)} traced:")
    for key, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        out.append(f"    {n:6d}  {key}")
        if not key.startswith("EQUAL"):
            for first, m in firsts[key].most_common(3):
                out.append(f"            {m:5d} x {first}")
    other = collections.Counter(
        (
            r["fx"].split(":")[0],
            "build builds" if r["b"] == "built" else f"build: {r['b']}",
        )
        for r in rows
        if r["fx"] != "traced"
    )
    if other:
        out.append("  of the traces today's refused or gave up:")
        for (fx, b), n in other.most_common():
            out.append(f"    {n:6d}  {fx}; {b}")
    by_place = collections.defaultdict(list)
    for r in rows:
        if r.get("floats"):
            by_place[r["place"]].append(tuple(r["floats"]))
    varies = sum(1 for values in by_place.values() if len(set(values)) > 1)
    out.append(
        f"  places with a float that is an input of today's graph: {len(by_place)};"
        f" traced with two values of it: {varies}"
    )
    ops = [
        (r.get("ops_top", 0), r.get("ops_norm", 0), r.get("ops_fx", 0))
        for r in traced
        if r.get("cls") in ("equal", "float-input")
    ]
    if ops:
        out.append(
            f"  where equal: {sum(o[0] for o in ops)} top-level records stand for {sum(o[2] for o in ops)} calls of today's graphs"
        )


def main(paths):
    out: list[str] = []
    everything = []
    for path in paths:
        rows = load(path)
        everything += rows
        table(path, rows, out)
    if len(paths) > 1:
        table("TOTAL", everything, out)
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1:])
